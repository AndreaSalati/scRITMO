"""
Simulated data as model inputs, and the first generation of simulation drivers.

For new simulations use :mod:`.pipeline` (``simulate_adata``, ``infer_phases``,
``estimate_desync``). The functions here are kept because many scripts call them:

- counts: :func:`simulate_data`, :func:`simulate_data_no_context`,
  :func:`generate_nb_data`, all thin layers over :mod:`.generate`;
- drivers that simulate, fit and collect results in one call:
  :func:`get_simulation_results` and its variants.

``context_mus``, ``context_lambdas`` and ``context_mode`` belong to the abandoned
cellular context direction (cell type specific mesors and amplitudes).
"""

import contextlib
import io
import warnings

import numpy as np
import scanpy as sc
import torch
from sklearn.preprocessing import OneHotEncoder

import scritmo as sr
from scritmo import rh

from ..misc.power_spherical.torch_distribution import PowerSpherical
from ..model import training as trainer
from .generate import draw_counts, draw_phases
from .utils import (  # noqa: F401  (old scripts take these from here)
    assemble_mp_simulation,
    circular_std,
    get_df_var_inference,
    get_ext_time,
    results_to_df,
)


# ---------------------------------------------------------------- counts


def simulate_data(
    n_cells=10000,
    seq_depth=10**3,
    genes_parameters="clock_ccg_params_g.csv",
    device="cuda",
    n_theta=24,
    dispersion=0.1,
    population_kappa=None,
    n_pop=None,
    context_mus=[],
    context_lambdas=[],
    noise_model="nb",
    phi_sim=None,
):
    """
    Simulate cells and return them as the inputs of ``Scritmo(mp, y)``.

    Args:
        n_cells: Number of cells. Rounded down to a multiple of ``n_pop``; ignored if
            ``phi_sim`` is given.
        seq_depth: Genome wide library size, the same for every cell.
        genes_parameters: Gene table (or its path) with columns a_0, a_1, b_1.
        device: Device of the returned data tensor.
        n_theta: Length of its phase axis.
        dispersion: Negative binomial dispersion.
        population_kappa, n_pop: Population structure, see :func:`.generate.draw_phases`.
        context_mus: Legacy. Shift of the log mean, [cell types, genes].
        context_lambdas: Legacy. Amplitude factor per cell type.
        noise_model: "nb" or "poisson".
        phi_sim: True phase of each cell (radians), instead of drawing them.

    Returns:
        ``(mp, data_c, phases, population)``, plus the cell type labels when
        ``context_mus`` describes more than one. ``data_c`` is [n_theta, cells, genes],
        ``population`` a list of labels or None.
    """
    params_g = sr.Beta(genes_parameters)
    n_genes = params_g.shape[0]

    has_mus, has_lambdas = len(context_mus) > 0, len(context_lambdas) > 0
    n_types = len(context_mus) if has_mus else 1
    if has_lambdas and len(context_lambdas) != n_types:
        raise ValueError(
            f"context_lambdas has {len(context_lambdas)} cell types, context_mus {n_types}"
        )
    if has_mus and context_mus.shape != (n_types, n_genes):
        raise ValueError(
            f"context_mus has shape {context_mus.shape}, expected {(n_types, n_genes)}"
        )

    if phi_sim is None:
        phases, population = draw_phases(n_cells, n_pop, population_kappa)
    else:
        phases, population = torch.as_tensor(phi_sim, dtype=torch.float32), None
    n_cells = len(phases)

    celltypes = np.random.choice([f"Type_{i}" for i in range(n_types)], size=n_cells)
    data = generate_nb_data(
        params_g,
        phi_c=phases,
        counts=seq_depth,
        dm=design_matrix(celltypes),
        m_yg=context_mus if has_mus else np.zeros((n_types, n_genes)),
        lambdaa=context_lambdas if has_lambdas else np.ones(n_types),
        dispersion=dispersion,
        noise_model=noise_model,
    )

    library = torch.ones_like(phases) * seq_depth
    mp = assemble_mp_simulation(data.numpy(), library, celltypes, params_g)
    data_c = data.to(device).unsqueeze(0).expand(n_theta, n_cells, n_genes)
    if n_types == 1:
        return mp, data_c, phases, population
    return mp, data_c, phases, population, celltypes


def simulate_data_no_context(
    phases,
    seq_depths,
    fourier_coefficients,
    noise_model,
    context_label="A",
    dispersion=0.1,
):
    """:func:`.generate.draw_counts` as a numpy array. ``context_label`` is ignored."""
    assert len(phases) == len(seq_depths)
    return draw_counts(
        fourier_coefficients, phases, seq_depths, dispersion, noise_model
    ).numpy()


def generate_nb_data(
    params_g, phi_c, counts, dm, m_yg, lambdaa, noise_model, dispersion=0.1, seed=None
):
    """
    Legacy: :func:`.generate.draw_counts` with cell type specific mesors and amplitudes.

    Args:
        params_g, phi_c, counts, noise_model, dispersion: See ``draw_counts``.
        dm: One hot cell type matrix, [cells, cell types].
        m_yg: Shift of the log mean, [cell types, genes].
        lambdaa: Amplitude factor, [cell types].
        seed: Sets the numpy and torch seeds if given.
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    dm, m_yg, lambdaa = (
        torch.as_tensor(x, dtype=torch.float32) for x in (dm, m_yg, lambdaa)
    )
    return draw_counts(
        params_g,
        phi_c,
        counts,
        dispersion,
        noise_model,
        intercept=dm @ m_yg,
        amp_scale=(dm @ lambdaa).unsqueeze(1),
    )


def design_matrix(vec):
    """One hot matrix of a label array, columns in sorted label order."""
    encoder = OneHotEncoder(sparse_output=False)
    return torch.tensor(encoder.fit_transform(vec.reshape(-1, 1)), dtype=torch.float32)


def power_noise_generator(n_samples, kappa):
    """Angles around 0 (on [0, 2π)) from a power spherical of concentration ``kappa``."""
    dist = PowerSpherical(torch.tensor([1, 0], dtype=torch.float32), kappa)
    xy = dist.rsample((n_samples,))
    return torch.arctan2(xy[:, 1], xy[:, 0]) % (2 * np.pi)


def generate_phases(n_cells: int, n_timepoints: int, kappa=0.0):
    """
    Phases of cells sampled at evenly spaced time points.

    Returns the time point phases, or ``(time points, time points + noise)`` with power
    spherical noise if ``kappa > 0``.
    """
    if n_cells % n_timepoints != 0:
        raise ValueError(
            f"n_cells={n_cells} must be divisible by n_timepoints={n_timepoints}."
        )
    timepoints = torch.linspace(0, 2 * np.pi, n_timepoints + 1, dtype=torch.float32)[:-1]
    phases = timepoints.repeat_interleave(n_cells // n_timepoints)
    if kappa > 0:
        return phases, phases + power_noise_generator(n_cells, torch.tensor(kappa))
    return phases


def data_c_to_adata(data_c, sd, context=None, gene_names=None):
    """AnnData from a [n_theta, cells, genes] tensor, with ``sd`` as the library size."""
    adata = sc.AnnData(data_c[0].cpu().numpy())
    if gene_names is not None:
        adata.var_names = gene_names
    adata.layers["norm"] = adata.X / sd
    adata.layers["log1p"] = np.log1p(adata.layers["norm"] * 1e4)
    adata.obs["counts"] = sd
    if context is not None:
        adata.obs["context"] = context
    adata.obs["circadian_counts"] = adata.X.sum(axis=1)
    return adata


# ---------------------------------------------------------------- simulate, fit, collect


def get_results_model(cmodel, data_c, phi_sim, realign=True):
    """Phases inferred by ``cmodel`` and their error against the truth, in hours."""
    post_mean_c = cmodel.get_inferred_phases(data_c)
    if realign:
        _, _, shift = sr.optimal_shift(post_mean_c, phi_sim, return_shift=True)
        post_mean_c = (post_mean_c - shift) % (2 * np.pi)

    cad = sr.circular_deviation(phi_sim, post_mean_c, period=2 * np.pi) * rh
    if isinstance(cad, torch.Tensor):
        cad = cad.numpy()
    post_std_c = cmodel.post_std_c * rh
    return {
        "cad": cad,
        "mad": np.median(cad),
        "post_std_c": post_std_c,
        "std": post_std_c.mean(),
        "post_mean_c": post_mean_c,
        "post_mode_c": cmodel.post_mode_c,
        "lambda_y": cmodel.log_lambda_y.exp().cpu().detach().numpy(),
        "delta_mean": cmodel.m_yg.cpu().detach().numpy(),
        "model_params": cmodel.get_parameter_dataframe_context(),
    }


def _true_model(mp, data_c, dispersion, context_mode, device):
    """A model that starts at the gene parameters and dispersion of the simulation."""
    from ..model.scritmo import Scritmo

    cmodel = Scritmo(mp, data_c, context_mode=context_mode)
    cmodel.to(device)
    with torch.no_grad():
        cmodel.log_disp.copy_(np.log(dispersion))
    return cmodel


def get_simulation_results(
    n_cells=10000,
    seq_depth=10**3,
    genes_parameters="clock_ccg_params_g.csv",
    device="cuda",
    n_theta=24,
    realign=True,
    dispersion=0.1,
    population_kappa=None,
    n_pop=None,
    context_lambdas=[],
    context_mus=[],
    context_mode="none",
    n_epochs=10,
):
    """
    Simulate, infer phases with the true gene parameters, then train and infer again.

    Returns a dict with ``res_not_trained`` and ``res_trained`` (None if ``n_epochs`` is
    0), both from :func:`get_results_model`, and the simulated truth.
    """
    mp, data_c, phi_sim, population = simulate_data(
        n_cells=n_cells,
        seq_depth=seq_depth,
        genes_parameters=genes_parameters,
        device=device,
        n_theta=n_theta,
        dispersion=dispersion,
        population_kappa=population_kappa,
        n_pop=n_pop,
        context_lambdas=context_lambdas,
        context_mus=np.array(context_mus),
    )
    cmodel = _true_model(mp, data_c, dispersion, context_mode, device)

    res_not_trained = get_results_model(cmodel, data_c, phi_sim, realign=realign)
    res_trained = None
    if n_epochs > 0:
        trainer.train_ritmo(cmodel, data_c, n_epochs=n_epochs, batch_size=1024)
        res_trained = get_results_model(cmodel, data_c, phi_sim, realign=realign)

    return {
        "res_not_trained": res_not_trained,
        "res_trained": res_trained,
        "circadian_counts": data_c[0].sum(axis=1).cpu().numpy(),
        "phi_sim": phi_sim.cpu().numpy(),
        "seq_depth": seq_depth,
        "population": population,
        "model_params": cmodel.get_parameter_dataframe_context(),
    }


def get_simulation_results_indep_pop(
    n_cells=10000,
    seq_depth=10**3,
    genes_parameters="clock_ccg_params_g.csv",
    device="cuda",
    n_theta=24,
    realign=True,
    dispersion=0.1,
    population_kappa=1,
    n_pop=4,
    context_lambdas=[],
    context_mus=[],
    n_epochs=100,
    context_mode="none",
):
    """
    Legacy: like :func:`get_simulation_results`, with one model per cell type.

    Returns ``(cells, params)``: the true phase, inferred phase and cell type of every
    cell, and the fitted gene table of each cell type.
    """
    mp, data_c, phi_sim = simulate_data(
        n_cells=n_cells,
        seq_depth=seq_depth,
        genes_parameters=genes_parameters,
        device=device,
        n_theta=n_theta,
        dispersion=dispersion,
        population_kappa=population_kappa,
        n_pop=n_pop,
        context_lambdas=context_lambdas,
        context_mus=np.array(context_mus),
    )[:3]

    cells = {"phi_sim": [], "post_mean_c": [], "population": []}
    params = {}
    for celltype in np.unique(mp["context"]):
        own = mp["context"] == celltype
        mp_own = {**mp, "context": mp["context"][own], "counts": mp["counts"][own]}
        data_own, phi_own = data_c[:, own, :], phi_sim[own]
        cmodel = _true_model(mp_own, data_own, dispersion, context_mode, device)
        trainer.train_ritmo(cmodel, data_own, n_epochs=n_epochs, batch_size=1024)
        res = get_results_model(cmodel, data_own, phi_own, realign=realign)
        cells["phi_sim"].extend(phi_own.cpu().numpy())
        cells["post_mean_c"].extend(res["post_mean_c"])
        cells["population"].extend(mp_own["context"])
        params[str(celltype)] = res["model_params"]
    return cells, params


def get_simulation_results_seq_depths(
    seq_depths=[3000, 10000, 30000],
    genes_parameters="clock_ccg_params_g.csv",
    population_kappa=None,
    n_pop=None,
    n_epochs=10,
    n_theta=24,
):
    """:func:`get_simulation_results` at several depths, quietly. Returns a list."""
    results = []
    for depth in seq_depths:
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results.append(
                get_simulation_results(
                    seq_depth=depth,
                    population_kappa=population_kappa,
                    n_pop=n_pop,
                    genes_parameters=genes_parameters,
                    n_epochs=n_epochs,
                    n_theta=n_theta,
                )
            )
    return results
