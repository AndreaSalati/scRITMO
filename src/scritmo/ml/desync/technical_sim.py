"""
The technical twin: cells simulated from a fitted model with a KNOWN phase, then given
back to the same inference. Cells that share one true phase are still inferred with a
spread, and that spread is the technical noise.

- :func:`simulate_cell_populations`: one twin per real sample, at its own phase
  ("subtraction" estimator).
- :func:`simulate_technical_grid`: twins at evenly spaced phases over the whole cycle
  ("grid" estimator).

They differ only in which populations they ask for. Both describe them as
:class:`Population` and hand them to :func:`simulate_and_infer`.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.stats import circmean

import scritmo as sr

from ..model.training import train_ritmo
from ..simulations.generate import draw_counts
from ..simulations.utils import assign_replicates, get_ext_time
from ..utils import nmp


# ---------------------------------------------------------------- shared by both


@dataclass
class Population:
    """Simulated cells that form one sample. Phases in radians."""

    name: str
    centre: float
    phases: np.ndarray
    library_size: np.ndarray


def simulate_and_infer(
    cmodel, params_g, populations, context, device, n_epochs=0, cell_chunk=None
):
    """
    Draw the counts of ``populations`` from the gene table ``params_g`` and infer the
    phases back with the same table. ``cmodel`` supplies the dispersion and the model
    settings. Returns one row per cell, see :func:`_infer_phases_for_context`.
    """
    counts, libraries, names, centres, phases = [], [], [], [], []
    for pop in populations:
        n = len(pop.phases)
        counts.append(
            draw_counts(
                params_g, pop.phases, pop.library_size, cmodel.disp, cmodel.noise_model
            ).numpy()
        )
        libraries.append(pop.library_size)
        names += [pop.name] * n
        centres += [pop.centre] * n
        phases.append(pop.phases)

    return _infer_phases_for_context(
        generated_data=np.concatenate(counts),
        library_sizes=np.concatenate(libraries),
        fourier_coefficients=params_g,
        cmodel=cmodel,
        device=device,
        context_label=context,
        simulated_sample_names=names,
        s_ext_time=centres,
        s_true_time=np.concatenate(phases),
        n_epochs_training=n_epochs,
        posterior_cell_chunk=cell_chunk,
    )


def _infer_phases_for_context(
    generated_data,
    library_sizes,
    fourier_coefficients,
    cmodel,
    device,
    context_label,
    simulated_sample_names,
    s_ext_time,
    s_true_time,
    n_epochs_training=0,
    posterior_cell_chunk=None,
):
    """
    Phases of simulated cells, inferred with ``fourier_coefficients`` (refined for
    ``n_epochs_training`` epochs) and the settings of ``cmodel``.

    Returns a DataFrame with one row per cell: ``post_mean``, ``post_std``, ``context``,
    ``sample_name``, ``ext_time``, ``true_time``, ``post_mode`` (radians).
    """
    from ..model.scritmo import Scritmo

    data_c = torch.tensor(generated_data, dtype=torch.float32, device=device)
    data_c = data_c.unsqueeze(0).expand(cmodel.Nx, *generated_data.shape)
    mp = {
        "counts": torch.tensor(library_sizes[:, None]),
        "params_g": fourier_coefficients,
    }
    twin = Scritmo(
        mp,
        data_c,
        context_mode="none",
        fix_phase=cmodel.fix_phase,
        noise_model=cmodel.noise_model,
        fix_disp_val=cmodel.fix_disp_val,
        log_amp_fn=cmodel.log_amp_fn,
    )
    twin.to(device)
    if n_epochs_training > 0:
        train_ritmo(twin, data_c, n_epochs=n_epochs_training, batch_size=128)
    twin.get_inferred_phases(data_c, n_theta=100, cell_chunk=posterior_cell_chunk)

    df = pd.DataFrame(
        {
            "post_mean": twin.post_mean_c,
            "post_std": twin.post_std_c,
            "context": context_label,
            "sample_name": simulated_sample_names,
            "ext_time": s_ext_time,
            "true_time": s_true_time,
            "post_mode": twin.post_mode_c,
        }
    )
    # free the GPU before the next context
    del twin, data_c
    torch.cuda.empty_cache()
    return df


def _obs_and_params(cmodel, adata, context_col):
    """
    A copy of ``adata.obs``, the name of its context column (as strings; added if
    ``context_col`` is None) and the gene table of each context.
    """
    # labels are compared as strings: models may have other types (the default is 1.0)
    params = {str(k): v for k, v in cmodel.get_parameter_dataframe_context().items()}
    obs = adata.obs.copy()
    if context_col is None:
        context_col = "context"
        obs[context_col] = next(iter(params))
    obs[context_col] = obs[context_col].astype(str)
    return obs, context_col, params


def _set_seed(seed):
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)


# ---------------------------------------------------------------- one twin per sample


def simulate_cell_populations(
    cmodel,
    adata,
    context_col: str | None = None,
    n_cells: int | None = None,
    layer_to_use="spliced",
    ext_time_label="ZT",
    sample_label="sample_name",
    kappa=np.inf,
    period=24,
    device="cuda",
    return_sim_data=False,
    n_epochs_training=0,
    n_replicates: int | None = None,
    seed_replicates: int = 42,
    seed_sim: int | None = None,
    library_size_vec: np.ndarray | None = None,
    n_sim_runs: int = 5,
    use_circular_mean: bool = False,
    posterior_cell_chunk: int | None = None,
):
    """
    Twins of every sample of ``adata``, ``n_sim_runs`` per sample.

    Args:
        cmodel: Fitted model.
        adata: The cells it was fitted on.
        context_col: ``adata.obs`` column with the outer group (cell type, condition).
            None puts every cell in the first context of the model.
        n_cells: Cells per twin. None: as many as in the sample.
        layer_to_use: Layer that library sizes are summed from, see below.
        ext_time_label: ``adata.obs`` column with the external time.
        sample_label: ``adata.obs`` column with the sample.
        kappa: Von Mises concentration of the true phases; infinite (default) gives every
            cell the same phase, so that the inferred spread is purely technical.
        period: Period of the external time.
        return_sim_data: Ignored.
        n_epochs_training: Epochs to refine the gene parameters on the twin.
        n_replicates, seed_replicates: Split each sample at random into this many parts
            and make twins of each part.
        seed_sim: Random seed.
        library_size_vec: Genome wide library size per cell. If given, twins RESAMPLE it
            within the sample. If None, the sum of ``layer_to_use`` is used (only right if
            ``adata`` holds the whole genome), cell by cell unless ``n_cells`` differs
            from the sample.
        use_circular_mean: Place the twin at the mean inferred phase of the sample instead
            of its external time.
        posterior_cell_chunk: Infer this many cells at a time, to save memory.

    Returns:
        One row per simulated cell, see :func:`_infer_phases_for_context`.
        ``sample_name`` is ``<sample>_run<i>`` (``<sample>_<part>_run<i>`` with replicates).
    """
    obs, context_col, params = _obs_and_params(cmodel, adata, context_col)
    obs[sample_label] = obs[sample_label].astype(str)
    obs["ext_time_rad"] = get_ext_time(adata.obs[ext_time_label], period=period)
    if use_circular_mean:
        obs["inferred_phase"] = cmodel.post_mode_c
    if library_size_vec is None:
        obs["library_size"] = sr.check_library_size_fallback(
            adata, layer=layer_to_use, context="simulate_cell_populations"
        )
    else:
        obs["library_size"] = library_size_vec

    sample_cols = [sample_label]
    if n_replicates is not None:
        obs["replicate"] = assign_replicates(
            obs, [context_col, sample_label], n_replicates, seed_replicates
        )
        sample_cols.append("replicate")

    def twins(cells_of_context):
        for key, cells in cells_of_context.groupby(sample_cols, sort=False):
            name = key[0] if n_replicates is None else f"{key[0]}_{key[1] + 1}"
            if use_circular_mean:
                centre = circmean(cells["inferred_phase"].values, high=2 * np.pi, low=0)
            else:
                centre = cells["ext_time_rad"].values[0]
            library = cells["library_size"].values
            n = len(library) if n_cells is None else n_cells
            resample = library_size_vec is not None or n != len(library)

            for run in range(n_sim_runs):
                lib = np.random.choice(library, size=n) if resample else library
                phases = np.full(n, centre)
                if np.all(np.isfinite(kappa)):
                    phases = (centre + np.random.vonmises(0.0, kappa, size=n)) % (2 * np.pi)
                yield Population(f"{name}_run{run}", centre, phases, lib)

    _set_seed(seed_sim)
    tables = []
    for context, cells in obs.groupby(context_col, sort=False):
        print(f"Simulating context: {context}")
        tables.append(
            simulate_and_infer(
                cmodel, params[context], twins(cells), context, device,
                n_epochs=n_epochs_training, cell_chunk=posterior_cell_chunk,
            )
        )
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------- twins over the cycle


def simulate_technical_grid(
    cmodel,
    adata,
    context_col: str | None = None,
    layer_to_use="spliced",
    n_grid: int = 24,
    n_cells_per_gridpoint: int = 1000,
    period=24,
    device="cuda",
    n_sim_runs: int = 1,
    library_size_vec: np.ndarray | None = None,
    seed_sim: int | None = None,
    posterior_cell_chunk: int | None = None,
):
    """
    Twins at ``n_grid`` evenly spaced phases, ``n_sim_runs`` per phase.

    The technical noise depends on the phase (large near the trough of the aggregate
    circadian counts, small near the peak). The grid measures it over the whole cycle, see
    :func:`scritmo.ml.desync.deconvolution.aggregate_technical_deconvolution`. Library
    sizes are resampled from all cells of the context, samples pooled.

    Args:
        library_size_vec: Genome wide library size per cell. If None, the one the model
            was fitted with (``cmodel.counts``) is used when it matches ``adata``, else
            the sum of ``layer_to_use``. It must never be the sum over a few modelled
            genes: the twins would have almost no counts, and the noise would come out
            too small.
        period: Ignored.

    The other arguments are those of :func:`simulate_cell_populations`.

    Returns:
        One row per simulated cell, as :func:`_infer_phases_for_context`, with
        ``grid_phase`` (the true phase) instead of ``ext_time``, plus ``grid_idx`` and
        ``run_id``.
    """
    obs, context_col, params = _obs_and_params(cmodel, adata, context_col)
    fitted = nmp(cmodel.counts).reshape(-1).astype(float)
    if library_size_vec is not None:
        obs["library_size"] = library_size_vec
    elif len(fitted) == adata.n_obs:
        obs["library_size"] = fitted
    else:
        obs["library_size"] = sr.check_library_size_fallback(
            adata, layer=layer_to_use, context="simulate_technical_grid"
        )

    n = n_cells_per_gridpoint

    def twins(cells_of_context):
        library = cells_of_context["library_size"].values
        for k, phase in enumerate(np.linspace(0, 2 * np.pi, n_grid, endpoint=False)):
            for run in range(n_sim_runs):
                lib = np.random.choice(library, size=n)
                yield Population(f"grid{k}_run{run}", phase, np.full(n, phase), lib)

    _set_seed(seed_sim)
    tables = []
    for context, cells in obs.groupby(context_col, sort=False):
        print(f"Simulating technical grid for context: {context}")
        tables.append(
            simulate_and_infer(
                cmodel, params[context], twins(cells), context, device,
                cell_chunk=posterior_cell_chunk,
            )
        )
    df = pd.concat(tables, ignore_index=True).rename(columns={"ext_time": "grid_phase"})
    df["grid_idx"] = df["sample_name"].str.extract(r"grid(\d+)_", expand=False).astype(int)
    df["run_id"] = df["sample_name"].str.extract(r"(run\d+)$", expand=False)
    return df
