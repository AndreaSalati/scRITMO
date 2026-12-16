"""
What is done with the draws of the gene parameters.

Every draw is one complete gene table. A result that depends on the gene parameters is
computed once per draw, never from their averages.

The shared shift: all gene phases can move together if the cells move with them, and only
the prior limits it. It says where zero is on the clock, not how cells differ, so it is
removed before cells are averaged over draws and reported as one number,
``GeneDraws.shift_sd_h``.
"""

import copy
import warnings

import numpy as np
import pandas as pd
import torch

from scritmo import compute_posterior_mode, compute_posterior_statistics, rh

from ..model import parameters as par
from ..utils import nmp, resolve_device

SHIFT_CELLS = 2000  # cells used to measure the shift of a draw


def _circ_mean(x, axis=0):
    return np.angle(np.mean(np.exp(1j * x), axis=axis))


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


class GeneDraws:
    """
    Draws from the posterior of the gene parameters, in the model's own form.

    Attributes:
        values: ``{parameter name: [n_draws, ...]}``, numpy.
        engine, info: The engine and its diagnostics.
        shift: Shared shift of each draw against the mean parameters, radians.
        genes: Gene names.
    """

    def __init__(self, values, genes, engine, info):
        self.values, self.genes = dict(values), np.asarray(genes)
        if "acrophase" in values:  # within half a turn of their mean
            centre = _circ_mean(values["acrophase"])
            self.values["acrophase"] = centre + _wrap(values["acrophase"] - centre)
        self.engine, self.info = engine, info
        self.shift = np.zeros(len(self))

    def __len__(self):
        return len(next(iter(self.values.values())))

    def __repr__(self):
        return f"GeneDraws({len(self)} draws of {len(self.genes)} genes, {self.engine})"

    @property
    def shift_sd_h(self):
        """SD of the shared shift, hours."""
        return float(np.std(self.shift) * rh)

    def mean(self):
        """Mean of every parameter over the draws (circular for the phases)."""
        return {
            n: _circ_mean(x) if n == "acrophase" else x.mean(0)
            for n, x in self.values.items()
        }

    def thin(self, n):
        """Indices of at most ``n`` draws, evenly spread."""
        return np.unique(np.linspace(0, len(self) - 1, min(n, len(self))).astype(int))

    def summary(self, model, level=0.95):
        """
        Gene table: mean, SD and interval of ``a_0``, ``amp``, ``phase`` and ``disp``.

        ``phase`` is in radians. ``phase_sd`` contains the shared shift,
        ``phase_sd_rel`` does not: it is the uncertainty relative to the other genes.
        """
        v = self.values
        amp = v.get("log_amp")
        if amp is not None:
            amp = nmp(par.amplitude(torch.tensor(amp), model.log_amp_fn, model.max_amp))
        disp = np.exp(v["log_disp"]) if "log_disp" in v else None
        q = [(1 - level) / 2, (1 + level) / 2]
        out = pd.DataFrame(index=pd.Index(self.genes, name="gene"))
        for name, x in (("a_0", v.get("m_g")), ("amp", amp), ("disp", disp)):
            if x is not None:
                lo, hi = np.quantile(x, q, axis=0)
                for k, val in (("", x.mean(0)), ("_sd", x.std(0)), ("_lo", lo), ("_hi", hi)):
                    out[name + k] = val  # one dispersion for all genes is repeated
        if "acrophase" in v:
            centre = _circ_mean(v["acrophase"])
            d = _wrap(v["acrophase"] - centre)
            lo, hi = np.quantile(d, q, axis=0)
            out["phase"] = centre % (2 * np.pi)
            out["phase_sd"] = d.std(0)
            out["phase_lo"], out["phase_hi"] = centre + lo, centre + hi
            out["phase_sd_rel"] = _wrap(d - self.shift[:, None]).std(0)
        return out


def set_parameters(model, values):
    """Write parameter values (numpy or tensors) into ``model``."""
    with torch.no_grad():
        for name, x in values.items():
            p = getattr(model, name)
            p.copy_(torch.as_tensor(x, dtype=p.dtype, device=p.device))
    model.disp = nmp(model.log_disp.exp())


def _copy_without_draws(model):
    draws = model.__dict__.pop("draws_", None)
    try:
        return copy.deepcopy(model)
    finally:
        if draws is not None:
            model.draws_ = draws


def measure_shift(model, draws, y, counts, n_theta=100, cell_chunk=None):
    """Fill ``draws.shift``: how far each draw turns the cells from where ``model`` has them."""
    if model.phase_range is not None or model.batch_mode or "acrophase" not in draws.values:
        return  # the cell prior or the fixed gene phases already hold the zero
    cells = torch.linspace(0, y.shape[1] - 1, min(SHIFT_CELLS, y.shape[1])).long()
    y, counts = y[:1][:, cells.to(y.device)], counts[cells.to(counts.device)]
    work = _copy_without_draws(model)
    grid = np.arange(n_theta) * 2 * np.pi / n_theta

    def resultant():
        p = work.get_phase_posteriors(
            y, counts=counts, n_theta=n_theta, cell_chunk=cell_chunk
        )
        return np.exp(1j * grid) @ (p / p.sum(0))

    reference = resultant()
    for i in range(len(draws)):
        set_parameters(work, {n: x[i] for n, x in draws.values.items()})
        # cells with a sharp posterior say most about the shift
        draws.shift[i] = np.angle(np.sum(resultant() * reference.conj()))


def cell_posteriors_over_draws(model, draws, y, counts, n_theta, n_draws=200,
                               cell_chunk=None):
    """
    Phase posterior of each cell, averaged over the draws with their shared shift removed.

    Returns:
        ``(posterior [n_theta, cells], grid)``; ``grid`` as in ``posterior_grid``.
    """
    work, total = _copy_without_draws(model), 0.0
    use = draws.thin(n_draws)
    for i in use:
        values = {n: x[i] for n, x in draws.values.items()}
        if "acrophase" in values:
            values["acrophase"] = values["acrophase"] - draws.shift[i]
        set_parameters(work, values)
        total = total + work.get_phase_posteriors(
            y, counts=counts, n_theta=n_theta, cell_chunk=cell_chunk
        )
    return total / len(use), model.posterior_grid(n_theta)


def phase_statistics(posterior, grid):
    """``post_*_c`` attributes of a model from cell posteriors."""
    mean, var, sd = compute_posterior_statistics(posterior, phi_x=grid)
    return dict(
        post_mean_c=mean, post_var_c=var, post_std_c=sd,
        post_mode_c=compute_posterior_mode(posterior, phi_x=grid),
    )


def desynchrony_over_draws(model, adata, *, n_draws=20, level=0.95, layer="spliced",
                           library_size_vec=None, device="cuda", n_theta=100,
                           posterior_cell_chunk=None, **kwargs):
    """
    The desynchrony table with the uncertainty of the gene parameters.

    For each of ``n_draws`` draws: infer the cells, run the twin, apply the estimator, all
    with that draw. ``kwargs`` are those of
    :func:`scritmo.ml.desync.estimate_phase_desynchrony`. The twin uses the same random
    numbers for every draw (``seed_sim``, default 0), so the interval shows the gene
    parameters and not the noise of the simulation. It does NOT contain the sampling noise
    of having few cells.

    Returns:
        ``(table, per_draw)``. ``table`` has one row per group: the median of every number
        over the draws, ``Bio_cSTD_lo`` and ``Bio_cSTD_hi``, and ``n_draws_ok``, the draws
        where Bio_cSTD exists. ``per_draw`` holds all rows, with a column ``draw``.
    """
    from scritmo.library_size import library_size
    from ..desync.estimate import estimate_phase_desynchrony

    draws, device = model.draws_, resolve_device(device)
    kwargs.setdefault("seed_sim", 0)
    groups = kwargs.get("group_cols") or ["context", "sample_name"]
    lib = library_size(adata, library_size_vec, layer=layer, genes=model.genes,
                       fitted=model.counts, context="desynchrony")
    X = adata[:, list(model.genes)]
    X = X.X if layer is None else X.layers[layer]
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    y = torch.tensor(X, dtype=torch.float32, device=device)[None]
    counts = torch.tensor(np.asarray(lib, dtype=np.float32)[:, None], device=device)

    work = _copy_without_draws(model).to(device)
    work.dev = device
    work.__dict__.pop("params_g_inf", None)
    tables = []
    for i in draws.thin(n_draws):
        set_parameters(work, {n: x[i] for n, x in draws.values.items()})
        work.get_inferred_phases(
            y, counts=counts, n_theta=n_theta, cell_chunk=posterior_cell_chunk
        )
        table = estimate_phase_desynchrony(
            work, adata, layer=layer, library_size_vec=library_size_vec, device=device,
            posterior_cell_chunk=posterior_cell_chunk, **kwargs,
        )
        tables.append(table.assign(draw=i))
    per_draw = pd.concat(tables, ignore_index=True)

    by = per_draw.groupby(groups, sort=False)
    numbers = per_draw.select_dtypes("number").columns.drop("draw")
    out = by[list(numbers)].median()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out["Bio_cSTD_lo"] = by["Bio_cSTD"].quantile((1 - level) / 2)
        out["Bio_cSTD_hi"] = by["Bio_cSTD"].quantile((1 + level) / 2)
    out["n_draws_ok"] = by["Bio_cSTD"].count()
    return out.reset_index(), per_draw
