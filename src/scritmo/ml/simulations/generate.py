"""
The two random steps every simulation is made of.

1. :func:`draw_phases`: the true phase of each cell.
2. :func:`draw_counts`: the counts of each cell, given its phase and library size.

Nothing here knows about models or AnnData. :func:`.pipeline.simulate_adata` wraps the
result for fitting, :mod:`scritmo.ml.desync.technical_sim` uses it for the technical twin.
Both take their random numbers from the global numpy and torch generators.
"""

import numpy as np
import torch


def draw_phases(n_cells, n_pop=None, kappa=None):
    """
    True phases, in radians on [0, 2π).

    ===========  =========  ==================================================
    ``n_pop``    ``kappa``  phases
    ===========  =========  ==================================================
    None         None       ``n_cells`` even points over the cycle, no randomness
    given        None       ``n_pop`` synchronized populations, evenly spaced
    given        given      the same, each spread by a Von Mises(``kappa``)
    ===========  =========  ==================================================

    Populations have equal size: if ``n_pop`` does not divide ``n_cells``, the remainder
    is dropped.

    Returns:
        ``(phases, population)``: a float32 tensor and the population label of each cell
        ("0", "1", ...), or None without populations.
    """
    if n_pop is None:
        if kappa is not None:
            raise ValueError("n_pop must be specified when population_kappa is set.")
        return torch.linspace(0, 2 * np.pi, n_cells), None

    size = n_cells // n_pop
    means = torch.linspace(0, 2 * np.pi, n_pop + 1)[:-1]
    if kappa is None:
        phases = means.repeat_interleave(size)
    else:
        phases = torch.cat(
            [torch.distributions.VonMises(m, kappa).sample((size,)) for m in means]
        )
    population = [str(i) for i in range(n_pop) for _ in range(size)]
    return phases % (2 * np.pi), population


def draw_counts(
    params_g,
    phases,
    library_size,
    dispersion=0.1,
    noise_model="nb",
    intercept=None,
    amp_scale=None,
):
    """
    Counts of every cell and gene from the one harmonic model::

        log E[y_cg] = log(library_c) + a_0g + a_1g cos(phase_c) + b_1g sin(phase_c)

    Args:
        params_g: Gene table with columns ``a_0``, ``a_1``, ``b_1``.
        phases: True phase per cell, radians.
        library_size: Genome wide library size, one per cell or one for all. NOT the sum
            over the simulated genes: ``a_0`` is calibrated to the whole genome.
        dispersion: Negative binomial dispersion, one per gene or one for all.
        noise_model: "nb" or "poisson".
        intercept: Optional shift of the log mean, [cells, genes].
        amp_scale: Optional factor on the amplitudes, [cells, 1].

    Returns:
        Float tensor [cells, genes].
    """
    a_0, a_1, b_1 = (_float32(params_g[c].values) for c in ("a_0", "a_1", "b_1"))
    phases = _float32(phases).reshape(-1, 1)
    if amp_scale is not None:
        a_1, b_1 = amp_scale * a_1, amp_scale * b_1

    log_mean = a_1 * torch.cos(phases) + b_1 * torch.sin(phases) + a_0
    if intercept is not None:
        log_mean = log_mean + intercept
    mean = torch.exp(log_mean) * _float32(library_size).reshape(-1, 1)

    if noise_model == "poisson":
        return torch.distributions.Poisson(rate=mean).sample()
    if noise_model == "nb":
        disp = _float32(dispersion)
        prob = disp * mean / (1 + disp * mean)
        return torch.distributions.NegativeBinomial(1 / disp, prob).sample()
    raise NotImplementedError(f"Cannot simulate noise_model={noise_model!r}.")


def _float32(x):
    """``x`` as a float32 tensor; a tensor is passed through as it is."""
    return x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.float32)
