"""
Helpers around simulations: reading time labels, splitting cells into replicates, and
the result tables of the old drivers in :mod:`.simulations`.
"""

import warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import circmean, circstd

import scritmo as sr
from scritmo import rh, w

from ...circular.von_mises import (  # noqa: F401  (old scripts take these from here)
    circular_std,
    circular_std2kappa,
    kappa2circular_std,
)
from ..utils import df2dict


# ---------------------------------------------------------------- cell annotation


def get_ext_time(ext_time_unformatted, period=24, convert_rad=True):
    """
    Times of a Series as numbers within one period, in radians or (``convert_rad=False``)
    in hours. Labels such as "ZT6" are reduced to their first number, with a warning.
    """
    try:
        time = ext_time_unformatted.astype(float)
    except ValueError:
        warnings.warn("Time labels are not numbers: using the first number in each label.")
        time = (
            ext_time_unformatted.astype(str)
            .str.extract(r"(\d+(?:\.\d+)?)", expand=False)
            .astype(float)
        )
        if time.isna().any():
            raise ValueError("Could not extract a number from some of the time labels.")
    time = (time % period).values
    return time / period * (2 * np.pi) if convert_rad else time


def assign_replicates(
    obs: pd.DataFrame, group_by_cols: list, n_replicates: int, seed: int = 42
) -> pd.Series:
    """
    Split each group of cells at random into ``n_replicates`` parts of (nearly) equal size.

    Returns the part (0 to ``n_replicates`` - 1) of each cell. Reproducible: it uses its
    own generator, seeded with ``seed``.
    """
    rng = np.random.RandomState(seed)
    replicate = pd.Series(index=obs.index, dtype=int)
    for _, group in obs.groupby(group_by_cols):
        shuffled = rng.permutation(group.index)
        replicate.loc[shuffled] = np.arange(len(shuffled)) % n_replicates
    return replicate


# ---------------------------------------------------------------- old drivers


def assemble_mp_simulation(data, counts, labels, params_g_init, use_data_mean=True):
    """
    The ``mp`` dict of ``Scritmo(mp, y)`` for simulated counts.

    ``use_data_mean`` adds the mean log expression of each gene to ``params_g_init`` (in
    place) as column ``m_g``. The model does not use it.
    """
    mp = {k: torch.tensor(v).float() for k, v in df2dict(params_g_init).items()}
    if use_data_mean:
        params_g_init["m_g"] = np.log(data / counts[:, None] + 1e-6).mean(0)
    mp["params_g"] = params_g_init
    mp["counts"] = torch.tensor(counts[:, None])
    mp["context"] = np.array(labels)
    return mp


def results_to_df(results, trained=None):
    """
    One row per cell from a list of :func:`.simulations.get_simulation_results`.

    ``trained`` picks the phases inferred before (False) or after (True) training. If it
    is left out, those BEFORE training are returned, as always, with a warning when there
    are trained ones. Posterior columns are in hours, ``true_phase`` in radians.
    """
    if trained is None and any(res["res_trained"] is not None for res in results):
        warnings.warn(
            "results_to_df returns the phases inferred BEFORE training; pass trained=True "
            "for those after training, or trained=False to silence this.",
            stacklevel=2,
        )
    key = "res_trained" if trained else "res_not_trained"
    df = pd.concat(
        [
            pd.DataFrame(
                {
                    "cad": res[key]["cad"],
                    "seq_depth": res["seq_depth"],
                    "circadian_counts": res["circadian_counts"],
                    "true_phase": res["phi_sim"],
                    "posterior_std": res[key]["post_std_c"],
                    "mean_posterior_phase": res[key]["post_mean_c"] * rh,
                    "mode_posterior_phase": res[key]["post_mode_c"] * rh,
                    "population": np.nan if res["population"] is None else res["population"],
                }
            )
            for res in results
        ],
        ignore_index=True,
    )
    df["seq_depth"] = df["seq_depth"].astype("category")
    df["true_phase_binned"] = bin_true_phase(df["true_phase"])
    return df


def bin_true_phase(true_phase):
    """Centre (hours) of the one of 24 phase bins that each phase (radians) falls in."""
    bins = np.linspace(0, 2.01 * np.pi, 24 + 1)
    return pd.cut(true_phase, bins=bins, include_lowest=True).apply(lambda x: x.mid * rh)


def _by_depth_and_population(df_plot):
    """(depth, number of populations, population index, cells) of a results_to_df table."""
    n_pop = df_plot["population"].nunique()
    for depth in df_plot["seq_depth"].unique():
        for i in range(n_pop):
            own = (df_plot["population"] == str(i)) & (df_plot["seq_depth"] == depth)
            yield depth, n_pop, i, df_plot[own]


def get_df_var_inference(df_plot):
    """
    Spread of the inferred phases (posterior means) per depth and population, from their
    24 bin histogram. ``population_mean`` is the true one, in hours.
    See :func:`get_df_var_inference2` for the version without binning.
    """
    rows = []
    for depth, n_pop, i, cells in _by_depth_and_population(df_plot):
        pdf, _ = np.histogram(
            cells["mean_posterior_phase"].values, bins=24, range=(0, 24), density=True
        )
        rows.append(
            {
                "population_mean": np.linspace(0, 24, n_pop + 1)[i],
                "cStd": float(sr.compute_posterior_statistics(pdf)[2]),
                "seq_depth": str(depth),
            }
        )
    return pd.DataFrame(rows)


def get_df_var_inference2(df_plot, post_estimator="mean_posterior_phase"):
    """
    Circular mean and SD (radians) of the inferred (``inf_*``) and true (``sim_*``) phases,
    per depth and population. ``post_estimator`` is the column with the inferred phase.
    """
    rows = []
    for depth, _, i, cells in _by_depth_and_population(df_plot):
        inferred = cells[post_estimator].values * w
        true = cells["true_phase"].values
        rows.append(
            {
                "inf_population_mean": circmean(inferred),
                "inf_population_std": float(circstd(inferred)),
                "sim_population_mean": circmean(true),
                "sim_population_std": circstd(true),
                "seq_depth": str(depth),
                "population": str(i),
            }
        )
    return pd.DataFrame(rows)
