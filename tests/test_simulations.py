"""Behaviour of the simulation functions that the stored regression cases do not cover."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from scritmo import rh
from scritmo.ml.simulations.generate import draw_counts, draw_phases
from scritmo.ml.simulations.simulations import (
    generate_phases,
    get_simulation_results,
    simulate_data,
)
from scritmo.ml.simulations.utils import results_to_df

sys.path.insert(0, str(Path(__file__).parent / "regression"))
from cases import genes  # noqa: E402


@pytest.mark.parametrize("n", [3, 4, 8])
def test_generate_phases_covers_the_cycle(n):
    np.testing.assert_allclose(
        np.unique(generate_phases(4 * n, n)) * rh, np.arange(n) * 24 / n, atol=1e-5)


def test_cells_not_divisible_by_populations():
    mp, data_c, phi, pop = simulate_data(
        n_cells=100, n_pop=12, population_kappa=5.0, genes_parameters=genes(), device="cpu")
    assert data_c.shape[1] == len(phi) == len(pop) == len(mp["counts"]) == 96


def test_results_to_df_says_when_it_returns_untrained_phases():
    res = [get_simulation_results(n_cells=64, genes_parameters=genes(), device="cpu",
                                  seq_depth=10_000, n_epochs=1)]
    with pytest.warns(UserWarning, match="BEFORE training"):
        default = results_to_df(res)
    assert default.equals(results_to_df(res, trained=False))


def test_populations_need_a_number():
    with pytest.raises(ValueError, match="n_pop"):
        draw_phases(10, kappa=3.0)


def test_unknown_noise_model():
    with pytest.raises(NotImplementedError):
        draw_counts(genes(), torch.zeros(3), 1e4, noise_model="gaussian")


def test_mean_of_counts():
    torch.manual_seed(0)
    par, phase = genes(), 1.3
    y = draw_counts(par, np.full(40_000, phase), 2e4, dispersion=0.05)
    mean = 2e4 * np.exp(par.a_0 + par.a_1 * np.cos(phase) + par.b_1 * np.sin(phase))
    np.testing.assert_allclose(y.mean(0), mean, rtol=0.03)
