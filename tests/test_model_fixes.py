"""Bugs fixed in the core model after the published results."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import scritmo as sr
from scritmo.ml import Scritmo, warmup_and_train
from scritmo.ml.tools.genome_fit import _initialize_gene_params_wls
from scritmo.ml.simulations import pipeline

sys.path.insert(0, str(Path(__file__).parent / "regression"))
from cases import depth_vec, genes, oracle, sim_adata  # noqa: E402


def counts_of(ad):
    return torch.tensor(np.asarray(ad.layers["spliced"]), dtype=torch.float32)[None]


def test_squared_error_is_the_square_of_the_distance():
    x, y = np.array([0.0, 0.1, 1.0]), np.array([2.5, 6.2, 1.5])
    d = sr.circular_deviation(x, y, 2 * np.pi)
    np.testing.assert_allclose(sr.circular_square_error(x, y, 2 * np.pi), d**2)


@pytest.mark.parametrize("n_theta", [None, 24, 100])
def test_posterior_integrates_to_one(n_theta):
    ad = sim_adata()
    y = counts_of(ad).expand(24, -1, -1)
    p = oracle(ad).get_phase_posteriors(y, n_theta=n_theta)
    np.testing.assert_allclose(p.sum(0) * 2 * np.pi / len(p), 1, rtol=1e-5)


def test_new_cells_on_a_finer_grid_leave_the_model_grid_alone():
    ad = sim_adata()
    m, y = oracle(ad), counts_of(ad)[:, :50].expand(24, -1, -1)
    c = torch.full((50, 1), 1e4)
    first = m.get_phase_posteriors(y, counts=c)
    m = oracle(ad)
    m.get_phase_posteriors(y, counts=c, n_theta=100)
    np.testing.assert_array_equal(m.get_phase_posteriors(y, counts=c), first)


def test_null_model_with_one_dispersion_for_all_genes():
    ad = sim_adata()
    m = warmup_and_train(ad, genes().copy(), n_epochs=1, fix_disp_val=None,
                         counts=depth_vec(ad), device="cpu")[0]
    assert len(m.fit_null_model(ad, layer="spliced")) == m.Ng


def test_two_harmonics_are_refused():
    par = genes().copy()
    par["a_2"], par["b_2"] = 0.0, 0.0
    with pytest.raises(NotImplementedError, match="harmonic"):
        Scritmo.from_params_g(par)


def test_desynchrony_keeps_an_existing_context_column():
    ad = sim_adata()
    model = oracle(ad)
    ad.obs["context"] = np.where(np.arange(ad.n_obs) % 2, "a", "b")
    before = ad.obs["context"].copy()
    model.desynchrony(ad, sample_key="sample_name", ext_time_key="ZTmod",
                      n_sim_runs=1, device="cpu")
    assert (ad.obs["context"] == before).all()


def test_genome_fit_start_is_the_weighted_regression():
    """The start values, against one gene at a time."""
    torch.manual_seed(0)
    n, nx = 200, 24
    phi = torch.arange(nx) * 2 * torch.pi / nx
    post = torch.rand(nx, n) ** 6
    post = post / post.sum(0)
    y = torch.poisson(torch.full((n, 3), 4.0))
    lib = torch.full((n, 1), 1e3)
    m = oracle(sim_adata())
    got = _initialize_gene_params_wls(m, y, post, phi, lib)
    c = torch.atan2((post * phi.sin()[:, None]).sum(0), (post * phi.cos()[:, None]).sum(0))
    w = 1 / (1 - (post * torch.log(post + 1e-10)).sum(0))
    X = torch.stack([torch.ones(n), c.cos(), c.sin()], 1).double().numpy()
    Y = torch.log(y / 1e3 + 1e-6).double().numpy()
    sw = np.sqrt(w.numpy())[:, None]
    beta = np.linalg.lstsq(X * sw, Y * sw, rcond=None)[0]
    np.testing.assert_allclose(got["m_g"].detach(), beta[0], atol=1e-3)
    np.testing.assert_allclose(got["acrophase"].detach(), np.arctan2(beta[2], beta[1]), atol=1e-2)


@pytest.mark.parametrize("method", ["subtraction", "grid", "hierarchical"])
def test_replicates_have_a_value(method):
    ad = sim_adata()
    df = pipeline.estimate_desync(oracle(ad), ad, sigma_tech_method=method, n_sim_runs=1,
                                  n_replicates_real=2, n_grid=12, seed_sim=0, device="cpu",
                                  clamp_bio_variance=True)
    assert len(df) == 8 and df["Technical_cSTD"].notna().any()
