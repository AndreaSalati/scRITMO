"""The Bayesian engines (scritmo.ml.bayes)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from scritmo.ml import Scritmo
from scritmo.ml.bayes import LogPosterior, Priors
from scritmo.ml.bayes.draws import GeneDraws, measure_shift
from scritmo.ml.model import likelihood as lik
from scritmo.ml.utils import assemble_mp

sys.path.insert(0, str(Path(__file__).parent / "regression"))
from cases import DEPTH, depth_vec, genes, sim_adata  # noqa: E402

SVI = dict(n_steps=200, n_draws=50)


def built(ad, **kw):
    lib = np.linspace(0.5, 1.5, ad.n_obs) * DEPTH
    y, mp = assemble_mp(ad, genes(), None, counts=lib, n_theta=24, device="cpu")
    mp["k_beta"] = None
    return Scritmo(mp, y, **kw), y


def fit(ad, engine="svi", options=None, **kw):
    return Scritmo(n_theta=24, device="cpu").fit(
        ad, genes(), counts=depth_vec(ad), engine=engine,
        engine_options=SVI if options is None else options, **kw)


@pytest.fixture(scope="module")
def fitted():
    ad = sim_adata()
    return ad, fit(ad)


# ---------------------------------------------------------------- log posterior


def test_nb_log_prob_is_the_distribution_of_the_model():
    y = torch.poisson(torch.full((1, 5, 3), 4.0))
    E, disp, n = torch.randn(7, 5, 3) - 6, torch.tensor([0.05, 0.5, 2.0]), torch.full((5, 1), 1e3)
    torch.testing.assert_close(
        lik.nb_log_prob(y, E, disp, n),
        lik.count_distribution("nb", E, disp, n).log_prob(y), atol=1e-4, rtol=1e-4)


def test_nb_log_prob_tends_to_poisson():
    y, E, n = torch.arange(8.0)[None, :, None], torch.zeros(1, 1, 1), torch.full((8, 1), 3.0)
    torch.testing.assert_close(
        lik.nb_log_prob(y, E, torch.tensor([1e-7]), n),
        torch.distributions.Poisson(3.0).log_prob(y), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("kw", [{}, dict(noise_model="poisson"), dict(fix_disp_val=None)])
def test_likelihood_is_the_one_of_the_mle(kw):
    model, y = built(sim_adata(), **kw)
    target = LogPosterior(model, y)
    ll = target.log_likelihood(target.start, slice(None)).sum()
    torch.testing.assert_close(ll, -model(y), rtol=1e-5, atol=0.1)


@pytest.mark.parametrize("log_amp_fn", ["logit", "log"])
def test_prior_is_the_stated_density(log_amp_fn):
    """Against the densities written out in a_0, amp, phase and log disp."""
    model, y = built(sim_adata(), log_amp_fn=log_amp_fn)
    target, pr = LogPosterior(model, y), Priors()
    D = torch.distributions

    def stated(v):
        p = target.split(v)
        raw = p["log_amp"].clone().requires_grad_()
        amp = model.max_amp * torch.sigmoid(raw) if log_amp_fn == "logit" else raw.exp()
        jac = torch.autograd.grad(amp.sum(), raw)[0]
        return (D.Normal(target.mesor_0, pr.mesor_sd).log_prob(p["m_g"]).sum()
                + (D.HalfNormal(pr.amp_sd).log_prob(amp) + jac.log()).sum()
                + D.VonMises(target.phase_0, pr.k_phase).log_prob(p["acrophase"]).sum()
                + D.Normal(pr.log_disp_mean, pr.log_disp_sd).log_prob(p["log_disp"]).sum())

    a, b = target.start, target.start + 0.3 * torch.randn_like(target.start)
    torch.testing.assert_close(target.log_prior(a) - target.log_prior(b),
                               (stated(a) - stated(b)).detach(), atol=1e-3, rtol=1e-4)


def test_chunks_and_minibatches_agree_with_the_whole():
    model, y = built(sim_adata())
    whole, parts = LogPosterior(model, y), LogPosterior(model, y, cell_chunk=70)
    v = whole.start
    for a, b in zip(whole.value_and_grad(v), parts.value_and_grad(v)):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-2)
    torch.manual_seed(0)
    batches = torch.stack([whole.minibatch(v, 60).detach() for _ in range(400)])
    assert abs(batches.mean() - whole(v)) < 4 * batches.std() / 20


# ---------------------------------------------------------------- results


def test_svi_fit(fitted):
    ad, m = fitted
    s = m.params_summary_
    assert len(m.draws_) == 50 and list(s.index) == list(m.params_.index)
    assert (s.filter(like="_sd") > 0).all().all()
    assert (s["phase_sd_rel"] <= s["phase_sd"] * 1.05).all()
    assert m.phases_.shape == (ad.n_obs,) and np.isfinite(m.phases_std_).all()
    np.testing.assert_allclose(m.params_["a_0"], s["a_0"], rtol=1e-5)


def test_one_dispersion_for_all_genes():
    ad = sim_adata()
    m = Scritmo(n_theta=24, device="cpu", fix_disp_val=None).fit(
        ad, genes(), counts=depth_vec(ad), engine="svi", engine_options=SVI)
    assert m.params_summary_["disp"].nunique() == 1


def test_same_seed_same_draws(fitted):
    ad, m = fitted
    np.testing.assert_array_equal(fit(ad).draws_.values["m_g"], m.draws_.values["m_g"])


def test_predict_uses_the_draws(fitted):
    ad, m = fitted
    p = m.predict(ad, counts=depth_vec(ad), n_theta=24)
    np.testing.assert_allclose(p["phase_std"], m.phases_std_, rtol=1e-3)


def test_shared_shift_is_found_and_removed(fitted):
    """Draws that differ only by a turn of every gene phase leave the cells where they are."""
    from scritmo.ml.bayes.draws import cell_posteriors_over_draws, set_parameters, _copy_without_draws

    ad, m = fitted
    one, turn = m.draws_.mean(), np.array([-0.6, 0.0, 0.4])
    values = {n: np.stack([x] * 3) for n, x in one.items()}
    values["acrophase"] = values["acrophase"] + turn[:, None]
    draws = GeneDraws(values, m.genes, "svi", {})
    work = _copy_without_draws(m)
    set_parameters(work, one)
    y = torch.tensor(np.asarray(ad.layers["spliced"]), dtype=torch.float32)[None]
    measure_shift(work, draws, y, work.counts)
    np.testing.assert_allclose(draws.shift, turn, atol=0.01)
    mean, _ = cell_posteriors_over_draws(work, draws, y, work.counts, 100)
    single = work.get_phase_posteriors(y, counts=work.counts, n_theta=100)
    assert np.abs(mean - single).max() < 0.02 * single.max()


@pytest.mark.parametrize("method", ["subtraction", "grid", "hierarchical"])
def test_desynchrony_per_draw(fitted, method):
    ad, m = fitted
    df = m.desynchrony(ad, sample_key="sample_name", ext_time_key="ZTmod", method=method,
                       n_draws=3, n_sim_runs=1, n_grid=12, n_cells_per_gridpoint=200,
                       device="cpu")
    assert len(df) == 4 and m.desync_draws_["draw"].nunique() == 3
    ok = df["n_draws_ok"] > 0
    assert (df["Bio_cSTD_lo"] <= df["Bio_cSTD"])[ok].all()
    assert (df["Bio_cSTD"] <= df["Bio_cSTD_hi"])[ok].all()


def test_nuts():
    pytest.importorskip("pyro")
    m = fit(sim_adata(n_cells=80), "nuts",
            dict(n_draws=40, n_warmup=20, n_chains=2, show_progress=False))
    assert len(m.draws_) == 40 and set(m.draws_.info) == {"max_rhat", "min_ess", "n_divergent"}


def test_refusals():
    ad = sim_adata()
    with pytest.raises(ValueError, match="Unknown engine"):
        fit(ad, "advi")
    with pytest.raises(NotImplementedError, match="known cell phases"):
        fit(ad, fixed_cell_phases=ad.obs["true_phase"].values)


def test_refit_with_mle_forgets_the_draws(fitted):
    ad, _ = fitted
    m = fit(ad)
    m.fit(ad, genes(), counts=depth_vec(ad), n_epochs=1)
    assert not hasattr(m, "draws_")
