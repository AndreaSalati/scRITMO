"""The Von Mises prior on the gene phases (``k_beta``) counts once over all cells."""

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from scritmo.ml import Scritmo
from scritmo.ml.bayes import LogPosterior, Priors
from scritmo.ml.utils import assemble_mp

sys.path.insert(0, str(Path(__file__).parent / "regression"))
from cases import depth_vec, genes, sim_adata  # noqa: E402


def built(ad, k_beta=2.0, n_theta=24):
    y, mp = assemble_mp(ad, genes(), None, counts=depth_vec(ad), n_theta=n_theta, device="cpu")
    mp["k_beta"], mp["phi_init"] = k_beta, genes()["phase"].values + 0.4
    return Scritmo(mp, y), y


def phase_gradient(model, y, batch_size):
    """Gradient on the phases summed over the minibatches of one epoch."""
    n = y.shape[1]
    for i in range(0, n, batch_size):
        cells = torch.arange(i, min(i + batch_size, n))
        model(y[:1, cells], indices=cells, prior_weight=len(cells) / n).backward()
    return model.acrophase.grad


@pytest.mark.parametrize("n_theta", [24, 60])
@pytest.mark.parametrize("batch_size", [40, 10_000])
def test_prior_counts_once(n_theta, batch_size):
    ad = sim_adata()
    with_prior = phase_gradient(*built(ad, 2.0, n_theta), batch_size)
    without = phase_gradient(*built(ad, None, n_theta), batch_size)
    # - d/dphi [k cos(phi - template)] at 0.4 rad from the template
    expected = torch.full_like(without, 2.0 * np.sin(0.4))
    torch.testing.assert_close(with_prior - without, expected, atol=2e-2, rtol=0)


def test_same_phase_prior_as_the_bayesian_engines():
    """Along the phases, the loss and the log posterior of SVI and NUTS differ by a constant."""
    model, y = built(sim_adata())
    target = LogPosterior(model, y, Priors(k_phase=2.0), template_phase=genes()["phase"].values)
    phases = slice(*np.cumsum([int(np.prod(s)) for s in target.shapes.values()])[[1, 2]])
    assert list(target.shapes)[2] == "acrophase"
    _, grad = target.value_and_grad(target.start)
    model(y).backward()
    torch.testing.assert_close(-model.acrophase.grad, grad[phases], atol=1e-2, rtol=1e-3)


def test_training_passes_the_share_of_cells(monkeypatch):
    seen, forward = [], Scritmo.forward
    monkeypatch.setattr(Scritmo, "forward", lambda self, *a, **k: (
        seen.append(k["prior_weight"]), forward(self, *a, **k))[1])
    ad = sim_adata()
    Scritmo(k_beta=2.0, device="cpu").fit(ad, genes(), counts=depth_vec(ad), n_epochs=1,
                                          batch_size=ad.n_obs // 4)
    assert len(seen) == 4
    assert sum(seen) == pytest.approx(1.0, abs=0.02)


def test_legacy_prior(monkeypatch):
    """The published strength: n_theta times the prior, in every minibatch."""
    ad = sim_adata()
    monkeypatch.setattr(Scritmo, "legacy_phase_prior", True)
    with_prior = phase_gradient(*built(ad, 2.0), ad.n_obs // 2)
    without = phase_gradient(*built(ad, None), ad.n_obs // 2)
    expected = torch.full_like(without, 2 * 1 * 2.0 * np.sin(0.4))  # 2 batches, 1 row of counts
    ratio = (with_prior - without) / expected
    torch.testing.assert_close(ratio, torch.full_like(ratio, 24.0), atol=0.1, rtol=0)


def test_models_remember_their_prior(monkeypatch):
    ad = sim_adata()
    new, _ = built(ad)
    assert pickle.loads(pickle.dumps(new)).legacy_phase_prior is False
    state = new.__getstate__() if hasattr(new, "__getstate__") else dict(new.__dict__)
    state = dict(state)
    del state["legacy_phase_prior"]  # a model saved before the correction
    old = Scritmo.__new__(Scritmo)
    old.__setstate__(state)
    assert old.legacy_phase_prior is True
    old.fit(ad, genes(), counts=depth_vec(ad), n_epochs=1)  # a new fit is a new model
    assert old.legacy_phase_prior is False
