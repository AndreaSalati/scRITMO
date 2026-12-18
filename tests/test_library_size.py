"""The library size must be the genome wide one at every entry point (scritmo.library_size)."""

import sys
from pathlib import Path

import anndata
import numpy as np
import pytest

from scritmo import glm_gene_fit
from scritmo.library_size import MIN_GENOME_GENES, layer_sum, library_size
from scritmo.ml import warmup_and_train
from scritmo.ml.simulations import pipeline

sys.path.insert(0, str(Path(__file__).parent / "regression"))
from cases import DEPTH, depth_vec, genes, oracle, sim_adata  # noqa: E402


@pytest.fixture(scope="module")
def ad():
    return sim_adata()


@pytest.fixture(scope="module")
def model(ad):
    return oracle(ad)


def fit(ad, **kw):
    return warmup_and_train(ad, genes().copy(), n_epochs=1, device="cpu", **kw)[0]


@pytest.mark.parametrize("init_mean", [True, False])
def test_fit_refuses_the_panel_sum(ad, init_mean):
    with pytest.raises(ValueError, match="no library size was given"):
        fit(ad, init_mean=init_mean)
    with pytest.raises(ValueError, match="sum over a gene panel"):
        fit(ad, counts=layer_sum(ad, "spliced"), init_mean=init_mean)


def test_other_entry_points_refuse_the_panel_sum(ad, model):
    panel = layer_sum(ad, "spliced")
    new = ad[:100].copy()
    for call in (
        lambda: glm_gene_fit(ad, ad.obs["true_phase"].values, n_jobs=1),
        lambda: model.predict(new),
        lambda: model.predict(new, counts=panel[:100]),
        lambda: model.fit_null_model(ad, layer="spliced", counts=panel),
        lambda: model.rhythmic_evidence_per_cell(ad, layer="spliced", counts=panel),
        lambda: model.simulate_cell_populations(
            ad, ext_time_label="ZTmod", library_size_vec=panel, device="cpu"),
        lambda: model.simulate_technical_grid(ad, library_size_vec=panel, device="cpu"),
        lambda: pipeline.infer_phases(ad, genes(), constant_offset=False, device="cpu"),
    ):
        with pytest.raises(ValueError, match="library size"):
            call()


@pytest.mark.parametrize("method", ["subtraction", "grid", "hierarchical"])
def test_every_estimator_uses_the_library_of_the_fit(ad, model, method):
    kw = dict(sigma_tech_method=method, n_sim_runs=2, seed_sim=1, device="cpu",
              n_cells=50, n_grid=6, n_cells_per_gridpoint=50)
    default = pipeline.estimate_desync(model, ad.copy(), **kw)
    given = pipeline.estimate_desync(model, ad.copy(), library_size_vec=depth_vec(ad), **kw)
    np.testing.assert_array_equal(default["Bio_cSTD"], given["Bio_cSTD"])
    np.testing.assert_array_equal(default["Technical_cSTD"], given["Technical_cSTD"])


def test_twin_on_another_scale_is_refused(ad, model):
    with pytest.raises(ValueError, match="another scale"):
        model.simulate_technical_grid(ad, library_size_vec=10 * depth_vec(ad), device="cpu")


def test_whole_genome_is_summed():
    X = np.ones((3, MIN_GENOME_GENES), dtype=np.float32)
    genome = anndata.AnnData(X)
    np.testing.assert_array_equal(library_size(genome), MIN_GENOME_GENES)
    with pytest.raises(ValueError, match="no library size was given"):
        library_size(genome[:, 1:])


def test_wrong_vectors(ad):
    with pytest.raises(ValueError, match="library sizes for"):
        library_size(ad, np.ones(3))
    with pytest.raises(ValueError, match="finite"):
        library_size(ad, np.full(ad.n_obs, np.nan))


def test_simulated_adata_carries_the_depth(ad):
    assert (ad.obs["counts"] == DEPTH).all()


def test_genes_missing_from_the_data_are_still_dropped(ad):
    m = warmup_and_train(ad[:, 1:].copy(), genes().copy(), n_epochs=1, device="cpu",
                         counts=depth_vec(ad), weights_g=np.arange(1.0, 11.0),
                         phi_init=np.arange(10) / 10, fix_phase=True)[0]
    assert list(m.genes) == list(ad.var_names[1:])
    np.testing.assert_array_equal(m.weights_g.numpy(), np.arange(2.0, 11.0))
    np.testing.assert_allclose(m.acrophase.numpy(), np.arange(1, 10) / 10)


def test_gaussian_fit_needs_no_library_size():
    """A measured intensity, such as a fluorescence, is not a count."""
    import anndata
    import scritmo as sr

    phase = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    ad = anndata.AnnData((10 + np.cos(phase - 1)).reshape(-1, 1))
    ad.var_names = ["venus"]
    fit = sr.glm_gene_fit(ad, phases=phase, genes=["venus"], layer=None, n_jobs=1,
                          noise_model="gaussian")
    assert fit.loc["venus", "phase"] == pytest.approx(1, abs=1e-3)
    with pytest.raises(ValueError, match="library size"):
        sr.glm_gene_fit(ad, phases=phase, genes=["venus"], layer=None, n_jobs=1)
