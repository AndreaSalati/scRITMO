"""
Rebuild the published result files of context_repo with today's code.

    pytest tests/regression/test_paper.py -m paper     # no training, needs the data
    pytest tests/regression/test_paper.py -m slow      # retrains Fig 1 simulations

context_repo is looked for next to this repo, or at $SCRITMO_CONTEXT_REPO. Nothing is
written there. Preprocessing and settings are imported from its experiment scripts.

Three levels of agreement:
- phases, MAE, Data_cSTD: no randomness, must match the file;
- runs that had a seed (grid estimator, smFISH twin, Fig 1 simulations): must match
  too. They ran on the GPU, whose random numbers differ from the CPU ones, so these
  tests need CUDA. They ran with torch 2.4 (conda env "torch"), where the agreement is
  strict; other versions round differently and get a little room (PAPER_TORCH);
- the published twin of the mammal and Drosophila runs had no seed: compared within the
  Monte Carlo error of the 20 twin runs.
"""

import os
import pickle
import sys
from functools import lru_cache

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import torch

import scritmo as sr
from scritmo import rh, w
from scritmo.ml.analysis_utils import create_results_dataframe
from scritmo.ml.utils import assemble_mp

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("SCRITMO_CONTEXT_REPO",
                      os.path.abspath(os.path.join(HERE, "../../../context_repo")))
EXP = os.path.join(REPO, "experiments")
RESULTS = os.path.join(REPO, "results")

PAPER_TORCH = torch.__version__.startswith("2.4.")  # the version the paper ran with

needs_repo = pytest.mark.skipif(not os.path.isdir(EXP), reason="context_repo not found")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
paper = [pytest.mark.paper, needs_repo]
pytestmark = pytest.mark.filterwarnings("ignore")

if os.path.isdir(EXP):
    sys.path[:0] = [EXP, os.path.join(EXP, "vector_form")]


# ---------------------------------------------------------------- helpers


def same(new, old, atol=2e-6, what=""):
    new, old = np.asarray(new, float), np.asarray(old, float)
    assert new.shape == old.shape, what
    np.testing.assert_allclose(new, old, rtol=0, atol=atol, equal_nan=True, err_msg=what)


def same_phase(new, old, atol=2e-6, what=""):
    """Like ``same`` for angles in radians: 0 and 2 pi are equal."""
    d = np.asarray(new, float) - np.asarray(old, float)
    same((d + np.pi) % (2 * np.pi) - np.pi, np.zeros(len(d)), atol, what)


def result(*path, **kw):
    return pd.read_csv(os.path.join(RESULTS, *path), **kw)


@lru_cache(maxsize=None)
def models(*path):
    with open(os.path.join(RESULTS, *path), "rb") as f:
        return pickle.load(f)


def counts_of(adata, genes):
    X = adata[:, list(genes)].layers["spliced"]
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    return torch.tensor(X, dtype=torch.float32).unsqueeze(0)


def redo_posterior(model, adata, n_theta=100):
    """Phases from the stored gene parameters and the raw counts."""
    model.get_inferred_phases(counts_of(adata, model.genes), counts=model.counts,
                              n_theta=n_theta, cell_chunk=2000)


# ---------------------------------------------------------------- mammal, Drosophila

DATASETS = {  # name: (folder, file stem, context column)
    "ccg": ("separate", "ccg_soft_nokillamps", "organ_ncelltype"),
    "big": ("separate", "big_soft_nokillamps", "organ_ncelltype"),
    "dry": ("droso/separate", "dry_soft_nokillamps", "celltype_condition"),
}
CONTEXTS = [(ds, ct) for ds in DATASETS
            if os.path.exists(os.path.join(RESULTS, DATASETS[ds][0],
                                           DATASETS[ds][1] + "_cmodels.pkl"))
            for ct in models(DATASETS[ds][0], DATASETS[ds][1] + "_cmodels.pkl")]


@lru_cache(maxsize=1)
def mammal_data():
    import mammal_vector

    return mammal_vector.load_adata()


@lru_cache(maxsize=1)
def droso_data():
    import droso_vector

    return droso_vector.load_adata()


def context(ds, ct):
    """(model, cells, external phase, keyword arguments for the chunk size)"""
    folder, stem, col = DATASETS[ds]
    adata, phase = droso_data() if ds == "dry" else mammal_data()
    mask = (adata.obs[col] == ct).values
    model = models(folder, stem + "_cmodels.pkl")[ct]
    model.context_u = [str(model.context_u[0])]
    chunk = {}
    if ds != "dry":
        from mammal_separate import posterior_cell_chunk

        chunk = dict(posterior_cell_chunk=posterior_cell_chunk(model.Ng, n_theta=100))
    return model, adata[mask].copy(), phase[mask], chunk


def published(ds, ct, kind):
    folder, stem, _ = DATASETS[ds]
    if kind == "vector":
        sub = "droso" if ds == "dry" else "mammal"
        df = result("vector_form", sub, f"{stem}_desync_vector.csv", index_col=0)
    else:
        df = result(folder, f"{stem}_{kind}.csv", index_col=0)
    return df[df.context == ct]


@pytest.mark.parametrize("ds,ct", CONTEXTS)
class TestRealData:
    pytestmark = paper

    def test_phases(self, ds, ct):
        model, cells, phase, _ = context(ds, ct)
        old = published(ds, ct, "run")
        redo_posterior(model, cells)
        new = create_results_dataframe(model, adata=cells, ext_phase=phase,
                                       context_col=DATASETS[ds][2])
        assert list(new.index) == list(old.index.astype(new.index.dtype))
        same_phase(new.post_mode, old.post_mode, what="mode")
        same_phase(new.post_mean, old.post_mean, what="mean")
        same(new.post_std_c, old.post_std_c, what="SD")
        same(new.MAE, old.MAE, atol=1e-5, what="MAE")

    def test_gene_parameters(self, ds, ct):
        if ds == "dry":
            pytest.skip("no parameter file for Drosophila")
        model = models(DATASETS[ds][0], DATASETS[ds][1] + "_cmodels.pkl")[ct]
        old = models("separate", f"params_{DATASETS[ds][1]}.pkl")[ct]
        new = model.get_parameter_dataframe()
        assert list(new.index) == list(old.index)
        for col in ("a_0", "a_1", "b_1", "amp", "disp"):
            same(new[col], old[col], what=col)
        same_phase(new["phase"], old["phase"], what="phase")

    def test_twin_within_monte_carlo_error(self, ds, ct):
        model, cells, phase, chunk = context(ds, ct)
        old = published(ds, ct, "desync_run").set_index(
            published(ds, ct, "desync_run").sample_name.astype(str))
        col = DATASETS[ds][2]
        kw = dict(context_col=col, n_sim_runs=20, seed_sim=1, **chunk)
        new = model.estimate_phase_desynchrony(adata=cells, ext_phase=phase, **kw)
        new = new.set_index(new.sample_name.astype(str))
        assert set(new.index) == set(old.index)
        old = old.loc[new.index]
        same(new.Data_cSTD, old.Data_cSTD, what="Data_cSTD")
        same(new.group_size, old.group_size, what="group_size")
        # the same seed gives the same twin, here one row per cell, so its spread
        # between runs is the error bar of the published number
        twin = model.simulate_cell_populations(
            cells, n_cells=None, ext_time_label="ZTmod", **kw)
        twin[["sample", "run"]] = twin.sample_name.str.extract(r"^(.*)_run(\d+)$")
        var = (twin.groupby(["sample", "run"]).post_mode.agg(sr.cSTD) * rh) ** 2
        mean, sd = var.groupby("sample").mean(), var.groupby("sample").std()
        same(mean[new.index], new.Technical_cSTD ** 2, what="pipeline and twin")
        err = np.maximum(sd[new.index].values * np.sqrt(2 / 20), 1e-6)
        z = np.abs(new.Technical_cSTD.values ** 2 - old.Technical_cSTD.values ** 2) / err
        # in a group of few cells one misplaced cell dominates a run, so 20 runs do not
        # give a usable error bar: single groups are only judged from 50 cells up
        assert np.median(z) < 1.5, z
        assert (z[new.group_size.values >= 50] < 6).all(), z

    @needs_cuda
    def test_grid_estimator(self, ds, ct):
        from _vector_common import run_vector

        model, cells, phase, chunk = context(ds, ct)
        new, _ = run_vector(model, cells, phase, DATASETS[ds][2], **chunk)
        old = published(ds, ct, "vector")
        assert list(new.sample_name.astype(str)) == list(old.sample_name.astype(str))
        assert list(new.deconv_flag) == list(old.deconv_flag)
        for col in ("Data_cSTD", "Technical_cSTD", "Bio_cSTD"):
            same(new[col], old[col], atol=1e-5, what=col)


@pytest.mark.paper
@needs_repo
@pytest.mark.parametrize("ds", list(DATASETS))
def test_one_sigma_per_cell_type(ds):
    """The joint grid estimator, from the stored twin grids."""
    from _vector_common import run_joint

    stem = DATASETS[ds][1]
    path = ("vector_form", "droso" if ds == "dry" else "mammal")
    new = run_joint(result(*path, f"{stem}_desync_vector.csv", index_col=0),
                    result(*path, f"{stem}_desync_vector_grid.csv"))
    old = result(*path, f"{stem}_desync_joint.csv", index_col=0).loc[new.index]
    for col in ("Bio_cSTD", "Bio_cSTD_SE", "Data_cSTD"):
        same(new[col], old[col], what=col)
    assert list(new.joint_flag) == list(old.joint_flag)


# ---------------------------------------------------------------- immune, liver, 3T3, smFISH


@pytest.mark.paper
@needs_repo
def test_immune_phases():
    """Same cells as experiments/immune.py, which has no loader to import."""
    import anndata
    import scanpy as sc

    skin = sc.read_h5ad(os.path.join(REPO, "data/SKIN/adata_immune_only.h5ad"))
    skin = skin[skin.obs["celltype"] != "?"].copy()
    aorta = sc.read_h5ad(os.path.join(REPO, "data/AORTA/concatenated.h5ad"))
    aorta = aorta[aorta.obs["celltype"] == "Macrophage"].copy()
    aorta.obs["celltype"] = "Aorta Macrophage"
    cells = {}
    ccg = np.intersect1d(sr.ccg, np.intersect1d(skin.var_names, aorta.var_names))
    for ad in (skin, aorta):
        keep = np.asarray(ad[:, ccg].layers["spliced"].sum(1)).ravel() > 0
        ad = ad[keep]
        for ct in np.unique(ad.obs["celltype"].astype(str)):
            cells[ct] = ad[(ad.obs["celltype"] == ct).values].copy()

    old_all = result("immune", "spliced_soft_nokillamps.csv", index_col=0)
    fitted = models("immune", "cmodels_soft_nokillamps.pkl")
    assert set(fitted) == set(old_all.context) == set(cells)
    for ct, model in fitted.items():
        old = old_all[old_all.context == ct]
        redo_posterior(model, cells[ct])
        phase = cells[ct].obs.ZTmod.values * w
        same(phase, old.true_phase, what=ct)
        aligned, _ = sr.optimal_shift(model.post_mode_c, phase, allow_flip=True)
        same_phase(aligned, old.pred_phase, what=ct)
        same(model.post_std_c * rh, old.post_std_c, atol=1e-5, what=ct)


@pytest.mark.paper
@needs_repo
def test_liver_phases():
    """The fitted model was not saved, so it is rebuilt from its parameter table."""
    from scritmo.ml import Scritmo

    old = result("liver_set", "dry_soft_nokillamps_run.csv", index_col=0)
    par = models("liver_set", "params_dry_soft_nokillamps.pkl")["LIVER_Hepatocyte"]
    adata, _ = mammal_data()
    cells = adata[old.index].copy()
    # a_1 and b_1 are exact; the phase column is only good to about 0.005 rad, and the
    # default amplitude transform does not reach below 0.01
    par = par.copy()
    par["phase"] = np.arctan2(par["b_1"], par["a_1"])
    par["amp"] = np.hypot(par["a_1"], par["b_1"])
    model = Scritmo.from_params_g(par, log_amp_fn="log")
    data_c, mp = assemble_mp(cells, par, labels=None, n_theta=1, device="cpu")
    model.get_inferred_phases(data_c, counts=mp["counts"], n_theta=100, cell_chunk=2000)
    same(model.post_std_c, old.post_std_c, atol=1e-4, what="SD")
    # parameters went through float32 tables: a cell whose two best grid points tie
    # may move by one point, nothing more
    d = np.abs(model.post_mode_c - old.post_mode)
    d = np.minimum(d, 2 * np.pi - d)
    assert (d > 1e-6).mean() < 1e-3 and d.max() < 1.01 * 2 * np.pi / 100


@pytest.mark.paper
@needs_repo
def test_3t3_phases():
    import anndata

    cells = anndata.read_h5ad(os.path.join(REPO, "data/tmp_3t3/circadian_yfp.h5ad"))
    cells = cells[:, ~cells.var_names.duplicated()].copy()
    if "spliced" not in cells.layers:
        cells.layers["spliced"] = cells.X.copy()
    model = models("unsync_cells/3T3", "cmodel_nokillamps.pkl")
    old = result("unsync_cells/3T3", "phases_nokillamps.csv", index_col=0)
    redo_posterior(model, cells, n_theta=48)
    same_phase(model.post_mode_c, old.iloc[:, 0], what="mode")


class TestSmFISH:
    pytestmark = paper

    @pytest.fixture(scope="class")
    def fit(self):
        import smfish_v2

        cells = smfish_v2.load_adata(os.path.join(REPO, "data/smFISH/")).copy()
        return smfish_v2, models("smFISH", "smFISH_cmodel_nokillamps.pkl"), cells

    def test_phases(self, fit):
        _, model, cells = fit
        old = result("smFISH", "smFISH_results2_v2.csv", index_col=0)
        redo_posterior(model, cells)
        same_phase(model.post_mode_c, old.post_mode, what="mode")
        same_phase(model.post_mean_c, old.post_mean, what="mean")
        same(model.post_std_c, old.post_std_c, what="SD")

    @needs_cuda
    @pytest.mark.parametrize("seed", [3000, 3001])
    def test_twin(self, fit, seed):
        """The call of experiments/smfish_v2.py, with two of its 50 seeds."""
        S, model, cells = fit
        new = model.estimate_phase_desynchrony(
            adata=cells, ext_phase=cells.obs.ZT.values * w, context_col="celltype",
            sample_col="ZT", n_cells=1000, n_epochs_training=S.TWIN_N_EPOCHS,
            library_size_vec=cells.obs.Area.values, device="cuda",
            sigma_tech_method=S.SIGMA_TECH_METHOD, use_circular_mean=S.USE_CIRCULAR_MEAN,
            clamp_bio_variance=S.CLAMP_BIO_VARIANCE, n_sim_runs=S.N_SIM_RUNS,
            seed_sim=seed)
        old = result("smFISH", "desync_v2_seeds.csv")
        old = old[old.seed == seed]
        same(new.sample_name.astype(float), old.sample_name)
        for col in ("Data_cSTD", "Technical_cSTD", "Bio_cSTD"):
            same(new[col], old[col], atol=1e-5 if PAPER_TORCH else 1e-4, what=col)


# ---------------------------------------------------------------- Fig 1: full retraining


@pytest.mark.slow
@needs_repo
@needs_cuda
@pytest.mark.parametrize("depth", [3000, 10000])
def test_fig1_phases_from_scratch(depth):
    """Simulate, train 200 epochs, infer: experiments/sim_attractor_depth_v2.py, seed 0."""
    import sim_attractor_depth_v2 as S

    new = S.run_sweep([depth], n_cells=10000, n_epochs=S.MAIN_N_EPOCHS,
                      n_theta_post=S.MAIN_N_THETA_POST, dispersion=0.071, k_beta=2.0,
                      device="cuda", seed=0, kill_amps=False)
    old = result("simulations/FIGURE_1_v2", "sim_seq_depths_nokillamps.csv", index_col=0)
    old = old[old.seq_depth == depth]
    same(new.circadian_counts, old.circadian_counts, atol=0, what="simulated counts")
    same_phase(new.mean_posterior_phase * w, old.mean_posterior_phase * w,
               atol=1e-5 if PAPER_TORCH else 1e-3, what="mean")
    same(new.posterior_std, old.posterior_std, atol=1e-4 if PAPER_TORCH else 1e-2,
         what="SD")
    # the mode is a grid point: elsewhere, 1 cell in 1000 may land on the next one
    step = 2 * np.pi / S.MAIN_N_THETA_POST
    d = new.mode_posterior_phase.values - old.mode_posterior_phase.values
    d = (d * w + np.pi) % (2 * np.pi)
    moved = np.abs(d - np.pi) > 1e-5
    assert moved.mean() <= (0 if PAPER_TORCH else 1e-3)
    assert np.abs(d - np.pi).max() < 1.01 * step


@pytest.mark.slow
@needs_repo
@needs_cuda
def test_fig1_sigma_bio_from_scratch():
    """One condition of experiments/sim_populations_v2_parallel.py, with its own seed."""
    import sim_populations_v2_parallel as S

    old = result("simulations/FIGURE_1_v2", "pop_result.csv")
    old = old[(old.seq_depth == 10000) & np.isclose(old.kappa, S.KAPPAS[4])]
    new = S._run_condition(dict(
        kappa=float(S.KAPPAS[4]), depth=10000, seed=int(old.seed.iloc[0]), n_cells=12000,
        cfg=dict(n_pop=12, n_epochs=200, n_sim_runs=10, n_theta_post=100, k_beta=2.0,
                 dispersion=0.071, device="cuda", kill_amps=True,
                 posterior_cell_chunk=5000)))
    for col in ("Data_cSTD_h", "Technical_cSTD_h", "Bio_cSTD_h"):
        same(new[col], old[col], atol=1e-5 if PAPER_TORCH else 1e-3, what=col)
