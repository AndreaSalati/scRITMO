"""
Seeded cases that pin the numerical behaviour of scritmo.

Each function returns a dict of arrays / DataFrames. ``make_reference.py`` ran them
on the code as it was before the refactor and stored the output in ``reference/``;
``test_reference.py`` runs them again and compares.

Rules:
- Cases run on CPU, single thread, with fixed seeds, on made up gene parameters,
  so they need no data files and no GPU.
- ``run_case`` adds one extra number from the numpy and the torch generator after
  each case. If a change draws random numbers in another order, or draws more of
  them, these numbers change, even when nothing else does. Seeded paper
  simulations depend on that order.
- Cases pin what the code DOES, including known oddities. They are not a statement
  that the behaviour is right.
"""

import contextlib
import io
import warnings

import matplotlib

matplotlib.use("Agg")

import anndata
import numpy as np
import pandas as pd
import torch

import scritmo as sr
from scritmo.ml import warmup_and_train
from scritmo.ml.simulations import pipeline, simulations, utils

DEPTH = 10_000
CPU = "cpu"

CASES = {}


def case(fn):
    CASES[fn.__name__] = fn
    return fn


def run_case(name):
    """Run one case from a clean random state, quietly."""
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    np.random.seed(0)
    torch.manual_seed(0)
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            out = CASES[name]()
        out["rng_after"] = np.array([np.random.rand(), torch.rand(1).item()])
    finally:
        torch.set_num_threads(n_threads)
    return flatten(out)


def flatten(out):
    """Nested dicts and DataFrames -> flat {"key/column": 1 or n dim array}."""
    flat = {}
    for key, val in out.items():
        if isinstance(val, pd.DataFrame):
            val = {str(c): val[c].values for c in val.columns}
        if isinstance(val, dict):
            for k, v in flatten(val).items():
                flat[f"{key}/{k}"] = v
            continue
        if isinstance(val, torch.Tensor):
            val = val.detach().cpu().numpy()
        arr = np.asarray(val)
        flat[key] = arr if arr.dtype.kind in "biuf" else arr.astype(str)
    return flat


# ---------------------------------------------------------------- inputs


def genes(n=10):
    """Made up clock-like gene parameters, spread over the cycle."""
    rng = np.random.default_rng(1)
    phase = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.normal(0, 0.1, n)
    amp = rng.uniform(0.5, 1.4, n)
    return sr.Beta(pd.DataFrame(
        {"a_0": rng.uniform(-8.5, -6.5, n), "a_1": amp * np.cos(phase),
         "b_1": amp * np.sin(phase), "amp": amp, "phase": phase % (2 * np.pi)},
        index=[f"g{i}" for i in range(n)],
    ))


def sim_adata(n_cells=240, n_pop=4, kappa=15.0, seed=3):
    return pipeline.simulate_adata(
        genes(), n_cells=n_cells, seq_depth=DEPTH, dispersion=0.07,
        population_kappa=kappa, n_pop=n_pop, device=CPU, seed=seed,
    )


def full_genome_adata():
    """sim_adata plus 60 flat genes, so that the sum over genes is a real library size."""
    ad = sim_adata()
    rng = np.random.default_rng(2)
    filler = rng.poisson(rng.gamma(3, 30, ad.n_obs)[:, None], (ad.n_obs, 60))
    X = np.concatenate([ad.layers["spliced"], filler], axis=1).astype(np.float32)
    out = anndata.AnnData(X, obs=ad.obs.copy())
    out.var_names = list(ad.var_names) + [f"flat{i}" for i in range(60)]
    out.layers["spliced"] = X.copy()
    return out


def depth_vec(ad):
    return np.full(ad.n_obs, float(DEPTH))


def oracle(ad):
    """Model with the true gene parameters; no training."""
    return pipeline.infer_phases(
        ad, genes(), n_epochs=0, init_mean=False, fix_disp_val=0.07,
        constant_offset=True, device=CPU)["cmodel"]


def posterior(model):
    return {k: getattr(model, k) for k in
            ("post_mode_c", "post_mean_c", "post_std_c", "post_var_c", "mle_c")}


# ---------------------------------------------------------------- generating counts


def _sim(**kw):
    out = simulations.simulate_data(genes_parameters=genes(), seq_depth=DEPTH,
                                    device=CPU, n_theta=4, **kw)
    mp, data_c, phi, pop = out[:4]
    d = dict(counts=data_c[0], shape=data_c.shape, phi=phi, library=mp["counts"],
             context=mp["context"])
    if pop is not None:
        d["population"] = pop
    if len(out) == 5:
        d["celltypes"] = out[4]
    return d


@case
def simulate_data_one_population():
    return _sim(n_cells=60)


@case
def simulate_data_von_mises_populations():
    return _sim(n_cells=60, n_pop=4, population_kappa=8.0)


@case
def simulate_data_synchronized_populations():
    return _sim(n_cells=60, n_pop=4)


@case
def simulate_data_given_phases():
    return _sim(n_cells=40, phi_sim=np.linspace(1, 4, 40))


@case
def simulate_data_poisson():
    return _sim(n_cells=60, noise_model="poisson")


@case
def simulate_data_contexts():
    mus = np.random.default_rng(4).normal(0, 0.5, (3, 10))
    return _sim(n_cells=60, context_mus=mus, context_lambdas=np.array([0.5, 1.0, 1.5]))


@case
def simulate_data_no_context():
    rng = np.random.default_rng(5)
    kw = dict(phases=rng.uniform(0, 6, 50), seq_depths=rng.uniform(3e3, 3e4, 50),
              fourier_coefficients=genes())
    return dict(
        scalar_disp=simulations.simulate_data_no_context(noise_model="nb", **kw),
        gene_disp=simulations.simulate_data_no_context(
            noise_model="nb", dispersion=np.linspace(0.02, 0.5, 10), **kw),
        poisson=simulations.simulate_data_no_context(noise_model="poisson", **kw))


@case
def phase_generators():
    labels, noisy = simulations.generate_phases(40, 4, kappa=6.0)
    return dict(clean=simulations.generate_phases(40, 4), labels=labels, noisy=noisy)


@case
def simulate_adata():
    ad = sim_adata()
    single = pipeline.simulate_adata(genes(), n_cells=50, seq_depth=3000, device=CPU, seed=1)
    return dict(X=ad.layers["spliced"], obs=ad.obs, depth=ad.uns["seq_depth"],
                single_X=single.X, single_obs=single.obs)


@case
def small_helpers():
    obs = sim_adata().obs
    zt = pd.Series(["ZT0", "ZT6", "ZT30", "ZT18.5"])
    ad = simulations.data_c_to_adata(torch.arange(12.0).reshape(1, 3, 4), 100.0,
                                     context=["a", "b", "c"])
    return dict(
        replicates=utils.assign_replicates(obs, ["context", "sample_name"], 3),
        zt_rad=utils.get_ext_time(zt), zt_h=utils.get_ext_time(zt, convert_rad=False),
        zt_float=utils.get_ext_time(pd.Series([1.0, 25.0])),
        adata_log=ad.layers["log1p"], adata_obs=ad.obs)


# ---------------------------------------------------------------- old simulation path


@case
def get_simulation_results():
    res = simulations.get_simulation_results(
        n_cells=242, seq_depth=DEPTH, genes_parameters=genes(), device=CPU,
        population_kappa=10.0, n_pop=4, n_epochs=4)
    before, after = utils.results_to_df([res]), utils.results_to_df([res], trained=True)
    out = dict(params=res["model_params"])
    for tag, df in (("before", before), ("after", after)):
        out[f"{tag}_hist_spread"] = utils.get_df_var_inference(df)
        out[f"{tag}_spread"] = utils.get_df_var_inference2(df)
        out[tag] = df.astype({"seq_depth": int})
    return out


@case
def get_simulation_results_indep_pop():
    cells, params = simulations.get_simulation_results_indep_pop(
        n_cells=240, seq_depth=DEPTH, genes_parameters=genes(), device=CPU,
        n_epochs=3, population_kappa=5.0)
    return dict(cells=cells, params=params)


# ---------------------------------------------------------------- fit and inference


def _fit(ad=None, par=None, **kw):
    ad = sim_adata() if ad is None else ad
    args = dict(context=None, k_beta=2.0, n_epochs=6, batch_size=64, n_theta_post=100,
                counts=depth_vec(ad), device=CPU)
    args.update(kw)
    model, losses, mad = warmup_and_train(ad, genes() if par is None else par, **args)
    out = dict(params=model.get_parameter_dataframe(), losses=losses)
    if hasattr(model, "post_mode_c"):
        out.update(posterior(model))
    if mad is not None:
        out["mad"] = mad
    return out


@case
def fit_soft_prior():
    ad = sim_adata()
    return _fit(ad, true_phase=ad.obs["true_phase"].values)


@case
def fit_kill_amps():
    return _fit(kill_amps=True)


@case
def fit_fixed_phase():
    return _fit(fix_phase=True, k_beta=None)


@case
def fit_free_phase():
    return _fit(k_beta=None, phi_init=genes()["phase"] + 0.3)


@case
def fit_poisson():
    return _fit(noise_model="poisson")


@case
def fit_dispersion_only():
    return _fit(context_mode="disp_only", init_mean=False)


@case
def fit_scalar_dispersion():
    return _fit(fix_disp_val=None, log_amp_fn="log")


@case
def fit_phase_range():
    return _fit(phase_range=(0.5, 4.0))


@case
def fit_known_cell_phases():
    ad = sim_adata()
    return _fit(ad, fixed_cell_phases=ad.obs["true_phase"].values)


@case
def fit_entropy_and_weights():
    return _fit(entropy_factor=0.5, weights_g=np.linspace(0.5, 1.5, 10))


@case
def infer_phases_pipeline():
    ad = sim_adata()
    out = {}
    for tag, kw in (("oracle", dict(n_epochs=0)), ("refit", dict(n_epochs=5))):
        res = pipeline.infer_phases(ad, genes(), constant_offset=True, device=CPU, **kw)
        out[tag] = pipeline.cells_to_df(res).astype({"seq_depth": int})
        out[f"{tag}_mad"] = res["mad"]
    return out


# ---------------------------------------------------------------- technical twin


@case
def twin_populations():
    """simulate_cell_populations: every way of choosing cells, phases and library sizes."""
    ad = full_genome_adata()
    model = oracle(sim_adata())  # same cells, clock genes only
    # a model fitted with the sum over all genes as library size, as for real data
    model.counts = torch.tensor(ad.layers["spliced"].sum(1)[:, None])
    kw = dict(device=CPU, n_sim_runs=2, ext_time_label="ZTmod", seed_sim=11, n_cells=None)
    run = model.simulate_cell_populations
    return dict(
        data_library=run(ad, **kw),
        given_library=run(ad, library_size_vec=depth_vec(ad), **kw),
        n_cells=run(ad, **{**kw, "n_cells": 35}),
        spread=run(ad, kappa=10.0, **kw),
        replicates=run(ad, n_replicates=2, **kw),
        circular_mean=run(ad, use_circular_mean=True, context_col="context", **kw),
        chunked=run(ad, posterior_cell_chunk=50, **kw),
        retrained=run(ad, n_epochs_training=2, **kw))


@case
def twin_grid():
    ad = sim_adata()
    model = oracle(ad)
    kw = dict(device=CPU, n_grid=6, n_cells_per_gridpoint=20, n_sim_runs=2, seed_sim=12)
    return dict(model_library=model.simulate_technical_grid(ad, **kw),
                given_library=model.simulate_technical_grid(
                    ad, library_size_vec=np.linspace(3e3, 3e4, ad.n_obs), **kw))


# ---------------------------------------------------------------- desynchrony


def _desync(ad, model, **kw):
    args = dict(n_sim_runs=3, device=CPU, seed_sim=13, library_size_vec=depth_vec(ad),
                ext_phase=ad.obs["true_phase"].values)
    args.update(kw)
    return pipeline.estimate_desync(model, ad, **args)


@case
def desync_subtraction():
    ad = sim_adata()
    model = oracle(ad)
    plain = _desync(ad, model)
    return dict(
        plain=plain.copy(),
        means=sr.ml.analysis_utils.desync_means(plain),
        no_clamp=_desync(ad, model, clamp_bio_variance=False, use_circular_mean=True),
        weighted=_desync(ad, model, weight_by_post_std=True),
        replicates=_desync(ad, model, n_replicates_sim=2, n_replicates_real=2),
        filtered=_desync(ad, model, post_std_threshold=0.5))


@case
def desync_grid():
    ad = sim_adata()
    model = oracle(ad)
    kw = dict(n_grid=12, n_cells_per_gridpoint=60)
    out = dict(grid=_desync(ad, model, sigma_tech_method="grid", **kw))
    shared = dict(tech_grid=model.last_tech_grid)
    out["debiased"] = _desync(ad, model, sigma_tech_method="grid", use_circular_mean=True,
                              debias_mean=True, **shared)
    for form in ("exact", "taylor"):
        out[form] = _desync(ad, model, sigma_tech_method="deconvolution",
                            deconv_form=form, **shared)
    return out


@case
def desync_hierarchical():
    ad = sim_adata()
    return dict(table=_desync(ad, oracle(ad), sigma_tech_method="hierarchical",
                              n_theta_hier=120, hier_shared=True))
