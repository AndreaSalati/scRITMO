"""
Training: the minibatch optimizer (:func:`train_ritmo`), the full fit procedure
behind :meth:`Scritmo.fit <scritmo.ml.model.scritmo.Scritmo.fit>`
(:func:`fit_model`) and the one-call wrapper :func:`warmup_and_train`.
"""
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import TensorDataset, DataLoader
import scritmo as sr
from scritmo import compute_posterior_mean, optimal_shift, rh
from scritmo.library_size import library_size

from ..utils import assemble_mp, nmp, resolve_device
from functools import partial
import pandas as pd
from scritmo import Beta


def train_ritmo(
    model,
    data,
    data_u=None,
    n_epochs=200,
    learning_rate=0.001,
    betas=(0.90, 0.999),
    show_progress=True,
    batch_size=None,
    true_phase=None,
    train_par_only=None,
):
    """
    Minimize the loss of ``model`` with Adam, in minibatches of cells.

    Args:
        model: A built Scritmo model
        data: Data tensor [Nx, Nc, Ng], the same counts in every row of the first axis
        data_u: The same for the unspliced counts
        n_epochs: Number of full passes over the dataset
        learning_rate: Learning rate for Adam optimizer
        betas: Beta parameters for Adam optimizer
        show_progress: Whether to show a progress bar
        batch_size: Number of cells to use in each batch. If None, use all cells.
        true_phase: Optional true phases for evaluation (not used in training)
        train_par_only: If provided, only parameters starting with this string will be trained.
            i.e. use "m" for the means

    Returns:
        losses: List of mean loss values for each epoch during training
    """
    Nx, Nc, Ng = data.shape

    # Create optimizer
    if train_par_only is not None:
        optimizer = torch.optim.Adam(
            (p for n, p in model.named_parameters() if n.startswith(train_par_only)),
            lr=learning_rate,
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=betas)

    # If batch_size is not provided or is larger than Nc, use all data in one batch
    if batch_size is None or batch_size >= Nc:
        batch_size = Nc

    # The rows of ``data`` are copies of each other, one per grid point: one is enough, the
    # likelihood broadcasts it. The loader only draws the cells of each batch.
    data = data[:1]
    use_u = model.unspliced_mode and data_u is not None
    data_u_row = data_u[:1] if use_u else None
    dataloader = DataLoader(
        TensorDataset(torch.arange(Nc)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )

    # This list will store the average loss for each epoch
    epoch_losses = []

    epoch_iterator = (
        tqdm(range(n_epochs), desc="Training Progress")
        if show_progress
        else range(n_epochs)
    )

    compute_posteriors = true_phase is not None and not model.fixed_cell_mode
    mad_epochs = []
    # Outer loop for epochs
    for epoch in epoch_iterator:

        # List to store losses for the current epoch's batches
        batch_losses = []

        # Inner loop for batches
        for (cells,) in dataloader:
            cells = cells.to(data.device)
            loss = model(
                data[:, cells],
                y_u=data_u_row[:, cells] if use_u else None,
                indices=cells,
                prior_weight=len(cells) / Nc,
            )

            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Record loss for the current batch
            batch_losses.append(loss.item() / batch_size)

        # Calculate the average loss for the current epoch and store it
        if batch_losses:
            avg_epoch_loss = sum(batch_losses) / len(batch_losses)
            epoch_losses.append(avg_epoch_loss)

        if compute_posteriors:
            with torch.no_grad():
                posterior_xc = model.get_phase_posteriors(
                    data, y_u=data_u_row, method="sum"
                )
                post_mean_c = compute_posterior_mean(
                    posterior_xc, phi_x=model.posterior_grid(posterior_xc.shape[0])
                )
                _, aligned_mad = optimal_shift(post_mean_c, true_phase, verbose=False)
                mad_epochs.append(aligned_mad)

        # Update the postfix of the single, outer progress bar to show current loss
        if show_progress:
            epoch_iterator.set_postfix(
                epoch=f"{epoch + 1}/{n_epochs}", loss=f"{avg_epoch_loss:.4e}"
            )
    if compute_posteriors:
        return np.array(epoch_losses), np.array(mad_epochs) * rh
    else:
        return np.array(epoch_losses)


def glm_warm_start(adata, params_g, counts, layer, noise_model, phase_range):
    """
    Re-estimate each gene's mesor with an intercept-only GLM on ``adata``.

    Genes the GLM drops are dropped from the returned table. On an arc the GLM
    intercept is the gene's mean over the arc, not its mesor, so
    :func:`arc_mesor_correction` is subtracted (it needs the template harmonics,
    so this runs before ``kill_amps``).
    """
    Ng = params_g.shape[0]
    n_jobs = 1 if Ng < 50 else -1
    par_0 = sr.glm_gene_fit(
        adata,
        phases=np.zeros(adata.n_obs),
        genes=params_g.index,
        n_harmonics=0,
        counts=counts,
        outlier_threshold=100,
        layer=layer,
        noise_model=noise_model,
        n_jobs=n_jobs,
    )
    genes = par_0.index
    params_g = params_g.loc[genes]
    params_g["a_0"] = par_0.loc[params_g.index, "a_0"]
    if phase_range is not None:
        params_g["a_0"] -= arc_mesor_correction(params_g, phase_range)
    return params_g


def fit_model(
    model,
    adata,
    params_g,
    *,
    layer="spliced",
    counts=None,
    unspliced_layer=None,
    context=None,
    batch=None,
    phi_b=None,
    k_batch=None,
    fixed_prior=False,
    weights_g=None,
    fixed_cell_phases=None,
    phi_init=None,
    init_mean=True,
    kill_amps=False,
    n_epochs=300,
    batch_size=256,
    learning_rate=0.001,
    true_phase=None,
    n_theta_post=24,
    posterior_cell_chunk=None,
    engine="mle",
    engine_options=None,
):
    """
    Fit an unbuilt :class:`~scritmo.ml.model.scritmo.Scritmo` to ``adata``.

    Reads the model hyperparameters from ``model.config``; the arguments are
    those of :meth:`Scritmo.fit` (documented in :func:`warmup_and_train`).
    ``params_g`` is modified in place by ``kill_amps`` (callers pass a copy).

    Steps: GLM mesor warm start, data/parameter assembly, model build,
    minibatch training, move to CPU, final phase posterior, parameter table.
    Sets ``losses_``, ``mad_epochs_``, the ``post_*_c`` posteriors and
    ``params_g_inf`` on the model.

    Returns:
        ``(data_c, data_u_c)``: the data tensors the model was trained on (CPU),
        ``data_u_c`` is None without ``unspliced_layer``.
    """
    cfg = model.config
    device = resolve_device(cfg["device"])
    n_theta = cfg["n_theta"]
    phase_range = cfg["phase_range"]

    # Per-cell context labels are legacy; None means one global context.
    if context is None:
        context = np.ones(adata.n_obs)

    # one library size for the mesor GLM, the model and later its technical twin
    counts = library_size(
        adata, counts, layer=layer, genes=params_g.index, context="fit"
    )

    if init_mean:
        genes_in = params_g.index
        params_g = glm_warm_start(
            adata, params_g, counts, layer, cfg["noise_model"], phase_range
        )
        # per gene inputs follow the genes the GLM kept
        kept = genes_in.get_indexer(params_g.index)
        if weights_g is not None:
            weights_g = np.asarray(weights_g)[kept]
        if phi_init is not None and not isinstance(phi_init, pd.Series):
            phi_init = np.asarray(phi_init, dtype=float)[kept]

    if kill_amps:
        params_g.kill_amps()

    _assemble_mp = partial(
        assemble_mp,
        adata=adata,
        params_g=params_g,
        counts=counts,
        labels=context,
        layer=layer,
        n_theta=n_theta,
        device=device,
        weights_g=weights_g,
        fixed_cell_phases=fixed_cell_phases,
    )

    if unspliced_layer is None:
        data_c, mp = _assemble_mp()
        data_u_c = None
    else:
        data_c, mp, data_u_c = _assemble_mp(unspliced_layer=unspliced_layer)

    mp["batch"] = batch
    if batch is not None:
        mp["phi_b"] = phi_b
        mp["kappa_b"] = k_batch
        mp["fixed_prior"] = fixed_prior

    mp["k_beta"] = cfg["k_beta"]
    mp["rhythmic_degradation"] = cfg["rhythmic_degradation"]
    mp["unspliced_param"] = cfg["unspliced_param"]
    if data_u_c is not None:
        # start the u/s level at the pooled per-gene ratio
        s_tot = data_c[0].sum(0)
        u_tot = data_u_c[0].sum(0)
        mp["u_level_init"] = torch.log((u_tot + 1.0) / (s_tot + 1.0))

    if fixed_cell_phases is not None:
        mp["fixed_cell_phases"] = fixed_cell_phases

    # Cold-start init for the acrophase, DECOUPLED from the prior center: the
    # Von-Mises prior stays on params_g["phase"] while training starts here.
    # Reindexed to the post-GLM params_g order (robust to the init_mean subset).
    if phi_init is not None:
        _phi_init = (
            phi_init.loc[params_g.index].values
            if isinstance(phi_init, pd.Series)
            else np.asarray(phi_init, dtype=float)
        )
        mp["phi_init"] = np.asarray(_phi_init, dtype=float)

    model._build(mp, data_c)
    model.to(device)

    print("\ntraining model...")

    train_fn = partial(
        train_ritmo,
        model=model,
        data=data_c,
        data_u=data_u_c,
        n_epochs=n_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )

    if engine != "mle":
        from ..bayes.draws import GeneDraws, set_parameters
        from ..bayes.engines import fit_engine

        target, flat, info = fit_engine(
            model, data_c, engine, template_phase=mp["params_g"]["phase"].values,
            **(engine_options or {}),
        )
        values = {n: nmp(x) for n, x in target.split(flat).items()}
        model.draws_ = GeneDraws(values, model.genes, engine, info)
        set_parameters(model, model.draws_.mean())
        losses, mad_epochs = -info.get("elbo", np.empty(0)) / adata.n_obs, None
    elif true_phase is not None and not model.fixed_cell_mode:
        losses, mad_epochs = train_fn(true_phase=true_phase)
    else:
        losses = train_fn()
        mad_epochs = None
    model.losses_ = losses
    model.mad_epochs_ = mad_epochs

    if engine != "mle":
        # while still on the training device: phases averaged over the draws
        from ..bayes import draws as bd

        bd.measure_shift(model, model.draws_, data_c, model.counts,
                         cell_chunk=posterior_cell_chunk)
        over_draws = bd.phase_statistics(*bd.cell_posteriors_over_draws(
            model, model.draws_, data_c, model.counts, n_theta_post,
            cell_chunk=posterior_cell_chunk,
        ))

    # move the model to "cpu"
    model.to("cpu")
    model.dev = "cpu"
    data_c = data_c.to("cpu")
    if data_u_c is not None:
        data_u_c = data_u_c.to("cpu")

    # final inference
    if not model.fixed_cell_mode:
        model.get_inferred_phases(
            data_c, y_u=data_u_c, n_theta=n_theta_post, cell_chunk=posterior_cell_chunk
        )

    if engine != "mle":
        model.__dict__.update(over_draws)

    model.params_g_inf = model.get_parameter_dataframe()
    return data_c, data_u_c


def arc_mesor_correction(params_g, phase_range, n_grid=200):
    """
    Log bias of an intercept-only mesor estimate when phases live on an arc.

    With cells uniform on ``[lo, hi]``, the intercept-only GLM estimates
    ``a_0 + log(mean_θ exp(h_g(θ)))``, where ``h_g`` is the harmonic part of the
    gene's log-expression. On the full circle that term is small (``log I0(amp)``
    for one harmonic); on an arc it can reach ``±amp``, depending on whether the
    arc sits on the gene's peak or trough. Subtracting it recovers the mesor.

    Parameters
    ----------
    params_g : Beta
        Template gene parameters; only the harmonic columns ``a_i``/``b_i``
        (i ≥ 1) are used, so ``a_0`` may be anything.
    phase_range : tuple of float
        ``(lo, hi)`` in radians, as passed to ``warmup_and_train``.
    n_grid : int, default 200
        Midpoint-rule grid points on the arc.

    Returns
    -------
    pd.Series
        Per-gene correction, indexed like ``params_g``, to subtract from ``a_0``.
    """
    lo, hi = (float(v) for v in phase_range)
    step = (hi - lo) / n_grid
    theta = lo + step * (np.arange(n_grid) + 0.5)
    beta = Beta(params_g.copy())
    beta["a_0"] = 0.0
    h = beta.predict(theta)  # [n_grid, Ng], harmonic part only
    # log-mean-exp over the grid, stabilized by the per-gene max
    h_max = h.max(axis=0)
    corr = h_max + np.log(np.mean(np.exp(h - h_max), axis=0))
    return pd.Series(corr, index=params_g.index)


def warmup_and_train(
    adata,
    params_g,
    context=None,
    context_mode="none",
    fix_phase=False,
    k_beta=0.2,
    noise_model="nb",
    fix_disp_val="gene",
    log_amp_fn="logit",
    counts=None,
    # model init
    phi_init=None,
    # batch parameters
    batch=None,
    phi_b=None,
    fixed_prior=False,
    k_batch=None,
    # unspliced parameters
    rhythmic_degradation=True,
    unspliced_param="ratio",
    # training
    n_epochs=300,
    layer="spliced",
    unspliced_layer=None,
    n_theta=24,
    batch_size=256,
    learning_rate=0.001,
    true_phase=None,
    init_mean=True,
    kill_amps=False,
    device="cuda",
    return_data=False,
    entropy_factor=None,
    n_theta_post=24,
    weights_g=None,
    fixed_cell_phases=None,
    posterior_cell_chunk=None,
    phase_range=None,
):
    """
    Fit the scRITMO model to an AnnData and infer a phase posterior per cell.

    This is the canonical entry point: it assembles the data bundle, builds a
    :class:`~scritmo.ml.context_model.Scritmo` model, trains it, and runs the final
    posterior inference. Most users never touch the model class directly.

    The model
    ---------
    Each gene is a harmonic (Fourier) function of an unobserved circadian phase,
    with Negative-Binomial (or Poisson) counts. Per-cell phases are not point
    parameters: the likelihood is marginalized over a fixed grid of ``n_theta``
    points on the circle, which yields a full posterior over phase for every cell.
    The gene parameters fit during training are the log-mesor, the harmonic
    acrophase and amplitude, and the dispersion. ``params_g`` supplies the
    reference template these are seeded from (and, via ``k_beta``, anchored to).

    What this function does, in order
    --------------------------------
    1. Mesor warm-start (``init_mean=True``): an intercept-only GLM per gene
       (``sr.glm_gene_fit`` with ``n_harmonics=0``) re-estimates ``a_0``. Genes the
       GLM drops are dropped from ``params_g`` too, so the returned parameter table
       can be a subset of the input. With ``phase_range`` set, the intercept is
       then corrected for the arc (:func:`arc_mesor_correction`): cells confined
       to one part of the cycle would otherwise bias ``a_0`` by up to ± the
       template amplitude.
    2. Data assembly (``assemble_mp``): builds the ``[n_theta, Nc, Ng]`` data tensor
       and the ``mp`` bundle on ``device``.
    3. Model construction and ``.to(device)``.
    4. Training (``train_ritmo``) for ``n_epochs``.
    5. Move model and data back to CPU.
    6. Final posterior inference at the finer ``n_theta_post`` grid
       (``get_inferred_phases``), which populates ``post_mean_c``, ``post_mode_c``,
       ``post_std_c``, ``post_var_c``, ``mle_c`` and ``disp`` on the model.
    7. ``cmodel.params_g_inf = cmodel.get_parameter_dataframe()``.

    Phase regimes
    -------------
    ``fix_phase`` and ``k_beta`` together select how much the gene acrophases
    (phi_g) are allowed to move away from the ``params_g`` template:

    ==========  ============  ==========  ====================================
    regime      ``fix_phase`` ``k_beta``  behaviour
    ==========  ============  ==========  ====================================
    fixed       ``True``      ``None``    phi_g hard-pinned to the template
    soft        ``False``     finite      phi_g refit, Von-Mises anchored
    unfixed     ``False``     ``None``    phi_g fully free
    ==========  ============  ==========  ====================================

    "soft" is the production regime. Amplitudes and mesors are trainable in all
    three. Note that the Von-Mises prior is always centered on
    ``params_g["phase"]`` even when ``phi_init`` starts the acrophases elsewhere.

    Parameters
    ----------
    adata : AnnData
        Cells × genes. Must contain every gene in ``params_g.index``.
    params_g : Beta
        Reference gene parameters: columns "a_0" (log-mesor), "amp", "phase". Seeds
        the fit, sets the harmonic order, and centers the ``k_beta`` prior. An
        optional "disp" column warm-starts the dispersion.
    counts : array-like, optional
        Genome wide library size of each cell, used as the NB offset. Defaults to the
        sum of ``layer``, which needs an ``adata`` with the whole genome. **Required
        when ``adata`` holds only some genes**: their sum is far too small and depends
        on the phase. A library size that is the sum over the modelled genes is
        refused, given or not (:mod:`scritmo.library_size`). The technical twin uses
        the same values by default.
    layer : str, default "spliced"
        AnnData layer to fit. None uses ``adata.X``.
    fix_phase : bool, default False
        If True the acrophases are buffers, not parameters: fixed, not trained.
    k_beta : float or None, default 0.2
        Concentration of the soft Von-Mises prior pulling each acrophase toward
        ``params_g["phase"]``. None disables the prior entirely (see the regime
        table above). It counts once over all cells, so its pull fades as cells are
        added. The paper runs state 2.0, but a bug made the prior hundreds of times
        stronger (``n_theta`` times the number of minibatches); set
        ``Scritmo.legacy_phase_prior = True`` before the fit to reproduce them.
    phi_init : pd.Series or array-like, optional
        Cold-start values for the acrophases, decoupled from the prior center: the
        prior stays on ``params_g["phase"]`` while training starts here instead.
        Used by the phi_g-recovery simulations to start away from truth. A
        gene-indexed Series is reindexed to the post-GLM gene order; a plain array
        must already align to ``params_g.index``.
    fixed_cell_phases : array-like, optional
        Per-cell known phases, shape [Nc]. Switches the model to fixed-cell mode
        (``Nx=1``): gene parameters are fit against known phases and no posterior
        inference is run.
    noise_model : {"nb", "poisson"}, default "nb"
        Count likelihood.
    fix_disp_val : {"gene", None} or float, default "gene"
        Dispersion shape. "gene" fits one per gene, None fits a single trainable
        scalar, a float fixes the scalar and does not train it.
    log_amp_fn : {"logit", "log"}, default "logit"
        Amplitude parameterization. "logit" bounds the amplitude below a log2FC of 8.
    n_epochs : int, default 300
        Training epochs. 0 skips training and only runs posterior inference against
        the template (the "oracle" path) — pair it with ``kill_amps=False``.
    batch_size : int, default 256
        Cells per minibatch. Cap it at ``adata.n_obs`` for small populations.
    learning_rate : float, default 0.001
        Adam learning rate.
    n_theta : int, default 24
        Phase-grid points used during training.
    n_theta_post : int, default 24
        Phase-grid points used for the final posterior. Raise this (100 is typical)
        for a smooth per-cell posterior; it costs memory, not training time.
    init_mean : bool, default True
        Run the intercept-only GLM warm-start (step 1 above).
    kill_amps : bool, default False
        Zero the template amplitudes before training, so they are learned from
        scratch. Do not combine with ``n_epochs=0`` — nothing would relearn them.
    true_phase : array-like, optional
        Ground-truth phases. Only used to report a per-epoch MAD; it never enters
        the loss. When given (and not in fixed-cell mode) the second return value
        is accompanied by a per-epoch MAD trace.
    phase_range : tuple of float, optional
        ``(lo, hi)`` in radians, ``0 < hi - lo < 2π``. Restricts every cell's
        phase to the arc [lo, hi] instead of the full circle: the grid of
        ``n_theta`` (and ``n_theta_post``) points covers only the arc, the cell
        prior is uniform on it, and the marginal likelihood is a plain sum (not
        Simpson's rule, which assumes a periodic grid). Use it when all samples are
        known to come from one part of the cycle — e.g. biopsies taken only during
        the day. Returned phases are still in [0, 2π). Not supported by
        ``estimate_phase_desynchrony``.
    posterior_cell_chunk : int, optional
        Process the final posterior in chunks of this many cells. The
        ``(n_theta_post, Nc, Ng)`` likelihood tensor exceeds GPU/host memory for
        large populations; results are identical either way.
    device : str or torch.device, default "cuda"
        Training device. Resolved with :func:`scritmo.ml.utils.resolve_device`, so
        the default falls back to CPU on a machine without a GPU. The returned
        model is always on CPU regardless.
    return_data : bool, default False
        Also return the assembled data tensors (see Returns).

    Other Parameters
    ----------------
    context, context_mode : optional
        Legacy, from the abandoned cellular-context direction. ``context`` is a
        per-cell label vector; None (the default) means one global context, i.e. a
        vector of ones. ``context_mode`` defaults to "none", the standard model;
        "disp_only" freezes the gene parameters and fits only dispersion. See
        :func:`scritmo.ml.utils.set_context_mode`.
    batch, phi_b, k_batch, fixed_prior : optional
        Batch-effect phase shifts: a per-batch shift ``phi_b`` with concentration
        ``k_batch``, trainable unless ``fixed_prior`` is True.
    unspliced_layer, rhythmic_degradation, unspliced_param : optional
        Joint spliced/unspliced modeling. Giving ``unspliced_layer`` enables it and
        adds the unspliced tensor to the returns. ``unspliced_param="ratio"`` (default)
        fits the identifiable u/s ratio curve (level, depth rho, phase mismatch delta);
        ``rhythmic_degradation=False`` fixes delta = 0 (constant degradation).
        ``"kinetic"`` is the legacy (beta, gamma) parametrization. See
        :class:`scritmo.ml.unspliced.unspliced_deg.UnsplicedMixin`.
    weights_g : array-like, optional
        Per-gene weights on the likelihood, shape [Ng]. Defaults to ones.
    entropy_factor : float, optional
        Weight of a regularizer that penalizes a peaked marginal distribution of
        cells over the phase grid, i.e. encourages cells to spread around the
        circle. None or 0 disables it.

    Returns
    -------
    cmodel : Scritmo
        The trained model, on CPU, with the posterior attributes and
        ``params_g_inf`` populated.
    losses : list
        Per-epoch training loss.
    mad_epochs : list or None
        Per-epoch MAD against ``true_phase``; None unless ``true_phase`` was given.
    data_c, data_u_c : torch.Tensor
        Only when ``return_data=True``: the spliced tensor and the unspliced one
        (None unless ``unspliced_layer`` was given).

    See Also
    --------
    scritmo.ml.context_model.Scritmo.estimate_phase_desynchrony : biological
        desynchrony from the fitted model, corrected for the technical floor.
    scritmo.ml.context_model.Scritmo.from_params_g : build a model from a saved
        parameter table, without refitting.
    """
    from .scritmo import Scritmo

    model = Scritmo(
        context_mode=context_mode,
        fix_phase=fix_phase,
        noise_model=noise_model,
        fix_disp_val=fix_disp_val,
        log_amp_fn=log_amp_fn,
        entropy_factor=entropy_factor,
        phase_range=phase_range,
        k_beta=k_beta,
        n_theta=n_theta,
        rhythmic_degradation=rhythmic_degradation,
        unspliced_param=unspliced_param,
        device=device,
    )
    # no copy of params_g here: kill_amps edits it in place, as it always has
    data_c, data_u_c = model._fit(
        adata,
        params_g,
        layer=layer,
        counts=counts,
        unspliced_layer=unspliced_layer,
        context=context,
        batch=batch,
        phi_b=phi_b,
        k_batch=k_batch,
        fixed_prior=fixed_prior,
        weights_g=weights_g,
        fixed_cell_phases=fixed_cell_phases,
        phi_init=phi_init,
        init_mean=init_mean,
        kill_amps=kill_amps,
        n_epochs=n_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        true_phase=true_phase,
        n_theta_post=n_theta_post,
        posterior_cell_chunk=posterior_cell_chunk,
    )
    if return_data:
        return (model, model.losses_, model.mad_epochs_, data_c, data_u_c)
    return (model, model.losses_, model.mad_epochs_)
