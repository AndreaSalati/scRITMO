"""
Engines: from a :class:`.target.LogPosterior` to draws of the gene parameters.

Both start from the Laplace approximation (best fit and curvature there) and work in
coordinates where it is a standard normal. This matters: all gene phases can move together
with the cells, only the prior holds that direction, and an engine that starts without the
curvature misses most of its width.
"""

import warnings

import torch

from .target import LogPosterior

ENGINES = ("svi", "nuts")


def best_fit(target, n_steps=400, batch_size=1024, learning_rate=0.05, max_iter=300):
    """Mode of the posterior: Adam on minibatches to get near it, then L-BFGS on all cells."""
    v = target.start.clone().requires_grad_()
    opt = torch.optim.Adam([v], lr=learning_rate)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps, learning_rate / 50)
    for _ in range(n_steps):
        opt.zero_grad()
        (-target.minibatch(v, batch_size)).backward()
        opt.step()
        decay.step()

    # the best point seen is kept: the line search may overshoot at the very end
    best = [torch.inf, v.detach().clone()]
    opt = torch.optim.LBFGS(
        [v], max_iter=max_iter, line_search_fn="strong_wolfe",
        tolerance_grad=1e-3, tolerance_change=1e-9,
    )

    def closure():
        value, grad = target.value_and_grad(v)
        loss = -float(value)
        if not (loss < torch.inf and torch.isfinite(grad).all()):
            v.grad = torch.zeros_like(v)
            return 1e30
        if loss < best[0]:
            best[:] = loss, v.detach().clone()
        v.grad = -grad
        return loss

    try:
        opt.step(closure)
    except RuntimeError as e:
        if "overflow" not in str(e):
            raise
    if not best[0] < torch.inf:
        raise RuntimeError("The best fit of the gene parameters did not converge.")
    return best[1]


def laplace(target):
    """
    Best fit and Gaussian approximation of the posterior there.

    Returns:
        ``(mode, scale)``: ``mode + scale @ z`` with standard normal ``z`` follows it.
    """
    mode = best_fit(target)
    curvature, axes = torch.linalg.eigh(-target.hessian(mode))
    # the prior alone gives every direction a curvature of order 1; flat or negative
    # directions (amplitudes near zero) get a finite width
    scale = axes / curvature.clamp(min=0.25).sqrt()
    return mode, scale.to(mode.dtype)


def svi(target, mode, scale, *, n_draws=1000, n_steps=2000, batch_size=None,
        learning_rate=0.01):
    """
    Gaussian with full covariance, fitted by stochastic variational inference.

    Starts at the Laplace approximation and uses the low noise gradient of Roeder et al.
    (2017). The last half of the steps is averaged. ``batch_size`` None takes a quarter of
    the cells, at least 1024: smaller batches leave the widths too large.

    Returns:
        ``(draws [n_draws, size], {"elbo": trace})``
    """
    size = len(mode)
    batch_size = batch_size or max(1024, target.n_cells // 4)
    loc = torch.zeros(size, device=mode.device, requires_grad=True)
    log_sd = torch.zeros(size, device=mode.device, requires_grad=True)
    lower = torch.zeros(size, size, device=mode.device, requires_grad=True)
    parts = (loc, log_sd, lower)
    opt = torch.optim.Adam(parts, lr=learning_rate)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps, learning_rate / 50)
    average, elbo = [torch.zeros_like(p) for p in parts], []

    def factor(log_sd, lower):
        return torch.tril(lower, -1) + torch.diag(log_sd.exp())

    first = n_steps // 2
    for step in range(n_steps):
        T = factor(log_sd, lower)
        z = loc + T @ torch.randn(size, device=mode.device)
        # log q(z) with its own parameters held fixed
        e = torch.linalg.solve_triangular(
            T.detach(), (z - loc.detach())[:, None], upper=False
        )
        log_q = -0.5 * e.square().sum() - log_sd.detach().sum()
        bound = target.minibatch(mode + scale @ z, batch_size) - log_q
        opt.zero_grad()
        (-bound).backward()
        opt.step()
        decay.step()
        elbo.append(bound.detach())
        if step >= first:
            for a, p in zip(average, parts):
                a += p.detach() / (n_steps - first)

    loc, T = average[0], factor(average[1], average[2])
    z = loc + torch.randn(n_draws, size, device=mode.device) @ T.T
    return mode + z @ scale.T, {"elbo": torch.stack(elbo).cpu().numpy()}


def nuts(target, mode, scale, *, n_draws=1000, n_warmup=200, n_chains=2,
         target_accept=0.8, max_tree_depth=8, seed=0, show_progress=True):
    """
    No U-Turn sampler of Pyro, chains one after the other, ``n_draws`` in total.

    Returns:
        ``(draws [n_draws, size], diagnostics)`` with ``max_rhat``, ``min_ess`` and
        ``n_divergent``. Warns when they say that the chains did not converge.
    """
    try:
        import pyro
        from pyro.infer import MCMC, NUTS
        from pyro.ops.stats import effective_sample_size, split_gelman_rubin
    except ImportError as e:
        raise ImportError(
            "engine='nuts' needs Pyro: pip install 'scritmo[bayes]'"
        ) from e

    # the sampler runs in double precision, the likelihood in the precision of the model
    dtype, mode, scale = mode.dtype, mode.double(), scale.double()
    per_chain = -(-n_draws // n_chains)
    chains, n_divergent = [], 0
    for chain in range(n_chains):
        pyro.set_rng_seed(seed + chain)
        kernel = NUTS(
            potential_fn=lambda p: -target((mode + scale @ p["z"]).to(dtype)),
            adapt_mass_matrix=False,  # already standard normal in these coordinates
            target_accept_prob=target_accept,
            max_tree_depth=max_tree_depth,
        )
        mcmc = MCMC(
            kernel, num_samples=per_chain, warmup_steps=n_warmup,
            initial_params={"z": torch.randn_like(mode)},
            disable_progbar=not show_progress,
        )
        mcmc.run()
        chains.append(mcmc.get_samples()["z"].detach())
        n_divergent += len(mcmc.diagnostics()["divergences"]["chain 0"])

    draws = torch.stack(chains) @ scale.T + mode  # [chains, draws, size]
    # a phase may go round the clock: judge it by its sine and cosine
    parts = target.split(draws)
    phase = parts.pop("acrophase", None)
    checked = [x.reshape(*draws.shape[:2], -1) for x in parts.values()]
    if phase is not None:
        checked += [phase.cos(), phase.sin()]
    checked = torch.cat(checked, dim=-1)
    info = dict(
        max_rhat=float(split_gelman_rubin(checked, 0, 1).max()),
        min_ess=float(effective_sample_size(checked, 0, 1).min()),
        n_divergent=n_divergent,
    )
    if info["max_rhat"] > 1.05 or info["min_ess"] < 100 or n_divergent > 0.01 * per_chain * n_chains:
        warnings.warn(
            f"NUTS may not have converged: max R-hat {info['max_rhat']:.3f}, min effective "
            f"draws {info['min_ess']:.0f}, {n_divergent} divergences. Increase n_warmup or "
            "n_draws.", stacklevel=2,
        )
    return draws.reshape(-1, len(mode)).to(dtype), info


def fit_engine(model, y, engine, *, priors=None, template_phase=None, cell_chunk=4096,
               seed=0, **options):
    """
    Run ``engine`` on a built model. ``options`` go to :func:`svi` or :func:`nuts`.

    Returns:
        ``(target, draws, info)``; ``draws`` is [n, size], see :meth:`.LogPosterior.split`.
    """
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine {engine!r}. Use 'mle' or one of {ENGINES}.")
    torch.manual_seed(seed)
    target = LogPosterior(model, y, priors, template_phase, cell_chunk)
    mode, scale = laplace(target)
    if engine == "nuts":
        draws, info = nuts(target, mode, scale, seed=seed, **options)
    else:
        draws, info = svi(target, mode, scale, **options)
    return target, draws, info
