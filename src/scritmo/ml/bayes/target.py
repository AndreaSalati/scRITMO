"""The log posterior of the gene parameters of a built Scritmo model."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ..misc.power_spherical.power_spherical import log_von_mises
from ..model import parameters as par

GENE_PARAMETERS = ("m_g", "log_amp", "acrophase", "log_disp")


@dataclass
class Priors:
    """
    Weak priors, independent between genes. The centres are set in
    :class:`LogPosterior`.

    ``k_phase`` is the real concentration of the Von Mises prior. It is not the ``k_beta`` of
    the maximum likelihood fit, which acts far more strongly than its value says
    (``OPEN_POINTS.md``).
    """

    mesor_sd: float = 1.0  # normal around the starting mesor, natural log units
    amp_sd: float = 1.0  # half normal on the amplitude, natural log units
    k_phase: float = 2.0  # Von Mises around the template phase
    log_disp_mean: float = -2.0  # normal on the log dispersion
    log_disp_sd: float = 1.5


class _CellLogLikelihood(nn.Module):
    """Gives ``functional_call`` a forward that returns the likelihood of each cell."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, y, cells):
        return self.model.cell_log_likelihood(y, cells)


class LogPosterior:
    """
    ``log p(gene parameters | counts)`` up to a constant, as a function of one flat vector.

    The vector holds the trainable gene parameters of ``model`` in the model's own
    unconstrained form (``m_g``, ``log_amp``, ``acrophase``, ``log_disp``), so the likelihood
    is the model's. The priors are centred on the mesors the model starts from and on the
    template phases.

    Args:
        model: A built model, on the device to use.
        y: Counts, [1 or Nx, cells, genes].
        priors: :class:`Priors`.
        template_phase: Centre of the phase prior. None: the phases the model starts from.
        cell_chunk: Cells per likelihood evaluation, to bound the memory.
    """

    def __init__(self, model, y, priors=None, template_phase=None, cell_chunk=4096):
        self.priors = priors or Priors()
        self._check(model)
        self.model = model
        self.y = y[:1]
        self.n_cells = y.shape[1]
        self.cell_chunk = cell_chunk
        self._cell_ll = _CellLogLikelihood(model)

        free = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if model.noise_model == "poisson":
            free.pop("log_disp", None)
        self.shapes = {n: free[n].shape for n in GENE_PARAMETERS if n in free}
        self.start = torch.cat([free[n].detach().reshape(-1) for n in self.shapes])
        self.mesor_0 = model.m_g.detach().clone()
        self.phase_0 = (
            model.acrophase.detach().clone()
            if template_phase is None
            else torch.as_tensor(template_phase, dtype=torch.float32, device=y.device)
        )

    @staticmethod
    def _check(model):
        if model.unspliced_mode or model.fixed_cell_mode or model.entropy_factor:
            raise NotImplementedError(
                "engine='svi' and 'nuts' do not support unspliced data, known cell phases "
                "or entropy_factor."
            )
        other = [
            n for n, p in model.named_parameters()
            if p.requires_grad and n not in GENE_PARAMETERS
        ]
        if other:
            raise NotImplementedError(
                f"engine='svi' and 'nuts' cannot fit the parameters {other}."
            )

    def split(self, v):
        """The flat vector(s) [..., size] as ``{parameter name: tensor}``."""
        out, i = {}, 0
        for name, shape in self.shapes.items():
            n = int(np.prod(shape)) if len(shape) else 1
            out[name] = v[..., i : i + n].reshape((*v.shape[:-1], *shape))
            i += n
        return out

    def log_prior(self, v):
        """Log prior density of the flat vector, with the Jacobian of the amplitude."""
        p, pr, total = self.split(v), self.priors, 0.0
        if "m_g" in p:
            total = total - 0.5 * ((p["m_g"] - self.mesor_0) / pr.mesor_sd).square().sum()
        if "log_amp" in p:
            m = self.model
            amp = par.amplitude(p["log_amp"], m.log_amp_fn, m.max_amp)
            log_jac = torch.log(amp)
            if m.log_amp_fn == "logit":
                log_jac = log_jac + nn.functional.logsigmoid(-p["log_amp"])
            total = total + (log_jac - 0.5 * (amp / pr.amp_sd).square()).sum()
        if "acrophase" in p:
            total = total + log_von_mises(p["acrophase"], self.phase_0, pr.k_phase).sum()
        if "log_disp" in p:
            z = (p["log_disp"] - pr.log_disp_mean) / pr.log_disp_sd
            total = total - 0.5 * z.square().sum()
        return total

    def log_likelihood(self, v, cells):
        """Log likelihood of each of ``cells`` (indices or a slice), phases summed out."""
        params = {f"model.{n}": x for n, x in self.split(v).items()}
        return torch.func.functional_call(
            self._cell_ll, params, (self.y[:, cells], cells)
        )

    def minibatch(self, v, batch_size):
        """Unbiased estimate of the log posterior from ``batch_size`` random cells."""
        if batch_size >= self.n_cells:
            ll = self.log_likelihood(v, slice(None)).sum()
        else:
            cells = torch.randint(self.n_cells, (batch_size,), device=v.device)
            ll = self.log_likelihood(v, cells).sum() * (self.n_cells / batch_size)
        return ll + self.log_prior(v)

    def chunks(self):
        for i in range(0, self.n_cells, self.cell_chunk):
            yield slice(i, min(i + self.cell_chunk, self.n_cells))

    def value_and_grad(self, v):
        """Log posterior over all cells and its gradient, one chunk of cells at a time."""
        with torch.enable_grad():
            v = v.detach().requires_grad_()
            lp = self.log_prior(v)
            (grad,) = torch.autograd.grad(lp, v)
            # summed in double: the total is large and NUTS needs small differences of it
            value = lp.detach().double()
            for cells in self.chunks():
                ll = self.log_likelihood(v, cells)
                grad = grad + torch.autograd.grad(ll.sum(), v)[0]
                value = value + ll.detach().double().sum()
        return value, grad

    def __call__(self, v):
        """Log posterior over all cells; differentiable once."""
        return _ValueAndGrad.apply(v, self)

    def hessian(self, v):
        """Second derivatives of the log posterior at ``v``."""
        v = v.detach()
        H = torch.autograd.functional.hessian(self.log_prior, v).double()
        for cells in self.chunks():
            H = H + torch.autograd.functional.hessian(
                lambda u: self.log_likelihood(u, cells).sum(), v
            ).double()
        return (H + H.T) / 2


class _ValueAndGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, target):
        value, grad = target.value_and_grad(v)
        ctx.save_for_backward(grad)
        return value

    @staticmethod
    def backward(ctx, g):
        (grad,) = ctx.saved_tensors
        return (g * grad).to(grad.dtype), None
