"""
Bayesian engines: a distribution over the gene parameters instead of one best value.

``Scritmo.fit(..., engine="svi" | "nuts")`` runs them. The cell phases are summed out of the
likelihood, as in the maximum likelihood fit, so only the gene parameters are sampled.

- :mod:`.target`: the log posterior of the gene parameters, the only thing the engines see;
- :mod:`.engines`: Laplace start, SVI (torch only) and NUTS (Pyro);
- :mod:`.draws`: what is done with the draws: gene table, cell phases, sigma_bio.
"""

from .draws import GeneDraws
from .engines import ENGINES, fit_engine
from .target import LogPosterior, Priors

__all__ = ["ENGINES", "GeneDraws", "LogPosterior", "Priors", "fit_engine"]
