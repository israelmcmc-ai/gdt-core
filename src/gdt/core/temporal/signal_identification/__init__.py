"""Signal identification for binned detector count data."""
from .blocks import bayesian_blocks
from .lightcurve import BayesianBlocksLightcurve

__all__ = ["bayesian_blocks", "BayesianBlocksLightcurve"]
