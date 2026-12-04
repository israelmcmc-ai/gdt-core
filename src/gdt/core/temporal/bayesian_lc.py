"""GDT temporal API for iterative background and signal identification."""
from .signal_identification.lightcurve import (
    BayesianBlocksLightcurve as _BayesianBlocksLightcurve,
    _net_block_rates,
)

__all__ = ["BayesianBlocksLightcurve"]


class BayesianBlocksLightcurve(_BayesianBlocksLightcurve):
    """Historical GDT temporal estimator using background-subtracted rates for peaks.

    The two APIs use the same expected-background exposure for segmentation.
    Import from gdt.core.temporal.signal_identification to select peaks in observed rates.
    """

    _peak_rates = staticmethod(_net_block_rates)
