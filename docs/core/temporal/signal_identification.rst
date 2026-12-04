.. _signal_identification:

***********************************************************************
Signal identification (:mod:`~gdt.core.temporal.signal_identification`)
***********************************************************************

Use :class:`~gdt.core.temporal.signal_identification.BayesianBlocksLightcurve` to fit
a background, identify a transient, and estimate its count duration in a
binned light curve. Include off-source data on both sides. Select detectors
and the energy range with your mission package, then supply a
:class:`~gdt.core.data_primitives.TimeBins` with observed counts, bin edges in
seconds relative to an epoch, and live seconds per bin.

The tutorial compares this method with :class:`~gdt.core.temporal.duration.Duration`
and the published GRB 160408A durations using three Fermi/GBM detectors.

.. toctree::
   :maxdepth: 1

   ../../examples/BayesianBlocksLightcurve_example

:download:`Download the Jupyter notebook <../../examples/BayesianBlocksLightcurve_example.ipynb>`
to run the analysis.

Finding a signal
================

This example uses sixty one-second bins with a ten-second increase in
counts. The low-level :func:`~gdt.core.temporal.signal_identification.bayesian_blocks`
returns edge indices for slicing the original bins.

    >>> import numpy as np
    >>> from gdt.core.data_primitives import TimeBins
    >>> from gdt.core.temporal.signal_identification import BayesianBlocksLightcurve, bayesian_blocks
    >>> edges = np.arange(61.)
    >>> counts = np.full(60, 60)
    >>> counts[25:35] += 160
    >>> lightcurve = TimeBins(counts, edges[:-1], edges[1:], np.ones(60))
    >>> bayesian_blocks(lightcurve).tolist()
    [0, 25, 35, 60]

Use the iterative estimator to obtain signal bounds in seconds and the
off-source intervals used for the final background model.

    >>> fit = BayesianBlocksLightcurve(lightcurve)
    >>> fit.compute_bayesian_blocks(p0=0.05)
    >>> list(map(float, fit.signal_range.as_tuple()))
    [25.0, 35.0]
    >>> [tuple(map(float, interval.as_tuple())) for interval in fit.bkg_times]
    [(0.0, 25.0), (35.0, 60.0)]

The algorithm fits a GDT polynomial background to the off-source bins and
uses its expected counts as effective exposure in the binned Poisson fitness
of Scargle et al. (2013). This time transformation accounts for the varying
background when choosing change points. For peak detection, each resulting
block is assigned its total observed counts divided by its original live
exposure in seconds. Strict local maxima and their prominence bases on those
rates delimit the signal. The algorithm buffers that interval and repeats the
background fit, increasing its order from zero to two when supported by the
data. Gaps and dead bins delimit independent segments for change-point and peak
identification. If several live segments contain peaks, the reported signal
interval spans the first through the last peak's bounding blocks. An event at
an observation boundary may require a longer observation.

The fitted object provides the input-bin indices of all block edges, the
rebinned light curve, background counts per input bin, and the off-source
times actually used for the final fit. Repetition of an exclusion interval
counts as convergence. Inspect ``converged`` and ``iterations`` after an
iteration-limit warning. A missing peak raises ``RuntimeError``.

Measuring duration
==================

Measure the central 50% and 90% of the cumulative net counts within the
identified interval. The signed lower errors occupy the first row of
``errors`` and the upper errors occupy the second row.

    >>> fit.duration([0.5, 0.9]).round(2).tolist()
    [5.0, 8.5]
    >>> errors = fit.duration_error([0.5, 0.9], nsamples=32, rng=2026)
    >>> errors.shape
    (2, 2)

Duration uses cumulative background-subtracted counts sampled at observed bin
ends, preserving the previous GDT duration convention. T100 spans the end of
the first signal bin to the end of the last. Simulation error bounds include
the endpoint binning error. A failed simulated detection raises an exception.
For absolute times, supply a scalar Astropy epoch. The returned interval
uses the same time scale.

    >>> from astropy.time import Time
    >>> epoch = Time("2020-01-01T00:00:00", scale="tt")
    >>> fit.signal_times(epoch).isot.tolist()
    ['2020-01-01T00:00:25.000', '2020-01-01T00:00:35.000']

Compatibility
=============

As in GDT, the signal stops at the upper edge of the last selected bin.
The original bc-tools implementation reported the upper edge of the following
bin. A legacy bc-tools signal endpoint can therefore differ by one input bin.

The ``gdt.core.temporal.signal_identification`` import follows bc-tools when selecting
peaks in observed rates. The existing ``gdt.core.temporal.BayesianBlocksLightcurve``
import preserves GDT's historical choice of background-subtracted rates for
peak identification. Both APIs compute change points using the same effective
exposure for a given fitted background. Their selected intervals, and therefore
later background fits, may differ. The ``gdt.misc.bayesian_blocks`` import
continues to expose the same low-level segmentation function.

Reference/API
=============

.. automodapi:: gdt.core.temporal.signal_identification
   :no-inheritance-diagram:
