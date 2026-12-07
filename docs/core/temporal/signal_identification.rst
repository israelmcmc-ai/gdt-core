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


The algorithm fits a GDT polynomial background to the off-source bins and
uses its expected counts as effective exposure in the binned Poisson fitness
of Scargle et al. (2013). This time transformation accounts for the varying
background when choosing change points. To find peaks, subtract the expected
background counts from the observed counts in each block and divide by its
live exposure in seconds.
Strict local maxima and their prominence bases in these net rates delimit
the signal. The algorithm buffers that interval and repeats the
background fit, increasing its order from zero to two when supported by the
data. Gaps and dead bins delimit independent segments for change-point and peak
identification. If several live segments contain peaks, the reported signal
interval spans the first through the last peak's bounding blocks. An event at
an observation boundary may require a longer observation.

Duration uses cumulative background-subtracted counts sampled at observed bin
ends, preserving the previous GDT duration convention. T100 spans the end of
the first signal bin to the end of the last. Simulation error bounds include
the endpoint binning error.

Reference/API
=============

.. automodapi:: gdt.core.temporal.signal_identification
   :no-inheritance-diagram:
