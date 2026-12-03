Identifying a transient with iterative Bayesian Blocks
======================================================

Use this estimator on a binned count light curve containing a transient and
enough background on both sides. Select the detectors and energy range with
your mission package, then pass a :class:`~gdt.core.data_primitives.TimeBins`
with counts, bin edges in seconds relative to an epoch, and live exposure per
bin. Preserve dead time and gaps when forming the light curve.

For an example using the three Fermi/GBM detectors selected in the burst catalog
to measure T50 and T90 for GRB 160408A, download the
:download:`Bayesian Blocks notebook <../examples/BayesianBlocksLightcurve_example.ipynb>`.

.. code-block:: python

    from gdt.core.signal_identification import BayesianBlocksLightcurve

    fit = BayesianBlocksLightcurve(lightcurve)
    fit.compute_bayesian_blocks(p0=0.05)
    on_source = fit.signal_range
    background_intervals = [interval.as_tuple() for interval in fit.bkg_times]
    t50, t90 = fit.duration([0.5, 0.9])
    errors = fit.duration_error([0.5, 0.9], nsamples=100, rng=2026)

The algorithm fits a GDT polynomial background to the off-source bins and
uses its expected counts as effective exposure in the binned Poisson fitness
of Scargle et al. (2013). This time transformation accounts for the varying
background when choosing change points. For peak detection, each resulting
block is assigned its total observed counts divided by its original live
exposure in seconds. Strict local maxima and their prominence bases on those
rates delimit the signal. The algorithm buffers that interval and repeats the
background fit, increasing its order from zero to two when supported by the data. Gaps and
dead bins create boundaries. The algorithm needs an interior peak in a live
segment. An event at an observation boundary may require a longer observation.

The fitted object provides the input-bin indices of all block edges, the
rebinned light curve, background counts per input bin, and the off-source
times actually used for the final fit. Repetition of an exclusion interval
counts as convergence. Inspect ``converged`` and ``iterations`` after an
iteration-limit warning. A missing peak raises ``RuntimeError``.

Duration uses cumulative background-subtracted counts sampled at observed bin
ends, preserving the previous GDT duration convention. T100 spans the end of
the first signal bin to the end of the last. Simulation error bounds include
the endpoint binning error. A failed simulated detection raises an exception.
For absolute times, pass the scalar Astropy trigger epoch to
``fit.signal_times(trigger_time)``. This preserves the epoch's time scale.

As in GDT, the signal stops at the upper edge of the last selected bin.
The original bc-tools implementation reported the upper edge of the following
bin. A legacy bc-tools signal endpoint can therefore differ by one input bin.

The ``gdt.core.signal_identification`` import follows bc-tools when selecting
peaks in observed rates. The existing ``gdt.core.temporal.BayesianBlocksLightcurve``
import preserves GDT's historical choice of background-subtracted rates for
peak identification. Both APIs compute change points using the same effective
exposure for a given fitted background. Their selected intervals, and therefore
later background fits, may differ. The ``gdt.misc.bayesian_blocks`` import
continues to expose the same low-level segmentation function.

.. automodule:: gdt.core.signal_identification
   :members:
   :imported-members:
