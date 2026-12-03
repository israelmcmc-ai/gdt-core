"""Iterative Bayesian Blocks and polynomial background estimation."""
import warnings

import numpy as np
from astropy.time import Time, TimeDelta
from scipy.signal import argrelmax, peak_prominences

from gdt.core.background.binned import Polynomial
from gdt.core.binning.binned import rebin_by_time
from gdt.core.data_primitives import TimeBins, TimeRange

from .blocks import bayesian_blocks, _edge_tolerance, _segments, _validate


def _outside(lc, start, stop):
    before = (lc.hi_edges - start) <= _edge_tolerance(lc.hi_edges, start)
    after = (stop - lc.lo_edges) <= _edge_tolerance(lc.lo_edges, stop)
    return before | after


def _background(lc, mask, order):
    """Choose the highest supported order giving positive live-bin predictions."""
    positive = np.count_nonzero(lc.counts[mask])
    if positive == 0:
        raise RuntimeError("No positive counts available to fit the background")
    live = lc.exposure > 0
    for degree in range(min(order, positive - 1), -1, -1):
        model = Polynomial(lc.counts[mask, None], lc.lo_edges[mask],
                           lc.hi_edges[mask], lc.exposure[mask])
        try:
            model.fit(degree)
        except (np.linalg.LinAlgError, RuntimeError):
            continue
        rates, _ = model.interpolate(lc.lo_edges, lc.hi_edges)
        expected = rates[:, 0] * lc.exposure
        if np.isfinite(expected).all() and np.all(expected[live] > 0):
            return model, expected
    raise RuntimeError("Could not fit a positive background to the live bins")


def _net_block_rates(blocks, expected, starts):
    """Observed minus background counts per physical live second in each block."""
    background = np.add.reduceat(expected, starts)
    return np.divide(blocks.counts - background, blocks.exposure,
                     out=np.zeros_like(background), where=blocks.exposure > 0)


def _signal_blocks(lc, block_rates, edges):
    # A prominence needs background on both sides within the same live segment.
    candidates = []
    cuts = np.searchsorted(edges, _segments(lc))
    for start, stop in zip(cuts[:-1], cuts[1:]):
        rates = block_rates[start:stop]
        peaks = argrelmax(rates)[0]
        if peaks.size:
            _, left, right = peak_prominences(rates, peaks)
            candidates.append((start + min(left) + 1, start + max(right) - 1))
    if not candidates:
        raise RuntimeError("Could not identify a signal peak bracketed by background")
    return candidates[0][0], candidates[-1][1]


class BayesianBlocksLightcurve:
    """Identify a transient in a GDT TimeBins light curve (relative seconds).

    Accessing the results fits the light curve with default settings. Call
    compute_bayesian_blocks explicitly for different priors or initial bounds.
    """

    def __init__(self, lc):
        _validate(lc)
        self._lc = lc
        self._lc_bayes = None
        self._bb_args = None

    @property
    def lightcurve(self):
        """Input counts, exposure and bin edges."""
        return self._lc

    @property
    def block_indices(self):
        """Indices of block edges, including the exclusive final index."""
        self._compute_bayesian_blocks()
        return self._lc_bb_index.copy()

    @property
    def converged(self):
        """Whether the background exclusion interval stabilized or repeated."""
        self._compute_bayesian_blocks()
        return self._converged

    @property
    def iterations(self):
        """Number of background fits in the most recent segmentation."""
        self._compute_bayesian_blocks()
        return self._iterations

    @staticmethod
    def _peak_rates(blocks, expected, starts):
        """bc-tools selects peaks in observed counts per physical live second."""
        return blocks.rates

    def compute_bayesian_blocks(self, p0=0.05, buffer_blocks=5,
                                signal_range=None, max_iter=100):
        """Fit background and segment counts using its expectation as exposure.

        The signal identification API finds peaks in observed block rates.
        The temporal compatibility API uses background-subtracted block rates.
        The polynomial order rises from zero to two. Exclude peaks and up to
        buffer_blocks times their boundary block widths on each side of the
        signal. An optional TimeRange or (start, stop) pair supplies an initial
        exclusion in relative seconds. Repeated exclusions terminate iteration.
        A capped fit is available with converged=False. A light curve without
        an interior peak raises RuntimeError.
        """
        lc = self.lightcurve
        if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if not np.isfinite(buffer_blocks) or buffer_blocks < 0:
            raise ValueError("buffer_blocks must be finite and nonnegative")
        if isinstance(signal_range, TimeRange):
            signal_range = signal_range.as_tuple()
        live = lc.exposure > 0
        mask = live.copy()
        if signal_range is not None:
            start, stop = signal_range
            if not np.isfinite([start, stop]).all() or start >= stop:
                raise ValueError("signal_range must have increasing, finite endpoints")
            mask &= _outside(lc, start, stop)

        seen = set()
        converged = False
        for iteration in range(max_iter):
            model, expected = _background(lc, mask, min(iteration, 2))
            effective = TimeBins(lc.counts, lc.lo_edges, lc.hi_edges, expected)
            edges = bayesian_blocks(effective, p0=p0)
            starts = edges[:-1]
            counts = np.add.reduceat(lc.counts, starts)
            exposure = np.add.reduceat(lc.exposure.astype(float), starts)
            blocks = TimeBins(counts, lc.lo_edges[starts], lc.hi_edges[edges[1:] - 1], exposure)
            rates = self._peak_rates(blocks, expected, starts)
            first, last = _signal_blocks(lc, rates, edges)
            start, stop = blocks.lo_edges[first], blocks.hi_edges[last]
            left_pad = min(buffer_blocks * blocks.widths[first], (start - lc.lo_edges[0]) / 2)
            right_pad = min(buffer_blocks * blocks.widths[last], (lc.hi_edges[-1] - stop) / 2)
            # Retain at least the outermost off-source block at each boundary.
            left = max(start - left_pad, blocks.hi_edges[0])
            right = min(stop + right_pad, blocks.lo_edges[-1])
            next_mask = live & _outside(lc, left, right)
            key = next_mask.tobytes()
            if iteration >= 2 and key in seen:
                converged = True
                break
            seen.add(key)
            if iteration + 1 < max_iter:
                mask = next_mask

        if not converged:
            warnings.warn("Maximum number of background iterations reached", RuntimeWarning,
                          stacklevel=2)
        # Commit one consistent fit, including the bins actually used by its model.
        self._lc_bayes = blocks
        self._lc_bb_index = edges
        self._lc_bkg_counts = expected
        self._bkg_model = model
        self._signal_range = (start, stop)
        segments = _segments(lc)
        self._bkg_times = []
        for a, b in zip(segments[:-1], segments[1:]):
            changes = np.flatnonzero(np.diff(np.r_[False, mask[a:b], False]))
            for first, last in changes.reshape(-1, 2):
                self._bkg_times.append((lc.lo_edges[a + first], lc.hi_edges[a + last - 1]))
        self._iterations = iteration + 1
        self._converged = converged
        self._bb_args = dict(p0=p0, buffer_blocks=buffer_blocks, signal_range=signal_range,
                             max_iter=max_iter)

    def _compute_bayesian_blocks(self):
        if self._lc_bayes is None:
            self.compute_bayesian_blocks()

    def plot(self, ax=None, rebin_dt=None, subtract_bkg=False):
        """Plot counts per second, fitted blocks and the inferred signal interval."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        lc = self.lightcurve
        fitted = self.bkg_counts
        observed = lc.counts - fitted if subtract_bkg else lc.counts
        view = TimeBins(observed, lc.lo_edges, lc.hi_edges, lc.exposure.astype(float),
                        count_uncerts=lc.count_uncertainty)
        if rebin_dt is not None:
            view = view.rebin(rebin_by_time, rebin_dt)
        ax.errorbar(view.centroids, view.rates, xerr=view.widths / 2,
                    yerr=view.rate_uncertainty, fmt='none', color='.7', label='Raw data')

        blocks = self.bb_lightcurve
        block_rates = blocks.rates
        if subtract_bkg:
            block_rates = _net_block_rates(blocks, fitted, self.block_indices[:-1])
        block_model = np.repeat(block_rates, np.diff(self.block_indices))
        background_rate = np.divide(fitted, lc.exposure, out=np.zeros_like(fitted),
                                    where=lc.exposure > 0)
        cuts = _segments(lc)
        for start, stop in zip(cuts[:-1], cuts[1:]):
            if lc.exposure[start] > 0:
                times = np.r_[lc.lo_edges[start:stop], lc.hi_edges[stop - 1]]
                ax.stairs(block_model[start:stop], times, baseline=None,
                          color='C0', label='Bayesian blocks' if start == 0 else None)
                if not subtract_bkg:
                    ax.plot(lc.centroids[start:stop], background_rate[start:stop], ':',
                            color='red', label='Fitted background' if start == 0 else None)
        ax.axvline(self.signal_range.tstart, ls='--', color='olive', label='Signal interval')
        ax.axvline(self.signal_range.tstop, ls='--', color='olive')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Background-subtracted rate (Hz)' if subtract_bkg else 'Rate (Hz)')
        ax.legend()
        return ax

    @property
    def bb_lightcurve(self):
        """Counts in fitted blocks with their physical exposure."""
        self._compute_bayesian_blocks()
        return self._lc_bayes

    @property
    def bkg_counts(self):
        """Expected background counts in the original bins."""
        self._compute_bayesian_blocks()
        return self._lc_bkg_counts

    @property
    def bkg_model(self):
        """Fitted GDT Polynomial background rate model."""
        self._compute_bayesian_blocks()
        return self._bkg_model

    @property
    def bkg_times(self):
        """Contiguous TimeRanges actually used in the background fit."""
        self._compute_bayesian_blocks()
        return [TimeRange(*bounds) for bounds in self._bkg_times]

    @property
    def signal_range(self):
        """Start and stop edges of the detected interval, in relative seconds."""
        self._compute_bayesian_blocks()
        return TimeRange(*self._signal_range)

    def signal_times(self, reference):
        """Return the two signal boundaries as Astropy Time relative to a scalar epoch."""
        if not isinstance(reference, Time) or not reference.isscalar:
            raise TypeError("reference must be a scalar astropy.time.Time")
        return reference + TimeDelta(self.signal_range.as_tuple(), format="sec")

    def duration(self, quantile):
        """Symmetric quantile duration in seconds, sampled at observed bin ends.

        Preserves the GDT upper-edge convention: T100 runs from the end of
        the first signal bin to the end of the last. A downward fluctuation
        in cumulative net counts uses the first upward crossing of a level.
        """
        self._compute_bayesian_blocks()
        quantile = np.asarray(quantile, dtype=float)
        if not np.all((quantile >= 0) & (quantile <= 1)):
            raise ValueError("quantile must lie between zero and one")
        lc = self.lightcurve
        start, stop = self._signal_range
        keep = (lc.lo_edges >= start) & (lc.hi_edges <= stop) & (lc.exposure > 0)
        net = np.cumsum(lc.counts[keep] - self.bkg_counts[keep])
        if net[-1] <= 0:
            raise RuntimeError("Signal interval has no positive net counts")
        lo = lc.lo_edges[keep]
        times = lc.hi_edges[keep]

        def crossing(level):
            if level <= 0:
                return times[0]
            if level >= 1:
                return times[-1]
            target = level * net[-1]
            i = np.flatnonzero(net >= target)[0]
            if i == 0:
                return times[0]
            fraction = (target - net[i - 1]) / (net[i] - net[i - 1])
            # A dead-time gap cannot contribute counts; interpolate within the bin.
            return lo[i] + fraction * (times[i] - lo[i])

        tail = (1 - quantile.ravel()) / 2
        durations = np.asarray([crossing(1 - q) - crossing(q) for q in tail])
        return durations.reshape(quantile.shape) if quantile.ndim else durations.item()

    def duration_error(self, quantile, containment=.68, nsamples=100, *, rng=None):
        """Estimate lower and upper duration errors (seconds) by Poisson refits.

        rng accepts a seed or numpy.random.Generator. Bounds are median-relative
        sample quantiles with the half-sum of the two endpoint bin widths added
        as binning uncertainty. A failed simulated detection raises RuntimeError.
        """
        self._compute_bayesian_blocks()
        if not isinstance(nsamples, (int, np.integer)) or nsamples < 1:
            raise ValueError("nsamples must be a positive integer")
        containment = np.asarray(containment)
        if not np.all((containment > 0) & (containment <= 1)):
            raise ValueError("containment must lie in (0, 1]")
        rng = np.random.default_rng(rng)
        lc = self.lightcurve
        start, stop = self._signal_range
        first = np.searchsorted(lc.lo_edges, start)
        end = np.searchsorted(lc.hi_edges, stop) + 1
        block_rates = np.repeat(self.bb_lightcurve.rates, np.diff(self.block_indices))
        mean = self.bkg_counts.copy()
        mean[first:end] = block_rates[first:end] * lc.exposure[first:end]
        samples = []
        for _ in range(nsamples):
            sim = TimeBins(rng.poisson(mean), lc.lo_edges, lc.hi_edges, lc.exposure)
            fit = type(self)(sim)
            fit.compute_bayesian_blocks(**self._bb_args)
            samples.append(fit.duration(quantile))
        tail = (1 - containment) / 2
        bounds = np.quantile(samples, [tail, 1 - tail], axis=0) - np.median(samples, axis=0)
        bin_error = (lc.widths[first] + lc.widths[end - 1]) / 2
        bounds[0] -= bin_error
        bounds[1] += bin_error
        return bounds
