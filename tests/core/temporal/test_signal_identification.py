from itertools import combinations

import numpy as np
import pytest
from astropy.time import Time

from gdt.core.data_primitives import TimeBins, TimeRange
from gdt.core.temporal.signal_identification import BayesianBlocksLightcurve, bayesian_blocks


def lightcurve(counts, exposure=None):
    starts = np.arange(len(counts), dtype=float)
    return TimeBins(counts, starts, starts + 1,
                    np.ones_like(starts) if exposure is None else exposure)


def test_dynamic_program_agrees_with_exhaustive_partitions():
    counts = np.array([0, 1, 13, 12, 1, 0])
    exposure = np.array([.8, 1., .7, 1., .9, .5])
    penalty = 2.0

    def score(edges):
        total = 0.
        for lo, hi in zip(edges[:-1], edges[1:]):
            n = sum(counts[lo:hi])
            total += (n * np.log(n / sum(exposure[lo:hi])) if n else 0.) - penalty
        return total

    partitions = [(0, *cuts, len(counts)) for n in range(len(counts))
                  for cuts in combinations(range(1, len(counts)), n)]
    actual = bayesian_blocks(lightcurve(counts, exposure), ncp_prior=penalty)
    assert tuple(actual) == max(partitions, key=score)


def test_boundaries_and_priors():
    assert list(bayesian_blocks(lightcurve([0]))) == [0, 1]
    assert list(bayesian_blocks(lightcurve([1, 20, 1]), ncp_prior=0)) == [0, 1, 2, 3]
    assert list(bayesian_blocks(lightcurve([2, 4, 0, 9], [1, 2, 0, 1]))) == [0, 2, 3, 4]
    with pytest.raises(ValueError, match="zero-exposure"):
        bayesian_blocks(lightcurve([2, 4], [1, 0]))
    with pytest.raises(ValueError, match="p0"):
        bayesian_blocks(lightcurve([1]), p0=1.1)


def test_fit_gap_and_zero_exposure():
    starts = np.r_[np.arange(15.), np.arange(25., 60.)]
    exposure = np.ones_like(starts)
    exposure[3:5] = 0
    counts = 15 * exposure
    counts[24:29] += 80
    lc = TimeBins(counts, starts, starts + 1, exposure)
    fit = BayesianBlocksLightcurve(lc)
    fit.compute_bayesian_blocks(signal_range=TimeRange(33, 40))
    assert fit.converged
    assert fit.signal_range.as_tuple() == (34., 39.)
    np.testing.assert_allclose(fit.bkg_counts, 15 * exposure)
    assert 15 in fit.block_indices
    assert sum(fit.bb_lightcurve.counts) == sum(counts)
    assert all(t.tstop <= 15 or t.tstart >= 25 for t in fit.bkg_times)
    reference = Time('2016-12-31T23:59:30', scale='utc')
    np.testing.assert_allclose((fit.signal_times(reference) - reference).sec, [34, 39])


def test_background_exposure_for_change_points_and_live_rates_for_peaks():
    # A rising background with unequal bin livetimes and two injected excesses.
    t = np.arange(60)
    exposure = np.where(t % 2 == 0, 0.5, 1.0)
    background_rate = 10 + 4 * t
    rate = background_rate.copy()
    rate[20:24] += 60
    rate[30:37] += 30
    lc = lightcurve(rate * exposure, exposure)
    fit = BayesianBlocksLightcurve(lc)
    fit.compute_bayesian_blocks()

    # Dividing out the smooth background in the Poisson fitness resolves
    # both excesses without adding change points along the baseline ramp.
    np.testing.assert_allclose(fit.bkg_counts, background_rate * exposure)
    np.testing.assert_array_equal(fit.block_indices, [0, 20, 24, 30, 37, 60])
    assert not np.array_equal(fit.block_indices, bayesian_blocks(lc))

    # Of those two blocks, only the first is a physical count-rate maximum:
    # the later block averages 172 counts/s and its right neighbor 202.
    expected_rates = np.add.reduceat(lc.counts, fit.block_indices[:-1]) / fit.bb_lightcurve.exposure
    np.testing.assert_allclose(fit.bb_lightcurve.rates, expected_rates)
    np.testing.assert_allclose(expected_rates[-2:], [172., 202.])
    assert fit.signal_range.as_tuple() == (20., 24.)

    from gdt.core.temporal import BayesianBlocksLightcurve as TemporalLightcurve
    temporal = TemporalLightcurve(lc)
    temporal.compute_bayesian_blocks()
    np.testing.assert_array_equal(temporal.block_indices, fit.block_indices)
    assert temporal.signal_range.as_tuple() == (20., 37.)


def test_duration_seed_and_convergence():
    counts = np.full(60, 60)
    counts[25:35] += 160
    fit = BayesianBlocksLightcurve(lightcurve(counts))
    with pytest.warns(RuntimeWarning, match="iterations"):
        fit.compute_bayesian_blocks(max_iter=1)
    assert fit.iterations == 1
    assert not fit.converged
    fit.compute_bayesian_blocks()
    assert fit.iterations >= 3
    np.testing.assert_allclose(fit.duration([.5, 1]), [5., 9.])
    first = fit.duration_error([.5, .9], [.68, .95], nsamples=5, rng=8)
    np.testing.assert_array_equal(first, fit.duration_error([.5, .9], [.68, .95], nsamples=5, rng=8))
    assert first.shape == (2, 2, 2)


@pytest.mark.parametrize("counts", [[0] * 20, [3] * 20, [90] * 5 + [3] * 15])
def test_no_bracketed_detection(counts):
    with pytest.raises(RuntimeError):
        BayesianBlocksLightcurve(lightcurve(counts)).compute_bayesian_blocks()


def test_compatibility_imports():
    from gdt.core.temporal import BayesianBlocksLightcurve as previous_fit
    from gdt.core.temporal.bayesian_lc import BayesianBlocksLightcurve as previous_module_fit
    from gdt.misc.bayesian_blocks import bayesian_blocks as previous_blocks
    assert previous_fit is previous_module_fit
    assert issubclass(previous_fit, BayesianBlocksLightcurve)
    assert previous_blocks is bayesian_blocks


def test_float_bin_edge_roundoff():
    starts = np.arange(100) * .1
    counts = np.full(100, 20)
    counts[30:50] = 110
    fit = BayesianBlocksLightcurve(TimeBins(counts, starts, starts + .1, np.full(100, .1)))
    np.testing.assert_allclose(fit.signal_range.as_tuple(), [3., 5.])
    assert list(fit.block_indices) == [0, 30, 50, 100]
