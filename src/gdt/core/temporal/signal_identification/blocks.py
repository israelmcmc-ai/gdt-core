"""Exposure-aware Bayesian Blocks for live segments of a count light curve."""
import numpy as np

from gdt.core.data_primitives import TimeBins

# Copyright (c) 2011-2022, Astropy Developers
#
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without modification, are permitted
# provided that the following conditions are met:
#
#  * Redistributions of source code must retain the above copyright notice, this list of conditions
#    and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright notice, this list of conditions
#    and the following disclaimer in the documentation and/or other materials provided with the
#    distribution.
#  * Neither the name of the Astropy Team nor the names of its contributors may be used to endorse
#    or promote products derived from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR
# IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
# FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
# BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
# BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
# EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# From Israel Martinez:
# Much of this code was copied from the bayesian blocks implementation
# in astropy https://github.com/astropy/astropy/blob/2db2f820eb51c95fcb3e187328c8cbd99ecd24df/astropy/stats/bayesian_blocks.py
# With the following differences:
# 1. The following issue was fixed https://github.com/astropy/astropy/issues/14017
# 2. It can handle bins with 0 events (Scargle's convention is to always have at least 1)
# 3. The code was simplified to handle the specific case of binned data
# 4. In returns change point indices, instead of edges.


def _edge_tolerance(first, second):
    """A few floating-point spacings on the time axis (no fractional bin tolerance)."""
    return 4 * np.spacing(np.maximum(1., np.maximum(np.abs(first), np.abs(second))))


def _segments(lc):
    """Bin boundaries at gaps in sampling or changes of live/dead status."""
    live = lc.exposure > 0
    left, right = lc.hi_edges[:-1], lc.lo_edges[1:]
    breaks = (right - left > _edge_tolerance(left, right)) | (live[1:] != live[:-1])
    return np.r_[0, np.flatnonzero(breaks) + 1, lc.size]


def _validate(lc):
    if not isinstance(lc, TimeBins):
        raise TypeError("Expected a GDT TimeBins light curve")
    if lc.size == 0:
        raise ValueError("The light curve is empty")
    if not all(np.isfinite(x).all() for x in
               (lc.counts, lc.exposure, lc.lo_edges, lc.hi_edges)):
        raise ValueError("Counts, exposure and bin edges must be finite")
    left, right = lc.hi_edges[:-1], lc.lo_edges[1:]
    if np.any(lc.widths <= 0) or np.any(left - right > _edge_tolerance(left, right)):
        raise ValueError("Time bins must be ordered, disjoint and have positive widths")
    if np.any(lc.counts < 0) or np.any(lc.exposure < 0):
        raise ValueError("Counts and exposure must be nonnegative")
    if np.any((lc.exposure == 0) & (lc.counts > 0)):
        raise ValueError("Positive counts in a zero-exposure bin")


def _change_points(counts, exposure, penalty):
    # For each possible end, compare all starts of the final block (Scargle eq. 19).
    cumulative_counts = np.r_[0., np.cumsum(counts, dtype=float)]
    cumulative_exposure = np.r_[0., np.cumsum(exposure, dtype=float)]
    size = len(counts)
    best = np.zeros(size + 1)
    previous = np.zeros(size + 1, dtype=int)
    for stop in range(1, size + 1):
        n = cumulative_counts[stop] - cumulative_counts[:stop]
        dt = cumulative_exposure[stop] - cumulative_exposure[:stop]
        log_rate = np.zeros(stop)
        np.log(n / dt, out=log_rate, where=n > 0)
        score = best[:stop] + n * log_rate - penalty
        start = score.argmax()
        best[stop] = score[start]
        previous[stop] = start

    edges = [size]
    while edges[-1]:
        edges.append(previous[edges[-1]])
    return np.array(edges[::-1])


def bayesian_blocks(lc, p0=0.05, gamma=None, ncp_prior=None):
    """Find change points in a binned count light curve using Poisson fitness.

    Gaps in time and intervals of zero exposure delimit independent segments.
    A live bin with zero counts participates in the fit. The change-point
    penalty uses the first supplied value in the order ``ncp_prior``,
    ``gamma``, ``p0``.

    Args:
        lc (:class:`~gdt.core.data_primitives.TimeBins`): Observed counts,
            ordered time bins and live exposures in seconds. Each array has
            one element per input bin.
        p0 (float, optional): False-alarm probability in (0, 1] for the
            Scargle prior. Default is 0.05.
        gamma (float, optional): Prior parameter in (0, 1]. Sets the penalty
            to ``-log(gamma)``. Default is None.
        ncp_prior (float, optional): Finite penalty per change point.
            Default is None.

    Returns:
        :class:`numpy.ndarray`: Integer edge indices of shape
        ``(num_blocks + 1,)``, from zero through ``lc.size``. Consecutive
        indices ``i, j`` select the original bins ``i:j``.

    Raises:
        TypeError: The input is not a GDT light curve.
        ValueError: The light curve is empty, contains invalid bins, counts or
            exposures, or the selected prior is invalid.
    """
    _validate(lc)
    if ncp_prior is not None:
        penalty = ncp_prior
    elif gamma is not None:
        if not 0 < gamma <= 1:
            raise ValueError("gamma must be in (0, 1]")
        penalty = -np.log(gamma)
    else:
        if p0 is None or not 0 < p0 <= 1:
            raise ValueError("p0 must be in (0, 1]")
        penalty = 4 - np.log(73.53 * p0 * lc.size ** -0.478)
    if not np.isfinite(penalty):
        raise ValueError("The change-point penalty must be finite")

    edges = [0]
    cuts = _segments(lc)
    for start, stop in zip(cuts[:-1], cuts[1:]):
        if lc.exposure[start] == 0:
            edges.append(stop)
        else:
            local = _change_points(lc.counts[start:stop], lc.exposure[start:stop], penalty)
            edges.extend(start + local[1:])
    return np.asarray(edges)
