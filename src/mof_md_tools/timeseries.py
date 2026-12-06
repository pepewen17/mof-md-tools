"""Diagnostics for observables recorded on a uniformly spaced trajectory."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ContactRun:
    first_frame: int
    last_frame: int
    apparent_duration: float
    left_censored: bool
    right_censored: bool


def contact_runs(present, frame_spacing):
    """Find consecutive observed runs. Duration is occupied frames × spacing."""
    flags = np.asarray(present)
    if flags.ndim != 1 or not np.isin(flags, [False, True]).all():
        raise ValueError("Occupancy must be a one-dimensional boolean or 0/1 series")
    if not np.isfinite(frame_spacing) or frame_spacing <= 0:
        raise ValueError("Frame spacing must be finite and positive")
    transitions = np.diff(np.r_[False, flags.astype(bool), False].astype(np.int8))
    starts = np.flatnonzero(transitions == 1)
    stops = np.flatnonzero(transitions == -1)
    return [ContactRun(int(a), int(b-1), float((b-a)*frame_spacing),
                       bool(a == 0), bool(b == len(flags))) for a, b in zip(starts, stops)]


@dataclass(frozen=True)
class SamplingDiagnostic:
    frame_count: int
    lag_one_correlation: float | None
    statistical_inefficiency: float | None
    integrated_time: float | None
    effective_sample_size: float | None


def sampling_diagnostic(values, frame_spacing=1.0):
    """FFT autocovariance and an initial positive, monotone paired-sequence estimate.

    Uses the biased covariance at all lags. Inefficiency is floored at one.
    Integrated time uses the same time unit as frame_spacing.
    """
    series = np.asarray(values, dtype=float)
    if series.ndim != 1 or len(series)<2 or not np.isfinite(series).all():
        raise ValueError("Supply at least two finite scalar frames")
    if not np.isfinite(frame_spacing) or frame_spacing <= 0:
        raise ValueError("Frame spacing must be finite and positive")
    n = len(series)
    if np.all(series == series[0]):
        return SamplingDiagnostic(n, None, None, None, None)
    centered = series - series.mean()
    spectrum = np.fft.rfft(centered, n=2*n)
    covariance = np.fft.irfft(spectrum*spectrum.conj(), n=2*n)[:n]
    rho = covariance / covariance[0]
    pairs = rho[:2*(n//2)].reshape(-1, 2).sum(axis=1)
    nonpositive = np.flatnonzero(pairs <= 0)
    retained = pairs[:nonpositive[0]] if nonpositive.size else pairs
    g = max(1.0, float(2*np.minimum.accumulate(retained).sum()-1))
    return SamplingDiagnostic(n, float(rho[1]), g, float(frame_spacing*g/2), n/g)
