"""EMG feature extraction: onset detection, co-contraction, spectral measures.

These are the readouts used to quantify *how* a muscle or muscle pair is driven:
when activity starts and stops, how much agonist and antagonist overlap
(co-contraction / co-activation), and how the power spectrum shifts with fatigue.
"""
from __future__ import annotations

import numpy as np


def onset_offset(env, fs, threshold=None, min_duration_ms=50.0, baseline=None):
    """Detect activation onset/offset from an envelope by threshold crossing.

    Parameters
    ----------
    env : array
        A non-negative envelope (e.g. from ``linear_envelope``).
    fs : float
        Sampling rate (Hz).
    threshold : float, optional
        Absolute amplitude threshold. If None, uses
        ``mean(baseline) + 3*std(baseline)``.
    min_duration_ms : float
        Minimum above-threshold duration for a valid burst.
    baseline : slice or array, optional
        Region used to estimate the resting threshold; defaults to the first
        10% of the signal.

    Returns
    -------
    list of (onset_idx, offset_idx)
        Sample indices of detected bursts.
    """
    env = np.asarray(env, dtype=float)
    n = env.size
    if threshold is None:
        if baseline is None:
            base = env[: max(1, n // 10)]
        else:
            base = env[baseline] if isinstance(baseline, slice) else np.asarray(baseline)
        threshold = float(base.mean() + 3.0 * base.std())

    above = env > threshold
    min_samples = max(1, int(round(min_duration_ms * 1e-3 * fs)))
    bursts = []
    i = 0
    while i < n:
        if above[i]:
            j = i
            while j < n and above[j]:
                j += 1
            if (j - i) >= min_samples:
                bursts.append((i, j - 1))
            i = j
        else:
            i += 1
    return bursts


def cocontraction_index(agonist_env, antagonist_env, eps=1e-12):
    """Co-contraction index as the overlap of two activation envelopes.

    Uses the common ratio formulation: twice the area of the smaller (overlapping)
    activation divided by the total activation, expressed as a fraction in
    [0, 1]. 0 = no simultaneous activity; 1 = perfectly matched co-activation.

        CCI = 2 * sum(min(A, B)) / sum(A + B)

    Both inputs must be non-negative envelopes of equal length, ideally
    normalized to %MVC so the two muscles are comparable.
    """
    a = np.asarray(agonist_env, dtype=float)
    b = np.asarray(antagonist_env, dtype=float)
    if a.shape != b.shape:
        raise ValueError("agonist and antagonist envelopes must have equal length")
    overlap = np.minimum(a, b).sum()
    total = (a + b).sum()
    return float(2.0 * overlap / (total + eps))


def coactivation_falconer(agonist_env, antagonist_env, eps=1e-12):
    """Falconer & Winter (1985) co-activation index (percentage form).

        CCI = 2 * I_ant / (I_ant + I_ago) * 100

    where I are integrated areas and the antagonist is the less-active muscle.
    Returns a percentage in [0, 100].
    """
    a = np.asarray(agonist_env, dtype=float)
    b = np.asarray(antagonist_env, dtype=float)
    i_a = a.sum()
    i_b = b.sum()
    i_ago, i_ant = (i_a, i_b) if i_a >= i_b else (i_b, i_a)
    return float(2.0 * i_ant / (i_ago + i_ant + eps) * 100.0)


def _power_spectrum(x, fs):
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    freqs = np.fft.rfftfreq(x.size, d=1.0 / fs)
    psd = np.abs(np.fft.rfft(x)) ** 2
    return freqs, psd


def mean_frequency(x, fs):
    """Mean power frequency (MNF) of an EMG segment. Drops with fatigue."""
    freqs, psd = _power_spectrum(x, fs)
    denom = psd.sum()
    return float(np.sum(freqs * psd) / denom) if denom > 0 else 0.0


def median_frequency(x, fs):
    """Median power frequency (MDF): frequency splitting spectral power in half."""
    freqs, psd = _power_spectrum(x, fs)
    cumulative = np.cumsum(psd)
    if cumulative[-1] <= 0:
        return 0.0
    half = cumulative[-1] / 2.0
    idx = int(np.searchsorted(cumulative, half))
    idx = min(idx, freqs.size - 1)
    return float(freqs[idx])
