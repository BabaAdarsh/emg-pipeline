"""Surface-EMG preprocessing: filtering, rectification, envelopes, normalization.

The canonical pipeline for surface EMG is:

    raw -> band-pass (20-450 Hz) -> [notch if line noise] -> rectify
        -> low-pass (linear envelope) -> normalize (% MVC)

These defaults follow common SENIAM-aligned practice. All functions are pure
NumPy/SciPy and operate on 1-D signals (one channel); apply per channel for
multichannel arrays.
"""
from __future__ import annotations

import numpy as np
from scipy import signal


def _butter_sos(cut, fs, btype, order=4):
    nyq = 0.5 * fs
    wn = np.asarray(cut, dtype=float) / nyq
    return signal.butter(order, wn, btype=btype, output="sos")


def bandpass(x, fs, low=20.0, high=450.0, order=4):
    """Zero-phase Butterworth band-pass.

    The 20 Hz high-pass removes motion artifact and DC; the upper cutoff is
    clipped just below Nyquist for low sampling rates so the filter stays valid.
    """
    x = np.asarray(x, dtype=float)
    high = min(high, 0.99 * 0.5 * fs)
    sos = _butter_sos([low, high], fs, "bandpass", order)
    return signal.sosfiltfilt(sos, x)


def notch(x, fs, freq=60.0, q=30.0):
    """Zero-phase notch filter to suppress mains interference (60 or 50 Hz)."""
    x = np.asarray(x, dtype=float)
    b, a = signal.iirnotch(freq, q, fs)
    return signal.filtfilt(b, a, x)


def rectify(x, method="full"):
    """Rectify EMG. ``full`` = absolute value (standard); ``half`` keeps +ve."""
    x = np.asarray(x, dtype=float)
    if method == "half":
        return np.clip(x, 0, None)
    return np.abs(x)


def linear_envelope(x, fs, cutoff=6.0, order=4, prefiltered=False):
    """Linear envelope: rectify then low-pass filter.

    The low-pass cutoff (typically 3-10 Hz) sets the smoothness of the envelope
    and should match the bandwidth of the movement under study. Set
    ``prefiltered=False`` (default) to band-pass first.
    """
    x = np.asarray(x, dtype=float)
    if not prefiltered:
        x = bandpass(x, fs)
    r = rectify(x)
    sos = _butter_sos(cutoff, fs, "lowpass", order)
    env = signal.sosfiltfilt(sos, r)
    # Low-pass filtering a rectified signal can ring slightly below zero; an
    # envelope is non-negative by definition, so clip the tiny negative excursions.
    return np.clip(env, 0.0, None)


def rms_envelope(x, fs, window_ms=100.0):
    """Moving root-mean-square envelope with a centred window."""
    x = np.asarray(x, dtype=float)
    w = max(1, int(round(window_ms * 1e-3 * fs)))
    kernel = np.ones(w) / w
    return np.sqrt(np.convolve(x ** 2, kernel, mode="same"))


def normalize_mvc(env, mvc_level):
    """Express an envelope as a fraction of a maximum voluntary contraction.

    ``mvc_level`` is the reference amplitude (e.g. peak envelope during an MVC
    trial). Returns values in the same units divided by the reference, so 1.0
    means 100% MVC. Raises if the reference is non-positive.
    """
    if mvc_level <= 0:
        raise ValueError("mvc_level must be positive")
    return np.asarray(env, dtype=float) / float(mvc_level)
