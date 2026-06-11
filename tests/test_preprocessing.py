import numpy as np
import pytest

from emgpipe import (
    bandpass, notch, rectify, linear_envelope, rms_envelope, normalize_mvc,
)  # noqa: F401


def make_emg(fs=2000, dur=2.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * dur)) / fs
    # Broadband "EMG" burst in the middle second, plus 60 Hz line noise + drift.
    burst = np.zeros_like(t)
    mid = (t > 0.5) & (t < 1.5)
    burst[mid] = rng.standard_normal(mid.sum())
    line = 0.5 * np.sin(2 * np.pi * 60 * t)
    drift = 0.3 * np.sin(2 * np.pi * 0.5 * t)
    return t, burst + line + drift, mid


def _band_power(x, fs, lo, hi):
    f = np.fft.rfftfreq(x.size, 1 / fs)
    p = np.abs(np.fft.rfft(x - x.mean())) ** 2
    return p[(f >= lo) & (f < hi)].sum()


def test_bandpass_removes_drift_and_dc():
    fs = 2000
    _, x, _ = make_emg(fs)
    y = bandpass(x, fs)
    assert abs(y.mean()) < 1e-3 * np.std(y)           # DC removed (negligible mean)
    # Sub-20 Hz drift power is strongly attenuated relative to the raw signal.
    before = _band_power(x, fs, 0.1, 15)
    after = _band_power(y, fs, 0.1, 15)
    assert after < 0.05 * before
    assert y.shape == x.shape


def test_notch_attenuates_line_noise():
    fs = 2000
    t = np.arange(fs) / fs
    sig = np.sin(2 * np.pi * 60 * t)
    out = notch(sig, fs, freq=60)
    assert np.std(out) < 0.2 * np.std(sig)


def test_rectify_full_and_half():
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert np.allclose(rectify(x), [2, 1, 0, 1, 2])
    assert np.allclose(rectify(x, "half"), [0, 0, 0, 1, 2])


def test_linear_envelope_is_nonnegative_and_tracks_burst():
    fs = 2000
    _, x, mid = make_emg(fs)
    x = notch(x, fs, 60)                  # remove line noise first, as in practice
    env = linear_envelope(x, fs, cutoff=6)
    assert np.all(env >= -1e-9)
    # Envelope amplitude should be higher during the burst than at rest.
    rest = env[100:300].mean()
    assert env[mid].mean() > 3 * rest


def test_rms_envelope_window():
    fs = 1000
    x = np.ones(fs)
    env = rms_envelope(x, fs, window_ms=100)
    # RMS of a constant 1 signal is 1 (away from edges).
    assert env[fs // 2] == pytest.approx(1.0, abs=1e-6)


def test_normalize_mvc():
    env = np.array([0.0, 0.5, 1.0])
    assert np.allclose(normalize_mvc(env, 2.0), [0, 0.25, 0.5])
    with pytest.raises(ValueError):
        normalize_mvc(env, 0.0)
