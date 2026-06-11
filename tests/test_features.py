import numpy as np
import pytest

from emgpipe import (
    onset_offset, cocontraction_index, coactivation_falconer,
    mean_frequency, median_frequency,
)


def test_onset_detects_single_burst():
    fs = 1000
    env = np.zeros(2000)
    env[800:1200] = 1.0           # 400 ms burst
    env[:200] = 0.001             # quiet baseline
    bursts = onset_offset(env, fs, min_duration_ms=50)
    assert len(bursts) == 1
    on, off = bursts[0]
    assert on == pytest.approx(800, abs=3)
    assert off == pytest.approx(1199, abs=3)


def test_onset_rejects_too_short_bursts():
    fs = 1000
    env = np.zeros(1000)
    env[:100] = 0.001
    env[500:510] = 1.0            # 10 ms blip
    bursts = onset_offset(env, fs, min_duration_ms=50)
    assert bursts == []


def test_cocontraction_index_bounds():
    n = 100
    a = np.ones(n)
    b = np.ones(n)
    assert cocontraction_index(a, b) == pytest.approx(1.0)      # identical -> full
    assert cocontraction_index(a, np.zeros(n)) == pytest.approx(0.0)  # no overlap
    # Partial overlap is strictly between.
    b2 = np.concatenate([np.ones(n // 2), np.zeros(n // 2)])
    cci = cocontraction_index(a, b2)
    assert 0 < cci < 1


def test_cocontraction_requires_equal_length():
    with pytest.raises(ValueError):
        cocontraction_index(np.ones(10), np.ones(5))


def test_falconer_percentage_range():
    a = np.ones(50) * 2
    b = np.ones(50) * 1
    pct = coactivation_falconer(a, b)
    assert 0 <= pct <= 100
    # Equal activation -> 100% co-activation.
    assert coactivation_falconer(a, a) == pytest.approx(100.0, abs=1e-6)


def test_spectral_measures_shift_with_frequency_content():
    fs = 2000
    t = np.arange(fs) / fs
    low = np.sin(2 * np.pi * 40 * t)
    high = np.sin(2 * np.pi * 200 * t)
    assert mean_frequency(low, fs) < mean_frequency(high, fs)
    assert median_frequency(low, fs) == pytest.approx(40, abs=3)
    assert median_frequency(high, fs) == pytest.approx(200, abs=3)
