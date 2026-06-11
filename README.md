# emg-pipeline

[![Tests](https://github.com/BabaAdarsh/emg-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/BabaAdarsh/emg-pipeline/actions/workflows/tests.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A compact, tested toolbox for **surface-EMG processing** in movement neuroscience: the full pipeline from raw signal to interpretable measures of muscle activation, agonist-antagonist **co-contraction**, and **muscle synergies**.

It is built around clarity — every step is a small documented function with defaults grounded in the EMG literature (SENIAM filtering recommendations, the Falconer & Winter co-activation index, NMF synergy analysis after d'Avella and Tresch).

<p align="center">
  <img src="figures/cocontraction.png" width="780" alt="EMG pipeline: raw signals, envelopes, and co-contraction overlap">
</p>

## What it does

```
raw EMG ─▶ band-pass (20–450 Hz) ─▶ notch (50/60 Hz) ─▶ rectify
        ─▶ linear envelope (low-pass) ─▶ normalize (% MVC)
        ─▶ onset/offset · co-contraction · spectral fatigue · synergies (NMF)
```

| Module | Functions |
|---|---|
| `preprocessing` | `bandpass`, `notch`, `rectify`, `linear_envelope`, `rms_envelope`, `normalize_mvc` |
| `features` | `onset_offset`, `cocontraction_index`, `coactivation_falconer`, `mean_frequency`, `median_frequency` |
| `synergies` | `extract_synergies` (NMF with VAF-based model order), `vaf`, `reconstruct` |

## Install

```bash
git clone https://github.com/BabaAdarsh/emg-pipeline.git
cd emg-pipeline
pip install -e .
```

Requires Python 3.9+, NumPy, and SciPy. Matplotlib is optional, for the examples.

## Quick start

```python
import numpy as np
from emgpipe import bandpass, notch, linear_envelope, normalize_mvc, cocontraction_index

fs = 2000
biceps  = linear_envelope(notch(bandpass(raw_bi,  fs), fs, 60), fs, prefiltered=True)
triceps = linear_envelope(notch(bandpass(raw_tri, fs), fs, 60), fs, prefiltered=True)

# Normalize each to its own MVC reference, then quantify co-activation.
bi  = normalize_mvc(biceps,  mvc_biceps)
tri = normalize_mvc(triceps, mvc_triceps)
cci = cocontraction_index(bi, tri)     # 0 = no overlap, 1 = matched co-activation
```

### Muscle synergies

```python
from emgpipe import extract_synergies

# M: time x muscles, non-negative activations (normalized envelopes)
res = extract_synergies(M, vaf_target=0.90)
print(res["n_synergies"], res["vaf"])   # smallest model order reaching 90% VAF
W, H = res["W"], res["H"]               # coefficients (time x k), weights (k x muscles)
```

## Example

```bash
python examples/cocontraction_demo.py    # produces the figure above
```

## Tests

```bash
pip install pytest
pytest
```

16 tests cover the filters (drift/line-noise removal, envelope non-negativity), onset detection, co-contraction bounds and equal-activation limits, spectral measures, and recovery of a known number of synergies from synthetic data.

## Why these measures

This toolbox grew out of postdoctoral work on how agonist-antagonist co-contraction shapes proprioception and motor-unit function. The emphasis is on **interpretable** physiological readouts — co-contraction, synergy structure, spectral fatigue — rather than black-box features, so the same pipeline serves basic research and rehabilitation-relevant assessment.

## License

MIT © Adarsh Kumar. See [LICENSE](LICENSE).
