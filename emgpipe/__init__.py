"""
emgpipe — surface EMG processing for movement neuroscience.

A compact, tested toolbox for the standard surface-EMG workflow used in motor
control and rehabilitation research: filtering, rectification, linear-envelope
extraction, amplitude normalization, onset detection, agonist-antagonist
co-contraction indices, and muscle-synergy extraction by non-negative matrix
factorization (NMF).

The design goal is interpretability: each step is a small, documented function
with sensible defaults grounded in the EMG literature (SENIAM recommendations,
Falconer & Winter co-contraction index, d'Avella/Tresch synergy analysis).

Quick start
-----------
>>> import numpy as np
>>> from emgpipe import bandpass, linear_envelope, cocontraction_index
>>> fs = 2000
>>> raw = np.random.randn(fs * 2)                 # 2 s of (fake) EMG
>>> env = linear_envelope(bandpass(raw, fs), fs)  # clean envelope
"""

from .preprocessing import (
    bandpass,
    notch,
    rectify,
    linear_envelope,
    rms_envelope,
    normalize_mvc,
)
from .features import (
    onset_offset,
    cocontraction_index,
    coactivation_falconer,
    mean_frequency,
    median_frequency,
)
from .synergies import extract_synergies, vaf, reconstruct

__all__ = [
    "bandpass",
    "notch",
    "rectify",
    "linear_envelope",
    "rms_envelope",
    "normalize_mvc",
    "onset_offset",
    "cocontraction_index",
    "coactivation_falconer",
    "mean_frequency",
    "median_frequency",
    "extract_synergies",
    "vaf",
    "reconstruct",
]

__version__ = "0.1.0"
