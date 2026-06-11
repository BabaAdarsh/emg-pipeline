"""Demo: process a synthetic biceps/triceps pair and quantify co-contraction.

Generates two raw EMG channels with overlapping bursts (a co-contraction
episode), runs the standard pipeline, computes the co-contraction index, and
plots raw signals, envelopes, and the overlap. Saves figures/cocontraction.png.

Run:  python examples/cocontraction_demo.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt

from emgpipe import bandpass, notch, linear_envelope, normalize_mvc, cocontraction_index

fs = 2000
dur = 3.0
t = np.arange(int(fs * dur)) / fs
rng = np.random.default_rng(1)


def burst(center, width, amp):
    gate = np.exp(-0.5 * ((t - center) / width) ** 2)
    return amp * gate * rng.standard_normal(t.size)


# Biceps: strong flexion burst around 1.0 s. Triceps: smaller overlapping burst
# (co-contraction) around 1.2 s plus an extension burst at 2.2 s.
line = 0.4 * np.sin(2 * np.pi * 60 * t)
biceps_raw = burst(1.0, 0.25, 1.0) + line + 0.05 * rng.standard_normal(t.size)
triceps_raw = burst(1.2, 0.25, 0.6) + burst(2.2, 0.2, 0.9) + line + 0.05 * rng.standard_normal(t.size)

# Pipeline: band-pass -> notch -> linear envelope -> normalize to a pseudo-MVC.
def process(raw):
    x = notch(bandpass(raw, fs), fs, 60)
    env = linear_envelope(x, fs, cutoff=6, prefiltered=True)
    return normalize_mvc(env, env.max())

bi = process(biceps_raw)
tri = process(triceps_raw)

# Co-contraction over the first episode (0.6-1.8 s) vs the isolated extension.
seg = (t >= 0.6) & (t <= 1.8)
cci_overlap = cocontraction_index(bi[seg], tri[seg])
seg2 = (t >= 1.9) & (t <= 2.6)
cci_isolated = cocontraction_index(bi[seg2], tri[seg2])

fig, ax = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
ax[0].plot(t, biceps_raw, color="#0e6e6b", lw=0.4, alpha=0.7, label="biceps (raw)")
ax[0].plot(t, triceps_raw - 3, color="#d08b1f", lw=0.4, alpha=0.7, label="triceps (raw, offset)")
ax[0].set_yticks([]); ax[0].legend(frameon=False, loc="upper right")
ax[0].set_title("Surface EMG: agonist-antagonist pair")

ax[1].plot(t, bi, color="#0e6e6b", lw=1.8, label="biceps envelope")
ax[1].plot(t, tri, color="#d08b1f", lw=1.8, label="triceps envelope")
ax[1].fill_between(t, np.minimum(bi, tri), color="#9b2d8f", alpha=0.35, label="co-activation overlap")
ax[1].axvspan(0.6, 1.8, color="0.9", zorder=0)
ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("% MVC")
ax[1].legend(frameon=False, loc="upper right")
ax[1].set_title(f"Co-contraction index: {cci_overlap:.2f} (overlap episode)  vs  {cci_isolated:.2f} (isolated extension)")

fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/cocontraction.png", dpi=140)
print(f"co-contraction index (overlap):  {cci_overlap:.3f}")
print(f"co-contraction index (isolated): {cci_isolated:.3f}")
print("saved figures/cocontraction.png")
