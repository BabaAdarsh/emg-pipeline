"""Muscle-synergy extraction by non-negative matrix factorization (NMF).

The muscle-synergy hypothesis holds that the nervous system controls many
muscles through a small number of co-activation patterns ("synergies") recruited
by time-varying coefficients. NMF is the standard tool: it factors a
non-negative muscle-activation matrix ``M`` (time x muscles) into

    M  ~  W @ H

where ``H`` (n_synergies x muscles) are the synergy weights and ``W``
(time x n_synergies) the activation coefficients. Model order is chosen by the
variance-accounted-for (VAF) criterion (commonly the smallest number of
synergies reaching VAF >= 0.90).

Reference: Tresch, Cheung & d'Avella (2006); d'Avella, Saltiel & Bizzi (2003).
"""
from __future__ import annotations

import numpy as np


def _nmf_multiplicative(M, k, n_iter=500, tol=1e-6, seed=0):
    """Lee & Seung multiplicative-update NMF with Euclidean cost."""
    rng = np.random.default_rng(seed)
    n, m = M.shape
    scale = np.sqrt(M.mean() / k) if M.mean() > 0 else 1.0
    W = rng.random((n, k)) * scale
    H = rng.random((k, m)) * scale
    eps = 1e-12
    prev = None
    for _ in range(n_iter):
        WH = W @ H + eps
        H *= (W.T @ M) / (W.T @ WH + eps)
        WH = W @ H + eps
        W *= (M @ H.T) / (WH @ H.T + eps)
        err = np.linalg.norm(M - W @ H)
        if prev is not None and abs(prev - err) / (prev + eps) < tol:
            break
        prev = err
    return W, H


def vaf(M, W, H):
    """Variance accounted for: 1 - SSE/SST (global, uncentred).

    Uses the uncentred total sum of squares, the convention in the synergy
    literature, so a single synergy capturing overall scale already yields a
    high VAF.
    """
    M = np.asarray(M, dtype=float)
    recon = W @ H
    sse = float(np.sum((M - recon) ** 2))
    sst = float(np.sum(M ** 2))
    if sst == 0:
        return 0.0
    return 1.0 - sse / sst


def extract_synergies(M, n_synergies=None, max_synergies=None, vaf_target=0.90,
                      n_iter=500, n_restarts=5, seed=0):
    """Extract muscle synergies from an activation matrix by NMF.

    Parameters
    ----------
    M : array (time x muscles)
        Non-negative muscle activations (e.g. normalized envelopes). Negative
        values are clipped to zero with a warning-free guard.
    n_synergies : int, optional
        If given, extract exactly this many. Otherwise the smallest number whose
        reconstruction reaches ``vaf_target`` is returned.
    max_synergies : int, optional
        Upper bound when searching (defaults to number of muscles).
    n_restarts : int
        Random restarts per model order; the best (highest VAF) is kept.

    Returns
    -------
    dict
        ``{"W": coefficients (time x k), "H": weights (k x muscles),
        "n_synergies": k, "vaf": float, "vaf_curve": {k: vaf}}``
    """
    M = np.clip(np.asarray(M, dtype=float), 0, None)
    n, m = M.shape
    max_k = max_synergies or m

    def best_fit(k):
        best = None
        for r in range(n_restarts):
            W, H = _nmf_multiplicative(M, k, n_iter=n_iter, seed=seed + r)
            v = vaf(M, W, H)
            if best is None or v > best[2]:
                best = (W, H, v)
        return best

    vaf_curve = {}
    if n_synergies is not None:
        W, H, v = best_fit(n_synergies)
        vaf_curve[n_synergies] = v
        chosen = n_synergies
    else:
        chosen, W, H, v = None, None, None, None
        for k in range(1, max_k + 1):
            Wk, Hk, vk = best_fit(k)
            vaf_curve[k] = vk
            if chosen is None and vk >= vaf_target:
                chosen, W, H, v = k, Wk, Hk, vk
        if chosen is None:  # target never reached; return the full-rank fit
            chosen, W, H, v = max_k, Wk, Hk, vk

    return {"W": W, "H": H, "n_synergies": chosen, "vaf": v, "vaf_curve": vaf_curve}


def reconstruct(W, H):
    """Reconstruct the activation matrix from synergies: ``W @ H``."""
    return np.asarray(W) @ np.asarray(H)
