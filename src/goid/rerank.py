"""Transductive re-ranking of a (queries x candidates) similarity matrix."""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def zrow(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)


def dual_softmax(S, tau=1.0, alpha=1.0):
    """row-softmax x column-softmax (log domain). alpha weights the column (hubness) term."""
    Z = zrow(S) / tau
    return Z - alpha * logsumexp(Z, axis=0, keepdims=True)


def sinkhorn(S, tau=1.0, iters=10, col_mass=None):
    Z = zrow(S) / tau
    nq, nc = Z.shape
    logc = np.log(col_mass) if col_mass is not None else np.log(np.full(nc, nq / nc))
    for _ in range(iters):
        Z = Z - logsumexp(Z, axis=1, keepdims=True)
        Z = Z - logsumexp(Z, axis=0, keepdims=True) + logc[None]
    return Z
