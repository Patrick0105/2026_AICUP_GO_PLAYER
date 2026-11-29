"""Pool-specific prototype heads on FROZEN embeddings ("probe" scorer).

A CosFace head over the pool's candidates (s=30, m=0.2), initialised from the class means and trained for a few
hundred Adam steps on the labelled candidate games only (pool-CV: held-out pseudo-query games excluded).  Scoring
cos(query, W_c) and z-fusing it with the centroid cosine gave +0.02-0.04 per model in 8-split pool-CV
(goid.analysis.probe_cv): the head re-weights the embedding dimensions that separate THESE 600 players.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def probe(G, tr, lab, n, steps=300, lr=1e-2, s=30.0, m=0.2, bs=512, seed=0):
    torch.set_num_threads(4)
    g = torch.Generator().manual_seed(seed)
    X = torch.from_numpy(np.asarray(G, np.float32)[tr]); y = torch.from_numpy(np.asarray(lab, np.int64))
    W = torch.nn.Parameter(F.normalize(torch.zeros(n, X.shape[1]).index_add_(0, y, X), dim=1))
    opt = torch.optim.Adam([W], lr=lr)
    for _ in range(steps):
        j = torch.randint(0, len(X), (bs,), generator=g)
        cos = X[j] @ F.normalize(W, dim=1).t()
        loss = F.cross_entropy(s * (cos - m * F.one_hot(y[j], n)), y[j])
        opt.zero_grad(); loss.backward(); opt.step()
    return F.normalize(W.detach(), dim=1).numpy()
