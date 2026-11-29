"""Embedding + size-matched pool CV on the real test pools (unseen players, exact test domain)."""
from __future__ import annotations

import numpy as np
import torch

from goid.poolcv import make_split, topk_score

from .data import GameStore


@torch.no_grad()
def embed(model, store: GameStore, L: int, device, bs: int = 1024, tta: int = 8, idx=None):
    model.eval()
    idx = np.arange(store.n) if idx is None else np.asarray(idx)
    out = []
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        acc = None
        for k in range(tta):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(*store.batch(b, L, k, device)).float()
            acc = z if acc is None else acc + z
        out.append(torch.nn.functional.normalize(acc, dim=-1).cpu().numpy())
    return np.concatenate(out)


def matched_centroid_cv(G: np.ndarray, owner: np.ndarray, prefix: str, seeds=(0, 1), return_S=False):
    res = []
    for seed in seeds:
        rng = np.random.default_rng(seed + 1000)
        pids, games_of, qs = make_split(owner, prefix, seed)
        S = np.zeros((len(qs), len(pids)), np.float32)
        truth = np.array([pi for pi, _ in qs])
        by_n = {}
        for qi, (pi, held) in enumerate(qs):
            by_n.setdefault(len(held), []).append(qi)
        for nq, ql in by_n.items():
            sub = [rng.choice(gl, size=len(gl) - nq, replace=False) for gl in games_of]
            P = np.stack([G[s].sum(0) for s in sub])
            P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-9
            for qi in ql:
                pi, held = qs[qi]
                q = G[held].sum(0); q /= np.linalg.norm(q) + 1e-9
                s = P @ q
                own = G[np.setdiff1d(games_of[pi], held)].sum(0); own /= np.linalg.norm(own) + 1e-9
                s[pi] = own @ q
                S[qi] = s
        if return_S:
            return S, truth
        res.append(topk_score(S, truth))
    return {k: float(np.mean([r[k] for r in res])) for k in ("score", "top1", "top5")}


def matched_cv_sums(G: np.ndarray, owner: np.ndarray, prefix: str, score_fn, seeds=(0, 1), return_S=False):
    """Size-matched pool CV with a generic scorer on SUMS: score_fn(P_sums (npl,d), n_e, q_sum (1,d), n_t) -> (1,npl)."""
    res = []
    for seed in seeds:
        rng = np.random.default_rng(seed + 1000)
        pids, games_of, qs = make_split(owner, prefix, seed)
        S = np.zeros((len(qs), len(pids)), np.float32)
        truth = np.array([pi for pi, _ in qs])
        by_n = {}
        for qi, (pi, held) in enumerate(qs):
            by_n.setdefault(len(held), []).append(qi)
        for nq, ql in by_n.items():
            sub = [rng.choice(gl, size=len(gl) - nq, replace=False) for gl in games_of]
            P = np.stack([G[s].sum(0) for s in sub])
            ne = len(sub[0])
            for qi in ql:
                pi, held = qs[qi]
                P2 = P.copy()
                P2[pi] = G[np.setdiff1d(games_of[pi], held)].sum(0)
                S[qi] = score_fn(P2, ne, G[held].sum(0)[None], len(held))[0]
        if return_S:
            return S, truth
        res.append(topk_score(S, truth))
    return {k: float(np.mean([r[k] for r in res])) for k in ("score", "top1", "top5")}
