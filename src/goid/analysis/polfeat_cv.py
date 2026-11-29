"""Does p001 per-move 'typicality' (goid.nn.polfeat) carry identity signal beyond the style embeddings?
Per-game summary of the player's own moves -> z-scored vector -> size-matched centroid pool-CV, alone and fused."""
from __future__ import annotations

import sys

import numpy as np

from goid.nn.evalcv import matched_centroid_cv
from goid.poolcv import topk_score
from goid.predict import get_feats
from goid.prep import PROC
from goid.rerank import zrow


def summary(name):
    z = np.load(PROC / f"{name}.npz"); pf = np.load(PROC / f"pf_{name}.npz")
    mc, off, pc = z["mc"], z["off"], z["pcol"]
    lp, rk, en = pf["lp"].astype(np.float32), pf["rk"].astype(np.float32), pf["en"].astype(np.float32)
    F = []
    for i in range(len(off) - 1):
        a, b = off[i], off[i + 1]
        t = np.arange(b - a)
        own = (mc[a:b] == pc[i]) & (rk[a:b] < 255)
        row = []
        for sel in (own, own & (t < 60), own & (t >= 60) & (t < 150), own & (t >= 150)):
            if sel.sum() == 0:
                row += [np.nan] * 6; continue
            l, r, e = lp[a:b][sel], rk[a:b][sel], en[a:b][sel]
            row += [l.mean(), l.std(), (r == 0).mean(), (r < 3).mean(), (r >= 20).mean(), e.mean()]
        opp = (mc[a:b] != pc[i]) & (rk[a:b] < 255)
        row += [lp[a:b][opp].mean() if opp.any() else np.nan, (rk[a:b][opp] == 0).mean() if opp.any() else np.nan]
        F.append(row)
    return np.array(F, np.float32)


if __name__ == "__main__":
    base_spec = sys.argv[1] if len(sys.argv) > 1 else "msf:runs/m004_msf4x256_nosym_s1_24k/best.pt"
    for p in ("pub2", "priv2"):
        X = summary(f"cand_{p}")
        mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
        Xz = np.nan_to_num((X - mu) / sd)
        owner = np.load(PROC / f"cand_{p}.npz")["owner"]
        Gb = get_feats(base_spec, p)[0]
        for seed in (0, 1):
            Sb, tr = matched_centroid_cv(Gb, owner, p, seeds=(seed,), return_S=True)
            Sp, _ = matched_centroid_cv(Xz, owner, p, seeds=(seed,), return_S=True)   # sums -> cosine of mean z-vectors
            line = [f"{p} s{seed} base {topk_score(Sb, tr)['score']:.4f} pf-alone {topk_score(Sp, tr)['score']:.4f}"]
            for w in (0.05, 0.1, 0.2, 0.3):
                line.append(f"+{w} {topk_score(zrow(Sb) + w * zrow(Sp), tr)['score']:.4f}")
            print(" | ".join(line), flush=True)
