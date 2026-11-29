"""Does ABSOLUTE board orientation (which corner / which 3-4 point a player habitually opens on) carry
identity signal? Every current model is symmetry-canonical, so this information is unused.

Size-matched pool CV: fuse z(S_b005) + w * z(S_feat) for raw-orientation TF-IDF vs canonical TF-IDF.
python -m goid.analysis.orient --sets pub2 pub
"""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from goid.nn.evalcv import matched_centroid_cv
from goid.poolcv import topk_score
from goid.prep import PROC


def corner(p: int) -> str:
    x, y = p % 19, p // 19
    if 6 <= x <= 12 or 6 <= y <= 12:
        return "m"
    return ("L" if x < 9 else "R") + ("T" if y < 9 else "B")


def raw_tokens(mv, mc, pcol, nply=24, ncorner=12):
    toks = [f"col{pcol}"]
    own = 0
    for t in range(min(len(mv), nply)):
        p = int(mv[t])
        if p >= 361:
            continue
        who = "s" if mc[t] == pcol else "o"
        toks.append(f"{pcol}{who}{t}_{p}")            # exact absolute point at ply t
        toks.append(f"{pcol}{who}q{t // 4}_{p}")      # coarse ply bucket
        if who == "s" and own < ncorner:
            toks.append(f"{pcol}c{own}_{corner(p)}")  # which corner the player's i-th move goes to
            own += 1
    return toks


def raw_tokens6(mv, mc, pcol):
    """Token set 6 orientation block: raw window 50 plies, corner sequence of 20 own moves, plus coarse
    absolute 3x3-region tokens of own moves for plies 50-100 (where on the board the player tends to fight)."""
    toks = raw_tokens(mv, mc, pcol, nply=50, ncorner=20)
    for t in range(50, min(len(mv), 100)):
        p = int(mv[t])
        if p >= 361 or mc[t] != pcol:
            continue
        toks.append(f"{pcol}g{t // 10}_{(p % 19) // 7}{(p // 19) // 7}")
    return toks


def zrow(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["pub2"])
    ap.add_argument("--ckpt", default="runs/b005_tok3_attn/best.pt")
    a = ap.parse_args()
    from goid.predict import feats_bow, feats_tfidf
    for p in a.sets:
        z = np.load(PROC / f"cand_{p}.npz")
        mv, mc, off, pcol, owner = z["mv"], z["mc"], z["off"], z["pcol"], z["owner"]
        docs = [raw_tokens(mv[off[i]:off[i + 1]], mc[off[i]:off[i + 1]], int(pcol[i])) for i in range(len(off) - 1)]
        G_raw = normalize(TfidfVectorizer(analyzer=lambda d: d, sublinear_tf=True, min_df=2, dtype=np.float32)
                          .fit_transform(docs)).toarray()
        G_b, _ = feats_bow(p, a.ckpt)
        G_can, _ = feats_tfidf(p, 1)
        for seed in (0, 1):
            Sb, tr = matched_centroid_cv(G_b, owner, p, seeds=(seed,), return_S=True)
            Sr, _ = matched_centroid_cv(G_raw, owner, p, seeds=(seed,), return_S=True)
            Sc, _ = matched_centroid_cv(G_can, owner, p, seeds=(seed,), return_S=True)
            line = [f"{p} seed{seed} raw-alone {topk_score(Sr, tr)['score']:.4f} can-alone {topk_score(Sc, tr)['score']:.4f}"]
            for w in (0.0, 0.1, 0.2, 0.3, 0.5):
                r = topk_score(zrow(Sb) + w * zrow(Sr), tr)["score"]
                c = topk_score(zrow(Sb) + w * zrow(Sc), tr)["score"]
                rc = topk_score(zrow(Sb) + w * zrow(Sr) + 0.1 * zrow(Sc), tr)["score"]
                line.append(f"w{w}: +raw {r:.4f} +can {c:.4f} +raw+can.1 {rc:.4f}")
            print(" | ".join(line), flush=True)


if __name__ == "__main__":
    main()
