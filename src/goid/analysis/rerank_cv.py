"""Pool-CV evaluation of the cross-encoder re-ranker (goid.nn.xenc) on top of the bi-encoder ensemble.

Reproduces matched_centroid_cv's profile subsets exactly (same RNG calls), takes each pseudo-query's top-K
candidates by the base ensemble, scores every (query game, profile game) pair with the cross-encoder, averages
the logits per candidate and fuses  z_K(base) + w * z_K(cross)  inside the top-K (rest keeps base order).
Base ensemble similarity matrices are cached to data/featcache/rrbase_<set>_s<seed>.npz.

python -m goid.analysis.rerank_cv --xckpt runs/x001/last.pt --K 20
"""
from __future__ import annotations

import argparse
import hashlib

import numpy as np
import torch

from goid.nn.evalcv import matched_centroid_cv
from goid.nn.msf import MSFStore
from goid.nn.xenc import load_xenc, score_pairs
from goid.poolcv import make_split, topk_score
from goid.predict import FCACHE, combine, get_feats, parse_models
from goid.prep import PROC

BEST = ("msfttt:runs/m004_msf4x256_nosym_s1_24k/best.pt:150:5e-5:1 msfttt:runs/m003_msf4x256_nosym/best.pt:150:5e-5:1 "
        "bow:runs/b017_tok5_attn_s2/best.pt:0.7 bow:runs/b015_tok5_attn/best.pt:0.5 bow:runs/b016_tok5_attn_s1/best.pt:0.7 "
        "bow:runs/b019_tok5_drop2/best.pt:0.5 bow:runs/b020_tok5_wide/best.pt:0.7 bow:runs/b005_tok3_attn/best.pt:0.15 "
        "msf:runs/m002_msf4x256_14k/best.pt:1 bowopp:runs/b005_tok3_attn/best.pt:0.4 tfidf:1:0.2")


V015 = ("msfttt:runs/m008_msf4x256_nosym_s3_extra/best.pt:150:5e-5:1 " + BEST.replace("b016_tok5_attn_s1/best.pt:0.7", "b016_tok5_attn_s1/best.pt:0.5")
        .replace("b019_tok5_drop2/best.pt:0.5", "b019_tok5_drop2/best.pt:0.3").replace("b020_tok5_wide/best.pt:0.7", "b020_tok5_wide/best.pt:1.0")
        .replace("b005_tok3_attn/best.pt:0.15", "b005_tok3_attn/best.pt:0.5").replace("m002_msf4x256_14k/best.pt:1", "m002_msf4x256_14k/best.pt:0.5")
        .replace("bowopp:runs/b005_tok3_attn/best.pt:0.4", "bowopp:runs/b005_tok3_attn/best.pt:0.5"))


def base_S(p, seed, models=BEST):
    tag = "" if models == BEST else "_" + hashlib.md5(models.encode()).hexdigest()[:8]
    f = FCACHE / f"rrbase_{p}_s{seed}{tag}.npz"
    if f.exists():
        z = np.load(f); return z["S"], z["t"]
    owner = np.load(PROC / f"cand_{p}.npz")["owner"]
    Ss = []
    for s, _ in parse_models(models.split()):
        sp = f"{s}#cv{seed}" if s.startswith("msfttt") else s
        S, t = matched_centroid_cv(get_feats(sp, p)[0], owner, p, seeds=(seed,), return_S=True); Ss.append(S)
    S = combine(Ss, [w for _, w in parse_models(models.split())])
    FCACHE.mkdir(parents=True, exist_ok=True); np.savez(f, S=S, t=t)
    return S, t


def zk(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-9)


def cross_topk(model, L, dev, p, seed, S, K):
    owner = np.load(PROC / f"cand_{p}.npz")["owner"]
    st = MSFStore(f"cand_{p}", 0)
    pids, games_of, qs = make_split(owner, p, seed)
    rng = np.random.default_rng(seed + 1000)
    by_n = {}
    for qi, (pi, held) in enumerate(qs):
        by_n.setdefault(len(held), []).append(qi)
    top = np.argsort(-S, 1)[:, :K]
    ia, ib, key = [], [], []
    for nq, ql in by_n.items():
        sub = [rng.choice(gl, size=len(gl) - nq, replace=False) for gl in games_of]
        for qi in ql:
            pi, held = qs[qi]
            for kc, c in enumerate(top[qi]):
                prof = sub[c] if c != pi else np.setdiff1d(games_of[pi], held)
                for g in held:
                    for h in prof:
                        ia.append(g); ib.append(h); key.append(qi * K + kc)
    ia, ib, key = np.array(ia), np.array(ib), np.array(key)
    lg = score_pairs(model, st, ia, st, ib, L, dev)
    X = np.bincount(key, weights=lg, minlength=len(qs) * K) / np.maximum(np.bincount(key, minlength=len(qs) * K), 1)
    return top, X.reshape(len(qs), K)


def fuse(S, top, X, w):
    """Additive, scale-preserving: S[q,c] += w * sd_K(S[q,top]) * z_K(X)[q,c] for the top-K (groupcap-compatible)."""
    out = S.copy()
    base = np.take_along_axis(S, top, 1)
    np.put_along_axis(out, top, base + w * base.std(1, keepdims=True) * zk(X), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xckpt", required=True)
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--sets", nargs="+", default=["pub2", "priv2"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--base", default="v015", help="'v013' | 'v015' | explicit 'spec:w ...' ensemble string")
    a = ap.parse_args()
    dev = torch.device(a.device)
    model, xa, ea = load_xenc(a.xckpt, dev)
    ws = (0.0, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 99.0)
    tot = {w: [] for w in ws}
    for p in a.sets:
        for seed in a.seeds:
            S, t = base_S(p, seed, {"v013": BEST, "v015": V015}.get(a.base, a.base))
            top, X = cross_topk(model, ea["L"], dev, p, seed, S, a.K)
            rec = np.mean([t[i] in top[i] for i in range(len(t))])
            line = [f"{p} s{seed} top{a.K}-recall {rec:.3f}"]
            for w in ws:
                sc = topk_score(fuse(S, top, X, w), t)["score"]; tot[w].append(sc)
                line.append(f"w{w:g} {sc:.4f}")
            print(" ".join(line), flush=True)
    print("MEAN " + " ".join(f"w{w:g} {np.mean(v):.4f}" for w, v in tot.items()))


if __name__ == "__main__":
    main()
