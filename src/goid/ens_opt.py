"""Fast ensemble-weight search on cached pool-CV similarity matrices (v2), with moves a plain coordinate
greedy search cannot make: after coordinate ascent, random 2-coordinate moves (shift weight between two
components).  Incremental updates (only the changed components are re-added) keep one evaluation at a few ms.

  python -m goid.ens_opt --base configs/fusion_v2_components.txt --add <spec> ... --out outputs/fusion.txt
  --holdout: report the out-of-sample effect (optimise on seeds {0,1} and score on {2,3}, and vice versa).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from .poolcv import topk_score
from .predict import cv_S
from .prep import PROC
from .rerank import zrow

GRID = [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 16.0]
ZCACHE = Path("data/featcache/zS")


def load_Z(spec, st, seed, owner):
    """z-scored CV similarity (float16) + truth, cached on disk per (spec, set, seed)."""
    ZCACHE.mkdir(parents=True, exist_ok=True)
    pcv = os.environ.get("GOID_PROBE_CV", "matched") if "%prb" in spec else ""
    f = ZCACHE / (hashlib.md5(f"{spec}|{st}|{seed}{'|' + pcv if pcv and pcv != 'std' else ''}".encode()).hexdigest()[:16] + ".npz")
    if f.exists():
        z = np.load(f)
        return z["Z"], z["t"]
    S, t = cv_S(spec, st, seed, owner)
    Z = zrow(S).astype(np.float16)
    np.savez(f, Z=Z, t=t)
    return Z, t


def score_ranks(S, t):
    true_s = S[np.arange(len(t)), t]
    rank = (S > true_s[:, None]).sum(1) + 1
    return np.where(rank <= 5, np.exp(-(rank - 1.0)), 0.0).mean()


class Ens:
    def __init__(self, Zs, ts, ws):
        self.Zs, self.ts = Zs, ts  # Zs[c][k] float16 (nq, ncand); ts[k]
        self.ws = np.array(ws, np.float64)
        self.S = [sum(self.ws[c] * Zs[c][k].astype(np.float32) for c in range(len(Zs)) if self.ws[c])
                  if self.ws.any() else np.zeros_like(Zs[0][k], np.float32) for k in range(len(ts))]

    def score(self, S=None, ks=None):
        S = self.S if S is None else S
        ks = range(len(self.ts)) if ks is None else ks
        return float(np.mean([score_ranks(S[k], self.ts[k]) for k in ks]))

    def trial(self, changes, ks=None):
        """changes: {component: new weight}; returns (score, new S list) without committing."""
        ks = list(range(len(self.ts))) if ks is None else ks
        S2 = {}
        for k in ks:
            s = self.S[k].copy()
            for c, w in changes.items():
                d = w - self.ws[c]
                if d:
                    s += np.float32(d) * self.Zs[c][k].astype(np.float32)
            S2[k] = s
        return float(np.mean([score_ranks(S2[k], self.ts[k]) for k in ks])), S2

    def commit(self, changes, S2):
        for c, w in changes.items():
            self.ws[c] = w
        for k, s in S2.items():
            self.S[k] = s


def optimise(Zs, ts, ws0, ks, fixed0=True, rounds=3, pair_iters=3000, seed=0, tol=5e-5, log=print):
    e = Ens([[Z[k] for k in ks] for Z in Zs], [ts[k] for k in ks], ws0)
    best = e.score()
    log(f"start {best:.4f}")
    n = len(Zs)
    for r in range(rounds):  # coordinate ascent (as ens_greedy)
        imp = False
        for i in range(1 if fixed0 else 0, n):
            for g in GRID:
                if g == e.ws[i]:
                    continue
                s, S2 = e.trial({i: g})
                if s > best + tol:
                    best, imp = s, True
                    e.commit({i: g}, S2)
        log(f"coord round {r}: {best:.4f}")
        if not imp:
            break
    rng = np.random.default_rng(seed)
    gi = {g: j for j, g in enumerate(GRID)}
    acc = 0
    for it in range(pair_iters):  # random 2-coordinate moves of +-1..3 grid steps
        i, j = rng.choice(np.arange(1 if fixed0 else 0, n), 2, replace=False)
        ch = {}
        for c in (i, j):
            cur = gi.get(float(e.ws[c]), int(np.argmin(np.abs(np.array(GRID) - e.ws[c]))))
            nxt = int(np.clip(cur + rng.choice([-3, -2, -1, 1, 2, 3]), 0, len(GRID) - 1))
            ch[c] = GRID[nxt]
        s, S2 = e.trial(ch)
        if s > best + tol:
            best = s; e.commit(ch, S2); acc += 1
        if (it + 1) % 1000 == 0:
            log(f"pair iter {it + 1}: {best:.4f} (accepted {acc})")
    return e.ws, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="models2.txt (spec:weight ...) to start from")
    ap.add_argument("--add", nargs="*", default=[], help="new specs (start at weight 0)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--pair_iters", type=int, default=3000)
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--bag", type=int, default=0, help="K>0: average the weights found on K random halves of the CV "
                                                        "splits (2 of 4 seeds per pool; less selection noise)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    toks = Path(a.base).read_text().split()
    specs = [t.rsplit(":", 1)[0] for t in toks] + a.add
    ws0 = [float(t.rsplit(":", 1)[1]) for t in toks] + [0.0] * len(a.add)
    splits = [(st, sd) for st in ("pub2", "priv2") for sd in a.seeds]
    Zs = [[None] * len(splits) for _ in specs]; ts = [None] * len(splits)
    for k, (st, sd) in enumerate(splits):
        owner = np.load(PROC / f"cand_{st}.npz")["owner"]
        for c, sp in enumerate(specs):
            Zs[c][k], ts[k] = load_Z(sp, st, sd, owner)
    print(f"{len(specs)} components x {len(splits)} splits loaded", flush=True)
    allk = list(range(len(splits)))
    base = Ens(Zs, ts, ws0)
    print(f"base (init weights) {base.score():.4f}", flush=True)
    if a.holdout:  # 2-fold over CV seeds: is the gain of the search (and of the new components) out-of-sample?
        for fold in ([0, 1], [2, 3]):
            tr = [k for k, (st, sd) in enumerate(splits) if sd in fold]
            te = [k for k in allk if k not in tr]
            for label, specs_mask in (("old only", [w > 0 for w in ws0]), ("old+new", [True] * len(specs))):
                sub = [c for c in range(len(specs)) if specs_mask[c]]
                w, _ = optimise([Zs[c] for c in sub], ts, [ws0[c] for c in sub], tr, pair_iters=a.pair_iters,
                                log=lambda *x: None)
                full = np.zeros(len(specs)); full[sub] = w
                ein = Ens(Zs, ts, full)
                print(f"fold train seeds {fold}: {label:8s} train {ein.score(ks=tr):.4f} test {ein.score(ks=te):.4f} "
                      f"(init weights test {base.score(ks=te):.4f})", flush=True)
    if a.bag:
        rng = np.random.default_rng(123)
        W, oos = [], []
        for b in range(a.bag):
            tr = [k for st in ("pub2", "priv2") for k in
                  rng.choice([k for k, (s2, _) in enumerate(splits) if s2 == st], len(a.seeds) // 2, replace=False)]
            te = [k for k in allk if k not in tr]
            wb, _ = optimise(Zs, ts, ws0, tr, pair_iters=a.pair_iters, seed=b, log=lambda *x: None)
            W.append(wb / max(wb[0], 1e-9))  # first component fixed at its init weight -> same scale
            oos.append(Ens(Zs, ts, wb).score(ks=te) - base.score(ks=te))
            print(f"bag {b}: out-of-sample vs init {oos[-1]:+.4f}", flush=True)
        w = np.mean(W, 0) * ws0[0]
        best = Ens(Zs, ts, w).score()
        print(f"bagged weights: 8-split {best:.4f} (mean out-of-sample gain of a single half-split search "
              f"{np.mean(oos):+.4f})", flush=True)
    else:
        w, best = optimise(Zs, ts, ws0, allk, pair_iters=a.pair_iters, log=lambda *x: print(*x, flush=True))
    e = Ens(Zs, ts, w)
    per = {st: float(np.mean([score_ranks(e.S[k], ts[k]) for k, (s2, _) in enumerate(splits) if s2 == st]))
           for st in ("pub2", "priv2")}
    line = " ".join(f"{sp}:{float(np.round(x, 2)):g}" for sp, x in zip(specs, w) if np.round(x, 2) > 0)
    print("BEST", f"{best:.4f}", json.dumps({k: round(v, 4) for k, v in per.items()}), line, flush=True)
    if a.out:
        Path(a.out).write_text(line + "\n")




def fit_lr(Zs, ts, ks, l2=1e-3, iters=300, lr=0.05, init=None, device="cpu"):
    """Learned linear score fusion: non-negative weights w (softplus) on the z-scored component similarities,
    trained with softmax cross-entropy of the true candidate over the pool (+ L2), on CV splits ks.
    Smooth / convex surrogate of the top-5 metric -> much less selection noise than discrete weight search."""
    import torch
    X = torch.stack([torch.stack([torch.from_numpy(Zs[c][k].astype(np.float32)) for c in range(len(Zs))]) for k in ks])
    X = X.to(device)  # (K, C, nq, ncand)
    T = torch.stack([torch.from_numpy(np.asarray(ts[k], np.int64)) for k in ks]).to(device)
    C = len(Zs)
    w0 = np.full(C, 0.3) if init is None else np.maximum(np.asarray(init, np.float64), 1e-3)
    raw = torch.tensor(np.log(np.expm1(w0)), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=lr)
    for _ in range(iters):
        w = torch.nn.functional.softplus(raw)
        logits = torch.einsum("kcqn,c->kqn", X, w)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), T.reshape(-1)) + l2 * (w ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return torch.nn.functional.softplus(raw).detach().cpu().numpy().astype(np.float64)


def fit_approx(Zs, ts, ks, w_init, tau=0.1, iters=200, lr=0.02, device="cpu"):
    """Directly optimise a smoothed version of the competition metric (ApproxNDCG-style, Qin et al. 2010):
    rank~ = 1 + sum_j sigmoid((s_j - s_true) / tau), metric~ = mean exp(-(rank~ - 1)), with the fused score
    s = sum_c w_c z_c / sum_c w_c (scale-free) and w >= 0 (softplus).  Initialised from the CE solution."""
    import torch
    X = torch.stack([torch.stack([torch.from_numpy(Zs[c][k].astype(np.float32)) for c in range(len(Zs))]) for k in ks])
    X = X.to(device)
    T = torch.stack([torch.from_numpy(np.asarray(ts[k], np.int64)) for k in ks]).to(device)
    w0 = np.maximum(np.asarray(w_init, np.float64), 1e-3)
    raw = torch.tensor(np.log(np.expm1(w0)), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=lr)
    ar = torch.arange(T.shape[1], device=device)
    for _ in range(iters):
        w = torch.nn.functional.softplus(raw)
        S = torch.einsum("kcqn,c->kqn", X, w / w.sum())
        st = S.gather(2, T[..., None])                       # (K, nq, 1)
        r = torch.sigmoid((S - st) / tau).sum(2) - 0.5          # self term sigmoid(0) = 0.5 removed
        loss = -torch.exp(-r).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    w = torch.nn.functional.softplus(raw).detach().cpu().numpy().astype(np.float64)
    return w / w[0] if w[0] > 0 else w


def main_lr():
    """python -m goid.ens_opt lr --base <models2.txt> --add <spec>... [--l2 ...] -> 2-fold OOS + full fit."""
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--base", required=True)
    ap.add_argument("--add", nargs="*", default=[])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--l2", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2])
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    toks = Path(a.base).read_text().split()
    specs = [t.rsplit(":", 1)[0] for t in toks] + a.add
    ws0 = [float(t.rsplit(":", 1)[1]) for t in toks] + [0.0] * len(a.add)
    splits = [(st, sd) for st in ("pub2", "priv2") for sd in a.seeds]
    Zs = [[None] * len(splits) for _ in specs]; ts = [None] * len(splits)
    for k, (st, sd) in enumerate(splits):
        owner = np.load(PROC / f"cand_{st}.npz")["owner"]
        for c, sp in enumerate(specs):
            Zs[c][k], ts[k] = load_Z(sp, st, sd, owner)
    allk = list(range(len(splits)))
    base = Ens(Zs, ts, ws0)
    print(f"{len(specs)} components; base weights 8-split {base.score():.4f}", flush=True)
    folds = [([k for k, (_, sd) in enumerate(splits) if sd in f], [k for k, (_, sd) in enumerate(splits) if sd not in f])
             for f in ([0, 1], [2, 3])]
    old = [c for c in range(len(specs)) if ws0[c] > 0]
    approx = float(os.environ.get("ENS_APPROX", "0"))  # tau > 0: refine the CE weights with fit_approx
    for l2 in a.l2:
        res = []
        for tr, te in folds:
            for label, sub in (("old", old), ("all", list(range(len(specs))))):
                w = fit_lr([Zs[c] for c in sub], ts, tr, l2=l2, iters=a.iters)
                if approx:
                    w = fit_approx([Zs[c] for c in sub], ts, tr, w, tau=approx)
                full = np.zeros(len(specs)); full[sub] = w
                res.append((label, Ens(Zs, ts, full).score(ks=te)))
        o = np.mean([s for l, s in res if l == "old"]); n = np.mean([s for l, s in res if l == "all"])
        print(f"l2 {l2:g}: 2-fold OOS  old-only {o:.4f}  all {n:.4f}  (diff {n - o:+.4f})  "
              + " ".join(f"{l}:{s:.4f}" for l, s in res), flush=True)
    l2 = a.l2[0] if len(a.l2) == 1 else float(os.environ.get("ENS_L2", a.l2[len(a.l2) // 2]))
    w = fit_lr(Zs, ts, allk, l2=l2, iters=a.iters)
    if approx:
        w = fit_approx(Zs, ts, allk, w, tau=approx)
    w = w / w[0] * ws0[0] if ws0[0] > 0 else w
    e = Ens(Zs, ts, w)
    per = {st: float(np.mean([score_ranks(e.S[k], ts[k]) for k, (s2, _) in enumerate(splits) if s2 == st]))
           for st in ("pub2", "priv2")}
    line = " ".join(f"{sp}:{float(np.round(x, 2)):g}" for sp, x in zip(specs, w) if np.round(x, 2) > 0)
    print(f"LR (l2 {l2:g}) full fit: 8-split {e.score():.4f}", json.dumps({k: round(v, 4) for k, v in per.items()}), flush=True)
    print("BEST", f"{e.score():.4f}", line, flush=True)
    if a.out:
        Path(a.out).write_text(line + "\n")


if __name__ == "__main__":
    main_lr() if len(sys.argv) > 1 and sys.argv[1] == "lr" else main()
