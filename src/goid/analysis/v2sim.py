"""v2 simulator with KNOWN truth, built from the v1 pools (800 unseen players x 100 games).

Mirrors hypothesis H1 for the real v2 sets: 600 candidates x 10 profile games; 4 question groups (1/2/3/5
query games) of 100 questions each; owners distinct WITHIN a group, drawn independently ACROSS groups
(~42% of questions then have a same-owner sibling in another group). Also simulates the alternatives
("distinct": 400 distinct owners, "iid": owners with replacement) to compare collision statistics.

Transductive methods evaluated (all on z-scored similarity):
  groupcap  : per-group Sinkhorn with a free-mass dummy row (each candidate absorbs <=1 question per group)
  qe        : cross-group query expansion  S_i + a * sum_j softmax_j(QQ_ij / T) S_j  (j in other groups, top-k)
python -m goid.analysis.v2sim --models bow:runs/b005_tok3_attn/best.pt:1 bow:runs/b004_tok2_attn/best.pt:0.3
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.special import logsumexp

from goid.predict import get_feats, parse_models
from goid.prep import PROC
from goid.rerank import zrow

GROUPS = (1, 2, 3, 5)


def build(rng, owners, n_cand=600, per_group=100, prof=10, mode="h1"):
    """owners: list of game-index arrays (one per player). Returns profile lists, question lists, truth, group."""
    pl = rng.choice(len(owners), n_cand, replace=False)
    games = [rng.permutation(owners[p]) for p in pl]
    profiles = [g[:prof] for g in games]
    ptr = [prof] * n_cand
    qgames, truth, grp = [], [], []
    if mode == "distinct":
        own_all = rng.choice(n_cand, per_group * len(GROUPS), replace=False)
    for gi, ng in enumerate(GROUPS):
        if mode == "h1":
            own = rng.choice(n_cand, per_group, replace=False)
        elif mode == "iid":
            own = rng.integers(0, n_cand, per_group)
        else:
            own = own_all[gi * per_group:(gi + 1) * per_group]
        for c in own:
            qgames.append(games[c][ptr[c]:ptr[c] + ng]); ptr[c] += ng
            truth.append(c); grp.append(ng)
    return profiles, qgames, np.array(truth), np.array(grp)


def centroids(G, lists):
    X = np.stack([G[l].sum(0) for l in lists])
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def score(S, truth):
    t = S[np.arange(len(truth)), truth]
    r = (S > t[:, None]).sum(1) + 1
    return float(np.where(r <= 5, np.exp(-(r - 1)), 0).mean())


def groupcap(Z, grp, tau=0.3, iters=20):
    out = np.empty_like(Z)
    for g in np.unique(grp):
        ix = np.where(grp == g)[0]
        X = Z[ix] / tau
        nq, nc = X.shape
        X = np.vstack([X, np.zeros((1, nc))])
        logr = np.log(np.r_[np.ones(nq), max(nc - nq, 1e-3)])
        for _ in range(iters):
            X = X - logsumexp(X, 1, keepdims=True) + logr[:, None]
            X = X - logsumexp(X, 0, keepdims=True)
        out[ix] = X[:nq]
    return out


STRUCT_SETS = ((2, 3, 5), (1, 3))


def structcap(Z, grp, tau=0.9, iters=40, sets=STRUCT_SETS):
    """Assignment for the owner structure measured on the real v2 test: a candidate owns at most one question within
    {q2, q3, q5} and within {q1, q3}, while q1 can share owners with q2 and q5. Row-normalised entropic assignment with dual
    column potentials <= 0 per capacity set (Bregman / KL projection onto the capacity constraints)."""
    L = Z / tau
    masks = [np.isin(grp, s) for s in sets]
    b = [np.zeros(Z.shape[1]) for _ in sets]
    for _ in range(iters):
        L = L - logsumexp(L, 1, keepdims=True)
        for k, r in enumerate(masks):
            nb = np.minimum(0.0, b[k] - logsumexp(L[r], axis=0))
            L[r] += nb - b[k]
            b[k] = nb
    return L


def qe(Z, QQ, grp, alpha=0.5, T=0.05, k=3):
    W = np.where(grp[:, None] != grp[None], QQ, -np.inf)
    np.fill_diagonal(W, -np.inf)
    if k:
        kth = -np.sort(-W, 1)[:, k - 1:k]
        W = np.where(W >= kth, W, -np.inf)
    W = np.exp((W - W.max(1, keepdims=True)) / T)
    W /= W.sum(1, keepdims=True)
    return Z + alpha * W @ Z


def collisions(S, grp):
    top1 = S.argmax(1)
    same = cross = 0
    for i in range(len(top1)):
        m = top1[i + 1:] == top1[i]
        g = grp[i + 1:][m]
        same += int((g == grp[i]).sum()); cross += int((g != grp[i]).sum())
    return same, cross


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--modes", nargs="+", default=["h1", "distinct", "iid"])
    a = ap.parse_args()
    models = parse_models(a.models)
    Gs, owners_all, base = [], [], 0
    for p in ("pub", "priv"):
        own = np.load(PROC / f"cand_{p}.npz")["owner"]
        feats = [get_feats(s, p)[0] for s, _ in models]
        Gs.append(feats)
        for o in np.unique(own):
            owners_all.append(np.where(own == o)[0] + base)
        base += len(own)
    Gm = [np.concatenate([Gs[0][m], Gs[1][m]]) for m in range(len(models))]
    ws = [w for _, w in models]
    for mode in a.modes:
        res = {}
        for rep in range(a.reps):
            rng = np.random.default_rng(100 + rep)
            prof, qg, truth, grp = build(rng, owners_all, mode=mode)
            Z = sum(w * zrow(centroids(G, qg) @ centroids(G, prof).T) for G, w in zip(Gm, ws))
            Q0 = centroids(Gm[0], qg)
            QQ = Q0 @ Q0.T
            s, c = collisions(Z, grp)
            res.setdefault("collide same/cross", []).append((s, c))
            res.setdefault("none", []).append(score(Z, truth))
            for g in GROUPS:
                res.setdefault(f"none_q{g}", []).append(score(Z[grp == g], truth[grp == g]))
            for tau in (0.2, 0.3, 0.5):
                res.setdefault(f"groupcap{tau}", []).append(score(groupcap(Z, grp, tau), truth))
            for alpha in (0.3, 0.6, 1.0):
                for T in (0.02, 0.05):
                    for k in (1, 3):
                        Zq = qe(Z, QQ, grp, alpha, T, k)
                        res.setdefault(f"qe a{alpha} T{T} k{k}", []).append(score(Zq, truth))
                        if alpha == 0.6 and T == 0.05:
                            res.setdefault(f"qe a{alpha} T{T} k{k}+groupcap0.3", []).append(score(groupcap(Zq, grp, 0.3), truth))
        sc = np.array(res.pop("collide same/cross"))
        base = np.mean(res["none"])
        print(f"== mode {mode}: collisions same {sc[:,0].mean():.1f} cross {sc[:,1].mean():.1f} "
              f"(ratio {sc[:,1].sum()/max(sc[:,0].sum(),1):.2f}); none {base:.4f} | " +
              " ".join(f"q{g} {np.mean(res[f'none_q{g}']):.3f}" for g in GROUPS))
        for s_, k in sorted(((np.mean(v), k) for k, v in res.items() if not k.startswith("none")), reverse=True)[:8]:
            print(f"   {k:32s} {s_:.4f} ({s_-base:+.4f})")


if __name__ == "__main__":
    main()


def profile_aug(Gc_list, Gq_list, ws, prof_sums, q_sums, grp, theta=0.5, tau=0.1, iters=2, gamma=1.0,
                same_group=False, cap_tau=None):
    """Transductive profile augmentation. *_sums: per model (n_cand,d)/(n_q,d) UNnormalised game-embedding sums.
    Confident questions (softmax(Z/tau) max >= theta) add gamma*conf*their games to the predicted candidate's
    profile; each question is rescored against profiles that exclude its own contribution (and, unless
    same_group, contributions from its own size group). Returns final combined z-scored S."""
    def S_of(Pm, Qm):
        Pn = Pm / (np.linalg.norm(Pm, axis=-1, keepdims=True) + 1e-9)
        Qn = Qm / (np.linalg.norm(Qm, axis=1, keepdims=True) + 1e-9)
        return Qn, Pn
    Z = sum(w * zrow(S_of(P, Q)[0] @ S_of(P, Q)[1].T) for P, Q, w in zip(prof_sums, q_sums, ws))
    for _ in range(iters):
        Zr = groupcap(Z, grp, cap_tau) if cap_tau else Z
        L = Zr / tau
        p = np.exp(L - L.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        a, conf = p.argmax(1), p.max(1)
        use = conf >= theta
        Znew = 0
        for P, Q, w in zip(prof_sums, q_sums, ws):
            Qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
            S = np.empty((len(Q), len(P)), np.float32)
            for g in np.unique(grp):
                src = use & ((grp != g) | same_group)
                aug = np.zeros_like(P)
                np.add.at(aug, a[src], gamma * conf[src, None] * Q[src])
                Pg = P + aug
                ix = np.where(grp == g)[0]
                Pn = Pg / (np.linalg.norm(Pg, axis=1, keepdims=True) + 1e-9)
                S[ix] = Qn[ix] @ Pn.T
                if same_group:  # remove own contribution
                    for i in ix[use[ix]]:
                        c = a[i]; Pc = Pg[c] - gamma * conf[i] * Q[i]
                        S[i, c] = Qn[i] @ (Pc / (np.linalg.norm(Pc) + 1e-9))
            Znew = Znew + w * zrow(S)
        Z = Znew
    return Z
