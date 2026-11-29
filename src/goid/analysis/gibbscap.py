"""Posterior marginals of the owner assignment under the real v2 structure, by Gibbs sampling with swap moves.
State: one owner per question; a candidate is used at most once within {q2,q3,q5} and within {q1,q3}.
Target: prod_q exp(Z[q, owner(q)] / T). Rao-Blackwellised marginals (conditional distribution of each question at each sweep)."""
import numba as nb
import numpy as np


@nb.njit(cache=True)
def _gibbs(LW, inA, inB, sweeps, burn, seed):
    np.random.seed(seed)
    n, m = LW.shape
    W = np.empty_like(LW)
    mx = np.empty(n)
    for q in range(n):
        mx[q] = LW[q].max()
        W[q] = np.exp(LW[q] - mx[q])
    holdA = -np.ones(m, np.int64)
    holdB = -np.ones(m, np.int64)
    own = -np.ones(n, np.int64)
    order = np.argsort(-mx)
    for q in order:                      # greedy start
        best, bv = -1, -np.inf
        for c in range(m):
            if (inA[q] and holdA[c] >= 0) or (inB[q] and holdB[c] >= 0):
                continue
            if LW[q, c] > bv:
                bv, best = LW[q, c], c
        own[q] = best
        if inA[q]:
            holdA[best] = q
        if inB[q]:
            holdB[best] = q
    P = np.zeros((n, m))
    p = np.zeros(m)
    for s in range(sweeps):
        for q in np.random.permutation(n):
            d = own[q]
            if inA[q]:
                holdA[d] = -1
            if inB[q]:
                holdB[d] = -1
            tot = 0.0
            for c in range(m):
                ok = not ((inA[q] and holdA[c] >= 0) or (inB[q] and holdB[c] >= 0))
                p[c] = W[q, c] if ok else 0.0
                tot += p[c]
            if s >= burn:
                P[q] += p / tot
            u = np.random.random() * tot
            acc, new = 0.0, d
            for c in range(m):
                acc += p[c]
                if acc >= u and p[c] > 0:
                    new = c
                    break
            own[q] = new
            if inA[q]:
                holdA[new] = q
            if inB[q]:
                holdB[new] = q
            # swap move: q proposes a candidate held by another question, which takes q's current candidate
            cum = np.cumsum(W[q])
            c = int(np.searchsorted(cum, np.random.random() * cum[-1]))
            d = own[q]
            if c == d:
                continue
            r = -1
            if inA[q] and holdA[c] >= 0:
                r = holdA[c]
            if inB[q] and holdB[c] >= 0:
                if r >= 0 and holdB[c] != r:
                    continue
                r = holdB[c]
            if r < 0:
                continue
            # r must be able to take d
            if (inA[r] and holdA[d] >= 0 and holdA[d] != q) or (inB[r] and holdB[d] >= 0 and holdB[d] != q):
                continue
            # q must not conflict on c with a holder other than r (checked above); acceptance = w_r(d) / w_r(c)
            if np.random.random() < W[r, d] / max(W[r, c], 1e-300):
                for x, v in ((q, d), (r, c)):
                    if inA[x] and holdA[v] == x:
                        holdA[v] = -1
                    if inB[x] and holdB[v] == x:
                        holdB[v] = -1
                own[q], own[r] = c, d
                for x, v in ((q, c), (r, d)):
                    if inA[x]:
                        holdA[v] = x
                    if inB[x]:
                        holdB[v] = x
    return P / max(sweeps - burn, 1)


def gibbscap(Z, grp, T=0.9, sweeps=600, burn=100, seed=0, sets=((2, 3, 5), (1, 3))):
    inA = np.isin(grp, sets[0])
    inB = np.isin(grp, sets[1])
    P = _gibbs((Z / T).astype(np.float64), inA, inB, sweeps, burn, seed)
    return np.log(P + 1e-12) + 1e-3 * Z   # tiny tie-break by the input score for candidates never visited
