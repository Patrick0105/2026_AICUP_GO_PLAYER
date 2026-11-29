"""Self-supervised CV inside the candidate pools (no labels needed).

For each player in a pool, hold out n_q of their games as a pseudo query
(v1: n_q in {5,10,15,20}; v2: n_q in {1,2,3,5}); the player's profile is built from
the remaining games, every other player keeps all games. Scored with the official
Top-5 exp decay. Mirrors the real test structure closely (v2 profiles are 1-5 games
smaller than the real 10, so v2 CV is slightly pessimistic).
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

NQ = {"pub": [5, 10, 15, 20], "priv": [5, 10, 15, 20], "pub2": [1, 2, 3, 5], "priv2": [1, 2, 3, 5]}
W = np.exp(-np.arange(5))


def make_split(player_ids: np.ndarray, prefix: str, seed: int = 0):
    """Returns list of (player_index, heldout_game_indices) and the player list."""
    rng = np.random.default_rng(seed)
    pids = np.array(sorted(set(player_ids)))
    pidx = {p: i for i, p in enumerate(pids)}
    games_of = [[] for _ in pids]
    for gi, p in enumerate(player_ids):
        games_of[pidx[p]].append(gi)
    qs = []
    for i, gl in enumerate(games_of):
        nq = NQ[prefix][rng.integers(4)]
        nq = min(nq, len(gl) - 1)
        held = rng.choice(gl, size=nq, replace=False)
        qs.append((i, np.sort(held)))
    return pids, games_of, qs


def topk_score(S: np.ndarray, truth: np.ndarray) -> dict:
    """S: (nq, nplayers) similarity; truth: true player index per query."""
    true_s = S[np.arange(len(truth)), truth]
    rank = (S > true_s[:, None]).sum(1) + 1  # 1-based
    sc = np.where(rank <= 5, np.exp(-(rank - 1)), 0.0)
    return {"score": float(sc.mean()), "top1": float((rank == 1).mean()), "top5": float((rank <= 5).mean()),
            "rank": rank}


def centroid_eval(G: sparse.csr_matrix, player_ids: np.ndarray, prefix: str, seed: int = 0):
    """G: per-game L2-normalized feature rows (sparse or dense). Centroid cosine scoring."""
    pids, games_of, qs = make_split(player_ids, prefix, seed)
    pidx = {p: i for i, p in enumerate(pids)}
    ci = np.array([pidx[p] for p in player_ids])
    A = sparse.csr_matrix((np.ones(len(ci), np.float32), (ci, np.arange(len(ci)))), shape=(len(pids), len(ci)))
    Psum = A @ G
    Psum = Psum.toarray() if sparse.issparse(Psum) else np.asarray(Psum)
    S = np.zeros((len(qs), len(pids)), np.float32)
    truth = np.zeros(len(qs), int)
    P_all = normalize(Psum)
    for qi, (pi, held) in enumerate(qs):
        qv = G[held].sum(0)
        qv = np.asarray(qv).ravel()
        qv = qv / (np.linalg.norm(qv) + 1e-9)
        own = Psum[pi] - np.asarray(G[held].sum(0)).ravel()
        own = own / (np.linalg.norm(own) + 1e-9)
        s = P_all @ qv
        s[pi] = own @ qv
        S[qi] = s
        truth[qi] = pi
    return topk_score(S, truth)


def knn_eval(G, player_ids: np.ndarray, colors: np.ndarray, prefix: str, seed: int = 0,
             agg: str = "max", same_color: bool = False, topm: int = 2):
    """Per-query-game nearest-candidate-game aggregation (handles multi-opening/colour players)."""
    pids, games_of, qs = make_split(player_ids, prefix, seed)
    pidx = {p: i for i, p in enumerate(pids)}
    ci = np.array([pidx[p] for p in player_ids])
    order = np.argsort(ci, kind="stable")
    S_out = np.zeros((len(qs), len(pids)), np.float32)
    truth = np.zeros(len(qs), int)
    for qi, (pi, held) in enumerate(qs):
        sims = G[held] @ G.T
        sims = sims.toarray() if sparse.issparse(sims) else np.asarray(sims)
        sims[:, held] = -np.inf  # held-out games are not in the profile
        if same_color:
            mism = colors[held][:, None] != colors[None, :]
            sims = np.where(mism, sims - 0.5, sims)
        acc = np.zeros(len(pids), np.float32)
        for row in sims:
            r = row[order].reshape(len(pids), -1) if len(set(len(g) for g in games_of)) == 1 else None
            if r is None:
                raise ValueError("variable pool sizes not supported")
            if agg == "max":
                v = r.max(1)
            else:
                v = np.sort(r, 1)[:, -topm:]
                v = np.where(np.isfinite(v), v, np.nan)
                v = np.nanmean(v, 1)
            acc += np.nan_to_num(v, nan=-1)
        S_out[qi] = acc
        truth[qi] = pi
    return topk_score(S_out, truth)


def matched_eval(G, player_ids: np.ndarray, prefix: str, seed: int = 0, method: str = "centroid",
                 score_fn=None):
    """Size-matched pool CV: for queries holding out n_q games, EVERY candidate's profile uses exactly
    (pool_size - n_q) games (rivals randomly subsampled), removing the profile-size bias.
    method: 'centroid' | 'knnmax' | custom score_fn(Qgames, Pgames_list) -> scores."""
    rng = np.random.default_rng(seed + 1000)
    pids, games_of, qs = make_split(player_ids, prefix, seed)
    npl = len(pids)
    dense = not sparse.issparse(G)
    S = np.zeros((len(qs), npl), np.float32)
    truth = np.array([pi for pi, _ in qs])
    by_n = {}
    for qi, (pi, held) in enumerate(qs):
        by_n.setdefault(len(held), []).append(qi)
    for nq, qlist in by_n.items():
        sub = [rng.choice(gl, size=len(gl) - nq, replace=False) if len(gl) > nq else np.array(gl) for gl in games_of]
        if method == "centroid":
            rows = np.concatenate(sub); owners = np.concatenate([[i] * len(s) for i, s in enumerate(sub)])
            A = sparse.csr_matrix((np.ones(len(rows), np.float32), (owners, rows)), shape=(npl, G.shape[0]))
            P = normalize(A @ G)
        for qi in qlist:
            pi, held = qs[qi]
            own = np.setdiff1d(games_of[pi], held)
            if method == "centroid":
                qv = normalize(G[held].sum(0).reshape(1, -1) if dense else sparse.csr_matrix(G[held].sum(0)))
                s = np.asarray((P @ qv.T).todense()).ravel() if sparse.issparse(P) else (P @ qv.T).ravel()
                ov = G[own].sum(0)
                ov = np.asarray(ov).ravel(); ov = ov / (np.linalg.norm(ov) + 1e-9)
                qd = np.asarray(G[held].sum(0)).ravel(); qd = qd / (np.linalg.norm(qd) + 1e-9)
                s[pi] = ov @ qd
            else:
                sims = G[held] @ G.T
                sims = sims.toarray() if sparse.issparse(sims) else np.asarray(sims)
                s = np.array([sims[:, (own if i == pi else sub[i])].max(1).sum() for i in range(npl)])
            S[qi] = s
    return topk_score(S, truth)
