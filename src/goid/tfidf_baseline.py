"""TF-IDF baseline: symmetry-canonical opening/shape tokens + TF-IDF centroid cosine.

No training data needed: each candidate is profiled from its own pool games.
Usage: python -m goid.tfidf_baseline --out outputs/tfidf_baseline.csv
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .data import SETS, load_candidates, load_queries
from .sgf import canonical_k, parse_sgf, sym
from .submission import validate_submission, write_submission


def game_tokens(sgf: str, color: str, ply_open: int = 24, ply_uni: int = 120, ply_bi: int = 60, opp: float = 0, opp_open: int = 24, opp_uni: int = 120, meta: int = 0):
    hd, moves = parse_sgf(sgf)
    k = canonical_k(moves)
    toks = [f"hd{hd}", f"col{color}"]
    if meta and moves:
        n = len(moves)
        last = moves[-1]
        npass = sum(1 for m in moves if m[1] < 0)
        toks += [f"len{min(n // 25, 14)}", f"lastme{int(last[0] == color)}", f"endpass{int(last[1] < 0)}",
                 f"npass{min(npass, 3)}", f"len{min(n // 25, 14)}_lastme{int(last[0] == color)}"] * meta
    prev = None
    for t, (c, x, y) in enumerate(moves[:ply_uni]):
        cx, cy = sym(x, y, k)
        if c == color:
            pos = f"{cx}_{cy}" if cx >= 0 else "pass"
            if t < ply_open:
                toks.append(f"o{t}_{pos}")
                toks.append(f"o{t // 4}q_{pos}")
            toks.append(f"u_{pos}")
            if prev is not None and prev[0] >= 0 and cx >= 0:
                dx, dy = cx - prev[0], cy - prev[1]
                if abs(dx) <= 3 and abs(dy) <= 3:
                    toks.append(f"r_{dx}_{dy}")
                else:
                    toks.append("r_far")
                if t < ply_bi:
                    toks.append(f"b_{prev[0]}_{prev[1]}_{pos}")
        elif opp:
            pos = f"{cx}_{cy}" if cx >= 0 else "pass"
            if t < opp_open:
                toks.append(f"Oo{t}_{pos}")
            if t < opp_uni:
                toks.append(f"Ou_{pos}")
        prev = (cx, cy)
    return toks


def run(out: Path):
    t0 = time.time()
    rows = {}
    for p in SETS:
        cands = load_candidates(p)
        queries = load_queries(p)
        cdocs = [game_tokens(s, c) for s, c in zip(cands["sgf_content"], cands["color"])]
        qdocs, qowner = [], []
        for qi, q in enumerate(queries):
            for s, c in q["games"]:
                qdocs.append(game_tokens(s, c))
                qowner.append(qi)
        vec = TfidfVectorizer(analyzer=lambda d: d, sublinear_tf=True, min_df=2, dtype=np.float32)
        vec.fit(cdocs + qdocs)
        C = normalize(vec.transform(cdocs))
        Q = normalize(vec.transform(qdocs))
        pids = np.array(sorted(set(cands["player_id"])))
        pidx = {pid: i for i, pid in enumerate(pids)}
        ci = np.array([pidx[x] for x in cands["player_id"]])
        A = sparse.csr_matrix((np.ones(len(ci), np.float32), (ci, np.arange(len(ci)))), shape=(len(pids), len(ci)))
        Pc = normalize(A @ C)
        qo = np.array(qowner)
        B = sparse.csr_matrix((np.ones(len(qo), np.float32), (qo, np.arange(len(qo)))), shape=(len(queries), len(qo)))
        Qc = normalize(B @ Q)
        S = (Qc @ Pc.T).toarray()
        top = np.argsort(-S, axis=1)[:, :5]
        for qi, q in enumerate(queries):
            rows[q["question_id"]] = list(pids[top[qi]])
        print(f"[{p}] cands={len(cands)} players={len(pids)} queries={len(queries)} vocab={len(vec.vocabulary_)} t={time.time()-t0:.1f}s", flush=True)
    write_submission(rows, out)
    print(validate_submission(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    run(ap.parse_args().out)
