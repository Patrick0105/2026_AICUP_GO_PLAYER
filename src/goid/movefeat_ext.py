"""Move features (mf_*.npz, same schema as goid.movefeat) for NEW packed sets, e.g. external OGS data.

The diamond-shape vocabulary was built from training codes at prep time and only its size was saved, so the
code->id lookup is rebuilt by recomputing raw codes on a training subset and pairing them with the stored ids
(data/proc/mf_dia_lut.npz). Codes never seen in the subset map to 0 (= rare), like unseen codes at test time.
python -m goid.movefeat_ext --lut          # once
python -m goid.movefeat_ext --names ogs
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool

import numpy as np

from . import movefeat as M
from .prep import PROC


def _raw_codes(chunk):
    out = []
    for mv, mc in chunk:
        f = M.game_features_ext(mv, mc)
        out.append(np.where(f[:, 0] < 0, -1, f[:, 5]).astype(np.int64))
    return out


def build_lut(n_games=150000, nproc=6, seed=0):
    z = np.load(PROC / "train.npz"); mf = np.load(PROC / "mf_train.npz")
    off, mv, mc = z["off"], z["mv"], z["mc"]; dia = mf["dia"]
    g = np.sort(np.random.default_rng(seed).choice(len(off) - 1, n_games, replace=False))
    chunks = [[(mv[off[i]:off[i + 1]], mc[off[i]:off[i + 1]]) for i in g[s:s + 2000]]
              for s in range(0, len(g), 2000)]
    codes, ids = [], []
    with Pool(nproc, initializer=M._init) as pool:
        for ci, part in enumerate(pool.imap(_raw_codes, chunks)):
            for k, c in enumerate(part):
                i = g[ci * 2000 + k]
                codes.append(c); ids.append(dia[off[i]:off[i + 1]])
    codes, ids = np.concatenate(codes), np.concatenate(ids).astype(np.int64)
    m = (codes >= 0) & (ids > 0)
    pairs = np.unique(np.stack([codes[m], ids[m]], 1), axis=0)
    assert len(np.unique(pairs[:, 0])) == len(pairs), "code -> id must be a function"
    np.savez(PROC / "mf_dia_lut.npz", codes=pairs[:, 0], ids=pairs[:, 1])
    print(f"lut: {len(pairs)} codes (vocab {int(ids.max())}); unseen-in-subset ids {int(ids.max()) - len(np.unique(pairs[:, 1]))}")


def compute(name, nproc=6):
    lut = np.load(PROC / "mf_dia_lut.npz"); lc, li = lut["codes"], lut["ids"]
    z = np.load(PROC / f"{name}.npz")
    F = np.empty((int(z["off"][-1]), 10), np.int32); pos0 = 0
    with Pool(nproc, initializer=M._init) as pool:
        for part in pool.imap(M._feat_chunk, M._chunks(z)):
            for a in part:
                F[pos0:pos0 + len(a)] = a; pos0 += len(a)
    d = np.zeros(len(F), np.int32)
    pos = np.clip(np.searchsorted(lc, F[:, 1]), 0, len(lc) - 1)
    hit = (lc[pos] == F[:, 1]) & (F[:, 0] > 0)
    d[hit] = li[pos[hit]]
    F[:, 1] = d
    np.savez(PROC / f"mf_{name}.npz", **{k: F[:, i].astype(np.int32 if k in ("pat", "dia") else np.int8) for i, k in enumerate(M.FIELDS)})
    print(name, F.shape, "dia hit rate", float(hit.mean()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lut", action="store_true"); ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--nproc", type=int, default=6); ap.add_argument("--name", default=None)
    a = ap.parse_args()
    if a.lut:
        build_lut(nproc=a.nproc)
    for n in a.names:
        compute(n, a.nproc)
