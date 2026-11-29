"""Per-move categorical features for sequence models (from the numba simulator).

Output data/proc/mf_{name}.npz with flat int16 arrays aligned to the packed moves of {name}.npz:
  pat  : canonical 3x3 pattern class id (1..8740), 0 = pass
  dia  : radius-2 diamond class id (vocab of training codes with count>=20), 0 = pass/rare
  lib  : liberties after move (0-4), cap: captured stones (0-3), atr: opp groups in atari (0-2),
  esc  : escaped from atari (0/1), no/np: nearest own/opp stone distance (0-5),
  dn/dp: own/opp stones within Chebyshev 2 (0-6)
python -m goid.movefeat
"""
from __future__ import annotations

import json
from multiprocessing import Pool

import numpy as np

from .board import canon_table, game_features_ext
from .prep import PROC

FIELDS = ["pat", "dia", "lib", "cap", "atr", "esc", "no", "np", "dn", "dp"]
_CANON = None
_PATID = None


def _init():
    global _CANON, _PATID
    _CANON = canon_table()
    u = np.unique(_CANON)
    _PATID = np.zeros(4 ** 8, np.int32)
    _PATID[u] = np.arange(1, len(u) + 1)


def _feat_chunk(chunk):
    out = []
    for mv, mc in chunk:
        f = game_features_ext(mv, mc)
        pas = f[:, 0] < 0
        pat = np.where(pas, 0, _PATID[_CANON[np.clip(f[:, 0], 0, None)]])
        out.append(np.stack([pat, f[:, 5], np.minimum(f[:, 2], 4), np.minimum(f[:, 1], 3), np.minimum(f[:, 3], 2),
                             f[:, 4], f[:, 6], f[:, 7], f[:, 8], f[:, 9]], 1).astype(np.int32))
    return out


def _chunks(z, size=2000):
    off, mv, mc = z["off"], z["mv"], z["mc"]
    n = len(off) - 1
    for s in range(0, n, size):
        yield [(mv[off[i]:off[i + 1]], mc[off[i]:off[i + 1]]) for i in range(s, min(n, s + size))]


def main(nproc=6, min_count=20):
    names = ["train"] + [f"cand_{p}" for p in ("pub", "priv", "pub2", "priv2")] + [f"query_{p}" for p in ("pub", "priv", "pub2", "priv2")]
    dvocab = None
    with Pool(nproc, initializer=_init) as pool:
        for nm in names:
            z = np.load(PROC / f"{nm}.npz")
            F = np.empty((int(z["off"][-1]), 10), np.int32)  # preallocated (memory-safe); col1 = raw diamond code
            pos0 = 0
            for part in pool.imap(_feat_chunk, _chunks(z)):
                for a in part:
                    F[pos0:pos0 + len(a)] = a
                    pos0 += len(a)
            assert pos0 == len(F)
            if dvocab is None:  # build diamond vocab on training moves
                codes, cnt = np.unique(F[F[:, 0] > 0, 1], return_counts=True)
                keep = codes[cnt >= min_count]
                dvocab = {int(c): i + 1 for i, c in enumerate(keep)}
                (PROC / "mf_dia_vocab.json").write_text(json.dumps({"n": len(dvocab) + 1}))
                lut_codes, lut_ids = keep, np.arange(1, len(keep) + 1)
            d = np.zeros(len(F), np.int32)
            pos = np.searchsorted(lut_codes, F[:, 1])
            pos = np.clip(pos, 0, len(lut_codes) - 1)
            hit = (lut_codes[pos] == F[:, 1]) & (F[:, 0] > 0)
            d[hit] = lut_ids[pos[hit]]
            F[:, 1] = d
            np.savez(PROC / f"mf_{nm}.npz", **{k: F[:, i].astype(np.int32 if k in ("pat", "dia") else np.int8) for i, k in enumerate(FIELDS)})
            print(nm, F.shape, "dia vocab", len(dvocab) + 1, "pat max", int(F[:, 0].max()), flush=True)
            del F, d


if __name__ == "__main__":
    main()
