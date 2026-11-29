"""Compact fixed-width game store for low-RAM training boxes (the department workstation's container has a
14 GiB memory limit shared by several accounts).

Per game the first LMAX plies (default 192 = MSF's window; `--lmax 320` keeps whole games), 5 x uint16 per ply = 10 B:
  w0 = mv (9 bit) | mc << 9 | (dia >> 16) << 10     w1 = dia & 0xFFFF      w2 = pat
  w3 = lib | cap << 4 | atr << 8 | esc << 12        w4 = no | np << 4 | dn << 8 | dp << 12
data/packed/<name>/moves.npy (n, LMAX, 5) is memory-mapped -> it lives in the page cache (reclaimable) and the
resident set stays at ~1.5 GB (torch/CUDA). meta.npz: lens, hd, pcol, owner, rank, n_train, npat.
`PackedStore.batch` returns exactly what `MSFStore.batch` returns for windows starting at ply 0 (verified by
`--check`).  Extra stores are appended as NEW classes in the given order (same as MSFStore.extend).

python -m goid.nn.packed --out trainxo --stores train cand_pub cand_priv ogs
python -m goid.nn.packed --out trainxo320 --lmax 320 --stores train cand_pub cand_priv ogs   # full-length games
python -m goid.nn.packed --check cand_pub2 [--lmax 320]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from numba import njit, prange

from goid.prep import PROC

from .data import SYM
from .model import PAD
from .patch import PC, W, game_patches

LMAX = 192
PACKED = PROC.parent / "packed"
CATS = ("lib", "cap", "atr", "esc", "no", "np", "dn", "dp")


@njit(cache=True, parallel=True)
def batch_patches2d(mv, mc, n, L, out):
    for b in prange(mv.shape[0]):
        game_patches(mv[b, :n[b]], mc[b, :n[b]], 0, L, out[b])


def pack(stores, out, chunk=50000, lmax=LMAX):
    LMAX = lmax  # noqa: N806 (local override of the module default)
    metas, total = [], 0
    for s in stores:
        z = np.load(PROC / f"{s}.npz")
        metas.append(len(z["off"]) - 1); total += metas[-1]
    d = PACKED / out; d.mkdir(parents=True, exist_ok=True)
    M = np.lib.format.open_memmap(d / "moves.npy", mode="w+", dtype=np.uint16, shape=(total, LMAX, 5))
    lens, hd, pcol, owner, rank = [], [], [], [], []
    base = g0 = 0; npat = 0; n_train = metas[0]
    for s in stores:
        z = np.load(PROC / f"{s}.npz"); f = np.load(PROC / f"mf_{s}.npz")
        mv, mc, off = z["mv"], z["mc"], z["off"]
        F = {k: f[k] for k in ("pat", "dia") + CATS}
        npat = max(npat, int(F["pat"].max()))
        n = len(off) - 1
        L = np.minimum(np.diff(off), LMAX)
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            pos = off[a:b, None] + np.arange(LMAX)[None]
            valid = np.arange(LMAX)[None] < L[a:b, None]
            pos = np.where(valid, pos, 0)
            g = lambda x: np.where(valid, x[pos], 0).astype(np.int64)
            dia = g(F["dia"])
            w = np.zeros((b - a, LMAX, 5), np.int64)
            w[..., 0] = g(mv) | (g(mc) << 9) | ((dia >> 16) << 10)
            w[..., 1] = dia & 0xFFFF
            w[..., 2] = g(F["pat"])
            w[..., 3] = g(F["lib"]) | (g(F["cap"]) << 4) | (g(F["atr"]) << 8) | (g(F["esc"]) << 12)
            w[..., 4] = g(F["no"]) | (g(F["np"]) << 4) | (g(F["dn"]) << 8) | (g(F["dp"]) << 12)
            M[g0 + a:g0 + b] = w.astype(np.uint16)
        lens.append(L.astype(np.int16)); hd.append(z["hd"].astype(np.int8)); pcol.append(z["pcol"].astype(np.int8))
        own = z["owner"].astype(np.int64)
        owner.append((own + base).astype(np.int32)); base = int(owner[-1].max()) + 1
        rank.append(z["game_rank"].astype(np.int8) if "game_rank" in z.files else np.full(n, -1, np.int8))
        g0 += n
        print(f"packed {s}: {n} games -> classes up to {base}", flush=True)
    M.flush(); del M
    np.savez(d / "meta.npz", lens=np.concatenate(lens), hd=np.concatenate(hd), pcol=np.concatenate(pcol),
             owner=np.concatenate(owner), rank=np.concatenate(rank), n_train=n_train, npat=npat)
    (d / "stores.json").write_text(json.dumps(stores))


class PackedStore:
    def __init__(self, name, patch=False, mmap=True):
        d = PACKED / name
        self.moves = np.load(d / "moves.npy", mmap_mode="r" if mmap else None)
        self.lmax = int(self.moves.shape[1])
        z = np.load(d / "meta.npz")
        self.lens = z["lens"].astype(np.int64); self.hd = z["hd"].astype(np.int64); self.pcol = z["pcol"]
        self.owner = z["owner"]; self.rank = z["rank"].astype(np.int64)
        self.n = len(self.lens); self.n_train = int(z["n_train"]); self.npat = int(z["npat"])
        self.patch = bool(patch)

    def batch(self, idx, L, sym, device, start=None):
        assert start is None and L <= self.lmax, "packed stores hold windows starting at ply 0"
        idx = np.asarray(idx)
        order = np.argsort(idx, kind="stable")
        rec = np.empty((len(idx), L, 5), np.uint16)
        rec[order] = self.moves[idx[order], :L]  # sorted reads: friendlier to page cache / disk
        rec = rec.astype(np.int64)
        w0, w1, w2, w3, w4 = (rec[..., i] for i in range(5))
        n = np.minimum(self.lens[idx], L)
        valid = np.arange(L)[None] < n[:, None]
        mv = w0 & 511; mc = (w0 >> 9) & 1
        k = np.broadcast_to(np.asarray(sym), idx.shape)
        coord = SYM[k[:, None], np.where(valid, mv, PAD)]
        side = np.where(valid, mc == self.pcol[idx][:, None], 0)
        colr = np.where(valid, mc, 0)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a).astype(np.int64)).to(device, non_blocking=True)
        raw = {"pat": w2, "dia": w1 | (((w0 >> 10) & 1) << 16),
               "lib": w3 & 15, "cap": (w3 >> 4) & 15, "atr": (w3 >> 8) & 15, "esc": (w3 >> 12) & 15,
               "no": w4 & 15, "np": (w4 >> 4) & 15, "dn": (w4 >> 8) & 15, "dp": (w4 >> 12) & 15}
        feats = {k2: t(np.where(valid, v, 0)) for k2, v in raw.items()}
        if self.patch:
            P = np.zeros((len(idx), L, PC, W, W), np.uint8)
            batch_patches2d(np.ascontiguousarray(mv), np.ascontiguousarray(mc.astype(np.int8)), n, L, P)
            feats["patch"] = torch.from_numpy(P).to(device, non_blocking=True)
        padm = torch.from_numpy(np.ascontiguousarray(~valid)).to(device, non_blocking=True)
        return (t(coord), t(side), t(colr), t(np.clip(self.hd[idx], 0, 3)), padm, feats)


def check(name, L=192, n=256, lmax=LMAX):
    from .msf import MSFStore
    pack([name], f"_check_{name}", lmax=lmax)
    L = lmax
    a, b = MSFStore(name, 48), PackedStore(f"_check_{name}", 48)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, a.n, n); sym = np.zeros(n, np.int64)
    xa, xb = a.batch(idx, L, sym, "cpu"), b.batch(idx, L, sym, "cpu")
    bad = [i for i in range(5) if not torch.equal(xa[i], xb[i])]
    bad += [k for k in xa[5] if not torch.equal(xa[5][k], xb[5][k])]
    print("check", name, "OK" if not bad else f"MISMATCH {bad}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--stores", nargs="+")
    ap.add_argument("--check")
    ap.add_argument("--lmax", type=int, default=LMAX, help="plies kept per game (320 = whole games in this data)")
    a = ap.parse_args()
    if a.check:
        check(a.check, lmax=a.lmax)
    else:
        pack(a.stores, a.out, lmax=a.lmax)


if __name__ == "__main__":
    main()
