"""Vectorised batch construction from the packed npz games."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from goid.prep import PROC

from .model import PAD, sym_tables

SYM = sym_tables()


class GameStore:
    def __init__(self, path: Path | str):
        z = np.load(path, allow_pickle=False)
        self.mv = z["mv"].astype(np.int64)
        self.mc = z["mc"]
        self.off = z["off"]
        self.hd = z["hd"].astype(np.int64)
        self.pcol = z["pcol"]
        self.owner = z["owner"]
        self.extra = {k: z[k] for k in z.files if k not in ("mv", "mc", "off", "hd", "pcol", "owner")}
        self.n = len(self.off) - 1
        self.lens = np.diff(self.off)

    def batch(self, idx: np.ndarray, L: int, sym: np.ndarray | int = 0, device="cpu"):
        idx = np.asarray(idx)
        st = self.off[idx]
        n = np.minimum(self.lens[idx], L)
        ar = np.arange(L)[None]
        valid = ar < n[:, None]
        pos = np.where(valid, st[:, None] + ar, 0)
        coord = np.where(valid, self.mv[pos], PAD)
        k = np.broadcast_to(np.asarray(sym), idx.shape)
        coord = SYM[k[:, None], coord]
        mc = self.mc[pos]
        side = np.where(valid, mc == self.pcol[idx][:, None], 0)
        colr = np.where(valid, mc, 0)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)
        return (t(coord.astype(np.int64)), t(side.astype(np.int64)), t(colr.astype(np.int64)),
                t(np.clip(self.hd[idx], 0, 3)), t(~valid))


def load(name: str) -> GameStore:
    return GameStore(PROC / f"{name}.npz")
