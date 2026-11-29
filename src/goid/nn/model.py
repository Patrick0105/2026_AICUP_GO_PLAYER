"""GoStyleFormer: Transformer encoder over a game's move sequence -> L2-normalised style embedding."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NCOORD = 362  # 361 points + pass
PAD = 362


def sym_tables() -> np.ndarray:
    """(8, 363) lookup: coord -> coord under the 8 dihedral symmetries (pass/pad fixed)."""
    t = np.zeros((8, 363), np.int64)
    for k in range(8):
        for c in range(361):
            y, x = divmod(c, 19)
            if k & 4:
                x, y = y, x
            if k & 1:
                x = 18 - x
            if k & 2:
                y = 18 - y
            t[k, c] = y * 19 + x
        t[k, 361] = 361
        t[k, 362] = 362
    return t


class Block(nn.Module):
    def __init__(self, d, h, ff, drop):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.h = h
        self.drop = drop

    def forward(self, x, mask):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.drop if self.training else 0.0)
        x = x + F.dropout(self.o(a.transpose(1, 2).reshape(B, L, D)), self.drop, self.training)
        x = x + F.dropout(self.ff(self.n2(x)), self.drop, self.training)
        return x


class GoStyleFormer(nn.Module):
    def __init__(self, d=256, layers=6, heads=8, ff=1024, maxlen=256, emb=256, drop=0.1, nfeat=0):
        super().__init__()
        self.coord = nn.Embedding(NCOORD + 1, d, padding_idx=PAD)
        self.ply = nn.Embedding(maxlen + 1, d)
        self.side = nn.Embedding(2, d)      # mover is target player?
        self.colr = nn.Embedding(2, d)      # mover colour B/W
        self.hd = nn.Embedding(4, d)
        self.feat = nn.Linear(nfeat, d) if nfeat else None
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([Block(d, heads, ff, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, emb))
        self.maxlen = maxlen
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, coord, side, colr, hd, pad, feat=None):
        """coord/side/colr: (B,L) long; hd: (B,) long; pad: (B,L) bool True=padding."""
        B, L = coord.shape
        pos = torch.arange(1, L + 1, device=coord.device)
        x = self.coord(coord) + self.ply(pos)[None] + self.side(side) + self.colr(colr)
        if self.feat is not None and feat is not None:
            x = x + self.feat(feat)
        x = torch.cat([self.cls.expand(B, -1, -1) + self.hd(hd)[:, None], x], 1)
        keep = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=coord.device), ~pad], 1)
        mask = keep[:, None, None, :]  # (B,1,1,L+1) True = attend
        for b in self.blocks:
            x = b(x, mask)
        x = self.norm(x)
        tgt = (side == 1) & ~pad
        tw = torch.cat([torch.zeros(B, 1, device=x.device), tgt.float()], 1)
        mean_t = (x * tw[..., None]).sum(1) / tw.sum(1, keepdim=True).clamp(min=1)
        z = self.head(torch.cat([x[:, 0], mean_t], -1))
        return F.normalize(z, dim=-1)


class CosFace(nn.Module):
    def __init__(self, emb, ncls, s=30.0, m=0.25, subcenters=1):
        super().__init__()
        self.W = nn.Parameter(torch.randn(ncls * subcenters, emb) / math.sqrt(emb))
        self.s, self.m, self.k, self.n = s, m, subcenters, ncls

    def forward(self, z, y):
        cos = z @ F.normalize(self.W, dim=-1).t()
        if self.k > 1:
            cos = cos.view(-1, self.n, self.k).max(-1).values
        logits = self.s * (cos - self.m * F.one_hot(y, self.n))
        return F.cross_entropy(logits, y), cos
