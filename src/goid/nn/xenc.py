"""Cross-encoder re-ranker ("MSF-X"): one transformer reads TWO games jointly ([CLS] game A | game B) and predicts
whether the same player played both. Attention across the two move sequences can match concrete shared habits
(the same opening in the same corner, the same joseki branch, the same reply to a shape) that a pooled per-game
embedding blurs. Used to re-score each query's top-K candidates from the bi-encoder ensemble.

Motivation (pool-CV, best ensemble): true candidate is top-1 for 57-61% of queries but top-20 for 91-93%.

Init: token embeddings + transformer blocks from a trained MSF (default m004, raw orientation).
Training pairs from the 8007 training players: 50% positive (two different games of one player), 50% negative
(half from the player's 50 nearest players by MSF centroid = hard negatives, half random).

python -m goid.nn.xenc --name x001 --init runs/m004_msf4x256_nosym_s1_24k/best.pt --device cuda:0 --steps 16000
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from goid.data import ROOT

from .msf import MSF, MSFStore, embed


def tokens(enc: MSF, coord, side, colr, hd, pad, feats, p0=None):
    B, L = coord.shape
    ar = torch.arange(1, L + 1, device=coord.device)[None]
    x = (enc.coord(coord) + enc.ply(ar) + enc.side(side) + enc.colr(colr) + enc.pat(feats["pat"]) + enc.dia(feats["dia"]))
    for k, e in enc.cat.items():
        x = x + e(feats[k])
    if enc.penc is not None:
        x = x + enc.penc(feats["patch"]).to(x.dtype)
    return x + enc.hd(hd)[:, None], pad


class MSFX(nn.Module):
    def __init__(self, enc: MSF, d: int, bi: MSF | None = None, emb: int = 256):
        super().__init__()
        self.enc = enc
        self.bi = bi  # hybrid: frozen bi-encoder supplies per-game embeddings (late-interaction features)
        if bi is not None:
            for q in bi.parameters():
                q.requires_grad_(False)
        self.seg = nn.Embedding(2, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        din = d + (2 * emb + 1 if bi is not None else 0)
        self.head = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.normal_(self.cls, std=0.02)
        if bi is not None:
            self.cos_w = nn.Parameter(torch.tensor(10.0))  # direct path: logit starts as a scaled bi-encoder cosine
            self.cos_b = nn.Parameter(torch.tensor(-2.5))

    def forward(self, b1, b2):
        x1, p1 = tokens(self.enc, *b1)
        x2, p2 = tokens(self.enc, *b2)
        B = x1.shape[0]
        x = torch.cat([self.cls.expand(B, -1, -1), x1 + self.seg.weight[0], x2 + self.seg.weight[1]], 1)
        keep = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=x.device), ~p1, ~p2], 1)
        mask = keep[:, None, None, :]
        for blk in self.enc.blocks:
            x = blk(x, mask)
        x = self.enc.norm(x)
        h = x[:, 0]
        if self.bi is None:
            return self.head(h).squeeze(-1).float()
        with torch.no_grad():
            self.bi.eval()
            e1 = self.bi(*b1).float(); e2 = self.bi(*b2).float()
        c = (e1 * e2).sum(-1, keepdim=True)
        feat = torch.cat([h.float(), e1 * e2, (e1 - e2).abs(), c], -1)
        return (self.head(feat.to(h.dtype)).squeeze(-1).float() + self.cos_w * c.squeeze(-1) + self.cos_b)


def load_xenc(ckpt, dev):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]; ea = ck["enc_args"]
    mk = lambda: MSF(ck["npat"], ck["ndia"], ea["d"], ea["layers"], ea["heads"], max(ea["L"], ea.get("maxply", 0)),
                     ea["emb"], ea["drop"], ea.get("patch", 0))
    m = MSFX(mk(), ea["d"], mk() if a.get("hybrid", 0) else None, ea["emb"]).to(dev)
    m.load_state_dict(ck["model"])
    return m, a, ea


@torch.no_grad()
def score_pairs(model, st_a: MSFStore, ia, st_b: MSFStore, ib, L, dev, bs=256):
    """Same-player logits for game pairs (st_a[ia[k]], st_b[ib[k]])."""
    model.eval()
    out = np.empty(len(ia), np.float32)
    z = np.zeros(bs, np.int64)
    for s in range(0, len(ia), bs):
        a, b = ia[s:s + bs], ib[s:s + bs]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model(st_a.batch(a, L, z[:len(a)], dev), st_b.batch(b, L, z[:len(b)], dev))
        out[s:s + len(a)] = y.cpu().numpy()
    return out


def hard_neighbours(enc, st, L, dev, k=50, per=20, seed=0):
    """k nearest training players by MSF centroid (<= per games each)."""
    rng = np.random.default_rng(seed)
    order = np.argsort(st.owner, kind="stable")
    cnt = np.bincount(st.owner); starts = np.r_[0, np.cumsum(cnt)[:-1]]
    pick = np.concatenate([rng.choice(order[s:s + c], min(c, per), replace=False) for s, c in zip(starts, cnt)])
    E = []
    enc.eval()
    with torch.no_grad():
        for s in range(0, len(pick), 512):
            b = pick[s:s + 512]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                E.append(F.normalize(enc(*st.batch(b, L, np.zeros(len(b), np.int64), dev)).float(), dim=-1).cpu().numpy())
    E = np.concatenate(E)
    C = np.zeros((len(cnt), E.shape[1]), np.float32); np.add.at(C, st.owner[pick], E)
    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
    S = C @ C.T
    np.fill_diagonal(S, -9)
    return np.argsort(-S, 1)[:, :k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", default="runs/m004_msf4x256_nosym_s1_24k/best.pt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--bs", type=int, default=192)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--hard", type=float, default=0.5, help="fraction of negatives drawn from the 50 nearest players")
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hybrid", type=int, default=0, help="1 = add frozen bi-encoder late-interaction features")
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    out = ROOT / "runs" / a.name; out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")

    def log(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); logf.write(s + "\n"); logf.flush()

    dev = torch.device(a.device)
    ck = torch.load(a.init, map_location="cpu", weights_only=False); ea = ck["args"]
    patch = ea.get("patch", 0)
    tr = MSFStore("train", patch)
    enc = MSF(ck["npat"], ck["ndia"], ea["d"], ea["layers"], ea["heads"], max(ea["L"], ea.get("maxply", 0)), ea["emb"],
              ea["drop"], patch).to(dev)
    enc.load_state_dict(ck["model"])
    L = ea["L"]
    nb = hard_neighbours(enc, tr, L, dev)
    log(f"hard neighbours ready {nb.shape}")
    bi = None
    if a.hybrid:
        bi = MSF(ck["npat"], ck["ndia"], ea["d"], ea["layers"], ea["heads"], max(ea["L"], ea.get("maxply", 0)), ea["emb"],
                 ea["drop"], patch).to(dev)
        bi.load_state_dict(ck["model"])
    model = MSFX(enc, ea["d"], bi, ea["emb"]).to(dev)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    order = np.argsort(tr.owner, kind="stable"); cnt = np.bincount(tr.owner); starts = np.r_[0, np.cumsum(cnt)[:-1]]
    multi = np.flatnonzero(cnt[tr.owner] >= 2)  # anchors whose player has another game
    npl = len(cnt)

    def game_of(players):
        return order[starts[players] + (rng.random(len(players)) * cnt[players]).astype(np.int64)]

    # validation pairs on an unseen pool (pub2): 4000 balanced pairs (positives = two different games of one player)
    va = MSFStore("cand_pub2", patch); vo = va.owner
    vgames = [np.flatnonzero(vo == i) for i in range(int(vo.max()) + 1)]
    vr = np.random.default_rng(123); A, Bv, pos = [], [], []
    for k in range(4000):
        pa_ = int(vr.integers(len(vgames))); g1, g2 = vr.choice(vgames[pa_], 2, replace=False)
        if k % 2 == 0:
            A.append(g1); Bv.append(g2); pos.append(True)
        else:
            pb_ = (pa_ + int(vr.integers(1, len(vgames)))) % len(vgames)
            A.append(g1); Bv.append(int(vr.choice(vgames[pb_]))); pos.append(False)
    A, Bv, pos = np.array(A), np.array(Bv), np.array(pos)
    t0 = time.time(); rl = ra = 0.0
    zero = np.zeros(a.bs, np.int64)
    for step in range(1, a.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            anc = multi[rng.integers(0, len(multi), a.bs)]
            pa = tr.owner[anc]
            y = rng.random(a.bs) < 0.5
            neg = np.where(rng.random(a.bs) < a.hard, nb[pa, rng.integers(0, nb.shape[1], a.bs)],
                           (pa + rng.integers(1, npl, a.bs)) % npl)
            pb = np.where(y, pa, neg)
            gb = game_of(pb)
            clash = y & (gb == anc)
            while clash.any():
                gb[clash] = game_of(pb[clash]); clash = y & (gb == anc)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(tr.batch(anc, L, zero, dev), tr.batch(gb, L, zero, dev))
            yt = torch.from_numpy(y.astype(np.float32)).to(dev)
            loss = F.binary_cross_entropy_with_logits(logit, yt)
            (loss / a.accum).backward()
        torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0); opt.step(); sched.step()
        acc = ((logit > 0).float() == yt).float().mean().item()
        rl = loss.item() if step == 1 else 0.98 * rl + 0.02 * loss.item()
        ra = acc if step == 1 else 0.98 * ra + 0.02 * acc
        if step % 200 == 0:
            log(f"step {step} loss {rl:.4f} acc {ra:.3f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s "
                f"mem {torch.cuda.max_memory_reserved(dev) / 2**30:.2f}G")
        if step % a.eval_every == 0 or step == a.steps:
            s = score_pairs(model, va, A, va, Bv, L, dev)
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(pos, s)
            log(f"EVAL step {step} pub2 pair AUC {auc:.4f} acc {np.mean((s > 0) == pos):.4f}")
            torch.save({"model": model.state_dict(), "args": vars(a), "enc_args": ea, "npat": ck["npat"],
                        "ndia": ck["ndia"], "step": step, "auc": auc}, out / "last.pt")
    log("done")


if __name__ == "__main__":
    main()
