"""BoW style embedding: EmbeddingBag(tokens) -> MLP -> L2 emb, CosFace over training players.

python -m goid.bow.train --name b001 --device cuda:1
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
from goid.nn.evalcv import matched_centroid_cv
from goid.nn.model import CosFace
from goid.prep import PROC


class Bow:
    def __init__(self, name, tag: str = "bow", ids=None, off=None):
        if ids is None:
            z = np.load(PROC / f"{tag}_{name}.npz")
            ids, off = z["ids"], z["off"]
        self.ids, self.off = ids, off
        self.n = len(self.off) - 1
        self.lens = np.diff(self.off)

    @staticmethod
    def concat(parts):
        """parts: list of (Bow, game_index_array). Returns a new Bow with those games in order."""
        ids, lens = [], []
        for b, idx in parts:
            for i in idx:
                ids.append(b.ids[b.off[i]:b.off[i + 1]])
            lens.append(b.lens[idx])
        lens = np.concatenate(lens)
        off = np.zeros(len(lens) + 1, np.int64); off[1:] = np.cumsum(lens)
        return Bow(None, ids=np.concatenate(ids), off=off)

    def batch(self, idx, device, drop: float = 0.0, rng=None):
        st, ln = self.off[idx], self.lens[idx]
        tot = int(ln.sum())
        rep = np.repeat(st - np.concatenate([[0], np.cumsum(ln)[:-1]]), ln)
        flat = self.ids[np.arange(tot) + rep]
        offs = np.concatenate([[0], np.cumsum(ln)[:-1]])
        if drop > 0:  # token dropout augmentation
            keep = rng.random(tot) >= drop
            seg = np.repeat(np.arange(len(idx)), ln)
            flat, seg = flat[keep], seg[keep]
            cnt = np.bincount(seg, minlength=len(idx))
            offs = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a).astype(np.int64)).to(device, non_blocking=True)
        return t(flat), t(offs)


class BowNet(nn.Module):
    def __init__(self, vocab, d=384, emb=256, hidden=1024, drop=0.1, pool="mean"):
        super().__init__()
        self.pool = pool
        if pool == "mean":
            self.bag = nn.EmbeddingBag(vocab + 1, d, mode="mean", padding_idx=0)
        else:  # learned token-importance pooling: softmax(score[token]) weighted mean (+ plain mean)
            self.bag = nn.EmbeddingBag(vocab + 1, d, mode="sum", padding_idx=0)
            self.tokscore = nn.Embedding(vocab + 1, 1)
            nn.init.zeros_(self.tokscore.weight)
        din = d if pool == "mean" else 2 * d
        self.mlp = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, hidden), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, emb))

    def forward(self, flat, offs, pre=False):
        """pre=True: the LayerNorm'd pooled bag (input of the projection MLP), L2-normalised."""
        if self.pool == "mean":
            h = self.bag(flat, offs)
        else:
            n = offs.numel()
            seg = torch.zeros(flat.numel(), dtype=torch.long, device=flat.device)
            seg[offs[1:]] = 1
            seg = torch.cumsum(seg, 0)
            sc = self.tokscore(flat).squeeze(-1)
            mx = torch.full((n,), -1e9, device=flat.device).scatter_reduce(0, seg, sc, "amax")
            e = torch.exp(sc - mx[seg])
            den = torch.zeros(n, device=flat.device).index_add_(0, seg, e)
            w = e / den[seg]
            cnt = torch.bincount(seg, minlength=n).clamp(min=1).float()
            hw = self.bag(flat, offs, per_sample_weights=w)
            hm = self.bag(flat, offs) / cnt[:, None]
            h = torch.cat([hw, hm], -1)
        if pre:
            return F.normalize(self.mlp[0](h), dim=-1)
        return F.normalize(self.mlp(h), dim=-1)


@torch.no_grad()
def embed(model, bow: Bow, device, bs=4096, pre=False):
    model.eval()
    out = []
    for s in range(0, bow.n, bs):
        out.append(model(*bow.batch(np.arange(s, min(s + bs, bow.n)), device), pre=pre).float().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--emb", type=int, default=256)
    ap.add_argument("--s", type=float, default=30.0)
    ap.add_argument("--m", type=float, default=0.25)
    ap.add_argument("--tokdrop", type=float, default=0.1)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="bow", help="token set files: bow | bow2")
    ap.add_argument("--pool", default="mean", help="mean | attn")
    ap.add_argument("--subc", type=int, default=1, help="CosFace sub-centres per player")
    ap.add_argument("--gallery", default="none", help="none | cv (pools minus CV-held-out games) | full (all candidate games)")
    ap.add_argument("--gallery_w", type=float, default=3.0, help="sampling up-weight of gallery games")
    ap.add_argument("--episodic", type=float, default=0.0, help="weight of prototypical set-matching loss")
    ap.add_argument("--K", type=int, default=8, help="games per player in episodic batches")
    ap.add_argument("--ep_s", type=float, default=20.0)
    ap.add_argument("--extra", nargs="+", default=[], help="extra labelled stores as NEW classes, e.g. cand_pub cand_priv ogs "
                                                           "(needs <tag>_<name>.npz: python -m goid.bow.tokens_ext)")
    ap.add_argument("--evsets", nargs="+", default=["pub", "pub2"], help="pool-CV sets for eval / best.pt selection")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    logf = open(out / "log.txt", "a")

    def log(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    vocab = len(json.loads((PROC / f"{a.tag}_vocab.json").read_text()))
    tr = Bow("train", a.tag)
    owner = np.load(PROC / "train.npz")["owner"]
    ncls = int(owner.max()) + 1
    samp_w = None
    if a.gallery != "none":
        from goid.poolcv import make_split
        parts, owners = [(tr, np.arange(tr.n))], [owner]
        for gp in ("pub", "priv", "pub2", "priv2"):
            gb = Bow(f"cand_{gp}", a.tag)
            go = np.load(PROC / f"cand_{gp}.npz")["owner"]
            keep = np.ones(gb.n, bool)
            if a.gallery == "cv" and gp in ("pub", "pub2"):
                _, _, qs = make_split(go, gp, 0)
                for _, held in qs:
                    keep[held] = False
            idx = np.where(keep)[0]
            parts.append((gb, idx)); owners.append(go[idx] + ncls)
            ncls += int(go.max()) + 1
            log(f"gallery {gp}: +{len(idx)} games ({int(go.max())+1} classes)")
        ntr = tr.n
        tr = Bow.concat(parts)
        owner = np.concatenate(owners).astype(np.int64)
        samp_w = np.ones(tr.n); samp_w[ntr:] = a.gallery_w; samp_w /= samp_w.sum()
    if a.extra:  # whole-store concatenation (fast path; Bow.concat is per game)
        ids, offs, owners, base = [tr.ids], [tr.off], [owner.astype(np.int64)], tr.off[-1]
        for x in a.extra:
            b = Bow(x, a.tag); o = np.load(PROC / f"{x}.npz")["owner"].astype(np.int64)
            ids.append(b.ids); offs.append(b.off[1:] + base); base += b.off[-1]
            owners.append(o + ncls); ncls += int(o.max()) + 1
            log(f"extra {x}: +{b.n} games ({int(o.max()) + 1} classes)")
        tr = Bow(None, ids=np.concatenate(ids), off=np.concatenate(offs))
        owner = np.concatenate(owners)
        del ids
    ev = {p: (Bow(f"cand_{p}", a.tag), np.load(PROC / f"cand_{p}.npz")["owner"]) for p in a.evsets}
    dev = torch.device(a.device)
    model = BowNet(vocab, a.d, a.emb, a.hidden, pool=a.pool).to(dev)
    order = np.argsort(owner, kind="stable")
    starts = np.concatenate([[0], np.cumsum(np.bincount(owner, minlength=ncls))])
    elig = np.where(np.diff(starts) >= a.K)[0]
    head = CosFace(a.emb, ncls, a.s, a.m, a.subc).to(dev)
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    warm = 300
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    t0 = time.time(); best = -1; rl = ra = 0.0
    for step in range(1, a.steps + 1):
        model.train()
        if a.episodic > 0:
            P = a.bs // a.K
            pl = rng.choice(elig, P, replace=False)
            cnts = starts[pl + 1] - starts[pl]
            pick = (rng.random((P, a.K)) * cnts[:, None]).astype(np.int64)
            # sample without replacement inside each player via random keys
            keys = rng.random((P, cnts.max()))
            keys[np.arange(cnts.max())[None] >= cnts[:, None]] = 2.0
            pick = np.argsort(keys, 1)[:, : a.K]
            idx = order[starts[pl][:, None] + pick].reshape(-1)
        elif samp_w is not None:
            idx = rng.choice(tr.n, a.bs, p=samp_w)
        else:
            idx = rng.integers(0, tr.n, a.bs)
        z = model(*tr.batch(idx, dev, a.tokdrop, rng))
        y = torch.from_numpy(owner[idx].astype(np.int64)).to(dev)
        loss, cos = head(z, y)
        if a.episodic > 0:
            Z = z.view(P, a.K, -1)
            nq = int(rng.integers(1, 4))
            proto = F.normalize(Z[:, nq:].mean(1), dim=-1)
            qv = F.normalize(Z[:, :nq].mean(1), dim=-1)
            ep = F.cross_entropy(a.ep_s * qv @ proto.t(), torch.arange(P, device=dev))
            loss = loss + a.episodic * ep
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        rl = loss.item() if step == 1 else 0.98 * rl + 0.02 * loss.item()
        ra = 0.98 * ra + 0.02 * (cos.argmax(1) == y).float().mean().item()
        if step % 200 == 0:
            log(f"step {step} loss {rl:.3f} acc {ra:.3f} {time.time()-t0:.0f}s")
        if step % a.eval_every == 0 or step == a.steps:
            seeds = (0,) if a.gallery == "cv" else (0, 1)
            res = {p: matched_centroid_cv(embed(model, b, dev), o, p, seeds=seeds)["score"] for p, (b, o) in ev.items()}
            mean = float(np.mean(list(res.values())))
            log(f"EVAL step {step} " + " ".join(f"{k} {v:.4f}" for k, v in res.items()) + f" mean {mean:.4f}")
            ck = {"model": model.state_dict(), "args": vars(a), "vocab": vocab, "step": step, "eval": res}
            torch.save(ck, out / "last.pt")
            if mean > best:
                best = mean; torch.save(ck, out / "best.pt")
    log("done", best)


if __name__ == "__main__":
    main()
