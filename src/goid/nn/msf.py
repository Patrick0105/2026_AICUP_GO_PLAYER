"""MoveSeqFormer: Transformer over the move sequence where every ply token carries simulator features
(3x3 / radius-2 shape classes, liberties, captures, atari, escape, contact distances, density) in
addition to position, ply, side and colour. CosFace with margin warm-up.

python -m goid.nn.msf --name m001 --device cuda:0 --steps 10000
"""
from __future__ import annotations

import argparse
import os
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from goid.data import ROOT
from goid.prep import PROC

from .data import SYM
from .evalcv import matched_centroid_cv
from .model import PAD, Block, CosFace

CAT = {"lib": 5, "cap": 4, "atr": 3, "esc": 2, "no": 6, "np": 6, "dn": 7, "dp": 7}


class MSFStore:
    def __init__(self, name, patch=False):
        self.patch = bool(patch)
        z = np.load(PROC / f"{name}.npz")
        self.mv = z["mv"].astype(np.int64); self.mc = z["mc"]; self.off = z["off"]
        self.hd = z["hd"].astype(np.int64); self.pcol = z["pcol"]; self.owner = z["owner"]
        f = np.load(PROC / f"mf_{name}.npz")
        self.f = {k: f[k] for k in f.files}
        self.n = len(self.off) - 1
        self.lens = np.diff(self.off)
        self.rank = z["game_rank"].astype(np.int64) if "game_rank" in z.files else None

    def extend(self, other: "MSFStore"):
        """Append another store's games as NEW classes (owner ids shifted past ours); rank unknown (-1)."""
        base = int(self.owner.max()) + 1
        self.mv = np.concatenate([self.mv, other.mv]); self.mc = np.concatenate([self.mc, other.mc])
        self.off = np.concatenate([self.off[:-1], other.off + self.off[-1]])
        self.hd = np.concatenate([self.hd, other.hd]); self.pcol = np.concatenate([self.pcol, other.pcol])
        self.owner = np.concatenate([self.owner, other.owner.astype(self.owner.dtype) + base])
        for k in list(self.f):  # key by key so only one old+new copy is alive (14 GiB RAM boxes)
            self.f[k] = np.concatenate([self.f[k], other.f[k]])
        if self.rank is not None:
            self.rank = np.concatenate([self.rank, np.full(other.n, -1, np.int64)])
        self.n = len(self.off) - 1
        self.lens = np.diff(self.off)
        return self

    def starts(self, idx, L, frac):
        """Window start so that the crop ends `frac` of the way through the overflow (0 = opening, 1 = game end)."""
        over = np.maximum(self.lens[np.asarray(idx)] - L, 0)
        return np.round(np.asarray(frac) * over).astype(np.int64)

    def batch(self, idx, L, sym, device, start=None):
        idx = np.asarray(idx)
        s0 = np.zeros(len(idx), np.int64) if start is None else np.asarray(start, np.int64)
        st = self.off[idx] + s0; n = np.minimum(self.lens[idx] - s0, L)
        ar = np.arange(L)[None]
        valid = ar < n[:, None]
        pos = np.where(valid, st[:, None] + ar, 0)
        coord = np.where(valid, self.mv[pos], PAD)
        k = np.broadcast_to(np.asarray(sym), idx.shape)
        coord = SYM[k[:, None], coord]
        mc = self.mc[pos]
        side = np.where(valid, mc == self.pcol[idx][:, None], 0)
        colr = np.where(valid, mc, 0)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a).astype(np.int64)).to(device, non_blocking=True)
        feats = {k2: t(np.where(valid, self.f[k2][pos], 0)) for k2 in ["pat", "dia"] + list(CAT)}
        if self.patch:
            from .patch import PC, W, batch_patches
            P = np.zeros((len(idx), L, PC, W, W), np.uint8)
            batch_patches(self.mv, self.mc, self.off, idx.astype(np.int64), s0, L, P)
            feats["patch"] = torch.from_numpy(P).to(device, non_blocking=True)
        padm = torch.from_numpy(np.ascontiguousarray(~valid)).to(device, non_blocking=True)  # bool mask
        out = (t(coord), t(side), t(colr), t(np.clip(self.hd[idx], 0, 3)), padm, feats)
        return out if start is None else out + (t(s0),)


class PatchEnc(nn.Module):
    """Small CNN over the 9x9 local window of every move (goid.nn.patch) -> d-dim token embedding."""
    def __init__(self, d, w=64, cin=11):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.out = nn.Linear(2 * w, d)

    def forward(self, P):
        B, L = P.shape[:2]
        h = self.net(P.reshape(B * L, *P.shape[2:]).to(torch.bfloat16 if torch.is_autocast_enabled() else torch.float32))
        c = h.shape[-1] // 2
        h = torch.cat([h.mean((2, 3)), h[:, :, c, c]], 1)
        return self.out(h).view(B, L, -1)


class MSF(nn.Module):
    def __init__(self, npat, ndia, d=256, layers=4, heads=8, maxlen=192, emb=256, drop=0.1, patch=0):
        super().__init__()
        self.penc = PatchEnc(d, patch) if patch else None
        self.coord = nn.Embedding(PAD + 1, d, padding_idx=PAD)
        self.ply = nn.Embedding(maxlen + 1, d)
        self.side = nn.Embedding(2, d)
        self.colr = nn.Embedding(2, d)
        self.hd = nn.Embedding(4, d)
        self.pat = nn.Embedding(npat + 1, d)
        self.dia = nn.Embedding(ndia + 1, d)
        self.cat = nn.ModuleDict({k: nn.Embedding(v, d) for k, v in CAT.items()})
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([Block(d, heads, 4 * d, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, emb))
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, coord, side, colr, hd, pad, feats, p0=None, pre=False):
        """pre=True: return the L2-normalised pre-projection representation [CLS, own-move mean] (2d) instead of the
        CosFace embedding (SimCLR-style 'before the projection head' features probe better on new identities)."""
        B, L = coord.shape
        ar = torch.arange(1, L + 1, device=coord.device)[None]
        ply = ar if p0 is None else (p0[:, None] + ar).clamp(max=self.ply.num_embeddings - 1)
        x = (self.coord(coord) + self.ply(ply) + self.side(side)
             + self.colr(colr) + self.pat(feats["pat"]) + self.dia(feats["dia"]))
        for k, e in self.cat.items():
            x = x + e(feats[k])
        if self.penc is not None:
            x = x + self.penc(feats["patch"]).to(x.dtype)
        x = torch.cat([self.cls.expand(B, -1, -1) + self.hd(hd)[:, None], x], 1)
        keep = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=x.device), ~pad], 1)
        mask = keep[:, None, None, :]
        for b in self.blocks:
            x = b(x, mask)
        x = self.norm(x)
        tw = torch.cat([torch.zeros(B, 1, device=x.device), ((side == 1) & ~pad).float()], 1)
        mean_t = (x * tw[..., None]).sum(1) / tw.sum(1, keepdim=True).clamp(min=1)
        if pre:
            return F.normalize(torch.cat([x[:, 0], mean_t], -1).float(), dim=-1)
        return F.normalize(self.head(torch.cat([x[:, 0], mean_t], -1)), dim=-1)


def grow_depth(sd: dict, layers: int) -> int:
    """Depth growth in place (progressive stacking, function preserving): blocks n_old..layers-1 are copies of the
    top trained blocks with their residual output projections (attention o, MLP ff.2) zeroed -> identity at init.
    Returns the checkpoint's original depth."""
    n_old = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    for j in range(n_old, layers):
        src = (j - (layers - n_old)) % n_old  # 4->6: blocks 4,5 <- 2,3; 4->8: 4..7 <- 0..3
        for k in [k for k in sd if k.startswith(f"blocks.{src}.")]:
            sub = k.split(".", 2)[2]
            sd[f"blocks.{j}.{sub}"] = (torch.zeros_like(sd[k]) if sub in ("o.weight", "o.bias", "ff.2.weight", "ff.2.bias")
                                       else sd[k].clone())
    return n_old


@torch.no_grad()
def embed(model, st: MSFStore, L, device, bs=512, tta=8, crops=None, mcd=0, pre=False, sep=False):
    """mcd > 0: MC-dropout TTA, max(tta, mcd) stochastic passes with dropout on (no BatchNorm in MSF -> safe).
    pre: pre-projection features (MSF.forward(pre=True)).
    sep: also return every pass separately -> (usual output, (n, passes, d) float16).
    GOID_EMBED_BS overrides the batch size on a crowded GPU (results only depend on it through the MC-dropout noise)."""
    bs = int(os.environ.get("GOID_EMBED_BS", bs))
    model.eval()
    if mcd:
        model.train(); torch.manual_seed(1234)
    out, outs = [], []
    for s in range(0, st.n, bs):
        b = np.arange(s, min(s + bs, st.n))
        acc, zs = None, []
        for k0 in range(max(tta, mcd) if mcd else tta):
            k = k0 % tta
            for fr in (crops or [None]):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = model(*st.batch(b, L, k, device, None if fr is None else st.starts(b, L, fr)), pre=pre).float()
                acc = z if acc is None else acc + z
                if sep:
                    zs.append(z)
        out.append(F.normalize(acc, dim=-1).cpu().numpy())
        if sep:
            outs.append(torch.stack(zs, 1).half().cpu().numpy())
    model.eval()
    return (np.concatenate(out), np.concatenate(outs)) if sep else np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--bs", type=int, default=384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--L", type=int, default=192)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--emb", type=int, default=256)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--s", type=float, default=30.0)
    ap.add_argument("--m", type=float, default=0.25)
    ap.add_argument("--m_warm", type=float, default=0.2, help="fraction of steps to ramp margin 0->m")
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nosym", type=int, default=0, help="1 = keep raw board orientation (no symmetry aug / TTA)")
    ap.add_argument("--accum", type=int, default=1, help="split each batch into N micro-batches (same maths, less GPU memory)")
    ap.add_argument("--maxply", type=int, default=0, help="ply-embedding size (default L); >L allows cropped windows")
    ap.add_argument("--crop", type=float, default=0.0, help="prob. of a random window start (whole game seen in training)")
    ap.add_argument("--crops", type=float, nargs="+", default=None, help="eval multi-crop fractions, e.g. 0 1")
    ap.add_argument("--rank_w", type=float, default=0.0, help="aux CE weight for the 10-level game rank head")
    ap.add_argument("--extra", nargs="+", default=[], help="extra labelled stores as new classes, e.g. cand_pub cand_priv")
    ap.add_argument("--patch", type=int, default=0, help="width of the local 9x9 patch CNN (0 = off)")
    ap.add_argument("--balance", type=float, default=0.0,
                    help="game sampling weight n_player^-b (0 = uniform over games, 1 = uniform over players)")
    ap.add_argument("--evsets", nargs="+", default=["pub", "pub2"], help="pool-CV sets for eval/checkpoint selection")
    ap.add_argument("--extra_w", type=float, default=1.0, help="sampling weight of extra-store games relative to train games")
    ap.add_argument("--packed", default="", help="train from data/packed/<name> (goid.nn.packed; extras pre-merged, mmap, low RAM)")
    ap.add_argument("--gpu_frac", type=float, default=0.0, help="cap this process's share of GPU memory (shared GPUs)")
    ap.add_argument("--ckpt_every", type=int, default=1000, help="write runs/<name>/resume.pt every N steps")
    ap.add_argument("--resume", type=int, default=0, help="1 = continue from runs/<name>/resume.pt if present")
    ap.add_argument("--init", default="", help="warm restart: start from this checkpoint's model (+ CosFace head if it has a "
                                               "matching one, e.g. a resume.pt); use --m_warm 0 to keep the full margin")
    ap.add_argument("--swa_start", type=int, default=0, help="> 0: equal-weight average of the model weights from this step "
                                                             "(every --swa_every steps), evaluated at each eval, saved to swa.pt")
    ap.add_argument("--swa_every", type=int, default=10)
    ap.add_argument("--eval_bs", type=int, default=512, help="embedding batch size at eval (smaller on a shared GPU)")
    ap.add_argument("--init_head_prefix", type=int, default=0, help="1 = if the init head has MORE classes, keep its first "
                                                                    "rows (new store's classes are a prefix, e.g. drop OGS); "
                                                                    "k > 1 = copy only the first k rows (classes shared by both stores)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    out = ROOT / "runs" / a.name; out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    logf = open(out / "log.txt", "a")

    def log(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); logf.write(s + "\n"); logf.flush()

    if a.packed:
        from .packed import PackedStore
        assert not a.extra and a.crop == 0, "--packed stores already contain the extras and only ply-0 windows"
        tr = PackedStore(a.packed, a.patch)
        n_train, npat = tr.n_train, tr.npat
    else:
        tr = MSFStore("train", a.patch)
        n_train = tr.n
        for x in a.extra:
            tr.extend(MSFStore(x))
        npat = int(tr.f["pat"].max())
    ev = {p: MSFStore(f"cand_{p}", a.patch) for p in a.evsets}
    ndia = json.loads((PROC / "mf_dia_vocab.json").read_text())["n"]
    ncls = int(tr.owner.max()) + 1
    dev = torch.device(a.device)
    if a.gpu_frac > 0:
        torch.cuda.set_per_process_memory_fraction(a.gpu_frac, dev)
    model = MSF(npat, ndia, a.d, a.layers, a.heads, max(a.L, a.maxply), a.emb, a.drop, a.patch).to(dev)
    head = CosFace(a.emb, ncls, a.s, 0.0).to(dev)
    rhead = nn.Linear(a.emb, 10).to(dev) if a.rank_w > 0 else None
    params = list(model.parameters()) + list(head.parameters()) + (list(rhead.parameters()) if rhead else [])
    opt = torch.optim.AdamW([{"params": [p for p in params if p.ndim >= 2], "weight_decay": a.wd},
                             {"params": [p for p in params if p.ndim < 2], "weight_decay": 0}], lr=a.lr, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    log(f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M npat={npat} ndia={ndia} classes={ncls}")
    cdf = None
    if a.balance > 0 or a.extra_w != 1.0:
        w = np.bincount(tr.owner)[tr.owner].astype(np.float64) ** (-a.balance)
        w[n_train:] *= a.extra_w
        cdf = np.cumsum(w) / w.sum()
    t0 = time.time(); best = -1; rl = ra = 0.0; first = 1
    rp = out / "resume.pt"
    if a.init and not (a.resume and rp.exists()):
        ck0 = torch.load(a.init, map_location="cpu", weights_only=False)
        sd = dict(ck0["model"]); pw = sd.get("ply.weight")
        if pw is not None and pw.shape[0] != model.ply.weight.shape[0]:  # longer context (e.g. L192 -> L320)
            new = model.ply.weight.detach().clone(); k = min(pw.shape[0], new.shape[0])
            new[:k] = pw[:k]; new[k:] = pw[k - 1]  # unseen late plies start as the last trained ply
            sd["ply.weight"] = new
            log(f"init: ply embedding {pw.shape[0]} -> {new.shape[0]} rows (extra rows = last trained ply)")
        n_old = grow_depth(sd, a.layers)
        if n_old < a.layers:
            log(f"init: depth {n_old} -> {a.layers} blocks (copies of the top blocks, zero residual outputs)")
        model.load_state_dict(sd)
        hw = ck0.get("head", {}).get("W") if isinstance(ck0.get("head"), dict) else None
        hstate = "fresh"
        if hw is not None and a.init_head_prefix > 1 and hw.shape[1] == head.W.shape[1]:
            # the first k classes are the same in both stores (train + v1 pools); the rest of the head stays fresh
            k = a.init_head_prefix; head.W.data[:k].copy_(hw[:k]); hstate = f"shared prefix {k}/{head.W.shape[0]} rows"
        elif hw is not None and hw.shape == head.W.shape:
            head.load_state_dict(ck0["head"]); hstate = "loaded"
        elif hw is not None and a.init_head_prefix and hw.shape[0] > head.W.shape[0] and hw.shape[1] == head.W.shape[1]:
            # the new store's classes are a prefix of the old one's (e.g. train+v1 pools of train+v1 pools+OGS)
            head.W.data.copy_(hw[: head.W.shape[0]]); hstate = f"prefix {head.W.shape[0]}/{hw.shape[0]} rows"
        log(f"init from {a.init} (head {hstate})")
    if a.resume and rp.exists():
        r = torch.load(rp, map_location="cpu", weights_only=False)
        model.load_state_dict(r["model"]); head.load_state_dict(r["head"]); opt.load_state_dict(r["opt"])
        sched.load_state_dict(r["sched"]); rng.bit_generator.state = r["rng"]; torch.set_rng_state(r["trng"])
        if rhead is not None and r.get("rhead") is not None:
            rhead.load_state_dict(r["rhead"])
        best, first = r["best"], r["step"] + 1
        log(f"resumed from step {r['step']} (best {best:.4f})")
    swa, swa_n, swa_best = None, 0, -1.0
    for step in range(first, a.steps + 1):
        model.train()
        head.m = a.m * min(1.0, step / max(1, a.m_warm * a.steps))
        idx_all = rng.integers(0, tr.n, a.bs) if cdf is None else np.minimum(np.searchsorted(cdf, rng.random(a.bs)), tr.n - 1)
        sym_all = np.zeros(a.bs, np.int64) if a.nosym else rng.integers(0, 8, a.bs)
        opt.zero_grad(set_to_none=True)
        for idx, sym in zip(np.array_split(idx_all, a.accum), np.array_split(sym_all, a.accum)):
            start = None
            if a.crop > 0:
                start = np.where(rng.random(len(idx)) < a.crop, tr.starts(idx, a.L, rng.random(len(idx))), 0)
            batch = tr.batch(idx, a.L, sym, dev, start)
            y = torch.from_numpy(tr.owner[idx].astype(np.int64)).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(*batch)
            loss, cos = head(z.float(), y)
            if rhead is not None:
                yr = torch.from_numpy(tr.rank[idx]).to(dev)
                loss = loss + a.rank_w * F.cross_entropy(rhead(z.float()), yr, ignore_index=-1)
            (loss * (len(idx) / a.bs)).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        if a.swa_start and step >= a.swa_start and (step - a.swa_start) % a.swa_every == 0:
            with torch.no_grad():
                swa_n += 1
                if swa is None:
                    swa = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items():
                        if v.dtype.is_floating_point:
                            swa[k] += (v - swa[k]) / swa_n
                        else:
                            swa[k] = v.clone()
        rl = loss.item() if step == first else 0.98 * rl + 0.02 * loss.item()
        ra = 0.98 * ra + 0.02 * (cos.argmax(1) == y).float().mean().item()
        if step % 200 == 0:
            log(f"step {step} loss {rl:.3f} acc {ra:.3f} m {head.m:.3f} lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s"
                f" mem {torch.cuda.max_memory_reserved(dev)/2**30:.2f}G")
        if a.ckpt_every and step % a.ckpt_every == 0 and step % a.eval_every != 0 and step != a.steps:
            torch.save({"model": model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "rng": rng.bit_generator.state, "trng": torch.get_rng_state(),
                        "rhead": rhead.state_dict() if rhead is not None else None, "step": step, "best": best},
                       rp.with_suffix(".tmp")); rp.with_suffix(".tmp").replace(rp)
        if step % a.eval_every == 0 or step == a.steps:
            tta = 1 if a.nosym else (2 if step < a.steps else 8)
            res = {p: matched_centroid_cv(embed(model, st, a.L, dev, bs=a.eval_bs, tta=tta, crops=a.crops), st.owner, p)["score"]
                   for p, st in ev.items()}
            mean = float(np.mean(list(res.values())))
            log(f"EVAL step {step} " + " ".join(f"{k} {v:.4f}" for k, v in res.items()) + f" mean {mean:.4f}")
            ck = {"model": model.state_dict(), "args": vars(a), "npat": npat, "ndia": ndia, "step": step, "eval": res}
            torch.save(ck, out / "last.pt")
            if mean > best:
                best = mean; torch.save(ck, out / "best.pt")
            if swa is not None:
                cur = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(swa)
                rs = {p: matched_centroid_cv(embed(model, st, a.L, dev, bs=a.eval_bs, tta=tta, crops=a.crops), st.owner, p)["score"]
                      for p, st in ev.items()}
                ms = float(np.mean(list(rs.values())))
                log(f"EVAL-SWA step {step} ({swa_n} snapshots) " + " ".join(f"{k} {v:.4f}" for k, v in rs.items()) + f" mean {ms:.4f}")
                if ms > swa_best:
                    swa_best = ms
                    torch.save({"model": {k: v.cpu() for k, v in swa.items()}, "args": vars(a), "npat": npat, "ndia": ndia,
                                "step": step, "eval": rs}, out / "swa.pt")
                model.load_state_dict(cur)
            if a.ckpt_every:  # resume point after the eval (best is up to date)
                torch.save({"model": model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "rng": rng.bit_generator.state, "trng": torch.get_rng_state(),
                            "rhead": rhead.state_dict() if rhead is not None else None, "step": step, "best": best},
                           rp.with_suffix(".tmp")); rp.with_suffix(".tmp").replace(rp)
    log("done", best)


if __name__ == "__main__":
    main()
