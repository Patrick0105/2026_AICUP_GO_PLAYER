"""GoStyleCNN: full-board ResNet over (position, chosen move) decisions -> game embedding, CosFace.

Every sampled own move t of a game becomes one 19x19 input (mover's perspective, board BEFORE move t):
  0 own stones | 1 opp stones | 2 empty | 3-5 own group libs 1/2/3+ | 6-8 opp libs 1/2/3+
  9-12 moves t-1..t-4 | 13 the chosen move t | 14 opponent reply t+1 | 15 own follow-up t+2 | 16 on-board
  + 2 constant planes added on GPU: ply/300 and handicap flag.
ResNet trunk (KataGo-style global-pooling bias in every 3rd block) -> per-decision vector from
[global mean, global max, trunk feature at chosen move / reply / previous opponent move] ->
attention+mean pooling over the game's decisions -> L2 embedding -> CosFace over training players.

Differences from BoW/MSF: whole-board context of each decision, learned (not hashed) shapes, and the
board is NOT symmetry-canonicalised (absolute orientation habits are identity signal, see
goid.analysis.orient).

python -m goid.nn.boardcnn --name c001 --device cuda:0 --steps 20000
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit

from goid.board import N, NN, _group_libs
from goid.data import ROOT
from goid.prep import PROC

from .evalcv import matched_centroid_cv
from .model import CosFace

NPL = 17
NONE = NN  # index of the zero column used when a reference move does not exist / is a pass


# ----------------------------------------------------------------------------- board planes (numba)
@njit(cache=True, nogil=True)
def _play(board, p, me, mark, libmark, stack, stamp):
    opp = 3 - me
    board[p] = me
    x = p % N
    y = p // N
    for k in range(4):
        if k == 0:
            if x == 0:
                continue
            r = p - 1
        elif k == 1:
            if x == N - 1:
                continue
            r = p + 1
        elif k == 2:
            if y == 0:
                continue
            r = p - N
        else:
            if y == N - 1:
                continue
            r = p + N
        if board[r] == opp:
            stamp += 1
            n, libs = _group_libs(board, r, mark, stamp, stack, libmark)
            if libs == 0:
                for j in range(n):
                    board[stack[NN + j]] = 0
    stamp += 1
    n, libs = _group_libs(board, p, mark, stamp, stack, libmark)
    if libs == 0:  # suicide (illegal in data, defensive)
        for j in range(n):
            board[stack[NN + j]] = 0
    return stamp


@njit(cache=True, nogil=True)
def _emit(board, me, mv, t, T, libs_of, mark, libmark, stack, stamp, out):
    for p in range(NN):
        libs_of[p] = -1
    for p in range(NN):
        if board[p] != 0 and libs_of[p] < 0:
            stamp += 1
            n, libs = _group_libs(board, p, mark, stamp, stack, libmark)
            for j in range(n):
                libs_of[stack[NN + j]] = libs
    for p in range(NN):
        b = board[p]
        out[16, p] = 1
        if b == 0:
            out[2, p] = 1
        else:
            lb = libs_of[p]
            if lb > 3:
                lb = 3
            if lb < 1:
                lb = 1
            if b == me:
                out[0, p] = 1
                out[2 + lb, p] = 1
            else:
                out[1, p] = 1
                out[5 + lb, p] = 1
    for d in range(1, 5):
        if t - d >= 0:
            q = mv[t - d]
            if 0 <= q < NN:
                out[8 + d, q] = 1
    q = mv[t]
    if 0 <= q < NN:
        out[13, q] = 1
    if t + 1 < T:
        q = mv[t + 1]
        if 0 <= q < NN:
            out[14, q] = 1
    if t + 2 < T:
        q = mv[t + 2]
        if 0 <= q < NN:
            out[15, q] = 1
    return stamp


@njit(cache=True, nogil=True)
def game_planes(mv, mc, plies, out):
    """plies: ascending int64[K], -1 padding at the end; out: zeroed uint8[K, NPL, NN]. Returns #emitted."""
    board = np.zeros(NN, np.int8)
    mark = np.zeros(NN, np.int64)
    libmark = np.zeros(NN, np.int64)
    stack = np.zeros(2 * NN + 8, np.int64)
    libs_of = np.zeros(NN, np.int64)
    stamp = 0
    T = mv.shape[0]
    K = plies.shape[0]
    j = 0
    for t in range(T):
        while j < K and 0 <= plies[j] < t:
            j += 1
        if j >= K or plies[j] < 0:
            break
        if plies[j] == t:
            stamp = _emit(board, mc[t] + 1, mv, t, T, libs_of, mark, libmark, stack, stamp, out[j])
            j += 1
        p = mv[t]
        if 0 <= p < NN:
            stamp = _play(board, p, mc[t] + 1, mark, libmark, stack, stamp)
    return j


@njit(cache=True, nogil=True)
def batch_planes(mv, mc, off, games, plies, out):
    for b in range(games.shape[0]):
        g = games[b]
        game_planes(mv[off[g]:off[g + 1]], mc[off[g]:off[g + 1]], plies[b], out[b])


@njit(cache=True, nogil=True)
def sample_own(mv, mc, off, pcol, games, K, tmax, seed, train, plies):
    """Pick K own (non-pass) plies per game among the first tmax plies: random (train) or evenly spaced."""
    np.random.seed(seed)
    buf = np.empty(tmax, np.int64)
    for b in range(games.shape[0]):
        g = games[b]
        s = off[g]
        e = min(off[g + 1], s + tmax)
        n = 0
        for t in range(e - s):
            if mc[s + t] == pcol[g] and 0 <= mv[s + t] < NN:
                buf[n] = t
                n += 1
        for i in range(K):
            plies[b, i] = -1
        if train:
            m = min(K, n)
            for i in range(m):
                r = i + np.random.randint(n - i)
                tmp = buf[i]
                buf[i] = buf[r]
                buf[r] = tmp
            sel = np.sort(buf[:m])
            for i in range(m):
                plies[b, i] = sel[i]
        elif n <= K:
            for i in range(n):
                plies[b, i] = buf[i]
        else:
            for i in range(K):
                plies[b, i] = buf[int((i + 0.5) * n / K)]


class Store:
    def __init__(self, name):
        z = np.load(PROC / f"{name}.npz")
        self.mv = z["mv"].astype(np.int16)
        self.mc = z["mc"].astype(np.int8)
        self.off = z["off"].astype(np.int64)
        self.pcol = z["pcol"].astype(np.int8)
        self.hd = z["hd"].astype(np.int64)
        self.owner = z["owner"]
        self.n = len(self.off) - 1

    def make(self, games, K, tmax, seed, train):
        games = np.ascontiguousarray(games, np.int64)
        B = len(games)
        plies = np.empty((B, K), np.int64)
        sample_own(self.mv, self.mc, self.off, self.pcol, games, K, tmax, seed, train, plies)
        planes = np.zeros((B, K, NPL, NN), np.uint8)
        batch_planes(self.mv, self.mc, self.off, games, plies, planes)
        valid = plies >= 0
        base = self.off[games][:, None]
        T = (self.off[games + 1] - self.off[games])[:, None]

        def ref(dt):
            t = plies + dt
            ok = valid & (t >= 0) & (t < T)
            m = self.mv[np.where(ok, base + t, 0)].astype(np.int64)
            return np.where(ok & (m < NN), m, NONE)

        ply = np.where(valid, plies, 0).astype(np.float32)
        hd = np.repeat(np.clip(self.hd[games], 0, 1)[:, None], K, 1).astype(np.float32)
        return {"planes": planes, "valid": valid, "act": ref(0), "resp": ref(1), "last": ref(-1),
                "ply": ply, "hd": hd}


def to_dev(b, dev):
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).pin_memory().to(dev, non_blocking=True)
    return {k: t(v) for k, v in b.items()}


# ----------------------------------------------------------------------------- model
class ResBlock(nn.Module):
    def __init__(self, c, gpool=False):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)
        self.gp = nn.Linear(2 * c, c) if gpool else None

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        if self.gp is not None:
            y = y + self.gp(torch.cat([y.mean((2, 3)), y.amax((2, 3))], 1))[:, :, None, None]
        return F.relu(x + self.b2(self.c2(y)))


class GoStyleCNN(nn.Module):
    def __init__(self, c=128, blocks=8, d=384, emb=256, drop=0.1, coord=False):
        super().__init__()
        # coord: explicit (absolute) coordinate embeddings of chosen move / reply / previous move added to
        # every decision vector (the direct "where" signal BoW/MSF learn from immediately)
        self.coord = nn.ModuleList([nn.Embedding(NN + 1, d) for _ in range(3)]) if coord else None
        self.stem = nn.Sequential(nn.Conv2d(NPL + 2, c, 5, padding=2, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.trunk = nn.Sequential(*[ResBlock(c, gpool=(i % 3 == 2)) for i in range(blocks)])
        self.pos = nn.Sequential(nn.Linear(5 * c, d), nn.GELU(), nn.LayerNorm(d))
        self.att = nn.Linear(d, 1)
        self.out = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, emb))

    def encode(self, planes, ply, hd, act, resp, last):
        """planes (n, NPL, 361) uint8 -> (n, d) per-decision vectors."""
        n = planes.shape[0]
        x = planes.view(n, NPL, N, N).to(torch.bfloat16)
        sc = torch.stack([ply / 300.0, hd], 1).to(torch.bfloat16)[:, :, None, None].expand(n, 2, N, N)
        x = torch.cat([x, sc], 1).contiguous(memory_format=torch.channels_last)
        h = self.trunk(self.stem(x))
        c = h.shape[1]
        hf = torch.cat([h.flatten(2), h.new_zeros(n, c, 1)], 2)
        g = lambda i: hf.gather(2, i.view(n, 1, 1).expand(n, c, 1)).squeeze(2)
        f = torch.cat([h.mean((2, 3)), h.amax((2, 3)), g(act), g(resp), g(last)], 1)
        out = self.pos(f)
        if self.coord is not None:
            out = out + self.coord[0](act) + self.coord[1](resp) + self.coord[2](last)
        return out

    def forward(self, b):
        valid = b["valid"]
        B, K = valid.shape
        v = valid.view(-1)
        sel = lambda k: b[k].reshape(B * K, *b[k].shape[2:])[v]
        e = self.encode(sel("planes"), sel("ply"), sel("hd"), sel("act"), sel("resp"), sel("last"))
        p = e.new_zeros(B * K, e.shape[1])
        p[v] = e
        p = p.view(B, K, -1)
        a = self.att(p).squeeze(-1).float().masked_fill(~valid, -1e4)
        w = torch.softmax(a, 1).to(p.dtype)
        vm = valid.to(p.dtype)
        hw = (w[..., None] * p).sum(1)
        hm = (vm[..., None] * p).sum(1) / vm.sum(1, keepdim=True).clamp(min=1)
        return F.normalize(self.out(torch.cat([hw, hm], -1)).float(), dim=-1)


@torch.no_grad()
def embed(model, st: Store, dev, K=32, tmax=240, bs=128, games=None):
    model.eval()
    games = np.arange(st.n) if games is None else np.asarray(games)
    out = []
    pool = Prefetch(lambda i: st.make(games[i * bs:(i + 1) * bs], K, tmax, 0, False),
                    (len(games) + bs - 1) // bs, workers=3)
    for b in pool:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(to_dev(b, dev)).float().cpu().numpy())
    return np.concatenate(out)


class Prefetch:
    """Ordered background batch production with nogil numba workers."""

    def __init__(self, fn, n, workers=3, depth=6):
        self.fn, self.n = fn, n
        self.q = [queue.Queue(maxsize=depth) for _ in range(workers)]
        self.th = [threading.Thread(target=self._run, args=(w, workers), daemon=True) for w in range(workers)]
        for t in self.th:
            t.start()

    def _run(self, w, W):
        for i in range(w, self.n, W):
            self.q[w].put(self.fn(i))

    def __iter__(self):
        for i in range(self.n):
            yield self.q[i % len(self.q)].get()


# ----------------------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=192, help="games per step")
    ap.add_argument("--K", type=int, default=12, help="decisions sampled per game")
    ap.add_argument("--tmax", type=int, default=240)
    ap.add_argument("--Keval", type=int, default=32)
    ap.add_argument("--c", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--emb", type=int, default=256)
    ap.add_argument("--coord", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--s", type=float, default=30.0)
    ap.add_argument("--m", type=float, default=0.25)
    ap.add_argument("--m_warm", type=float, default=0.15)
    ap.add_argument("--eval_every", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--init", default="", help="policy-pretrained checkpoint (goid.nn.policy): copy stem+trunk")
    ap.add_argument("--trunk_lr", type=float, default=1.0, help="LR multiplier for the pretrained stem+trunk")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.backends.cudnn.benchmark = True
    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    logf = open(out / "log.txt", "a")

    def log(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    tr = Store("train")
    ev = {p: Store(f"cand_{p}") for p in ("pub2", "pub")}
    ncls = int(tr.owner.max()) + 1
    dev = torch.device(a.device)
    model = GoStyleCNN(a.c, a.blocks, a.d, a.emb, coord=bool(a.coord)).to(dev).to(memory_format=torch.channels_last)
    if a.init:
        sd = torch.load(a.init, map_location="cpu", weights_only=False)["model"]
        sd = {k: v for k, v in sd.items() if k.startswith(("stem.", "trunk."))}
        missing = model.load_state_dict(sd, strict=False)
        log(f"init from {a.init}: loaded {len(sd)} tensors; unexpected={len(missing.unexpected_keys)}")
    head = CosFace(a.emb, ncls, a.s, 0.0).to(dev)
    params = list(model.parameters()) + list(head.parameters())
    pre = {id(p) for n_, p in model.named_parameters() if a.init and n_.startswith(("stem.", "trunk."))}
    groups = []
    for is_pre in (True, False):
        for dec in (True, False):
            ps = [p for p in params if (id(p) in pre) == is_pre and (p.ndim >= 2) == dec]
            if ps:
                groups.append({"params": ps, "weight_decay": a.wd if dec else 0,
                               "lr": a.lr * (a.trunk_lr if is_pre else 1.0)})
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    step0, best = 0, -1.0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step0, best = ck["step"], ck.get("best", -1.0)
        rng = np.random.default_rng(a.seed + step0)
    log(f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M classes={ncls} start={step0}")
    gidx = rng.integers(0, tr.n, (a.steps - step0, a.bs))
    seeds = rng.integers(0, 2**31 - 1, a.steps - step0)
    feed = Prefetch(lambda i: (tr.make(gidx[i], a.K, a.tmax, int(seeds[i]), True), gidx[i]),
                    a.steps - step0, workers=a.workers)
    t0 = time.time()
    rl = ra = 0.0
    for i, (b, gi) in enumerate(feed):
        step = step0 + i + 1
        model.train()
        head.m = a.m * min(1.0, step / max(1, a.m_warm * a.steps))
        y = torch.from_numpy(tr.owner[gi].astype(np.int64)).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(to_dev(b, dev))
        loss, cos = head(z.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        rl = loss.item() if i == 0 else 0.98 * rl + 0.02 * loss.item()
        ra = 0.98 * ra + 0.02 * (cos.argmax(1) == y).float().mean().item()
        if step % 100 == 0:
            log(f"step {step} loss {rl:.3f} acc {ra:.3f} m {head.m:.3f} lr {sched.get_last_lr()[0]:.2e} "
                f"{time.time()-t0:.0f}s")
        if step % a.eval_every == 0 or step == a.steps:
            res = {p: matched_centroid_cv(embed(model, st, dev, a.Keval, a.tmax), st.owner, p)["score"]
                   for p, st in ev.items()}
            mean = float(np.mean(list(res.values())))
            log(f"EVAL step {step} pub {res['pub']:.4f} pub2 {res['pub2']:.4f} mean {mean:.4f}")
            ck = {"model": model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(),
                  "sched": sched.state_dict(), "args": vars(a), "step": step, "eval": res,
                  "best": max(best, mean)}
            torch.save(ck, out / "last.pt")
            if mean > best:
                best = mean
                torch.save({k: ck[k] for k in ("model", "args", "step", "eval")}, out / "best.pt")
    log("done", best)


if __name__ == "__main__":
    main()
