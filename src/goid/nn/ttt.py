"""Test-time training (transductive adaptation) on a candidate pool.

The candidate pool's reference games ARE labelled (player_id per game), so the embedding network can be
fine-tuned to separate exactly these players: new CosFace head over the pool's players, initialised from the
players' mean embeddings ("imprinting"), small backbone LR, few steps.

Pool-CV protocol (no leakage): every held-out pseudo-query game of goid.poolcv.make_split(seed) is excluded from
fine-tuning; then all games are re-embedded and scored with the usual size-matched centroid CV (same seed).
Real use: fine-tune on all candidate games of the pool, embed candidates + queries.

python -m goid.nn.ttt --ckpt runs/m003_msf4x256_nosym/best.pt --sets pub2 --steps 50 100 200 400
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import torch
import torch.nn.functional as F

from goid.nn.evalcv import matched_centroid_cv
from goid.nn.model import CosFace
from goid.nn.msf import MSF, MSFStore, embed
from goid.poolcv import make_split


def load_msf(ckpt, dev):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    m = MSF(ck["npat"], ck["ndia"], a["d"], a["layers"], a["heads"], max(a["L"], a.get("maxply", 0)), a["emb"], a["drop"], a.get("patch", 0)).to(dev)
    m.load_state_dict(ck["model"])
    return m, a


def finetune(model, a, st: MSFStore, train_idx, labels, ncls, dev, steps, lr=1e-4, head_lr=1e-3, bs=128, s=30.0,
             m=0.2, seed=0, ckpts=(), on_ckpt=None, freeze_emb=False, out=None, lp_steps=0, lp_lr=1e-2, pre=False,
             tcrop=0):
    """Fine-tune `model` in place on games train_idx with labels; calls on_ckpt(step) at each step in ckpts.
    out: optional dict that receives the trained (L2-normalised) CosFace head as out["W"] (ncls, emb).
    lp_steps > 0: LP-FT (Kumar et al., ICLR 2022) - first fit the head alone on the frozen embeddings (the
    goid.proto probe), then fine-tune backbone + head, so the early backbone updates follow a fitted head.
    pre: adapt with the pool head on the pre-projection representation (MSF.forward(pre=True)) instead of the
    CosFace embedding - the projection MLP is then left untouched by the pool loss.
    tcrop > 0: adapt on random windows of tcrop moves (absolute ply kept via p0) - augmentation for the 10-game pools;
    the embeddings are still taken on the full game."""
    rng = np.random.default_rng(seed)
    with torch.no_grad():  # imprint head from current class means
        E = embed(model, st, a["L"], dev, tta=1, crops=a.get("crops"), pre=pre)[train_idx]
        W = np.zeros((ncls, E.shape[1]), np.float32)
        np.add.at(W, labels, E)
    head = CosFace(E.shape[1], ncls, s, m).to(dev)
    head.W.data = torch.from_numpy(W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9)).to(dev)
    if lp_steps:
        from goid.proto import probe
        Wp = probe(E, np.arange(len(E)), labels, ncls, lp_steps, lp_lr, s, m, seed=seed)
        head.W.data = torch.from_numpy(Wp).to(dev)
    bb = [p for n, p in model.named_parameters() if not (freeze_emb and n.split(".")[0] in ("pat", "dia", "coord"))]
    opt = torch.optim.AdamW([{"params": bb, "lr": lr, "weight_decay": 0.01},
                             {"params": head.parameters(), "lr": head_lr, "weight_decay": 0.0}])
    labels_t = labels.astype(np.int64)
    for step in range(1, max(steps) + 1):
        model.train()
        j = rng.integers(0, len(train_idx), bs)
        idx = train_idx[j]
        sym = np.zeros(bs, np.int64) if a.get("nosym", 0) else rng.integers(0, 8, bs)
        start, Lb = None, a["L"]
        if tcrop:
            Lb = tcrop
            start = st.starts(idx, tcrop, rng.random(bs))
        elif a.get("crop", 0) > 0:
            start = np.where(rng.random(bs) < a["crop"], st.starts(idx, a["L"], rng.random(bs)), 0)
        batch = st.batch(idx, Lb, sym, dev, start)
        y = torch.from_numpy(labels_t[j]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(*batch, pre=pre)
        loss, _ = head(z.float(), y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step in steps and on_ckpt:
            on_ckpt(step, loss.item())
    if out is not None:
        out["W"] = F.normalize(head.W.detach().float(), dim=1).cpu().numpy()
    return model


def finetune_bow(model, bow, train_idx, labels, ncls, dev, steps, lr=5e-5, head_lr=1e-3, bs=256, s=30.0, m=0.2, seed=0,
                 mlp_only=False):
    """Same recipe for BowNet models (goid.bow.train). mlp_only: freeze the token tables (bag/tokscore)."""
    from goid.bow.train import embed as bembed
    rng = np.random.default_rng(seed)
    E = bembed(model, bow, dev)[train_idx]
    W = np.zeros((ncls, E.shape[1]), np.float32); np.add.at(W, labels, E)
    head = CosFace(E.shape[1], ncls, s, m).to(dev)
    head.W.data = torch.from_numpy(W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9)).to(dev)
    params = list(model.mlp.parameters()) if mlp_only else list(model.parameters())
    if mlp_only:
        for n_, p_ in model.named_parameters():
            p_.requires_grad_(n_.startswith("mlp."))
    opt = torch.optim.AdamW([{"params": params, "lr": lr, "weight_decay": 0.01},
                             {"params": head.parameters(), "lr": head_lr, "weight_decay": 0.0}])
    labels_t = labels.astype(np.int64)
    for step in range(1, steps + 1):
        model.train()
        j = rng.integers(0, len(train_idx), bs)
        z = model(*bow.batch(train_idx[j], dev))
        loss, _ = head(z.float(), torch.from_numpy(labels_t[j]).to(dev))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    return model


def pool_labels(owner, p, cv_seed=None):
    """Indices of candidate games usable for adaptation (CV: excluding every held-out pseudo-query game) + labels."""
    pids = np.unique(owner); index = {q: i for i, q in enumerate(pids)}
    held = np.zeros(len(owner), bool)
    if cv_seed is not None:
        for _, h in make_split(owner, p, cv_seed)[2]:
            held[h] = True
    tr = np.flatnonzero(~held)
    return tr, np.array([index[o] for o in owner[tr]]), len(pids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sets", nargs="+", default=["pub2", "priv2"])
    ap.add_argument("--steps", type=int, nargs="+", default=[50, 100, 200, 400])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--m", type=float, default=0.2)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--freeze_emb", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    a0 = ap.parse_args()
    dev = torch.device(a0.device)
    base, a = load_msf(a0.ckpt, dev)
    for p in a0.sets:
        st = MSFStore(f"cand_{p}", a.get("patch", 0))
        owner = st.owner
        for seed in a0.seeds:
            pids, games_of, qs = make_split(owner, p, seed)
            held = np.zeros(len(owner), bool)
            for _, h in qs:
                held[h] = True
            tr = np.flatnonzero(~held)
            pid_index = {q: i for i, q in enumerate(pids)}
            labels = np.array([pid_index[o] for o in owner[tr]])
            G0 = embed(base, st, a["L"], dev, tta=1 if a.get("nosym", 0) else 8)
            r0 = matched_centroid_cv(G0, owner, p, seeds=(seed,))["score"]
            print(f"{p} seed{seed} base {r0:.4f}", flush=True)
            model = copy.deepcopy(base)

            def report(step, loss):
                G = embed(model, st, a["L"], dev, tta=1 if a.get("nosym", 0) else 8)
                r = matched_centroid_cv(G, owner, p, seeds=(seed,))["score"]
                print(f"{p} seed{seed} step {step} loss {loss:.3f} cv {r:.4f} ({r - r0:+.4f})", flush=True)

            finetune(model, a, st, tr, labels, len(pids), dev, a0.steps, a0.lr, a0.head_lr, a0.bs, m=a0.m,
                     seed=seed, on_ckpt=report, freeze_emb=bool(a0.freeze_emb))
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
