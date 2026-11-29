"""Opponent-side embeddings: tokenise each test game from the OPPONENT's perspective (token set 3),
embed with a BoW model, and test opponent-profile matching in size-matched pool CV."""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool

import numpy as np
import torch

import goid.bow.tokens as T
from goid.bow.train import Bow, BowNet, embed
from goid.nn.evalcv import matched_centroid_cv
from goid.poolcv import topk_score
from goid.prep import PROC
from goid.rerank import zrow


def _init(vocab, tokset=3):
    T._VOCAB = vocab
    T.TOKSET = tokset


def _ids(g):
    mv, mc, pcol, hd = g
    return np.array([T._VOCAB.get(t, 0) for t in T._game_tokens((mv, mc, 1 - pcol, hd))], np.int32)


def opp_bow(name, vocab, tokset=3, cache_tag=None):
    """Opponent-perspective token ids for packed games `name`; cached to data/proc/<cache_tag>_<name>.npz."""
    if cache_tag:
        fp = PROC / f"{cache_tag}_{name}.npz"
        if fp.exists():
            zz = np.load(fp)
            return Bow(None, ids=zz["ids"], off=zz["off"])
    z = np.load(PROC / f"{name}.npz")
    off, mv, mc, pc, hd = z["off"], z["mv"], z["mc"], z["pcol"], z["hd"]
    games = [(mv[off[i]:off[i + 1]], mc[off[i]:off[i + 1]], pc[i], hd[i]) for i in range(len(off) - 1)]
    with Pool(6, initializer=_init, initargs=(vocab, tokset)) as p:
        ids = p.map(_ids, games, chunksize=500)
    o = np.zeros(len(ids) + 1, np.int64); o[1:] = np.cumsum([len(x) for x in ids])
    ids = np.concatenate(ids)
    if cache_tag:
        np.savez(PROC / f"{cache_tag}_{name}.npz", ids=ids, off=o)
    return Bow(None, ids=ids, off=o)


def main(ckpt="runs/b005_tok3_attn/best.pt", device="cuda:1"):
    vocab = json.loads((PROC / "bow3_vocab.json").read_text())
    ck = torch.load(ckpt, map_location="cpu", weights_only=False); a = ck["args"]
    m = BowNet(ck["vocab"], a["d"], a["emb"], a["hidden"], pool=a.get("pool", "mean")).to(device)
    m.load_state_dict(ck["model"])
    for p in ("pub2", "pub"):
        own = np.load(PROC / f"cand_{p}.npz")["owner"]
        Go = embed(m, Bow(f"cand_{p}", "bow3"), device)
        Gx = embed(m, opp_bow(f"cand_{p}", vocab), device)
        S1, t = matched_centroid_cv(Go, own, p, seeds=(0,), return_S=True)
        S2, _ = matched_centroid_cv(Gx, own, p, seeds=(0,), return_S=True)
        line = [f"{p}: own={topk_score(S1, t)['score']:.4f} opp-side={topk_score(S2, t)['score']:.4f}"]
        for w in (0.1, 0.2, 0.4):
            line.append(f"own+{w}*opp={topk_score(zrow(S1) + w * zrow(S2), t)['score']:.4f}")
        print(" ".join(line), flush=True)


if __name__ == "__main__":
    main()
