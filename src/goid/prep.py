"""Parse all SGFs once into compact numpy arrays (data/proc/*.npz).

Per game: flat move arrays (coord 0..360, 361 = pass; mover colour 0=B/1=W) with offsets,
plus target-player colour, handicap, owner id. Shared by every model.
python -m goid.prep
"""
from __future__ import annotations

import re
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .analysis.overlap import RANKS, TRAIN
from .data import ROOT, SETS, load_candidates, load_queries

PROC = ROOT / "data" / "proc"
_MOVE_RE = re.compile(r";([BW])\[([a-s]{0,2})\]")
_HD_RE = re.compile(r"HD\[(\d+)\]")
PASS = 361


def parse_one(sgf: str):
    hd = _HD_RE.search(sgf)
    mv, mc = [], []
    for c, xy in _MOVE_RE.findall(sgf):
        mc.append(0 if c == "B" else 1)
        if len(xy) == 2 and xy != "tt":
            mv.append((ord(xy[1]) - 97) * 19 + (ord(xy[0]) - 97))  # row-major: y*19+x
        else:
            mv.append(PASS)
    return int(hd.group(1)) if hd else 0, np.array(mv, np.int16), np.array(mc, np.int8)


def pack(sgfs, colors, owners, nproc=8):
    with Pool(nproc) as p:
        parsed = p.map(parse_one, sgfs, chunksize=2000)
    lens = np.array([len(m) for _, m, _ in parsed], np.int32)
    off = np.zeros(len(lens) + 1, np.int64)
    off[1:] = np.cumsum(lens)
    return {
        "mv": np.concatenate([m for _, m, _ in parsed]) if parsed else np.zeros(0, np.int16),
        "mc": np.concatenate([c for _, _, c in parsed]) if parsed else np.zeros(0, np.int8),
        "off": off,
        "hd": np.array([h for h, _, _ in parsed], np.int8),
        "pcol": np.array([0 if c == "B" else 1 for c in colors], np.int8),
        "owner": np.asarray(owners),
    }


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    dfs = []
    for r in RANKS:
        d = pd.read_csv(TRAIN / f"train_{r}.csv", dtype=str, keep_default_na=False)
        dfs.append(d)
    tr = pd.concat(dfs, ignore_index=True)
    players = np.array(sorted(tr["player_id"].unique()))
    pidx = {p: i for i, p in enumerate(players)}
    rank_of = tr.groupby("player_id")["rank"].first()
    arr = pack(tr["sgf_content"].tolist(), tr["color"].tolist(), np.array([pidx[p] for p in tr["player_id"]], np.int32))
    arr["players"] = players
    arr["player_rank"] = np.array([RANKS.index(rank_of[p]) for p in players], np.int8)
    arr["game_rank"] = np.array([RANKS.index(x) for x in tr["rank"]], np.int8)
    np.savez(PROC / "train.npz", **arr)
    print("train", len(arr["off"]) - 1, "games", len(players), "players", "moves", len(arr["mv"]))
    # sanity: does colour alternate starting with B?
    mc, off = arr["mc"], arr["off"]
    bad = 0
    for i in range(0, len(off) - 1, 997):
        c = mc[off[i]:off[i + 1]]
        if len(c) and (c[0] != 0 or np.any(c[1:] == c[:-1])):
            bad += 1
    print("non-alternating sampled games:", bad)
    for p in SETS:
        c = load_candidates(p)
        pids = np.array(sorted(c["player_id"].unique()))
        cidx = {x: i for i, x in enumerate(pids)}
        a = pack(c["sgf_content"].tolist(), c["color"].tolist(), np.array([cidx[x] for x in c["player_id"]], np.int32))
        a["players"] = pids
        np.savez(PROC / f"cand_{p}.npz", **a)
        qs = load_queries(p)
        sg, co, ow = [], [], []
        for qi, q in enumerate(qs):
            for s, col in q["games"]:
                sg.append(s); co.append(col); ow.append(qi)
        b = pack(sg, co, np.array(ow, np.int32))
        b["qids"] = np.array([q["question_id"] for q in qs])
        np.savez(PROC / f"query_{p}.npz", **b)
        print(p, "cand games", len(a["off"]) - 1, "query games", len(b["off"]) - 1)


if __name__ == "__main__":
    main()
