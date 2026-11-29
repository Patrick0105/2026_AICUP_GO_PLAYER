"""External identity data: OGS (online-go.com) 2013-2021 game collection, redistributed with permission
(https://za3k.com/ogs/, mirror https://archive.org/details/ogs2021; "useful for ... artificial intelligence training").

Streams sgfs-by-date.tar.gz once, keeps 19x19 even games (HA<=1, no setup stones, >= 60 moves, moves until the first
pass), then keeps players with >= --min_games such games (most recent --cap per player) and writes
data/proc/ogs.npz in the same packed format as train.npz (one record per (game, selected player); pcol = that
player's colour; owner = player index). Used as extra CosFace classes (MSF --extra ogs).

python -m goid.ext.ogs --tar data/ext/ogs/sgfs-by-date.tar.gz --min_games 40 --cap 150 --max_players 12000
"""
from __future__ import annotations

import argparse
import re
import tarfile
import time
from collections import defaultdict

import numpy as np

from goid.prep import PROC

MOVE = re.compile(rb";\s*([BW])\[([a-s]{0,2})\]")
PROP = {k: re.compile(rb"\b" + k + rb"\[([^\]]*)\]") for k in (b"SZ", b"HA", b"PB", b"PW", b"DT", b"BR", b"WR", b"GC")}
BOT = re.compile(r"(?i)(bot|gnu|fuego|leela|kata|pachi|zero|elf|minigo|phoenix|golaxy|engine|amybot|sai|crazy|stone|"
                 r"mogo|aya|zen|dream|computer|ai$|^ai|test|_cpu|neural|deep|alpha)")
SETUP = re.compile(rb"\bA[BW]\[")


def parse(b: bytes):
    def prop(k, d=b""):
        m = PROP[k].search(b, 0, 4000)
        return m.group(1) if m else d
    if prop(b"SZ", b"19").strip() != b"19":
        return None
    if b"correspondence" in prop(b"GC"):  # live / blitz only (the competition server is live play)
        return None
    try:
        ha = int(prop(b"HA", b"0").strip() or 0)
    except ValueError:
        return None
    if ha > 1 or SETUP.search(b):
        return None
    mv = []
    expect = b"B"
    for c, xy in MOVE.findall(b):
        if c != expect or len(xy) != 2 or xy == b"tt":
            break
        mv.append((xy[1] - 97) * 19 + (xy[0] - 97))
        expect = b"W" if expect == b"B" else b"B"
    if len(mv) < 60:
        return None
    return (prop(b"PB").decode("utf8", "replace").strip(), prop(b"PW").decode("utf8", "replace").strip(),
            prop(b"DT").decode("ascii", "replace")[:10], np.array(mv, np.int16),
            prop(b"BR").decode("ascii", "replace"), prop(b"WR").decode("ascii", "replace"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", default="data/ext/ogs/sgfs-by-date.tar.gz")
    ap.add_argument("--min_games", type=int, default=40)
    ap.add_argument("--cap", type=int, default=150)
    ap.add_argument("--max_players", type=int, default=12000)
    ap.add_argument("--max_games", type=int, default=4000, help="drop accounts with more games (bots / shared accounts)")
    ap.add_argument("--since", default="2016-01-01")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default="ogs", help="writes data/proc/<out>.npz")
    a = ap.parse_args()
    games = []  # (black, white, date, mv)
    t0 = time.time(); seen = 0
    with tarfile.open(a.tar, mode="r|gz") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".sgf"):
                continue
            seen += 1
            r = parse(tf.extractfile(m).read())
            if r and r[2] >= a.since and r[0] and r[1] and r[0] != r[1] and not BOT.search(r[0]) and not BOT.search(r[1]):
                games.append(r)
            if seen % 500000 == 0:
                print(f"{seen} sgf, kept {len(games)}, {time.time() - t0:.0f}s, last {m.name}", flush=True)
    print(f"done reading: {seen} sgf, kept {len(games)} 19x19 even games since {a.since}", flush=True)
    per = defaultdict(list)
    for gi, (b, w, d, mv, br, wr) in enumerate(games):
        per[b].append((d, gi, 0)); per[w].append((d, gi, 1))
    cnt = sorted(((len(v), u) for u, v in per.items() if a.min_games <= len(v) <= a.max_games), reverse=True)[:a.max_players]
    print(f"players with >= {a.min_games}: {sum(1 for v in per.values() if len(v) >= a.min_games)}; using {len(cnt)}", flush=True)
    mvs, pcol, owner, users = [], [], [], []
    for pi, (_, u) in enumerate(cnt):
        users.append(u)
        for d, gi, col in sorted(per[u], reverse=True)[:a.cap]:
            mvs.append(games[gi][3]); pcol.append(col); owner.append(pi)
    lens = np.array([len(x) for x in mvs]); off = np.zeros(len(mvs) + 1, np.int64); off[1:] = np.cumsum(lens)
    mv = np.concatenate(mvs).astype(np.int16)
    mc = np.zeros(len(mv), np.int8)
    for i in range(len(mvs)):
        mc[off[i] + 1:off[i + 1]:2] = 1
    np.savez(PROC / f"{a.out}.npz", mv=mv, mc=mc, off=off, hd=np.zeros(len(mvs), np.int8), pcol=np.array(pcol, np.int8),
             owner=np.array(owner, np.int32), players=np.array([f"ogs_{i:05d}" for i in range(len(users))]))
    print(f"{a.out}.npz: {len(mvs)} records, {len(users)} players, {len(mv)} moves, games/player median "
          f"{int(np.median(np.bincount(owner)))}", flush=True)


if __name__ == "__main__":
    main()
