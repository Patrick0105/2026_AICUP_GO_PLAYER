"""KataGo human-SL move-likelihood features (b18c384nbt-humanv0, raw policy: analysis engine, maxVisits 1).

For every game of a v2 set (candidates + questions) and every turn where the TARGET player moves, query the human SL
policy under several humanSL profiles (rank_15k ... rank_9d) and keep the probability of the move actually played.
The per-game profile curve (mean log-prob of the player's moves under each rank profile, by game phase) is a strength /
human-style fingerprint that our identity models only see implicitly. The first profile also stores rank of the played
move, policy entropy and max prob.

Output: data/featcache/kgh_<set>.npz  (per analysed move: game index, ply, logp[n_profiles], rank, ent, maxp)

python -m goid.kgh --sets pub2 priv2 --profiles rank_15k rank_8k rank_3k rank_1d rank_4d rank_7d rank_9d --device 0
"""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time

import numpy as np

from .data import ROOT
from .prep import PROC

KG = ROOT / ".cache" / "katago"
COLS = "ABCDEFGHJKLMNOPQRST"
FEAT = ROOT / "data" / "featcache"


def gtp(m: int) -> str:
    if m == 361:
        return "pass"
    y, x = divmod(int(m), 19)
    return f"{COLS[x]}{19 - y}"


def set_games(st: str):
    """Concatenate candidate and question games of a set: (mv, mc, off, hd, pcol, n_cand_games)."""
    c, q = np.load(PROC / f"cand_{st}.npz"), np.load(PROC / f"query_{st}.npz")
    off = np.concatenate([c["off"], q["off"][1:] + c["off"][-1]])
    return (np.concatenate([c["mv"], q["mv"]]), np.concatenate([c["mc"], q["mc"]]), off,
            np.concatenate([c["hd"], q["hd"]]), np.concatenate([c["pcol"], q["pcol"]]), len(c["hd"]))


def run(st: str, profiles: list[str], device: int, maxply: int, limit: int | None, threads: int, batch: int, stride: int = 1):
    mv, mc, off, hd, pcol, ncg = set_games(st)
    n = len(hd) if limit is None else limit
    cfg = ROOT / "tools" / "katago" / "kg_analysis.cfg"  # setup: tools/katago/setup.sh
    cmd = [str(KG / "bin" / "katago"), "analysis", "-config", str(cfg), "-model", str(KG / "b18c384nbt-humanv0.bin.gz"),
           "-override-config", f"openclDeviceToUseThread0={device},numAnalysisThreads={threads},nnMaxBatchSize={batch},"
                               f"logDir={KG / 'logs'},homeDataDir={KG / 'home'}"]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
    turns = {}
    for g in range(n):
        a, b = off[g], min(off[g + 1], off[g] + maxply)
        turns[g] = [t for t in range(b - a) if mc[a + t] == pcol[g]][::stride]
    total = sum(len(v) for v in turns.values()) * len(profiles)
    P = len(profiles)
    idx = {g: {t: i for i, t in enumerate(v)} for g, v in turns.items()}
    base = np.zeros(n + 1, np.int64)
    base[1:] = np.cumsum([len(turns[g]) for g in range(n)])
    logp = np.full((base[-1], P), np.nan, np.float32)
    rank = np.zeros(base[-1], np.int16)
    ent = np.zeros(base[-1], np.float32)
    maxp = np.zeros(base[-1], np.float32)

    sem = threading.Semaphore(256)  # in-flight queries: KataGo expands every queued query into per-turn tasks (RAM)
    left = {}

    def writer():
        for g in range(n):
            if not turns[g]:
                continue
            a = off[g]
            moves = [["B" if mc[a + t] == 0 else "W", gtp(mv[a + t])] for t in range(max(turns[g]) + 1)]
            for pi, prof in enumerate(profiles):
                q = {"id": f"{g}|{pi}", "moves": moves, "rules": "chinese", "komi": 0.5 if hd[g] >= 1 else 7.5,
                     "boardXSize": 19, "boardYSize": 19, "analyzeTurns": turns[g], "maxVisits": 1, "includePolicy": True,
                     "overrideSettings": {"humanSLProfile": prof}}
                sem.acquire()
                left[f"{g}|{pi}"] = len(turns[g])
                p.stdin.write(json.dumps(q) + "\n")
                p.stdin.flush()
        p.stdin.close()

    th = threading.Thread(target=writer, daemon=True)
    th.start()
    done, t0 = 0, time.time()
    for line in p.stdout:
        r = json.loads(line)
        if "error" in r or "policy" not in r:
            if "warning" not in r:
                print("KataGo:", line[:300], flush=True)
            continue
        g, pi = map(int, r["id"].split("|"))
        left[r["id"]] -= 1
        if left[r["id"]] == 0:
            sem.release()
        t = r["turnNumber"]
        i = base[g] + idx[g][t]
        pol = np.asarray(r["policy"], np.float32)
        m = int(mv[off[g] + t])
        pm = max(float(pol[m]), 1e-6)
        logp[i, pi] = np.log(pm)
        if pi == 0:
            v = pol[pol > 0]
            rank[i] = 1 + int((pol > pm).sum())
            ent[i] = float(-(v * np.log(v)).sum())
            maxp[i] = float(v.max())
        done += 1
        if done % 20000 == 0:
            el = time.time() - t0
            print(f"[{st}] {done}/{total} ({done / el:.0f}/s, eta {(total - done) / max(done / el, 1e-9) / 60:.0f} min)", flush=True)
        if done == total:
            break
    p.terminate()
    g_of = np.repeat(np.arange(n), np.diff(base))
    ply = np.concatenate([np.array(turns[g], np.int16) for g in range(n)]) if base[-1] else np.zeros(0, np.int16)
    return dict(g=g_of.astype(np.int32), ply=ply, logp=logp, rank=rank, ent=ent, maxp=maxp, base=base,
                ncg=np.int64(ncg), profiles=np.array(profiles)), done, time.time() - t0


def game_feats(st: str, tag: str = ""):
    """Per-game feature matrix (candidate games first, then question games) from data/featcache/kgh_<st><tag>_p*.npz:
    mean log p(played move) under each rank profile (sorted weak -> strong) overall and for plies <50 / 50-119 / >=120,
    raw and centred across profiles, plus log-rank / top-1 / entropy / max-prob means of each file's first profile."""
    files = sorted(FEAT.glob(f"kgh_{st}{tag}_p*.npz"))
    if not files:
        raise FileNotFoundError(f"kgh_{st}{tag}_p*.npz")
    zs = [np.load(f) for f in files]
    base, ply = zs[0]["base"], zs[0]["ply"]
    for z in zs[1:]:
        assert np.array_equal(z["base"], base)
    L = np.concatenate([z["logp"] for z in zs], 1)
    profs = np.concatenate([z["profiles"] for z in zs])
    order = np.argsort([int(p.split("_")[1][:-1]) * (-1 if p.endswith("k") else 1) for p in profs])
    L = L[:, order]
    n = len(base) - 1
    g = np.repeat(np.arange(n), np.diff(base))

    def gmean(v, m=None):
        w = np.ones(len(v), np.float32) if m is None else m.astype(np.float32)
        s = np.stack([np.bincount(g, weights=v[:, j] * w, minlength=n) for j in range(v.shape[1])], 1)
        c = np.bincount(g, weights=w, minlength=n)[:, None]
        return s / np.maximum(c, 1), c[:, 0]

    allm, _ = gmean(L)
    out = [allm, allm - allm.mean(1, keepdims=True)]
    for lo, hi in ((0, 50), (50, 120), (120, 10 ** 4)):
        m, c = gmean(L, (ply >= lo) & (ply < hi))
        m = np.where(c[:, None] > 0, m, allm)
        out += [m, m - m.mean(1, keepdims=True)]
    for z in zs:
        r = np.log(z["rank"].astype(np.float32))[:, None]
        out += [gmean(r)[0], gmean((z["rank"] == 1).astype(np.float32)[:, None])[0], gmean(z["ent"][:, None])[0],
                gmean(z["maxp"][:, None])[0]]
    return np.concatenate(out, 1).astype(np.float32), int(zs[0]["ncg"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["pub2", "priv2"])
    ap.add_argument("--profiles", nargs="+", default=["rank_15k", "rank_8k", "rank_3k", "rank_1d", "rank_4d", "rank_7d", "rank_9d"])
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--maxply", type=int, default=400)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--tag", default="")
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    FEAT.mkdir(parents=True, exist_ok=True)
    for st in a.sets:
        out, done, el = run(st, a.profiles, a.device, a.maxply, a.limit, a.threads, a.batch, a.stride)
        print(f"[{st}] {done} evals in {el:.0f}s ({done / max(el, 1e-9):.0f}/s)", flush=True)
        if a.limit is None:
            np.savez(FEAT / f"kgh_{st}{a.tag}.npz", **out)


if __name__ == "__main__":
    main()
