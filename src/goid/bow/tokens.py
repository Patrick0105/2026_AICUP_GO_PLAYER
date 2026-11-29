"""Tokenise every game once (canonical symmetry) into integer token ids for the BoW embedding model.

python -m goid.bow.tokens   -> data/proc/bow_{train,cand_*,query_*}.npz + bow_vocab.json
"""
from __future__ import annotations

import json
from collections import Counter
from multiprocessing import Pool

import numpy as np

from goid.prep import PROC
from goid.sgf import canonical_k, sym


def bow_tokens(moves_c, pcol: int, hd: int):
    """moves_c: list of (colour 0/1, x, y) with x=-1 for pass."""
    k = canonical_k([("BW"[c], x, y) for c, x, y in moves_c])
    toks = [f"hd{hd}", f"col{pcol}"]
    n = len(moves_c)
    if n:
        toks += [f"len{min(n // 25, 14)}", f"lastme{int(moves_c[-1][0] == pcol)}",
                 f"len{min(n // 25, 14)}_lastme{int(moves_c[-1][0] == pcol)}"]
    prev, prev_own = None, None
    for t, (c, x, y) in enumerate(moves_c):
        cx, cy = sym(x, y, k)
        pos = f"{cx}_{cy}" if cx >= 0 else "pass"
        if c == pcol:
            if t < 30:
                toks.append(f"o{t}_{pos}")
                toks.append(f"o{t // 4}q_{pos}")
            toks.append(f"u{min(t // 50, 5)}_{pos}")
            if prev is not None and prev[0] >= 0 and cx >= 0:
                dx, dy = cx - prev[0], cy - prev[1]
                rel = f"{dx}_{dy}" if abs(dx) <= 3 and abs(dy) <= 3 else "far"
                toks.append(f"r_{rel}")
                toks.append(f"r{min(t // 50, 5)}_{rel}")
                if t < 80:
                    toks.append(f"b_{prev[0]}_{prev[1]}_{pos}")
            if prev_own is not None and prev_own[0] >= 0 and cx >= 0:
                dx, dy = cx - prev_own[0], cy - prev_own[1]
                rel = f"{dx}_{dy}" if abs(dx) <= 3 and abs(dy) <= 3 else "far"
                toks.append(f"s_{rel}")
            line = min(cx, cy, 18 - cx, 18 - cy) if cx >= 0 else -1
            toks.append(f"line{min(t // 50, 5)}_{line}")
            prev_own = (cx, cy)
        else:
            if t < 20:
                toks.append(f"Oo{t}_{pos}")
        prev = (cx, cy)
    return toks


_CANON = None
TOKSET = 1


def board_tokens(mv, mc, pcol: int):
    """Shape/tactics tokens from the numba board simulator (own moves + responses to threats)."""
    global _CANON
    from goid.board import canon_table, game_features
    if _CANON is None:
        _CANON = canon_table()
    f = game_features(np.asarray(mv), np.asarray(mc))
    toks = []
    prev_threat = 0
    for t in range(len(mv)):
        ph = min(t // 60, 3)
        if mc[t] != pcol:
            prev_threat = int(f[t, 3] > 0) + 2 * int(f[t, 1] > 0)  # opp atari'd / captured
            continue
        if f[t, 0] < 0:
            toks.append(f"PASS{ph}")
            continue
        pat = int(_CANON[f[t, 0]])
        lib = int(f[t, 2])
        toks += [f"P{pat}", f"P{pat}_L{lib}", f"P{pat}_ph{ph}", f"L{lib}_ph{ph}"]
        if f[t, 1] > 0:
            toks += [f"C{min(int(f[t, 1]), 3)}", f"C_ph{ph}"]
        if f[t, 3] > 0:
            toks += [f"A{min(int(f[t, 3]), 2)}", f"A_ph{ph}"]
        if f[t, 4]:
            toks.append(f"E_ph{ph}")
        if prev_threat:
            toks.append(f"R{prev_threat}_E{int(f[t, 4])}_C{int(f[t, 1] > 0)}_L{lib}")
            toks.append(f"R{prev_threat}_P{pat}")
    return toks


def ext_tokens(mv, mc, pcol: int):
    """Token set 3 additions: radius-2 diamond shape, contact/tenuki distances, local density,
    shape x distance-to-opponent's-last-move, and per-corner joseki sequences."""
    global _CANON
    from goid.board import canon_table, game_features_ext
    if _CANON is None:
        _CANON = canon_table()
    f = game_features_ext(np.asarray(mv), np.asarray(mc))
    toks = []
    last_opp = -1
    for t in range(len(mv)):
        if mc[t] != pcol:
            last_opp = int(mv[t]) if mv[t] < 361 else -1
            continue
        if f[t, 0] < 0:
            continue
        ph = min(t // 60, 3)
        p = int(mv[t])
        d = 9
        if last_opp >= 0:
            d = max(abs(p % 19 - last_opp % 19), abs(p // 19 - last_opp // 19))
        db = min(d, 4)
        toks += [f"D{int(f[t, 5])}", f"N{int(f[t, 6])}_{int(f[t, 7])}", f"Q{int(f[t, 8])}_{int(f[t, 9])}_ph{ph}",
                 f"PR{int(_CANON[f[t, 0]])}_{db}", f"DL{db}_ph{ph}"]
        if db >= 4 and f[t, 7] >= 4:
            toks.append(f"TEN_ph{ph}")
    # joseki: first 4 moves in each corner within the first 60 plies, corner-canonicalised
    seqs = {}
    for t in range(min(len(mv), 60)):
        m = int(mv[t])
        if m >= 361:
            continue
        x, y = m % 19, m // 19
        if x == 9 or y == 9:
            continue
        cx, cy = int(x > 9), int(y > 9)
        lx, ly = (x if not cx else 18 - x), (y if not cy else 18 - y)
        if lx > 7 or ly > 7:
            continue
        seqs.setdefault((cx, cy), []).append(("m" if mc[t] == pcol else "o", lx, ly))
    for sq in seqs.values():
        sq = sq[:4]
        if sq[0][1] > sq[0][2]:
            sq = [(w, b, a) for w, a, b in sq]
        enc = [f"{w}{a}{b}" for w, a, b in sq]
        for k in range(1, len(enc) + 1):
            toks.append(f"J{k}_" + "".join(enc[:k]))
    return toks


def seq_tokens(mv, mc, pcol: int):
    """Token set 4 additions: longer corner joseki (5-8 moves within 80 plies) and fuseki tuples
    (player's first 2-6 own moves; first 4/6/8 moves of both players), all in the canonical frame."""
    moves_c = [(int(c), (-1 if m == 361 else int(m) % 19), (-1 if m == 361 else int(m) // 19)) for m, c in zip(mv, mc)]
    k = canonical_k([("BW"[c], x, y) for c, x, y in moves_c])
    can = [sym(x, y, k) for _, x, y in moves_c]
    toks = []
    own = [f"{x}.{y}" for (c, _, _), (x, y) in zip(moves_c, can) if c == pcol][:6]
    for n in range(2, len(own) + 1):
        toks.append(f"F{n}_" + "|".join(own[:n]))
    both = [("m" if c == pcol else "o") + f"{x}.{y}" for (c, _, _), (x, y) in zip(moves_c, can)][:8]
    for n in (4, 6, 8):
        if len(both) >= n:
            toks.append(f"G{n}_" + "|".join(both[:n]))
    seqs = {}
    for t in range(min(len(mv), 80)):
        m = int(mv[t])
        if m >= 361:
            continue
        x, y = m % 19, m // 19
        if x == 9 or y == 9:
            continue
        cx, cy = int(x > 9), int(y > 9)
        lx, ly = (x if not cx else 18 - x), (y if not cy else 18 - y)
        if lx > 7 or ly > 7:
            continue
        seqs.setdefault((cx, cy), []).append(("m" if mc[t] == pcol else "o", lx, ly))
    for sq in seqs.values():
        sq = sq[:8]
        if len(sq) < 5:
            continue
        if sq[0][1] > sq[0][2]:
            sq = [(w, b, a) for w, a, b in sq]
        enc = [f"{w}{a}{b}" for w, a, b in sq]
        for n in range(5, len(enc) + 1):
            toks.append(f"K{n}_" + "".join(enc[:n]))
    return toks


def _game_tokens(args):
    mv, mc, pcol, hd = args
    moves_c = [(int(c), (-1 if m == 361 else int(m) % 19), (-1 if m == 361 else int(m) // 19)) for m, c in zip(mv, mc)]
    toks = bow_tokens(moves_c, int(pcol), int(hd))
    if TOKSET >= 2:
        toks += board_tokens(mv, mc, int(pcol))
    if TOKSET >= 3:
        toks += ext_tokens(mv, mc, int(pcol))
    if TOKSET == 4:
        toks += seq_tokens(mv, mc, int(pcol))
    if TOKSET == 5:  # set 3 + raw (non-canonical) orientation tokens; set 4's long sequences overfit
        from goid.analysis.orient import raw_tokens
        toks += ["R" + x for x in raw_tokens(mv, mc, int(pcol))]
    if TOKSET == 6:  # set 3 + wider raw orientation block (50 plies, 20 corners, coarse regions 50-100)
        from goid.analysis.orient import raw_tokens6
        toks += ["R" + x for x in raw_tokens6(mv, mc, int(pcol))]
    return toks


_VOCAB = None


def _init(vocab, tokset=1):
    global _VOCAB, TOKSET
    _VOCAB = vocab
    TOKSET = tokset


def _init_count(tokset):
    global TOKSET
    TOKSET = tokset


def _count_chunk(chunk):
    c = Counter()
    for g in chunk:
        c.update(_game_tokens(g))
    return c


def _ids_chunk(chunk):
    out = []
    for g in chunk:
        out.append(np.array([_VOCAB.get(t, 0) for t in _game_tokens(g)], np.int32))
    return out


def iter_chunks(z, idx, size=2000):
    off = z["off"]
    mv, mc, pcol, hd = z["mv"], z["mc"], z["pcol"], z["hd"]
    for s in range(0, len(idx), size):
        yield [(mv[off[i]:off[i + 1]], mc[off[i]:off[i + 1]], pcol[i], hd[i]) for i in idx[s:s + size]]


def main(min_count=5, sample=300_000, nproc=6, tokset=1):
    """Memory-safe two-pass: vocab from a sample of training games, then workers emit int32 ids."""
    names = ["train"] + [f"cand_{p}" for p in ("pub", "priv", "pub2", "priv2")] + [f"query_{p}" for p in ("pub", "priv", "pub2", "priv2")]
    tag = "bow" if tokset == 1 else f"bow{tokset}"
    vf = PROC / f"{tag}_vocab.json"
    if vf.exists():  # reuse the released vocabulary: token ids must match the trained encoders
        vocab = json.loads(vf.read_text())
    else:
        z = np.load(PROC / "train.npz")
        rng = np.random.default_rng(0)
        samp = np.sort(rng.choice(len(z["off"]) - 1, sample, replace=False))
        cnt = Counter()
        with Pool(nproc, initializer=_init_count, initargs=(tokset,)) as pool:
            for c in pool.imap(_count_chunk, iter_chunks(z, samp)):  # ordered merge -> deterministic tie order
                cnt.update(c)
        vocab = {t: i + 1 for i, (t, c) in enumerate(cnt.most_common()) if c >= min_count}  # 0 = UNK
        del cnt
        vf.write_text(json.dumps(vocab))
    print("vocab", len(vocab), flush=True)
    with Pool(nproc, initializer=_init, initargs=(vocab, tokset)) as pool:
        for nm in names:
            z = np.load(PROC / f"{nm}.npz")
            n = len(z["off"]) - 1
            ids = []
            for part in pool.imap(_ids_chunk, iter_chunks(z, np.arange(n))):
                ids.extend(part)
            off = np.zeros(n + 1, np.int64); off[1:] = np.cumsum([len(x) for x in ids])
            np.savez(PROC / f"{tag}_{nm}.npz", ids=np.concatenate(ids), off=off)
            print(nm, n, "tokens", int(off[-1]), flush=True)
            del ids


if __name__ == "__main__":
    import sys
    main(tokset=int(sys.argv[1]) if len(sys.argv) > 1 else 1)
