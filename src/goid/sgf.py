"""Minimal SGF parsing for the AICUP 2026 player-identification data.

Games look like: (;SZ[19]HD[1];B[dd];W[jj];...;B[]) — single line, no variations.
"""
from __future__ import annotations

import re

_MOVE_RE = re.compile(r";([BW])\[([a-s]{0,2})\]")
_HD_RE = re.compile(r"HD\[(\d+)\]")
_AB_RE = re.compile(r"AB((?:\[[a-s]{2}\])+)")

PASS = (-1, -1)


def parse_sgf(sgf: str):
    """Return (handicap:int, moves:list[(color 'B'/'W', x, y)]). Pass -> (-1,-1)."""
    if not isinstance(sgf, str):
        return 0, []
    m = _HD_RE.search(sgf)
    hd = int(m.group(1)) if m else 0
    moves = []
    for c, xy in _MOVE_RE.findall(sgf):
        if len(xy) == 2 and xy != "tt":
            moves.append((c, ord(xy[0]) - 97, ord(xy[1]) - 97))
        else:
            moves.append((c, -1, -1))
    return hd, moves


def setup_stones(sgf: str):
    m = _AB_RE.search(sgf or "")
    if not m:
        return []
    return [(ord(s[0]) - 97, ord(s[1]) - 97) for s in re.findall(r"\[([a-s]{2})\]", m.group(1))]


# 8 dihedral symmetries of the 19x19 board
def sym(x: int, y: int, k: int, n: int = 19):
    if x < 0:
        return x, y
    if k & 4:
        x, y = y, x
    if k & 1:
        x = n - 1 - x
    if k & 2:
        y = n - 1 - y
    return x, y


def canonical_k(moves, upto: int = 6) -> int:
    """Pick the symmetry that makes the first `upto` non-pass moves lexicographically smallest."""
    seq = [(x, y) for _, x, y in moves[:upto] if x >= 0]
    best, bk = None, 0
    for k in range(8):
        t = tuple(sym(x, y, k) for x, y in seq)
        if best is None or t < best:
            best, bk = t, k
    return bk
