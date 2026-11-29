"""Local board patches for every move (input to MSF's learned patch encoder, `--patch 1`).

For ply t (mover = mc[t]) the 9x9 window centred on the move about to be played, board BEFORE the move:
  0 own stone | 1 opp stone | 2 off-board | 3-5 own-group liberties 1/2/3+ | 6-8 opp-group liberties 1/2/3+
  9 opponent's previous move (t-1) | 10 own previous move (t-2)
Pass / padding plies give all-zero patches. Absolute orientation is kept (no symmetry), matching MSF --nosym.
Pattern ids (pat/dia) are exact hashed shapes; a CNN over the raw window generalises across similar shapes,
sees radius 4 instead of 2, and liberties of every nearby group.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from goid.board import N, NN, _group_libs

from .boardcnn import _play

R = 4
W = 2 * R + 1
PC = 11


@njit(cache=True, nogil=True)
def game_patches(mv, mc, s0, L, out):
    """out: zeroed uint8[L, PC, W, W]; emits plies s0..s0+L-1 (stops at game end)."""
    board = np.zeros(NN, np.int8)
    mark = np.zeros(NN, np.int64)
    libmark = np.zeros(NN, np.int64)
    stack = np.zeros(2 * NN + 8, np.int64)
    libs_of = np.zeros(NN, np.int64)
    stamp = 0
    T = mv.shape[0]
    end = min(T, s0 + L)
    for t in range(end):
        p = mv[t]
        me = mc[t] + 1
        if t >= s0 and 0 <= p < NN:
            j = t - s0
            cx = p % N
            cy = p // N
            # liberties of groups touching the window (computed lazily per stone)
            for q in range(NN):
                libs_of[q] = -1
            for dy in range(-R, R + 1):
                for dx in range(-R, R + 1):
                    x = cx + dx
                    y = cy + dy
                    a = dy + R
                    b = dx + R
                    if x < 0 or x >= N or y < 0 or y >= N:
                        out[j, 2, a, b] = 1
                        continue
                    q = y * N + x
                    s = board[q]
                    if s == 0:
                        continue
                    if libs_of[q] < 0:
                        stamp += 1
                        n, libs = _group_libs(board, q, mark, stamp, stack, libmark)
                        for k in range(n):
                            libs_of[stack[NN + k]] = libs
                    lb = libs_of[q]
                    if lb > 3:
                        lb = 3
                    if lb < 1:
                        lb = 1
                    if s == me:
                        out[j, 0, a, b] = 1
                        out[j, 2 + lb, a, b] = 1
                    else:
                        out[j, 1, a, b] = 1
                        out[j, 5 + lb, a, b] = 1
            for d in (1, 2):
                if t - d >= 0:
                    q = mv[t - d]
                    if 0 <= q < NN:
                        x = q % N - cx + R
                        y = q // N - cy + R
                        if 0 <= x < W and 0 <= y < W:
                            out[j, 8 + d, y, x] = 1
        if 0 <= p < NN:
            stamp = _play(board, p, me, mark, libmark, stack, stamp)
    return 0


@njit(cache=True, parallel=True)
def batch_patches(mv, mc, off, games, s0, L, out):
    for b in prange(games.shape[0]):
        g = games[b]
        game_patches(mv[off[g]:off[g + 1]], mc[off[g]:off[g + 1]], s0[b], L, out[b])
