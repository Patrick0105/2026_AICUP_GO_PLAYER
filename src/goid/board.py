"""Fast Go board simulation (numba) producing per-move tactical/shape features.

features[t] = (pat3, captured, libs_after, n_atari, escape)
  pat3       : 3x3 neighbourhood before the move, base-4 code over 8 neighbours
               (0 empty, 1 mover's stone, 2 opponent stone, 3 off-board); -1 for pass
  captured   : opponent stones removed by the move
  libs_after : liberties of the mover's group after the move (capped at 4)
  n_atari    : opponent groups left in atari (1 liberty) adjacent to the move
  escape     : 1 if an adjacent own group had exactly 1 liberty before the move
"""
from __future__ import annotations

import numpy as np
from numba import njit

N = 19
NN = N * N
_D8 = np.array([(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)], np.int64)


@njit(cache=True)
def _group_libs(board, p, mark, stamp, stack, libmark):
    """Flood-fill group at p; returns (n_stones, n_libs); stones stored in stack[:n_stones]."""
    col = board[p]
    n = 0
    stack[0] = p
    mark[p] = stamp
    top = 1
    libs = 0
    while top > 0:
        top -= 1
        q = stack[top]
        stack[NN + n] = q
        n += 1
        x = q % N
        y = q // N
        for k in range(4):
            if k == 0:
                if x == 0:
                    continue
                r = q - 1
            elif k == 1:
                if x == N - 1:
                    continue
                r = q + 1
            elif k == 2:
                if y == 0:
                    continue
                r = q - N
            else:
                if y == N - 1:
                    continue
                r = q + N
            b = board[r]
            if b == 0:
                if libmark[r] != stamp:
                    libmark[r] = stamp
                    libs += 1
            elif b == col and mark[r] != stamp:
                mark[r] = stamp
                stack[top] = r
                top += 1
    return n, libs


@njit(cache=True)
def simulate(mv, mc, out):
    board = np.zeros(NN, np.int8)
    mark = np.zeros(NN, np.int64)
    libmark = np.zeros(NN, np.int64)
    stack = np.zeros(2 * NN + 8, np.int64)
    gmark = np.zeros(NN, np.int64)
    stamp = 0
    T = mv.shape[0]
    for t in range(T):
        p = mv[t]
        me = mc[t] + 1
        opp = 3 - me
        if p >= NN or p < 0:
            out[t, 0] = -1
            out[t, 1] = 0
            out[t, 2] = 0
            out[t, 3] = 0
            out[t, 4] = 0
            continue
        x = p % N
        y = p // N
        code = 0
        mul = 1
        for i in range(8):
            dx = (i % 3) - 1 if i < 3 else (-1 if i == 3 else (1 if i == 4 else (i - 5) - 1))
            dy = -1 if i < 3 else (0 if i < 5 else 1)
            xx = x + dx
            yy = y + dy
            if xx < 0 or yy < 0 or xx >= N or yy >= N:
                s = 3
            else:
                b = board[yy * N + xx]
                s = 0 if b == 0 else (1 if b == me else 2)
            code += s * mul
            mul *= 4
        # escape: adjacent own group in atari before the move
        esc = 0
        for k in range(4):
            if k == 0 and x > 0:
                r = p - 1
            elif k == 1 and x < N - 1:
                r = p + 1
            elif k == 2 and y > 0:
                r = p - N
            elif k == 3 and y < N - 1:
                r = p + N
            else:
                continue
            if board[r] == me:
                stamp += 1
                n, libs = _group_libs(board, r, mark, stamp, stack, libmark)
                if libs == 1:
                    esc = 1
        board[p] = me
        cap = 0
        for k in range(4):
            if k == 0 and x > 0:
                r = p - 1
            elif k == 1 and x < N - 1:
                r = p + 1
            elif k == 2 and y > 0:
                r = p - N
            elif k == 3 and y < N - 1:
                r = p + N
            else:
                continue
            if board[r] == opp:
                stamp += 1
                n, libs = _group_libs(board, r, mark, stamp, stack, libmark)
                if libs == 0:
                    for j in range(n):
                        board[stack[NN + j]] = 0
                    cap += n
        stamp += 1
        n, libs = _group_libs(board, p, mark, stamp, stack, libmark)
        if libs == 0:  # suicide (should not happen): remove own group
            for j in range(n):
                board[stack[NN + j]] = 0
        natari = 0
        for k in range(4):
            if k == 0 and x > 0:
                r = p - 1
            elif k == 1 and x < N - 1:
                r = p + 1
            elif k == 2 and y > 0:
                r = p - N
            elif k == 3 and y < N - 1:
                r = p + N
            else:
                continue
            if board[r] == opp and gmark[r] != t + 1:
                stamp += 1
                n2, libs2 = _group_libs(board, r, mark, stamp, stack, libmark)
                for j in range(n2):
                    gmark[stack[NN + j]] = t + 1
                if libs2 == 1:
                    natari += 1
        out[t, 0] = code
        out[t, 1] = cap
        out[t, 2] = libs if libs < 4 else 4
        out[t, 3] = natari
        out[t, 4] = esc


def _pat_perm():
    """Neighbour index permutations for the 8 symmetries of the 3x3 window."""
    coords = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    perms = []
    for k in range(8):
        perm = []
        for (dx, dy) in coords:
            x, y = dx, dy
            if k & 4:
                x, y = y, x
            if k & 1:
                x = -x
            if k & 2:
                y = -y
            perm.append(coords.index((x, y)))
        perms.append(perm)
    return np.array(perms)


def canon_table() -> np.ndarray:
    codes = np.arange(4 ** 8)
    digits = np.stack([(codes >> (2 * i)) & 3 for i in range(8)], 1)  # (65536, 8)
    best = np.full(len(codes), 1 << 30)
    for perm in _pat_perm():
        d = np.zeros_like(digits)
        d[:, perm] = digits
        c = (d * (4 ** np.arange(8))).sum(1)
        best = np.minimum(best, c)
    return best.astype(np.int32)


def game_features(mv: np.ndarray, mc: np.ndarray) -> np.ndarray:
    out = np.zeros((len(mv), 5), np.int32)
    simulate(mv.astype(np.int64), mc.astype(np.int64), out)
    return out


# ---------------------------------------------------------------- extended features (token set 3)
_DIAM = np.array([(0, -2), (-1, -1), (0, -1), (1, -1), (-2, 0), (-1, 0), (1, 0), (2, 0),
                  (-1, 1), (0, 1), (1, 1), (0, 2)], np.int64)


def _diam_perms():
    pts = [tuple(p) for p in _DIAM]
    perms = []
    for k in range(8):
        perm = []
        for (dx, dy) in pts:
            x, y = dx, dy
            if k & 4:
                x, y = y, x
            if k & 1:
                x = -x
            if k & 2:
                y = -y
            perm.append(pts.index((x, y)))
        perms.append(perm)
    return np.array(perms, np.int64)


DIAM_PERMS = _diam_perms()


@njit(cache=True)
def simulate_ext(mv, mc, out, diam, perms):
    """Like simulate() plus: [5] canonical radius-2 diamond code (12 pts, base 4), [6] nearest own stone
    (Chebyshev, cap 5), [7] nearest opp stone (cap 5), [8] own stones in 5x5, [9] opp stones in 5x5."""
    board = np.zeros(NN, np.int8)
    mark = np.zeros(NN, np.int64)
    libmark = np.zeros(NN, np.int64)
    gmark = np.zeros(NN, np.int64)
    stack = np.zeros(2 * NN + 8, np.int64)
    digits = np.zeros(12, np.int64)
    stamp = 0
    T = mv.shape[0]
    for t in range(T):
        p = mv[t]
        me = mc[t] + 1
        opp = 3 - me
        if p >= NN or p < 0:
            for j in range(10):
                out[t, j] = 0
            out[t, 0] = -1
            continue
        x = p % N
        y = p // N
        # 3x3 code
        code = 0
        mul = 1
        for i in range(8):
            dx = (i % 3) - 1 if i < 3 else (-1 if i == 3 else (1 if i == 4 else (i - 5) - 1))
            dy = -1 if i < 3 else (0 if i < 5 else 1)
            xx = x + dx
            yy = y + dy
            if xx < 0 or yy < 0 or xx >= N or yy >= N:
                s = 3
            else:
                b = board[yy * N + xx]
                s = 0 if b == 0 else (1 if b == me else 2)
            code += s * mul
            mul *= 4
        # diamond digits + canonical code
        for i in range(12):
            xx = x + diam[i, 0]
            yy = y + diam[i, 1]
            if xx < 0 or yy < 0 or xx >= N or yy >= N:
                digits[i] = 3
            else:
                b = board[yy * N + xx]
                digits[i] = 0 if b == 0 else (1 if b == me else 2)
        best = -1
        for k in range(8):
            c = 0
            m = 1
            for i in range(12):
                c += digits[perms[k, i]] * m
                m *= 4
            if best < 0 or c < best:
                best = c
        # nearest stones and 5x5 density
        nown = 5
        nopp = 5
        down = 0
        dopp = 0
        for dy2 in range(-4, 5):
            for dx2 in range(-4, 5):
                xx = x + dx2
                yy = y + dy2
                if xx < 0 or yy < 0 or xx >= N or yy >= N:
                    continue
                b = board[yy * N + xx]
                if b == 0:
                    continue
                d = max(abs(dx2), abs(dy2))
                if b == me:
                    if d < nown:
                        nown = d
                    if d <= 2:
                        down += 1
                else:
                    if d < nopp:
                        nopp = d
                    if d <= 2:
                        dopp += 1
        esc = 0
        for k in range(4):
            if k == 0 and x > 0:
                r = p - 1
            elif k == 1 and x < N - 1:
                r = p + 1
            elif k == 2 and y > 0:
                r = p - N
            elif k == 3 and y < N - 1:
                r = p + N
            else:
                continue
            if board[r] == me:
                stamp += 1
                n, libs = _group_libs(board, r, mark, stamp, stack, libmark)
                if libs == 1:
                    esc = 1
        board[p] = me
        cap = 0
        for k in range(4):
            if k == 0 and x > 0:
                r = p - 1
            elif k == 1 and x < N - 1:
                r = p + 1
            elif k == 2 and y > 0:
                r = p - N
            elif k == 3 and y < N - 1:
                r = p + N
            else:
                continue
            if board[r] == opp:
                stamp += 1
                n, libs = _group_libs(board, r, mark, stamp, stack, libmark)
                if libs == 0:
                    for j in range(n):
                        board[stack[NN + j]] = 0
                    cap += n
        stamp += 1
        n, libs = _group_libs(board, p, mark, stamp, stack, libmark)
        if libs == 0:
            for j in range(n):
                board[stack[NN + j]] = 0
        natari = 0
        for k in range(4):
            if k == 0 and x > 0:
                r = p - 1
            elif k == 1 and x < N - 1:
                r = p + 1
            elif k == 2 and y > 0:
                r = p - N
            elif k == 3 and y < N - 1:
                r = p + N
            else:
                continue
            if board[r] == opp and gmark[r] != t + 1:
                stamp += 1
                n2, libs2 = _group_libs(board, r, mark, stamp, stack, libmark)
                for j in range(n2):
                    gmark[stack[NN + j]] = t + 1
                if libs2 == 1:
                    natari += 1
        out[t, 0] = code
        out[t, 1] = cap
        out[t, 2] = libs if libs < 4 else 4
        out[t, 3] = natari
        out[t, 4] = esc
        out[t, 5] = best
        out[t, 6] = nown
        out[t, 7] = nopp
        out[t, 8] = down if down < 6 else 6
        out[t, 9] = dopp if dopp < 6 else 6


def game_features_ext(mv: np.ndarray, mc: np.ndarray) -> np.ndarray:
    out = np.zeros((len(mv), 10), np.int64)
    simulate_ext(mv.astype(np.int64), mc.astype(np.int64), out, _DIAM, DIAM_PERMS)
    return out
