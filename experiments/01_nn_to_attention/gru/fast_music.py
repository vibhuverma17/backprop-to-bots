"""The three units of `gru.ipynb`, compiled with Numba, so that the paper's search over 10 learning rates
runs on all four music collections in about an hour instead of about a day. Same formulas as the notebook, with
the backward pass written out by hand.

A model is a list of six matrices: W (keys to unit), b, U (state to unit), V (the LSTM's peepholes),
O (state to the 88 outputs) and its bias. A piece is a list of note numbers with the start of each step.
"""

import math

import numpy as np
from numba import njit
from numba.typed import List

KIND = {"tanh": 0, "lstm": 1, "gru": 2}
ROWS = {"tanh": 1, "lstm": 4, "gru": 3}
fast = njit(nogil=True, fastmath=True)


@fast
def dot(a, b):
    s = a[0] * 0
    for i in range(len(a)):
        s += a[i] * b[i]
    return s


@fast
def add(k, x, y):
    for i in range(len(x)):
        y[i] += k * x[i]


@fast
def sigmoid(v):
    return 1 / (1 + np.exp(-v))


@fast
def play(kind, P, G, notes, start, learn):
    """Total NLL of one piece. With `learn`, adds the gradient of the mean NLL per step to G."""
    W, b, U, V, O, bo = P
    gW, gb, gU, gV, gO, gbo = G
    T, n, rows = len(start) - 1, U.shape[1], U.shape[0]
    one = W.dtype.type(1)
    A, E = np.zeros((T, rows), W.dtype), np.zeros((T, 88), W.dtype)
    H, C = np.zeros((T + 1, n), W.dtype), np.zeros((T + 1, n), W.dtype)
    kept = np.zeros(n, W.dtype)
    total = 0.0
    for t in range(T):
        a, h = A[t], H[t]
        a[:] = b
        if t > 0:
            for q in range(start[t - 1], start[t]):
                add(one, W[notes[q]], a)
        if kind == 0:
            for i in range(n):
                H[t + 1, i] = np.tanh(a[i] + dot(U[i], h))
        elif kind == 1:                              # rows: write, keep, show, new
            for i in range(rows):
                a[i] += dot(U[i], h)
            for i in range(n):
                c = C[t, i]
                a[i] = sigmoid(a[i] + V[0, i] * c)
                a[n + i] = sigmoid(a[n + i] + V[1, i] * c)
                a[3 * n + i] = np.tanh(a[3 * n + i])
                c = a[n + i] * c + a[i] * a[3 * n + i]
                C[t + 1, i] = c
                a[2 * n + i] = sigmoid(a[2 * n + i] + V[2, i] * c)
                H[t + 1, i] = a[2 * n + i] * np.tanh(c)
        else:                                        # rows: update, reset, new
            for i in range(2 * n):
                a[i] = sigmoid(a[i] + dot(U[i], h))
            for i in range(n):
                kept[i] = a[n + i] * h[i]
            for i in range(n):
                a[2 * n + i] = np.tanh(a[2 * n + i] + dot(U[2 * n + i], kept))
                H[t + 1, i] = (1 - a[i]) * h[i] + a[i] * a[2 * n + i]
        for k in range(88):
            v = bo[k] + dot(O[k], H[t + 1])
            total += np.log1p(np.exp(-abs(v))) + max(v, 0 * v)
            E[t, k] = sigmoid(v)
        for q in range(start[t], start[t + 1]):
            k = notes[q]
            total -= bo[k] + dot(O[k], H[t + 1])
            E[t, k] -= 1
    if not learn:
        return total

    g, gc = np.zeros(n, W.dtype), np.zeros(n, W.dtype)
    new, s = np.zeros(n, W.dtype), np.zeros(n, W.dtype)
    d = np.zeros(rows, W.dtype)
    for t in range(T - 1, -1, -1):
        a, h = A[t], H[t]
        for k in range(88):
            e = E[t, k] / T
            add(e, H[t + 1], gO[k])
            gbo[k] += e
            add(e, O[k], g)
        new[:] = 0
        if kind == 0:
            for i in range(n):
                d[i] = g[i] * (1 - H[t + 1, i] ** 2)
                add(d[i], U[i], new)
                add(d[i], h, gU[i])
        elif kind == 1:
            for i in range(n):
                c, before = C[t + 1, i], C[t, i]
                squashed, show = np.tanh(c), a[2 * n + i]
                d[2 * n + i] = g[i] * squashed * show * (1 - show)
                q = gc[i] + g[i] * show * (1 - squashed * squashed) + d[2 * n + i] * V[2, i]
                d[i] = q * a[3 * n + i] * a[i] * (1 - a[i])
                d[n + i] = q * before * a[n + i] * (1 - a[n + i])
                d[3 * n + i] = q * a[i] * (1 - a[3 * n + i] ** 2)
                gc[i] = q * a[n + i] + d[i] * V[0, i] + d[n + i] * V[1, i]
                gV[0, i] += d[i] * before
                gV[1, i] += d[n + i] * before
                gV[2, i] += d[2 * n + i] * c
            for i in range(rows):
                add(d[i], U[i], new)
                add(d[i], h, gU[i])
        else:
            s[:] = 0
            for i in range(n):
                kept[i] = a[n + i] * h[i]
                d[2 * n + i] = g[i] * a[i] * (1 - a[2 * n + i] ** 2)
                d[i] = g[i] * (a[2 * n + i] - h[i]) * a[i] * (1 - a[i])
                new[i] = g[i] * (1 - a[i])
            for i in range(n):
                add(d[2 * n + i], U[2 * n + i], s)
                add(d[2 * n + i], kept, gU[2 * n + i])
            for i in range(n):
                d[n + i] = s[i] * h[i] * a[n + i] * (1 - a[n + i])
                new[i] += s[i] * a[n + i]
            for i in range(2 * n):
                add(d[i], U[i], new)
                add(d[i], h, gU[i])
        add(one, d, gb)
        if t > 0:
            for q in range(start[t - 1], start[t]):
                add(one, d, gW[notes[q]])
        g[:] = new
    return total


@fast
def tuples(P):
    return P[0], P[1][0], P[2], P[3], P[4], P[5][0]


@fast
def one_epoch(kind, P, G, Q, notes, starts, pieces, rate, noise):
    """RMSProp, one piece per update, with weight noise and the gradient clipped to length 1."""
    for i in np.random.permutation(len(pieces) - 1):
        clean = [p.copy() for p in P]
        for m in (0, 2, 4):
            for x in range(P[m].shape[0]):
                for y in range(P[m].shape[1]):
                    P[m][x, y] += np.random.normal() * noise
        for g in G:
            g[...] = 0
        play(kind, tuples(P), tuples(G), notes, starts[pieces[i]:pieces[i + 1]], True)
        length = 0.0
        for g in G:
            for x in range(g.shape[0]):
                length += dot(g[x], g[x])
        clip = min(1.0, 1.0 / (np.sqrt(length) + 1e-6))
        for m in range(6):
            for x in range(P[m].shape[0]):
                for y in range(P[m].shape[1]):
                    v = G[m][x, y] * clip
                    Q[m][x, y] = 0.9 * Q[m][x, y] + 0.1 * v * v
                    P[m][x, y] = clean[m][x, y] - rate * v / (np.sqrt(Q[m][x, y]) + 1e-8)


@fast
def score(kind, P, notes, starts, pieces):
    total, steps = 0.0, 0
    for i in range(len(pieces) - 1):
        start = starts[pieces[i]:pieces[i + 1]]
        total += play(kind, tuples(P), tuples(P), notes, start, False)
        steps += len(start) - 1
    return total / steps


@fast
def fit(kind, P, G, Q, best_P, train, valid, rate, epochs, patience, noise, seed, curve):
    np.random.seed(seed)
    best, waited = 1e9, 0
    for e in range(epochs):
        one_epoch(kind, P, G, Q, *train, rate, noise)
        curve[e] = score(kind, P, *valid)
        if curve[e] < best:
            best, waited = curve[e], 0
            for m in range(6):
                best_P[m][...] = P[m]
        else:
            waited += 1
            if waited >= patience:
                return e + 1
    return epochs


def pack(rolls):
    """Turn piano rolls (steps x 88) into the note lists the compiled code reads."""
    notes, starts, pieces, count = [], [], [0], 0
    for roll in rolls:
        step, key = np.nonzero(np.asarray(roll))
        notes.append(key)
        starts.append(count + np.concatenate([[0], np.cumsum(np.bincount(step, minlength=len(roll)))]))
        pieces.append(pieces[-1] + len(roll) + 1)
        count += len(key)
    return np.concatenate(notes).astype(np.int64), np.concatenate(starts).astype(np.int64), np.array(pieces)


def train(kind, units, data, rate, epochs=200, patience=20, noise=0.075, seed=0, start_at_usual=False):
    """data: packed train, valid and test. Returns the scores of the epoch with the best validation NLL.
    start_at_usual: begin with the output bias that gives each note its usual probability."""
    rng, rows = np.random.default_rng(seed), ROWS[kind] * units

    def uniform(size, *shape):                       # PyTorch's default for linear layers
        return rng.uniform(-1 / math.sqrt(size), 1 / math.sqrt(size), shape).astype(np.float32)

    P = List([uniform(88, 88, rows), uniform(88, 1, rows), uniform(units, rows, units),
              np.zeros((3, units), np.float32), uniform(units, 88, units), uniform(units, 1, 88)])
    if start_at_usual:
        notes, starts, pieces = data["train"]
        steps = len(starts) - (len(pieces) - 1)
        often = np.clip(np.bincount(notes, minlength=88) / steps, 1e-4, None)
        P[5][0] = np.log(often / (1 - often))
    G, Q, best = (List([np.zeros_like(p) for p in P]) for _ in range(3))
    curve = np.zeros(epochs)
    ran = fit(KIND[kind], P, G, Q, best, data["train"], data["valid"], rate, epochs, patience, noise, seed, curve)
    result = {split: float(score(KIND[kind], best, *data[split])) for split in ("train", "valid", "test")}
    return {"unit": kind, "rate": rate, "epochs": ran, **result}
