"""The 1997 LSTM and its test tasks, compiled with Numba so that millions of sequences take minutes.

The paper stops errors at the inputs of the cells and gates. The gradient can then be carried forward
in running sums, one per weight, with no backward pass. `lstm.ipynb` checks it against PyTorch.
"""

import numpy as np
from numba import njit

fast = njit(nogil=True)


@fast
def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


@fast
def new_net(n_in, n_out, blocks, size, init, in_bias, out_bias, bias, gate_bias):
    """W: weights into cells, input gates and output gates (in that order). V: weights into the outputs."""
    cells = blocks * size
    hidden = cells + 2 * blocks
    W = np.random.uniform(-init, init, (hidden, n_in + hidden))
    b = np.random.uniform(-init, init, hidden)
    V = np.random.uniform(-init, init, (n_out, cells))
    bv = np.random.uniform(-init, init, n_out)
    if not bias:
        b[:cells] = 0
        bv[:] = 0
    if not gate_bias:
        b[cells:] = 0
    for i in range(len(in_bias)):
        b[cells + i] = in_bias[i]
    for i in range(len(out_bias)):
        b[cells + blocks + i] = out_bias[i]
    return W, b, V, bv


@fast
def run(net, blocks, size, idx, val, targets, rate, bias, gate_bias, out):
    """Read one sequence and update the weights at once. rate 0 only predicts.

    idx[t] and val[t] say which inputs are on at step t, and their values. `targets` has a row for every
    step, or a single row if only the end of the sequence counts."""
    W, b, V, bv = net
    steps, active = idx.shape
    cells = blocks * size
    hidden = cells + 2 * blocks
    n_out = V.shape[0]
    n_in = W.shape[1] - hidden
    every_step = len(targets) > 1
    r = np.zeros(hidden)                         # cell outputs and gates of the previous step
    old = np.zeros(hidden)
    a = np.zeros(hidden)
    state = np.zeros(cells)
    d = np.zeros(n_out)
    back = np.zeros(cells)
    sum_cell = np.zeros((cells, n_in + hidden))  # d state / d (weights into the cell)
    sum_gate = np.zeros((cells, n_in + hidden))  # d state / d (weights into its input gate)
    sum_cell_bias = np.zeros(cells)
    sum_gate_bias = np.zeros(cells)
    for t in range(steps):
        old[:] = r
        for i in range(hidden):
            v = b[i]
            for q in range(active):
                v += W[i, idx[t, q]] * val[t, q]
            for j in range(hidden):
                v += W[i, n_in + j] * old[j]
            a[i] = v
        for m in range(blocks):
            y_in = sigmoid(a[cells + m])
            y_out = sigmoid(a[cells + blocks + m])
            r[cells + m] = y_in
            r[cells + blocks + m] = y_out
            for c in range(m * size, m * size + size):
                q = sigmoid(a[c])
                g = 4 * q - 2
                state[c] += y_in * g
                r[c] = y_out * (2 * sigmoid(state[c]) - 1)
                if rate > 0:
                    w = y_in * 4 * q * (1 - q)
                    u = g * y_in * (1 - y_in)
                    for z in range(active):
                        sum_cell[c, idx[t, z]] += w * val[t, z]
                        sum_gate[c, idx[t, z]] += u * val[t, z]
                    for j in range(hidden):
                        sum_cell[c, n_in + j] += w * old[j]
                        sum_gate[c, n_in + j] += u * old[j]
                    sum_cell_bias[c] += w
                    sum_gate_bias[c] += u
        if not (every_step or t == steps - 1):
            continue
        row = t if every_step else 0
        for o in range(n_out):
            v = bv[o]
            for c in range(cells):
                v += V[o, c] * r[c]
            y = sigmoid(v)
            out[row, o] = y
            d[o] = (y - targets[row, o]) * y * (1 - y)
        if rate == 0:
            continue
        for c in range(cells):
            v = 0.0
            for o in range(n_out):
                v += d[o] * V[o, c]
            back[c] = v
        for o in range(n_out):
            for c in range(cells):
                V[o, c] -= rate * d[o] * r[c]
            if bias:
                bv[o] -= rate * d[o]
        for m in range(blocks):
            y_out = r[cells + blocks + m]
            to_gate = 0.0
            for c in range(m * size, m * size + size):
                h = sigmoid(state[c])
                e = rate * back[c] * y_out * 2 * h * (1 - h)
                to_gate += rate * back[c] * (2 * h - 1) * y_out * (1 - y_out)
                for j in range(n_in + hidden):
                    W[c, j] -= e * sum_cell[c, j]
                    W[cells + m, j] -= e * sum_gate[c, j]
                if bias:
                    b[c] -= e * sum_cell_bias[c]
                if gate_bias:
                    b[cells + m] -= e * sum_gate_bias[c]
            for z in range(active):
                W[cells + blocks + m, idx[t, z]] -= to_gate * val[t, z]
            for j in range(hidden):
                W[cells + blocks + m, n_in + j] -= to_gate * old[j]
            if gate_bias:
                b[cells + blocks + m] -= to_gate


# Tasks. Each returns idx, val and the target.

@fast
def adding_or_multiplying(T, product):
    length = np.random.randint(T, T + T // 10 + 1)
    idx = np.zeros((length, 2), np.int64)
    idx[:, 1] = 1
    val = np.zeros((length, 2))
    val[:, 0] = np.random.uniform(0.0, 1.0, length) if product else np.random.uniform(-1.0, 1.0, length)
    val[0, 1] = -1
    val[length - 1, 1] = -1
    i = np.random.randint(0, 10)
    j = i
    while j == i:
        j = np.random.randint(0, T // 2 - 1)
    val[i, 1] = 1
    val[j, 1] = 1
    if i == 0 or j == 0:
        val[0, 0] = 1.0 if product else 0.0
    x, y = val[i, 0], val[j, 0]
    return idx, val, np.array([[x * y if product else 0.5 + (x + y) / 4]])


@fast
def adding(T, _):
    return adding_or_multiplying(T, False)


@fast
def multiplying(T, _):
    return adding_or_multiplying(T, True)


@fast
def temporal_order(count, _):
    """Inputs: a b c d E B X Y. `count` symbols (2 or 3) are X or Y, and the class is their order."""
    length = np.random.randint(100, 111)
    idx = np.zeros((length, 1), np.int64)
    val = np.ones((length, 1))
    for t in range(length):
        idx[t, 0] = np.random.randint(0, 4)
    idx[0, 0] = 4
    idx[length - 1, 0] = 5
    first = (10, 50, 0) if count == 2 else (10, 33, 66)
    order = 0
    for m in range(count):
        q = np.random.randint(0, 2)
        idx[np.random.randint(first[m], first[m] + 11), 0] = 6 + q
        order = 2 * order + q
    target = np.zeros((1, 2 ** count))
    target[0, order] = 1
    return idx, val, target


@fast
def long_gap(q, p):
    """Experiment 2c: the second symbol decides the last one, at least q distractors later."""
    extra = 0
    while np.random.random() >= 0.1:
        extra += 1
    length = q + extra + 3
    idx = np.zeros((length, 1), np.int64)
    val = np.ones((length, 1))
    for t in range(2, length - 1):
        idx[t, 0] = np.random.randint(0, p)
    c = np.random.randint(0, 2)
    idx[0, 0] = p + 1
    idx[1, 0] = p + 2 + c
    idx[length - 1, 0] = p
    target = np.zeros((1, 2))
    target[0, c] = 1
    return idx, val, target


@fast
def train(task, a1, a2, shape, in_bias, out_bias, bias, gate_bias, init, rate, limit, tolerance, window, misses,
          stop_error, seed, tests, curve):
    """Train until at most `misses` of the last `window` sequences were wrong and the average error is low.
    Writes the mean error of every 1,000 sequences into `curve`. Returns solved, sequences, wrong in `tests`
    new sequences, their mean squared error, and the network."""
    n_in, n_out, blocks, size = shape
    np.random.seed(seed)
    net = new_net(n_in, n_out, blocks, size, init, in_bias, out_bias, bias, gate_bias)
    out = np.zeros((1, n_out))
    was_wrong = np.ones(window, np.uint8)
    bad, average, n, solved, recent = window, 1.0, 0, False, 0.0
    while n < limit:
        idx, val, target = task(a1, a2)
        run(net, blocks, size, idx, val, target, rate, bias, gate_bias, out)
        error, wrong = 0.0, 0
        for o in range(n_out):
            e = abs(out[0, o] - target[0, o])
            error += e * e / n_out
            wrong = max(wrong, int(e >= tolerance))
        average = 0.999 * average + 0.001 * error
        recent += error / 1000
        bad += wrong - was_wrong[n % window]
        was_wrong[n % window] = wrong
        n += 1
        if n % 1000 == 0 and n // 1000 <= len(curve):
            curve[n // 1000 - 1] = recent
            recent = 0.0
        if n >= window and bad <= misses and average < stop_error:
            solved = True
            break
    total_wrong, mse = 0, 0.0
    for _ in range(tests):
        idx, val, target = task(a1, a2)
        run(net, blocks, size, idx, val, target, 0.0, bias, gate_bias, out)
        wrong = 0
        for o in range(n_out):
            e = abs(out[0, o] - target[0, o])
            wrong = max(wrong, int(e >= tolerance))
            mse += e * e / n_out / tests
        total_wrong += wrong
    return solved, n, total_wrong, mse, net


@fast
def two_sequences(T, N, noisy, noisy_target, soft):
    """Experiment 3: the first N numbers say which class the sequence is, the rest is noise."""
    length = np.random.randint(T, T + T // 10 + 1)
    idx = np.zeros((length, 1), np.int64)
    val = np.random.normal(0.0, np.sqrt(0.2), length).reshape(length, 1)
    c = np.random.randint(0, 2)
    for t in range(N):
        val[t, 0] = (1.0 - 2 * c) + (val[t, 0] if noisy else 0.0)
    clean = (0.2 if c == 0 else 0.8) if soft else 1.0 - c
    return idx, val, clean, clean + (np.random.normal(0.0, np.sqrt(0.1)) if noisy_target else 0.0)


@fast
def train_two_sequences(T, N, variant, rate, limit, seed):
    """variant 0, 1, 2 = Experiments 3a, 3b, 3c. Returns solved, sequences, share wrong, mean error."""
    np.random.seed(seed)
    noisy, soft = variant == 1, variant == 2
    tolerance = 0.1 if soft else 0.2
    goal = (0.01, 0.04, 0.015)[variant]
    net = new_net(1, 1, 3, 1, 0.1, np.array([-1., -3., -5.]), np.array([-2., -4., -6.]), True, True)
    out = np.zeros((1, 1))
    target = np.zeros((1, 1))
    for n in range(1, limit + 1):
        idx, val, clean, t = two_sequences(T, N, noisy, soft, soft)
        target[0, 0] = t
        run(net, 3, 1, idx, val, target, rate, True, True, out)
        if n % 1000:
            continue
        for tests in (256, 2560):
            wrong, error = 0, 0.0
            for _ in range(tests):
                idx, val, clean, t = two_sequences(T, N, noisy, soft, soft)
                run(net, 3, 1, idx, val, target, 0.0, True, True, out)
                e = abs(out[0, 0] - clean)
                error += e / tests
                wrong += e > tolerance
            if tests == 256 and (wrong > (5 if noisy else 0) or error >= goal):
                break
        else:
            return True, n, wrong / 2560, error
    return False, limit, 1.0, 1.0


@fast
def reber_right(net, blocks, size, text, legal, lengths):
    """Share of steps, and of second-to-last steps, where every legal symbol scores above every illegal one."""
    right = steps = final = 0
    for i in range(len(lengths)):
        T = lengths[i] - 1
        out = np.zeros((T, 7))
        run(net, blocks, size, text[i, :T].copy().reshape(T, 1), np.ones((T, 1)), out.copy(), 0.0, False, True, out)
        for t in range(T):
            low, high = 2.0, -1.0
            for o in range(7):
                if legal[i, t, o]:
                    low = min(low, out[t, o])
                else:
                    high = max(high, out[t, o])
            right += low > high
            steps += 1
            if t == T - 2:
                final += low > high
    return right / steps, final / len(lengths)


@fast
def train_reber(train_set, test_set, blocks, size, rate, limit, seed):
    """Solved when every step of every training and test string is right, checked every 100 strings."""
    text, legal, lengths = train_set
    np.random.seed(seed)
    net = new_net(7, 7, blocks, size, 0.2, np.zeros(0), np.array([-1., -2., -3., -4.])[:blocks], False, True)
    for n in range(1, limit + 1):
        i = np.random.randint(0, len(lengths))
        T = lengths[i] - 1
        target = np.zeros((T, 7))
        for t in range(T):
            target[t, text[i, t + 1]] = 1
        run(net, blocks, size, text[i, :T].copy().reshape(T, 1), np.ones((T, 1)), target, rate, False, True, np.zeros((T, 7)))
        if n % 100 == 0 and reber_right(net, blocks, size, text, legal, lengths)[0] == 1:
            if reber_right(net, blocks, size, *test_set)[0] == 1:
                return True, n, net
    return False, limit, net
