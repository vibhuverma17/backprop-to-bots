# LSTM replication

Hochreiter & Schmidhuber, *Long Short-Term Memory*, Neural Computation 9(8), 1735–1780, 1997.
The paper is in `paper/hochreiter_schmidhuber_1997.pdf`. The original LSTM: memory cells whose state
is updated by addition (the "constant error carousel"), so error can flow back over 1,000 steps
without vanishing.

![An LSTM cell's gates acting in turn on the cell state](../../../docs/gifs/nn_to_attention/lstm.gif)

**Start with the notebook: [`lstm.ipynb`](lstm.ipynb).** It has the whole project in one place, with the results
saved inside, so you can read it without running anything.

The notebook runs all of the paper's experiments except 2a and 2b, with 10 to 30 trials each. The
results below are from an earlier, shorter run of three of them.

**The first run: [Reber, adding and temporal order, short trials](results/short/).** On temporal
order the LSTM is perfect in 3 of 3 trials (0 wrong of 2,560) and the plain RNN gets every sequence
wrong. On the 100-step adding problem the LSTM makes 3–8 errors in 2,560 against the plain RNN's
2,157. Embedded Reber does not reproduce (0 of 3): without a forget gate the cell state drifts until
the error signal can't get through.

**Setup:** Mac mini (Apple M6, 32 GB), CPU. The paper's networks and training on Exps. 1, 4 (T = 100)
and 6a, 2–3 trials per task instead of 10–30, and at most 300k sequences per trial. About 2.5 h in all.

**In short:** an additive cell state lets error flow back across 100 steps where a plain RNN learns
nothing. The 1997 cell without a forget gate is fragile, though: its state can drift until it stops
learning.

Where the LSTM sits in the story that leads to LLMs:
[From Neural Networks to LLMs, Agents and Physical AI](https://vibhuverma17.github.io/backprop-to-bots/#p-lstm).
The GIF comes from `docs/gifs/make_gifs.py`.

## Run it

```bash
uv sync
uv run jupyter lab lstm.ipynb
```

It downloads no data. You don't need a GPU. It takes about 5 minutes.

The longer runs in [`results/`](results/) came from separate scripts, which are no longer here. They are in the
[git history](https://github.com/vibhuverma17/backprop-to-bots/tree/823d911e5b39c4e39f9f482e448c3ca2566cbb58/experiments/01_nn_to_attention/lstm).

## What is reproduced

| Experiment | Task | Paper (Tables 1, 7, 9) |
|---|---|---|
| `reber`, `reber-4x1` | Exp. 1: predict the next symbol of the embedded Reber grammar | solved in 100% of trials after 8,440 (3×2 cells, lr 0.5) / 39,740 (4×1, lr 0.1) sequences |
| `adding-100`, `-500`, `-1000` | Exp. 4: add two marked real numbers in a sequence of 100–1,100 steps | ≤1 wrong of 2,560 test sequences; 74,000 / 209,000 / 853,000 training sequences |
| `order-6a`, `order-6b` | Exp. 6: classify by the order of 2 or 3 widely separated symbols | 1 and 2 wrong of 2,560; 31,390 and 571,100 sequences |
| `adding-100-rnn`, `order-6a-rnn` | Control: the same tasks for a plain tanh RNN with full backprop through time | the paper: no earlier recurrent net solved them |

## Differences from the paper

- **Update rule:** one weight update per sequence (plain gradient descent on squared error), while
  the paper updates online inside each sequence.
- **4×1 Reber model:** the paper gives output-gate biases −1, −2, −3 for three blocks; the fourth
  (−4) is an assumption.
- **Trial counts:** the paper averages 10–30 trials. The first run here has 2–3.
