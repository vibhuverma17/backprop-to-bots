# GRU replication

Chung, Gulcehre, Cho & Bengio, *Empirical Evaluation of Gated Recurrent Neural Networks on Sequence
Modeling*, arXiv:1412.3555, 2014. The paper is in `paper/chung_2014.pdf`. It is the standard comparison
of the tanh RNN, the LSTM and the GRU (Cho et al., 2014) at equal parameter budgets.

This paper stands in for Cho et al. (2014), the paper that introduced the GRU: Cho's only
experiments are statistical machine translation scored with Moses, which cannot be replicated
from the paper alone.

![A GRU cell: reset gate, candidate, update gate, then the blended new state](../../../docs/gifs/nn_to_attention/gru.gif)

**Start with the notebook: [`gru.ipynb`](gru.ipynb).** It has the whole project in one place, with the results
saved inside, so you can read it without running anything.

The notebook covers four music collections. The results below are from the first run, on one of them.

**The first run: [tanh vs LSTM vs GRU on JSB Chorales, one run](results/jsb/).** GRU is best
(test NLL 8.49; paper 8.54), but LSTM (8.53) and tanh (8.54) are within noise of it. Our tanh RNN is
much stronger than the paper's (9.10), so the gap the paper reports doesn't show on this dataset.

**Setup:** Mac mini (Apple M6, 32 GB), CPU. JSB Chorales only, the paper's three units, training and 10-learning-rate search, seed 0, about an hour for
all 30 runs.

**In short:** on short music sequences, gating buys little: all three units reach the same NLL at
their best learning rate. The GRU matches the LSTM with fewer gates, and gated units need a
well-chosen learning rate far more than the plain RNN does.

Where the GRU sits in the story that leads to LLMs:
[From Neural Networks to LLMs, Agents and Physical AI](https://vibhuverma17.github.io/backprop-to-bots/#p-lstm).
The GIF comes from `docs/gifs/make_gifs.py`.

## Run it

```bash
uv sync
uv run jupyter lab gru.ipynb
```

The first run downloads JSB Chorales, a small music dataset. You don't need a GPU. It takes about 8 minutes. The last block can delete the download again.

The longer runs in [`results/`](results/) came from separate scripts, which are no longer here. They are in the
[git history](https://github.com/vibhuverma17/backprop-to-bots/tree/823d911e5b39c4e39f9f482e448c3ca2566cbb58/experiments/01_nn_to_attention/gru).

## What is reproduced

Polyphonic music modeling on **JSB Chorales** (Boulanger-Lewandowski et al. 2012 split, quarter
notes, 88-note piano roll): average negative log-likelihood per time step for the three units.

| Unit | Units (Table 1) | Paper JSB train / test (Table 2) |
|---|---|---|
| tanh | 100 | 8.82 / 9.10 |
| LSTM | 36 | 8.15 / 8.67 |
| GRU | 46 | **6.94 / 8.54** (best) |

## Differences from the paper

- **Other datasets:** Nottingham, MuseData and Piano-midi are in the notebook, from a public copy of
  the data. The Ubisoft speech sets were never released. The report lists all their paper numbers.
- **Parameter counts:** with the paper's unit counts on an 88-note roll, our models have 27.8k
  (tanh), 21.4k (LSTM) and 22.8k (GRU) parameters, against the paper's ≈20k each. The paper's input
  sizes (93–108) don't match the standard data either, so it likely encoded the notes differently.
- **Unstated settings:** batch size (we use one sequence per update), RMSProp decay (0.9) and the
  early-stopping patience (20 epochs).
