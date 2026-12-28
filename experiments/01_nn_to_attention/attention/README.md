# Attention replication

Bahdanau, Cho & Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate*,
ICLR 2015 (arXiv 2014). The paper is in `paper/bahdanau_2014.pdf`. It introduced attention: instead
of squeezing a source sentence into one vector, the decoder takes a fresh weighted average of all
the encoder's states at every step.

![Attention weights over the source words changing for each output word](../../../docs/gifs/nn_to_attention/attention.gif)

**Start with the notebook: [`attention.ipynb`](attention.ipynb).** It has the whole project in one place, with the results
saved inside, so you can read it without running anything.

**Results so far: [RNNencdec-50 vs RNNsearch-50 at laptop scale, English→French](results/mac-50/).**
With the same size, data and 6-hour budget, RNNsearch reaches **17.3 BLEU** against the encoder–decoder's
**4.8** (paper: 26.75 vs 17.82). The encoder–decoder falls 4× from short to long sentences, while
RNNsearch stays flat.

**Setup:** Mac mini (Apple M6, 32 GB, MPS). The `mac` preset: hidden size 256, a 20k vocabulary,
1M of the WMT'14 pairs, sentences up to 50 words. Two models at 6 h each, then about 15 min of
evaluation, one run.

**In short:** the fixed-length sentence vector is the bottleneck. Attention removes it, and the model
learns word alignments with no one telling it what they are.

Where attention sits in the story that leads to LLMs:
[From Neural Networks to LLMs, Agents and Physical AI](https://vibhuverma17.github.io/backprop-to-bots/#p-attention).
The GIF comes from `docs/gifs/make_gifs.py`.

## Run it

```bash
uv sync
uv run jupyter lab attention.ipynb
```

It downloads no data, because it translates a small made-up language. You don't need a GPU. It takes about 8 minutes.

The longer runs in [`results/`](results/) came from separate scripts, which are no longer here. They are in the
[git history](https://github.com/vibhuverma17/backprop-to-bots/tree/823d911e5b39c4e39f9f482e448c3ca2566cbb58/experiments/01_nn_to_attention/attention).

## What is reproduced

English→French on WMT'14, evaluated on newstest2014 (3,003 sentences), for four models:

| Model | Paper BLEU, all | Paper BLEU, no UNK |
|---|---|---|
| RNNencdec-30 | 13.93 | 24.19 |
| RNNsearch-30 | 21.50 | 31.44 |
| RNNencdec-50 | 17.82 | 26.71 |
| RNNsearch-50 | **26.75** | **34.16** |

It also reproduces two figures:
- **Fig. 2, BLEU vs. sentence length:** the encoder–decoder collapses on long sentences; RNNsearch-50 doesn't.
- **Fig. 3, alignment heatmaps:** which source words each output word attended to.

## Differences from the paper

- **Training data:** the paper uses a 348M-word subset picked by Axelrod et al.'s data selection,
  hosted on a LIUM page that's offline. We sample the full WMT'14 corpus instead.
- **Validation set:** newstest2013 only (the paper adds 2012).
- **Beam search:** the beam size isn't stated, so 12 is assumed (GroundHog's default). Finished
  hypotheses are ranked by log-probability per word.
- **RNNsearch-50\*** (trained until the dev set stopped improving) was not run.
- **Moses** (phrase-based statistical translation) comes from outside the paper's methods, so it isn't rerun.
