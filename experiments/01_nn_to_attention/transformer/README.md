# Transformer replication

Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser & Polosukhin, *Attention Is All You Need*,
NeurIPS 2017. The paper is in `paper/vaswani_2017.pdf`. It removed recurrence entirely: the encoder
and decoder are stacks of multi-head self-attention and feed-forward layers, so every position is
processed in parallel and any two tokens are one attention step apart.

![The Transformer's encoder and decoder sub-layers lighting up in order](../../../docs/gifs/nn_to_attention/transformer.gif)

**Start with the notebook: [`transformer.ipynb`](transformer.ipynb).** It has the whole project in one place, with the results
saved inside, so you can read it without running anything.

**Results so far: [the base model at laptop scale, English→German](results/mac-base/).** A 9.6M-parameter
Transformer reaches **18.5 BLEU** on newstest2014 (paper's 65M base model: 27.3), with a tenth of the
paper's training tokens, and was still improving when it stopped.

**Setup:** Mac mini (Apple M6, 32 GB, MPS). The `mac` preset: 3 layers, d_model 256, 1M of the 4.5M
WMT'14 pairs, 30k steps of ~8k tokens, otherwise the paper's recipe. About 2.3 h of training compute
and 70 min of evaluation, one run.

**In short:** attention alone, with no recurrence, learns to translate from scratch even at a small
scale. Most of the gap to the paper is model size, data and training time.

Where the Transformer sits in the story that leads to LLMs:
[From Neural Networks to LLMs, Agents and Physical AI](https://vibhuverma17.github.io/backprop-to-bots/#p-bridge).
The GIF comes from `docs/gifs/make_gifs.py`.

## Run it

```bash
uv sync
uv run jupyter lab transformer.ipynb
```

It downloads no data, because it translates a small made-up language. You don't need a GPU. It takes 10 to 15 minutes.

The longer runs in [`results/`](results/) came from separate scripts, which are no longer here. They are in the
[git history](https://github.com/vibhuverma17/backprop-to-bots/tree/823d911e5b39c4e39f9f482e448c3ca2566cbb58/experiments/01_nn_to_attention/transformer).

## What is reproduced

- **Table 2:** BLEU on newstest2014 English→German, with the base model at 27.3 and the big model
  at 28.4. The report lists the other systems' numbers for comparison.
- **Table 3:** all 19 variations of the base model, rows (A) to (E) plus `big`: (A) number of heads,
  (B) key size, (C) depth and width, (D) dropout and label smoothing, (E) learned instead of
  sinusoidal positions. Each reports development perplexity per wordpiece, development BLEU and
  parameter count. Two of the paper's claims are checked automatically: single-head attention is
  about 0.9 BLEU worse, and learned positions match sinusoids.

## Differences from the paper

- **Vocabulary:** the paper says "about 37,000" BPE tokens, but its parameter counts suggest nearer
  41k. We use 37k, so our models are 2–4M parameters smaller.
- **BPE implementation:** Hugging Face `tokenizers` on Moses-tokenized text, not the original subword-nmt.
- **Unstated details:** weight initialization (Xavier uniform) and attention-weight dropout (none).
- **Checkpoints and batches:** checkpoints are saved every 1,500 steps, the paper's "10 minutes" at
  0.4 s/step. Large batches use gradient accumulation when one pass doesn't fit in memory.
- **Not reproduced:**
  - English→French: 36M pairs and a 32k word-piece vocabulary need a different data module.
  - English constituency parsing (Table 4): the Penn Treebank WSJ corpus is licensed by the LDC.
