# Embedding benchmarks

Two tests, run on every kind of embedding in Part II: word2vec, BERT, Sentence-BERT and MiniLM, with
keyword search (BM25) as the baseline. Nothing here replicates one paper. The scores are explained in
[Part 14 of the page](https://vibhuverma17.github.io/backprop-to-bots/#p-embq).

**Start with the notebook: [`benchmarks.ipynb`](benchmarks.ipynb).** The results are saved inside, so you can
read it without running anything.

## Results

| Method | STS: agrees with people | SciFact: finds the right paper (nDCG@10) |
|---|---|---|
| BM25 (keyword search) | not used for this | **66.0** (published: 66.5) |
| word2vec, trained here | 28.5 | 31.2 |
| BERT, CLS | 20.3 (published: 16.5) | 2.0 |
| BERT, MEAN | 47.3 (published: 47.3) | 16.7 (published: 13.3) |
| Sentence-BERT | 77.0 (published: 77.0) | 8.9 |
| MiniLM | **82.0** (published: 82.0) | 64.6 (published: 64.5) |

**In short:** good at similarity does not mean good at search. Sentence-BERT is strong on STS but poor on
SciFact. MiniLM and plain keyword search are tied: the gap between them is small enough to be luck.

BERT's SciFact score differs because we cut texts at 256 tokens. With 512 it scores 13.5.

## Run it

```bash
uv sync
uv run jupyter lab benchmarks.ipynb
```

The first run downloads three models and two datasets, about 1 GB. It takes about 5 minutes on a Mac mini.
The last block can delete the download again.

## Where the published scores and data are

- [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) and its [raw results](https://github.com/embeddings-benchmark/results)
- [MTEB paper](https://arxiv.org/abs/2210.07316), [BEIR paper](https://arxiv.org/abs/2104.08663) and [Sentence-BERT paper](https://arxiv.org/abs/1908.10084)
- Data: [STS benchmark](https://huggingface.co/datasets/mteb/stsbenchmark-sts) and [SciFact](https://huggingface.co/datasets/BeIR/scifact)

The Sentence-BERT weights are [`bert-base-nli-mean-tokens`](https://huggingface.co/sentence-transformers/bert-base-nli-mean-tokens),
the model from the paper's time. Its authors now recommend newer ones, and this test shows why.
