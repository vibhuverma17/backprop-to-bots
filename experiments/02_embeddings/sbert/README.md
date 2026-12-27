# Sentence-BERT replication

Reimers & Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*,
arXiv:1908.10084, 2019 (`paper/reimers_2019.pdf`). One BERT encodes each sentence on its own, and the
mean of its token vectors is the sentence embedding. Fine-tuning it as a siamese network on NLI pairs
makes those embeddings good for comparing sentences with cosine similarity.

**Start with the notebook: [`sbert.ipynb`](sbert.ipynb).** It has the whole project in one place, with the results
saved inside, so you can read it without running anything.

**Results so far: [Tables 1 and 2, one seed](results/report.txt).** Training on NLI pairs lifts the
average STS score of BERT's averaged vectors from 52.6 to 73.4 (paper: 74.9). Training on STSb gives
84.3 (paper: 84.7).

**Setup:** M-series Mac mini, GPU, bfloat16, one seed. NLI training took 4.5 h and each STSb run about
7 min. The numbers are in `results/results.json`.

**In short:** BERT's own vectors compare sentences poorly. One epoch of siamese training on NLI fixes
that.

Where Sentence-BERT sits in the story that leads to LLMs:
[From Neural Networks to LLMs, Agents and Physical AI](https://vibhuverma17.github.io/backprop-to-bots/#p-sent).

## Quick start

```bash
uv sync
uv run python run.py baselines   # untrained BERT (mean and [CLS]) and averaged word2vec vectors
uv run python run.py nli         # SBERT-NLI-base: one epoch over SNLI + MultiNLI (4.5 h on an M-series GPU)
uv run python run.py stsb        # Table 2: STSb training, from BERT and from SBERT-NLI (run nli first)
uv run python run.py report
```

## What it reproduces

- **Table 1:** Spearman correlation on STS12-16, STSb and SICK-R for averaged BERT vectors, the [CLS]
  vector and SBERT-NLI-base. Averaged GloVe is replaced by averaged word2vec vectors from the word2vec
  experiment.
- **Table 2:** STSb test after training on STSb with the regression objective, starting from BERT and
  from SBERT-NLI.

## Paper → code

- `sbert/model.py`: mean pooling over BERT's token vectors, and the softmax head on (u, v, |u − v|).
- `sbert/train.py`: the classification objective on NLI (batch 16, learning rate 2e-5, 10% warm-up,
  one epoch) and the cosine regression objective on STSb (4 epochs).
- `sbert/data.py`: SNLI, MultiNLI and the seven STS test sets from Hugging Face.

## Results

Spearman's ρ × 100 between the cosine similarity of the two sentence embeddings and the human score.
One seed.

### Table 1: no STS training data

| Model | STS12 | STS13 | STS14 | STS15 | STS16 | STSb | SICK-R | Avg. |
|---|---|---|---|---|---|---|---|---|
| Avg. BERT embeddings (paper) | 38.78 | 57.98 | 57.98 | 63.15 | 61.06 | 46.35 | 58.40 | 54.81 |
| Avg. BERT embeddings (ours) | 30.89 | 59.90 | 47.73 | 60.30 | 63.75 | 47.27 | 58.65 | 52.64 |
| BERT [CLS] vector (paper) | 20.16 | 30.01 | 20.09 | 36.88 | 38.08 | 16.50 | 42.63 | 29.19 |
| BERT [CLS] vector (ours) | 21.53 | 32.12 | 21.30 | 37.91 | 44.26 | 20.28 | 42.76 | 31.45 |
| SBERT-NLI-base (paper) | 70.97 | 76.53 | 73.19 | 79.09 | 74.30 | 77.03 | 72.91 | 74.89 |
| **SBERT-NLI-base (ours)** | 70.36 | 71.81 | 70.42 | 78.41 | 73.38 | 76.33 | 73.28 | **73.43** |
| Avg. GloVe (paper) | 55.14 | 70.66 | 59.73 | 68.25 | 63.66 | 58.02 | 53.76 | 61.32 |
| Avg. word2vec, text8 (ours, in place of GloVe) | 41.44 | 44.31 | 46.91 | 59.64 | 44.31 | 41.70 | 55.50 | 47.69 |

SBERT-NLI was trained for one epoch on 942,069 SNLI + MultiNLI pairs (58,880 steps of batch 16). Its
STSb dev score climbed quickly and then levelled off: 77.5 after 25k steps, 79.7 at the end.

### Table 2: trained on STSb (4 epochs)

| Model | Paper (mean ± sd of 10 seeds) | Ours (one seed) |
|---|---|---|
| SBERT-STSb-base | 84.67 ± 0.19 | 84.31 |
| SBERT-NLI-STSb-base | 85.35 ± 0.17 | 84.25 |

### The paper's claims

| Claim | Result |
|---|---|
| Averaged BERT embeddings are poor sentence vectors, and the [CLS] vector is worse | Reproduced: 52.6 and 31.5 |
| SBERT-NLI beats averaged BERT by a wide margin | Reproduced: +20.8 points on average |
| SBERT-NLI-base reaches the paper's level | Reproduced: 73.4 vs 74.9 |
| Training on STSb alone gives about 84.7 | Reproduced: 84.3 |
| NLI first, then STSb, beats STSb alone | Not reproduced: 84.25 vs 84.31 |

**Reading the numbers.** On STS12, averaged BERT vectors score below even our small word2vec vectors.
The last claim is within noise here. The paper's gain is 0.7 points over 10 seeds, and we ran one.
