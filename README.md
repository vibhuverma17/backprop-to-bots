# backprop-to-bots

One illustrated page tells the story from neural networks to LLMs, agents and physical AI. Small
replications of 11 of the papers behind it come with it, all run on a Mac mini.

**Read the page: [From Neural Networks to LLMs, Agents and Physical AI](https://vibhuverma17.github.io/backprop-to-bots/)**

![The Transformer's encoder and decoder sub-layers lighting up in order](docs/gifs/nn_to_attention/transformer.gif)

## The seven parts

| Part | What it covers | Code |
|---|---|---|
| [I. AlexNet → Transformer](https://vibhuverma17.github.io/backprop-to-bots/#part-one) | CNNs, residuals, RNNs, LSTMs, seq2seq and attention, up to "Attention Is All You Need" | [8 replications](experiments/nn_to_attention/) |
| [II. Embeddings](https://vibhuverma17.github.io/backprop-to-bots/#part-three) | word2vec, BERT, sentence embeddings, LLM token embeddings | [3 replications](experiments/embeddings/) |
| [III. Transformer → LLMs → agents](https://vibhuverma17.github.io/backprop-to-bots/#part-two) | Pre-training, scaling laws, the modern block, post-training, reasoning, evaluation, serving, RAG, agent harnesses, evals | [none yet](experiments/attention_to_llms/) |
| [IV. Reinforcement learning](https://vibhuverma17.github.io/backprop-to-bots/#part-rl) | Bandits, value learning, policy gradients, PPO, GRPO and verifiable rewards | page only |
| [V. Vision, video, physical AI](https://vibhuverma17.github.io/backprop-to-bots/#part-beyond) | Vision Transformers, diffusion, video models, robotics, world models | page only |
| [VI. Physics engines and games](https://vibhuverma17.github.io/backprop-to-bots/#part-sim) | Simulators, sim-to-real, games as AI testbeds | page only |
| [VII. Glossary](https://vibhuverma17.github.io/backprop-to-bots/#part-four) | Every key term in a sentence or two | page only |

[`docs/`](docs/) lists every section with a direct link.

## Replications

Most are scaled down to run in hours on one machine, so read the comparison within each row, not the
gap to the paper's headline number. Each project's README has the setup, the full results and what
differs from the paper.

| Paper | Main result here | In the paper |
|---|---|---|
| **Part I** | | |
| [AlexNet](experiments/nn_to_attention/alexnet/) (2012) | 18.2% top-1 error on Imagenette, against 49.6% for LeNet-5 | Not comparable: trained on ImageNet |
| [ResNet](experiments/nn_to_attention/resnet/) (2015) | Plain-56 has 3× the training error of plain-20; ResNet-56 trains as well as ResNet-20 | Same effect |
| [Elman RNN](experiments/nn_to_attention/elman/) (1990) | Word boundaries emerge from next-letter prediction; nouns and verbs separate | Same, with a tidier word tree |
| [LSTM](experiments/nn_to_attention/lstm/) (1997) | 0 of 2,560 wrong on temporal order, where a plain RNN fails; embedded Reber did not reproduce | 1 of 2,560 wrong; Reber solved |
| [GRU](experiments/nn_to_attention/gru/) (2014) | Test NLL 8.49 on JSB Chorales, a near-tie with LSTM (8.53) and tanh (8.54) | 8.54, 8.67 and 9.10 |
| [Attention](experiments/nn_to_attention/attention/) (2014) | 17.3 BLEU with attention, 4.8 without | 26.75 and 17.82 |
| [BiLSTM-CRF](experiments/nn_to_attention/bilstm/) (2015) | 93.83 chunking F1, 86.05 NER F1 | 94.40 and 84.74 |
| [Transformer](experiments/nn_to_attention/transformer/) (2017) | 18.5 BLEU with 9.6M parameters | 27.3 with 65M |
| **Part II** | | |
| [word2vec](experiments/embeddings/word2vec/) (2013) | 24.0% on word analogies, trained on 17M words | 61% on about 50× more text |
| [BERT](experiments/embeddings/bert/) (2018) | 92.8 on SST-2 dev; 82.0 without pre-training | 92.7 |
| [Sentence-BERT](experiments/embeddings/sbert/) (2019) | 73.4 average on STS, up from 52.6 before NLI training | 74.9, up from 54.8 |

## Run one

Every project is self-contained and uses [uv](https://docs.astral.sh/uv/). For example, the smallest:

```bash
cd experiments/nn_to_attention/elman
uv sync
uv run python run.py reproduce    # about 30 seconds on a CPU
uv run python run.py report
```

The others follow the same pattern. Each project's README has its commands, run times and downloads.
The page has the same commands in its "Run it yourself" boxes.

## Layout

- [`docs/`](docs/): the page (`index.html`), its GIFs and the script that draws them. GitHub Pages serves this folder.
- [`experiments/`](experiments/): one folder per part, one project per paper, each with its code, paper and results.
