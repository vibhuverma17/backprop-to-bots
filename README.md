# backprop-to-bots

How AI got from neural networks to LLMs, agents and robots, told on one illustrated page.

**[Read the page](https://vibhuverma17.github.io/backprop-to-bots/)**

![The Transformer's encoder and decoder sub-layers lighting up in order](docs/gifs/nn_to_attention/transformer.gif)

The repo also has small replications of 11 papers from the story, from Elman's 1990 RNN to
Sentence-BERT. All of them ran on a Mac mini.

## Run one

Install [uv](https://docs.astral.sh/uv/), then start with the smallest. It takes about 30 seconds.

```bash
git clone https://github.com/vibhuverma17/backprop-to-bots.git
cd backprop-to-bots/experiments/nn_to_attention/elman
uv sync
uv run python run.py reproduce
```

Each project's README has its commands, results and differences from the paper.

## What's inside

- [`docs/`](docs/): the page and its animations
- [`experiments/`](experiments/): the replications, one folder per paper
