# backprop-to-bots

How AI got from neural networks to LLMs, agents and robots, told on one illustrated page.

**[Read the page](https://vibhuverma17.github.io/backprop-to-bots/)**

The repo also has small replications of 11 papers from the story, from Elman's 1990 RNN to
Sentence-BERT. All of them ran on a Mac mini.

## Run one

Install [uv](https://docs.astral.sh/uv/), then start with the warm-up: one forward and backward pass by hand.

```bash
git clone https://github.com/vibhuverma17/backprop-to-bots.git
cd backprop-to-bots/experiments/01_nn_to_attention/warmup
uv sync
uv run jupyter lab warmup.ipynb
```

Every project is a notebook with the results saved inside, so you can also just read them on
GitHub. Each project's README has its commands and differences from the paper.

## What's inside

- [`docs/`](docs/): the page and its animations
- [`experiments/`](experiments/): the replications, one folder per paper, and a warm-up
