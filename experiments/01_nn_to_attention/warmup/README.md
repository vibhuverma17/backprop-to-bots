# Warm-up: one forward and backward pass

This one is not a paper. It is the smallest possible look at how a network learns, and the other notebooks build on it.

**Start with the notebook: [`warmup.ipynb`](warmup.ipynb).** The results are saved inside, so you can read it without
running anything.

- **Two weights, by hand:** the network from [the page](https://vibhuverma17.github.io/backprop-to-bots/#p-tiny), with every number of the forward and backward pass.
- **Three classes:** softmax with cross-entropy, and why its gradient is simply `p − y`.
- **Whole layers:** the backward pass with matrices, checked against PyTorch.
- **Training:** our own backward pass learns to separate three spirals, and PyTorch and Keras end at the same loss.

## Run it

```bash
uv sync
uv run jupyter lab warmup.ipynb
```

It downloads no data. You don't need a GPU. It takes less than a minute.
