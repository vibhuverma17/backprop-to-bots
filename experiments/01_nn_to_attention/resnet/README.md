# ResNet on CIFAR-10: replication

He, Zhang, Ren & Sun, *Deep Residual Learning for Image Recognition*, 2015
(`paper/resnet_he_2015.pdf`). This project reproduces the paper's CIFAR-10 experiments
(Sec. 4.2, Table 6, Figs. 1, 6 and 7). The ImageNet and detection results are left out,
because they would take weeks on one Mac.

![A residual block: x goes through F and around it on a skip path](../../../docs/gifs/nn_to_attention/residual.gif)

**Start with the notebook: [`resnet.ipynb`](resnet.ipynb).** It has the whole project in one place, with the results
saved inside, so you can read it without running anything.

**Results so far:** [10k-iteration run of plain vs ResNet at 20 and 56 layers](results/short-10k/). The degradation problem is reproduced: plain-56 has 3× plain-20's training error, while ResNet-56 trains as well as ResNet-20.

**The full schedule, ResNet-20 only:** after all 64k steps it reaches **8.08%** test error (paper: 8.75%). The history is in
[`results/full-64k/resnet20`](results/full-64k/resnet20/).

**Setup:** Mac mini (Apple M6, 32 GB, MPS). Full CIFAR-10 and the paper's networks. The four-network
comparison uses 10k of the 64k iterations (learning rate never drops), one run per network, 3–10 minutes per run.

**In short:** adding layers can make a network *harder to train*, not just harder to generalise.
Identity shortcuts remove the problem at no extra parameter cost.

## Run it

```bash
uv sync
uv run jupyter lab resnet.ipynb
```

The first run downloads CIFAR-10, which is 170 MB. Use a machine with an Apple or NVIDIA GPU. It takes under 30 minutes on a Mac mini. The last block can delete the download again.

The longer runs in [`results/`](results/) came from separate scripts, which are no longer here. They are in the
[git history](https://github.com/vibhuverma17/backprop-to-bots/tree/823d911e5b39c4e39f9f482e448c3ca2566cbb58/experiments/01_nn_to_attention/resnet).

## Differences from the paper

- **GPUs:** the paper splits each batch of 128 across two GPUs; here it runs on one.
- **Training error:** the paper doesn't say how its training-error curves were measured. We average
  over the augmented training batches of the last 1,000 iterations.
- **Warm-up:** applied to every network of depth ≥ 110. The paper describes it for ResNet-110
  and says ResNet-1202 was "trained as described above".
