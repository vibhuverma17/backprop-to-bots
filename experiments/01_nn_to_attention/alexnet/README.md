# AlexNet replication

Krizhevsky, Sutskever & Hinton, *ImageNet Classification with Deep Convolutional Neural
Networks*, NeurIPS 2012. The paper is in `paper/alexnet_krizhevsky_2012.pdf`.

![AlexNet architecture, animated layer by layer](../../../docs/gifs/nn_to_attention/alexnet.gif)

Where AlexNet sits in the story that leads to LLMs:
[From Neural Networks to LLMs, Agents and Physical AI](https://vibhuverma17.github.io/backprop-to-bots/).
The GIF comes from `docs/gifs/make_gifs.py`.

**Start with the notebook: [`alexnet.ipynb`](alexnet.ipynb).** It has the whole project in one place, with the results
saved inside, so you can read it without running anything.

**Results so far: [every experiment on smaller data](results/imagenette/).** We ran the paper's
recipe on Imagenette (10 ImageNet classes, 9.5k training images) instead of ILSVRC-2012
(1,000 classes, 1.28M images), which needs a 150 GB download and weeks on one Mac. The absolute
errors aren't comparable with the paper's, so we compare differences:

- **The recipe beats LeNet-5 by a wide margin:** 18.2% top-1 error against 49.6% for LeNet-5 trained
  on the same images with the same optimizer. LeNet-5 is too small to fit even the training set.
- **Holds:** the two-GPU layout (+2.6 points without it), overlapping pooling (+3.2), dropout
  (+1.9; without it the net reaches 99% training accuracy but only 78% on validation), averaging
  networks (4 nets: 17.6%, 1.0 below a single one) and the 10-patch test (0.6–1.7 points better).
- **Not resolved:** LRN helps by 0.6, inside run-to-run noise (±0.4). PCA colour noise shows no
  effect (0.1).
- **The paper's initialisation sometimes never starts learning:** 3 of 12 AlexNet starts stayed at
  chance, which the paper does not mention.

**Setup:** Mac mini (Apple M6, 32 GB, MPS). Imagenette, the paper's architecture and recipe, 55
epochs instead of 90, one run per ablation (plus 4 seeds of the main recipe), 40–100 minutes per run.

**In short:** scale plus a few tricks wins. A big ReLU CNN with dropout beats the CNN that came
before it by 31 points. Dropout and overlapping pooling clearly help, while LRN and PCA colour noise
are too small to show at this scale.

## Run it

```bash
uv sync
uv run jupyter lab alexnet.ipynb
```

The first run downloads Imagenette, 330 MB of photos from ten ImageNet classes. Use a machine with an Apple or NVIDIA GPU. It takes under 45 minutes on a Mac mini. The last block can delete the download again.

The longer runs in [`results/`](results/) came from separate scripts, which are no longer here. They are in the
[git history](https://github.com/vibhuverma17/backprop-to-bots/tree/823d911e5b39c4e39f9f482e448c3ca2566cbb58/experiments/01_nn_to_attention/alexnet).

## Differences from the paper

- **Input size:** the paper says 224x224 inputs, but 224 with no padding doesn't give its 55x55
  conv1 maps. We pad conv1 by 2 pixels, which gives both.
- **Learning rate:** the paper lowered it by hand. We divide by 10 after 5 epochs without
  improvement, the paper's stated rule automated.
- **Image resizing:** the resampling filter isn't stated. We use bicubic.

## Experiments

| Run | Change | Paper result it checks |
|---|---|---|
| `main` | none | Table 2, 1 CNN: 40.7 / 18.2 |
| `seed1`–`seed4` | random seed | Table 2, 5 CNNs (with `main`): 38.1 / 16.4 |
| `one_gpu` | half the kernels, no grouping | Sec. 3.2: −1.7 / −1.2 |
| `no_lrn` | no LRN | Sec. 3.3: −1.4 / −1.2 |
| `no_overlap` | pool z=2 | Sec. 3.4: −0.4 / −0.3 |
| `no_pca` | no colour noise | Sec. 4.1: over 1% top-1 |
| `no_dropout` | no dropout | Sec. 4.2: overfitting, no number given |

These results can't be reproduced:

- ILSVRC-2012 test set results (labels never released)
- Models pre-trained on the 15M-image Fall 2011 release
- ILSVRC-2010 results (a different dataset)
- The Fall 2009 result (the authors' own split)
- The CIFAR-10 networks (architecture not given)
