# Part I: AlexNet → Transformer

Replications of the eight main papers in [Part I of the page](https://vibhuverma17.github.io/backprop-to-bots/#part-one). Each entry gives the
paper's idea, then what happened when we ran it on a Mac mini. For Part II, see
[embeddings](../02_embeddings/).

New to backpropagation? Start with the [warm-up](warmup/). It does one forward and backward pass by hand, then
trains a small network with it. ([Notebook](warmup/warmup.ipynb) · [Explained on the page](https://vibhuverma17.github.io/backprop-to-bots/#p-tiny))

## [AlexNet](alexnet/) (Krizhevsky, Sutskever & Hinton, 2012)

![AlexNet architecture, animated layer by layer](../../docs/gifs/nn_to_attention/alexnet.gif)

**Idea:** A big, deep CNN trained on GPUs with ReLU, dropout and data augmentation beats hand-engineered vision features by a wide margin: scale plus data plus compute wins.

**Our result:** On Imagenette (10 ImageNet classes), 18.2% top-1 error against 49.6% for LeNet-5 trained the same way. Dropout and overlapping pooling clearly help; local response normalization and PCA colour noise are too small to show at this scale.

[Notebook](alexnet/alexnet.ipynb) · [Code and full results](alexnet/) · [Explained on the page](https://vibhuverma17.github.io/backprop-to-bots/#p-alexnet)

## [ResNet on CIFAR-10](resnet/) (He, Zhang, Ren & Sun, 2015)

![A residual block: x goes through F and around it on a skip path](../../docs/gifs/nn_to_attention/residual.gif)

**Idea:** Deeper isn't automatically better: a plain 56-layer net trains worse than a 20-layer one, and identity skip connections (F(x) + x) fix it.

**Our result:** In a short run (10k of 64k iterations), training error is 42.9% for plain-56 against 14.1% for plain-20. With shortcuts it is 11.2% and 11.5%. ResNet-20 also ran the full schedule and reached 8.08% test error, against 8.75% in the paper.

[Notebook](resnet/resnet.ipynb) · [Code and full results](resnet/) · [Explained on the page](https://vibhuverma17.github.io/backprop-to-bots/#p-deep)

## [Elman RNN](elman/) (Elman, 1990)

![An RNN unrolled over four words, passing its hidden state forward](../../docs/gifs/nn_to_attention/rnn.gif)

**Idea:** Feeding the hidden state back in gives a network memory, and predicting the next item alone is enough to discover word boundaries and word classes.

**Our result:** XOR over time, letter prediction and word boundaries reproduce. Nouns and verbs separate in the hidden states, but less tidily than in the paper.

[Notebook](elman/elman.ipynb) · [Code and full results](elman/) · [Explained on the page](https://vibhuverma17.github.io/backprop-to-bots/#p-rnn)

## [LSTM](lstm/) (Hochreiter & Schmidhuber, 1997)

![An LSTM cell's gates acting in turn on the cell state](../../docs/gifs/nn_to_attention/lstm.gif)

**Idea:** An additive cell state keeps the error signal from vanishing, so the network can link events more than 1,000 steps apart where a plain RNN fails.

**Our result:** At about 100 steps, temporal order, adding, multiplying and the noisy-signal tasks are solved in every trial, while a plain RNN stays at chance on temporal order. At 1,000 steps the results are mixed: one task holds up (9 of 10 trials), and others are solved in about half the trials or not at all. Embedded Reber does not reproduce (16 of 150 trials).

[Notebook](lstm/lstm.ipynb) · [Code and full results](lstm/) · [Explained on the page](https://vibhuverma17.github.io/backprop-to-bots/#p-lstm)

## [GRU](gru/) (Chung, Gulcehre, Cho & Bengio, 2014)

![A GRU cell: reset gate, candidate, update gate, then the blended new state](../../docs/gifs/nn_to_attention/gru.gif)

**Idea:** The paper finds that at the same parameter budget, gated units beat the tanh RNN, and the simpler GRU holds its own against the LSTM.

**Our result:** On four music collections the GRU has the best test score each time, but the tanh RNN stays close behind. The LSTM looks far worse on two of them until its output layer starts at the note frequencies. Then it matches the GRU.

[Notebook](gru/gru.ipynb) · [Code and full results](gru/) · [Explained on the page](https://vibhuverma17.github.io/backprop-to-bots/#p-lstm)

## [Attention](attention/) (Bahdanau, Cho & Bengio, 2014)

![Attention weights over the source words changing for each output word](../../docs/gifs/nn_to_attention/attention.gif)

**Idea:** Squeezing a sentence into one vector breaks on long inputs; letting the decoder look back at every source word fixes it and learns alignments for free.

**Our result:** English→French at laptop scale: 17.3 BLEU with attention, 4.8 without (paper: 26.75 and 17.82). Only the model without attention collapses on long sentences.

[Notebook](attention/attention.ipynb) · [Code and full results](attention/) · [Explained on the page](https://vibhuverma17.github.io/backprop-to-bots/#p-attention)

## [BiLSTM-CRF](bilstm/) (Huang, Xu & Yu, 2015)

![Forward and backward LSTMs reading a sentence, then concatenated](../../docs/gifs/nn_to_attention/bilstm.gif)

**Idea:** Reading a sentence in both directions gives every word its full context, and a CRF on top that scores the whole tag sequence helps further.

**Our result:** The paper's ranking reproduces on both tasks: BiLSTM-CRF is best, with 93.83 chunking F1 and 86.05 NER F1 (paper: 94.40 and 84.74).

[Notebook](bilstm/bilstm.ipynb) · [Code and full results](bilstm/) · [Explained on the page](https://vibhuverma17.github.io/backprop-to-bots/#p-bi)

## [Transformer](transformer/) (Vaswani et al., 2017)

![The Transformer's encoder and decoder sub-layers lighting up in order](../../docs/gifs/nn_to_attention/transformer.gif)

**Idea:** Recurrence isn't needed: attention alone translates better, trains in parallel, and puts any two tokens one step apart, the design LLMs are built on.

**Our result:** English→German at laptop scale: 18.5 BLEU with 9.6M parameters and a tenth of the paper's training tokens (paper: 27.3 with 65M parameters). It was still improving when it stopped.

[Notebook](transformer/transformer.ipynb) · [Code and full results](transformer/) · [Explained on the page](https://vibhuverma17.github.io/backprop-to-bots/#p-bridge)

## How complete are these?

Only the Elman RNN runs the paper's full setup. The others use less data, less training or fewer
experiments. [COMPLETENESS.md](COMPLETENESS.md) compares each setup with its paper and lists what is
missing.
