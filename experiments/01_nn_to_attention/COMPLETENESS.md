# How complete each replication is

This compares the setup we ran with the setup in each paper. It covers what was run, not how close
the scores came. The results are in each project's README.

- **Full:** all of the paper's experiments, at the paper's size.
- **Partial:** the paper's model and training, on only some of its experiments.
- **Shortened:** the paper's data and models, with less training and fewer networks.
- **Scaled down:** less data than the paper. The model or the training is usually smaller too.

## At a glance

| Paper | Setup | Data | Model | Training | Experiments |
|---|---|---|---|---|---|
| [AlexNet](alexnet/) | **Scaled down** | 9,469 of 1.28M images, 10 of 1,000 classes | Same, with 10 outputs | 55 of 90 epochs | Main result and all 5 ablations |
| [ResNet](resnet/) | **Shortened** | Full CIFAR-10 | Same | 10k of 64k steps. ResNet-20 also ran all 64k | 4 of the CIFAR-10 networks |
| [Elman RNN](elman/) | **Full** | Same tasks, partly reconstructed | Same | Same | 4 of 4 |
| [LSTM](lstm/) | **Partial** | Same generated tasks | Same | At most 3M sequences per trial | All 6, with 10–30 trials. 2a and 2b were never solved |
| [GRU](gru/) | **Partial** | 4 of 6 datasets | Same unit counts | Same, with all 10 learning rates, at most 200 epochs | 3 of 3 units |
| [Attention](attention/) | **Scaled down** | 1M sentence pairs, against 348M words | Hidden size 256 instead of 1,000 | 6 hours instead of about 5 days | 2 of 4 models |
| [BiLSTM-CRF](bilstm/) | **Partial** | 2 of 3 datasets, both in full | Same | Same | Table 3 without POS tagging |
| [Transformer](transformer/) | **Scaled down** | 0.98M of 4.5M pairs | 9.6M parameters instead of 65M | About a tenth of the tokens | Base model on 1 of 3 tasks |

Most of our results come from a single run. AlexNet's main recipe has 4 seeds, and the LSTM tasks
have 10–30 trials.

## What is missing, and why

| Paper | Not run | Why |
|---|---|---|
| AlexNet | The full ILSVRC-2012 training | 150 GB of data and weeks on one Mac. The code supports it. |
| | ILSVRC-2010, the Fall 2009 and Fall 2011 results, CIFAR-10 | Different datasets, or details the paper doesn't give |
| ResNet | The full 64k steps, for all but ResNet-20 | Time. The other runs stop at 10k steps, before the learning rate drops. |
| | Depths 32, 44, 110 and 1202 | Time. The code supports them. |
| | ImageNet and object detection | Weeks on one Mac |
| Elman RNN | Nothing | The learning rate, starting weights and some word lists are our assumptions, because the paper doesn't give them. |
| LSTM | Trials beyond 3M sequences (1M for experiment 2c) | Time |
| | Weight updates inside each sequence | We update once per sequence. |
| GRU | Ubisoft A and B | Never released |
| Attention | The two 30-word models | Another 12 hours. The code supports them. |
| | RNNsearch-50 trained until it stops improving | Time |
| | The paper's selected training data | Its download page is offline, so we sample the full corpus. |
| BiLSTM-CRF | POS tagging | The Penn Treebank needs a paid licence |
| | Table 2, with hand-made features | Not implemented |
| Transformer | The full-size base and big models | They need a rented GPU. The code supports them. |
| | The Table 3 variations at full size | Time. The notebook tries 7 of them on a small made-up language. |
| | English→French | Needs a different data module |
| | Parsing | The Penn Treebank needs a paid licence |
