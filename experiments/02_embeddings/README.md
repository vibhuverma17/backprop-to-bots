# Part II: embeddings

Replications of three papers in [Part II of the page](https://vibhuverma17.github.io/backprop-to-bots/#part-three), all run on a Mac mini. For the
papers before them, see [Part I](../01_nn_to_attention/).

## [word2vec](word2vec/) (Mikolov et al., 2013)

**Idea:** learn a vector for each word by predicting its neighbours; similar words end up close
together, and some relations become directions.

**Our result:** the best run gets 24.0% on word analogies, against the paper's 61% on about 50× more
text. The training tricks reproduce. Subsampling makes training 1.7× faster, and 15 negative samples
beat 5. Skip-gram's lead on semantic questions does not.

[Notebook](word2vec/word2vec.ipynb) · [Code and full results](word2vec/) · [Explained on the page](https://vibhuverma17.github.io/backprop-to-bots/#p-w2v)

## [BERT](bert/) (Devlin et al., 2018)

**Idea:** pre-train an encoder on masked words, so each token's vector depends on its whole sentence,
then fine-tune it for each task.

**Our result:** starting from the released weights, fine-tuning matches the paper's dev scores (SST-2:
92.8 against 92.7). The same network without pre-training loses 11–12 points. For NER, frozen features
come within a point of fine-tuning (94.4 against 95.2 F1). After only 1,500 SQuAD questions, it
gives exactly the right answer to 53% of new ones.

[Notebook](bert/bert.ipynb) · [Code and full results](bert/) · [Explained on the page](https://vibhuverma17.github.io/backprop-to-bots/#p-bert)

## [Sentence-BERT](sbert/) (Reimers & Gurevych, 2019)

**Idea:** fine-tune BERT on sentence pairs so that one vector per sentence can be compared with cosine
similarity.

**Our result:** training on NLI pairs lifts the average STS score of BERT's averaged vectors from 52.6
to 73.4 (paper: 74.9). Training on STSb gives 84.3 (paper: 84.7). A small test on 500 pairs
ranks the kinds of pooling as the paper does: MEAN 81.0, CLS 77.2, MAX 65.3.

[Notebook](sbert/sbert.ipynb) · [Code and full results](sbert/) · [Explained on the page](https://vibhuverma17.github.io/backprop-to-bots/#p-sent)

## [Benchmarks](benchmarks/): which embeddings are any good?

**Idea:** run the same two tests on all of the above: do the similarities match what people think (STS),
and does search find the right paper (SciFact, from BEIR)?

**Our result:** good at similarity does not mean good at search. Sentence-BERT scores 77.0 on STS but only
8.9 on SciFact. MiniLM, a small newer model, does well on both (82.0 and 64.6), and plain keyword search
ties with it on SciFact (66.0). Our scores for MiniLM match the published ones.

[Notebook](benchmarks/benchmarks.ipynb) · [Code and results](benchmarks/) · [Explained on the page](https://vibhuverma17.github.io/backprop-to-bots/#p-embq)

## Papers without an experiment

| Paper | Why no experiment |
|---|---|
| RoBERTa (Liu et al., 2019) | It is BERT retrained with more data and compute, so there is no new idea to replicate at our scale. |
| Matryoshka (Kusupati et al., 2022) | It needs large models and a lot of data to train, beyond a Mac mini. |
| E5-Mistral (Wang et al., 2024) | It fine-tunes a 7B-parameter LLM, far too big to run here. Part 13 may get a small look at GPT-2's embedding table instead. |
