# The page

[`index.html`](index.html) is the whole site, published at **https://vibhuverma17.github.io/backprop-to-bots/**. GitHub Pages serves this folder, so
pushing a change to `main` updates the site.

The GIFs are in [`gifs/`](gifs/). To redraw them, run this from the repo root:

```bash
uv run --with pillow python docs/gifs/make_gifs.py              # all GIFs
uv run --with pillow python docs/gifs/make_gifs.py attention    # just one
```

## Every section

### [Part I: AlexNet → Transformer](https://vibhuverma17.github.io/backprop-to-bots/#part-one)

[Replications](../experiments/01_nn_to_attention/)

- **0** · [Warm-up: forward and backward](https://vibhuverma17.github.io/backprop-to-bots/#p-tiny)
- **1** · [AlexNet](https://vibhuverma17.github.io/backprop-to-bots/#p-alexnet)
- **2** · [Residuals and normalization](https://vibhuverma17.github.io/backprop-to-bots/#p-deep)
- **3** · [Tokens and embeddings](https://vibhuverma17.github.io/backprop-to-bots/#p-text)
- **4** · [RNNs](https://vibhuverma17.github.io/backprop-to-bots/#p-rnn)
- **5** · [LSTM and GRU](https://vibhuverma17.github.io/backprop-to-bots/#p-lstm)
- **6** · [Bidirectional LSTMs](https://vibhuverma17.github.io/backprop-to-bots/#p-bi)
- **7** · [Seq2seq](https://vibhuverma17.github.io/backprop-to-bots/#p-seq2seq)
- **8** · [Attention](https://vibhuverma17.github.io/backprop-to-bots/#p-attention)
- **9** · [Toward the Transformer](https://vibhuverma17.github.io/backprop-to-bots/#p-bridge)

### [Part II: Embeddings](https://vibhuverma17.github.io/backprop-to-bots/#part-three)

[Replications](../experiments/02_embeddings/)

- **10** · [word2vec in depth](https://vibhuverma17.github.io/backprop-to-bots/#p-w2v)
- **11** · [BERT](https://vibhuverma17.github.io/backprop-to-bots/#p-bert)
- **12** · [Sentence embeddings](https://vibhuverma17.github.io/backprop-to-bots/#p-sent)
- **13** · [LLM token embeddings](https://vibhuverma17.github.io/backprop-to-bots/#p-tokemb)

### [Part III: Transformer → LLMs → agents](https://vibhuverma17.github.io/backprop-to-bots/#part-two)

- **14** · [Pre-training: GPT, BERT, T5](https://vibhuverma17.github.io/backprop-to-bots/#p-llm)
- **15** · [Scale and in-context learning](https://vibhuverma17.github.io/backprop-to-bots/#p-scale)
- **16** · [Scaling laws](https://vibhuverma17.github.io/backprop-to-bots/#p-laws)
- **17** · [Inside the modern block](https://vibhuverma17.github.io/backprop-to-bots/#p-block)
- **18** · [Generating text](https://vibhuverma17.github.io/backprop-to-bots/#p-generate)
- **19** · [Post-training: RLHF, DPO](https://vibhuverma17.github.io/backprop-to-bots/#p-post)
- **20** · [Reasoning: CoT, R1](https://vibhuverma17.github.io/backprop-to-bots/#p-reason)
- **21** · [How models are judged](https://vibhuverma17.github.io/backprop-to-bots/#p-eval)
- **22** · [Efficient LLMs: LoRA, quantization](https://vibhuverma17.github.io/backprop-to-bots/#p-efficient)
- **23** · [Training and serving at scale](https://vibhuverma17.github.io/backprop-to-bots/#p-systems)
- **24** · [RAG, agents and memory](https://vibhuverma17.github.io/backprop-to-bots/#p-apps)
- **25** · [Today's models and keeping up](https://vibhuverma17.github.io/backprop-to-bots/#p-models)
- **26** · [Agent harnesses](https://vibhuverma17.github.io/backprop-to-bots/#p-harness)
- **27** · [Evals and harness optimization](https://vibhuverma17.github.io/backprop-to-bots/#p-evals)

### [Part IV: Reinforcement learning](https://vibhuverma17.github.io/backprop-to-bots/#part-rl)

- **28** · [The RL problem, bandits](https://vibhuverma17.github.io/backprop-to-bots/#p-rl-basics)
- **29** · [DP, Monte Carlo, TD](https://vibhuverma17.github.io/backprop-to-bots/#p-rl-values)
- **30** · [Deep RL, policy gradients](https://vibhuverma17.github.io/backprop-to-bots/#p-rl-deep)
- **31** · [Modern RL, GRPO, RLVR](https://vibhuverma17.github.io/backprop-to-bots/#p-rl-modern)

### [Part V: Vision, video, physical AI](https://vibhuverma17.github.io/backprop-to-bots/#part-beyond)

- **32** · [Vision models](https://vibhuverma17.github.io/backprop-to-bots/#p-vision)
- **33** · [Video models](https://vibhuverma17.github.io/backprop-to-bots/#p-video)
- **34** · [Physical AI: robotics, world models](https://vibhuverma17.github.io/backprop-to-bots/#p-physical)

### [Part VI: Physics engines and games](https://vibhuverma17.github.io/backprop-to-bots/#part-sim)

- **35** · [Physics engines and simulation](https://vibhuverma17.github.io/backprop-to-bots/#p-physics)
- **36** · [Games and AI](https://vibhuverma17.github.io/backprop-to-bots/#p-games)

### [Part VII: Glossary](https://vibhuverma17.github.io/backprop-to-bots/#part-four)

- **37** · [Glossary](https://vibhuverma17.github.io/backprop-to-bots/#p-glossary)
