# The page

[`index.html`](index.html) is the whole site, published at **https://vibhuverma17.github.io/nn2llms/**. GitHub Pages serves this folder, so
pushing a change to `main` updates the site.

The GIFs are in [`gifs/`](gifs/). To redraw them, run this from the repo root:

```bash
uv run --with pillow python docs/gifs/make_gifs.py              # all GIFs
uv run --with pillow python docs/gifs/make_gifs.py attention    # just one
```

## Every section

### [Part I: AlexNet → Transformer](https://vibhuverma17.github.io/nn2llms/#part-one)

[Replications](../experiments/nn_to_attention/)

- **0** · [Warm-up: forward and backward](https://vibhuverma17.github.io/nn2llms/#p-tiny)
- **1** · [AlexNet](https://vibhuverma17.github.io/nn2llms/#p-alexnet)
- **2** · [Residuals and normalization](https://vibhuverma17.github.io/nn2llms/#p-deep)
- **3** · [Tokens and embeddings](https://vibhuverma17.github.io/nn2llms/#p-text)
- **4** · [RNNs](https://vibhuverma17.github.io/nn2llms/#p-rnn)
- **5** · [LSTM and GRU](https://vibhuverma17.github.io/nn2llms/#p-lstm)
- **6** · [Bidirectional LSTMs](https://vibhuverma17.github.io/nn2llms/#p-bi)
- **7** · [Seq2seq](https://vibhuverma17.github.io/nn2llms/#p-seq2seq)
- **8** · [Attention](https://vibhuverma17.github.io/nn2llms/#p-attention)
- **9** · [Toward the Transformer](https://vibhuverma17.github.io/nn2llms/#p-bridge)

### [Part II: Embeddings](https://vibhuverma17.github.io/nn2llms/#part-three)

[Replications](../experiments/embeddings/)

- **10** · [word2vec in depth](https://vibhuverma17.github.io/nn2llms/#p-w2v)
- **11** · [BERT](https://vibhuverma17.github.io/nn2llms/#p-bert)
- **12** · [Sentence embeddings](https://vibhuverma17.github.io/nn2llms/#p-sent)
- **13** · [LLM token embeddings](https://vibhuverma17.github.io/nn2llms/#p-tokemb)

### [Part III: Transformer → LLMs → agents](https://vibhuverma17.github.io/nn2llms/#part-two)

- **14** · [Pre-training: GPT, BERT, T5](https://vibhuverma17.github.io/nn2llms/#p-llm)
- **15** · [Scale and in-context learning](https://vibhuverma17.github.io/nn2llms/#p-scale)
- **16** · [Scaling laws](https://vibhuverma17.github.io/nn2llms/#p-laws)
- **17** · [Inside the modern block](https://vibhuverma17.github.io/nn2llms/#p-block)
- **18** · [Generating text](https://vibhuverma17.github.io/nn2llms/#p-generate)
- **19** · [Post-training: RLHF, DPO](https://vibhuverma17.github.io/nn2llms/#p-post)
- **20** · [Reasoning: CoT, R1](https://vibhuverma17.github.io/nn2llms/#p-reason)
- **21** · [How models are judged](https://vibhuverma17.github.io/nn2llms/#p-eval)
- **22** · [Efficient LLMs: LoRA, quantization](https://vibhuverma17.github.io/nn2llms/#p-efficient)
- **23** · [Training and serving at scale](https://vibhuverma17.github.io/nn2llms/#p-systems)
- **24** · [RAG, agents and memory](https://vibhuverma17.github.io/nn2llms/#p-apps)
- **25** · [Today's models and keeping up](https://vibhuverma17.github.io/nn2llms/#p-models)
- **26** · [Agent harnesses](https://vibhuverma17.github.io/nn2llms/#p-harness)
- **27** · [Evals and harness optimization](https://vibhuverma17.github.io/nn2llms/#p-evals)

### [Part IV: Reinforcement learning](https://vibhuverma17.github.io/nn2llms/#part-rl)

- **28** · [The RL problem, bandits](https://vibhuverma17.github.io/nn2llms/#p-rl-basics)
- **29** · [DP, Monte Carlo, TD](https://vibhuverma17.github.io/nn2llms/#p-rl-values)
- **30** · [Deep RL, policy gradients](https://vibhuverma17.github.io/nn2llms/#p-rl-deep)
- **31** · [Modern RL, GRPO, RLVR](https://vibhuverma17.github.io/nn2llms/#p-rl-modern)

### [Part V: Vision, video, physical AI](https://vibhuverma17.github.io/nn2llms/#part-beyond)

- **32** · [Vision models](https://vibhuverma17.github.io/nn2llms/#p-vision)
- **33** · [Video models](https://vibhuverma17.github.io/nn2llms/#p-video)
- **34** · [Physical AI: robotics, world models](https://vibhuverma17.github.io/nn2llms/#p-physical)

### [Part VI: Physics engines and games](https://vibhuverma17.github.io/nn2llms/#part-sim)

- **35** · [Physics engines and simulation](https://vibhuverma17.github.io/nn2llms/#p-physics)
- **36** · [Games and AI](https://vibhuverma17.github.io/nn2llms/#p-games)

### [Part VII: Glossary](https://vibhuverma17.github.io/nn2llms/#part-four)

- **37** · [Glossary](https://vibhuverma17.github.io/nn2llms/#p-glossary)
