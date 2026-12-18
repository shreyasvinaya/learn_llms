# M20 · Frontier and Emerging Architectures

> Your 30-40B model will almost certainly use the standard decoder recipe, but you will be pitched looped transformers, latent reasoning, diffusion LMs and test-time-training memory every month; this lesson teaches how each works, what it buys and costs, and how to tell an idea proven at scale from one that has only been shown at 1B parameters.

## Learning goals

- You can write the recurrent-depth forward pass (prelude, weight-shared core with input injection, coda), and compute its parameter count, FLOPs per token and KV-cache size as functions of the loop count $r$.
- You can explain how Ouro's exit gate and entropy-regularized objective, and Mixture-of-Recursions' router, give each token its own depth.
- You can contrast latent reasoning (Coconut, recurrent depth) with token chain-of-thought on bandwidth, training cost, parallelism, RL compatibility and monitorability.
- You can derive the masked-diffusion training loss, describe parallel unmasking with remasking, and estimate when a diffusion LM decodes faster than an autoregressive one.
- You can explain test-time-training layers and Titans' surprise-driven memory as "the hidden state is a model trained by gradient descent while reading."
- You can place late-fusion adapters, early-fusion discrete tokens and hybrid continuous/discrete designs on one map of native multimodality.
- You can judge a new architecture paper by its evidence level and decide what, if anything, to adopt for a 30-40B build.

## Watch first

- [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://www.youtube.com/watch?v=tONsqY7gXAU) — AutoML Seminars (speaker Jonas Geiping), ~42 min. The first author explains the prelude/core/coda design, why the input is re-injected every loop, and how compute per token scales with the loop count. Watch for the plot of accuracy vs loop count per task type.
- [Training large language models to reason in a continuous latent space – COCONUT Paper explained](https://www.youtube.com/watch?v=mhKC3Avqy2E) — AI Coffee Break with Letitia, ~10 min. A short, precise walk through continuous thoughts and the training curriculum. Watch for why the curriculum is needed.
- [Mercury: Ultra-Fast Diffusion LLMs — Stefano Ermon, CEO Inception Labs](https://www.youtube.com/watch?v=2fDBeMu6xjk) — Latent Space, ~28 min. A co-inventor of score-based diffusion on why diffusion LMs are fast and where they still lag. Watch for the GPU-utilization argument; it is the same one we derive below.
- [Titans: Learning to Memorize at Test Time (Paper Analysis)](https://www.youtube.com/watch?v=v67plFw1nMw) — Yannic Kilcher, ~33 min. A critical reading of the Titans memory module. Watch for the link between "surprise" and the gradient of an associative-memory loss.

## What the standard recipe fixes in place

The decoder-only transformer of M07 and M10 makes four choices that every idea in this lesson tries to relax.

1. **Fixed compute per token.** Every token passes through the same $L$ layers. An easy token ("the") and a hard one (the next digit of a long multiplication) get the same FLOPs. Reasoning models (M17) get more compute only by writing more tokens.
2. **Serial generation.** One forward pass makes one token. At small batch, decoding reads all the weights from GPU memory for each token, so it is bound by memory bandwidth, not by arithmetic (M18).
3. **Memory is the KV cache.** Everything the model "remembers" about the context is the stored keys and values. It grows linearly with context length; the weights never change at inference.
4. **Text first.** Other modalities usually enter through an adapter bolted onto a text model.

The table below maps each idea to the constraint it attacks.

| Idea | Constraint relaxed | Main cost |
|---|---|---|
| Looped / recurrent-depth transformer | fixed compute per token | more FLOPs and KV cache per token; training stability |
| Latent reasoning (Coconut) | reasoning must be written as tokens | serial training; hard to supervise and inspect |
| Diffusion LM | serial generation | weaker on some reasoning; caching is harder |
| Test-time training / Titans | fixed, linear-growing memory | complex kernels; unproven at scale |
| Native multimodality | text-first design | tokenizer quality; much more data and compute |

## Looped and recurrent-depth transformers

### Weight sharing and the Universal Transformer

**Intuition.** A transformer layer is a function that refines the residual stream. If refinement is useful, why not apply the *same* layer many times, like an iterative solver? You get more computation without more parameters, and you can choose the number of iterations at inference.

Let $h^{(0)} \in \mathbb{R}^{N \times d}$ be the embedded sequence ($N$ tokens, model width $d$) and $B_\theta$ a transformer block with parameters $\theta$. A standard model applies $L$ different blocks:

$$
h^{(\ell)} = B_{\theta_\ell}\big(h^{(\ell-1)}\big), \quad \ell = 1, \dots, L .
$$

A looped (weight-shared) model applies one block, or a short stack of blocks, $r$ times:

$$
h^{(t)} = B_{\theta}\big(h^{(t-1)}\big), \quad t = 1, \dots, r .
$$

Parameters are those of one block; FLOPs are those of $r$ blocks. The **Universal Transformer** (Dehghani et al., 2018) did exactly this and added **Adaptive Computation Time (ACT)**: a per-position halting unit outputs a probability at each step, and a position stops updating once its accumulated halting probability passes a threshold. The paper reports that UTs beat standard transformers on algorithmic tasks and LAMBADA, and that the halting mechanism helped. ALBERT (2019) used cross-layer sharing to cut BERT's parameters. Neither became the default for large LMs: at a fixed parameter budget, sharing wins, but at a fixed *compute* budget a model with distinct layers was usually better, and compute is what you pay for in pretraining.

Two things changed in 2025. Reasoning made extra test-time compute valuable, and new papers showed how to train looped models stably at billions of parameters on hundreds of billions to trillions of tokens.

### Recurrent depth with input injection (Huginn)

Geiping et al. (2025, "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach") built **Huginn-0125**, a 3.5B-parameter model trained on about 800B tokens. Its layout has three parts:

- a **prelude** $P$ (2 layers) that embeds the input once: $e = P(x)$;
- a **core** recurrent block $R$ (4 layers) applied $r$ times to a latent state $s$;
- a **coda** $C$ (2 layers) plus the output head that turns the final state into logits.

$$
e = P(x), \qquad s_0 \sim \mathcal{N}(0, \sigma^2 I), \qquad s_i = R(e, s_{i-1}) \;\; (i = 1,\dots,r), \qquad p = C(s_r).
$$

Inside $R$, an **adapter** first merges the state with the input embedding: $R(e, s) = \text{Blocks}\big(A [s; e]\big)$, where $[s; e] \in \mathbb{R}^{2d}$ is the concatenation and $A \in \mathbb{R}^{d \times 2d}$ is a learned matrix. Three design choices matter:

- **Input injection.** $e$ enters at every iteration, so the state cannot "forget" the question after many loops. The paper reports concatenation worked best at scale; addition $s + e$ was fine at small scale.
- **Random initial state.** $s_0$ is noise, not zeros, so the model learns a map that converges from any start rather than one tuned to a single trajectory. (At scale they use a truncated normal with variance $2/5$.)
- **Random loop count in training.** Each step samples $r$ from a heavy-tailed log-normal Poisson: $\tau \sim \mathcal{N}(\log \bar r - \tfrac{1}{2}\sigma^2, \sigma)$, $r = \text{Poisson}(e^\tau) + 1$, with mean $\bar r = 32$ and $\sigma = 1/2$. The model sees short and very long loops, so it learns to keep improving or stay stable as $r$ grows.

Backpropagating through 32+ iterations would need activation memory for every iteration. Huginn uses **truncated backpropagation**: only the last $k = 8$ iterations receive gradients; earlier ones run under `no_grad`. Training memory is then fixed at $k$ core steps whatever $r$ is, and the prelude still learns because $e$ is injected into those last $k$ steps.

```python
import torch

def recurrent_depth_forward(prelude, core, adapter, coda, x, r: int, k: int):
    """Huginn-style forward: prelude once, core r times with input injection, coda once."""
    e = prelude(x)                                   # (B, N, d), computed once
    s = torch.randn_like(e) * 0.63                   # random s_0 (sigma^2 ~ 2/5)
    with torch.no_grad():                            # first r - k steps: no gradients
        for _ in range(max(r - k, 0)):
            s = core(adapter(torch.cat([s, e], -1)))
    for _ in range(min(k, r)):                       # last k steps: truncated backprop
        s = core(adapter(torch.cat([s, e], -1)))
    return coda(s)                                   # logits
```

**Results.** The width is $d = 5280$ (55 heads of size 96). With $r = 32$ the effective depth is $2 + 4 \cdot 32 + 2 = 132$ layers. Training ran on 4,096 AMD MI250X GPUs on the Frontier supercomputer. The paper's ablation is striking: at $r = 1$ the model scores 0% on GSM8K with chain-of-thought prompting, and at $r = 32$ it scores 34.8% (flexible match) / 42.1% (strict match). The abstract says performance improves "up to a computation load equivalent to 50 billion parameters." That is a 3.5B model, so it is far from a frontier model in absolute terms; the point is the scaling axis, not the score.

Two inference tricks come for free with a recurrent core:

- **Per-token adaptive exit.** Stop iterating a token when the KL divergence between the output distributions of successive steps drops below a threshold ($5 \times 10^{-4}$ in the paper). Easy tokens exit early; the paper reports more steps on moral-reasoning questions than on high-school math.
- **KV-cache sharing across iterations.** Iteration $i$ reads and writes cache slot $i \bmod k_{\text{cache}}$, so a long loop reuses a fixed number of cache slots per layer.

**Worked example: FLOPs per token.** Use the paper's rough split: about 2.0B parameters outside the core (prelude, coda, tied embedding/head) and 1.5B in the core. Forward FLOPs per token are about $2 \times$ (parameters used), counting each parameter once per pass:

$$
\text{FLOPs}(r) \approx 2\,(N_{\text{outer}} + r \, N_{\text{core}}) = 2\,(2.0 + 32 \times 1.5) \times 10^9 = 1.0 \times 10^{11}.
$$

A dense model uses $2N$ FLOPs per token, so this equals a dense $N = 50$B model: the "50 billion parameters" in the abstract. With $r = 4$ the same weights cost $2(2.0 + 6.0) \times 10^9 = 1.6 \times 10^{10}$ FLOPs, like a dense 8B. One set of weights spans a 6x compute range.

### Ouro / LoopLM: looping in pretraining at trillions of tokens

Ouro (ByteDance Seed and collaborators, Zhu et al., Oct 2025, "Scaling Latent Reasoning via Looped Language Models") is the largest open demonstration of looped LMs. Ouro 1.4B has 24 layers; Ouro 2.6B has 48 layers (upcycled by duplicating the 24). The whole stack is looped $T_{\max} = 4$ times. Both were pretrained on 7.7T tokens. Training started with 8 loops and was cut to 4 for stability, which tells you something about how fragile deep recurrence still is.

**The exit gate.** At each loop $t$, a small linear head reads the final hidden state $h^{(t)}$ and outputs an instantaneous exit probability

$$
\lambda_t = \sigma\big(w^\top h^{(t)} + b\big) \in (0, 1).
$$

The probability of *surviving* (not exiting) through the first $t$ loops is $S_t = \prod_{j=1}^{t}(1 - \lambda_j)$ with $S_0 = 1$, so the probability of exiting exactly at loop $t$ is $p(t) = \lambda_t S_{t-1}$ for $t < T_{\max}$, and the remainder $S_{T_{\max}-1}$ goes to the last loop. This is a discrete "stick-breaking" distribution over depths, the same construction as ACT.

**The objective.** Each loop has its own next-token loss $\ell^{(t)}$ (the coda/head is applied at every loop). Ouro trains

$$
\mathcal{L} = \sum_{i} \Big( \sum_{t=1}^{T_{\max}} p(t \mid x_{1:i}) \, \ell_i^{(t)} \; - \; \beta \, H\big(p(\cdot \mid x_{1:i})\big) \Big),
$$

the expected loss under the exit distribution minus $\beta$ times its entropy $H(p) = -\sum_t p_t \log p_t$. Without the entropy term the paper describes a collapse: deeper loops get lower loss, so probability mass moves to $T_{\max}$, so deeper loops get more gradient and even lower loss, and the gate always picks the deepest step. The entropy bonus (equivalently a KL to a uniform prior over exit steps) keeps the distribution spread so depth can track difficulty. A second stage then freezes the LM and trains only the gate.

**Results (reported in the paper).** Ouro 1.4B with 4 loops is comparable to Qwen3-4B-Base on most benchmarks (e.g. GSM8K 78.9 vs 72.9; MATH500 82.4 vs 59.6). Ouro 2.6B beats Qwen3-8B-Base on MMLU-Pro (55.7 vs 53.7), BBH (80.5 vs 77.7) and MATH500 (90.9 vs 62.3). A controlled experiment found that looping does *not* increase how many facts a model can store (about 2 bits per parameter, looped or not); it improves how stored knowledge is *manipulated*. Performance degrades when you loop beyond the trained depth (6-8 loops), which contrasts with Huginn's training on a wide distribution of $r$.

**KV cache.** Each loop of each layer produces its own keys and values, so a 4-loop model naively needs 4x the cache. Ouro reports that prefill needs all four caches (reusing them cost more than 10 points on GSM8K), but during decoding keeping only the last loop's cache, or an average, loses little and cuts decode memory 4x.

### Mixture-of-Recursions: per-token depth with a router

Mixture-of-Recursions (MoR; Bae et al., July 2025) combines weight sharing with token-level routing, borrowing ideas from MoE (M11):

- **Sharing pattern.** "Middle-Cycle": the first and last layers have unique weights; the middle stack is shared and cycled $N_r$ times. It beat plain cycling in their ablations.
- **Router.** At each recursion, a router decides which tokens continue. *Expert-choice* routing (each recursion depth keeps its top-$k$ tokens) gives a static compute budget and perfect balance but leaks future information in training (top-$k$ over a sequence looks at later tokens), so it needs an auxiliary fix at inference. *Token-choice* routing (each token picks its total depth once) is causal but needs load balancing.
- **KV caching.** With *recursion-wise caching*, only tokens active at a depth store K/V there and attend among themselves, so KV memory and IO drop to about $(N_r + 1)/(2N_r)$ of vanilla. With *recursive KV sharing*, only the first recursion's K/V are cached and reused by all depths: memory drops to $1/N_r$, at some quality cost.

At equal training FLOPs, a MoR model with 167M non-embedding parameters beat a 315M vanilla transformer in validation loss and few-shot accuracy, and MoR-4 reached up to 2.06x higher inference throughput. The scale tested is 135M to 1.7B parameters, and at 135M MoR trailed vanilla. That is promising, but it is two orders of magnitude below your target.

A related thread, the Hierarchical Reasoning Model (HRM, 27M parameters) and the Tiny Recursive Model (TRM, 7M parameters, 2 layers; Jolicoeur-Martineau, Oct 2025), applies deep recursion to puzzle tasks: TRM reports 45% on ARC-AGI-1 and 8% on ARC-AGI-2. These are task-specific models trained on about a thousand examples, not language models, but they show that recursion helps when a problem needs many serial steps.

### What looping buys and what it costs

Separate three resources:

| Resource | Looped model with $U$ unique layers run $r$ times | Dense model with $L = U r$ layers |
|---|---|---|
| Weight memory | $U$ layers | $U r$ layers |
| FLOPs per token | $U r$ layers | $U r$ layers |
| KV cache per token (naive) | $U r$ layers' worth | $U r$ layers' worth |
| Training activation memory | $U k$ layers (truncated backprop) | $U r$ layers |

Looping saves **weight memory and parameters**, not FLOPs and, by default, not KV cache. That matters for deployment: a looped model fits on fewer GPUs, but at long context the KV cache, not the weights, dominates memory (M09, M18).

**Worked example: KV cache of a looped 32B-class design.** Suppose you build a model with $U = 16$ unique layers looped $r = 4$ times (64 effective layers), GQA with $n_{kv} = 8$ KV heads of size $d_h = 128$, bf16 (2 bytes), at context $s = 32{,}768$ tokens. Per token per effective layer the cache holds K and V: $2 \times 8 \times 128 \times 2 = 4{,}096$ bytes. Then

$$
64 \times 4{,}096 \times 32{,}768 = 8{,}589{,}934{,}592 \text{ bytes} = 8.0 \text{ GiB},
$$

exactly what Qwen3-32B (64 distinct layers, same attention shape) needs. With Ouro-style last-loop reuse at decode, only 16 layers' worth is kept: 2.0 GiB. The weights of the looped model are a quarter of the dense one; the cache is the same unless you share it.

Other practical costs: looping breaks the assumption in inference engines that a layer is visited once per token; pipeline parallelism (M13) must handle a stage that is revisited; deep recurrence can be unstable (Ouro dropped from 8 to 4 loops); and adaptive per-token depth makes batched decoding ragged, because tokens in a batch exit at different loops.

## Latent reasoning vs token chain-of-thought

### Coconut: continuous thoughts

A reasoning model (M17) thinks by writing tokens. Each step it computes a final hidden state $h_t \in \mathbb{R}^d$, projects it to a distribution over the vocabulary, samples *one* token, and feeds back only that token's embedding. Everything else in $h_t$ is thrown away.

**Coconut** (Chain of Continuous Thought; Hao et al., Meta FAIR, Dec 2024) skips the bottleneck. Between special tokens `<bot>` and `<eot>`, the model feeds its last hidden state back *directly* as the next input embedding:

$$
E_{t+1} = h_t \quad \text{(latent mode)}, \qquad E_{t+1} = \text{Embed}(\text{sample}(W_U h_t)) \quad \text{(language mode)}.
$$

Because no sampling happens in latent mode, the chain is differentiable end to end. Training uses a **curriculum**: start from ordinary CoT data; at stage $k$, replace the first $k$ written reasoning steps by $k \cdot c$ continuous thoughts (with $c = 1$ or $2$), and train with the loss only on the remaining language tokens and answer. Without the curriculum, the model does not learn useful latent thoughts.

Results on GPT-2 (from the paper's Table 1):

| Method | GSM8K acc. | tokens | ProsQA acc. | tokens |
|---|---|---|---|---|
| CoT | 42.9% | 25.0 | 77.5% | 49.4 |
| No CoT | 16.5% | 2.2 | 76.7% | 8.2 |
| Coconut | 34.1% | 8.2 | 97.0% | 14.2 |

On ProsQA, a graph-search task that needs planning, Coconut beats written CoT with fewer tokens; probing shows the continuous thought keeps several candidate next nodes alive at once, like a breadth-first search, instead of committing to one. On GSM8K, written CoT is still better. The paper notes the main cost: training with $n$ latent thoughts needs $n + 1$ *sequential* forward passes, because thought $t+1$'s input is thought $t$'s output. Teacher forcing, the reason transformers train in parallel, is lost.

### Two ways to think in latent space

There are two axes along which a model can compute "silently":

- **In sequence (Coconut):** extra latent *positions*, each a full forward pass, attended to by later positions.
- **In depth (Huginn, Ouro, MoR):** extra *iterations* of the same layers at the same position, with no extra positions.

Depth recurrence trains on ordinary text with teacher forcing, so it needs no CoT data or curriculum, which is why it scaled to 800B-7.7T tokens while Coconut has been shown at GPT-2 scale.

### Comparing latent and token reasoning

**Bandwidth.** A sampled token carries at most $\log_2 V$ bits. For Qwen3's vocabulary of 151,936 tokens, that is $\log_2 151{,}936 \approx 17.2$ bits per step. A hidden state of width $d = 5{,}120$ in bf16 is $5{,}120 \times 16 = 81{,}920$ bits. The latent channel is thousands of times wider, which is why it can hold superpositions of several partial solutions.

**Why token CoT still wins in production (Dec 2026).**

- *Training signal.* Token reasoning can be trained with RL on verifiable rewards (M17) using ordinary sampling; RL over continuous thoughts is an open problem.
- *Parallel training.* Token CoT trains with teacher forcing on all positions at once; Coconut does not.
- *Inspectability.* Written reasoning can be read, audited and monitored. A 2025 position paper by authors from many labs ("Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety") argues that CoT monitoring is a valuable safety tool and that labs should be careful with changes that make reasoning less legible. Latent reasoning gives that up.
- *Tooling.* Inference engines, sampling, speculative decoding and caching are all built for tokens.

Every open frontier reasoning model with a public report (DeepSeek-R1, Qwen3, gpt-oss, Kimi K2 Thinking) reasons with written tokens. Treat latent reasoning as a research direction you track, not a choice for your first model.

## Diffusion language models

### Masked diffusion: the training objective

**Intuition.** An autoregressive (AR) model learns $p(x_i \mid x_{<i})$ and writes left to right. A masked diffusion model learns to fill in *any* subset of masked tokens given the rest, with bidirectional attention. To generate, start with a fully masked response and unmask a few tokens per step, in any order, many in parallel.

**Forward (noising) process.** Pick a noise level $t \in [0, 1]$. Mask each token of the clean sequence $x_0$ independently with probability $t$, replacing it by a special `[M]` token, to get $x_t$. At $t = 0$ nothing is masked; at $t = 1$ everything is.

**Reverse model and loss.** A transformer $p_\theta$ without a causal mask predicts every masked token from $x_t$. LLaDA (Nie et al., Feb 2025) trains with

$$
\mathcal{L}(\theta) = -\,\mathbb{E}_{t \sim U[0,1],\; x_0,\; x_t}\Big[\frac{1}{t} \sum_{i=1}^{N} \mathbf{1}[x_t^i = \texttt{M}] \, \log p_\theta\big(x_0^i \mid x_t\big)\Big].
$$

Three things to notice:

1. The cross-entropy is computed only on masked positions.
2. Unlike BERT, which always masks 15%, the mask ratio $t$ is random in $[0, 1]$, so the model learns everything from "fill one blank" to "write from scratch."
3. The $1/t$ weight makes the loss an upper bound on the negative log-likelihood: $-\mathbb{E}[\log p_\theta(x_0)] \le \mathcal{L}(\theta)$. So it is a proper likelihood-based generative model, and you can compare its bound with an AR model's perplexity. Intuitively, at small $t$ only a few tokens are masked, so each one carries more weight per masked token.

```python
import torch
import torch.nn.functional as F

def masked_diffusion_loss(model, x0: torch.Tensor, mask_id: int) -> torch.Tensor:
    """LLaDA-style loss. x0: (B, N) token ids. model: bidirectional transformer -> logits."""
    B, N = x0.shape
    t = torch.rand(B, 1).clamp_min(1e-3)                 # noise level per sequence
    masked = torch.rand(B, N) < t                         # mask each token w.p. t
    xt = torch.where(masked, torch.full_like(x0, mask_id), x0)
    logits = model(xt)                                    # (B, N, V), no causal mask
    nll = F.cross_entropy(logits.transpose(1, 2), x0, reduction="none")  # (B, N)
    return ((nll * masked) / t).sum() / (B * N)           # 1/t weighting, masked positions only
```

### Sampling: parallel unmasking and remasking

To generate a response of length $n$ in $S$ steps: start with $n$ mask tokens after the prompt. At each step, the model predicts all masked positions at once; keep the most confident predictions and **remask** the rest, so about $n/S$ new tokens are committed per step. LLaDA's default is *low-confidence remasking*: remask the predictions with the lowest probability. $S$ is a knob: fewer steps is faster but lower quality, because tokens unmasked in the same step are sampled independently given the context and can be mutually inconsistent ("New" and "Francisco" can both be chosen for a two-token city name).

**Semi-autoregressive (block) sampling** splits the response into blocks and runs diffusion inside each block, left to right across blocks. It mixes AR's coherence with diffusion's parallelism. LLaDA 8B Instruct gained a lot from it on GSM8K (78.6 vs 69.4 with pure diffusion), which the authors attribute to padding tokens in SFT data making pure diffusion stop early. **Block Diffusion** (BD3-LM, Arriola et al., 2025) trains for this setting directly: causal attention *across* blocks, so earlier blocks can be KV-cached, and diffusion *within* a block, which also allows variable-length output. Plain masked diffusion with full bidirectional attention cannot reuse a KV cache across steps, because every token's representation changes when any other token is unmasked; practical systems use block structure or approximate caching.

### LLaDA, Mercury and Gemini Diffusion

- **LLaDA 8B** (Renmin University and Ant Group, Feb 2025): trained from scratch on 2.3T tokens with 0.13M H800 GPU-hours, then SFT on 4.5M pairs. The base model matches LLaMA3 8B base on 5-shot MMLU (65.9 vs 65.4) and is far ahead on GSM8K (70.3 vs 48.7); the instruct model is behind LLaMA3 8B Instruct (MMLU 65.5 vs 68.4, GSM8K 69.4 vs 78.3), with no RL stage. Because it has no left-to-right bias, it handles the "reversal curse" better: on reversed Chinese poem completion it scores 45.6% vs GPT-4o's 34.3%.
- **LLaDA2.0** (Dec 2025): 16B and 100B-total-parameter MoE diffusion models made by *converting* pretrained AR models, with a block-size warmup, full-sequence diffusion, then a return to small blocks. Converting is far cheaper than training from scratch, and it is the most credible route to large diffusion LMs today.
- **Mercury Coder** (Inception Labs, June 2025): commercial diffusion LMs. The report cites Artificial Analysis measurements of 1,109 tokens/s (Mini) and 737 tokens/s (Small) on H100 GPUs, with quality comparable to speed-optimized AR models on coding benchmarks.
- **Gemini Diffusion** (Google DeepMind, May 2025): an experimental model. Google reports 1,479 tokens/s sampling speed (excluding 0.84 s overhead) and scores close to Gemini 2.0 Flash-Lite on code (HumanEval 89.6% vs 90.2%, LiveCodeBench v6 30.9% vs 28.5%), but clearly lower on GPQA Diamond (40.4% vs 56.5%) and Global MMLU Lite (69.1% vs 79.0%). The pattern: competitive where outputs are structured and checkable, behind on broad knowledge and reasoning.

### Worked example: when is diffusion faster?

Take a 32B dense model in bf16 (64 GB of weights) on one H100 SXM (HBM bandwidth 3.35 TB/s, about 989 TFLOP/s dense bf16). Ignore the KV cache for simplicity.

*AR at batch 1.* Each token needs one full read of the weights: $64 \times 10^9 / 3.35 \times 10^{12} = 19.1$ ms, so at most about 52 tokens/s. The compute per token, $2 \times 32 \times 10^9 = 64$ GFLOP, takes only 0.065 ms: the GPU is idle 99% of the time.

*Diffusion.* Generate a 256-token block in $S = 64$ steps (4 tokens committed per step). Each step is a forward pass over 256 positions: weight read 19.1 ms, compute $2 \times 32 \times 10^9 \times 256 = 1.64 \times 10^{13}$ FLOP, which is 16.6 ms at peak or about 27.6 ms at a realistic 60% utilization. A step takes about $\max(19.1, 27.6) = 27.6$ ms, so 256 tokens take $64 \times 27.6 = 1.77$ s: about 145 tokens/s, roughly 2.8x faster than AR. With $S = 32$ it is about 5.6x, at some quality cost.

The lesson: diffusion turns a memory-bound problem into a compute-bound one by doing useful work on many positions per weight read. That is the same trick as batching and speculative decoding (M19). At large serving batch sizes, AR decoding is already compute-bound, so diffusion's advantage shrinks; it shines for latency-critical, small-batch use. Note also the FLOPs: every step processes all 256 positions, so the block costs $64 \times 256$ position-passes for 256 tokens, 64 passes per generated token versus 1 for AR. Diffusion spends many times more compute per token to save wall-clock time.

## Memory and test-time training

### TTT layers: the hidden state is a model

M09 described linear attention and DeltaNet as RNNs whose state is a matrix $S_t$ updated by an outer-product rule. **Test-time training (TTT) layers** (Sun et al., July 2024, "Learning to (Learn at Test Time)") generalize this: the hidden state is the *weights* $W$ of a small model $f(\cdot\,; W)$, and the update rule is a step of gradient descent on a self-supervised loss computed from the current token.

For token $x_t$, form a key-like view $k_t = \theta_K x_t$, a value-like target $v_t = \theta_V x_t$ and a query $q_t = \theta_Q x_t$ ($\theta$ are ordinary weights learned in pretraining). Then

$$
\ell_t(W) = \big\| f(k_t; W) - v_t \big\|^2, \qquad W_t = W_{t-1} - \eta \, \nabla_W \ell_t(W_{t-1}), \qquad z_t = f(q_t; W_t).
$$

If $f$ is linear, $f(k; W) = W k$, the gradient is $2(W k_t - v_t) k_t^\top$, so

$$
W_t = W_{t-1} - 2\eta\,(W_{t-1} k_t - v_t)\, k_t^\top ,
$$

which is the **delta rule** of DeltaNet (M09) with step size $\beta = 2\eta$. So TTT-Linear is DeltaNet seen as online learning. TTT-MLP makes $f$ a two-layer MLP, a more expressive memory than any matrix. The paper tests 125M to 1.3B parameters and shows TTT layers keep reducing perplexity with more context past 16k tokens, where Mamba plateaus; TTT-MLP had memory-I/O problems.

```python
import torch

def ttt_linear_scan(q, k, v, eta: float = 0.1):
    """TTT-Linear over one sequence. q, k, v: (N, d). The state W is a d x d linear model."""
    N, d = k.shape
    W = torch.zeros(d, d)
    out = []
    for t in range(N):                                 # per-token loop for clarity; real kernels update in chunks
        err = W @ k[t] - v[t]                           # prediction error of the inner model
        W = W - eta * 2 * torch.outer(err, k[t])        # one SGD step on ||W k - v||^2
        out.append(W @ q[t])                            # read the memory with the query
    return torch.stack(out)
```

### Titans: surprise-driven neural memory

**Titans** (Behrouz, Zhong, Mirrokni; Google, Dec 2024) uses the same idea with three additions. The memory $\mathcal{M}$ is a deep MLP; its loss is $\ell(\mathcal{M}_{t-1}; x_t) = \|\mathcal{M}_{t-1}(k_t) - v_t\|^2$. The gradient is called **surprise**: large when the memory predicts the current token badly. The update adds momentum and forgetting:

$$
S_t = \eta_t S_{t-1} - \theta_t \nabla \ell(\mathcal{M}_{t-1}; x_t), \qquad \mathcal{M}_t = (1 - \alpha_t)\, \mathcal{M}_{t-1} + S_t ,
$$

where $\eta_t$ (how much past surprise carries over), $\theta_t$ (step size) and $\alpha_t \in [0,1]$ (forget gate, a form of weight decay) are data-dependent. Momentum lets a surprising event keep writing into memory for several tokens after it.

The memory is combined with attention in three ways: **MAC** (memory as context: retrieved memory tokens are prepended to a segment's attention window), **MAG** (memory as gate: sliding-window attention and memory run in parallel and are mixed by a gate) and **MAL** (memory as a layer before attention). Learned, input-independent **persistent memory** tokens are also prepended. Training is parallelized by applying the gradient updates chunk-wise as matrix multiplications.

The evidence: the largest reported model is 760M parameters trained on 30B tokens; Titans (MAC) beats Transformer++ and linear recurrent baselines at that size, and scores well on needle-in-a-haystack retrieval at 16k. The abstract claims effective scaling past 2M-token contexts. These are small-scale results; follow-up work from the same group extends the framework, and Google's blog describes it as research.

### Large chunks and where TTT stands

Per-token TTT updates are slow on GPUs: tiny matrix updates have low arithmetic intensity. **LaCT** ("Test-Time Training Done Right," May 2025) updates the fast weights once per *large* chunk (2K to 1M tokens), which raises hardware utilization by orders of magnitude, allows a nonlinear state as large as 40% of the model's parameters, and lets the inner loop use better optimizers such as Muon. It was demonstrated up to a 14B autoregressive video diffusion model.

Where this leaves you: the linear special cases (DeltaNet, Gated DeltaNet, KDA) are in shipped hybrid models (M09). Deep, nonlinear test-time memories are research. They are interesting for very long context and continual learning, but no open frontier LLM uses them as of December 2026.

## Native multimodality and unified tokenizers

This lesson covers multimodality only briefly; the design space has three families.

1. **Late fusion (adapter).** A pretrained vision encoder produces continuous embeddings; a projector maps them into the LM's embedding space; the LM reads them as "soft tokens." Gemma 3 uses a frozen 400M SigLIP encoder at $896 \times 896$ resolution and represents each image as 256 soft tokens. It is cheap and works well for *understanding*, but the LM cannot *generate* images.
2. **Early fusion with discrete tokens.** A VQ image tokenizer turns an image into codebook indices, and one transformer models a single interleaved token stream with ordinary next-token prediction. **Chameleon** (Meta, May 2024) encodes a $512 \times 512$ image into 1,024 tokens from an 8,192-entry codebook, trained 7B and 34B models on mixed data, and needed QK-norm, z-loss and norm reordering to stop divergence: a useful warning that mixing modalities stresses training stability. **Emu3** (2024) applies the same recipe to video. The cost: discrete image tokens lose detail, and images are long sequences (1,024 tokens at 13 bits each, since $\log_2 8192 = 13$).
3. **Hybrid continuous/discrete.** **Transfusion** (Meta, Aug 2024) trains one transformer with next-token loss on text and a diffusion loss on continuous image patches; it reports better scaling than quantizing images into discrete tokens. **Janus-Pro** (DeepSeek, Jan 2025) uses separate visual encoders for understanding and generation inside one model.

Production: **Llama 4** (Meta, April 2025) calls its design "early fusion" that integrates text and vision tokens into one backbone, pretrained jointly on unlabeled text, image and video. **Qwen3-Omni** (Sep 2025) handles text, image, audio and video with a Thinker-Talker MoE design and reports no degradation versus same-size single-modal Qwen models. At the byte level, the **Byte Latent Transformer** (Meta, Dec 2024) removes the fixed text tokenizer by grouping bytes into dynamic patches by next-byte entropy; it matched tokenized models in FLOP-controlled scaling up to 8B parameters. For a first 30-40B text model, keep a BPE tokenizer (M05) and, if you need vision, add a late-fusion adapter after pretraining.

## How to judge new architecture ideas

### An evidence ladder

Rate each claim by the highest rung it has reached:

1. **Toy tasks** (synthetic recall, puzzles, algorithmic tasks).
2. **Small LMs, matched compute** (≤ 2B parameters, ≤ 100B tokens, against a tuned transformer at equal training FLOPs).
3. **Mid-scale open models** (3-10B parameters or trillions of tokens, standard benchmarks, weights released).
4. **Shipped in a frontier-class model** (≥ 30B total parameters, with a tech report).
5. **Adopted by several independent labs.**

As of December 2026:

| Idea | Highest rung | Evidence |
|---|---|---|
| GQA, MLA, MoE, MTP | 5 | Llama 3, DeepSeek-V3, Qwen3, Kimi K2 (M09, M11, M19) |
| Linear-attention hybrids | 4-5 | Qwen3-Next, Kimi Linear, Nemotron-H (M09) |
| Early-fusion multimodality | 4 | Llama 4 |
| Diffusion LMs | 4 (commercial/converted) | Mercury, Gemini Diffusion (experimental), LLaDA2.0 100B converted from AR |
| Looped LMs | 3 | Huginn 3.5B / 800B tokens; Ouro 2.6B / 7.7T tokens |
| Mixture-of-Recursions | 2 | 135M-1.7B |
| TTT layers, Titans | 2 | 1.3B; 760M / 30B tokens |
| Coconut | 2 | GPT-2 |
| HRM, TRM | 1 | ARC-AGI and puzzles, not LMs |

### Questions to ask any paper

- **Is the baseline matched on compute, not just parameters?** A looped model with the parameters of a 1B model and the FLOPs of a 4B model should be compared with a 4B model, or at equal training FLOPs. Ouro compares to larger dense models for exactly this reason.
- **Is the baseline strong?** A transformer trained with a modern recipe (M10, M12), tuned learning rate, same data and tokens.
- **What scale?** Many advantages shrink or flip with scale; MoR trailed vanilla at 135M and won above 360M, and the reverse also happens.
- **Is inference cost counted?** KV cache, batching behavior, kernel availability, compatibility with speculative decoding and serving engines.
- **Perplexity or downstream?** Perplexity gains on short context do not always transfer to reasoning, long context or after post-training.
- **Does it survive post-training?** Can you do SFT and RL (M15-M17) with it? Diffusion and latent models need new RL algorithms.
- **Is there a released model and code?** Reproduction by others is the strongest signal.

### What this means for your build

Spend your main budget on the proven recipe: a dense or MoE decoder with GQA/MLA, perhaps a hybrid attention layout, and MTP (see O02). If you want to explore one emerging idea, do it as a side track at 1B scale with matched-FLOP baselines, for example a looped variant of your 1B ablation model, and only promote it if it wins at two scales. The labs that shipped novel architectures (DeepSeek with MLA, Qwen with Gated DeltaNet) did so after long series of controlled ablations.

## How frontier labs do it

- **DeepSeek (2024-2025):** shipped MLA, fine-grained MoE and MTP after controlled ablations; the reasoning in DeepSeek-R1 is written token CoT trained with RL, not latent reasoning.
- **Google DeepMind (May 2025):** Gemini Diffusion shown as an experimental model at 1,479 tokens/s; Google Research published Titans (Dec 2024) as research. Gemma 3 (March 2025) uses a SigLIP adapter for images.
- **Inception Labs (2025):** Mercury Coder Mini/Small, the first commercial diffusion LMs, served through an API; Mercury 2 was announced later (reported).
- **Ant Group / inclusionAI (2025):** LLaDA 8B from scratch, then LLaDA2.0 16B and 100B MoE diffusion models converted from AR checkpoints and open-sourced.
- **ByteDance Seed and collaborators (Oct 2025):** Ouro 1.4B and 2.6B looped LMs, pretrained on 7.7T tokens with 4 loops and learned early exit, open weights.
- **Geiping et al. (Feb 2025):** Huginn-0125, 3.5B recurrent-depth model on 800B tokens, trained on 4,096 AMD GPUs.
- **Meta (2024-2025):** Chameleon (early-fusion discrete tokens), Transfusion (text tokens plus image diffusion), Coconut (latent reasoning), BLT (byte patches); Llama 4 shipped early fusion.
- **Alibaba Qwen (Sep 2025):** Qwen3-Omni unifies text, image, audio and video in one Thinker-Talker MoE.
- **Open frontier reasoning models (2025-2026):** DeepSeek-R1, Qwen3, gpt-oss and Kimi K2 Thinking all reason in written tokens.

## Common mistakes and misconceptions

- "A looped model with 1B parameters costs as much as a 1B model to run" → Compute and KV cache scale with the effective depth $U \cdot r$; only weight memory scales with unique parameters. Huginn at $r = 32$ costs about as much per token as a dense 50B model.
- "Looping more at inference always helps" → Only if training made the iteration stable for that range. Huginn trained on a heavy-tailed $r$ distribution and keeps improving; Ouro, trained at 4 loops, degrades at 6-8.
- "Latent reasoning is strictly better because hidden states carry more information than tokens" → Wider bandwidth, but it loses teacher-forced parallel training, RL on sampled tokens, and human-readable reasoning; on GSM8K, Coconut still trails written CoT.
- "Diffusion LMs are faster because they use fewer FLOPs" → They usually use *more* FLOPs per generated token; they are faster at small batch because they do useful work on many positions per weight read. At large batch the advantage shrinks.
- "A diffusion LM's masked loss is just BERT's MLM loss" → BERT masks a fixed 15% and is not a generative model; masked diffusion samples the mask ratio uniformly in $[0,1]$ and weights by $1/t$, which makes the loss a bound on the negative log-likelihood.
- "Test-time training means fine-tuning the whole model on each prompt" → TTT layers update only a small per-sequence inner model (the fast weights), reset for every sequence; the outer weights are fixed at inference.
- "Early fusion means the model has no tokenizer for images" → Early fusion (Chameleon) uses a learned VQ image tokenizer; what is unified is the single transformer and token stream.
- "A strong result at 400M parameters means it will work at 32B" → Results flip with scale and with baseline strength; require matched-compute comparisons at more than one scale.

## Lab

**L16 · Looped (Recurrent-Depth) Transformer** (`labs/l16_looped_transformer/`). You build a Huginn-style model: a prelude that embeds the input once, a weight-shared core run $r$ times with the input re-injected through a concat adapter, and a coda. You implement the forward pass with truncated backprop, a report comparing looped parameters with an unrolled model of the same compute, log-normal Poisson sampling of the loop count, and a training loop; then you measure loss as a function of the loop count at inference.

```bash
uv run pytest tests/labs/test_l16_looped_transformer.py                          # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l16_looped_transformer.py      # your attempt
```

## Read more

- [Universal Transformers](https://arxiv.org/abs/1807.03819) — Dehghani et al. 2018: weight-shared depth and per-position adaptive halting (ACT).
- [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171) — Huginn: prelude/core/coda, log-normal Poisson loop sampling, truncated backprop, adaptive exit.
- [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741) — Ouro: exit gate, entropy-regularized depth, 7.7T tokens, knowledge capacity vs manipulation.
- [Mixture-of-Recursions](https://arxiv.org/abs/2507.10524) — routers for per-token recursion depth and recursion-aware KV caching.
- [Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769) — Coconut: continuous thoughts, curriculum, BFS-like behavior.
- [Chain of Thought Monitorability](https://arxiv.org/abs/2507.11473) — why legible token reasoning is a safety asset worth keeping.
- [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) — LLaDA: masked diffusion loss, likelihood bound, remasking, 8B from scratch.
- [Block Diffusion](https://arxiv.org/abs/2503.09573) — interpolating AR and diffusion; KV caching across blocks.
- [Mercury: Ultra-Fast Language Models Based on Diffusion](https://arxiv.org/abs/2506.17298) — commercial diffusion LMs and measured throughput.
- [Learning to (Learn at Test Time): RNNs with Expressive Hidden States](https://arxiv.org/abs/2407.04620) — TTT layers; read with M09's DeltaNet section.
- [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663) — surprise-based neural memory with momentum and forgetting.
- [Chameleon: Mixed-Modal Early-Fusion Foundation Models](https://arxiv.org/abs/2405.09818) — early fusion with discrete image tokens and the stability fixes it needed.

## Key terms

- **Weight sharing (tying)** — reusing the same layer parameters at several depths.
- **Universal Transformer** — a transformer that applies one block repeatedly, with per-position adaptive halting.
- **ACT (Adaptive Computation Time)** — a learned halting probability per step that decides when a position stops computing.
- **Recurrent depth** — scaling compute per token by iterating a core block $r$ times at inference.
- **Prelude / core / coda** — the input-embedding layers, the looped block, and the output layers of a recurrent-depth model.
- **Input injection** — feeding the input embedding $e$ into every loop iteration so the state stays conditioned on the input.
- **Truncated backpropagation** — computing gradients only through the last $k$ iterations to cap training memory.
- **Exit gate** — a per-loop head giving the probability of stopping; with survival products it defines a distribution over depths.
- **Mixture-of-Recursions (MoR)** — a recursive transformer with a router that assigns each token its own recursion depth.
- **Latent reasoning** — computing intermediate reasoning steps as hidden states rather than written tokens.
- **Continuous thought** — Coconut's last hidden state fed back as the next input embedding.
- **Masked diffusion LM** — a model trained to predict randomly masked tokens at all mask ratios and generate by iterative unmasking.
- **Remasking** — re-hiding low-confidence predictions at a diffusion step so they can be predicted again later.
- **Block (semi-autoregressive) diffusion** — diffusion within blocks, autoregression across blocks.
- **Test-time training (TTT) layer** — a sequence layer whose hidden state is a model updated by gradient steps on a self-supervised loss.
- **Surprise (Titans)** — the gradient of the memory's associative loss; large when the memory predicts the input badly.
- **Early fusion** — one transformer models a single interleaved stream of tokens from all modalities from the start of pretraining.
- **Late fusion** — a separate encoder's embeddings are projected into a pretrained LM as soft tokens.
- **VQ image tokenizer** — a model that maps image patches to indices in a learned codebook.
