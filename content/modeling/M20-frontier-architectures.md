# M20 · Frontier and Emerging Architectures

> Your 30-40B model will almost certainly use the standard decoder recipe, but you will be pitched looped transformers, latent reasoning, diffusion LMs and test-time memory every month; this lesson teaches how each works, what it costs, and how to tell an idea proven at scale from one shown only at 1B parameters.

## Learning goals

- You can write the recurrent-depth forward pass (prelude, weight-shared core with input injection, coda) and compute its parameters, FLOPs and KV cache as functions of the loop count $r$.
- You can explain how Ouro's exit gate and Mixture-of-Recursions' router set per-token depth, why deep loops become unstable (Parcae), and what shipped looped models and matched controls (LoopTitan) show.
- You can contrast latent reasoning (Coconut, recurrent depth) with token chain-of-thought on bandwidth, trainability, RL compatibility and monitorability.
- You can derive the masked-diffusion loss, describe parallel unmasking with remasking, estimate when a diffusion LM decodes faster than an AR one, and explain why 2026 diffusion LMs are converted from AR models or draft for them.
- You can explain TTT layers and Titans as "the hidden state is a model trained by gradient descent while reading."
- You can place late-fusion adapters, early-fusion discrete tokens and hybrid designs on one map of multimodality.
- You can judge a new architecture paper by its evidence level and decide what, if anything, to adopt for a 30-40B build.

## Watch first

- [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://www.youtube.com/watch?v=tONsqY7gXAU) — AutoML Seminars (first author Jonas Geiping), ~42 min. Watch for accuracy vs loop count per task type.
- [Training large language models to reason in a continuous latent space – COCONUT Paper explained](https://www.youtube.com/watch?v=mhKC3Avqy2E) — AI Coffee Break with Letitia, ~10 min. Watch for why the training curriculum is needed.
- [Mercury: Ultra-Fast Diffusion LLMs — Estefano Ermon, CEO Inception Labs](https://www.youtube.com/watch?v=2fDBeMu6xjk) — Latent Space, ~28 min (the title misspells Stefano Ermon). Watch for the GPU-utilization argument we derive below.
- [Titans: Learning to Memorize at Test Time (Paper Analysis)](https://www.youtube.com/watch?v=v67plFw1nMw) — Yannic Kilcher, ~33 min. Watch for the link between "surprise" and the gradient of an associative-memory loss.

## What the standard recipe fixes in place

The decoder-only transformer of M07 and M10 makes four choices that the ideas in this lesson try to relax.

1. **Fixed compute per token.** An easy token ("the") and a hard one pass through the same $L$ layers; reasoning models (M17) get more compute only by writing more tokens.
2. **Serial generation.** One forward pass makes one token. At small batch, each token re-reads all weights, so decoding is bound by memory bandwidth, not arithmetic (M18).
3. **Memory is the KV cache.** It grows with context; weights never change at inference.
4. **Text first.** Other modalities usually enter through an adapter.

| Idea | Constraint relaxed | Main cost |
|---|---|---|
| Looped / recurrent-depth transformer | fixed compute per token | more FLOPs and KV cache per token; training stability |
| Latent reasoning (Coconut) | reasoning must be written as tokens | serial training; hard to supervise and inspect |
| Diffusion LM | serial generation | weaker on some reasoning; caching is harder |
| Test-time training / Titans | fixed, linear-growing memory | complex kernels; unproven at scale |
| Native multimodality | text-first design | tokenizer quality; much more data and compute |

## Looped and recurrent-depth transformers

### Weight sharing and the Universal Transformer

**Intuition.** A transformer layer refines the residual stream. Why not apply the *same* layer many times, like an iterative solver? You get more computation without more parameters, and pick the iteration count at inference.

Let $h^{(0)} \in \mathbb{R}^{N \times d}$ be the embedded sequence ($N$ tokens, model width $d$) and $B_\theta$ a transformer block with parameters $\theta$. A standard model applies $L$ different blocks:

$$
h^{(\ell)} = B_{\theta_\ell}\big(h^{(\ell-1)}\big), \quad \ell = 1, \dots, L .
$$

A looped (weight-shared) model applies one block, or a short stack of blocks, $r$ times:

$$
h^{(t)} = B_{\theta}\big(h^{(t-1)}\big), \quad t = 1, \dots, r .
$$

Parameters are those of one block; FLOPs are those of $r$ blocks. The **Universal Transformer** (Dehghani et al., 2018) did this and added **Adaptive Computation Time (ACT)**: each position stops updating once its accumulated halting probability passes a threshold. It never became the default for large LMs: at a fixed *compute* budget, distinct layers were usually better, and compute is what you pay for in pretraining.

In 2025-2026 reasoning made test-time compute valuable, and looped models trained stably at billions of parameters and trillions of tokens.

### Recurrent depth with input injection (Huginn)

Geiping et al. (Feb 2025) built **Huginn-0125**, a 3.5B-parameter model trained on about 800B tokens. Its layout has three parts:

- a **prelude** $P$ (2 layers) that embeds the input once: $e = P(x)$;
- a **core** recurrent block $R$ (4 layers) applied $r$ times to a latent state $s$;
- a **coda** $C$ (2 layers) plus the output head that turns the final state into logits.

$$
e = P(x), \qquad s_0 \sim \mathcal{N}(0, \sigma^2 I), \qquad s_i = R(e, s_{i-1}) \;\; (i = 1,\dots,r), \qquad p = C(s_r).
$$

Inside $R$, an **adapter** first merges the state with the input embedding: $R(e, s) = \text{Blocks}\big(A [s; e]\big)$, where $[s; e] \in \mathbb{R}^{2d}$ is the concatenation and $A \in \mathbb{R}^{d \times 2d}$ is a learned matrix. Three design choices matter:

- **Input injection.** $e$ enters at every iteration, so the state cannot "forget" the question after many loops. Concatenation beat addition at scale.
- **Random initial state.** $s_0$ is noise (a truncated normal with variance $2/5$), not zeros, so the model learns a map that converges from any start rather than one tuned to a single trajectory.
- **Random loop count in training.** Each step samples $r$ from a heavy-tailed log-normal Poisson: $\tau \sim \mathcal{N}(\log \bar r - \tfrac{1}{2}\sigma^2, \sigma)$, $r = \text{Poisson}(e^\tau) + 1$, with mean $\bar r = 32$ and $\sigma = 1/2$. The model sees short and very long loops, so it learns to keep improving or stay stable as $r$ grows.

Backpropagating through 32+ iterations would need activation memory for each. Huginn uses **truncated backpropagation**: only the last $k = 8$ iterations receive gradients; earlier ones run under `no_grad`. Training memory is fixed at $k$ core steps whatever $r$ is, and the prelude still learns because $e$ is injected into those last $k$ steps.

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

**Results.** With width $d = 5280$ and $r = 32$, the effective depth is $2 + 4 \cdot 32 + 2 = 132$ layers. On GSM8K with chain-of-thought prompting the model scores 0% at $r = 1$ and 34.8% / 42.1% (the paper's two answer-extraction rules) at $r = 32$.

Two inference tricks come free:

- **Per-token adaptive exit.** Stop iterating a token when the KL divergence between successive steps' output distributions drops below a threshold ($5 \times 10^{-4}$). Easy tokens exit early.
- **KV-cache sharing across iterations.** Iteration $i$ uses cache slot $i \bmod k_{\text{cache}}$, so a long loop needs a fixed number of slots.

**Worked example: FLOPs per token.** Use the paper's split: about 2.0B parameters outside the core (1.5B in prelude, coda and head, 0.5B in the tied embedding) and 1.5B in the core. Forward FLOPs per token are about $2 \times$ (parameters used), counting each parameter once per pass:

$$
\text{FLOPs}(r) \approx 2\,(N_{\text{outer}} + r \, N_{\text{core}}) = 2\,(2.0 + 32 \times 1.5) \times 10^9 = 1.0 \times 10^{11}.
$$

A dense model uses $2N$ FLOPs per token, so this equals a dense $N = 50$B model: the abstract's claim of gains "up to a computation load equivalent to 50 billion parameters." With $r = 4$ the same weights cost $2(2.0 + 6.0) \times 10^9 = 1.6 \times 10^{10}$ FLOPs, like a dense 8B. One set of weights spans a 6x compute range.

### Ouro / LoopLM: looping in pretraining at trillions of tokens

Ouro (ByteDance Seed and collaborators, Oct 2025) loops the whole stack $T_{\max} = 4$ times: Ouro 1.4B has 24 layers, Ouro 2.6B 48 (upcycled by duplicating the 24), both pretrained on 7.7T tokens. Training started with 8 loops and was cut to 4 because 8 was unstable.

**The exit gate.** At each loop $t$, a small linear head reads the final hidden state $h^{(t)}$ and outputs an instantaneous exit probability

$$
\lambda_t = \sigma\big(w^\top h^{(t)} + b\big) \in (0, 1).
$$

The probability of *surviving* the first $t$ loops is $S_t = \prod_{j=1}^{t}(1 - \lambda_j)$ with $S_0 = 1$, so the probability of exiting exactly at loop $t$ is $p(t) = \lambda_t S_{t-1}$ for $t < T_{\max}$, and the remainder $S_{T_{\max}-1}$ goes to the last loop. This is a discrete "stick-breaking" distribution over depths, the same construction as ACT.

**The objective.** Each loop has its own next-token loss $\ell^{(t)}$ (the coda/head is applied at every loop). Ouro trains

$$
\mathcal{L} = \sum_{i} \Big( \sum_{t=1}^{T_{\max}} p(t \mid x_{1:i}) \, \ell_i^{(t)} \; - \; \beta \, H\big(p(\cdot \mid x_{1:i})\big) \Big),
$$

the expected loss under the exit distribution minus $\beta$ times its entropy $H(p) = -\sum_t p_t \log p_t$. Without the entropy term the gate collapses: deeper loops get lower loss, so mass moves to $T_{\max}$, so they get more gradient and even lower loss, until the gate always picks the deepest step. The entropy bonus (a KL to a uniform prior over exit steps) keeps depth free to track difficulty. A second stage then freezes the LM and trains only the gate.

**Results (reported).** Ouro 1.4B is comparable to Qwen3-4B-Base; Ouro 2.6B beats Qwen3-8B-Base on MMLU-Pro (55.7 vs 53.7) and MATH500 (90.9 vs 62.3). Looping does *not* raise how many facts a model stores (about 2 bits per parameter either way); it improves how stored knowledge is *manipulated*. Scores peak at the trained depth of 4 loops (sometimes 5) and drift down at 6-8 loops, unlike Huginn, which trained on a wide distribution of $r$.

**KV cache.** Each loop of each layer produces its own keys and values, so a 4-loop model naively needs 4x the cache. Ouro finds prefill needs all four (reuse cost over 10 GSM8K points), but at decode keeping only the last loop's cache loses little and cuts memory 4x.

### Mixture-of-Recursions: per-token depth with a router

Mixture-of-Recursions (MoR; Bae et al., July 2025) combines weight sharing with token-level routing, borrowing ideas from MoE (M11):

- **Sharing pattern.** "Middle-Cycle": the first and last layers have unique weights; the middle stack is shared and cycled $N_r$ times.
- **Router.** At each recursion, a router decides which tokens continue. *Expert-choice* routing (each depth keeps its top-$k$ tokens) balances perfectly but leaks future information, because top-$k$ over a sequence sees later tokens. *Token-choice* routing (each token picks its depth once) is causal but needs load balancing.
- **KV caching.** With *recursion-wise caching*, only tokens active at a depth store K/V there and attend among themselves, so KV memory and IO drop to about $(N_r + 1)/(2N_r)$ of vanilla. With *recursive KV sharing*, only the first recursion's K/V are cached and reused by all depths: memory drops to $1/N_r$, at some quality cost.

At equal training FLOPs, a 167M MoR model beat a 315M vanilla transformer, and MoR-4 reached up to 2.06x inference throughput. Tested scales are 135M to 1.7B: at 135M MoR trailed vanilla, from 360M up it matched or beat it.

### Stability theory and compute-matched wins (2026)

**Why loops blow up.** Unroll the core and you get a dynamical system: the state is pushed through the same map again and again. Look only at the linear part of one loop, $s_i \approx A s_{i-1} + B e$. After $r$ loops, $A$ has been applied $r$ times, so a direction with gain $\|A\| = 1.1$ grows by $1.1^{32} \approx 21$ over 32 loops, while gain $0.9$ shrinks it to $0.9^{32} \approx 0.034$. The same gains also multiply the gradients in backprop. That is the same exploding/vanishing problem as an RNN, now along depth.

**Parcae** (Prairie, Novack, Berg-Kirkpatrick, Fu; [arXiv 2604.12946](https://arxiv.org/abs/2604.12946), Apr 2026) traces loop instability to large spectral norms of the injection parameters and fixes it with a discretized negative-diagonal parameterization, the trick that keeps an SSM's state decay (M09) stable. Reported: at up to 1.3B parameters, wins over parameter- and data-matched Transformers that close up to 87.5% of the gap to a Transformer twice the size; scaling laws saying loops and data should grow together at fixed compute; and test-time gains from extra loops that saturate exponentially.

**Loopie** ("Loop the Loopies!", [arXiv 2607.16051](https://arxiv.org/abs/2607.16051), Jul 2026) claims looped MoEs (20B total / 2B active and 6B / 0.6B active) beat vanilla Transformers at **matched pretraining compute**, not just matched parameters, including a vanilla 30B-A3B. Not yet reproduced. **SMELT** ([arXiv 2609.01343](https://arxiv.org/abs/2609.01343), Sep 2026) loops the middle half of an MoE's layers twice, matches per-token FLOPs, non-embedding parameters *and* KV cache, and fits Chinchilla-style laws up to 54B non-embedding parameters: 6.8-18.0% compute-optimal training-FLOP savings, most on code.

**LoopTitan** ([arXiv 2611.34821](https://arxiv.org/abs/2611.34821), Nov 2026) is the counterweight, at up to 3B total parameters. Against matched controls that do not revisit weights, it finds revisiting "buys almost nothing": most of the gain comes from network *shape* (more, narrower layers), the rest from residual scale, which acts like a lower learning rate on revisited layers. That helps under AdamW and mostly vanishes under Muon (M02), where a deeper standard MoE gets 90.2% of the gain of one extra loop.

### Looped models ship (late 2026)

In November 2026 three labs released open looped models:

- **Dory1.0-4B** (NVIDIA researchers, [arXiv 2611.03998](https://arxiv.org/abs/2611.03998)): a looped nGPT (normalized Transformer) pretrained on 6T tokens, 4.5T of them in NVFP4. Caching K/V only from the last loop keeps its KV cache equal to a non-looped model's at any loop count. With 2+ loops it beats Qwen3.5-9B on a 12-benchmark average.
- **SenseNova Loop-9B** ([SenseTime](https://www.sensetime.com/en/news/sensenova-loop-9b-release-20261118-1435)): layers 4-27 of 32 form a loop run twice by default (56 layer computations), inside a 3:1 linear:full attention hybrid (M09). Of 1-4 loops tested, some tasks peaked at 3; others still rose at 4.
- **Inkling 2 Mini** ([Thinking Machines](https://thinkingmachines.ai/news/inkling-2-mini/)): a 26.4B MoE whose middle 12 of 24 layers run 3 times (48 layer applications per token). A learned gate, initialized closed, mixes the previous pass's output into each new pass, so training starts from non-looped behavior.

Its companion [research checkpoint](https://huggingface.co/thinkingmachines/TML-d24-varloop-research), trained with 1-5 passes, shows what each pass (about 1.0B more active parameters, from 3.4B) buys:

| Passes | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| SWE-bench Verified (%) | 56.3 | 76.5 | 78.7 | 79.3 | 79.6 |
| BrowseComp (%) | 29.4 | 53.8 | 65.7 | 69.4 | 71.0 |
| ARC-AGI-2 (%) | 0.8 | 12.2 | 22.1 | 20.3 | 27.1 |

The second pass gives the largest single gain everywhere; SWE-bench Verified then flattens, ARC-AGI-2 climbs unevenly.

### What looping buys and what it costs

| Resource | Looped model with $U$ unique layers run $r$ times | Dense model with $L = U r$ layers |
|---|---|---|
| Weight memory | $U$ layers | $U r$ layers |
| FLOPs per token | $U r$ layers | $U r$ layers |
| KV cache per token (naive) | $U r$ layers' worth | $U r$ layers' worth |
| Training activation memory | $U k$ layers (truncated backprop) | $U r$ layers |

Looping saves **weight memory and parameters**, not FLOPs and, by default, not KV cache. A looped model fits on fewer GPUs, but at long context the KV cache, not the weights, dominates memory (M09, M18).

**Worked example: KV cache of a looped 32B-class design.** Suppose you build a model with $U = 16$ unique layers looped $r = 4$ times (64 effective layers), GQA with $n_{kv} = 8$ KV heads of size $d_h = 128$, bf16 (2 bytes), at context $s = 32{,}768$ tokens. Per token per effective layer the cache holds K and V: $2 \times 8 \times 128 \times 2 = 4{,}096$ bytes. Then

$$
64 \times 4{,}096 \times 32{,}768 = 8{,}589{,}934{,}592 \text{ bytes} = 8.0 \text{ GiB},
$$

exactly what Qwen3-32B (64 distinct layers, same attention shape) needs. Keep only the last loop's cache (Ouro at decode; Dory1.0 by default) and 16 layers' worth remains: 2.0 GiB. The looped weights are a quarter of the dense ones; the cache is the same unless you share it.

Other costs: engines assume one visit per layer per token, pipeline parallelism (M13) must handle a revisited stage, and adaptive depth makes batched decoding ragged.

## Latent reasoning vs token chain-of-thought

### Coconut: continuous thoughts

A reasoning model (M17) computes a final hidden state $h_t \in \mathbb{R}^d$, samples *one* token from it, and feeds back only that token's embedding; the rest of $h_t$ is lost.

**Coconut** (Chain of Continuous Thought; Hao et al., Meta FAIR, Dec 2024) skips this bottleneck. Between `<bot>` and `<eot>`, the model feeds its last hidden state back *directly* as the next input embedding:

$$
E_{t+1} = h_t \quad \text{(latent mode)}, \qquad E_{t+1} = \text{Embed}(\text{sample}(W_U h_t)) \quad \text{(language mode)}.
$$

With no sampling in latent mode, the chain is differentiable. Training uses a **curriculum**: start from ordinary CoT data; at stage $k$, replace the first $k$ written reasoning steps by $k \cdot c$ continuous thoughts (with $c = 1$ or $2$), and train with the loss only on the remaining language tokens and answer. Without the curriculum, the model does not learn useful latent thoughts.

Results on GPT-2 (from the paper's Table 1):

| Method | GSM8K acc. | tokens | ProsQA acc. | tokens |
|---|---|---|---|---|
| CoT | 42.9% | 25.0 | 77.5% | 49.4 |
| No CoT | 16.5% | 2.2 | 76.7% | 8.2 |
| Coconut | 34.1% | 8.2 | 97.0% | 14.2 |

On ProsQA, a graph-search task, Coconut beats written CoT with fewer tokens; the continuous thought keeps several candidate nodes alive at once, like breadth-first search. On GSM8K, written CoT is still better. The main cost: training with $n$ latent thoughts needs $n + 1$ *sequential* forward passes (thought $t+1$'s input is thought $t$'s output), so teacher forcing is lost.

### Two ways to think in latent space

A model can compute "silently" along two axes:

- **In sequence (Coconut):** extra latent *positions*, each a full forward pass, attended to by later positions.
- **In depth (Huginn, Ouro, MoR):** extra *iterations* of the same layers at the same position, with no extra positions.

Depth recurrence trains on ordinary text with teacher forcing, needing no CoT data or curriculum; that is why it scaled to 800B-7.7T tokens while Coconut stayed at GPT-2 scale.

A third route adds a latent *objective*: **NCP-ArchPreview** (Intern-NCP Team, [arXiv 2609.10715](https://arxiv.org/abs/2609.10715), Sep 2026) also predicts the next *concept*, a product-quantized code of its own hidden states. At 8.9B it reaches OLMo-3-7B's final loss with 51.3% of the tokens (not parameter-matched), and it still writes tokens, keeping teacher forcing and token RL.

### Comparing latent and token reasoning

**Bandwidth.** A sampled token carries at most $\log_2 V$ bits: for Qwen3's vocabulary of 151,936 tokens, $\log_2 151{,}936 \approx 17.2$ bits per step. A hidden state of width $d = 5{,}120$ in bf16 is $5{,}120 \times 16 = 81{,}920$ bits. The latent channel is thousands of times wider, so it can hold superpositions of several partial solutions.

**Why token CoT still wins in production (Dec 2026).**

- *Training signal.* Token reasoning can be trained with RL on verifiable rewards (M17) using ordinary sampling; RL over continuous thoughts is an open problem.
- *Parallel training.* Token CoT trains with teacher forcing on all positions at once; Coconut does not.
- *Inspectability.* Written reasoning can be monitored; [Chain of Thought Monitorability](https://arxiv.org/abs/2507.11473) (2025, multi-lab) calls this a valuable but fragile safety tool (M21). Latent reasoning gives it up.
- *Tooling.* Inference engines, sampling, speculative decoding and caching are all built for tokens.

Every open frontier reasoning model with a public report, from DeepSeek-R1 and gpt-oss (2025) to DeepSeek-V4 and Kimi K3 (2026), reasons with written tokens. Even the looped Inkling 2 Mini and Dory1.0 write their reasoning as tokens: looping adds depth per token, not hidden thoughts. Track latent reasoning; do not build your first model on it.

## Diffusion language models

### Masked diffusion: the training objective

**Intuition.** An autoregressive (AR) model learns $p(x_i \mid x_{<i})$ and writes left to right. A masked diffusion model learns to fill in *any* subset of masked tokens given the rest, with bidirectional attention. To generate, start from a fully masked response and unmask a few tokens per step, in parallel and in any order.

**Forward (noising) process.** Pick a noise level $t \in [0, 1]$. Mask each token of the clean sequence $x_0$ independently with probability $t$, replacing it by a special `[M]` token, to get $x_t$. At $t = 0$ nothing is masked; at $t = 1$ everything is.

**Reverse model and loss.** A transformer $p_\theta$ without a causal mask predicts every masked token from $x_t$. LLaDA (Nie et al., Feb 2025) trains with

$$
\mathcal{L}(\theta) = -\,\mathbb{E}_{t \sim U[0,1],\; x_0,\; x_t}\Big[\frac{1}{t} \sum_{i=1}^{N} \mathbf{1}[x_t^i = \texttt{M}] \, \log p_\theta\big(x_0^i \mid x_t\big)\Big].
$$

Three things to notice:

1. The cross-entropy is computed only on masked positions.
2. Unlike BERT, which always masks 15%, the mask ratio $t$ is random in $[0, 1]$, so the model learns everything from "fill one blank" to "write from scratch."
3. The $1/t$ weight makes the loss an upper bound on the negative log-likelihood: $-\mathbb{E}[\log p_\theta(x_0)] \le \mathcal{L}(\theta)$. So it is a proper generative model whose bound you can compare with an AR model's perplexity.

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

To generate a response of length $n$ in $S$ steps: start with $n$ mask tokens after the prompt. At each step, the model predicts all masked positions at once; keep the most confident predictions and **remask** the rest, so about $n/S$ new tokens are committed per step. LLaDA's default is *low-confidence remasking*: remask the predictions with the lowest probability. Fewer steps $S$ is faster but lower quality, because tokens unmasked in the same step are sampled independently and can be inconsistent ("New" and "Francisco" can both be chosen for a two-token city name).

**Semi-autoregressive (block) sampling** splits the response into blocks and runs diffusion inside each block, left to right across blocks. LLaDA 8B Instruct gained a lot from it on GSM8K (78.6 vs 69.4), because end-of-sequence padding in its SFT data makes pure diffusion stop early. **Block Diffusion** (BD3-LM, Arriola et al., 2025) trains for this setting directly: causal attention *across* blocks, so earlier blocks can be KV-cached, and diffusion *within* a block, which also allows variable-length output. Plain masked diffusion with full bidirectional attention cannot reuse a KV cache across steps, because every token's representation changes when any other token is unmasked; practical systems use blocks or approximate caching.

### LLaDA, Mercury, Gemini Diffusion and the 2026 shift to conversion

- **LLaDA 8B** (Renmin University and Ant Group, Feb 2025): trained from scratch on 2.3T tokens. The base model matches LLaMA3 8B base on MMLU (65.9 vs 65.4) and leads on GSM8K (70.3 vs 48.7); the instruct model, with no RL, trails LLaMA3 8B Instruct (GSM8K 69.4 vs 78.3).
- **Mercury Coder** (Inception Labs, 2025): billed as the first commercial-scale diffusion LMs, at 737-1,109 tokens/s on H100s (Artificial Analysis), with code quality near speed-optimized AR models. **Mercury 2** ([Feb 2026](https://www.inceptionlabs.ai/blog/introducing-mercury-2)) adds reasoning at 1,009 tokens/s on Blackwell GPUs; **Mercury 3** ([Oct 2026](https://www.inceptionlabs.ai/blog/introducing-mercury-3)) is over 40x larger than Mercury 1 at about 1,000 tokens/s. Both are unreported vendor claims.
- **Gemini Diffusion** (Google DeepMind, May 2025): an experimental demo at 1,479 tokens/s, close to Gemini 2.0 Flash-Lite on code but clearly lower on GPQA Diamond (40.4% vs 56.5%).

**Convert, do not pretrain.** Since late 2025 the strong diffusion LMs are *converted* from good AR models, which already know the language; conversion only teaches them to fill blanks bidirectionally.

- **LLaDA2.0** (Ant Group / inclusionAI, [arXiv 2512.15745](https://arxiv.org/abs/2512.15745), Dec 2025): scales diffusion LMs to 100B. It converts AR MoE checkpoints with a three-phase block schedule shaped like a WSD learning-rate schedule (M12): *warm up* by growing the block size, run a *stable* phase of full-sequence diffusion, then *decay* back to small blocks for cache-friendly block decoding. After SFT and DPO it ships LLaDA2.0-mini (16B) and LLaDA2.0-flash (100B), both open.
- **DiffusionGemma** (Google DeepMind, [arXiv 2608.00146](https://arxiv.org/abs/2608.00146), Jul 2026): an open-weight diffusion LM fine-tuned from the Gemma 4 26B-A4B MoE (25.2B total, 3.85B active) with fewer than 10% of the AR model's training tokens: SFT for bidirectional denoising, then RL with sampler distillation. It refines 256-token blocks, commits about 20 tokens per forward pass, and reports about 1,500 output tokens/s at batch 1 on one H100 in FP8, against 204 tokens/s for the AR Gemma 4 (303 with MTP).
- **LLaDA2.1** ([arXiv 2602.08676](https://arxiv.org/abs/2602.08676), Feb 2026) adds *token-to-token editing*: a committed token can be rewritten later, so a "Speedy" mode unmasks aggressively and lets editing fix inconsistent picks. It also reports what it calls the first large-scale RL framework for diffusion LMs; the 100B Flash decodes 892 tokens/s on HumanEval+.
- **Clover-35B-A3B-Preview** (DiffuSpace, [arXiv 2611.24636](https://arxiv.org/abs/2611.24636), Nov 2026): an MoE block-diffusion LM at your target size: Gated DeltaNet (M09) remembers earlier blocks, softmax attention is bidirectional inside the current one. It reports SWE-bench Verified 73.6 and 680 tokens/s at batch 1 on one GB300 (internal agent workloads).

Diffusion also enters AR serving as a drafter. **DFlash** ([arXiv 2602.06036](https://arxiv.org/abs/2602.06036), Feb 2026) uses a small block-diffusion model as the *drafter* in speculative decoding (M19): it drafts a whole block in one pass, conditioned on the target's features, and the AR target verifies it, for over 6x lossless speedup, up to 2.5x more than EAGLE-3. **Uno** ([arXiv 2609.04010](https://arxiv.org/abs/2609.04010), Sep 2026) drops the separate drafter: light diffusion weights, added by cheap distillation, let the AR model sample several tokens per step from its exact distribution: up to 3x speedup, beating speculative methods at every batch size tested.

**ZAYA1.5-8B-Diffusion** (Zyphra, 8.8B total / 1.3B active MoE, open [weights](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) 9 Dec 2026, report pending) is its own drafter. Following **TiDAR** (NVIDIA, [arXiv 2511.08923](https://arxiv.org/abs/2511.08923), Nov 2025), attention is causal over the prefix and bidirectional inside the draft block, so one forward pass drafts 7 tokens by one-step masked diffusion and verifies them autoregressively. Continued pretraining adds a cross-entropy loss on fully masked blocks to next-token prediction. On Zyphra's prompts, a pass accepts 2.2 drafts (3.2 tokens committed), with output distributed exactly as AR decoding. A diffusion drafter or head is the lowest-risk way to use diffusion.

### Worked example: when is diffusion faster?

Take a 32B dense model in bf16 (64 GB of weights) on one H100 SXM (HBM bandwidth 3.35 TB/s, about 989 TFLOP/s dense bf16). Ignore the KV cache for simplicity.

*AR at batch 1.* Each token needs one full read of the weights: $64 \times 10^9 / 3.35 \times 10^{12} = 19.1$ ms, so at most about 52 tokens/s. The compute per token, $2 \times 32 \times 10^9 = 64$ GFLOP, takes only 0.065 ms: the GPU is idle 99% of the time.

*Diffusion.* Generate a 256-token block in $S = 64$ steps (4 tokens committed per step). Each step is a forward pass over 256 positions: weight read 19.1 ms, compute $2 \times 32 \times 10^9 \times 256 = 1.64 \times 10^{13}$ FLOP, which is 16.6 ms at peak or about 27.6 ms at a realistic 60% utilization. A step takes $\max(19.1, 27.6) = 27.6$ ms, so 256 tokens take $64 \times 27.6 = 1.77$ s: about 145 tokens/s, roughly 2.8x faster than AR. With $S = 32$ it is about 5.5x, at some quality cost.

The lesson: diffusion turns a memory-bound problem into a compute-bound one by doing useful work on many positions per weight read, the same trick as batching and speculative decoding (M19). At large serving batch, AR decoding is already compute-bound, so the advantage shrinks: ZAYA1.5-8B-Diffusion's speedup over its own AR decoding (one B200) falls from 2.1x at 1 request to 1.4x at 128. It also costs more FLOPs: $64 \times 256$ position-passes for 256 tokens is 64 per generated token versus 1 for AR. Measured numbers fit: DiffusionGemma commits about 20 tokens per pass and runs about 7x faster than its AR parent at batch 1.

## Memory and test-time training

### TTT layers: the hidden state is a model

M09 described DeltaNet as an RNN whose state is a matrix $S_t$ updated by an outer-product rule. **Test-time training (TTT) layers** (Sun et al., July 2024, "Learning to (Learn at Test Time)") generalize this: the hidden state is the *weights* $W$ of a small model $f(\cdot\,; W)$, and the update rule is a step of gradient descent on a self-supervised loss computed from the current token.

For token $x_t$, form a key-like view $k_t = \theta_K x_t$, a value-like target $v_t = \theta_V x_t$ and a query $q_t = \theta_Q x_t$ ($\theta$ are ordinary weights learned in pretraining). Then

$$
\ell_t(W) = \big\| f(k_t; W) - v_t \big\|^2, \qquad W_t = W_{t-1} - \eta \, \nabla_W \ell_t(W_{t-1}), \qquad z_t = f(q_t; W_t).
$$

If $f$ is linear, $f(k; W) = W k$, the gradient is $2(W k_t - v_t) k_t^\top$, so

$$
W_t = W_{t-1} - 2\eta\,(W_{t-1} k_t - v_t)\, k_t^\top ,
$$

which is the **delta rule** of DeltaNet (M09) with step size $\beta = 2\eta$. So TTT-Linear is DeltaNet seen as online learning. TTT-MLP makes $f$ a two-layer MLP, a more expressive memory than any matrix. At 125M to 1.3B parameters, TTT layers keep reducing perplexity with more context past 16k tokens, where Mamba plateaus; TTT-MLP had memory-I/O problems.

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

The memory joins attention as extra context tokens (**MAC**), a gated branch next to sliding-window attention (**MAG**), or a layer (**MAL**); updates are applied chunk-wise as matrix multiplications. The largest reported model is 760M parameters on 30B tokens, where Titans (MAC) beats Transformer++ and linear recurrent baselines, with claimed scaling past 2M-token contexts.

### Large chunks and where TTT stands

Per-token TTT updates are slow on GPUs. **LaCT** ("Test-Time Training Done Right," May 2025) updates the fast weights once per *large* chunk (2K to 1M tokens), raising hardware utilization by orders of magnitude and allowing a nonlinear state of up to 40% of the parameters; its largest demo is a 14B video diffusion model. **TTT-E2E** ([arXiv 2512.23675](https://arxiv.org/abs/2512.23675), Dec 2025) is a transformer with 8K sliding-window attention that, at test time, trains one MLP in each of its last quarter of blocks on the context by next-token prediction, from a meta-learned start; a second, frozen MLP keeps pretrained knowledge. At 3B parameters and 164B tokens it scales with context like full attention (Mamba 2 and Gated DeltaNet do not) and prefills 128K 2.7x faster.

The linear special cases (DeltaNet, Gated DeltaNet, KDA) ship in hybrid models (M09); deep, nonlinear test-time memories remain research as of December 2026.

## Native multimodality and unified tokenizers

The design space has three families.

1. **Late fusion (adapter).** A pretrained vision encoder's embeddings are projected into the LM as "soft tokens": Gemma 3 turns each image into 256 soft tokens from a frozen 400M SigLIP encoder. Cheap and good for *understanding*, but the LM cannot *generate* images.
2. **Early fusion with discrete tokens.** A VQ tokenizer turns an image into codebook indices, and one transformer models one interleaved token stream. **Chameleon** (Meta, May 2024) encodes a $512 \times 512$ image into 1,024 tokens from an 8,192-entry codebook and needed QK-norm and z-loss to stop divergence at 34B: mixing modalities stresses stability. The cost: discrete image tokens lose detail, and images become long sequences.
3. **Hybrid continuous/discrete.** **Transfusion** (Meta, Aug 2024) trains one transformer with next-token loss on text and diffusion loss on continuous image patches, scaling better than discrete image tokens. **Janus-Pro** (DeepSeek, Jan 2025) uses separate visual encoders for understanding and generation.

Production: **Llama 4** (Meta, April 2025) uses early fusion of text and vision tokens in one backbone. **Qwen3-Omni** (Sep 2025) handles text, image, audio and video in a Thinker-Talker MoE without reported loss versus single-modal Qwen models. The **Byte Latent Transformer** (Meta, Dec 2024) replaces the tokenizer with entropy-based byte patches, matching tokenized models up to 8B parameters. **ERNIE 5.0** (Baidu, [arXiv 2602.04705](https://arxiv.org/abs/2602.04705), Feb 2026) trains all four modalities from scratch in one ultra-sparse MoE whose modality-agnostic router shares one expert pool. For a first 30-40B text model, keep a BPE tokenizer (M05) and, if you need vision, add a late-fusion adapter after pretraining.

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
| Linear-attention / SSM hybrids | 5 | Gated DeltaNet in Qwen3.5, KDA in Kimi K3, Mamba-2 in Nemotron 3 (M09) |
| Early-fusion multimodality | 4 | Llama 4 |
| Diffusion LMs | 4 (converted / commercial) | LLaDA2.0/2.1-flash 100B and DiffusionGemma 25B converted from AR; Clover-35B-A3B (Nov 2026); Mercury 2 and 3 (API, no report) |
| Diffusion as a speculative drafter | 4 | DFlash, the drafter of Meta's dense Muse Glimmer 30B (Aug 2026); self-drafting ZAYA1.5-8B-Diffusion (Dec 2026) |
| Looped LMs | 3 | Ouro 2.6B / 7.7T tokens; Dory1.0-4B / 6T; Inkling 2 Mini 26.4B (Nov 2026); compute-matched wins claimed; LoopTitan credits them mostly to shape |
| Mixture-of-Recursions | 2 | 135M-1.7B |
| TTT layers, Titans | 2 | 1.3B; 760M / 30B tokens |
| Coconut | 2 | GPT-2 |
| HRM, TRM | 1 | ARC-AGI and puzzles, not LMs |

### Questions to ask any paper

- **Is the baseline matched on compute, not just parameters?** A looped 1B model with a 4B model's FLOPs must face a 4B model. Is the gain from the idea or a confound (LoopTitan)?
- **Is the baseline strong?** Modern recipe (M10, M12), tuned LR, same data. Is inference cost (KV cache, batching, kernels) counted?
- **What scale?** Advantages flip with scale, in both directions.
- **Perplexity or downstream?** Perplexity gains may not transfer to agentic tasks: in the [Mistral Large 4 report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) (2026), a layout that cut the KV cache 16x at negligible perplexity cost failed agentic evals after SFT, forcing "model surgery" back to full attention (M09).
- **Does it survive post-training?** SFT and RL (M15-M17); diffusion and latent models need new RL algorithms.
- **Are weights and code released?** Reproduction by others is the strongest signal.

### What this means for your build

Spend your main budget on the proven recipe: a dense or MoE decoder with GQA/MLA, perhaps hybrid attention, and MTP (O02). Two emerging ideas are cheap enough to use *around* it: a diffusion drafter (DFlash), head (Uno) or self-drafting block (ZAYA1.5) for low-latency serving, and, after release, an AR-to-diffusion conversion for a fast-decoding variant. Explore a new backbone only as a side track at 1B scale with matched-FLOP baselines (for example a looped variant of your ablation model with Parcae-style stable injection, tested against a deeper, narrower MoE under Muon), and promote it only if it wins at two scales and on agentic evals.

## How frontier labs do it

- **DeepSeek (2024-2026):** shipped MLA, fine-grained MoE, MTP and sparse attention only after controlled ablations (M09).
- **Diffusion:** Google's open [DiffusionGemma](https://arxiv.org/abs/2608.00146) (Jul 2026); Inception's Mercury 2 and 3 (2026), API only; inclusionAI's LLaDA2.0 (Dec 2025) and LLaDA2.1 with editing and RL (Feb 2026); DiffuSpace's open Clover-35B-A3B-Preview (Nov 2026); Zyphra's self-drafting ZAYA1.5-8B-Diffusion (Dec 2026).
- **Thinking Machines (Nov 2026):** Inkling 2 Mini combines looping with expert pruning in midtraining (384 to the 128 most-used) and NVFP4 expert layers from pretraining through RL.
- **NVIDIA:** Nemotron 3 ships a hybrid Mamba + attention + MoE stack up to 550B-A55B: the most mature "non-transformer" idea is a hybrid.
- **Meta:** Chameleon, Transfusion, Coconut and BLT (2024) as research; Llama 4 shipped early fusion; Muse Glimmer 30B (Aug 2026) ships a DFlash drafter.
- **What no lab has shipped (Dec 2026):** a looped model above 30B total, a latent-reasoning model, or a deep test-time-memory flagship.

## Common mistakes and misconceptions

- "A looped 1B model costs as much as a 1B model to run" → Compute and KV cache scale with the effective depth $U \cdot r$; only weight memory scales with unique parameters. Huginn at $r = 32$ costs about as much per token as a dense 50B.
- "Looping more at inference always helps" → Only within the range training made stable: Ouro, trained at 4 loops, drifts down at 6-8. Even inside that range gains saturate: Inkling's research checkpoint gains 20 points on SWE-bench Verified from the second pass and 0.3 from the fifth.
- "Latent reasoning is strictly better because hidden states carry more information than tokens" → Wider bandwidth, but it loses teacher-forced training, RL on sampled tokens and readable reasoning; on GSM8K, Coconut still trails written CoT.
- "Diffusion LMs are faster because they use fewer FLOPs" → They usually use *more* FLOPs per generated token; they are faster at small batch because they do useful work on many positions per weight read.
- "A diffusion LM's masked loss is just BERT's MLM loss" → BERT masks a fixed 15% and is not generative; masked diffusion samples the mask ratio uniformly in $[0,1]$ and weights by $1/t$, making the loss a bound on the negative log-likelihood.
- "Test-time training means fine-tuning the whole model on each prompt" → TTT layers update only small fast weights, reset per sequence; the outer weights stay fixed.
- "A strong result at 400M parameters means it will work at 32B" → Results flip with scale and baseline strength; require matched-compute wins at two scales.

## Lab

**L16 · Looped (Recurrent-Depth) Transformer** (`labs/l16_looped_transformer/`). You build a Huginn-style model (prelude, weight-shared core run $r$ times with concat input injection, coda): the forward pass with truncated backprop, a parameter report against an unrolled model of the same compute, log-normal Poisson loop sampling and a training loop; then you measure loss against the loop count at inference.

```bash
uv run pytest tests/labs/test_l16_looped_transformer.py                          # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l16_looped_transformer.py      # your attempt
```

## Read more

- [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171) — Huginn: the full recurrent-depth recipe.
- [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741) — Ouro: learned exit, capacity vs manipulation.
- [Mixture-of-Recursions](https://arxiv.org/abs/2507.10524) — routers for per-token recursion depth and recursion-aware KV caching.
- [Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769) — Coconut: continuous thoughts, curriculum, BFS-like behavior.
- [Parcae: Scaling Laws For Stable Looped Language Models](https://arxiv.org/abs/2604.12946) — looping as a dynamical system, the stability fix, and loop/data scaling laws.
- [LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?](https://arxiv.org/abs/2611.34821) — matched controls show looped-MoE gains come mostly from shape.
- [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) — open looped MoE (Nov 2026): loop placement, gating, pruning, FP4.
- [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) — LLaDA: masked diffusion loss, likelihood bound, remasking.
- [Block Diffusion](https://arxiv.org/abs/2503.09573) — interpolating AR and diffusion; KV caching across blocks.
- [LLaDA2.0: Scaling Up Diffusion Language Models to 100B](https://arxiv.org/abs/2512.15745) — the AR-to-diffusion conversion recipe.
- [Learning to (Learn at Test Time): RNNs with Expressive Hidden States](https://arxiv.org/abs/2407.04620) — TTT layers; read with M09's DeltaNet section.
- [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663) — surprise-based neural memory with momentum and forgetting.

## Key terms

- **ACT (Adaptive Computation Time)** — a learned per-step halting probability that decides when a position stops.
- **Prelude / core / coda** — the input-embedding layers, the looped block, and the output layers of a recurrent-depth model.
- **Input injection** — feeding the input embedding $e$ into every loop iteration.
- **Truncated backpropagation** — gradients only through the last $k$ iterations, to cap training memory.
- **Spectral norm (of a loop)** — the largest stretch factor of one loop's linear part; above 1, repeated loops blow up.
- **Exit gate** — a per-loop head giving the probability of stopping there.
- **Mixture-of-Recursions (MoR)** — a recursive transformer whose router assigns each token its own depth.
- **Latent reasoning** — reasoning steps computed as hidden states, not written tokens.
- **Masked diffusion LM** — predicts masked tokens at all mask ratios; generates by iterative unmasking.
- **Block (semi-autoregressive) diffusion** — diffusion within blocks, autoregression across blocks.
- **AR-to-diffusion conversion** — training a pretrained AR model further with a masked-diffusion objective.
- **Block-diffusion drafter** — a small diffusion model that drafts a token block in one pass for an AR target to verify.
- **Test-time training (TTT) layer** — a layer whose hidden state is a small model trained by gradient steps while reading.
- **Surprise (Titans)** — the gradient of the memory's associative loss; large when the memory predicts the input badly.
- **Early fusion** — one transformer models an interleaved stream of all modalities from the start.
- **Late fusion** — a separate encoder's embeddings enter a pretrained LM as soft tokens.
- **Parameter revisit** — running the same weights more than once per token; LoopTitan separates it from shape.
