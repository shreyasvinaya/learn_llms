# M12 · Pretraining: Objective, Scaling Laws and Recipe

> Pretraining is where more than 90% of a 30-40B model's compute and almost all of its knowledge go in; a wrong token budget, learning rate or precision choice here costs millions of GPU-dollars and cannot be fixed by post-training.

## Learning goals

- You can write the next-token pretraining loss, say what it measures, and describe what a base model has and has not learned.
- You can explain the difference between the Kaplan (2020) and Chinchilla (2022) scaling laws, derive the compute-optimal split of a FLOP budget, and explain why 2025 models train far past 20 tokens per parameter.
- You can turn a model size and token count into FLOPs, GPU-hours, days and dollars, and sanity-check the result against published runs.
- You can choose the optimizer split (AdamW or Muon), batch size, peak learning rate, warmup, schedule (cosine or WSD) and weight decay for a 32B run, and explain how muP or fitted laws let you tune them on small models.
- You can explain bf16 vs fp16 vs fp8 vs fp4 training, why fp16 needs loss scaling, how DeepSeek-V3 made FP8 training work, and what NVFP4 pretraining keeps in higher precision.
- You can diagnose loss spikes, name the standard fixes (z-loss, QK-norm, initialization, restart-and-skip), and set up monitoring and checkpointing.
- You can explain the multi-token prediction objective and plan the small-scale ablations to run before the big run.

## Watch first

- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 9: Scaling laws 1](https://www.youtube.com/watch?v=6Q-ESEmDf4Q) — Tatsunori Hashimoto, Stanford Online, ~65 min. Power laws, data vs model scaling, Kaplan vs Chinchilla and IsoFLOP curves. Watch for how a scaling law is fitted in practice.
- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 11: Scaling laws 2](https://www.youtube.com/watch?v=OSYuUqGBQxw) — Tatsunori Hashimoto, Stanford Online, ~78 min. How recent models (MiniCPM, DeepSeek) set batch size and learning rate with scaling laws, WSD schedules, and a clear explanation of muP.
- [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) — Andrej Karpathy, ~4 h. The practical side: bf16 autocast, TF32, gradient clipping, LR warmup and cosine decay, weight decay groups, gradient accumulation to reach a 0.5M-token batch, and computing MFU. Watch hours 2-3.

## The pretraining objective

### Next-token cross-entropy

Pretraining is self-supervised: take a huge token stream, cut it into sequences of $T$ tokens (4,096 to 8,192 in 2025 recipes), and at every position predict the next token. With $x_{<t}$ the tokens before position $t$ and $p_\theta$ the model's softmax output,

$$\mathcal{L}(\theta) = -\frac{1}{T}\sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t}).$$

This is the cross-entropy between the data distribution and the model, in nats per token (M05). Its exponential is the **perplexity**. Because losses in nats per token depend on the tokenizer, compare models with different vocabularies in **bits per byte**: total nats divided by $\ln 2$ and by the number of UTF-8 bytes.

Two practical details:

- **Packing.** Documents are concatenated with an end-of-text token and cut into fixed-length sequences, so no compute is wasted on padding. Llama 3 also uses an attention mask that blocks attention across document boundaries inside a sequence; it reports limited impact in standard pretraining but importance for long-sequence continued pretraining (M14).
- **Every position is a training example.** One 8,192-token sequence gives 8,191 targets, which is why decoder-only next-token prediction is so data-efficient compared with masked objectives (M07).

### What a base model learns

Minimizing this loss over 10-40T tokens forces the model to compress the text. To predict well it must learn spelling and grammar, facts ("the capital of France is"), code syntax and semantics, arithmetic patterns, the structure of arguments, and **in-context learning**: using the examples in the prompt to predict what comes next.

Two useful mental models:

- **A compressor with a knowledge budget.** Allen-Zhu and Li (2024) measured, on synthetic biographies, that language models store about 2 bits of factual knowledge per parameter (and still do when quantized to int8). By that rule a 32B model holds at most about 64 Gbit, or 8 GB, of raw facts. More parameters means more capacity; more tokens means filling it better.
- **A document completer, not an assistant.** A base model continues text in the style of its training data. Ask it a question and it may write three more questions, because forum pages look like that. Instruction following, refusals and chat format come from post-training (M15-M17). Reasoning traces at scale come from RL (M17), but the base model must already contain the pieces.

### Distillation pretraining

A lab with a stronger model can replace the one-hot target with the teacher's distribution: the loss becomes $\mathrm{KL}(p_{\text{teacher}} \,\|\, p_\theta)$ per position, which says *how likely* every plausible next token is, far more signal than one correct ID. Storing full distributions for 10T tokens is impossible, so labs keep the top entries: Gemma 3 (Mar 2025) sampled 256 logits per token; Meta's dense Muse Glimmer 30B (Aug 2026) logged its teacher's top 256 logits, trained on KL alone for 95% of pretraining, then on plain cross-entropy for the last 5%. Without a bigger in-house teacher, next-token cross-entropy is your objective.

The loss falls smoothly with scale, but individual skills can appear to jump when you measure them with all-or-nothing metrics such as exact-match accuracy. This is why labs track both loss and downstream evals during pretraining (see "Small-scale ablations before the big run").

## Scaling laws

### Power laws in N, D and C

Let $N$ be the number of parameters, $D$ the number of training tokens and $C$ the training compute in FLOPs. For a fixed recipe, the final loss follows smooth power laws over many orders of magnitude. Chinchilla (Hoffmann et al., 2022) fitted

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}},$$

where $E$ is the irreducible loss of the data (its entropy), the $A/N^\alpha$ term is the penalty for a finite model, and the $B/D^\beta$ term the penalty for finite data. Their published fit is $E = 1.69$, $A = 406.4$, $B = 410.7$, $\alpha = 0.34$, $\beta = 0.28$. Training compute is

$$C \approx 6ND,$$

because each token costs about $2N$ FLOPs forward and $4N$ backward (M07). The question every pretraining run must answer is: for a budget $C$, what $N$ and $D$ give the lowest loss?

### Kaplan (2020) vs Chinchilla (2022)

The two papers gave very different answers.

| | Kaplan et al. (OpenAI, 2020) | Hoffmann et al. "Chinchilla" (DeepMind, 2022) |
|---|---|---|
| Optimal size | $N_{\text{opt}} \propto C^{0.73}$ | $N_{\text{opt}} \propto C^{0.50}$ (0.46-0.50 by method) |
| Optimal tokens | $D_{\text{opt}} \propto C^{0.27}$ | $D_{\text{opt}} \propto C^{0.50}$ (0.50-0.54) |
| Practical advice | grow the model much faster than the data | grow both equally; about 20 tokens per parameter |
| Flagship evidence | GPT-3: 175B on 300B tokens | Chinchilla 70B on 1.4T tokens beat Gopher 280B on 300B tokens, same compute |

Chinchilla's three methods (fixed-size training curves, IsoFLOP profiles, and the parametric fit) all said: double the compute, multiply both $N$ and $D$ by about $\sqrt{2}$. Their projections keep a ratio near 20 tokens per parameter: 67B with 1.5T tokens, 175B with 3.7T, 1T with 21.2T.

Why did Kaplan get a different answer? Later work explained it:

- **Pearce and Song (2024)** showed that most of the gap comes from Kaplan counting only **non-embedding** parameters and fitting at small scale, where embeddings are a big fraction of the model. Redoing Chinchilla's analysis under those conditions reproduces Kaplan-like exponents.
- **Porian et al. (2024)** reproduced Kaplan's law and removed the gap by fixing three things: counting the last-layer (output head) compute, using a warmup suited to small models, and tuning the optimizer per scale. With these fixed they get Chinchilla's law. They also found that a carefully matched LR decay, Chinchilla's own explanation, was not essential.
- **Besiroglu et al. (Epoch AI, 2024)** refitted Chinchilla's parametric approach from the paper's plots and found the published fit inconsistent with the other two methods (and its confidence intervals implausibly narrow); their refit agrees with the IsoFLOP results.

The lesson for you: scaling-law exponents depend on what you count and how well you tune each small run. Fit your own law with your own tokenizer, data and recipe, and count total parameters and total compute.

### Deriving the compute-optimal split

Minimize $L(N, D)$ subject to $6ND = C$. Substitute $D = C/(6N)$:

$$L(N) = E + A N^{-\alpha} + B \Big(\frac{C}{6N}\Big)^{-\beta}.$$

Set $dL/dN = 0$:

$$-\alpha A N^{-\alpha - 1} + \beta B \Big(\frac{C}{6}\Big)^{-\beta} N^{\beta - 1} = 0 \;\Rightarrow\; N^{\alpha+\beta} = \frac{\alpha A}{\beta B}\Big(\frac{C}{6}\Big)^{\beta}.$$

So

$$N_{\text{opt}} = G \Big(\frac{C}{6}\Big)^{\frac{\beta}{\alpha+\beta}}, \qquad D_{\text{opt}} = G^{-1} \Big(\frac{C}{6}\Big)^{\frac{\alpha}{\alpha+\beta}}, \qquad G = \Big(\frac{\alpha A}{\beta B}\Big)^{\frac{1}{\alpha+\beta}}.$$

The exponent of $N_{\text{opt}}$ is $\beta/(\alpha+\beta)$: if data returns diminish faster than model returns ($\beta < \alpha$), spend relatively more on the model. With $\alpha = 0.34$, $\beta = 0.28$ it is 0.45, close to Chinchilla's 0.46.

Warning: plug the published constants into $G$ and you get about 80-100 tokens per parameter in the $10^{23}$-$10^{24}$ FLOP range, not 20. That is exactly the inconsistency Epoch AI found in the parametric fit. The widely used rule comes from the IsoFLOP method, which says $D \approx 20N$. Combined with $C = 6ND$:

$$C = 6N \cdot 20N = 120 N^2 \;\Rightarrow\; N_{\text{opt}} = \sqrt{C/120}, \quad D_{\text{opt}} = 20 N_{\text{opt}}.$$

Worked numbers for a 32B model:

- Chinchilla-optimal data: $20 \times 32\text{B} = 640\text{B}$ tokens, costing $6 \times 32\times10^9 \times 6.4\times10^{11} = 1.23 \times 10^{23}$ FLOPs.
- Conversely, a budget of $2.88 \times 10^{24}$ FLOPs (what a 32B on 15T tokens costs) is compute-optimal for $N = \sqrt{2.88\times10^{24}/120} \approx 155\text{B}$ on $3.1\text{T}$ tokens.

Llama 3 fitted its own IsoFLOP law over $6 \times 10^{18}$ to $10^{22}$ FLOPs and predicted that its $3.8 \times 10^{25}$-FLOP budget was best spent on 402B parameters and 16.55T tokens, about 41 tokens per parameter. They chose 405B. The optimum shifts with data quality and recipe, and the IsoFLOP curves flatten at large compute, so being off by 2× in size costs little loss.

### Over-training for inference

Chinchilla minimizes **training** compute for a given loss. But a deployed model's lifetime cost is training plus inference, and inference costs about $2N$ FLOPs per generated token forever. If you will serve trillions of tokens, a smaller model trained on many more tokens is cheaper overall (Sardana et al., 2024). The extra tokens still help, with diminishing returns, because the $B/D^\beta$ term keeps shrinking.

| Model | Params | Pretraining tokens | Tokens per parameter |
|---|---|---|---|
| Chinchilla (2022) | 70B | 1.4T | 20 |
| OLMo 2 32B (2025) | 32B | about 6T (+ mid-training) | about 190 |
| OLMo 3 32B (2025) | 32B | 5.5T | about 170 |
| DeepSeek-V3 (2024) | 37B active | 14.8T | 400 (per active param) |
| Llama 3 8B (2024) | 8B | about 15T | about 1,900 |
| Qwen3-32B (2025) | 32.8B | about 36T | about 1,100 |
| SmolLM3 (2025) | 3B | 11.2T | about 3,700 |
| DeepSeek-V4-Flash (2026) | 13B active | 32T | about 2,500 (per active param) |

Llama 3 states the point directly: its smaller models were trained far beyond compute-optimal and "perform better than compute-optimal models at the same inference budget". For your 32B, Chinchilla-optimal (640B tokens) is a floor, not a target. A realistic 2026 budget is 5-15T tokens, and the binding constraint is usually the amount of high-quality unique data (D01-D07), not compute.

## Compute math: from 6ND to dollars

### FLOPs

$$C_{\text{train}} \approx 6 N D$$

where for an MoE $N$ is the active parameter count (M11). This ignores attention's quadratic part. A better per-token estimate (Kaplan et al.) adds $6\, n_{\text{layer}}\, T\, d_{\text{attn}}$ for training, where $T$ is the context length and $d_{\text{attn}}$ the total query width. For Qwen3-32B ($n_{\text{layer}} = 64$, $d_{\text{attn}} = 64 \times 128 = 8192$) at $T = 4096$ that is $1.29 \times 10^{10}$ FLOPs per token against $6N = 1.97 \times 10^{11}$, about 6.5% extra (about half of that with causal-aware attention kernels). At 32k context it grows eightfold, which matters for long-context stages (M14).

### GPU-hours, days and cost

Divide by what a GPU actually delivers:

$$\text{GPU-hours} = \frac{C}{\text{peak FLOP/s} \times \text{MFU} \times 3600}, \qquad \text{days} = \frac{\text{GPU-hours}}{n_{\text{GPU}} \times 24}, \qquad \text{cost} = \text{GPU-hours} \times \text{price}.$$

**MFU (model FLOPs utilization)** is useful model FLOPs per second divided by the hardware peak. The H100 SXM's dense BF16 peak is about 989 TFLOP/s (the 1,979 figure on spec sheets assumes 2:4 sparsity for BF16, or is the dense FP8 figure). Good large dense runs reach 35-45% MFU: Llama 3 405B reports 38-43% on up to 16K H100s; OLMo 3 reports 41% for its 32B (1,960 tokens per second per GPU at 8,192 context). M13 explains where the rest goes.

```python
def plan(n_params, n_tokens, n_gpus, peak=989e12, mfu=0.40, usd_per_hour=2.0):
    flops = 6 * n_params * n_tokens
    gpu_hours = flops / (peak * mfu * 3600)
    return dict(flops=flops, gpu_hours=gpu_hours,
                days=gpu_hours / n_gpus / 24, cost_usd=gpu_hours * usd_per_hour)

print(plan(32e9, 15e12, n_gpus=1024))
# flops 2.88e24, gpu_hours 2.02e6, days 82, cost_usd 4.0e6
```

### Worked example: a 32B model on 15T tokens

- FLOPs: $6 \times 32\times10^9 \times 15\times10^{12} = 2.88 \times 10^{24}$.
- H100-hours at 40% MFU: $2.88\times10^{24} / (989\times10^{12} \times 0.4 \times 3600) = 2.02$ million.
- On 1,024 H100s: $2.02\text{M}/1024/24 = 82$ days. On 2,048: 41 days.
- At \$2 per GPU-hour: about \$4.0M for the final run only.

Sanity checks against published runs:

- **Qwen3-32B** on 36T tokens: $6 \times 32.8\text{B} \times 36\text{T} = 7.1 \times 10^{24}$ FLOPs, about 5.0M H100-hours at 40% MFU, about \$12M at \$2.50 per hour. (Lab L12 reproduces this.)
- **OLMo 3 32B** reports that pretraining on 5.5T tokens took about 9.5 days on 512 H100s plus 35 days on 1,024, including crash recovery: about 0.98M GPU-hours. The formula at 41% MFU gives 0.72M. The 35% gap is real-world overhead: restarts, slow nodes, evaluation and checkpointing. Budget at least 30% for it.
- **DeepSeek-V3** reports 2.664M H800 GPU-hours for 14.8T tokens with 37B active parameters (180K hours per trillion tokens on 2,048 GPUs). That is about 35% of BF16 peak, achieved with FP8 matrix multiplies and heavy MoE communication. The famous "\$5.576M" (at \$2 per hour, including context extension and post-training) covers the final run only, not research, ablations or failed runs.
- **DeepSeek-V4-Flash** (Apr 2026, 13B active on 32T tokens): $6 \times 13\text{B} \times 32\text{T} \approx 2.5 \times 10^{24}$ FLOPs, slightly less than our dense 32B on 15T. An MoE turns the same budget into many more tokens (M11).

## Hyperparameters

### Batch size and the critical batch size

The batch size $B$ (in tokens) trades steps for parallelism. Each step's gradient is an estimate of the true gradient $G$ with per-example noise covariance $\Sigma$. McCandlish et al. (2018) defined the **gradient noise scale**

$$B_{\text{noise}} = \frac{\operatorname{tr}(\Sigma)}{|G|^2}.$$

Below $B_{\text{noise}}$, the noise dominates, and doubling the batch almost halves the steps needed (near-perfect data parallelism). Far above it, a bigger batch gives the same update with more compute, so you waste tokens. The **critical batch size** $B_{\text{crit}}$ is where you get a good compromise between steps and total tokens.

Two facts matter for planning:

- $B_{\text{crit}}$ **grows during training**. As the loss falls, the true gradient shrinks relative to the noise. Kaplan fitted $B_{\text{crit}}(L) = B_*/L^{1/\alpha_B}$ with $B_* \approx 2\times10^8$ tokens and $\alpha_B \approx 0.21$ on their data. That is why large runs **ramp the batch size**.
- $B_{\text{crit}}$ scales mainly with **data size, not model size** (Zhang et al., 2024, on 85M-1.2B models). A 32B model trained on 15T tokens can use batch sizes similar to a 7B on the same tokens.

What real runs do: Llama 3 405B used 4M tokens, then 8M after 252M tokens, then 16M after 2.87T tokens. DeepSeek-V3 ramped from 3,072 to 15,360 sequences of 4,096 tokens (12.6M to 62.9M tokens) over the first 469B tokens; DeepSeek-V4 ramps to 75.5M (Flash) and 94.4M (Pro). Mistral Large 4 ramps 40M → 80M → 160M, the final size running for the last 50% of tokens. OLMo 3 32B used a fixed 8M tokens.

**The ramp is now contested.** Qwen's Qwen3.8-Next report (Aug 2026, Muon optimizer) found that for a 10.8B-total MoE on 4T tokens, ramping up to a 25.2M-token batch ended no better than starting at 25.2M and took 18.8% more optimizer steps; loss rose sharply *below* the fitted batch size and was flat above it. Test the ramp in your own ablations. For a 32B on 10-15T tokens with AdamW, a batch of about 8-16M tokens (2,000-4,000 sequences of 4,096) after a short ramp is a sound starting point.

### Learning rate and warmup

The peak learning rate is the most important hyperparameter. Under standard parametrization (normal init with fixed std, one global LR), the best LR **falls with model size** at a fixed batch size: DeepSeek-V3 (37B active) used $2.2\times10^{-4}$ and Llama 3 405B $8\times10^{-5}$. Batch size pushes the other way, since a bigger batch gives a less noisy gradient that tolerates a larger step: OLMo 3 used $3\times10^{-4}$ for its 7B (4M-token batch) and $6\times10^{-4}$ for its 32B (8M-token batch), and notes that the higher LR is "somewhat compensated" by the larger batch. Published LRs are therefore only starting points; tune yours (see muP below).

**Warmup** raises the LR linearly from 0 over the first steps: 2,000 steps in OLMo 2/3, DeepSeek-V3 and DeepSeek-V4, 8,000 in Llama 3 405B. Early on, Adam's second-moment estimates are based on few steps and gradients are large and correlated, so full-size updates can push the model into a bad region that it never leaves. Warmup is cheap insurance; a few thousand steps is under 1% of a 500,000-step run.

### Schedules: cosine vs WSD

**Cosine decay** (Chinchilla, Llama 3, OLMo 2): after warmup, $\eta_t = \eta_{\min} + \tfrac{1}{2}(\eta_{\max} - \eta_{\min})(1 + \cos(\pi t/T_{\text{total}}))$, usually to 10% of peak. Chinchilla showed the cycle length must match the run: a cosine planned for a longer run under-trains. The problem: you must fix the total length in advance, and every checkpoint before the end is "not finished".

**Warmup-Stable-Decay (WSD)** (MiniCPM, 2024): warm up, hold a constant LR for most of training, then decay quickly (often over the last 10-20% of tokens). Hägele et al. (2024) showed that a constant LR plus a short cooldown matches cosine and scales just as predictably. The benefits are practical:

- You can branch a cooldown from any stable checkpoint, so one run gives models at several token counts (useful for scaling-law fits).
- You can extend training without restarting the schedule.
- The decay phase is where **mid-training** happens: labs switch to their highest-quality data mix as the LR anneals (M14).

```mermaid
flowchart LR
  W[warmup: 0 to peak over ~2k steps] --> S[stable: constant peak LR for ~80-90% of tokens]
  S --> D[decay: fast drop to ~0-10% of peak, high-quality data mix]
  S -. branch any checkpoint .-> D2[extra cooldown for an ablation or intermediate model]
```

Real schedules mix the two. DeepSeek-V3 held $2.2\times10^{-4}$ until 10T tokens, cosine-decayed to $2.2\times10^{-5}$ over 4.3T tokens, then used two short constant stages (333B tokens at $2.2\times10^{-5}$, 167B at $7.3\times10^{-6}$). DeepSeek LLM (2024) used a step schedule: drop to 31.6% of peak after 80% of tokens and to 10% after 90%. Llama 3 used cosine plus a linear anneal to zero over the last 40M tokens with checkpoint averaging. OLMo 2 truncated a cosine and then linearly decayed to zero during mid-training. DeepSeek-V4-Flash (2026) is WSD-shaped: 2,000 warmup steps, hold $2.7\times10^{-4}$ for most of training, cosine to $2.7\times10^{-5}$ near the end (Pro: $2.0\times10^{-4}$ to $2.0\times10^{-5}$).

### Weight decay

AdamW applies **decoupled weight decay**: $w \leftarrow w - \eta(\hat u + \lambda w)$, where $\hat u$ is the Adam update and $\lambda$ the decay coefficient. The standard value is $\lambda = 0.1$ (DeepSeek-V3, DeepSeek-V4, and Llama 3's scaling-law runs). Rewrite it as $w \leftarrow (1 - \eta\lambda) w - \eta \hat u$: the weights are an exponential moving average of recent updates with a time constant of $1/(\eta\lambda)$ steps. At $\eta = 3\times10^{-4}$ and $\lambda = 0.1$ that is about 33,000 steps. So if you change the LR, the effective memory of the weights changes too; think in terms of $\eta\lambda$, not $\lambda$ alone.

Do not decay **embeddings, norm gains or biases**: OLMo 2 found that decaying embeddings shrank their norms and raised early gradient norms, so it removed decay there.

### The 2026 optimizer default: Muon for matrices

By 2026 most open frontier runs train hidden weight matrices with **Muon** (M02): each matrix's momentum update is orthogonalized by a few Newton-Schulz iterations, so every direction moves by a similar amount. Kimi K2 (as MuonClip), GLM-5, DeepSeek-V4 and Qwen3.8/Qwen4 use it. For the recipe:

- **Split the parameters.** Muon on 2-D hidden matrices; AdamW on embeddings, output head, norm gains, routers and gates (DeepSeek-V4: $\beta = (0.9, 0.95)$, weight decay 0.1).
- **Match update size.** DeepSeek-V4 rescales each Muon update to an RMS of 0.18 so AdamW-style learning rates and weight decay carry over.
- **Refit your hyperparameter laws.** Qwen found its new architecture plus Muon moved the optimal LR and batch size substantially upward versus its Qwen3.5 recipe.
- **Expect a modest gain.** With well-tuned AdamW baselines, the speedup of matrix optimizers falls from about 1.4× at 0.1B to about 1.1× at 1.2B parameters (Wen et al., 2025).

AdamW remains defensible: Mistral Large 4 (2026) stayed on it, with betas $(0.975, 0.975)$.

### muP and hyperparameter transfer

You cannot sweep learning rates on a 32B model. You want to tune on a 100M-parameter **proxy** and transfer. Under standard parametrization this fails: as width grows, the size of each update relative to the activations changes, so the best LR shifts and the proxy's optimum is wrong for the big model.

The **Maximal Update Parametrization (muP)** (Yang et al., 2022) scales initialization and per-layer learning rates with width so that every layer's update changes its output by $\Theta(1)$, independent of width. Then the best hyperparameters are approximately **width-invariant**. For Adam, with fan_in the input width of a matrix:

| Parameter group | Init variance | Adam learning rate |
|---|---|---|
| Input weights (embedding) and all biases | $1/\text{fan\_in}$ | $\eta$ (constant) |
| Hidden weights (attention and MLP matrices) | $1/\text{fan\_in}$ | $\eta / \text{fan\_in}$ |
| Output weights (unembedding) | $1/\text{fan\_in}^2$ | $\eta / \text{fan\_in}$ |

Attention also uses $1/d_{\text{head}}$ scaling instead of $1/\sqrt{d_{\text{head}}}$. In practice you pick a base width (e.g. 256), tune $\eta$ there, and scale by the width multiplier $m = d/d_{\text{base}}$:

```python
def mup_param_groups(model, base_lr, width_mult):
    """Adam muP, relative to a tuned base width: hidden/output matrices get lr / m."""
    hidden, other = [], []
    for name, p in model.named_parameters():
        is_matrix = p.ndim == 2 and "embed" not in name
        (hidden if is_matrix else other).append(p)
    return [{"params": hidden, "lr": base_lr / width_mult},
            {"params": other, "lr": base_lr}]
# Also: init hidden weights with std ~ 1/sqrt(fan_in), scale output logits by 1/width_mult.
```

Tensor Programs V tuned a 40M proxy and transferred to a 6.7B GPT-3, beating the published model, with total tuning cost about 7% of one pretraining run. muP transfers across **width**; depth needs extra rules (for example $1/\sqrt{L}$-style residual scaling), which is still an active research topic. Meta reports that Llama 4 used an in-house method ("MetaP") to set per-layer learning rates and init scales that transfer across width, depth, batch size and tokens.

### Scaling laws for hyperparameters

The alternative to muP is to fit the optimum directly. DeepSeek LLM (2024) swept small models and fitted, with $C$ in FLOPs ($C = MD$, where $M$ is the non-embedding FLOPs per token, close to $6N$) and $B$ in tokens,

$$B_{\text{opt}} = 0.2920\, C^{0.3271}, \qquad \eta_{\text{opt}} = 0.3118\, C^{-0.1250}.$$

At DeepSeek-V3's budget ($6 \times 37\text{B} \times 14.8\text{T} \approx 3.3\times10^{24}$ FLOPs) this gives $B \approx 31\text{M}$ tokens and $\eta \approx 2.7\times10^{-4}$, the same order as what V3 used (a ramp to 62.9M tokens and $2.2\times10^{-4}$). The fit is for their data and architecture, not a universal law. Qwen3 says it set the LR schedule and batch size of every model from scaling laws fitted per training stage. Porian et al. (2024) add a practical warning: at smaller batch sizes, tuning AdamW's $\beta_2$ matters too. Any such law belongs to one optimizer and architecture (see "The 2026 optimizer default").

## Mixed precision

### bf16 vs fp16 and loss scaling

| Format | Sign / exponent / mantissa bits | Largest value | Typical use |
|---|---|---|---|
| fp32 | 1 / 8 / 23 | $3.4\times10^{38}$ | master weights, optimizer states, reductions |
| bf16 | 1 / 8 / 7 | $3.4\times10^{38}$ | matmul inputs, activations, gradients |
| fp16 | 1 / 5 / 10 | 65,504 | older mixed precision (V100 era) |
| fp8 E4M3 | 1 / 4 / 3 | 448 | FP8 matmul inputs |
| fp8 E5M2 | 1 / 5 / 2 | 57,344 | FP8 gradients (common choice) |
| fp4 E2M1 | 1 / 2 / 1 | 6 | NVFP4/MXFP4 elements, always with block scales |

**Mixed precision** (Micikevicius et al., 2018) runs matrix multiplies in 16-bit but keeps an fp32 **master copy** of the weights and accumulates in fp32. With fp16 the problem is range: the smallest normal fp16 number is about $6.1\times10^{-5}$ (subnormals reach about $6\times10^{-8}$), and many gradient values are smaller, so they flush to zero. **Loss scaling** multiplies the loss by a factor $S$ (e.g. $2^{16}$) before backward, so gradients are shifted into range, then divides by $S$ before the optimizer step. Dynamic loss scaling lowers $S$ and skips the step when it sees inf/NaN, and raises $S$ after a run of clean steps.

**bf16** has the same 8-bit exponent as fp32, so its range is the same and gradients do not underflow: no loss scaling is needed. It has fewer mantissa bits (about 3 significant decimal digits), which is why you still keep fp32 master weights and do reductions in fp32. Open 2024-2026 LLM reports train in bf16 or FP8; fp16 has effectively left large-scale pretraining.

### FP8 training (DeepSeek-V3)

H100/H800 Tensor Cores run FP8 matmuls at twice the BF16 rate. The problem is FP8's tiny range and precision (E4M3 has 3 mantissa bits and a max of 448): one outlier in a tensor forces a scale that crushes everything else to zero. DeepSeek-V3 was the first open model trained at very large scale in FP8. Its recipe:

- **What runs in FP8**: the three GEMMs of every linear layer: forward (Fprop), activation gradient (Dgrad) and weight gradient (Wgrad). It uses E4M3 for all tensors, for precision.
- **Fine-grained scaling**: one scale per $1\times128$ tile of activations and per $128\times128$ block of weights, so an outlier only affects its own tile.
- **Higher-precision accumulation**: H800 Tensor Cores keep only about 14 bits when accumulating FP8 products, so partial sums are promoted to fp32 on CUDA cores every 128 elements.
- **What stays high-precision**: embedding, output head, MoE gating, normalization and attention run in BF16/fp32; master weights and gradients are fp32; Adam moments are stored in BF16.
- **Validation**: at about 1T tokens on smaller models, the FP8 loss stayed within 0.25% relative error of BF16.

Meta reports that Llama 4 Behemoth was pretrained in FP8 at 390 TFLOP/s per GPU on 32K GPUs. By 2026 FP8 is the default at the frontier and a realistic option for a 32B run, but it is an extra source of risk: start in BF16 unless your framework's FP8 path (e.g. Transformer Engine in Megatron-LM or TorchTitan, M13) has been validated at your scale.

### FP4 pretraining (NVFP4, 2025-2026)

Blackwell GPUs run FP4 matmuls at 2× (GB200) to 3× (GB300) their FP8 rate. An E2M1 number has only 16 bit patterns (largest magnitude 6), so it needs very fine scaling: **NVFP4** gives each block of 16 elements one FP8 (E4M3) scale, plus one fp32 scale per tensor. NVIDIA showed in Sep 2025 that a 12B model trained on 10T tokens in NVFP4 matches FP8, and **Nemotron 3 Super** (Mar 2026, 120B total / 12B active) was pretrained on 25T tokens in NVFP4. Its recipe:

- **What stays in BF16**: the last 15% of layers, the QKV and attention projections, the latent MoE projections, the MTP layers and the embeddings. One layer type (the Mamba output projection) used MXFP8 because NVFP4 underflowed there.
- **Weights use 2-D 16×16 block scales**, so forward and backward see the same quantized weight; activations and gradients use 1-D blocks along the reduction axis.
- **Random Hadamard transforms** on the weight-gradient inputs spread outliers across a block; **stochastic rounding** on gradients keeps small updates unbiased instead of rounding them to zero.
- **Watch for underflow.** By the end, 7% of parameters had zero weight gradients (about 3× BF16 in a small ablation). A test branch switched to MXFP8 for 1.6T tokens near the end: loss improved, downstream accuracy did not, so the final model stayed in NVFP4.

For your run: FP4 pretraining is real but young and needs Blackwell plus a validated kernel stack; on H100/H200, FP8 is the ceiling. FP4 is also now common for *serving* MoE experts, via quantization-aware training after pretraining (DeepSeek-V4, Kimi K3; M18).

## Stability, monitoring and checkpointing

### Loss spikes and their causes

A **loss spike** is a sudden jump in training loss, often preceded by a spike in gradient norm. Small spikes recover on their own. Large ones can leave the model permanently worse or send the loss to NaN. Known causes:

- **Attention logit growth**: query-key products grow until attention softmax becomes one-hot and gradients vanish or explode (Dehghani et al., 2023; Wortsman et al., 2023).
- **Output logit divergence**: the log-normalizer of the output softmax drifts far from 0.
- **Optimizer state issues**: Adam's $\epsilon$ too large or $\beta_2$ too high relative to sudden gradient changes; OLMo 2 lowered $\epsilon$ from $10^{-5}$ to $10^{-8}$ and saw steadier gradient norms.
- **Data**: OLMo 2 found that documents with long repeated n-gram sequences caused spikes and filtered them (and masks such sequences in the loss). PaLM, however, found spikes were not reproducible from the "bad" batches alone: the same data did not spike from a different model state.
- **Too high an LR or too short a warmup**, especially at large width.

Wortsman et al. (2023) showed you can reproduce these instabilities in small models by raising the LR, which means you can test fixes cheaply before the big run.

### Fixes: z-loss, QK-norm, initialization

**z-loss.** The softmax is invariant to adding a constant to all logits, so nothing stops the log-normalizer $\log Z = \log\sum_j e^{z_j}$ from drifting, which wastes bf16 precision and can destabilize training. PaLM added

$$\mathcal{L}_z = 10^{-4} \cdot (\log Z)^2,$$

which pins $\log Z$ near 0 without changing the predicted distribution much. OLMo 2 uses it too, with a smaller weight of $10^{-5}$ (Table 1 and its released configs; the paper's Sec. 3.3.3 writes $10^{-4}$). (The router z-loss for MoE is the same idea, M11.)

**QK-norm.** Apply RMSNorm to queries and keys (per head) before the dot product. The norms bound attention logits, so they cannot grow without limit. OLMo 2 and Qwen3 ("to ensure stable training") use it. Models with MLA (DeepSeek-V3, Kimi K2) cannot easily normalize cached keys; Kimi K2 instead used **QK-Clip**, which rescales query and key weights after an update whenever the max attention logit exceeds a threshold (100), and reports no loss spikes over 15.5T tokens.

**Initialization.** In OLMo 2's stability ablation, switching to a plain normal init with std 0.02 for all weights removed the loss spikes and cut the gradient-norm spike score from 0.40 to 0.03. GPT-2 style init instead scales the output projections of residual branches by $1/\sqrt{2L}$, so the residual stream does not grow with depth (OLMo 2 dropped its earlier depth-scaled init). Test the init on small models; do not assume one rule. muP replaces fixed stds with width-dependent ones.

Other standard measures: **gradient clipping** at global norm 1.0 (DeepSeek-V3), **no weight decay on embeddings**, pre-norm or OLMo 2's reordered norm (M10), fp32 softmax and loss computation.

**2026 additions.** DeepSeek-V4 clamps SwiGLU activations (linear branch to $[-10, 10]$, gate branch at most 10) to cap rare huge MLP activations, needs no QK-Clip because its queries and KV entries are RMS-normalized, and switches on anticipatory routing after spikes (M11). Qwen's Qwen3.8-Next model, with gated attention, a gated residual stream and Muon, stayed stable at 4× the optimal LR in stress tests without QK-Clip or SwiGLU clipping.

**When a spike happens anyway:** PaLM's procedure is still standard. Restart from a checkpoint about 100 steps before the spike and skip about 200-500 data batches around it. If spikes repeat, lower the LR slightly from that point.

### What to monitor

Log every step, alert automatically:

- Training loss, and loss on a few fixed held-out sets (web, code, math) every few hundred steps.
- **Global gradient norm**: the earliest warning. OLMo 2 defines a "spike score" as the fraction of values more than 7 standard deviations from a rolling mean of the last 1,000 steps.
- Per-layer gradient and parameter norms, and the update-to-parameter ratio.
- Max attention logit per layer (Kimi K2's QK-Clip watches exactly this) and output $\log Z$.
- For MoE: expert load per layer and dead experts (M11).
- Throughput (tokens/s per GPU), MFU and step time, to catch slow nodes.
- Downstream evals every few billion tokens, using metrics that move smoothly at your scale.

### Checkpointing and restarts

At this scale, hardware fails all the time. Llama 3 saw 466 job interruptions in a 54-day period (419 unexpected), one every 2.8 hours on average, and still kept effective training time above 90%.

**Checkpoint size.** For a 32.8B model with mixed-precision Adam you save bf16 weights (2 bytes), fp32 master weights (4) and two fp32 Adam moments (4 + 4): 14 bytes per parameter, about 459 GB. Add the data loader position and RNG states so a resumed run sees exactly the next batch.

**How often?** A classic estimate (Young's formula) for checkpoint interval is $\tau \approx \sqrt{2\,\delta\, M}$, where $\delta$ is the time the training stalls per checkpoint and $M$ the mean time between failures. With asynchronous checkpointing (training continues while a background process writes), $\delta \approx 1$ minute; with $M = 167$ minutes, $\tau \approx 18$ minutes. Keep frequent checkpoints on fast storage, rotate them, and save a permanent checkpoint every few hundred billion tokens for analysis and for branching WSD cooldowns.

## Multi-token prediction

Next-token prediction asks for one token per position. **Multi-token prediction (MTP)** adds extra losses for tokens further ahead, which gives a denser training signal and pushes the model to plan.

**Parallel heads** (Gloeckle et al., Meta, 2024): a shared trunk with $n$ independent output heads predicting tokens $t+1, \dots, t+n$. At 13B parameters, 4-token prediction solved 12% more HumanEval and 17% more MBPP problems than next-token training, and the extra heads enable self-speculative decoding up to 3× faster. Gains were largest on code and at larger scales.

**Sequential modules** (DeepSeek-V3): for depth $k$, a small module combines the main model's hidden state at position $i$ with the embedding of token $i+k$ (normalized, concatenated, projected), runs one transformer block, and predicts token $i+k+1$ through the shared output head. This keeps the causal chain. The loss is

$$\mathcal{L} = \mathcal{L}_{\text{main}} + \frac{\lambda}{D}\sum_{k=1}^{D} \mathcal{L}^{k}_{\text{MTP}},$$

with $D = 1$ and $\lambda = 0.3$ for the first 10T tokens, then $0.1$. In ablations on 15.7B and 228.7B-total MoE baselines, MTP improved most benchmarks at no inference cost (the module is dropped). Kept, it becomes a speculative-decoding draft: the second token is accepted 85-90% of the time, giving about 1.8× tokens per second (M19). DeepSeek-V4 (2026) keeps exactly this recipe: depth 1, weight 0.3, dropped to 0.1 when the LR decay starts; Qwen4-35B-A3B ships a 2B-parameter, one-layer MTP module trained with multiple steps. For your 32B, $D = 1$ adds one transformer block plus a second pass through the (shared) output head per token. For a Qwen3-32B shape that is about 0.49B + 0.78B + 0.05B (the projection) of extra active parameters, about 4% more compute: cheap enough to try in ablations.

## Small-scale ablations before the big run

The big run should contain no surprises. Every choice in it should have been tested at small scale. A practical plan for a 32B run:

1. **Freeze the tokenizer and the data pipeline first** (M05, D01-D07). Every later ablation depends on them.
2. **Fit a scaling law.** Train 5-8 model sizes at 3-5 compute budgets (an IsoFLOP grid, e.g. $10^{18}$ to $10^{21}$ FLOPs) with WSD schedules so one run gives several token counts. Fit $N_{\text{opt}}(C)$ and the loss frontier. Llama 3 went further and predicted downstream accuracy: first FLOPs to the model's negative log-likelihood on the correct answer, then that likelihood to accuracy; it predicted 405B's ARC-Challenge score over four orders of magnitude, slightly underestimating it.
3. **Tune hyperparameters on proxies.** With muP, sweep LR (and init scale) on a ~100M-1B proxy and transfer; without muP, fit $\eta_{\text{opt}}(C)$ and $B_{\text{opt}}(C)$ as DeepSeek did.
4. **Ablate architecture and data at ~1B scale.** Compare QK-norm on/off, MTP, data mixes, at 20-100B tokens each, on evals that are not noisy at that scale (OLMo 3 builds proxy metrics for this). Change one thing at a time.
5. **Stress-test stability.** Raise the LR 2-4× above the chosen value on small models (Wortsman et al.); keep the fixes (QK-norm, z-loss) that make the model insensitive.
6. **Dry-run at full scale.** A few hundred steps on the full cluster: measure MFU, memory, checkpoint save and restore, failure recovery and data loader throughput. Fix the slow parts before the clock starts.

```mermaid
flowchart TD
  T[tokenizer + data pipeline frozen] --> S[IsoFLOP scaling-law sweep]
  S --> H[hyperparameters: muP proxy or fitted laws]
  H --> A[1B-scale architecture and data ablations]
  A --> X[stability stress test at high LR]
  X --> R[full-scale dry run: MFU, checkpoints, restarts]
  R --> B[the big run, with monitoring and WSD branches]
```

## How frontier labs do it

- **Llama 3 (Meta, Jul 2024)**: 405B dense on 15.6T tokens, $3.8\times10^{25}$ FLOPs, own IsoFLOP law (predicted 402B on 16.55T tokens); peak LR $8\times10^{-5}$, 8,000 warmup steps, cosine to $8\times10^{-7}$; batch 4M → 8M → 16M tokens; up to 16K H100s at 38-43% BF16 MFU; 466 interruptions in 54 days; few loss spikes.
- **DeepSeek-V3 (Dec 2024)**: 671B / 37B active on 14.8T tokens; FP8 mixed precision with fine-grained scaling; MTP with $D = 1$; WSD-like LR ($2.2\times10^{-4}$ constant to 10T, cosine to $2.2\times10^{-5}$); batch ramp to 15,360 × 4K tokens; weight decay 0.1, clipping 1.0; 2.664M H800-hours for pretraining; no irrecoverable spikes or rollbacks.
- **Qwen3 (Apr-May 2025)**: about 36T tokens in 119 languages; three stages (30T+ general at 4K, about 5T reasoning-heavy with faster LR decay, then long-context at 32K); QK-norm for stability; LR schedule and batch size from fitted scaling laws.
- **OLMo 2 (Jan 2025) and OLMo 3 (Nov 2025)**: fully open recipes, including OLMo 2's stability fixes (above). OLMo 3 32B: 5.5T tokens, peak LR $6\times10^{-4}$, 8M-token batch, 41% MFU, about 47 days for all pretraining stages (including mid-training and long context) on 512-1,024 H100s.
- **Kimi K2 (Jul 2025)**: 1.04T / 32B MoE on 15.5T tokens with the MuonClip optimizer (Muon + QK-Clip); reports no loss spikes for the whole run.
- **SmolLM3 (Hugging Face, Jul 2025)**: 3B on 11.2T tokens, an extreme case of over-training for cheap inference.
- **DeepSeek-V4 (Apr 2026)** ([report](https://arxiv.org/abs/2606.19348)): Flash (13B active) on 32T tokens, Pro (49B active) on 33T; Muon + AdamW split; WSD-shaped LR; batch ramp to 75.5M / 94.4M tokens; sequence length 4K → 16K → 64K → 1M; MTP depth 1; SwiGLU clamping.
- **Qwen3.8-Next / Qwen4 (Aug-Dec 2026)** ([report](https://github.com/QwenLM/Qwen4)): Muon, a refitted LR/batch law, no batch ramp, stable at 4× the optimal LR; warns that loss and benchmarks can disagree.
- **NVIDIA Nemotron 3 Super (Mar 2026; report Apr 2026)** ([report](https://arxiv.org/abs/2604.12374)): 25T tokens pretrained in NVFP4 with a BF16 exception list.
- **Mistral Large 4 (2026)** ([model card and report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B)): AdamW $(0.975, 0.975)$; batch ramp 40M → 80M → 160M tokens; a fitted law predicts batch size first, then LR given batch size.
- **Meta Muse Glimmer 30B (Aug 2026; report Oct 2026)** ([report](https://arxiv.org/abs/2610.24628)): a dense 30B pretrained by top-256 logit distillation from a larger in-house teacher.

## Common mistakes and misconceptions

- "Chinchilla says 20 tokens per parameter, so a 32B should see 640B tokens" → 20 tokens per parameter minimizes training compute for a given loss. If the model will be served, train much longer: 2025 models use about 170-3,700 tokens per parameter.
- "Kaplan was wrong" → Kaplan's power laws were real; the exponent for allocation came from counting non-embedding parameters, small-scale fits, and untuned per-scale settings. The lesson is to fit your own law carefully, with total parameters and total compute.
- "MFU is the fraction of time GPUs are busy" → MFU is useful model FLOPs divided by peak FLOPs. GPUs can be 100% busy at 40% MFU because of communication, memory-bound kernels and recomputation; and real wall-clock adds failures on top (OLMo 3: about 35% more GPU-hours than the MFU estimate).
- "Bigger batches are always better on big clusters" → Above the critical batch size you spend more tokens for the same progress. Fit the optimal batch for your optimizer and stay near it: ramp up to it as $B_{\text{crit}}$ grows (Llama 3, DeepSeek, Mistral) or start at it if your ablations show the ramp does not help (Qwen with Muon).
- "bf16 needs loss scaling like fp16" → bf16 has fp32's exponent range; loss scaling is an fp16 fix for underflow. bf16's weakness is precision, which is why master weights and reductions stay in fp32.
- "Tune the LR on a small model and copy it to the big one" → Under standard parametrization the optimum shifts with width. Use muP (or fitted LR scaling laws) to transfer.
- "A loss spike means bad data; delete the batch" → Spikes usually come from model state (logit growth, optimizer dynamics). Prevent them with QK-norm, z-loss, init and LR choices; recover with restart-and-skip; repeated spikes mean the recipe is unstable, not that the data is cursed.
- "The \$5.6M DeepSeek-V3 number is what it costs to build such a model" → It is the rental cost of the final run's GPU-hours. Research, ablations, failed runs, data and staff are excluded.

## Lab

**L12 · LLM Sizing Calculator** (`labs/l12_sizing/`). You write the calculator you use before renting a GPU: parameter count of a dense or MoE config, training FLOPs ($6ND$ with active parameters), Chinchilla-optimal tokens and $N = \sqrt{C/120}$, GPU-hours and cost from peak FLOP/s and MFU, model-state memory per GPU under ZeRO/FSDP (M13), and KV-cache bytes. Then you apply it to a Qwen3-32B-shaped model on 36T tokens. This lab is shared with M13 and O02.

```bash
uv run pytest tests/labs/test_l12_sizing.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l12_sizing.py   # your attempt
```

**L04 · Train a Tiny Modern GPT** (`labs/l04_tiny_gpt/`). The lab is shared with M07 and M10. From this lesson it uses the training recipe: AdamW, linear warmup followed by a cosine or WSD schedule, and gradient clipping. The tests check the schedule values at given steps and that training calls clipping and the schedule on every step.

```bash
uv run pytest tests/labs/test_l04_tiny_gpt.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l04_tiny_gpt.py   # your attempt
```


## Read more

- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) — Kaplan et al., 2020. The first large-scale power-law fits, critical batch size and $6N$ FLOPs per token.
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) — Hoffmann et al., 2022 (Chinchilla). Three methods, $N \propto C^{0.5}$, and the 70B vs 280B result.
- [Reconciling Kaplan and Chinchilla Scaling Laws](https://arxiv.org/abs/2406.12907) and [Resolving Discrepancies in Compute-Optimal Scaling of Language Models](https://arxiv.org/abs/2406.19146) — Pearce and Song; Porian et al., 2024. Why the two laws differ.
- [Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws](https://arxiv.org/abs/2401.00448) — Sardana et al., 2024. The math of over-training.
- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) — DeepSeek, 2026. A full 2026 recipe: Muon split, LR and batch schedule, MTP, SwiGLU clamp, 32-33T tokens.
- [Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149) — NVIDIA, 2025. The 4-bit pretraining recipe: block scales, Hadamard transforms, stochastic rounding, BF16 exceptions.
- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) — Meta, 2024. The most detailed public account of a large dense pretraining run: scaling laws, schedule, reliability.
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — 2024. FP8 training, MTP, batch and LR schedules at 14.8T tokens.
- [DeepSeek LLM](https://arxiv.org/abs/2401.02954) — 2024. Scaling laws for batch size and learning rate; multi-step schedule.
- [Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer](https://arxiv.org/abs/2203.03466) — Yang et al., 2022. muP and muTransfer.
- [Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations](https://arxiv.org/abs/2405.18392) — Hägele et al., 2024. WSD/cooldown matches cosine; cheaper scaling studies.
- [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656) — OLMo team, 2024. Stability ablations: init, QK-norm, z-loss, spike score.

## Key terms

- **Bits per byte** — Loss normalized by bytes of text, comparable across tokenizers.
- **Base model** — The pretrained model before post-training; a document completer.
- **Scaling law** — A fitted power law that predicts loss from parameters, tokens or compute.
- **Compute-optimal (Chinchilla-optimal)** — The $N, D$ split that minimizes loss for a fixed training compute; about 20 tokens per parameter.
- **Over-training** — Training on far more tokens than compute-optimal to get a smaller model that is cheaper to serve.
- **IsoFLOP profile** — Loss vs model size at a fixed compute budget; its minimum gives the optimal size.
- **$C \approx 6ND$** — Training FLOPs: 2 per parameter per token forward plus 4 backward.
- **MFU** — Model FLOPs utilization: useful model FLOP/s divided by hardware peak FLOP/s.
- **Critical batch size** — The batch size above which more tokens per step stop reducing the number of steps much.
- **Warmup** — A linear LR ramp from 0 to peak at the start of training.
- **WSD schedule** — Warmup, a long stable constant-LR phase, then a short fast decay.
- **Decoupled weight decay** — AdamW's $w \leftarrow (1-\eta\lambda)w - \eta\hat u$, separate from the gradient.
- **muP** — A parametrization that scales init and per-layer LR with width so that tuned hyperparameters transfer across widths.
- **Mixed precision** — Low-precision matmuls with fp32 master weights and accumulation.
- **Loss scaling** — Multiplying the loss before backward so fp16 gradients do not underflow.
- **FP8 (E4M3 / E5M2)** — 8-bit floating-point formats with 3 or 2 mantissa bits, used for matmul inputs.
- **Fine-grained scaling** — One quantization scale per small tile or block instead of per tensor.
- **Loss spike** — A sudden jump in training loss, usually preceded by a gradient-norm spike.
- **z-loss** — A penalty $c\,(\log Z)^2$ that keeps the softmax log-normalizer near 0.
- **QK-norm** — RMSNorm on queries and keys before attention, which bounds attention logits.
- **Multi-token prediction (MTP)** — Extra training losses for tokens two or more steps ahead.
- **NVFP4** — NVIDIA's 4-bit format: E2M1 values in blocks of 16 sharing an FP8 scale, plus a per-tensor fp32 scale.
- **Muon** — An optimizer that orthogonalizes each weight matrix's momentum update with Newton-Schulz steps; the 2026 default for hidden matrices.
- **Batch-size ramp** — Growing the batch during training as the critical batch size grows; standard but contested in 2026.
- **Distillation pretraining** — Pretraining on a teacher model's (top-k) next-token distribution instead of only the one-hot next token.
