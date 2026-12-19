# M12 · Pretraining: Objective, Scaling Laws and Recipe

> Pretraining is where more than 90% of a 30-40B model's compute and almost all of its knowledge go in; a wrong token budget, learning rate or precision choice here costs millions of GPU-dollars and cannot be fixed by post-training.

## Learning goals

- You can write the next-token pretraining loss, say what it measures, and describe what a base model has and has not learned.
- You can contrast the Kaplan (2020) and Chinchilla (2022) scaling laws, derive the compute-optimal split of a FLOP budget, and explain why 2025-2026 models train far past 20 tokens per parameter.
- You can turn a model size and token count into FLOPs, GPU-hours, days and dollars, and sanity-check the result against published runs.
- You can choose the optimizer (AdamW or Muon), batch size, peak learning rate, warmup, schedule (cosine or WSD) and weight decay for a 32B run, and tune them on small models with muP or fitted laws.
- You can explain bf16 vs fp16 vs fp8 vs fp4 training, why fp16 needs loss scaling, how DeepSeek-V3 made FP8 work, and what NVFP4 recipes keep in higher precision.
- You can diagnose loss spikes, name the standard fixes (z-loss, QK-norm, initialization, restart-and-skip), and set up monitoring and checkpointing.
- You can explain the multi-token prediction objective and plan the small-scale ablations to run before the big run.

## Watch first

- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 9: Scaling laws 1](https://www.youtube.com/watch?v=6Q-ESEmDf4Q) — Tatsunori Hashimoto, Stanford Online, ~65 min. Power laws, Kaplan vs Chinchilla and IsoFLOP curves. Watch for how a scaling law is fitted in practice.
- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 11: Scaling laws 2](https://www.youtube.com/watch?v=OSYuUqGBQxw) — Tatsunori Hashimoto, Stanford Online, ~78 min. How MiniCPM and DeepSeek set batch size and LR with scaling laws, WSD schedules, and a clear muP explanation.
- [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) — Andrej Karpathy, ~4 h. The practical side: bf16 autocast, gradient clipping, warmup and cosine decay, weight decay groups, gradient accumulation to a 0.5M-token batch, and MFU. Watch hours 2-3.

## The pretraining objective

### Next-token cross-entropy

Pretraining is self-supervised: take a huge token stream, cut it into sequences of $T$ tokens (4,096 to 16,384 in 2025-2026 recipes), and at every position predict the next token. With $x_{<t}$ the tokens before position $t$ and $p_\theta$ the model's softmax output,

$$\mathcal{L}(\theta) = -\frac{1}{T}\sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t}).$$

This is the cross-entropy between the data distribution and the model, in nats per token (M05). Its exponential is the **perplexity**. Because losses in nats per token depend on the tokenizer, compare models with different vocabularies in **bits per byte**: total nats divided by $\ln 2$ and by the number of UTF-8 bytes.

- **Packing.** Documents are joined with an end-of-text token and cut into fixed-length sequences, so no compute goes to padding. Llama 3 also masks attention across document boundaries; this matters little in standard pretraining but a lot in long-context training (M14).
- **Every position is a training example.** One 8,192-token sequence gives 8,191 targets, far more signal per sequence than masked objectives (M07).

### What a base model learns

Minimizing this loss over 10-40T tokens forces the model to compress the text: to predict well it must learn grammar, facts ("the capital of France is"), code and **in-context learning** (using examples in the prompt to predict what comes next). Two mental models help:

- **A compressor with a knowledge budget.** Allen-Zhu and Li (2024) measured, on synthetic biographies, about 2 bits of factual knowledge per parameter (even in int8). A 32B model then holds at most about 64 Gbit (8 GB) of raw facts: parameters set the capacity, tokens fill it.
- **A document completer, not an assistant.** Ask a base model a question and it may write three more questions, because forum pages look like that. Instruction following, refusals and chat format come from post-training (M15-M17); reasoning at scale comes from RL (M17), built from pieces the base model already has.

### Distillation pretraining

A lab with a stronger model can replace the one-hot target with the teacher's distribution: the loss becomes $\mathrm{KL}(p_{\text{teacher}} \,\|\, p_\theta)$ per position, which rates every plausible next token: far more signal than one correct ID. Labs store only the top entries: Gemma 3 (Mar 2025) sampled 256 logits per token; Meta's dense Muse Glimmer 30B (Aug 2026) trained on its teacher's top 256 logits with KL alone for 95% of pretraining, then plain cross-entropy for the last 5%. Without a bigger in-house teacher, next-token cross-entropy is your objective.

The loss falls smoothly with scale, but skills can appear to jump under all-or-nothing metrics such as exact-match accuracy, so labs track both loss and downstream evals during pretraining.

## Scaling laws

### Power laws in N, D and C

Let $N$ be the number of parameters, $D$ the number of training tokens and $C$ the training compute in FLOPs. For a fixed recipe, the final loss follows smooth power laws over many orders of magnitude. Chinchilla (Hoffmann et al., 2022) fitted

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}},$$

where $E$ is the irreducible loss of the data (its entropy), the $A/N^\alpha$ term is the penalty for a finite model, and the $B/D^\beta$ term the penalty for finite data. Their published fit is $E = 1.69$, $A = 406.4$, $B = 410.7$, $\alpha = 0.34$, $\beta = 0.28$. Training compute is

$$C \approx 6ND,$$

because each token costs about $2N$ FLOPs forward and $4N$ backward (M07). Every run must answer: for a budget $C$, which $N$ and $D$ give the lowest loss?

### Kaplan (2020) vs Chinchilla (2022)

| | Kaplan et al. (OpenAI, 2020) | Hoffmann et al. "Chinchilla" (DeepMind, 2022) |
|---|---|---|
| Optimal size | $N_{\text{opt}} \propto C^{0.73}$ | $N_{\text{opt}} \propto C^{0.50}$ (0.46-0.50 by method) |
| Optimal tokens | $D_{\text{opt}} \propto C^{0.27}$ | $D_{\text{opt}} \propto C^{0.50}$ (0.50-0.54) |
| Practical advice | grow the model much faster than the data | grow both equally; about 20 tokens per parameter |
| Flagship evidence | GPT-3: 175B on 300B tokens | Chinchilla 70B on 1.4T tokens beat Gopher 280B on 300B tokens, same compute |

Chinchilla's three methods (fixed-size training curves, IsoFLOP profiles, the parametric fit) all said: double the compute, multiply both $N$ and $D$ by about $\sqrt{2}$, keeping near 20 tokens per parameter (67B with 1.5T tokens, 1T with 21.2T).

Later work explained the gap:

- **Pearce and Song (2024)**: most of the gap comes from Kaplan counting only **non-embedding** parameters and fitting at small scale, where embeddings are a big share of the model. Chinchilla's analysis under those conditions gives Kaplan-like exponents.
- **Porian et al. (2024)** closed the gap by counting the output head's compute, using a warmup suited to small models and tuning the optimizer per scale. A carefully matched LR decay, Chinchilla's own explanation, was not essential.
- **Besiroglu et al. (Epoch AI, 2024)** refitted Chinchilla's parametric approach from the paper's plots: the published fit disagrees with the other two methods (with implausibly narrow confidence intervals), and the refit agrees with the IsoFLOP results.

The lesson: exponents depend on what you count and how well you tune each small run. Fit your own law with your own tokenizer, data and recipe, counting total parameters and total compute.

### Deriving the compute-optimal split

Minimize $L(N, D)$ subject to $6ND = C$. Substitute $D = C/(6N)$:

$$L(N) = E + A N^{-\alpha} + B \Big(\frac{C}{6N}\Big)^{-\beta}.$$

Set $dL/dN = 0$:

$$-\alpha A N^{-\alpha - 1} + \beta B \Big(\frac{C}{6}\Big)^{-\beta} N^{\beta - 1} = 0 \;\Rightarrow\; N^{\alpha+\beta} = \frac{\alpha A}{\beta B}\Big(\frac{C}{6}\Big)^{\beta}.$$

So

$$N_{\text{opt}} = G \Big(\frac{C}{6}\Big)^{\frac{\beta}{\alpha+\beta}}, \qquad D_{\text{opt}} = G^{-1} \Big(\frac{C}{6}\Big)^{\frac{\alpha}{\alpha+\beta}}, \qquad G = \Big(\frac{\alpha A}{\beta B}\Big)^{\frac{1}{\alpha+\beta}}.$$

The exponent of $N_{\text{opt}}$ is $\beta/(\alpha+\beta)$: if data returns diminish faster than model returns ($\beta < \alpha$), spend relatively more on the model. With $\alpha = 0.34$, $\beta = 0.28$ it is 0.45, close to Chinchilla's 0.46.

Warning: plug the published constants into $G$ and you get about 80-100 tokens per parameter in the $10^{23}$-$10^{24}$ FLOP range, not 20: the inconsistency Epoch AI found. The widely used rule comes from the IsoFLOP method, $D \approx 20N$. Combined with $C = 6ND$:

$$C = 6N \cdot 20N = 120 N^2 \;\Rightarrow\; N_{\text{opt}} = \sqrt{C/120}, \quad D_{\text{opt}} = 20 N_{\text{opt}}.$$

Worked numbers for a 32B model:

- Chinchilla-optimal data: $20 \times 32\text{B} = 640\text{B}$ tokens, costing $6 \times 32\times10^9 \times 6.4\times10^{11} = 1.23 \times 10^{23}$ FLOPs.
- Conversely, a budget of $2.88 \times 10^{24}$ FLOPs (what a 32B on 15T tokens costs) is compute-optimal for $N = \sqrt{2.88\times10^{24}/120} \approx 155\text{B}$ on $3.1\text{T}$ tokens.

Llama 3's own IsoFLOP law (fitted over $6 \times 10^{18}$ to $10^{22}$ FLOPs) put the optimum for its $3.8 \times 10^{25}$-FLOP budget at 402B parameters on 16.55T tokens, about 41 tokens per parameter; it chose 405B. The optimum shifts with data and recipe, and IsoFLOP curves flatten at large compute, so being 2× off in size costs little loss.

### Over-training for inference

Chinchilla minimizes **training** compute for a given loss. But a deployed model also pays about $2N$ FLOPs per generated token forever, so if you will serve trillions of tokens, a smaller model trained on many more tokens is cheaper overall (Sardana et al., 2024). The extra tokens still help, with diminishing returns, as the $B/D^\beta$ term keeps shrinking.

| Model | Params | Pretraining tokens | Tokens per parameter |
|---|---|---|---|
| Chinchilla (2022) | 70B | 1.4T | 20 |
| OLMo 3 32B (2025) | 32B | 5.5T | about 170 |
| DeepSeek-V3 (2024) | 37B active | 14.8T | 400 (per active param) |
| Llama 3 8B (2024) | 8B | about 15T | about 1,900 |
| Qwen3-32B (2025) | 32.8B | about 36T | about 1,100 |
| SmolLM3 (2025) | 3B | 11.2T | about 3,700 |
| DeepSeek-V4-Flash (2026) | 13B active | 32T | about 2,500 (per active param) |
| K2-Horizon-32B (Sep 2026) | 32B dense | about 22T (+ 1.9T mid-training) | about 690 |
| LFM2.5-1.2B (Jan 2026) | 1.17B | 28T | about 24,000 |

Llama 3 says its over-trained smaller models "perform better than compute-optimal models at the same inference budget". For your 32B, Chinchilla-optimal (640B tokens) is a floor, not a target. 2026 open dense models near your size used about 15T (IBM Granite 4.1 30B) to 22T tokens (K2-Horizon-32B). The binding constraint is usually high-quality unique data (D01-D07), not compute, so labs repeat their best data: Reflection Beam (Nov 2026) saw code and STEM 2.1-2.3 times within 23.8T tokens (13.7T unique). A repeated token is worth less than a fresh one, by an amount that depends on model size and tokens per parameter (Qin et al., Jul 2026): epochs are not free data.

## Compute math: from 6ND to dollars

### FLOPs

$$C_{\text{train}} \approx 6 N D$$

where for an MoE $N$ is the active parameter count (M11). This ignores attention's quadratic part. A better per-token estimate (Kaplan et al.) adds $6\, n_{\text{layer}}\, T\, d_{\text{attn}}$ for training, where $T$ is the context length and $d_{\text{attn}}$ the total query width. For Qwen3-32B ($n_{\text{layer}} = 64$, $d_{\text{attn}} = 64 \times 128 = 8192$) at $T = 4096$ that is $1.29 \times 10^{10}$ FLOPs per token against $6N = 1.97 \times 10^{11}$, about 6.5% extra (half that with causal-aware kernels). At 32k context it grows eightfold (M14).

### GPU-hours, days and cost

Divide by what a GPU actually delivers:

$$\text{GPU-hours} = \frac{C}{\text{peak FLOP/s} \times \text{MFU} \times 3600}, \qquad \text{days} = \frac{\text{GPU-hours}}{n_{\text{GPU}} \times 24}, \qquad \text{cost} = \text{GPU-hours} \times \text{price}.$$

**MFU (model FLOPs utilization)** is useful model FLOPs per second divided by the hardware peak. The H100 SXM's dense BF16 peak is about 989 TFLOP/s (the spec-sheet 1,979 is sparse BF16 or dense FP8). Good large dense runs reach 35-45% MFU: Llama 3 405B reports 38-43% on up to 16K H100s; OLMo 3 reports 41% for its 32B. Large 2026 MoE runs report less: 21% for Reflection Beam on 6,144 GB300s and for Microsoft's MAI Base 2 on 16K GB200s (with 89% goodput, the fraction of time training progressed). M13 explains where the rest goes.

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
- **OLMo 3 32B** reports about 9.5 days on 512 H100s plus 35 days on 1,024 for 5.5T tokens, including crash recovery: about 0.98M GPU-hours, against 0.72M from the formula at 41% MFU. Budget at least 30% for restarts, slow nodes, evaluation and checkpointing.
- **DeepSeek-V3** reports 2.664M H800 GPU-hours for 14.8T tokens at 37B active, about 35% of BF16 peak, using FP8 matmuls despite heavy MoE communication. The famous "\$5.576M" (at \$2 per hour, including context extension and post-training) covers the final run only, not research, ablations or failed runs.
- **DeepSeek-V4-Flash** (Apr 2026, 13B active on 32T tokens): $6 \times 13\text{B} \times 32\text{T} \approx 2.5 \times 10^{24}$ FLOPs, slightly less than our dense 32B on 15T. An MoE turns the same budget into many more tokens (M11).
- **K-EXAONE** (LG, Jan 2026) states its compute: $1.52\times10^{24}$ FLOPs for about 23B active on 11T tokens, exactly $6ND$.

## Hyperparameters

### Batch size and the critical batch size

The batch size $B$ (in tokens) trades steps for parallelism. Each step's gradient is an estimate of the true gradient $G$ with per-example noise covariance $\Sigma$. McCandlish et al. (2018) defined the **gradient noise scale**

$$B_{\text{noise}} = \frac{\operatorname{tr}(\Sigma)}{|G|^2}.$$

Below $B_{\text{noise}}$, noise dominates and doubling the batch almost halves the steps needed. Far above it, a bigger batch gives the same update for more compute, wasting tokens. The **critical batch size** $B_{\text{crit}}$ is the compromise between steps and total tokens.

Two facts matter for planning:

- $B_{\text{crit}}$ **grows during training**: as the loss falls, the true gradient shrinks relative to the noise. Kaplan fitted $B_{\text{crit}}(L) = B_*/L^{1/\alpha_B}$ with $B_* \approx 2\times10^8$ tokens and $\alpha_B \approx 0.21$. That is why large runs **ramp the batch size**.
- $B_{\text{crit}}$ scales mainly with **data size, not model size** (Zhang et al., 2024, on 85M-1.2B models): a 32B on 15T tokens can use batches similar to a 7B on the same tokens.

What real runs do: Llama 3 405B used 4M tokens, then 8M after 252M tokens, then 16M after 2.87T tokens. DeepSeek-V3 ramped from 3,072 to 15,360 sequences of 4,096 tokens (12.6M to 62.9M tokens) over the first 469B tokens; DeepSeek-V4 ramps to 75.5M (Flash) and 94.4M (Pro). Mistral Large 4 ramps 40M → 80M → 160M, the final size running for the last 50% of tokens; Baidu's ERNIE 5.0 (Feb 2026) ramps 14M → 56M. OLMo 3 32B used a fixed 8M tokens.

**The ramp is now contested.** In Qwen's Qwen3.8-Next report (Aug 2026, Muon), a 10.8B-total MoE on 4T tokens that ramped up to a 25.2M-token batch ended no better than one that started there, and took 18.8% more steps; loss rose sharply *below* the fitted batch size and was flat above it. Test the ramp yourself. For a 32B on 10-15T tokens with AdamW, about 8-16M tokens (2,000-4,000 sequences of 4,096) after a short ramp is a sound start.

### Learning rate and warmup

The peak learning rate is the most important hyperparameter. Under standard parametrization (fixed-std init, one global LR), the best LR **falls with model size** at a fixed batch: DeepSeek-V3 (37B active) used $2.2\times10^{-4}$, Llama 3 405B $8\times10^{-5}$. A bigger batch pushes the other way, since a less noisy gradient tolerates a larger step: OLMo 3 used $3\times10^{-4}$ for its 7B (4M-token batch) and $6\times10^{-4}$ for its 32B (8M tokens).

**Warmup** raises the LR linearly from 0: 2,000 steps in OLMo 2/3 and DeepSeek-V3/V4, 8,000 in Llama 3 405B. Early on, Adam's second-moment estimates rest on few steps and gradients are large and correlated, so full-size updates can push the model into a bad region it never leaves. A few thousand steps is under 1% of a 500,000-step run.

### Schedules: cosine vs WSD

**Cosine decay** (Chinchilla, Llama 3, OLMo 2): after warmup, $\eta_t = \eta_{\min} + \tfrac{1}{2}(\eta_{\max} - \eta_{\min})(1 + \cos(\pi t/T_{\text{total}}))$, usually to 10% of peak. Chinchilla showed the cycle length must match the run: a cosine planned for a longer run under-trains. The problem: you must fix the total length in advance, and every checkpoint before the end is "not finished".

**Warmup-Stable-Decay (WSD)** (MiniCPM, 2024): warm up, hold a constant LR for most of training, then decay quickly (often over the last 10-20% of tokens). Hägele et al. (2024) showed that a constant LR plus a short cooldown matches cosine and scales just as predictably. The benefits are practical:

- You can branch a cooldown from any stable checkpoint, so one run gives models at several token counts (useful for scaling-law fits). A cheaper readout: average recent stable-phase checkpoints. Nemotron 3 Super's merges scored 2-4 points above the raw checkpoint and replaced separate decay runs; its final base model is a merge.
- You can extend training without restarting the schedule.
- The decay phase is where **mid-training** happens: labs switch to their highest-quality data mix as the LR anneals (M14).

```mermaid
flowchart LR
  W[warmup: 0 to peak over ~2k steps] --> S[stable: constant peak LR for ~80-90% of tokens]
  S --> D[decay: fast drop to ~0-10% of peak, high-quality data mix]
  S -. branch any checkpoint .-> D2[extra cooldown for an ablation or intermediate model]
```

Real schedules mix the two. DeepSeek-V3 held $2.2\times10^{-4}$ to 10T tokens, cosine-decayed to $2.2\times10^{-5}$ over 4.3T, then ran two short constant stages. DeepSeek LLM (2024) stepped down to 31.6% of peak after 80% of tokens and to 10% after 90%. Llama 3 used cosine plus a linear anneal to zero over the last 40M tokens with checkpoint averaging. DeepSeek-V4-Flash (2026) is WSD-shaped: hold $2.7\times10^{-4}$ for most of training, cosine to $2.7\times10^{-5}$ near the end.

### Weight decay

AdamW applies **decoupled weight decay**: $w \leftarrow w - \eta(\hat u + \lambda w)$, where $\hat u$ is the Adam update and $\lambda$ the decay coefficient. The standard value is $\lambda = 0.1$ (DeepSeek-V3/V4, Llama 3's scaling-law runs). Rewrite it as $w \leftarrow (1 - \eta\lambda) w - \eta \hat u$: the weights are an exponential moving average of recent updates with a time constant of $1/(\eta\lambda)$ steps. At $\eta = 3\times10^{-4}$ and $\lambda = 0.1$ that is about 33,000 steps. Change the LR and the weights' memory changes too: think in $\eta\lambda$, not $\lambda$ alone.

Do not decay **embeddings, norm gains or biases**; OLMo 2 found that decayed embeddings shrank and raised early gradient norms.

### The 2026 optimizer default: Muon for matrices

By 2026 most open frontier runs train hidden weight matrices with **Muon** (M02): each matrix's momentum update is orthogonalized by a few Newton-Schulz iterations, so every direction moves by a similar amount. Kimi K2 (as MuonClip), GLM-5, DeepSeek-V4, Qwen3.8/Qwen4, Step 3.5 Flash, K-EXAONE, Arcee Trinity and Microsoft's 2.8T-parameter MAI Base 2 use it. For the recipe:

- **Split the parameters.** Muon on 2-D hidden matrices; AdamW on embeddings, output head, norm gains, routers and gates (DeepSeek-V4: $\beta = (0.9, 0.95)$, weight decay 0.1).
- **Match update size.** DeepSeek-V4 rescales each Muon update to an RMS of 0.18 so AdamW-style learning rates and weight decay carry over.
- **Refit your hyperparameter laws.** Qwen found its new architecture plus Muon moved the optimal LR and batch size substantially upward versus its Qwen3.5 recipe.
- **Scale its hyperparameters right.** Against well-tuned AdamW, Wen et al. (2025) saw the speedup fall from about 1.4× at 0.1B to 1.1× at 1.2B. Qiu et al. (Dec 2025) kept a near 1.4× from 190M to 1.4B by scaling the LR with muP and weight decay as 1/width; with wrong scaling the gain "vanishes rapidly with scale".
- **Judge it after fine-tuning.** In about 600 small runs (30M-600M), Muon reached lower pretraining loss but AdamW fine-tuned better past a tokens-per-parameter crossover that shrinks as models grow (Li et al., Nov 2026). Check post-SFT quality in your ablations.

AdamW remains defensible: Mistral Large 4 (2026) stayed on it, with betas $(0.975, 0.975)$; Reflection Beam (Nov 2026) used AdamC, an AdamW variant; and the fully open K2-Horizon-32B used plain AdamW. For a first run O02 keeps AdamW as the default and adopts Muon only if it wins your ablations.

### muP and hyperparameter transfer

You cannot sweep learning rates on a 32B model; you tune on a 100M-parameter **proxy** and transfer. Under standard parametrization this fails: as width grows, each update's size relative to the activations changes, so the proxy's best LR is wrong for the big model.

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

Tensor Programs V tuned a 40M proxy and transferred to a 6.7B GPT-3, beating the published model for about 7% of one run's cost. muP transfers across **width**; depth needs extra rules (e.g. $1/\sqrt{L}$ residual scaling). For Muon, HyperP (Mar 2026) keeps each weight matrix at a fixed norm and, with depth-muP, transfers one base LR across width, depth, token count and MoE granularity. Meta reports that Llama 4's in-house "MetaP" set per-layer LRs and init scales that transfer across width, depth, batch size and tokens.

### Scaling laws for hyperparameters

The alternative to muP is to fit the optimum directly. DeepSeek LLM (2024) swept small models and fitted, with $C$ in FLOPs ($C = MD$, where $M$ is the non-embedding FLOPs per token, close to $6N$) and $B$ in tokens,

$$B_{\text{opt}} = 0.2920\, C^{0.3271}, \qquad \eta_{\text{opt}} = 0.3118\, C^{-0.1250}.$$

At DeepSeek-V3's budget ($6 \times 37\text{B} \times 14.8\text{T} \approx 3.3\times10^{24}$ FLOPs) this gives $B \approx 31\text{M}$ tokens and $\eta \approx 2.7\times10^{-4}$, the same order as V3's ramp to 62.9M tokens and $2.2\times10^{-4}$. Qwen3 also set LR and batch size per training stage from fitted laws. Porian et al. (2024) warn that at small batch sizes AdamW's $\beta_2$ needs tuning too. Every such law belongs to one optimizer, architecture and dataset.

Microsoft published the Muon laws behind MAI Base 2 (Oct 2026), with $S$ the number of training steps and TPP the tokens per active parameter:

$$\eta^*\lambda^* = \frac{17.04}{S}, \qquad \log\eta^* = -1.51 + 0.175\log \text{TPP} - 0.573\log S.$$

The first ties back to weight decay: the averaging time $1/(\eta\lambda)$ should be about $S/17$ steps, a fixed fraction of the run whatever its length. The second says the LR must be extrapolated in tokens, not only width; Kim et al. (Aug 2026) did this for an MLA + Muon MoE, extrapolating a proxy-fitted LR law to 10T tokens ($R^2 = 0.95$) for a 155B-total / 17B-active run.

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

**Mixed precision** (Micikevicius et al., 2018) runs matmuls in 16-bit but keeps an fp32 **master copy** of the weights and accumulates in fp32. fp16's problem is range: its smallest normal number is about $6.1\times10^{-5}$ (subnormals about $6\times10^{-8}$), and many gradients are smaller, so they flush to zero. **Loss scaling** multiplies the loss by $S$ (e.g. $2^{16}$) before backward to shift gradients into range, then divides by $S$ before the optimizer step. Dynamic loss scaling lowers $S$ and skips the step on inf/NaN, and raises it after a run of clean steps.

**bf16** has fp32's 8-bit exponent, so the same range: gradients do not underflow and no loss scaling is needed. It has few mantissa bits (about 3 significant decimal digits), so master weights and reductions stay fp32. fp16 has effectively left large-scale pretraining.

### FP8 training (DeepSeek-V3)

H100/H800 Tensor Cores run FP8 matmuls at twice the BF16 rate. The catch is FP8's tiny range and precision: one outlier forces a scale that crushes everything else to zero. DeepSeek-V3 was the first open model trained at very large scale in FP8. Its recipe:

- **What runs in FP8**: all three GEMMs of every linear layer (forward, activation gradient, weight gradient), in E4M3 for precision.
- **Fine-grained scaling**: one scale per $1\times128$ tile of activations and per $128\times128$ block of weights, so an outlier only affects its own tile.
- **Higher-precision accumulation**: H800 Tensor Cores keep only about 14 bits when accumulating FP8 products, so partial sums go to fp32 on CUDA cores every 128 elements.
- **What stays high-precision**: embedding, output head, MoE gating, normalization and attention run in BF16/fp32; master weights and gradients are fp32; Adam moments are stored in BF16.
- **Validation**: at about 1T tokens on smaller models, the FP8 loss stayed within 0.25% relative error of BF16.

Meta reports that Llama 4 Behemoth was pretrained in FP8 at 390 TFLOP/s per GPU on 32K GPUs. By 2026 FP8 is the default at the frontier (MiMo-V2-Flash on 27T tokens, K-EXAONE with loss comparable to BF16) and realistic for a 32B run, but it adds risk: start in BF16 unless your framework's FP8 path (e.g. Transformer Engine in Megatron-LM or TorchTitan, M13) is validated at your scale.

### FP4 pretraining (NVFP4, 2025-2026)

Blackwell GPUs run FP4 matmuls at 2× (GB200) to 3× (GB300) their FP8 rate. E2M1 has only 16 bit patterns, so it needs very fine scaling: **NVFP4** gives each block of 16 elements one FP8 (E4M3) scale, plus one fp32 scale per tensor. NVIDIA showed in Sep 2025 that a 12B model trained on 10T tokens in NVFP4 matches FP8, and **Nemotron 3 Super** (Mar 2026, 120B total / 12B active) was pretrained on 25T tokens in NVFP4. Its recipe:

- **What stays in BF16**: the last 15% of layers, QKV and attention projections, latent MoE projections, MTP layers and embeddings; the Mamba output projection used MXFP8 because NVFP4 underflowed there.
- **Weights use 2-D 16×16 block scales**, so forward and backward see the same quantized weight; activations and gradients use 1-D blocks along the reduction axis.
- **Random Hadamard transforms** on weight-gradient inputs spread outliers; **stochastic rounding** keeps small gradient updates unbiased.
- **Watch for underflow.** By the end, 7% of parameters had zero weight gradients (about 3× BF16 in a small ablation). A branch switched to MXFP8 for 1.6T tokens near the end: loss improved, downstream accuracy did not.

Thinking Machines (Nov 2026) published a second production recipe, used from pretraining through RL in Inkling 2 Small: only the expert forward pass is NVFP4; the backward pass is re-quantized to MXFP8 with stochastic rounding, the last sixth of layers stays MXFP8, and the expert-parallel combine uses an 8.25-bit format. Against full MXFP8 it was 8% faster in pretraining and 20% faster in RL; full NVFP4 training gave "very large hits" to the loss. Same pattern as Nemotron: 4 bits where errors average out, more where they compound.

For your run: FP4 pretraining is real but young and needs Blackwell plus a validated kernel stack. Megatron Core (v0.21, the default in NVIDIA's 26.12 container) recommends MXFP8 on B200 and still calls NVFP4 "an actively evolving recipe", with first and last layers in BF16. On H100/H200, FP8 is the ceiling. FP4 is also now common for *serving* MoE experts, via quantization-aware training after pretraining (DeepSeek-V4, Kimi K3; M18).

## Stability, monitoring and checkpointing

### Loss spikes and their causes

A **loss spike** is a sudden jump in training loss, often after a gradient-norm spike. Small ones recover; large ones can leave the model permanently worse or hit NaN. Known causes:

- **Attention logit growth**: query-key products grow until attention softmax becomes one-hot and gradients vanish or explode (Dehghani et al., 2023; Wortsman et al., 2023).
- **Output logit divergence**: the log-normalizer of the output softmax drifts far from 0.
- **Optimizer state issues**: Adam's $\epsilon$ too large or $\beta_2$ too high relative to sudden gradient changes; OLMo 2 lowered $\epsilon$ from $10^{-5}$ to $10^{-8}$ and saw steadier gradient norms.
- **Data**: OLMo 2 traced spikes to documents with long repeated n-grams and filtered them (and masks such sequences in the loss). But PaLM found the same "bad" batches did not spike from a different model state.
- **Too high an LR or too short a warmup**, especially at large width.

Wortsman et al. (2023) reproduced these instabilities in small models by raising the LR, so you can test fixes cheaply.

### Fixes: z-loss, QK-norm, initialization

**z-loss.** The softmax is invariant to adding a constant to all logits, so nothing stops the log-normalizer $\log Z = \log\sum_j e^{z_j}$ from drifting, which wastes bf16 precision and can destabilize training. PaLM added

$$\mathcal{L}_z = 10^{-4} \cdot (\log Z)^2,$$

which pins $\log Z$ near 0 without changing the predicted distribution much. OLMo 2 uses weight $10^{-5}$ (its Table 1 and configs; Sec. 3.3.3 writes $10^{-4}$). (The router z-loss for MoE is the same idea, M11.)

**QK-norm.** Apply RMSNorm to queries and keys (per head) before the dot product. The norms bound attention logits, so they cannot grow without limit. OLMo 2 and Qwen3 use it. Models with MLA (DeepSeek-V3, Kimi K2) cannot easily normalize cached keys; Kimi K2 instead used **QK-Clip**: after an update, rescale query and key weights whenever the max attention logit exceeds 100. It reports no loss spikes over 15.5T tokens.

**Initialization.** In OLMo 2's stability ablation, switching to a plain normal init with std 0.02 for all weights removed the loss spikes and cut the gradient-norm spike score from 0.40 to 0.03. GPT-2 style init instead scales residual-branch output projections by $1/\sqrt{2L}$ so the residual stream does not grow with depth (OLMo 2 dropped this). Test the init on small models; muP replaces fixed stds with width-dependent ones.

Other standard measures: **gradient clipping** at global norm 1.0 (DeepSeek-V3), pre-norm or OLMo 2's reordered norm (M10), fp32 softmax and loss computation.

**2026 additions.** DeepSeek-V4 clamps SwiGLU activations (linear branch to $[-10, 10]$, gate at most 10), needs no QK-Clip because queries and KV entries are RMS-normalized, and uses anticipatory routing after spikes (M11). Qwen3.8-Next (gated attention, gated residual stream, Muon) stayed stable at 4× the optimal LR without QK-Clip or clamping. StepFun's Step 3.5 Flash (Feb 2026) traced sporadic spikes to Muon's Newton-Schulz-style iteration in bf16 and fixed them by running just that iteration in fp16; activation blow-ups in a few deep experts stopped only when it clipped activations inside the experts (weight clipping merely delayed them). Microsoft clips activation *gradients* at selected places in MAI Base 2. Arcee's Trinity Large (Feb 2026) is a cautionary tale: a bug silently set its intended $10^{-4}$ z-loss to 0, only $10^{-6}$ was stable when added mid-run, and expert collapse was fixed by six simultaneous changes, so nobody knows which mattered. Unit-test every auxiliary loss.

**When a spike happens anyway:** PaLM's procedure is still standard. Restart from a checkpoint about 100 steps before the spike and skip about 200-500 data batches around it. If spikes repeat, lower the LR slightly from that point.

### What to monitor

Log every step, alert automatically:

- Training loss, and loss on a few fixed held-out sets (web, code, math) every few hundred steps.
- **Global gradient norm**: the earliest warning. OLMo 2's "spike score" is the fraction of values over 7 standard deviations from a rolling 1,000-step mean.
- Per-layer gradient and parameter norms, and the update-to-parameter ratio.
- Max attention logit per layer (Kimi K2's QK-Clip watches exactly this) and output $\log Z$.
- For MoE: expert load, dead experts (M11) and per-expert activation norms; Step 3.5 Flash tracks their max-to-median ratio and warns experts can die despite healthy routing.
- Throughput (tokens/s per GPU), MFU and step time, to catch slow nodes.
- Downstream evals every few billion tokens, using metrics that move smoothly at your scale.

### Checkpointing and restarts

Hardware fails constantly at this scale: Llama 3 saw 466 job interruptions in 54 days (419 unexpected), one every 2.8 hours, and still kept effective training time above 90%.

**Checkpoint size.** For a 32.8B model with mixed-precision Adam you save bf16 weights (2 bytes), fp32 master weights (4) and two fp32 Adam moments (4 + 4): 14 bytes per parameter, about 459 GB. Add the data loader position and RNG states so a resumed run sees exactly the next batch.

**How often?** Young's formula gives the checkpoint interval $\tau \approx \sqrt{2\,\delta\, M}$, where $\delta$ is the time the training stalls per checkpoint and $M$ the mean time between failures. With asynchronous checkpointing (training continues while a background process writes), $\delta \approx 1$ minute; with $M = 167$ minutes, $\tau \approx 18$ minutes. Rotate frequent checkpoints on fast storage, and keep a permanent one every few hundred billion tokens for analysis and WSD cooldown branches.

## Multi-token prediction

**Multi-token prediction (MTP)** adds losses for tokens further ahead than the next one: a denser training signal that pushes the model to plan.

**Parallel heads** (Gloeckle et al., Meta, 2024): a shared trunk with $n$ independent output heads predicting tokens $t+1, \dots, t+n$. At 13B, 4-token prediction solved 12% more HumanEval and 17% more MBPP problems than next-token training, with gains largest on code and at larger scale; the heads also allow self-speculative decoding up to 3× faster.

**Sequential modules** (DeepSeek-V3): for depth $k$, a small module combines the main model's hidden state at position $i$ with the embedding of token $i+k$ (normalized, concatenated, projected), runs one transformer block, and predicts token $i+k+1$ through the shared output head. This keeps the causal chain. The loss is

$$\mathcal{L} = \mathcal{L}_{\text{main}} + \frac{\lambda}{D}\sum_{k=1}^{D} \mathcal{L}^{k}_{\text{MTP}},$$

with $D = 1$ and $\lambda = 0.3$ for the first 10T tokens, then $0.1$. In ablations on 15.7B and 228.7B-total MoEs, MTP improved most benchmarks at no inference cost (the module is dropped). Kept, it is a speculative-decoding draft: the second token is accepted 85-90% of the time, about 1.8× tokens per second (M19). DeepSeek-V4 (2026) keeps this recipe, dropping the weight to 0.1 when the LR decay starts; Qwen4-35B-A3B ships a 2B-parameter, one-layer MTP module. For a Qwen3-32B shape, $D = 1$ adds one transformer block plus a pass through the shared output head: about 0.49B + 0.78B + 0.05B (projection) extra active parameters, about 4% more compute, cheap enough to ablate.

## Small-scale ablations before the big run

The big run should contain no surprises: test every choice at small scale first. A practical plan for a 32B run:

1. **Freeze the tokenizer and the data pipeline first** (M05, D01-D07). Every later ablation depends on them.
2. **Fit a scaling law.** Train 5-8 model sizes at 3-5 compute budgets (an IsoFLOP grid, e.g. $10^{18}$ to $10^{21}$ FLOPs) with WSD schedules so one run gives several token counts. Fit $N_{\text{opt}}(C)$ and the loss frontier. Llama 3 also predicted downstream accuracy in two steps (FLOPs → negative log-likelihood of the correct answer → accuracy), slightly underestimating 405B's ARC-Challenge score across four orders of magnitude. Ai2's open Olmicro ladder (Nov 2026) fitted four models (275M-1.4B) and predicted its 2.7B within 0.3 points.
3. **Tune hyperparameters on proxies.** With muP, sweep LR (and init scale) on a ~100M-1B proxy and transfer; without muP, fit $\eta_{\text{opt}}(C)$ and $B_{\text{opt}}(C)$ as DeepSeek did.
4. **Ablate architecture and data at ~1B scale.** Compare QK-norm on/off, MTP, data mixes, at 20-100B tokens each, on evals that are not noisy at that scale (OLMo 3 builds proxy metrics for this). Change one thing at a time.
5. **Stress-test stability.** Raise the LR 2-4× above the chosen value on small models (Wortsman et al.); keep the fixes (QK-norm, z-loss) that make the model insensitive.
6. **Dry-run at full scale.** A few hundred steps on the full cluster: measure MFU, memory, checkpoint save and restore, failure recovery and data loader throughput.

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

- **Llama 3 (Meta, Jul 2024)** and **DeepSeek-V3 (Dec 2024)**: the reference dense and FP8-MoE recipes used throughout this lesson; DeepSeek-V3 had no irrecoverable spikes or rollbacks.
- **Qwen3 (Apr-May 2025)**: about 36T tokens in 119 languages, in three stages (general at 4K, reasoning-heavy, long-context at 32K).
- **OLMo 2 (Jan 2025) and OLMo 3 (Nov 2025)**: fully open; OLMo 3 32B took about 47 days for all pretraining stages on 512-1,024 H100s.
- **Kimi K2 (Jul 2025)**: 1.04T / 32B MoE on 15.5T tokens with MuonClip (Muon + QK-Clip).
- **DeepSeek-V4 (Apr 2026)** ([report](https://arxiv.org/abs/2606.19348)): Flash (13B active) on 32T tokens, Pro (49B active) on 33T; Muon + AdamW; WSD-shaped LR; batch ramp to 75.5M / 94.4M tokens; sequence length 4K → 1M; MTP; SwiGLU clamping.
- **Qwen3.8-Next / Qwen4 (Aug-Dec 2026)** ([report](https://github.com/QwenLM/Qwen4)): Muon, a refitted LR/batch law, no batch ramp, stable at 4× the optimal LR; warns that loss and benchmarks can disagree.
- **NVIDIA Nemotron 3 Super (Mar 2026; report Apr 2026)** ([report](https://arxiv.org/abs/2604.12374)): 25T tokens pretrained in NVFP4 with a BF16 exception list; highest-quality data mix for the last 20% of tokens under a minus-sqrt LR decay; checkpoint merges instead of decay runs for mid-run readouts.
- **Mistral Large 4 (2026)** ([model card and report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B)): AdamW; batch ramp 40M → 160M tokens; a fitted law predicts batch size, then LR given batch.
- **Meta Muse Glimmer 30B (Aug 2026)** ([report](https://arxiv.org/abs/2610.24628)): dense 30B pretrained by top-256 logit distillation.
- **Step 3.5 Flash (StepFun, Feb 2026)** ([report](https://arxiv.org/abs/2602.10604)): 196B / 11B active on about 17.6T tokens (17.2T in the report's introduction); Muon, LR $2.5\times10^{-4}$ cosine to $5\times10^{-5}$, batch 4,096 → 16,384 sequences, 4,096 H800s; the frankest 2026 stability notes (above).
- **K2-Horizon (MBZUAI IFM, Sep-Nov 2026)** ([report](https://arxiv.org/abs/2611.21003)): six fully open models with data, checkpoints and logs. The dense 32B, the closest open match to your run: AdamW, peak LR $1.5\times10^{-4}$, 19.9M-token batch, weight decay 0.06, about 22T tokens at 8K, then mid-training to 512K.
- **Microsoft MAI Base 2 (Oct 2026)** ([post](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/)): rare closed-lab numbers: 2.8T-total / 80B-active MoE, 50T tokens (with repetition) of organic data, no distillation; Muon; 16K GB200s for 38 days; published LR and weight-decay laws (above).
- **Thinking Machines Inkling 2 Small (Nov 2026)** ([post](https://thinkingmachines.ai/news/inkling-2-small/)): 594B / 17B active; phased pretraining of 8.4T tokens, then 3.8T at 512K context, then short phases of about 320B and 34B tokens; NVFP4 experts from pretraining through RL (above).
- **Reflection Beam (Nov 2026)** ([report](https://arxiv.org/abs/2611.26358)): 501B / 23.4B active; AdamC with published settings (peak LR $7.64\times10^{-4}$, $\beta_2 = 0.857$, 3,547 warmup steps); 23.8T tokens at 16K sequence length on 6,144 GB300s in under 4 weeks.

## Common mistakes and misconceptions

- "Chinchilla says 20 tokens per parameter, so a 32B should see 640B tokens" → 20 tokens per parameter minimizes training compute for a given loss. If the model will be served, train much longer: 2025-2026 models use about 170 to over 20,000 tokens per parameter.
- "Kaplan was wrong" → Kaplan's power laws were real; the allocation exponent came from counting non-embedding parameters, small-scale fits and untuned per-scale settings. Fit your own law, with total parameters and compute.
- "MFU is the fraction of time GPUs are busy" → MFU is useful model FLOPs divided by peak FLOPs. GPUs can be 100% busy at 40% MFU (communication, memory-bound kernels, recomputation), and failures add more on top (OLMo 3: about 35% more GPU-hours than the MFU estimate).
- "Bigger batches are always better on big clusters" → Above the critical batch size you spend more tokens for the same progress. Fit the optimal batch for your optimizer and stay near it: ramp up as $B_{\text{crit}}$ grows (Llama 3, DeepSeek, Mistral) or start there if ablations show the ramp does not help (Qwen with Muon).
- "bf16 needs loss scaling like fp16" → bf16 has fp32's exponent range; loss scaling is an fp16 fix for underflow. bf16's weakness is precision, which is why master weights and reductions stay in fp32.
- "Tune the LR on a small model and copy it to the big one" → Under standard parametrization the optimum shifts with width and token count. Use muP-style transfer or fitted LR laws.
- "A loss spike means bad data; delete the batch" → Spikes usually come from model state (logit growth, optimizer dynamics, even low-precision optimizer math). Prevent them with QK-norm, z-loss, init and LR choices; recover with restart-and-skip; repeated spikes mean the recipe is unstable.
- "The \$5.6M DeepSeek-V3 number is what it costs to build such a model" → It is the final run's GPU rental; research, ablations, failed runs, data and staff are excluded.

## Lab

**L12 · LLM Sizing Calculator** (`labs/l12_sizing/`). You write the calculator to use before renting a GPU: parameter count of a dense or MoE config, training FLOPs ($6ND$ with active parameters), Chinchilla-optimal tokens and $N = \sqrt{C/120}$, GPU-hours and cost from peak FLOP/s and MFU, model-state memory per GPU under ZeRO/FSDP (M13), and KV-cache bytes, applied to a Qwen3-32B-shaped model on 36T tokens. This lab is shared with M13 and O02.

```bash
uv run pytest tests/labs/test_l12_sizing.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l12_sizing.py   # your attempt
```

**L04 · Train a Tiny Modern GPT** (`labs/l04_tiny_gpt/`). Shared with M07 and M10. From this lesson it uses the training recipe: AdamW, linear warmup then a cosine or WSD schedule, and gradient clipping. The tests check schedule values at given steps and that training calls clipping and the schedule every step.

```bash
uv run pytest tests/labs/test_l04_tiny_gpt.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l04_tiny_gpt.py   # your attempt
```


## Read more

- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) and [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) — Kaplan et al., 2020; Hoffmann et al., 2022. The two scaling laws this lesson reconciles.
- [Reconciling Kaplan and Chinchilla Scaling Laws](https://arxiv.org/abs/2406.12907) and [Resolving Discrepancies in Compute-Optimal Scaling of Language Models](https://arxiv.org/abs/2406.19146) — Pearce and Song; Porian et al., 2024. Why the two laws differ.
- [Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws](https://arxiv.org/abs/2401.00448) — Sardana et al., 2024. The math of over-training.
- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) — DeepSeek, 2026. Muon split, LR and batch schedule, MTP, SwiGLU clamp at 32-33T tokens.
- [Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149) — NVIDIA, 2025. Block scales, Hadamard transforms, stochastic rounding, BF16 exceptions.
- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) — Meta, 2024. A large dense run in detail: scaling laws, schedule, reliability.
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — 2024. FP8 training, MTP, batch and LR schedules at 14.8T tokens.
- [Frontier pre-training at Microsoft AI](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/) — Microsoft AI, Oct 2026. Muon at 2.8T parameters, LR and weight-decay laws, real MFU and goodput.
- [Beam Model Technical Report](https://arxiv.org/abs/2611.26358) — Reflection, Nov 2026. Exact optimizer settings, data mix with epoch counts, mid-training budgets.
- [Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer](https://arxiv.org/abs/2203.03466) — Yang et al., 2022. muP and muTransfer.
- [Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations](https://arxiv.org/abs/2405.18392) — Hägele et al., 2024. WSD/cooldown matches cosine; cheaper scaling studies.
- [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656) — OLMo team, 2024. Stability ablations: init, QK-norm, z-loss, spike score.

## Key terms

- **Bits per byte** — Loss normalized by bytes of text, comparable across tokenizers.
- **Scaling law** — A fitted power law predicting loss from parameters, tokens or compute.
- **Compute-optimal (Chinchilla-optimal)** — The $N, D$ split that minimizes loss for a fixed training compute; about 20 tokens per parameter.
- **Over-training** — Training far past compute-optimal so a smaller model is cheaper to serve.
- **IsoFLOP profile** — Loss vs model size at a fixed compute budget; its minimum gives the optimal size.
- **$C \approx 6ND$** — Training FLOPs: 2 per parameter per token forward plus 4 backward.
- **MFU** — Model FLOPs utilization: useful model FLOP/s divided by hardware peak FLOP/s.
- **Critical batch size** — The batch above which more tokens per step barely cut the steps needed.
- **WSD schedule** — Warmup, a long stable constant-LR phase, then a short fast decay.
- **Decoupled weight decay** — AdamW's $w \leftarrow (1-\eta\lambda)w - \eta\hat u$, separate from the gradient.
- **muP** — Scaling init and per-layer LR with width so tuned hyperparameters transfer across widths.
- **Mixed precision** — Low-precision matmuls with fp32 master weights and accumulation.
- **Loss scaling** — Multiplying the loss before backward so fp16 gradients do not underflow.
- **FP8 (E4M3 / E5M2)** — 8-bit floating-point formats with 3 or 2 mantissa bits, used for matmul inputs.
- **Fine-grained scaling** — One quantization scale per small tile or block instead of per tensor.
- **z-loss** — A penalty $c\,(\log Z)^2$ that keeps the softmax log-normalizer near 0.
- **QK-norm** — RMSNorm on queries and keys before attention, which bounds attention logits.
- **Multi-token prediction (MTP)** — Extra training losses for tokens two or more steps ahead.
- **NVFP4** — NVIDIA's 4-bit format: E2M1 values in blocks of 16 sharing an FP8 scale, plus a per-tensor fp32 scale.
- **Muon** — An optimizer that orthogonalizes each weight matrix's momentum update with Newton-Schulz steps; the 2026 default for hidden matrices.
- **Batch-size ramp** — Growing the batch as the critical batch size grows; contested in 2026.
- **Distillation pretraining** — Pretraining on a teacher's top-k next-token distribution instead of the one-hot token.
