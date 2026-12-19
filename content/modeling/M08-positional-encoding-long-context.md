# M08 · Positional Encoding and Long Context

> A 30-40B model in late 2026 is expected to read 128K-256K tokens, and the 2026 flagships (DeepSeek-V4, Qwen4, Kimi K3) claim 1M; the choice of positional encoding (RoPE, its base, which layers get it), how you extend it (YaRN, base increase), and how you train and test long context decide whether that number is real or only printed in the config.

## Learning goals

- You can explain why self-attention without position information is permutation-equivariant and why a causal mask only partly fixes that.
- You can write sinusoidal positions and RoPE from scratch and derive RoPE's relative-position property.
- You can compute RoPE frequencies and wavelengths for a given head size and base, and explain what the base $\theta$ controls.
- You can compare ALiBi, NoPE, partial RoPE and hybrid RoPE/NoPE layers, and name models that use each.
- You can explain position interpolation, NTK-aware scaling, YaRN and Llama 3.1-style scaling, and compute their parameters for a concrete extension (e.g. 32k to 128k).
- You can plan a long-context training stage and choose evaluations (needle-in-a-haystack, RULER, MRCR, downstream and agentic tasks at the target length) that will expose a fake context length.

## Watch first

- [Rotary Positional Embeddings: Combining Absolute and Relative](https://www.youtube.com/watch?v=o29P0Kpobz0) — Efficient NLP, ~11 min. A clean derivation: why absolute and relative encodings fall short, and the rotation's matrix form.
- [RoPE (Rotary positional embeddings) explained: The positional workhorse of modern LLMs](https://www.youtube.com/watch?v=GQPOtyITy54) — DeepLearning Hero, ~14 min. Geometric pictures of rotating query/key vectors, and what goes wrong with sinusoidal embeddings.
- [LLaMA explained: KV-Cache, Rotary Positional Embedding, RMS Norm, Grouped Query Attention, SwiGLU](https://www.youtube.com/watch?v=Mn_9W1nCFLo) — Umar Jamil, ~71 min. Watch the RoPE chapter (24:31-37:19) for the complex-number form and how it maps to code.
- [Long context LLM by stretching RoPE with YaRN | Minimum Viable GPT](https://www.youtube.com/watch?v=2C2JYv2agzo) — computo, ergo sum, ~39 min. Applies PI, NTK-aware, NTK-by-parts and YaRN to a small model and tests each with a pass-key task.
- [Why Do LLMs Struggle With Long Context? | Federico Barbero, Google DeepMind | BLISS e.V.](https://www.youtube.com/watch?v=Dsl2bD6akkM) — BLISS e.V. Berlin, ~49 min. Why long-context generalization fails (softmax dispersion, positional-encoding generalization, representation smoothing), linked to Llama 4's design.

## Why attention needs position information

### Permutation equivariance, formally

Self-attention from M06 computes, for every token $i$,

$$
o_i = \sum_j \mathrm{softmax}_j\!\left(\frac{q_i^\top k_j}{\sqrt{d_h}}\right) v_j, \qquad q_i = W_Q x_i,\ k_j = W_K x_j,\ v_j = W_V x_j,
$$

where $x_i$ is token $i$'s hidden vector and $d_h$ the head size. The score between two tokens depends only on their contents, not on $i$ or $j$ as numbers. If you permute the input tokens with a permutation $\pi$, the outputs are permuted the same way: $o_{\pi(i)}(\pi X) = o_i(X)$. This is **permutation equivariance**. Without position information, "dog bites man" and "man bites dog" produce the same set of vectors, just reordered, and a bidirectional model cannot tell them apart.

The MLP is applied per token, so it cannot fix this either. Position must enter somewhere: added to the embedding (absolute encodings), injected into the attention score (relative encodings, ALiBi), or applied as a transformation of $q$ and $k$ (RoPE).

### Does the causal mask already give position?

Partly. With a causal mask, token $i$ attends only to tokens $1..i$, so the set it averages over has size $i$. A head that attends uniformly to all visible tokens outputs an average whose statistics depend on $i$ (for example, the weight on the first token is $1/i$), so the network can **infer** position. Haviv et al. (2022) showed causal language models trained with no positional encoding (**NoPE**) still learn positional information and reach perplexity close to models with explicit encodings. But this signal is indirect, coarse for distant tokens, and it does not exist in bidirectional encoders. Modern LLMs use NoPE only in some layers, next to layers that carry position.

## Sinusoidal and learned absolute positions

### Sinusoidal encodings (2017)

The original Transformer adds a fixed vector $p_m \in \mathbb{R}^d$ to the embedding of the token at position $m$:

$$
p_{m,2i} = \sin(m\,\omega_i), \qquad p_{m,2i+1} = \cos(m\,\omega_i), \qquad \omega_i = 10000^{-2i/d}, \quad i = 0, \dots, d/2 - 1.
$$

Each pair of dimensions is a clock hand turning at angular speed $\omega_i$ radians per token. The fastest pair ($i = 0$) turns 1 radian per token (wavelength $2\pi \approx 6.3$ tokens); the slowest turns so slowly that its wavelength is about $2\pi \cdot 10000 \approx 63$k tokens for large $d$. Together they act like a binary counter written with smooth digits: fast pairs resolve neighbors, slow pairs tell coarse location.

$p_{m+k}$ is a fixed linear function (a rotation of each pair) of $p_m$, so in principle a layer can learn to read relative offsets. In practice, adding $p_m$ mixes "what" and "where" in one vector, and the attention score $(x_i + p_i)^\top W_Q^\top W_K (x_j + p_j)$ contains cross terms between content and position that the model must learn to untangle.

### Learned absolute positions

GPT-2 and BERT replace the formula with a trainable matrix $P \in \mathbb{R}^{T_{\max} \times d}$: position $m$ adds row $P_m$. This works well inside the trained range but has a hard ceiling: there is no row for position $T_{\max}$, so a GPT-2 with $T_{\max} = 1024$ simply cannot process token 1,025. Rows for rarely seen large positions are also undertrained.

Both absolute schemes generalize poorly past the training length (Press et al., 2021, measured sinusoidal perplexity degrading quickly past it). The fix the field converged on is to encode position **relatively**, inside attention.

## RoPE in detail

### Rotating pairs of dimensions

**RoPE** (Rotary Position Embedding, Su et al., 2021) does not add anything to the embeddings. It rotates each head's query and key vectors by an angle proportional to their position, just before the dot product.

Split a head vector $q \in \mathbb{R}^{d_h}$ into $d_h/2$ pairs $(q_{2i}, q_{2i+1})$. For a token at position $m$, rotate pair $i$ by angle $m\theta_i$:

$$
\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix} =
\begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix}
\begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix},
\qquad \theta_i = b^{-2i/d_h},\quad i = 0,\dots,\tfrac{d_h}{2}-1.
$$

Here $b$ is the **RoPE base** ($\theta$ or `rope_theta` in configs; 10,000 in the original paper). Do the same to $k$ at its position $n$. Values $v$ are **not** rotated. Write the full block-diagonal rotation as $R_m$, so $q'_m = R_m q$ and $k'_n = R_n k$.

Equivalently, treat each pair as a complex number $\tilde q_i = q_{2i} + \mathrm{i}\, q_{2i+1}$. Then RoPE is multiplication by a unit complex number: $\tilde q'_i = \tilde q_i\, e^{\mathrm{i} m \theta_i}$.

### The relative-position property

The attention score after RoPE is

$$
(R_m q)^\top (R_n k) = q^\top R_m^\top R_n k = q^\top R_{n-m}\, k,
$$

because each $2 \times 2$ block is a rotation, and rotations satisfy $R(\alpha)^\top R(\beta) = R(\beta - \alpha)$. In complex form:

$$
\mathrm{score}(m, n) = \mathrm{Re}\sum_{i} \tilde q_i\, \overline{\tilde k_i}\; e^{\mathrm{i}(m-n)\theta_i}.
$$

So the score depends on the positions **only through the offset $m - n$**. RoPE is applied like an absolute encoding (each vector is rotated by its own position, which is cheap and compatible with a KV cache: you rotate each key once when you store it), but it behaves like a relative encoding in the score. Three more properties:

- **Norm-preserving.** Rotations do not change $\|q\|$ or $\|k\|$, so RoPE does not distort the scale of attention logits.
- **Content and position stay separate.** Position enters as a phase, not as an additive vector mixed into the token embedding.
- **Frequencies are a design space.** Each pair is a separate "clock". Fast pairs make the score oscillate quickly with distance (precise local position); slow pairs barely rotate across thousands of tokens, so they act almost like NoPE and can carry long-range content matching. Barbero et al. (2024) found that Gemma 7B uses the highest frequencies to build positional attention patterns (such as "attend to the previous token") and prefers the lowest frequencies for semantic matching.

The RoFormer paper also argued that RoPE scores decay with distance (long-term decay). Barbero et al. dispute that this is why RoPE works; treat the decay argument as a weak heuristic.

### Frequencies, wavelengths and the base $\theta$

The wavelength of pair $i$ (tokens per full turn) is

$$
\lambda_i = \frac{2\pi}{\theta_i} = 2\pi\, b^{2i/d_h}.
$$

The fastest pair has $\lambda_0 = 2\pi \approx 6.3$ tokens for any base. The slowest has $\lambda_{\max} = 2\pi\, b^{(d_h - 2)/d_h} \approx 2\pi b$. The base therefore sets the **longest wavelength**, and the wavelengths in between are spaced geometrically.

Why the base matters for long context: if a pair's wavelength is longer than the training context $L$, then during training that pair only ever saw angles in $[0, 2\pi L/\lambda_i)$, a fraction of a circle. At a position beyond $L$ the pair produces angles the model has **never seen**, and the attention logits become unpredictable. Pairs with $\lambda_i < L$ have seen every angle many times, so they extrapolate safely. Raising the base makes more pairs slow but also makes them rotate less per token, spreading distinct angles across a longer range. Liu et al. (2023, "Scaling Laws of RoPE-based Extrapolation") formalize this as a **critical dimension**: the pairs that do not complete a full period within the training length are the ones that limit extrapolation.

### Code: RoPE in PyTorch

```python
import torch


def rope_inv_freq(d_head: int, base: float = 10_000.0) -> torch.Tensor:
    """theta_i = base^(-2i/d_head) for i = 0..d_head/2-1, shape (d_head/2,)."""
    return base ** (-torch.arange(0, d_head, 2, dtype=torch.float64) / d_head)


def apply_rope(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Rotate interleaved pairs (x[..., 2i], x[..., 2i+1]) of x: (..., T, d_head) by pos * theta_i."""
    ang = pos[:, None].double() * inv_freq[None, :]          # (T, d_head/2)
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


# Relative-position check: shifting both positions by 1000 leaves the score unchanged.
d, inv = 128, rope_inv_freq(128)
q, k = torch.randn(1, d, dtype=torch.float64), torch.randn(1, d, dtype=torch.float64)
s1 = apply_rope(q, torch.tensor([7]), inv) @ apply_rope(k, torch.tensor([3]), inv).T
s2 = apply_rope(q, torch.tensor([1007]), inv) @ apply_rope(k, torch.tensor([1003]), inv).T
assert torch.allclose(s1, s2)
```

Two practical notes. (1) Compute the angles $m\theta_i$ in fp32 or fp64: in bf16, an integer position like 100,000 cannot even be represented exactly, and the rotation becomes noise. (2) Hugging Face's Llama code pairs dimension $i$ with $i + d_h/2$ (the `rotate_half` convention) instead of $2i$ with $2i+1$. The two are equivalent up to a fixed permutation of the rows of $W_Q$ and $W_K$ (their output dimensions), which conversion scripts apply. Mixing conventions gives a model that runs but produces garbage.

### Worked example: wavelengths for a head size of 128

All rows use $d_h = 128$: 64 pairs, with $\lambda_i = 2\pi b^{i/64}$.

| Base $b$ | Used by | $\lambda_{\max}$ (tokens) | Pairs with $\lambda_i > L_{\text{train}}$ |
|---|---|---|---|
| 10,000 | original RoPE, Llama 2 (4k) | 54,410 | 18 of 64 at $L = 4096$ |
| 500,000 | Llama 3 (8k pretraining) | 2,559,196 | 29 of 64 at $L = 8192$ |
| 1,000,000 | Qwen3 (32k stage) | 5,063,256 | 24 of 64 at $L = 32768$ |

First row: with base 10k and 4k training, 18 of 64 pairs never complete a turn. Feed that model 16k tokens and those pairs produce new angles; perplexity blows up. Raising the base to 500k (Llama 3) or 1M (Qwen3) moves the problem rather than removing it: the slowest pairs now need millions of tokens to turn, so within the target length they stay in a narrow, well-trained angle range, and the model learns not to rely on fine distinctions there.

## ALiBi, NoPE and partial RoPE

### ALiBi

**ALiBi** (Attention with Linear Biases, Press et al., 2021) adds no position vector. It subtracts a penalty proportional to distance from each attention score:

$$
\mathrm{score}(i, j) = \frac{q_i^\top k_j}{\sqrt{d_h}} - m_h\,(i - j), \qquad j \le i,
$$

with a fixed head-specific slope $m_h$. For $n$ heads the slopes are the geometric sequence $m_h = 2^{-8h/n}$, $h = 1..n$; for 8 heads, $1/2, 1/4, \dots, 1/256$. Steep heads look only locally; shallow heads see far. The paper's headline: a 1.3B model trained on 1,024 tokens and evaluated on 2,048 matched the perplexity of a sinusoidal model trained on 2,048, while training 11% faster. BLOOM (176B) and MPT used ALiBi.

Why it faded: the linear penalty is a built-in recency bias. A head with slope $1/2$ penalizes a token 1,000 positions back by 500 logits, so it can never retrieve it, and even the shallowest slope ($1/256$) costs about 3.9 logits at distance 1,000. ALiBi "extrapolates" in perplexity mostly by ignoring distant tokens, which is the opposite of what retrieval over 128k tokens needs. No major 2024-2026 frontier model uses it.

### NoPE and hybrid RoPE/NoPE layers

**NoPE** means a layer with no positional encoding; in a causal model it gets position implicitly from the mask. Kazemnejad et al. (2023) found that on small reasoning tasks, NoPE length-generalized better than ALiBi, RoPE and absolute encodings, and proved that NoPE can represent both absolute and relative positions. A NoPE layer has no frequencies to go out of distribution, so it does not break when the context grows; but it is worse at precise local position.

The 2025-2026 practice is a **hybrid**: some layers carry position, and the global (full-context) layers often do not.

- **Llama 4** (Apr 2025) calls this **iRoPE** ("interleaved"): in the released Scout config every 4th layer has no RoPE, and Meta adds inference-time attention temperature scaling for length generalization. Scout is pre-trained and post-trained at 256K context, and Meta claims a 10M-token context.
- **SmolLM3** (Hugging Face, Jul 2025) removes RoPE from every 4th layer, following Cohere's "Rope to Nope and Back Again" (Yang et al., 2025), whose final design uses three RoPE layers with 4,096-token sliding-window attention followed by one NoPE layer with full attention, repeated.
- **NoPE on the global layers, position from the other layers (2025-2026).** [Kimi Linear](https://arxiv.org/abs/2510.26692) (Oct 2025) and [Kimi K3](https://arxiv.org/abs/2607.24653) (Jul 2026) apply NoPE to all MLA (full-attention) layers; the interleaved linear-attention (KDA) layers are order-sensitive by construction and supply position. [Muse Glimmer 30B](https://arxiv.org/abs/2610.24628) (Meta, Aug 2026, dense) repeats [local, local, local, global] and applies RoPE ($\theta = 500{,}000$) only to the 2,048-token sliding-window layers. Mistral Large 4 (2026) also kept NoPE global layers.
- **The same layout across 2026 open models:** [Arcee Trinity Large](https://arxiv.org/abs/2602.17004) (Feb; 3:1, window 4,096), [Reflection Beam](https://arxiv.org/abs/2611.26358) (Nov; 5:1, window 512) and Amazon Ergo (Dec; 48 RoPE layers with window 512, 16 NoPE global layers, per the [LMSYS day-0 post](https://lmsys.org/blog/2026-12-01-amazon-ergo)). Two go further. Ai2's [Olmicro](https://allenai.org/blog/olmicro) (Nov 2026, 275M-2.7B) has no positional encoding: its 4:1 Gated DeltaNet recurrent layers supply order. Thinking Machines' Inkling (Jul 2026, 975B-A41B) replaces RoPE with learned relative attention (per [Hugging Face's launch post](https://huggingface.co/blog/thinkingmachines-inkling); no formula published).

The intuition: position-carrying layers (RoPE windows, linear recurrences) handle local order; NoPE global layers do content-based retrieval over the whole context, with no angles to go out of distribution.

**Counter-evidence: NoPE is not free.** Qwen's design report for Qwen3.8-Next/Qwen4 ([tech report](https://github.com/QwenLM/Qwen4/blob/main/tech_report.pdf), Aug 2026) tested NoPE in the full-attention layers of its 3:1 Gated DeltaNet hybrid. RoPE and NoPE "show little difference during pretraining, but the NoPE variant exhibits a substantially higher rate of endless generation after post-training", so Qwen kept RoPE. Carry position ablations through post-training before you commit.

### Partial RoPE and decoupled RoPE

**Partial RoPE** rotates only a fraction of each head's dimensions and leaves the rest position-free. It is common: GPT-NeoX-20B rotates 25% of each head (`rotary_pct: 0.25`), GPT-J 64 of 256 dimensions, Phi-2 40%, GLM-4.5 50% (`partial_rotary_factor: 0.5`), and MiniMax-M2 64 of 128 (`rotary_dim: 64`). In 2026, Qwen3.5 rotates 64 of its 256 attention-head dimensions ([model card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B), Feb 2026), Qwen4's attention and its sparse-attention indexer rotate 64 dimensions per head, and DeepSeek-V4 applies RoPE to the last 64 dimensions of each query and compressed KV entry. The unrotated dimensions act like NoPE channels inside each head. Barbero et al. (2024) proposed **p-RoPE**, which removes the lowest frequencies (keeping a fraction $p$); on Gemma 2B trained from scratch, keeping 75% of frequencies slightly improved validation perplexity over full RoPE. Gemma 4 (2026) ships "Proportional RoPE (p-RoPE)" on its global layers ([model card](https://gemma.ai/models/gemma-4/model-card/)).

**Decoupled RoPE** is a structural cousin used by DeepSeek-V2/V3 and Kimi K2's multi-head latent attention (MLA): each head has a 128-dimensional part with no position and a separate 64-dimensional part that carries RoPE (`qk_nope_head_dim: 128`, `qk_rope_head_dim: 64`). The split exists so the position-free part can be compressed into a small latent KV cache; why RoPE blocks that compression is explained in M09.

## Context extension

### Why naive extrapolation fails

You pretrain at length $L$ (typically 4k-8k for most tokens, since attention cost grows with $T$; M07). You want to serve at $L' = sL$, with **scale factor** $s$. Feeding longer inputs fails for two reasons: slow RoPE pairs see angles they never saw (previous section), and attention entropy changes, since softmax over 4x more keys spreads probability more thinly. Every method below trades off these two problems, usually followed by a short fine-tuning on long sequences.

### Position interpolation

**Position interpolation (PI)** (Chen et al., 2023) squeezes positions back into the trained range: use position $m/s$ instead of $m$. Equivalently, divide every frequency: $\theta_i' = \theta_i / s$. Now every angle at length $L'$ was seen during training. Chen et al. extended LLaMA 7B-65B to 32,768 tokens with fine-tuning within 1,000 steps, and showed the upper bound on attention-score error for interpolation is at least ~600x smaller than for extrapolation.

The cost: PI also slows the **fast** pairs, which did not need it. With $s = 4$, the fastest pair now turns 0.25 rad per token instead of 1 rad, so neighboring tokens look more alike and local precision drops. This is why PI needs fine-tuning and degrades for large $s$. Gemma 3 uses a PI-style linear factor of 8 on its global layers to go from 32K pretraining to 128K.

### NTK-aware scaling and increasing the RoPE base

**NTK-aware scaling** (proposed in a 2023 Reddit post by "bloc97", formalized in the YaRN paper) asks for a smarter stretch: leave the fastest pair untouched and slow the slowest pair by the full factor $s$, interpolating smoothly in between. Changing the base does exactly that. We need a new base $b'$ such that the slowest frequency drops by $s$:

$$
b'^{-(d_h-2)/d_h} = \frac{b^{-(d_h-2)/d_h}}{s} \;\Longrightarrow\; b' = b \cdot s^{\,d_h/(d_h-2)}.
$$

The fastest frequency, $\theta_0 = b^0 = 1$, does not change for any base. For $d_h = 128$, $s = 4$, $b = 10^6$: $b' = 10^6 \cdot 4^{128/126} \approx 4.09 \times 10^6$. It works reasonably even without fine-tuning; **Dynamic NTK** recomputes $s = \max(1, \ell/L)$ from the current length $\ell$ at each forward pass so short inputs are unaffected.

**Increasing the RoPE base during continued pretraining** is the training-time version of the same idea, also called **ABF** (adjusted base frequency). Xiong et al. (2023) used it for Llama 2 Long, raising the base to 500,000 for 32k context; Llama 3 used base 500,000 from the start; Qwen3 and SmolLM3 raise it per stage (see the recipe table). Because the model is then trained at the new base, there is no mismatch to repair at inference.

### YaRN

**YaRN** (Peng et al., 2023), the method most frontier models use for the final step, has two parts.

**1. NTK-by-parts.** Decide per pair how much to interpolate, using how many full turns the pair makes in the original context, $r_i = L/\lambda_i$:

$$
\gamma(r) = \begin{cases} 0 & r < \alpha \\ 1 & r > \beta \\ \dfrac{r - \alpha}{\beta - \alpha} & \text{otherwise} \end{cases}
\qquad
\theta_i' = (1 - \gamma(r_i))\,\frac{\theta_i}{s} + \gamma(r_i)\,\theta_i.
$$

Pairs completing more than $\beta$ turns in the training context are fast and well-trained: keep them ($\gamma = 1$). Pairs that complete less than $\alpha$ turns are the dangerous slow ones: interpolate them fully like PI ($\gamma = 0$). Blend linearly in between. For Llama the paper uses $\alpha = 1$, $\beta = 32$ (in Hugging Face configs: `beta_slow = 1`, `beta_fast = 32`).

**2. Attention temperature.** Longer contexts spread softmax probability over more keys. YaRN multiplies the logits by $1/t$ with

$$
\sqrt{1/t} = 0.1 \ln s + 1,
$$

implemented by scaling both $\cos$ and $\sin$ (hence both $q$ and $k$) by $\sqrt{1/t}$, so it costs nothing at inference. Hugging Face calls $\sqrt{1/t}$ the `attention_factor`.

The paper reports YaRN needs about 10x fewer tokens and 2.5x fewer training steps than previous methods: Llama 2 7B/13B were extended to 64k ($s = 16$) in 400 steps and to 128k ($s = 32$) with 200 more.

```python
import math
import torch


def yarn_inv_freq(d_head: int, base: float, s: float, L: int,
                  alpha: float = 1.0, beta: float = 32.0) -> tuple[torch.Tensor, float]:
    inv = base ** (-torch.arange(0, d_head, 2, dtype=torch.float64) / d_head)
    r = L / (2 * math.pi / inv)                        # full turns within the original context
    gamma = ((r - alpha) / (beta - alpha)).clamp(0, 1)
    new_inv = (1 - gamma) * inv / s + gamma * inv
    attn_factor = 0.1 * math.log(s) + 1                # multiply cos and sin by this
    return new_inv, attn_factor
```

### Llama 3.1 style frequency-dependent scaling

Llama 3.1 uses a close cousin of NTK-by-parts, defined on wavelengths. The released config has `factor = 8`, `low_freq_factor = 1`, `high_freq_factor = 4`, `original_max_position_embeddings = 8192`, base 500,000:

- wavelength $< 8192/4 = 2048$ tokens: frequency unchanged;
- wavelength $> 8192/1 = 8192$ tokens: frequency divided by 8 (PI);
- in between: blend with weight $\text{smooth} = \frac{8192/\lambda - 1}{4 - 1}$ on the original frequency.

For $d_h = 128$, that is 29 pairs unchanged, 29 pairs divided by 8, and 6 blended. There is no attention temperature. Llama 4 Scout uses the same function with `factor = 16` but `low_freq_factor = high_freq_factor = 1`, so there is no blend band: the 35 pairs with wavelength under 8,192 tokens are unchanged and the other 29 are divided by 16 (Meta's `llama-models` code; Maverick does not scale RoPE).

### Learned frequencies and length-aware softmax (2026)

PI, NTK and YaRN all fix the new frequencies by formula. The 2026 alternative is to let training choose them. Mistral Large 4 (2026, [report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B)) combined two learnable pieces when it turned its sliding-window layers into full-context layers:

- **LeRoPE** (learnable RoPE frequencies, [Karypis et al., 2026](https://arxiv.org/abs/2607.10134)): the $\theta_i$ become trainable parameters. In Mistral's run, the largest changes from YaRN were two bands near the 4K training context, which sped up about 1.5x and 1.8x.
- **SSMax** (Scalable-Softmax, [Nakanishi, 2025](https://arxiv.org/abs/2501.19399)): multiplies the logits by $s_h \ln n$, where $n$ is the number of keys and $s_h$ a learned per-head scale. This attacks the second failure mode, attention entropy: the $\ln n$ factor sharpens a softmax that plain attention would spread more thinly as $n$ grows. YaRN's temperature is a fixed version of the same fix.

Mistral reports that LeRoPE + SSMax beat fixed YaRN on downstream tasks at nearly identical training loss. Reflection's Beam (Nov 2026) uses a fixed cousin of SSMax "to improve length extrapolation": each query's logits are multiplied by $(1 + p/2048)^{0.1}$, $p$ its position, a root form chosen over $\ln n$ for stability. LeRoPE is still one report; for RoPE layers, YaRN or a raised base remains the safe choice.

### Position reindexing for sparse attention (Nov 2026)

Sparse attention (M09) lets each query read only a budget of keys (top-$k$ tokens in DSA, top-$k$ blocks in RiRoPE), but those keys can sit anywhere in a 1M-token context, so RoPE still sees offsets up to 1M. **RiRoPE** ([Zhu et al., Nov 2026](https://arxiv.org/abs/2611.37952)) gives each query's selected keys consecutive positions, in their original order, in training and at inference. Relative distances are then bounded by the budget, not the sequence length, so longer contexts create no unseen angles. The price: true distances are lost, and query-dependent rotations block simple key caching (the paper adds rotation reuse and fused kernels). In OLMo-3-7B continued pretraining at 64K, it raised RULER from 74.10 to 80.24 and HELMET from 42.97 to 47.37 over sparse attention with RoPE+YaRN, and kept about 90% of its 64K RULER score at 512K. With sparse attention, design positions together with key selection.

### Worked example: extending a 32k model to 128k

Take a Qwen3-like model: $d_h = 128$, base $b = 10^6$, trained at $L = 32{,}768$, target $L' = 131{,}072$, so $s = 4$ (this is exactly Qwen3's documented setting: 32,768 native, 131,072 with YaRN).

1. **PI:** every frequency divided by 4. The fastest pair drops from 1 to 0.25 rad/token.
2. **NTK-aware:** new base $b' = 10^6 \cdot 4^{128/126} \approx 4.09 \times 10^6$; fastest pair unchanged.
3. **YaRN:** compute $r_i = 32768/\lambda_i$. Pairs with $\lambda_i < 32768/32 = 1024$ tokens ($r > 32$) are untouched: 24 pairs. Pairs with $\lambda_i > 32768$ ($r < 1$) are divided by 4: 24 pairs. The remaining 16 are blended. Attention factor $\sqrt{1/t} = 0.1 \ln 4 + 1 = 1.139$, so logits are multiplied by $1/t = 1.139^2 \approx 1.30$.
4. **Check against released configs.** OLMo 3 32B ships YaRN with `factor = 8` from 8,192 to 65,536 and `attention_factor = 1.2079` $= 0.1 \ln 8 + 1$. DeepSeek-V3 uses $s = 40$, $\alpha = 1$, $\beta = 32$ from 4K, giving $0.1 \ln 40 + 1 = 1.369$. gpt-oss uses YaRN with `factor = 32` from 4,096 to 131,072.
5. **Cost.** At 128k, the attention-score FLOPs per token of a 32B model are about twice its parameter FLOPs (M07), and the KV cache per sequence grows 4x (M18). Extension is a modeling trick; serving the context is still expensive.

## Long-context training in practice

### The recipe

Pretrain most tokens at 4k-8k, then run a **long-context stage** (part of mid-training, M14) that raises the length in steps, changes RoPE (bigger base, YaRN, or both), and uses data with genuinely long documents. Published recipes:

| Model | Long-context stage |
|---|---|
| Llama 3 (2024) | 6 stages from 8K to 128K, ~800B tokens; move to the next stage when short-context evals have fully recovered and needle-in-a-haystack is solved at that length |
| DeepSeek-V3 (2024) | after pretraining at 4K, YaRN ($s = 40$) plus two phases of 1,000 steps: 32K with batch 1,920, then 128K with batch 480, learning rate $7.3 \times 10^{-6}$ |
| Qwen3 (2025) | hundreds of billions of tokens at 32,768 with base raised from 10k to 1M; YaRN and Dual Chunk Attention give 4x at inference |
| Gemma 3 (2025) | pretrain at 32K, then rescale global-layer RoPE by 8 to reach 128K; local layers keep base 10k |
| SmolLM3 (2025) | 4k to 32k (base 1.5M), then 32k to 64k (base 5M), 50B tokens each; YaRN to 128k at inference |
| DeepSeek-V3.1 (Aug 2025) | same two phases as V3, but the 32K phase grew 10x to 630B tokens and the 128K phase to 209B tokens ([model card](https://huggingface.co/deepseek-ai/DeepSeek-V3.1)) |
| MiMo-V2-Flash (Jan 2026) | 32K to 256K; global-layer base 640,000 raised to 5M, window layers keep 10,000 ([report](https://arxiv.org/abs/2601.02780)) |
| GLM-5 (Feb 2026) | mid-training at 32K (1T tokens), 128K (500B), then 200K (50B) ([paper](https://arxiv.org/abs/2602.15763)) |
| MiniMax-M2 (2026 report) | 8K to 32K to 192K, inside a 9.3T-token decay phase ([paper](https://arxiv.org/abs/2605.26494)) |
| DeepSeek-V4 (Apr 2026) | length grows inside pretraining, 4K to 16K to 64K to 1M; V4-Flash trains dense attention for the first 1T tokens and switches to sparse attention at 64K ([paper](https://arxiv.org/abs/2606.19348)) |
| Nemotron 3 Ultra (Jun 2026) | one 33B-token phase after 20T: 92% of iterations at 1M, 8% at 4K (math and code, to keep short benchmarks); no RULER-style data ([paper](https://arxiv.org/abs/2606.15007)) |
| Kimi K3 (Jul 2026) | 8K to 64K during pretraining, 256K to 1M in the cooldown; NoPE in the MLA layers ([paper](https://arxiv.org/abs/2607.24653)) |
| Reflection Beam (Oct 2026; report Nov 2026) | after 23.8T tokens at 16K: 850B tokens at 32K, then 100B at 512K, optimizer reset per stage, 50% organic long documents in the 512K stage ([report](https://arxiv.org/abs/2611.26358)) |

Lessons from these and from Gao et al. (2024, the ProLong study):

- **Data:** code repositories and books are the best natural long documents, but they must be mixed with high-quality short data or short-context ability drops. Synthetic long data: D09.
- **Train longer than you evaluate:** ProLong found training at lengths beyond the evaluation length improves long-context results. Their ProLong-8B, from Llama 3 with 40B tokens of long-context training, handles 512K tokens.
- **Document masking:** when packing several documents into one long sequence, block attention across document boundaries. Llama 3 found it mattered little in standard pretraining but did matter for continued pretraining on very long sequences; SmolLM3 uses it too.
- **Evaluate on downstream tasks, not perplexity:** low perplexity on long text mostly reflects local prediction and says little about using distant information.
- **Budgets grew, but vary.** From Llama 3's ~800B (2024) to ~840B for DeepSeek-V3.1, 1.55T for GLM-5 and 950B for Beam; DeepSeek-V4 and Kimi K3 moved the ramp into pretraining, and Nemotron 3 Ultra, a hybrid Mamba-Transformer, reached 1M with 33B. With full attention, plan for hundreds of billions of long tokens.
- **Change the attention while you extend.** DeepSeek-V3.2 (Dec 2025, [paper](https://arxiv.org/abs/2512.02556)) converted a dense 128K model to sparse attention (DSA: a light indexer picks the top 2,048 keys per query) with about 2.1B tokens of indexer warm-up, then about 944B tokens of sparse training at 128K. GLM-5 and Mistral Large 4 did the same; M09 covers DSA.
- **Systems:** sequences of 128k tokens need context parallelism (M13) and fused attention (M09).

### Attention sinks

Trained LLMs put a large share of attention on the **first token(s)** of the sequence, whatever they contain. Xiao et al. (2023, StreamingLLM) called these **attention sinks**: softmax must give weights that sum to 1, and a head that wants to "do nothing" dumps its weight on a token that is always visible, the first one. Two consequences for long context. First, if a sliding-window cache evicts the first tokens, the model collapses; StreamingLLM showed that keeping the KV of a few initial tokens (they used 4) plus a rolling window gives stable generation over 4 million tokens, and that a dedicated sink token added in pretraining helps further. Second, a sink lets a head assign little real attention when nothing is relevant, instead of attending to noise. gpt-oss builds this in: each attention head has a learned bias in the softmax denominator, so it can attend to no token at all. MiMo-V2-Flash (Jan 2026) shows why with small windows: in a 32B dense hybrid ablation with 128-token windows, MMLU was 54.9 without the learned sink and 58.3 with it (all-global attention: 57.3). **Gated attention** (Qiu et al., 2025, [paper](https://arxiv.org/abs/2505.06708), a NeurIPS 2025 best paper) removes the need for a sink another way: a per-head sigmoid gate on the attention output, $o' = o \odot \sigma(x W_g)$, lets a head output nearly zero, and the authors report the massive first-token attention disappears and long-context extrapolation improves. Qwen3-Next, Qwen3.5/3.6/4 and Muse Glimmer 30B use it. (Sink mechanics: M06; sliding windows: M09.)

### Lost in the middle

Liu et al. (2023, TACL) put the answer document at different positions in a multi-document QA prompt (and in a synthetic key-value retrieval task) and found a **U-shaped curve**: accuracy is highest when the relevant information is at the beginning or end of the context and drops when it is in the middle. The causes are not settled; plausible ones are a learned recency bias (the next token usually depends on nearby text) and a primacy bias toward the prompt's start. So evaluate retrieval at all depths, and place evidence at varied positions in long-context SFT data.

### Measuring long context: needle-in-a-haystack and RULER

**Needle-in-a-haystack (NIAH)** (Kamradt, 2023): hide one fact ("the best thing to do in San Francisco is...") in filler text (Paul Graham essays), at varying depth (0-100%) and total length, and ask for it. The result is a length x depth heatmap. Llama 3 used it as a gate for each context stage. It is necessary but far too easy: one attention head can find a single lexical match.

**RULER** (Hsieh et al., 2024) is a synthetic benchmark with 13 tasks in four categories: retrieval (8 NIAH variants, including multi-key, multi-value and multi-query), multi-hop tracing (variable tracking), aggregation (common-word and frequent-word extraction) and question answering with distractor documents. It defines **effective context length** as the longest length at which the model's average score stays above Llama 2 7B's score at 4K (85.6%). Of 17 models claiming 32K or more, only about half held that level at 32K; GPT-4 and Llama 3.1 70B claimed 128K but reached 64K.

**Beyond synthetic tests:** HELMET (Yen et al., 2024) found that NIAH-style tasks do not reliably predict downstream performance and tests applications instead (RAG, citation, long-document QA, summarization and more). For 1M-token claims, 2026 reports use harder suites: DeepSeek-V4 reports MRCR (multi-round coreference: find the $k$-th of many similar requests in a long conversation) and CorpusQA at 1M tokens.

### Evaluate at the target length, after post-training

Two 2026 cases where a cheaper layout looked free on short tests and was not, and one the other way:

- **MiniMax-M2** ([report](https://arxiv.org/abs/2605.26494), May 2026) compared a sliding-window hybrid with full attention. They tied on MMLU (85.6 vs 85.5), but at 128K the hybrid lost badly on RULER common-word extraction (72.0 vs 90.0); after SFT it also trailed on SWE-bench Verified (50.2 vs 54.7). MiniMax shipped full attention in every layer.
- **Mistral Large 4** (2026) cut KV cache 16x with sliding windows and KV sharing. Perplexity and knowledge benchmarks looked fine; post-SFT agentic scores (SWE-bench, BrowseComp) did not. Mistral called this the **agentic penalty** and did model surgery on the end-of-phase-1 checkpoint back to (almost) full attention.
- **The counter-case.** In MiMo-V2-Flash's 32B ablation ([report](https://arxiv.org/abs/2601.02780), Jan 2026), 128-token windows with a learned sink matched all-global attention on RULER-32K (89.4 vs 89.4) and beat it on MRCR (34.4 vs 32.5), while *larger* 512-token windows fell to 84.7 and 19.6. Amazon's agentic Ergo (Dec 2026) still ships 512-token windows, with no published ablation.

Qwen's NoPE finding (endless generation only after post-training) fits the same pattern. Hybrid verdicts depend on sinks, window size, which layers carry position and the evaluation; none transfers untested. A credible long-context claim in 2026 shows NIAH (sanity), RULER or MRCR at the target length (effective length), at least one downstream suite, an agentic or long-output check on a post-trained checkpoint, and unchanged short-context scores.

## How frontier labs do it

- **RoPE in most models, with a large base.** Llama 3 and OLMo 2/3 (base 500,000), Qwen3 (1,000,000), SmolLM3 and MiniMax-M2 (5,000,000), gpt-oss (150,000 with YaRN), per their configs.
- **2026 position-encoding choices.** "Full RoPE in every layer" is no longer the only answer:

| Choice | 2025-2026 examples | Evidence and caveat |
|---|---|---|
| RoPE only on local/linear layers, NoPE on global layers | Llama 4 (iRoPE), Kimi Linear and K3 (NoPE MLA), Trinity Large, Muse Glimmer 30B, Mistral Large 4, Reflection Beam, Amazon Ergo | no angles to go out of distribution; Qwen saw more endless generation with NoPE after post-training |
| Partial RoPE (a fraction of each head) | Qwen3.5 (64 of 256 dims), Qwen4 (64 rotary dims), DeepSeek-V4 (last 64 dims), GLM-4.5 (50%), MiniMax-M2 (64 of 128) | position-free channels for content matching; also needed for MLA-style KV compression (M09) |
| p-RoPE (drop the lowest frequencies) | Gemma 4 global layers | Barbero et al. 2024: small perplexity gain at 2B |
| Learned frequencies or length-aware logit scaling | Mistral Large 4 (LeRoPE + SSMax), Reflection Beam (fixed $(1+p/2048)^{0.1}$) | LeRoPE + SSMax beat fixed YaRN downstream in one report |
| No explicit position, or learned relative attention | Olmicro (NoPE in a 4:1 Gated DeltaNet hybrid), Inkling (relative attention, no RoPE) | recurrent layers supply order; Inkling publishes no formula or ablation |

- **YaRN is the default inference-time extension.** DeepSeek-V3, Kimi K2, gpt-oss, OLMo 3 32B and Qwen3 ship YaRN parameters in their configs (Kimi K2: factor 32 from 4,096; others in the worked example); Llama 3.1 and Llama 4 Scout use their own "llama3" scaling.
- **Different RoPE per layer type.** Gemma 3: base 10k on 1,024-token sliding-window layers, base 1M plus a factor-8 linear scale on global layers, 5 local per global. MiMo-V2-Flash: base 10k on 128-token windows, 640,000 (later 5M) on global layers.
- **Native 1M context in 2026 flagships.** DeepSeek-V4, Kimi K3, Qwen4-35B-A3B (about 1M native, per its [repo](https://github.com/QwenLM/Qwen4)), Mistral Large 4, Nemotron 3 Ultra, Amazon Ergo. All pair the position scheme with sparse, windowed, compressed or linear attention (M09); at 1M tokens dense attention FLOPs would dwarf parameter FLOPs (M07). For a 30-40B dense model, 128K-256K is still the practical target.
- **Pick layouts on long and agentic evals, and report effective length.** RULER showed claimed lengths often exceed effective lengths by 2x or more.

## Common mistakes and misconceptions

- "The causal mask makes position encodings unnecessary" → It gives an implicit, coarse signal (NoPE works in some layers), but frontier models still carry explicit order in most layers: RoPE on local layers, or recurrent layers (Olmicro).
- "RoPE adds a position vector to the embedding" → RoPE rotates $q$ and $k$ inside each attention layer; nothing is added to the embedding and $v$ is not rotated.
- "A bigger RoPE base is free extra context" → It helps only if the model is trained at that base on long sequences; changing it at inference without training shifts every angle and hurts quality.
- "Position interpolation is the best extension method" → PI also slows the high-frequency pairs that did not need it, blurring local order; NTK-by-parts/YaRN keep fast pairs untouched and interpolate only slow ones.
- "YaRN is just a different base" → YaRN interpolates per pair based on how many turns it makes in the original context and adds an attention temperature $\sqrt{1/t} = 0.1 \ln s + 1$.
- "If MMLU and perplexity do not move, the cheaper attention or position layout is safe" (or "sliding windows always hurt") → MiniMax-M2's hybrid tied on MMLU but lost 18 points on RULER-128K CWE, while MiMo-V2-Flash's 128-token windows with a sink did not lose. Test your layout at the target length, on a post-trained checkpoint.
- "Passing needle-in-a-haystack means long context works" → NIAH is a single lexical lookup; RULER found that models with near-perfect vanilla NIAH still drop sharply on multi-key, multi-hop and aggregation tasks as length grows.
- "ALiBi extrapolates, so it is the best choice for long context" → ALiBi keeps perplexity low by down-weighting distant tokens, which makes long-range retrieval hard.

## Lab

**L03 · Attention, RoPE and GQA** (`labs/l03_attention/`). Shared with M06 and M09. After this lesson, do steps 4-5: build the RoPE cos/sin tables and apply the rotation to queries and keys. The tests check that the rotation keeps norms and that scores depend only on the relative offset. The lab uses the half-split pairing (GPT-NeoX, Hugging Face Llama); this lesson's code uses the RoFormer pairing `(x[2i], x[2i+1])`. Both have the relative-position property.

```bash
uv run pytest tests/labs/test_l03_attention.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l03_attention.py   # your attempt
```


## Read more

- [RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)](https://arxiv.org/abs/2104.09864) — the RoPE paper.
- [Rotary Embeddings: A Relative Revolution (EleutherAI blog)](https://blog.eleuther.ai/rotary-embeddings/) — the clearest written explanation of RoPE, with code and early experiments.
- [Train Short, Test Long: ALiBi (Press et al., 2021)](https://arxiv.org/abs/2108.12409) — linear-bias positions and the first careful extrapolation study.
- [Haviv et al., 2022](https://arxiv.org/abs/2203.16634) and [Kazemnejad et al., 2023](https://arxiv.org/abs/2305.19466) — why causal NoPE works, and NoPE vs RoPE vs ALiBi on length generalization.
- [YaRN: Efficient Context Window Extension of Large Language Models (Peng et al., 2023)](https://arxiv.org/abs/2309.00071) — NTK-aware, NTK-by-parts and YaRN in one paper; the formulas used by most configs.
- [Position Interpolation (Chen et al., 2023)](https://arxiv.org/abs/2306.15595) and [Llama 2 Long (Xiong et al., 2023)](https://arxiv.org/abs/2309.16039) — PI with its error bound, and continued pretraining with a raised RoPE base.
- [Round and Round We Go! What makes Rotary Positional Encodings useful? (Barbero et al., 2024)](https://arxiv.org/abs/2410.06205) — how trained models actually use RoPE frequencies; p-RoPE.
- [Rope to Nope and Back Again: A New Hybrid Attention Strategy (Yang et al., 2025)](https://arxiv.org/abs/2501.18795) — the RoPE/NoPE hybrid behind SmolLM3-style layers.
- [Efficient Streaming Language Models with Attention Sinks (Xiao et al., 2023)](https://arxiv.org/abs/2309.17453) — attention sinks and StreamingLLM.
- [Lost in the Middle (Liu et al., 2023)](https://arxiv.org/abs/2307.03172), [RULER (Hsieh et al., 2024)](https://arxiv.org/abs/2404.06654), [HELMET (Yen et al., 2024)](https://arxiv.org/abs/2410.02694) and [How to Train Long-Context Language Models (Effectively) (Gao et al., 2024)](https://arxiv.org/abs/2410.02660) — how to evaluate and train long context honestly.
- [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348), [Kimi K3 (2026)](https://arxiv.org/abs/2607.24653), [the MiniMax-M2 series report (2026)](https://arxiv.org/abs/2605.26494) and [Qwen's Qwen3.8-Next/Qwen4 design report (2026)](https://github.com/QwenLM/Qwen4/blob/main/tech_report.pdf) — 2026 practice: 1M-token schedules, NoPE global layers, partial RoPE, and misleading short-context ablations.
- [MiMo-V2-Flash (Xiaomi, Jan 2026)](https://arxiv.org/abs/2601.02780), [Beam (Reflection, Nov 2026)](https://arxiv.org/abs/2611.26358) and [RiRoPE (Zhu et al., Nov 2026)](https://arxiv.org/abs/2611.37952) — small windows with a learned sink, length-aware logit scaling, and positions co-designed with sparse attention.

## Key terms

- **Permutation equivariance** — permuting the inputs permutes the outputs the same way; self-attention without positions has it.
- **Absolute position encoding** — a vector per position added to the token embedding (sinusoidal or learned).
- **Relative position encoding** — position enters the attention score as a function of the offset between query and key.
- **RoPE** — rotary position embedding; rotates pairs of $q$/$k$ dimensions by position-proportional angles so scores depend on $m - n$.
- **RoPE base ($\theta$, `rope_theta`)** — the constant $b$ in $\theta_i = b^{-2i/d_h}$; sets the longest wavelength.
- **Wavelength** — tokens per full rotation of a RoPE pair, $\lambda_i = 2\pi/\theta_i$.
- **ALiBi** — attention bias that subtracts a head-specific slope times the distance from each score.
- **NoPE** — a layer (or model) with no explicit positional encoding; relies on the causal mask.
- **Partial RoPE** — rotating only a fraction of each head's dimensions.
- **Decoupled RoPE** — MLA's separate small RoPE-carrying query/key part next to a position-free part.
- **Scale factor $s$** — ratio of target context length to original training length.
- **Position interpolation (PI)** — dividing positions (or all frequencies) by $s$ so angles stay in the trained range.
- **NTK-aware scaling** — changing the RoPE base to $b\, s^{d_h/(d_h-2)}$ so low frequencies are interpolated and high ones kept.
- **ABF (adjusted base frequency)** — raising the RoPE base during long-context continued pretraining.
- **YaRN** — per-pair interpolation by a ramp on $r = L/\lambda$ plus an attention temperature $\sqrt{1/t} = 0.1\ln s + 1$.
- **Attention sink** — a token (usually the first) that absorbs attention weight heads do not want to place elsewhere.
- **Lost in the middle** — the U-shaped drop in accuracy when relevant information sits mid-context.
- **Needle-in-a-haystack (NIAH)** — test that hides a fact at a chosen depth in filler text and asks for it.
- **RULER** — synthetic long-context benchmark (13 tasks) that measures effective context length.
- **Effective context length** — the longest length at which a model still meets a quality threshold, not the configured maximum.
- **p-RoPE** — RoPE with the lowest frequencies removed, keeping a fraction $p$ of the pairs (Gemma 4 global layers).
- **LeRoPE** — RoPE whose frequencies $\theta_i$ are learned during training.
- **RiRoPE** — RoPE for sparse attention that gives each query's selected keys consecutive positions, so offsets are bounded by the key budget.
- **SSMax (Scalable-Softmax)** — multiplies attention logits by a learned per-head scale times $\ln n$ ($n$ = number of keys) so attention does not flatten.
- **Agentic penalty** — long-context agentic quality lost to an attention or position layout that looked free on perplexity and short benchmarks.
- **MRCR** — multi-round coreference: a long-context test that asks for the $k$-th of many similar requests hidden in a long conversation.
