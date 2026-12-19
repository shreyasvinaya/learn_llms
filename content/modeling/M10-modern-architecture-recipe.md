# M10 · The Modern LLM Architecture Recipe

> Every open 30-40B model of 2024-2026 is built from the same small set of parts; if you know which parts are settled, which are still debated, and why each stability trick exists, you can write a config for your own model in an afternoon and spend your compute on data and training instead of on avoidable divergences.

## Learning goals

- You can list the standard 2025 decoder block (pre-norm RMSNorm, SwiGLU, RoPE, GQA, no biases, QK-norm) and give the reason for each choice.
- You can read the configs of Llama 3, Qwen3, DeepSeek-V3, Gemma 3, gpt-oss, Kimi K2 and OLMo 2/3 side by side and explain where and why they differ.
- You can choose shape hyperparameters (depth, width, head dimension, MLP ratio, vocabulary size, RoPE base) for a 30-40B model and justify them with published evidence and hardware constraints.
- You can write down a complete ~32B dense config, count its parameters to within 0.1%, and derive its FLOPs per token, weight memory and KV cache.
- You can explain the two classic large-model instabilities (attention-logit growth, output-logit divergence) and how QK-norm, z-loss, logit soft-capping, sandwich/output norms and QK-Clip address them.
- You can say which 2026 additions (gated attention, widened residual streams, small local windows with sinks, NoPE or partial RoPE on global layers, N-gram embeddings, SwiGLU clamping) are worth adopting in a first 30-40B build.
- You can make and defend an architecture decision for your own 30-40B model.

## Watch first

- **Core:** [Stanford CS336 Lang. Modeling from Scratch | Spring 2025 | Lec. 3: Architectures, Hyperparameters](https://www.youtube.com/watch?v=ptFiH_bHnJw) — Stanford Online (Tatsu Hashimoto), ~1 h 27 min. The best single lecture on this topic: a survey of what dozens of real models chose for norms, activations, positions, shapes and stability tricks. A Spring 2026 version ([Lecture 3: Architectures](https://www.youtube.com/watch?v=lVynu4bo1rY)) updates the survey.
- [The Big LLM Architecture Comparison](https://www.youtube.com/watch?v=rNlULI-zGcw) — Sebastian Raschka, ~1 h 27 min. Walks through DeepSeek V3, OLMo 2, Gemma 3, Qwen3, SmolLM3, Kimi K2 and more, model by model. Watch for the diagrams of where each model puts its norms.
- [LLaMA explained: KV-Cache, Rotary Positional Embedding, RMS Norm, Grouped Query Attention, SwiGLU](https://www.youtube.com/watch?v=Mn_9W1nCFLo) — Umar Jamil, ~1 h 11 min. If any of the standard parts is still fuzzy, this explains each one from first principles with the math.
- [OLMo leads on the secrets of training language models (w Dirk Groeneveld, Kyle Lo, & Luca Soldaini)](https://www.youtube.com/watch?v=dS7QI99uJVc) — Interconnects AI, ~1 h 13 min. The OLMo 2 leads on the stability problems behind their architecture changes, after a failed 70B run in early 2024. Watch for why they changed norm placement and added QK-norm and z-loss.

## The standard decoder block

The decoder-only transformer from M07 has converged. Here is the shared block, with the reason for each choice.

```mermaid
flowchart TB
  X["residual stream x"] --> N1["RMSNorm"] --> ATT["GQA attention<br/>RoPE on q,k; QK-norm; no biases"] --> ADD1(("+"))
  X --> ADD1
  ADD1 --> N2["RMSNorm"] --> MLP["SwiGLU MLP<br/>gate, up, down; no biases"] --> ADD2(("+"))
  ADD1 --> ADD2
  ADD2 --> NEXT["next block ... final RMSNorm, untied LM head"]
```

### Pre-norm and RMSNorm

**Pre-norm** places the normalization on the input of each sub-layer, $x' = x + F(\operatorname{Norm}(x))$, so the residual path is a clean sum. M07 explains why this trains stably; the variants come back below under stability.

**RMSNorm** (Zhang and Sennrich, 2019) replaces LayerNorm:

$$
\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot g,
$$

where $x \in \mathbb{R}^d$ is one token's vector, $\epsilon$ is a small constant (around $10^{-6}$ to $10^{-5}$) and $g \in \mathbb{R}^d$ a learned gain. Compared with LayerNorm it drops the mean subtraction and the bias. Intuition: what stabilizes training is controlling the *scale* of activations; re-centering adds little. RMSNorm is cheaper (one reduction instead of two) and has no bias parameter, which fits the "no biases" rule. Every model in this lesson uses it.

### SwiGLU feed-forward

The 2017 MLP was $W_2\,\mathrm{ReLU}(W_1 x)$. The gated linear unit family (Shazeer, 2020, "GLU Variants Improve Transformer") multiplies two projections, one passed through a nonlinearity:

$$
\operatorname{SwiGLU}(x) = W_{\text{down}}\big(\operatorname{SiLU}(W_{\text{gate}}\, x) \odot W_{\text{up}}\, x\big), \qquad \operatorname{SiLU}(z) = z\,\sigma(z),
$$

with $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d_{ff} \times d}$ and $W_{\text{down}} \in \mathbb{R}^{d \times d_{ff}}$. Intuition: the gate lets each hidden unit decide, per token, how much of the "up" signal to pass, a multiplicative interaction a plain ReLU MLP lacks. Shazeer's experiments showed lower perplexity at equal compute, and it has been the default since PaLM and LLaMA. Gemma uses the same structure with a GELU gate (GeGLU).

The cost is three matrices instead of two, $3 d\, d_{ff}$ parameters. To match a $4d$ two-matrix MLP ($8d^2$), set $d_{ff} = \tfrac{8}{3} d$. Real models usually go wider than that (see "MLP ratio" below).

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.gate = nn.Linear(d, d_ff, bias=False)
        self.up = nn.Linear(d, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps, self.g = eps, nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute the statistic in fp32 even when x is bf16: this is a common stability detail.
        rms = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).type_as(x) * self.g
```

### Attention: RoPE, GQA, no biases

- **RoPE** (M08) rotates query/key pairs by position, so attention scores depend on relative position. All seven model families here use it; many 2026 designs drop it in their global layers (see "The late-2026 attention block" below and M08).
- **GQA** (M09) with 8 KV heads is the dense default; DeepSeek-V3 and Kimi K2 use MLA instead.
- **No biases.** PaLM (2022) removed biases from all dense layers and layer norms and reported that it increased training stability for large models. Llama, Qwen3, OLMo 2 and DeepSeek-V3 have no biases in their linear layers. Qwen2 kept a bias on the Q/K/V projections; the Qwen3 report says it removed this "QKV-bias used in Qwen2". The exception in this lesson is gpt-oss, whose config sets `attention_bias: true` and whose checkpoint also has biases on the expert MLPs and the router. The point is stability and simplicity, not parameters.

### QK-norm

**QK-norm** applies an RMSNorm (with a learned gain) to each head's query and key vectors *after* the projections and *before* RoPE and the dot product:

$$
\text{logit}_{ts} = \frac{\operatorname{RoPE}\big(\operatorname{RMSNorm}(q_t)\big)^\top \operatorname{RoPE}\big(\operatorname{RMSNorm}(k_s)\big)}{\sqrt{d_h}} .
$$

After normalization, $\lVert q \rVert$ and $\lVert k \rVert$ are about $\sqrt{d_h}$ times the gains, so the logit magnitude can only grow through the learned gains, slowly. This removes the main path to attention-logit blow-up (see "Attention-logit growth and QK-norm" below). It was used at scale by ViT-22B (2023) and is now in Qwen3, OLMo 2/3, Gemma 3 and many 2026 releases (Arcee Trinity, Reflection Beam, Amazon Ergo, Muse Spark Open). Llama 3 does not use it. (Qwen3 and Gemma normalize each head with a shared $d_h$-sized gain; OLMo 2/3 apply one RMSNorm over the full concatenated query and key projections. The effect is similar.)

### Tied vs untied embeddings

**Tied** embeddings reuse the input embedding matrix $E \in \mathbb{R}^{V \times d}$ as the output projection; **untied** models learn a separate LM head. M07 covers the mechanics. The rule in practice: tie in small models, where $Vd$ is a big fraction of parameters, and untie in larger ones, where it is a small fraction and the separate head gives the input and output roles more freedom. Qwen3 ties at 0.6B-4B and unties at 8B and above; Llama 3.2 1B ties while Llama 3.1 8B/70B do not; DeepSeek-V3, Kimi K2, gpt-oss and OLMo 2 do not. Google is the notable exception: Gemma 2 ties at every size, and the 2026 Gemma 4 31B config still has `tie_word_embeddings: true`, with a 262k vocabulary. IBM's Granite 4.1 30B (Apr 2026) also ties; its Granite 4.2 reasoning successor (Aug 2026), same shape, unties.

For a 32B model with $V = 151{,}936$ and $d = 5120$, untying costs $0.78$B extra parameters, 2.4% of the model.

## Side-by-side: seven model families

All numbers below are from the models' Hugging Face `config.json` files and technical reports.

### Dense models: Llama 3, Qwen3, Gemma 3, OLMo 2/3

| | Llama 3.1 70B | Qwen3-32B | Gemma 3 27B | OLMo 2 32B | OLMo 3 32B |
|---|---|---|---|---|---|
| Released | Jul 2024 | Apr-May 2025 | Mar 2025 | Mar 2025 | Nov 2025 |
| Layers $L$ | 80 | 64 | 62 | 64 | 64 |
| Width $d$ | 8192 | 5120 | 5376 | 5120 | 5120 |
| Query / KV heads | 64 / 8 | 64 / 8 | 32 / 16 | 40 / 8 | 40 / 8 |
| Head dim $d_h$ | 128 | 128 | 128 | 128 | 128 |
| MLP $d_{ff}$ (ratio) | 28672 (3.5x) | 25600 (5.0x) | 21504 (4.0x) | 27648 (5.4x) | 27648 (5.4x) |
| Activation | SwiGLU | SwiGLU | GeGLU | SwiGLU | SwiGLU |
| Norm placement | pre | pre | pre + post (sandwich) | output norm | output norm |
| QK-norm | no | yes | yes | yes | yes |
| Attention | full | full | 5:1 local (1024) : global | full | 3:1 local (4096) : global |
| Vocab | 128,256 | 151,936 | 262,208 | 100,352 | 100,278 |
| Tied | no | no | yes | no | no |
| RoPE base $\theta$ | 500,000 (+ Llama-3 scaling) | 1,000,000 | 10k local / 1M global | 500,000 | 500,000 (+ YaRN) |

(Reported pretraining budgets: OLMo 2 32B about 6T tokens, Qwen3 36T tokens, Llama 3 405B 15.6T tokens.)

### MoE models: DeepSeek-V3, Kimi K2, gpt-oss

| | DeepSeek-V3 | Kimi K2 | gpt-oss-120b |
|---|---|---|---|
| Released | Dec 2024 | Jul 2025 | Aug 2025 |
| Total / active params | 671B / 37B | 1.04T / 32B | 117B / 5.1B |
| Layers / width | 61 / 7168 | 61 / 7168 | 36 / 2880 |
| Attention | MLA, 128 heads | MLA, 64 heads | GQA 64 / 8, $d_h = 64$, alternating 128-token window : dense, sinks |
| MLP | first 3 layers dense; then 256 routed + 1 shared expert, top-8, sigmoid routing | first 1 layer dense; then 384 routed + 1 shared, top-8 | 128 experts, top-4, clamped SwiGLU |
| Biases | none | none | attention, expert-MLP and router biases |
| Vocab | 129,280 | 163,840 | 201,088 (o200k_harmony) |
| RoPE | $\theta$ = 10k + YaRN (x40) | $\theta$ = 50k + YaRN (x32) | $\theta$ = 150k + YaRN (x32) |
| Stability notes | RMSNorm on MLA latents; aux-loss-free balancing | MuonClip optimizer with QK-Clip | pre-norm RMSNorm, learned softmax sink per head |

The MoE parts (routing, shared experts, balancing) are the subject of M11; here only the non-MoE choices matter.

### 2026 references at your size

Four 2026 open models sit right at the 30-40B target (numbers from their `config.json` files and reports):

| | Gemma 4 31B | Muse Glimmer 30B (Meta) | Qwen3.5-27B | Qwen4-35B-A3B |
|---|---|---|---|---|
| Released | 2026 | Oct 2026 | Feb 2026 | Dec 2026 |
| Type | dense | dense | dense hybrid | MoE hybrid, 3B active |
| Layers / width | 60 / 5376 | 52 / 6656 | 64 / 5120 | 40 / 2048 |
| Mixers | 5:1 local (1,024) : global | 3:1 local (2,048) : global | 3:1 Gated DeltaNet : gated attention | 3:1 Gated DeltaNet : QSA sparse attention |
| Query / KV heads, $d_h$ | local 32 / 16, 256; global 32 / 4, 512 with $K = V$ | 32 / 2, 128 | 24 / 4, 256 | 16 / 2, 256 |
| MLP | GeGLU 21,504 (4.0x) | SwiGLU 19,968 (3.0x) | SwiGLU 17,408 (3.4x) | 256 experts, top-8 + 1 shared |
| Position | RoPE 10k local; 25% proportional RoPE, base 1M, global | RoPE 500k on local layers only; global layers none | 25% partial RoPE | 25% partial RoPE; 1M native context |
| Other | QK-norm, final soft-cap 30, tied, vocab 262,144 | gated attention, untied, vocab 202,048, pretrained by distillation from Muse Spark | gated attention, vocab 248,320 | gated residual (4 branches), N-gram embeddings at layer 2, MTP |

Three trends show: very few KV heads (2-4) in the global layers, often with wide heads (256-512), no or partial RoPE in global layers (M08), and gated attention. Muse Glimmer 30B is the closest published blueprint for a dense 30B with a full recipe.

Not every 2026 dense model follows these trends. IBM's [Granite 4.1 30B](https://huggingface.co/ibm-granite/granite-4.1-30b) (Apr 2026) went back from the hybrid Mamba-2 MoE of Granite 4.0 to a plain dense block (IBM gives no reason): 64 layers, $d = 4096$, GQA 32 / 8 with $d_h = 128$, full RoPE attention, SwiGLU 32,768 (8.0x), tied 100k vocabulary, 28.9B parameters, roughly 15T tokens ([IBM blog](https://huggingface.co/blog/ibm-granite/granite-4-2)).

### What the table tells you

**Settled** (everyone agrees): decoder-only, RMSNorm, gated MLP (SwiGLU or GeGLU), RoPE (at least on local layers), no biases (gpt-oss is the one exception), GQA or MLA instead of MHA, head dimension 128 (256 in many 2026 designs), untied embeddings above ~8B (except Google, Granite 4.1).

**Still varying**: norm placement (pre, sandwich, output), QK-norm (yes for Qwen3, Gemma 3, OLMo; no for Llama 3, DeepSeek-V3), local/global attention ratio, vocabulary size (100k to 262k), RoPE base, MLP ratio (3.5x to 8x), and dense vs MoE.

**New in 2025-2026 and spreading** (next subsections): gated attention, widened residual streams, lookup-table memory, activation clamping.

**A useful reading habit**: when two good labs disagree on a choice, it usually means the choice matters little at their scale, or it interacts with something else (optimizer, data, kernel support). Spend ablation budget on the choices that actually differ in your setting.

### 2026 additions to the block

- **Gated attention** (Qwen, NeurIPS 2025 Best Paper): multiply the attention output by a per-head, per-channel sigmoid gate, $o' = o \odot \sigma(x W_g)$ with $W_g \in \mathbb{R}^{d \times n_h d_h}$, before $W_O$. It improved loss and stability over 30 variants up to 15B MoE and removes the attention sink. Cost: one more $d \times n_h d_h$ matrix per layer (1.4B parameters in Muse Glimmer 30B). Used in Qwen3-Next to Qwen4, Kimi K3, Muse Glimmer, Trinity and Beam. **Adopt it.**
- **Widened residual streams.** Instead of one residual vector, keep $n$ parallel streams mixed by a learned matrix. DeepSeek's mHC (Dec 2025) constrains that matrix to be doubly stochastic so the identity path survives depth; DeepSeek-V4 uses $n = 4$. Qwen4 uses a 4-branch gated residual and Kimi K3 uses Attention Residuals (attention over earlier layers' outputs). Late-2026 follow-ups: SimpleHC (Nov 2026) drops the mixing matrix and matches mHC on 15B-30B MoE models at 2.4% extra training time; Multi-Stream Attention Residuals (Oct 2026) report 1.58x iso-loss compute on 18B-28B MoE (mHC: 1.30x). Real gains, but custom code and MoE-only evidence. **Optional; not for a first build.**
- **Lookup-table memory.** Engram (DeepSeek, Jan 2026) and Qwen4's N-gram embeddings add large hashed N-gram embedding tables (Qwen4-35B-A3B: 20B parameters at layer 2) that cost almost no FLOPs and can live in host memory. A sparsity axis next to MoE (M11). **Not for a first build.**
- **SwiGLU clamping** (see stability below): cheap and harmless. **Adopt if you see activation outliers.**

### The late-2026 attention block: RoPE local, NoPE global

Several 2026 reports share one attention block: sliding-window layers with RoPE, interleaved with global layers that have **no positional encoding (NoPE)**, often with QK-norm and an output gate. Arcee Trinity Large (Feb 2026; 3:1, window 4,096), Muse Glimmer 30B (3:1, 2,048), Reflection Beam (Oct 2026; 5:1, window 512) and Amazon Ergo (Dec 2026; 3:1, window 512, 1M context) all do this; the dense Ripple-65B (Dec 2026) has NoPE global layers, but its card does not say what its local layers use. The idea: local layers get word order from RoPE, and the global layers never see a rotation angle they were not trained on (M08).

Three 2026 results say how far to trust it:

- **A smaller window can be better, if it has a sink.** Xiaomi's MiMo-V2-Flash report (Jan 2026) ablated hybrid layouts on a 32B dense model (250B tokens; MMLU on the base models, NoLiMa after 32K extension, MRCR after long-context SFT). With a learned per-head attention sink (the gpt-oss softmax-denominator bias), a 128-token window beat all-global attention: MMLU 58.3 vs 57.3, NoLiMa 51.2 vs 49.7, MRCR 34.4 vs 32.5. Without the sink, MMLU fell to 54.9. A 512-token window with a sink tied on MMLU (58.3) but fell on long context (NoLiMa 38.5, MRCR 19.6). Bigger was not safer; MMLU could not tell.
- **NoPE can fail after post-training.** Qwen's design report for Qwen3.8-Next (Aug 2026) found RoPE and NoPE full-attention layers "show little difference during pretraining", but NoPE gave "a substantially higher rate of endless generation" after post-training. Qwen kept RoPE.
- **The agentic penalty depends on the configuration.** Mistral Large 4 and MiniMax-M2 lost agentic quality with short windows (see "Picking an architecture"), but Ergo, an agentic-coding model, ships 512-token windows (no ablation published).

For a first 30-40B build, 3:1 local:global with a 2,048-4,096 window and RoPE everywhere is still the safe choice. A small window with a sink or gate, and NoPE global layers, are ablations to judge after SFT on long-context and agentic evals.

## Shape choices

### Depth vs width

Kaplan et al. (2020) found that "network width or depth have minimal effects within a wide range": at a fixed non-embedding parameter count, loss is nearly flat across a broad range of aspect ratios $d/L$. Real 30-70B models sit in a narrow band anyway:

| Model | $d$ | $L$ | $d / L$ |
|---|---|---|---|
| Qwen3-32B / OLMo 2 32B | 5120 | 64 | 80 |
| Gemma 3 27B | 5376 | 62 | 87 |
| Llama 3.1 70B | 8192 | 80 | 102 |
| Llama 3.1 405B | 16384 | 126 | 130 |
| Granite 4.1 30B (2026) | 4096 | 64 | 64 |
| Ripple-65B Preview (2026) | 5120 | 80 | 64 |

So the choice is mostly decided by **systems** constraints, not loss:

- **Depth** adds sequential work: each layer is one more step of latency per token in decode and one more set of kernel launches. In pipeline parallelism (M13) you want $L$ divisible by the number of stages ($64 = 8 \times 8$ is convenient).
- **Width** makes each matmul bigger, which raises GPU utilization, and splits cleanly over tensor parallelism. Keep $d$, $d_{ff}$ and $n_h d_h$ multiples of 128 (tensor-core tiles) and divisible by your tensor-parallel degree.
- **Too thin** (small $d$, very deep) is fine at sub-billion scale (MobileLLM, 2024, found deep-and-thin better for models under 1B) but slow to train at 30B. **Too wide and shallow** loses some quality and wastes memory on huge activations.

Rule: at 30-40B, pick about 60-64 layers and $d \approx 5{,}000$-$6{,}000$. Two 2026 dense models went thinner ($d/L = 64$): Granite 4.1 30B and Ricursive's "thin-and-deep" [Ripple-65B](https://huggingface.co/ricursiveAI/Ripple-65B-Preview).

### Head dimension and number of heads

$d_h = 128$ is the near-universal choice for dense 30-70B models. It is the sweet spot for FlashAttention kernels on current GPUs, and RoPE needs enough dimensions to cover both high- and low-frequency rotations (M08). Exceptions show the range: gpt-oss uses $d_h = 64$; Qwen3-Next and the 2026 Gemma 4 31B use 256 (Gemma 4's global layers use 512).

Note that $n_h \cdot d_h$ need not equal $d$. Qwen3-32B has $n_h d_h = 64 \cdot 128 = 8192 > d = 5120$: its attention is wider than its residual stream. OLMo 2 32B has $40 \cdot 128 = 5120 = d$. Both have exactly the same parameters per layer (see the walkthrough): Qwen moved parameters from the MLP into attention.

More query heads cost FLOPs, especially at long context, since attention FLOPs scale with $n_h d_h$. Kimi K2's report quantifies it: at 128k context, 128 heads instead of 64 means 83% more inference FLOPs, for only about 0.5-1.2% lower validation loss, so K2 used 64.

The number of **KV heads** is set by the KV-cache budget (M09); 8 is standard because it also matches a tensor-parallel degree of 8, so each GPU holds exactly one KV head.

### MLP ratio

The MLP holds most parameters. Ratios $d_{ff}/d$ in practice:

- Llama 3: 3.5 at 8B and 70B. It comes from $\tfrac{8}{3} d \times 1.3$, rounded up to a multiple of 1024 (8B) or 4096 (70B): $\tfrac{8}{3} \cdot 8192 \cdot 1.3 = 28{,}398 \to 28{,}672$.
- Gemma 3 27B: 4.0 (GeGLU).
- Qwen3-32B: 5.0. OLMo 2/3 32B: 5.4. Granite 4.1 30B: 8.0 (89% of its parameters in MLPs).

The trend since 2023 is toward wider MLPs, because GQA made attention cheap in parameters (about 13% of a block in OLMo 2 32B) and MLP parameters are the cheapest to run per unit of capacity (big dense matmuls, no sequence-length dependence). In MoE models the "ratio" question becomes expert size and count (M11).

### Vocabulary size

Bigger vocabularies compress text into fewer tokens (cheaper training and inference per byte, longer effective context) and cover more languages, but cost $Vd$ parameters per embedding matrix and more softmax compute. Tao et al. (2024, "Scaling Laws with Vocabulary") found that the compute-optimal vocabulary grows with model size and predicted that Llama2-70B "should have been at least 216K", seven times its 32K. Practice has moved accordingly: Llama 2 used 32K; Llama 3 128K; Qwen3 about 152K; Kimi K2 164K; gpt-oss 201K; Gemma 3 262K.

Two practical details:

- **Pad the embedding matrix** to a multiple of 64 or 128 for efficient matmuls and sharding. Qwen3's tokenizer has 151,669 entries but its embedding has 151,936 rows ($= 128 \times 1187$); gpt-oss's 201,088 $= 128 \times 1571$.
- **The tokenizer choice is semi-permanent.** Changing it after pretraining is expensive, so decide early (M05) and include code, math and your target languages in its training data.

### RoPE theta

The RoPE base $\theta$ sets the longest wavelength $2\pi\theta$ (in tokens) among the rotary frequencies (M08). A larger base means positions far apart still map to distinguishable rotations. Choices: Llama 3 and OLMo 2/3 use 500,000; Qwen3 uses 1,000,000 (raised from 10,000 during its long-context stage, using the ABF technique); DeepSeek-V3 keeps 10,000 and extends with YaRN; Gemma 3 uses 10,000 on local layers (they only see 1,024 tokens) and 1,000,000 on global layers. A safe default for a new model: train with $\theta = 500{,}000$ at 4k-8k context, then raise $\theta$ or apply YaRN during the long-context mid-training stage (M08, M14).

## Walkthrough: a ~32B dense config

### The config

Here is a concrete config for "your" 32B dense model, built from the safest choices in the tables above. It follows OLMo 2 32B's shape (a fully documented open model) with a 128k vocabulary.

| Field | Value | Why |
|---|---|---|
| layers $L$ | 64 | standard at this size; $64 = 8$ pipeline stages $\times\ 8$ |
| width $d$ | 5120 | $d/L = 80$, multiple of 128 |
| query heads $n_h$ | 40 | $n_h d_h = d$ |
| KV heads $n_{kv}$ | 8 | GQA; one KV head per GPU at TP = 8 |
| head dim $d_h$ | 128 | kernel sweet spot |
| MLP | SwiGLU, $d_{ff} = 27648$ | 5.4x, multiple of 128 and of 8 |
| vocab $V$ | 131,072 ($2^{17}$) | in the 128-152k range of Llama 3 / Qwen3 |
| embeddings | untied | standard above 8B |
| norm | pre-norm RMSNorm, $\epsilon = 10^{-6}$ | or OLMo 2's output norm |
| QK-norm | yes | attention-logit stability |
| biases | none | stability, simplicity |
| RoPE $\theta$ | 500,000 | raise / YaRN for long context later |
| z-loss | $10^{-4}$ or smaller | output-logit stability |
| attention pattern | full; optional 3:1 SWA (4096) | M09 |
| attention output gate | recommended (+1.68B, counted separately below) | 2026 default (gated attention) |

### Counting parameters

Use the general formula from M07, now adding QK-norm gains ($2 d_h$ per layer):

$$
N_{\text{block}} = \underbrace{d\, n_h d_h}_{W_Q} + \underbrace{2 d\, n_{kv} d_h}_{W_K, W_V} + \underbrace{n_h d_h\, d}_{W_O} + \underbrace{3 d\, d_{ff}}_{\text{SwiGLU}} + \underbrace{2d}_{\text{2 RMSNorms}} + \underbrace{2 d_h}_{\text{QK-norm}}
$$

- $W_Q$: $5120 \times 5120 = 26.21$M
- $W_K, W_V$: $2 \times 5120 \times 1024 = 10.49$M
- $W_O$: $5120 \times 5120 = 26.21$M; attention total $62.91$M
- SwiGLU: $3 \times 5120 \times 27648 = 424.67$M
- norms: $2 \times 5120 + 2 \times 128 = 10{,}496$ (negligible)
- **per block: 487.60M**; $\times\, 64 = 31.206$B non-embedding (plus the final norm, 5,120)
- embeddings: $131072 \times 5120 = 0.671$B, untied $\times 2$ = **1.342B**
- **total: 32.55B**

```python
def count_params(L, d, n_h, n_kv, d_h, d_ff, V, tied, qk_norm=True):
    attn = d * n_h * d_h + 2 * d * n_kv * d_h + n_h * d_h * d
    block = attn + 3 * d * d_ff + 2 * d + (2 * d_h if qk_norm else 0)
    return L * block + V * d * (1 if tied else 2) + d

mine = count_params(64, 5120, 40, 8, 128, 27648, 131_072, tied=False)
olmo2 = count_params(64, 5120, 40, 8, 128, 27648, 100_352, tied=False)
qwen3 = count_params(64, 5120, 64, 8, 128, 25600, 151_936, tied=False)
print(f"{mine/1e9:.2f}B  {olmo2/1e9:.2f}B  {qwen3/1e9:.2f}B")  # 32.55B  32.23B  32.76B
```

### Checking against real models

- **OLMo 2 32B** has the same shape with $V = 100{,}352$: the formula gives 32.23B.
- **Qwen3-32B** gives 32.76B, matching Qwen's published 32.8B total and 31.2B non-embedding.

Adding gated attention costs one more $5120 \times 5120$ matrix per block: $26.2$M $\times\, 64 = 1.68$B, for **34.23B** total. That is a 5% parameter (and per-token FLOPs) increase; to stay at 32.5B, trim $d_{ff}$ to about 25,984 (a multiple of 128).

A neat fact falls out: OLMo 2 32B and Qwen3-32B have **identical** per-block parameter counts (487.60M). Qwen spends $94.4$M per block on attention (64 query heads) and $393.2$M on its MLP; OLMo spends $62.9$M and $424.7$M. Same budget, different split. Where the parameters go in our config:

| Part | Params | Share |
|---|---|---|
| MLPs | 27.18B | 83.5% |
| Attention | 4.03B | 12.4% |
| Embedding + LM head | 1.34B | 4.1% |

### FLOPs and memory for this config

- **Training FLOPs per token**: $6N \approx 6 \times 32.55 \times 10^9 = 1.95 \times 10^{11}$ (M07). The attention-score term adds about $2 L s\, n_h d_h$ forward FLOPs per token for causal attention at sequence length $s$ (Kaplan's $2 n_{\text{layer}} n_{\text{ctx}} d_{\text{attn}}$); at $s = 8192$ that is $2 \cdot 64 \cdot 8192 \cdot 5120 = 5.4 \times 10^9$, about 8% of $2N$. At 32k context it is about 33%.
- **Training budget example**: 15T tokens $\times\ 6N = 2.9 \times 10^{24}$ FLOPs. At 37% MFU of an H100's 989 TFLOP/s BF16 peak, that is about 2.2M useful GPU-hours, or 2.8M paid at a planned goodput of 0.80 (M22). Token budgets and the Chinchilla trade-off are M12; parallelism is M13.
- **Weights**: $32.55\text{B} \times 2$ bytes = 65.1 GB in BF16. Training with AdamW in mixed precision needs about 16 bytes per parameter (BF16 weights and gradients, FP32 master weights and two FP32 moments): 521 GB before activations, so sharding across GPUs is mandatory (M13).
- **KV cache** (M09): $2 \cdot 64 \cdot 8 \cdot 128 \cdot 2 = 256$ KiB per token, 8 GiB at 32,768 tokens. With 3:1 sliding window (4096) it would be $16$ global layers $\to$ 2 GiB plus 0.75 GiB of local cache (48 layers × 4,096 tokens × 4 KiB).

## Stability-motivated choices

At 30B+ scale a loss spike can cost days of compute (rewind, skip bad data, lower the learning rate; [M22](M22-running-the-cluster.md) has the full decision tree). Most of the 2023-2025 architecture changes exist to prevent two specific failure modes, both reproduced at small scale by Wortsman et al. (2023, "Small-scale proxies for large-scale Transformer training instabilities") using high learning rates.

### Attention-logit growth and QK-norm

**Failure.** The attention logit $q^\top k / \sqrt{d_h}$ grows during training because the norms of $W_Q$ and $W_K$ grow. When logits reach the hundreds, softmax becomes nearly one-hot, its gradient vanishes for all but one entry, and training diverges. Dehghani et al. (2023) hit this when scaling ViT-22B.

**Fix: QK-norm.** Normalizing $q$ and $k$ bounds the logit by $\sqrt{d_h}\,\max_i \lvert g_{q,i} \rvert \max_j \lvert g_{k,j} \rvert$ for per-head QK-norm (set by the learned gains; RoPE is a rotation, so it does not change the bound) instead of by the unbounded weight norms. Wortsman et al. showed that with QK-norm the final loss becomes much less sensitive to the learning rate. Cost: two small RMSNorms per layer.

**MLA complication and QK-Clip.** With MLA the per-head keys are never materialized at inference (they are absorbed into the query, M09), so standard QK-norm does not fit. Kimi K2 instead used **QK-Clip** inside its MuonClip optimizer: after each optimizer step, for any head whose maximum attention logit exceeded $\tau = 100$, rescale that head's $W_Q$ and $W_K$ so the logit comes back to $\tau$. The forward pass is unchanged. K2 reports the cap was active early, max logits then decayed below it after about 30% of training, and pretraining on 15.5T tokens had zero loss spikes. DeepSeek-V4 (2026, also Muon) needs no QK-Clip: it applies RMSNorm to each query head and to the shared KV entry right before attention, which is QK-norm placed where MLA-style compression allows it.

### Output-logit divergence and z-loss

**Failure.** The output softmax $p_i = e^{z_i}/Z$ with $Z = \sum_j e^{z_j}$ is invariant to adding a constant to all logits $z$. Nothing pins the absolute level, so the logits can drift to large magnitudes, where bf16 rounding and softmax saturation cause instability.

**Fix: z-loss.** PaLM (2022) added an auxiliary loss

$$
\mathcal{L}_z = \lambda_z \log^2 Z, \qquad \lambda_z = 10^{-4},
$$

which pushes $\log Z$ toward 0 (so the logits act like log-probabilities) without changing the predicted distribution. The gradient is $2\lambda_z \log Z \cdot \partial \log Z/\partial z_i = 2 \lambda_z \log Z \cdot p_i$: a gentle pull of all logits down when $\log Z > 0$.

```python
import torch
import torch.nn.functional as F

def lm_loss_with_z(logits: torch.Tensor, targets: torch.Tensor, z_coef: float = 1e-4):
    """Cross-entropy plus PaLM-style z-loss. logits: (N, V), targets: (N,)."""
    logits = logits.float()
    log_z = torch.logsumexp(logits, dim=-1)                 # log Z per token
    ce = (log_z - logits.gather(-1, targets[:, None]).squeeze(-1)).mean()
    return ce + z_coef * (log_z ** 2).mean()

logits = torch.randn(4, 10) + 30.0          # logits drifted up by 30
t = torch.tensor([1, 2, 3, 4])
print(F.cross_entropy(logits, t).item())    # same CE as without the +30 shift
print(lm_loss_with_z(logits, t).item())     # z-loss adds roughly 1e-4 * 33^2 = 0.1
```

OLMo 2 uses z-loss (its paper gives $10^{-4}$ in the text and $10^{-5}$ in Table 1; the released training configs use $10^{-5}$; treat the exact value as a tunable), and Wortsman et al. found it fixed output-logit divergence at high learning rates.

### Logit soft-capping

Instead of penalizing large logits, **soft-capping** squashes them smoothly into $(-c, c)$:

$$
z \leftarrow c \tanh(z / c).
$$

For $|z| \ll c$ this is nearly the identity; for large $|z|$ it saturates at $\pm c$. Gemma 2 (2024) used $c = 50$ on attention logits and $c = 30$ on the final output logits. The drawback for attention is that the cap must be inside the fused attention kernel, so it needs a modified kernel. Gemma 3 (2025) replaced soft-capping with QK-norm, which bounds attention logits with standard kernels (its config sets both caps to `null`). Final-logit soft-capping is cheap (one elementwise op before the loss), and Gemma 4 brought it back: the 2026 Gemma 4 31B config sets `final_logit_softcapping: 30.0`.

### SwiGLU clamping

The product $\operatorname{SiLU}(W_{\text{gate}}x) \odot W_{\text{up}}x$ is unbounded, and rare huge MLP activations are another source of spikes (and of trouble for FP8/FP4). gpt-oss clamps it (config `swiglu_limit: 7.0`); DeepSeek-V4 clamps the linear part to $[-10, 10]$ and caps the gate at 10 for the whole run. One elementwise op, no kernel change.

### Sandwich norm and OLMo 2's output norm

Pre-norm leaves one weakness: the output of each sub-layer is added to the residual stream un-normalized, so a single block whose output grows can make the stream grow with depth. Two fixes:

- **Sandwich norm** (pre + post): $x' = x + \operatorname{Norm}_{\text{post}}\big(F(\operatorname{Norm}_{\text{pre}}(x))\big)$. Introduced for stability in CogView (2021); used by Gemma 2 and Gemma 3.
- **Output norm** (OLMo 2's "reordered norm"): drop the input norm and normalize only the output, $x' = x + \operatorname{Norm}(F(x))$. OLMo 2 reports that this, combined with QK-norm, reduced gradient-norm growth and spikes; OLMo 3 kept it.

Both keep the residual path itself clean. The OLMo 2 paper lists the full set of its stability changes, a good checklist: output norm, QK-norm, z-loss, no weight decay on embeddings, initialization of every parameter from $\mathcal{N}(0, 0.02^2)$ instead of depth-scaled init, a lower AdamW $\epsilon$ ($10^{-8}$ instead of $10^{-5}$), and filtering long repeated n-grams out of the data.

## Picking an architecture for your 30-40B model

**Start from a proven config, then change only what your goals require.** The architecture is published, so it is the cheapest part to get right; put your effort into data and the training recipe.

Decision steps:

1. **Dense or MoE?** A dense 32B is simpler to train, fine-tune and serve on a single 8-GPU node; a ~30B-A3B MoE gives more knowledge per active FLOP but needs expert parallelism and load balancing. M11 covers this choice; the rest of this list assumes dense.
2. **Block:** pre-norm (or output-norm) RMSNorm, SwiGLU, RoPE, GQA with 8 KV heads, no biases, QK-norm, z-loss, plus gated attention. Leave widened residuals and N-gram tables for a second model.
3. **Shape:** 64 layers, $d = 5120$, $d_h = 128$, $d_{ff} \approx 5d$: the Qwen3-32B / OLMo 2 32B shape. Pick $n_h = 40$ (OLMo) or 64 (Qwen) depending on whether you want more attention capacity or more MLP.
4. **Vocabulary:** 128k-160k entries, trained on your actual data mix (code, math, target languages), padded to a multiple of 128. Untied.
5. **Long context:** RoPE $\theta = 500{,}000$ for pretraining at 4k-8k, extended later (M08). If long-context serving cost matters, 3:1 local:global with a 2,048-4,096 window (Olmo 3, Muse Glimmer) from the start is the common choice at this size.
6. **Efficient attention:** stay with full GQA unless you have a specific long-context serving target; MLA, sparse attention and linear hybrids are in M09. **Never decide the attention layout on perplexity alone.** In 2026 Mistral Large 4 and MiniMax-M2 both found KV-saving layouts (short windows, cross-layer KV sharing) that matched full attention on perplexity (Mistral) or MMLU (MiniMax) but lost on long-context agentic tasks after SFT (M09). Compare layouts on post-SFT agentic and 128k retrieval evals; the 2026 results above show the outcome depends on window size, sinks and positions.
7. **Validate before you commit.** Train the exact architecture at ~1B parameters on ~20-100B tokens, with your real data and optimizer, at a slightly too-high learning rate. If the loss is smooth there, QK-norm and z-loss are doing their job. Watch the max attention logit, output $\log Z$ and gradient norm from step 1 of the real run.

What not to do: invent a new block, change three things at once, or pick a shape that does not divide evenly across your parallelism layout.

## How frontier labs do it

- **Meta Llama 3 (2024):** the conservative baseline: pre-norm, SwiGLU 3.5x, RoPE 500k, GQA-8, no biases, no QK-norm, untied 128K vocabulary, 8B to 405B.
- **Alibaba Qwen3 (2025):** Llama-like plus QK-norm, no QKV bias, attention wider than $d$ at 32B, MLP 5x, 36T tokens.
- **DeepSeek-V3 (Dec 2024):** MLA, MoE, multi-token prediction, FP8 training; no QK-norm, RMSNorm on the compressed latents.
- **Google Gemma 3 (Mar 2025) and Gemma 4 (2026):** sandwich RMSNorm, QK-norm instead of attention soft-capping, 5:1 local:global with a 1,024 window, tied 262k vocabulary; Gemma 4 31B adds $K = V$ global layers with partial RoPE and a final-logit soft-cap of 30.
- **OpenAI gpt-oss (Aug 2025):** MoE, GQA-8 with $d_h = 64$, alternating 128-token banded and dense layers, learned softmax sinks, biases, MoE weights in MXFP4.
- **Moonshot Kimi K2 (Jul 2025):** DeepSeek-V3-like MoE, 64 heads instead of 128 to cut long-context cost, MuonClip with QK-Clip, zero loss spikes over 15.5T tokens.
- **Ai2 OLMo 2 (2025) and OLMo 3 (Nov 2025):** the most transparent stability story: output norm + QK-norm + z-loss + no embedding weight decay; OLMo 3 adds 3:1 sliding-window attention and YaRN to 65K context.
- **DeepSeek-V4 (Apr 2026, [report](https://arxiv.org/abs/2606.19348)):** mHC residual streams ($n = 4$), Muon for most matrices (AdamW for embeddings, head, norms and mHC gates), RMSNorm on queries and KV entries instead of QK-Clip, SwiGLU clamping, compressed attention (M09).
- **Qwen3.5 (Feb 2026) to Qwen4 (Dec 2026):** 3:1 Gated DeltaNet hybrids with gated attention and partial RoPE; Qwen4 adds sparse attention (QSA), a gated residual and N-gram embeddings ([repo](https://github.com/QwenLM/Qwen4)).
- **Meta Muse Glimmer 30B (Aug 2026; [report](https://arxiv.org/abs/2610.24628) Oct 2026):** dense, GQA 32:2, 3:1 local:global, RoPE on local layers only, gated attention; pretrained by logit distillation from the larger Muse Spark (KL on the top 256 teacher logits for 95% of training, then plain cross-entropy). The open [Muse Spark Open](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B) MoE (Oct 2026, 816B-A42B) also uses gated attention and QK-norm.
- **Mistral Large 4 (Oct 2026):** its report documents an "agentic penalty": a 16x KV-cache cut that was free on perplexity hurt agentic SFT results and was largely undone by model surgery back to (almost) full attention (it kept YOCO KV reuse).
- **Xiaomi MiMo-V2-Flash (Jan 2026, [report](https://arxiv.org/abs/2601.02780)):** 309B-A15B MoE, 5:1 SWA:global with a 128-token window and learned per-head sinks; source of the ablation above.
- **Reflection Beam (Nov 2026, [report](https://arxiv.org/abs/2611.26358)):** 501B-A23B MoE, the most detailed 2026 block: 5:1 local:global with a 512 window, RoPE local / NoPE global, QK-norm (the learnable gains were kept because removing them "degrades long-context extrapolation"), an elementwise attention gate (bias initialized to -2.5), adopted because of activation outliers after the output projection, SandwichNorm with output gains initialized to $1/\sqrt{L}$, final-logit soft cap 30.
- **Amazon Ergo (Dec 2026, [card](https://huggingface.co/Amazon-FMR/Ergo), [LMSYS post](https://lmsys.org/blog/2026-12-01-amazon-ergo)):** 1.1T-A55B agentic MoE, QK-norm, 48 SWA-512 layers and 16 NoPE global layers, 1M context; no report.

## Common mistakes and misconceptions

- "Architecture is where the quality comes from" → At 30-40B, well-chosen standard architectures differ by small amounts; data, token count and training recipe dominate. Copy a proven block.
- "SwiGLU with $d_{ff} = 4d$ has the same parameters as the classic MLP" → SwiGLU has three matrices, so $3 \cdot 4d^2 = 12d^2$ versus $8d^2$; the parameter-matched width is $\tfrac{8}{3}d$.
- "QK-norm and z-loss change what the model can represent" → QK-norm bounds logit magnitudes through learned gains, and z-loss only fixes the free additive constant of the output logits; both target optimization stability, not capacity.
- "$n_h \cdot d_h$ must equal $d$" → Attention width is a free hyperparameter: Qwen3-32B uses $64 \cdot 128 = 8192$ with $d = 5120$.
- "Deeper is always better" → Within a wide range, loss barely depends on the depth/width ratio at fixed parameters; depth costs decode latency and must fit your pipeline stages.
- "A bigger vocabulary is free" → It costs $Vd$ parameters per matrix (1.3B for $V = 131{,}072$, $d = 5120$, untied) and softmax compute, and it is semi-permanent; but too small a vocabulary wastes tokens. Pick 128-160k for a 32B multilingual/code model.
- "If the proxy's perplexity is unchanged, the cheaper attention layout is free" → Mistral Large 4 and MiniMax-M2 saw KV-saving layouts match on perplexity or MMLU but lose on long-context agentic tasks after SFT; evaluate there.
- "Parameter count $\approx 12Ld^2$" → That GPT-2 shortcut gives 20.1B for the 32B shapes here; use the full formula with GQA, SwiGLU and untied embeddings.

## Lab

**L04 · Train a Tiny Modern GPT** (`labs/l04_tiny_gpt/`). The lab is shared with M07 and M12. From this lesson it uses the modern block: RMSNorm, pre-norm residuals, SwiGLU with its hidden size, RoPE and GQA. You also count the parameters from the config alone, and the test compares your count with the real model.

```bash
uv run pytest tests/labs/test_l04_tiny_gpt.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l04_tiny_gpt.py   # your attempt
```


## Read more

- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) — Table 3 and Section 3.2 are a clean reference for a conservative dense recipe at 8B-405B.
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) — Section 2: QK-norm, removed QKV bias, the dense and MoE configuration tables.
- [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656) and [Olmo 3](https://arxiv.org/abs/2512.13961) — the most detailed public account of stability-motivated changes (output norm, QK-norm, z-loss, init), then a fully open 32B with sliding windows.
- [Gemma 4](https://arxiv.org/abs/2607.02770), [Gemma 3](https://arxiv.org/abs/2503.19786) and [Gemma 2](https://arxiv.org/abs/2408.00118) technical reports — local/global attention, sandwich norms, soft-capping and its replacement by QK-norm, $K = V$ global layers.
- [Muse Glimmer 30B](https://arxiv.org/abs/2610.24628) — the most complete 2026 report on a dense 30B: architecture, distillation pretraining, mid-training and serving.
- [Beam Model Technical Report](https://arxiv.org/abs/2611.26358) and [MiMo-V2-Flash](https://arxiv.org/abs/2601.02780) — the late-2026 block in full detail, and the 32B window-size and sink ablation.
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) and [Kimi K2](https://arxiv.org/abs/2507.20534) — MLA + MoE at frontier scale; K2's QK-Clip and its head-count analysis.
- [gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925) — short architecture section: banded attention, sinks, MXFP4.
- [Small-scale proxies for large-scale Transformer training instabilities](https://arxiv.org/abs/2309.14322) — reproduce attention-logit growth and output-logit divergence on a laptop-scale budget; the best paper to read before your first big run.
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) and [Gated Attention for LLMs](https://arxiv.org/abs/2505.06708) — the gates behind SwiGLU and behind 2026 attention layers.
- [Scaling Laws with Vocabulary](https://arxiv.org/abs/2407.13623) — why larger models should use larger vocabularies.
- [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) — Raschka's continuously updated article with diagrams of each model in this lesson.

## Key terms

- **RMSNorm** — normalization by root-mean-square with a learned gain; no mean subtraction, no bias.
- **Pre-norm** — normalizing each sub-layer's input, $x + F(\operatorname{Norm}(x))$.
- **Sandwich norm** — normalizing both the input and the output of each sub-layer (Gemma 2/3/4).
- **Output norm (reordered norm)** — normalizing only the sub-layer output before adding it to the residual (OLMo 2/3).
- **SwiGLU** — gated MLP $W_{\text{down}}(\operatorname{SiLU}(W_{\text{gate}}x) \odot W_{\text{up}}x)$; GeGLU uses GELU instead of SiLU.
- **MLP ratio** — $d_{ff}/d$; 3.5-8 in current 30-70B dense models.
- **QK-norm** — RMSNorm on per-head queries and keys before the dot product, bounding attention logits.
- **QK-Clip** — Kimi K2's alternative for MLA: rescale $W_Q, W_K$ of heads whose max logit exceeds a threshold.
- **z-loss** — auxiliary loss $\lambda_z \log^2 Z$ that keeps the output softmax normalizer near 1.
- **Logit soft-capping** — $z \leftarrow c\tanh(z/c)$, smoothly bounding logits to $(-c, c)$.
- **Tied embeddings** — using the input embedding matrix as the output projection.
- **Aspect ratio** — $d/L$, width over depth; about 64-130 in current large models.
- **NoPE layer** — an attention layer with no positional encoding; 2026 designs use it for global layers next to RoPE local layers.
- **Attention sink (learned)** — a per-head bias added to the softmax denominator so a head can put weight on "nothing" (gpt-oss, MiMo-V2-Flash).
- **RoPE base ($\theta$)** — sets the slowest rotary frequency; larger values support longer contexts.
- **Attention width** — $n_h d_h$, which can differ from the residual width $d$.
- **Gated attention** — attention output multiplied elementwise by a learned sigmoid gate $\sigma(x W_g)$ before the output projection.
- **mHC (widened residual stream)** — $n$ parallel residual streams mixed by a doubly stochastic matrix (DeepSeek-V4: $n = 4$).
- **SwiGLU clamping** — clipping the gate and linear parts of SwiGLU to a fixed range to stop activation outliers.
