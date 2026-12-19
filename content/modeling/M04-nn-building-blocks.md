# M04 · Neural Network Building Blocks

> A 32B transformer is built from only six kinds of parts (linear layers, a gated activation, RMSNorm, residual adds, an embedding table and an output head), and most of its parameters, FLOPs and stability problems come from how you size and arrange those parts.

## Learning goals

- You can write a linear layer and an MLP block with exact shapes, and explain what the universal approximation theorem does and does not promise.
- You can compare ReLU, GELU and SiLU, write a SwiGLU or GeGLU MLP, and size its hidden width to match a classic 4× MLP.
- You can explain BatchNorm, LayerNorm and RMSNorm, and say why LLMs use RMSNorm.
- You can describe the residual stream view of a transformer and what it implies for norms and initialization.
- You can explain how the 2026 widened residuals (mHC, Gated Residual, Attention Residuals) change $x + F(x)$, and why mHC makes its mixing matrix doubly stochastic.
- You can explain embeddings, the output head, and weight tying, and count their parameters for a real model.
- You can explain what dropout does and why modern LLM pretraining usually sets it to zero.

## Watch first

- **Core:** [Stanford CS336 Lang. Modeling from Scratch | Spring 2025 | Lec. 3: Architectures, Hyperparameters](https://www.youtube.com/watch?v=ptFiH_bHnJw) — Tatsunori Hashimoto, Stanford Online, ~1 h 27 min. A survey of what real LLMs chose for norms, activations, gating, MLP ratio and embeddings, with the evidence behind each choice. (Embedding is disabled for this video, so the link checker reports a WARN; the link works in a browser.)
- [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY) — Andrej Karpathy, ~1 h 56 min. Watch the second half: the feed-forward block, residual connections, LayerNorm (and the switch to pre-norm), and dropout are added one at a time, each with its effect on the loss.
- [How might LLMs store facts | Deep Learning Chapter 7](https://www.youtube.com/watch?v=9-Jl0dxWQs8) — 3Blue1Brown, ~22 min. The MLP block as up-projection, nonlinearity and down-projection, explained geometrically; good intuition for what the 2/3 of parameters that sit in MLPs are doing.
- [LLaMA explained: KV-Cache, Rotary Positional Embedding, RMS Norm, Grouped Query Attention, SwiGLU](https://www.youtube.com/watch?v=Mn_9W1nCFLo) — Umar Jamil, ~1 h 10 min. Watch the RMSNorm and SwiGLU parts; the rest belongs to M06-M09.

## Linear layers and MLPs

### The linear layer

A **linear layer** (affine layer) maps $x \in \mathbb{R}^{d_\text{in}}$ to

$$y = W x + b, \qquad W \in \mathbb{R}^{d_\text{out} \times d_\text{in}},\; b \in \mathbb{R}^{d_\text{out}}.$$

On a batch of tokens $X \in \mathbb{R}^{T \times d_\text{in}}$ (all tokens of all sequences flattened into $T$ rows), PyTorch computes $Y = X W^\top + b$. Facts you will use all the time:

- **Parameters:** $d_\text{in} d_\text{out}$ (+ $d_\text{out}$ with bias).
- **FLOPs:** $2\,T\,d_\text{in} d_\text{out}$ forward (one multiply and one add per weight per token), and twice that backward (M03).
- **No biases in LLMs.** Llama, Qwen3 (which removed the QKV bias of Qwen2), OLMo 2 and Nemotron-4 use linear layers with no bias. Biases add few parameters and give no clear quality gain at scale; PaLM (2022) dropped them from all dense layers and norms and reported that this "result[s] in increased training stability for large models". When this guide writes $xW$ for an LLM layer, assume no bias.

Two linear layers in a row are still one linear layer: $W_2(W_1 x) = (W_2 W_1) x$. Depth buys nothing without a nonlinearity between the layers.

### Universal approximation intuition

A **multilayer perceptron (MLP)** puts an elementwise nonlinearity $\phi$ between linear layers:

$$\mathrm{MLP}(x) = W_2\, \phi(W_1 x + b_1) + b_2.$$

The **universal approximation theorem** (Cybenko, 1989 for sigmoids; Hornik, 1991 for bounded non-constant $\phi$; Leshno et al., 1993 for the general non-polynomial form) says: for a non-polynomial $\phi$ (sigmoid, ReLU, GELU, ...) and any continuous function $f$ on a bounded region, a one-hidden-layer MLP with *enough* hidden units can approximate $f$ to any accuracy.

The ReLU intuition: $\mathrm{ReLU}(x - a)$ is a "hinge" that turns on at $x = a$. A weighted sum of hinges is a piecewise-linear function with a kink at each $a$. With enough kinks you can trace any continuous curve. In more dimensions each hidden unit adds a hinge along a hyperplane, and their sum can build bumps anywhere.

```python
import torch

x = torch.linspace(-3, 3, 400)
target = torch.sin(2 * x)
for n in (13, 25, 50):                                  # number of hidden ReLU units
    knots = torch.linspace(-3, 3, n)
    H = torch.cat([torch.ones(400, 1), torch.relu(x[:, None] - knots)], dim=1)
    w = torch.linalg.lstsq(H, target[:, None]).solution  # fit the output layer only
    print(n, (H @ w).squeeze().sub(target).abs().max().item())
# max error: 13 units ~0.078, 25 units ~0.020, 50 units ~0.004
```

What the theorem does **not** say: how many units you need (it can be exponential in the input dimension), whether gradient descent will find the weights, or whether the result generalizes. Theory also shows that for some compositional functions, depth gives exponentially more efficient representations than width.

### The transformer MLP block

In a transformer, the MLP (also "feed-forward network", FFN) is applied to each token independently:

$$\mathrm{FFN}(x) = W_\text{down}\, \phi(W_\text{up}\, x), \qquad W_\text{up} \in \mathbb{R}^{f \times d},\; W_\text{down} \in \mathbb{R}^{d \times f}.$$

Here $d$ is the model width (hidden size, residual stream dimension) and $f$ the intermediate width. The 2017 Transformer and GPT-2/3 used $f = 4d$, giving $8d^2$ parameters per layer, twice the $4d^2$ of attention's four $d \times d$ projections. That is why about two-thirds of a dense transformer's parameters sit in MLPs (M07 does the full $12 L d^2$ count). Interpretability work views the MLP as a key-value memory: rows of $W_\text{up}$ detect patterns ("keys"), and columns of $W_\text{down}$ write associated directions back ("values").

## Activation functions

Every activation below is applied elementwise. What matters for LLMs: smooth gradients, no dead units, cheap to compute, and good empirical loss.

### ReLU

$$\mathrm{ReLU}(z) = \max(0, z), \qquad \mathrm{ReLU}'(z) = \mathbb{1}[z > 0].$$

Cheap, non-saturating for $z > 0$ (so no vanishing gradient through it, M03), and sparse. Its weakness: a unit whose input is negative for every example gets zero gradient forever (a **dead ReLU**). A variant, **squared ReLU** $\mathrm{ReLU}(z)^2$ (So et al., 2021, "Primer"), is used by NVIDIA's Nemotron-4 15B. Some 2026 MoEs use it in their experts as a *non-gated* MLP, $\mathrm{ReLU}(x W_\text{up})^2\, W_\text{down}$ (NVIDIA Nemotron 3 Ultra and 3.5 Lightning, Amazon Ergo; see "How frontier labs do it"). With two matrices instead of three, an expert of width $f$ has $2df$ parameters instead of a SwiGLU expert's $3df$ (next sections). The square still grows like $z^2$, as a gated product does, and every negative input gives an exact 0.

### GELU

The **Gaussian Error Linear Unit** (Hendrycks and Gimpel, 2016) weights the input by the probability that a standard normal is below it:

$$\mathrm{GELU}(z) = z\, \Phi(z) \approx \tfrac12 z \left(1 + \tanh\!\left[\sqrt{2/\pi}\,(z + 0.044715 z^3)\right]\right),$$

where $\Phi$ is the standard normal CDF. It is a smooth ReLU: near $z = 0$ it is curved, for large $z$ it tends to $z$, for very negative $z$ it tends to 0, and it dips slightly below zero (minimum ≈ −0.17 at $z \approx -0.75$). The smoothness gives nonzero gradients for slightly negative inputs, so units rarely die. BERT, GPT-2 and GPT-3 used GELU.

### SiLU / Swish

$$\mathrm{SiLU}(z) = z\, \sigma(z) = \frac{z}{1 + e^{-z}}, \qquad \mathrm{Swish}_\beta(z) = z\,\sigma(\beta z).$$

SiLU (sigmoid linear unit; Elfwing et al., 2017) is Swish with $\beta = 1$ (Ramachandran et al., 2017 found Swish by automated search). It has the same shape as GELU: smooth, non-monotonic, minimum ≈ −0.28 at $z \approx -1.28$. In fact $z\,\sigma(1.702 z)$ is a classic approximation of GELU, so GELU and SiLU differ only in how sharp the bend is. The derivative is $\sigma(z)\,(1 + z(1 - \sigma(z)))$.

### Gated linear units: GLU, SwiGLU, GeGLU

A **gated linear unit** (Dauphin et al., 2016) computes two linear projections of the same input and multiplies them elementwise, one passed through a gate function:

$$\mathrm{GLU}(x) = \sigma(x W) \odot (x V).$$

Shazeer (2020, "GLU Variants Improve Transformer") replaced $\sigma$ with other functions and used the result as the transformer MLP:

$$\mathrm{FFN}_\text{SwiGLU}(x) = \big(\mathrm{SiLU}(x W_\text{gate}) \odot x W_\text{up}\big) W_\text{down},$$

$$\mathrm{FFN}_\text{GeGLU}(x) = \big(\mathrm{GELU}(x W_\text{gate}) \odot x W_\text{up}\big) W_\text{down}.$$

With $x \in \mathbb{R}^{1 \times d}$ (row vector), $W_\text{gate}, W_\text{up} \in \mathbb{R}^{d \times f}$ and $W_\text{down} \in \mathbb{R}^{f \times d}$. In Shazeer's experiments GeGLU and SwiGLU gave the best perplexity among all variants. His paper's explanation is famously absent: "We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence."

Intuition for why gating helps: the output is a *product* of two learned linear functions of $x$, so each hidden unit computes a quadratic-like interaction. One branch decides *how much* (the gate), the other decides *what* (the value). The gate is input-dependent, so the effective weights change with the token.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, d: int, f: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d, f, bias=False)
        self.up = nn.Linear(d, f, bias=False)
        self.down = nn.Linear(f, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))

mlp = SwiGLU(d=5120, f=25600)                      # Qwen3-32B shapes
print(sum(p.numel() for p in mlp.parameters()))    # 393,216,000
```

Real implementations often fuse `gate` and `up` into one matmul of width $2f$ and split the result.

**Clamping the gated MLP.** Because the gated output is a product, it grows like the square of the input scale. A rare large input becomes a very large outlier, which hurts bf16 and FP8 numerics and can start a loss spike. Several recent models clamp the branches. gpt-oss (2025) clamps the gate input from above at 7 and the linear branch to $[-7, 7]$. DeepSeek-V4 (April 2026) clamps the linear branch to $[-10, 10]$ and caps the gate at 10 in both V4 models; the report says this "effectively eliminates outliers" with no quality loss, and says the underlying principles are still not well understood. Numeric example: with gate pre-activation 14 and linear value $-25$, the unclamped unit outputs $\mathrm{SiLU}(14) \times (-25) \approx -350$. With V4's clamp it outputs $\mathrm{SiLU}(10) \times (-10) \approx -100$, and no unit can ever exceed $10 \times 10 = 100$ in size. LG's K-EXAONE 2.0 (August 2026) clamps the experts of its last 16 MoE layers at gpt-oss's bounds after a few deep experts' activations grew far beyond their peers. Its report names the cause: weight decay keeps weight norms small, but once an expert's gate and up projections align, both branches are large on the same inputs and their product is very large. The clamp caps a unit at $\mathrm{SiLU}(7) \times 7 \approx 49$.

**Gates beyond the MLP.** The same multiplicative-gate idea moved into attention. Gated attention (Qwen team, May 2025; one of the NeurIPS 2025 best papers) multiplies each head's attention output elementwise by $\sigma(x W_g)$ before the output projection. This adds a nonlinearity and removes the "attention sink" (heads that dump attention on the first token). Qwen3-Next (September 2025) and Qwen3.5 (February 2026) use it. M09 covers it in detail.

### Matching parameter count: the 8/3 rule

A gated MLP has **three** matrices instead of two. To compare it fairly with a $4d$ ReLU/GELU MLP, match parameters:

$$3 d f = 2 d (4d) \;\Rightarrow\; f = \tfrac{8}{3} d \approx 2.67\,d.$$

Shazeer cut $d_\text{ff}$ from 3072 to 2048 (by 2/3) for exactly this reason, and Llama (2023) uses "$\tfrac23 4d$". For $d = 4096$ that is 10,923, which Llama 7B and OLMo 2 7B round to 11,008 (a multiple of 256, for efficient GPU tiles). Modern models often go wider than parameter-matched, because the MLP is where extra parameters are cheapest to use:

| Model | $d$ | $f$ | $f/d$ |
|---|---|---|---|
| Llama 3.1 70B | 8,192 | 28,672 | 3.5 |
| Qwen3-32B | 5,120 | 25,600 | 5.0 |
| OLMo 2 32B | 5,120 | 27,648 | 5.4 |
| Gemma 3 27B | 5,376 | 21,504 | 4.0 |

(Values from the published Hugging Face configs.)

**Worked example.** Qwen3-32B's SwiGLU MLP has $3 \times 5120 \times 25600 = 393.2$M parameters per layer, and $64 \times 393.2\text{M} = 25.2$B in total: 77% of the model's 32.8B parameters. Its forward pass costs $2 \times 393.2\text{M} \approx 0.79$ GFLOP per token per layer.

## Normalization: BatchNorm, LayerNorm, RMSNorm

Normalization layers rescale activations to a standard size so that the scale of a layer's input does not depend on everything before it. This keeps gradients well-behaved (M03) and makes training less sensitive to learning rate and init. They differ in **which axis** they compute statistics over.

### BatchNorm

**Batch normalization** (Ioffe and Szegedy, 2015) normalizes each feature $j$ over the batch:

$$\hat x_{ij} = \frac{x_{ij} - \mu_j}{\sqrt{\sigma_j^2 + \epsilon}}, \qquad \mu_j = \frac1B \sum_{i} x_{ij},\quad \sigma_j^2 = \frac1B \sum_i (x_{ij} - \mu_j)^2,$$

then applies a learned per-feature scale $\gamma_j$ and shift $\beta_j$. At inference it uses running averages of $\mu$ and $\sigma^2$ collected during training. It was crucial for CNNs. For language models it is a poor fit:

- The statistics couple examples in a batch: a token's output depends on other sequences, which breaks the causal, per-sequence model. With padding, which "batch" do you average over?
- Train and inference behave differently (batch statistics vs running averages), and autoregressive generation processes one token at a time, where batch statistics are meaningless.
- Per-GPU micro-batches in large-scale training are small (often one or a few sequences), so batch statistics are noisy, and syncing them across GPUs costs communication.

### LayerNorm

**Layer normalization** (Ba et al., 2016) normalizes each token's vector over its own $d$ features:

$$\mathrm{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta, \qquad \mu = \frac1d\sum_{k=1}^{d} x_k,\quad \sigma^2 = \frac1d \sum_{k=1}^{d} (x_k - \mu)^2,$$

with learned $\gamma, \beta \in \mathbb{R}^d$ and a small $\epsilon$ (for example $10^{-5}$) for numerical safety. No batch dependence, identical at training and inference, works for one token. The 2017 Transformer, BERT and GPT-2/3 used LayerNorm.

### RMSNorm

**Root mean square normalization** (Zhang and Sennrich, 2019) drops the mean subtraction and the bias:

$$\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\mathrm{RMS}(x)}, \qquad \mathrm{RMS}(x) = \sqrt{\frac1d \sum_{k=1}^{d} x_k^2 + \epsilon}.$$

It rescales each token's vector to RMS 1 (length $\sqrt d$), then applies a learned per-feature gain $\gamma$ (initialized to 1). It keeps LayerNorm's *re-scaling* invariance (multiply $x$ by any $c > 0$ and the output is unchanged) and drops *re-centering* invariance.

```python
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()                                    # statistics in fp32
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(x.dtype)

x = torch.randn(2, 5120, dtype=torch.bfloat16) * 7
print(RMSNorm(5120)(x).float().pow(2).mean(-1))            # ~1.0 per token
```

Computing the statistic in fp32 matters: a sum of 5120 squares in bf16 loses precision. Since PyTorch 2.4 there is also a built-in `torch.nn.RMSNorm`.

### Why LLMs use RMSNorm

1. **It works as well.** Zhang and Sennrich report quality comparable to LayerNorm, and most major open LLM families since Llama (2023), including Qwen, DeepSeek, Gemma and OLMo 2 and later, use it at scale. The re-centering that RMSNorm drops turns out not to matter in practice; one explanation is that the following linear layer can absorb a mean offset.
2. **It is cheaper.** One reduction (sum of squares) instead of two (mean, then variance). The paper reports a 7%-64% running-time reduction across models. Norms are memory-bandwidth-bound (they read and write the whole activation tensor while doing little math), so in a big model the win is a few percent of step time, plus simpler fused kernels.
3. **Fewer parameters to tune and decay.** No bias terms, which fits the "no biases anywhere" style of modern LLMs.

Gemma's code writes the gain as $(1 + \gamma)$ with $\gamma$ initialized to 0. The function is the same; only the parametrization changes. One effect: weight decay (if applied to the gain) pulls it toward 1 instead of toward 0.

### Where the norm goes

The 2017 Transformer used **post-norm**, $x_{\ell+1} = \mathrm{Norm}(x_\ell + F(x_\ell))$. Xiong et al. (2020) showed that **pre-norm**, $x_{\ell+1} = x_\ell + F(\mathrm{Norm}(x_\ell))$, has well-behaved gradients at init and trains without the long learning-rate warmup that post-norm needs. Pre-norm needs one extra **final norm** before the output head, because the residual stream itself is never normalized. Pre-norm with RMSNorm is the default in Llama 3, Qwen3, DeepSeek-V3 and gpt-oss. Some recent models also normalize sub-block *outputs*: OLMo 2 uses $x_\ell + \mathrm{RMSNorm}(F(x_\ell))$, and Gemma 3 uses both pre-norm and post-norm around each sub-block. Reflection's Beam (November 2026) uses this "SandwichNorm" on every sub-block and initializes the output-norm gains to $1/\sqrt{L}$ (about 0.14 for its $L = 52$ layers), so every block starts with a small write. M07 covers the block anatomy and M10 compares the variants across models.

## Residual connections and the residual stream

### The residual connection

A residual (skip) connection adds a block's input to its output: $x_{\ell+1} = x_\ell + F_\ell(x_\ell)$. M03 showed the gradient side: the identity term gives the loss gradient a direct path to every layer, which is what makes 60-120-layer stacks trainable. Here we look at the forward side.

### The residual stream view

Unroll a pre-norm transformer with $L$ layers. Let $x_0 = \mathrm{Embed}(\text{token})$. Each layer adds an attention output and an MLP output:

$$x_L = x_0 + \sum_{\ell=1}^{L} \Big[\mathrm{Attn}_\ell(\mathrm{Norm}(\cdot)) + \mathrm{MLP}_\ell(\mathrm{Norm}(\cdot))\Big], \qquad \text{logits} = \mathrm{Norm}(x_L)\, W_U^\top.$$

Elhage et al. (2021, "A Mathematical Framework for Transformer Circuits") call the running sum $x$ the **residual stream**. The view is:

- The residual stream is a shared **communication channel** of width $d$ (5,120 for a 32B model). Every sub-block **reads** from it through a linear projection (after a norm) and **writes** to it by adding a linear projection of its result. Nothing is ever overwritten; information is only added.
- Because reads and writes are linear, any layer can talk directly to any later layer, and the final output is a *sum* of contributions from every sub-block. This is what makes tools such as the "logit lens" (decode an intermediate $x_\ell$ with the output head) and direct logit attribution work.
- The stream is a **bandwidth bottleneck**: many features have to share $d$ dimensions, which they do by using nearly orthogonal directions (superposition).
- Attention moves information **between token positions**; MLPs transform information **within** a position. Both communicate only through the stream.

Practical consequences:

- **Norm growth.** In pre-norm models, every sub-block adds to the stream and nothing rescales it, so $\|x_\ell\|$ typically grows with depth. Each sub-block sees a normalized input, but late layers must write larger outputs to have the same relative effect. This is one motivation for output-side norms (OLMo 2, Gemma 3) and for the final norm before the head.
- **Init.** Since the stream is a sum of $2L$ writes, output projections get small or depth-scaled init so the sum starts at a sensible size (M03).
- **Near-identity start.** With small output projections, each block starts as an almost-identity map, and the network learns by adding small corrections.

**Depth-scaled residual (Beam, November 2026).** Beam rescales the stream so it grows much less with depth. After $n$ sub-layers (attention and MLP counted separately) the stream is $x_n = \frac{1}{\sqrt n}\sum_{t=1}^{n} h_t$, where $h_t$ is the output of sub-layer $t$. It is computed recurrently as $x_n = \sqrt{(n-1)/n}\; x_{n-1} + h_n/\sqrt{n}$. Every read goes through an RMSNorm, which ignores overall scale, so this rescaling changes no sub-layer's input (up to the norm's small $\epsilon$): the function is the same as plain pre-norm, and only the numbers stay in range. Example: if 104 writes (52 layers × 2 sub-layers) were independent with RMS 1, the plain sum would end at RMS $\sqrt{104} \approx 10.2$; the depth-scaled stream stays at RMS 1. Correlated writes grow faster, up to linearly, and the rescale keeps that growth to $\sqrt{n}$. Beam also keeps the whole residual stream in fp32. Note what this does *not* fix: each new write still gets the same share of the sum as before, so "dilution" (next section) needs learned weights, not a global rescale.

**Residual warm-up (GigaChat 4, November 2026).** Sber's GigaChat 4 (708B total, about 41B active, 64 layers) pushes the near-identity start further: each write is scaled by a coefficient that ramps up early in training, $x_{l+1} = x_l + \alpha_l(t)\,F_l(x_l)$ with $\alpha_l(t) = \alpha_0 + (1-\alpha_0)\min(t/T_l,\,1)$ and $T_l = T\,l/N$ for layer $l$ of $N$ at training step $t$ ("ProRes", Chen et al., 2026). The identity path is unchanged. With $\alpha_0 = 0.1$ and $T = 15{,}000$ steps, layer 1 reaches full scale after about 234 steps and layer 64 after 15,000, so shallow layers settle first. GigaChat 4 also zero-initializes the gain of the post-attention norm. In a 27B diagnostic run, this recipe (with $\alpha_0 = 0.05$) left the loss about the same (1.459, against 1.469 without it) but cut the largest MLP residual activation in layer 28 from 1,312 to 500.

### Beyond x + F(x): widened residual streams (2025-2026)

The plain residual has two limits. First, it is one channel of width $d$, so it is a bandwidth bottleneck. Second, every layer gets the same unweighted sum of all earlier writes. In pre-norm models this sum grows about linearly with depth, so each new layer's write counts for less and less ("pre-norm dilution"). Three designs shipped in 2026 frontier models fix this. All three keep the attention and MLP sub-blocks at width $d$ and change only how a sub-block reads from and writes to the residual state.

**Hyper-Connections and mHC.** Hyper-Connections (HC; Zhu et al., ByteDance, 2024) keep $n$ parallel copies of the stream, stacked as $X_\ell \in \mathbb{R}^{n \times d}$. One sub-block does:

$$X_{\ell+1} = H^\text{res}_\ell X_\ell + (H^\text{post}_\ell)^\top F_\ell\big(H^\text{pre}_\ell X_\ell\big),$$

where $H^\text{pre} \in \mathbb{R}^{1 \times n}$ mixes the $n$ streams into the one width-$d$ input (read), $H^\text{post} \in \mathbb{R}^{1 \times n}$ says how much of the output each stream gets (write), and $H^\text{res} \in \mathbb{R}^{n \times n}$ mixes the streams with each other. The $H$ are computed from the current input plus learned static terms. With $n = 1$ and every $H = 1$ this is the plain residual. The problem: the skip path through $L$ sub-blocks is now the product $H^\text{res}_L \cdots H^\text{res}_1$, not $I$. Like the Jacobian products in M03, an unconstrained product can grow or shrink exponentially, and HC was unstable at scale.

**mHC** (manifold-constrained HC; DeepSeek, December 2025) forces every $H^\text{res}$ to be **doubly stochastic**: all entries non-negative, every row and every column summing to 1. It gets there with 20 Sinkhorn-Knopp iterations (exponentiate the entries, then alternately divide each row by its sum and each column by its sum). It also makes $H^\text{pre} = \sigma(\cdot)$ and $H^\text{post} = 2\sigma(\cdot)$ non-negative. Why doubly stochastic:

- The product of doubly stochastic matrices is again doubly stochastic, however deep the network.
- Its largest singular value is exactly 1, so the skip path can mix streams but can never amplify or kill the signal.
- Each output stream is a weighted average of input streams, so the mean over streams is preserved.

Worked example with $n = 2$: $H = \begin{bmatrix}0.7 & 0.3\\0.3 & 0.7\end{bmatrix}$ has eigenvalue 1 for the direction $[1, 1]$ (the stream average) and 0.4 for $[1, -1]$ (the difference between streams). After 10 such mixes the average is unchanged and the difference is scaled by $0.4^{10} \approx 10^{-4}$. Nothing explodes.

```python
import torch

def sinkhorn(logits: torch.Tensor, iters: int = 20) -> torch.Tensor:
    m = logits.exp()
    for _ in range(iters):
        m = m / m.sum(-1, keepdim=True)   # rows sum to 1
        m = m / m.sum(-2, keepdim=True)   # columns sum to 1
    return m

torch.manual_seed(0)
skip = torch.linalg.multi_dot([sinkhorn(torch.randn(4, 4)) for _ in range(64)])
free = torch.linalg.multi_dot([torch.eye(4) + 0.3 * torch.randn(4, 4) for _ in range(64)])
print(torch.linalg.matrix_norm(skip, 2).item())   # 1.0: 64 doubly stochastic mixes
print(torch.linalg.matrix_norm(free, 2).item())   # unconstrained: about 2,000 with this seed
```

The cost is memory traffic: with $n = 4$ the residual state is 4× larger ($4 \times 5{,}120 \times 2$ bytes = 40 KB per token per layer in bf16 at $d = 5{,}120$, instead of 10 KB). mHC recomputes these intermediates in the backward pass (M03) and uses fused kernels. With that, DeepSeek reports 6.7% extra training time at $n = 4$. DeepSeek-V4 (April 2026) uses mHC with $n = 4$ and 20 Sinkhorn iterations in both V4-Pro and V4-Flash.

**Gated Residual (GR; Qwen, August 2026).** The Qwen3.8-Next design report keeps 4 branches $R_1, \dots, R_4$ but drops the mixing matrix. It also replaces the pre-norm. Read: normalize each branch with RMSNorm, compute an elementwise sigmoid gate $G_i$ from all branches through a low-rank bottleneck, and average, $x = \tfrac14 \sum_i G_i \odot \mathrm{RMSNorm}(R_i)$. Write: $R_i \leftarrow R_i + s_i\, F(x)$ with one scalar gate $s_i = 2\sigma(\cdot)$ per branch. In their ablation (25B-total, 3B-active MoE, 560B tokens) the final loss was 1.617 for pre-norm, 1.594 for dynamic mHC and 1.590 for GR. Qwen4-35B-A3B (December 2026) ships GR with 4 branches and bottleneck rank 256.

**Attention Residuals (AttnRes; Kimi, March 2026).** This design does not widen the stream. It replaces the fixed sum with softmax attention over depth. Layer $l$'s input is

$$h_l = \sum_{i=0}^{l-1} \alpha_{i \to l}\, v_i, \qquad \alpha_{i \to l} = \mathrm{softmax}_i\big(w_l^\top \mathrm{RMSNorm}(v_i)\big),$$

where $v_0$ is the embedding, $v_i$ ($i \ge 1$) is sub-block $i$'s output, and $w_l \in \mathbb{R}^d$ is one learned "pseudo-query" per layer. The plain residual is the special case where every weight is 1. Storing all $L$ outputs costs $O(Ld)$ memory per token, and under recomputation and pipeline parallelism those outputs must be kept and sent between GPUs. **Block AttnRes** therefore groups layers into $N$ blocks and attends over $N$ block summaries, which costs $O(Nd)$. Kimi reports that Block AttnRes matches a baseline trained with 1.25× more compute, with under 2% inference-latency overhead. Kimi K3 (July 2026, 2.8T total / 104B active) is built on it.

**Late 2026: is the mixing matrix needed, and what is it all worth?** SimpleHC (Zhang et al., November 2026) takes HC apart. Learned read and write gates with identity transitions ($H^\text{res} = I$, so streams never mix) match mHC on their own, the same conclusion Qwen's Gated Residual reached. SimpleHC keeps $n = 4$ streams, a $\sigma(\cdot)$ read gate and a $2\sigma(\cdot)$ write gate, and its kernels batch the reads and writes of the wide state over groups of 4 sub-layers. It costs 2.4% extra training time, against about 7.0% for mHC in the same setup. On a 30B-total, 2B-active MoE both reach final loss 1.561, against 1.579 for the plain residual. Multi-Stream Attention Residuals (MSAR; largely the same authors, October 2026) gives AttnRes several depth-attention heads. In scaling-law runs (MoE models up to 17B total) it reports an iso-loss compute speedup (how much less compute reaches the same loss) of 1.58× over the plain residual, against 1.35× for AttnRes and 1.30× for mHC, for about 0.5% extra training FLOPs.

**What this means for a 30-40B build.** A single stream with $x + F(x)$ is still a safe, well-understood baseline (pre-norm in Qwen3-32B, OLMo 2's output-side norm in OLMo 3 32B). Widened or learned residuals are the 2026 frontier upgrade: about 0.02 lower loss in the 25-30B MoE ablations above, or 1.3-1.6× less compute for the same loss, for a few percent of extra training time and custom kernels. If you try one, start with the cheapest form: learned gates on identity transitions (Gated Residual, SimpleHC), not a learned mixing matrix. Validate it against your own baseline with small runs before you adopt it (M10, M12).

## Embeddings, output head and weight tying

### The embedding layer

A tokenizer (M05) maps text to integer token IDs in $\{0, \dots, V-1\}$. The **embedding layer** is a table $W_E \in \mathbb{R}^{V \times d}$; the input to the first block is row $W_E[t]$ for token $t$. Mathematically that is a one-hot vector times $W_E$, but no one multiplies by a one-hot: it is an index lookup (`nn.Embedding`), which costs no FLOPs.

The gradient is **sparse**: only rows of tokens that appear in the batch get a nonzero gradient, and that gradient is the sum of the adjoints at every position where the token appears (the M03 fan-out rule). Rare tokens get few updates, which is one reason labs remove weight decay from embeddings: decay would shrink rarely seen rows toward zero between their updates. OLMo 2 reports that turning off weight decay on embeddings kept embedding norms healthy and improved stability.

Scale: the original Transformer multiplied embeddings by $\sqrt{d}$, and Gemma's code still does ($\sqrt{5376} \approx 73.3$ for Gemma 3 27B), so the embedding has a scale similar to the residual-stream updates. Llama and Qwen do not scale.

### The output head (unembedding)

After the final norm, the **output head** (unembedding, LM head) maps each position's vector $h \in \mathbb{R}^d$ to one score per vocabulary token:

$$z = h\, W_U^\top \in \mathbb{R}^{V}, \qquad p = \mathrm{softmax}(z), \qquad L = -\log p_{y}.$$

$W_U \in \mathbb{R}^{V \times d}$; $z$ are the **logits**. The gradient of cross-entropy with respect to the logits is simply $\bar z = p - \mathrm{onehot}(y)$ (M01 derives it), so the head's weight gradient is $\bar W_U = \bar z^\top h$, summed over positions. Unlike the embedding, *every* row of $W_U$ gets gradient at every position, because every logit enters the softmax.

The head is large: $V \times d$ parameters and $2Vd$ FLOPs per token. For Qwen3-32B that is $151{,}936 \times 5{,}120 = 0.78$B parameters, 2.4% of the model. For Gemma 3 27B, whose vocabulary is 262k, the embedding table alone is $262{,}208 \times 5{,}376 \approx 1.41$B parameters.

### Weight tying

**Weight tying** sets $W_U = W_E$: the same matrix embeds input tokens and scores output tokens (Press and Wolf, 2016; Inan et al., 2016). The 2017 Transformer and GPT-2 tied them. Effects:

- **Saves $V d$ parameters.** That is a lot for small models: Qwen3-4B ($V = 151{,}936$, $d = 2{,}560$) saves 389M parameters, about 10% of the model. For a 32B model it is about 2%.
- **Regularizes and shares statistics.** Every row of the shared matrix now gets gradient every step through the output head, which helps rare tokens. Tokens with similar input roles and similar output roles share one vector.
- **Costs flexibility.** The input embedding has to say "what this token is", the output embedding "when this token comes next". With tied weights, $\mathbb{E}[\text{logit of } t \mid \text{context}]$ and the token's own input vector are forced into the same geometry. At large scale the extra $Vd$ parameters are cheap, and untied heads train slightly better.

Gradient with tying: the shared matrix gets the sum of the head gradient and the embedding gradient (fan-out again). In PyTorch you tie by pointing both modules at one `Parameter`:

```python
import torch.nn as nn

V, d = 151_936, 2_560
emb = nn.Embedding(V, d)
head = nn.Linear(d, V, bias=False)
head.weight = emb.weight                         # one tensor, two uses
print(sum(p.numel() for p in {id(p): p for p in [*emb.parameters(), *head.parameters()]}.values()))
# 388,956,160 parameters instead of 777,912,320
```

What real models choose (from published configs and reports):

| Model | Tied? |
|---|---|
| Qwen3-0.6B, 1.7B, 4B | Tied |
| Qwen3-8B, 14B, 32B | Untied |
| Llama 3.2 1B, 3B | Tied |
| Llama 3.1 70B | Untied |
| SmolLM3-3B | Tied |
| Gemma 3 27B | Tied (no separate LM-head weight is stored) |
| OLMo 2 7B / 32B, OLMo 3 32B | Untied |
| DeepSeek-V3, Kimi K2, gpt-oss | Untied |

The pattern: tie when the vocabulary table is a big fraction of the model (small models, or very large vocabularies as in Gemma), untie at 30B+ scale.

### Worked example: where Qwen3-32B's parameters live

Config: $d = 5120$, $L = 64$, 64 query heads and 8 KV heads of head dim 128, $f = 25600$, $V = 151{,}936$, untied.

- MLP: $3 d f = 393.2$M per layer → 25.17B.
- Attention: $W_Q$ and $W_O$ are $5120 \times 8192$ each, $W_K$ and $W_V$ are $5120 \times 1024$ each, so $5120 \times (2 \cdot 8192 + 2 \cdot 1024) = 94.4$M per layer → 6.04B.
- Embedding + untied head: $2 \times 0.778 = 1.56$B.
- Norms: about 0.7M (RMSNorm gains, including QK-norm), negligible.

Total ≈ 32.76B, matching the published 32.8B, and 31.2B without embeddings, which matches the published non-embedding count. Takeaway: MLPs 77%, attention 18%, embedding and head 5%.

## Dropout

### What dropout does

**Dropout** (Srivastava et al., 2014) zeros each activation independently with probability $p$ during training. Modern "inverted" dropout scales the survivors by $1/(1-p)$ so the expected value is unchanged:

$$\tilde x_k = \frac{m_k}{1-p} x_k,\qquad m_k \sim \mathrm{Bernoulli}(1-p),\qquad \mathbb{E}[\tilde x_k] = x_k.$$

At evaluation (`model.eval()`) it does nothing. With $p = 0.1$, kept values are multiplied by $1/0.9 \approx 1.11$. Dropout is a regularizer: it stops units from co-adapting and acts like training an ensemble of thinned networks. It helps when a model sees the same examples many times and can memorize them. The 2017 Transformer used $p = 0.1$, and GPT-2's released config uses 0.1 on embeddings, attention and residuals.

### Why modern LLM pretraining drops it

- **No overfitting to fight.** A 32B model pretrained on 10-36T tokens sees most data once or a few times. Training loss and held-out loss stay nearly equal; the model is *under*-fitting relative to the data. Regularization that slows fitting costs loss per FLOP and buys nothing.
- **Direct evidence.** Liu, Bauer and Manning (2025, "Drop Dropout on Single-Epoch Language Model Pretraining") trained BERT and Pythia models (160M and 1.4B) with and without dropout and found no-dropout better on downstream tasks; "early dropout" also hurt.
- **Engineering cost.** Dropout masks must be stored for backward (Korthikanti et al. count 1 byte per element), need RNG calls in fused kernels, and make activation recomputation replay the RNG state exactly.
- **What labs report.** Nemotron-4 15B states "dropout rate of zero". The released configs of Llama 3.1, Qwen3, OLMo 2/3, DeepSeek-V3, Kimi K2 and gpt-oss set attention dropout to 0.0.

Dropout still has uses: fine-tuning on small datasets (LoRA adapters often use dropout 0.05-0.1, M15), multi-epoch training on scarce data, and small models trained for many epochs (for example Karpathy's tiny GPT on Shakespeare).

## How frontier labs do it

- **The settled block (2023-2025), still the baseline for a dense 30-40B model.** Pre-norm RMSNorm, a SwiGLU MLP, no biases, one residual stream, and a final RMSNorm before the head: Llama 2/3 (2023-2024), Qwen3 (2025), DeepSeek-V3 (2024), Kimi K2 (2025, DeepSeek-V3-style) and SmolLM3 (2025). OLMo 2 and OLMo 3 (2024-2025) use the same parts but put the RMSNorm on sub-block outputs (see below). Each of these released configs uses `hidden_act: silu` with gate/up/down projections.
- **2026: the residual connection changes.** For the first time since pre-norm, frontier labs changed the residual itself (see "Beyond x + F(x)"). DeepSeek-V4 (April 2026, [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)) uses mHC. Qwen3.8-Flash-Next ([arXiv 2608.30320](https://arxiv.org/abs/2608.30320), August 2026) and Qwen4-35B-A3B ([model card](https://huggingface.co/Qwen/Qwen4-35B-A3B), December 2026) use Gated Residual with 4 branches. Kimi K3 ([arXiv 2607.24653](https://arxiv.org/abs/2607.24653), July 2026) uses Attention Residuals. Z.ai's GLM-5.3-Flash ([model card](https://huggingface.co/zai-org/GLM-5.3-Flash), August 2026, 320B total / 18B active) also adopts mHC.
- **More clamps for stability.** DeepSeek-V4 clamps both SwiGLU branches at 10, and applies RMSNorm to every query head and to the compressed KV entries to avoid exploding attention logits. K-EXAONE 2.0 ([arXiv 2608.04505](https://arxiv.org/abs/2608.04505), August 2026) clamps SwiGLU at 7.0 in its last 16 MoE layers.
- **GeGLU and other variants.** Gemma 3 (2025) uses a tanh-approximated GELU gate (GeGLU; config `gelu_pytorch_tanh`), RMSNorm in both pre- and post-norm positions, QK-norm in place of Gemma 2's soft-capping, and $\sqrt d$-scaled tied embeddings. NVIDIA's Nemotron-4 15B (2024) uses squared ReLU, no biases, zero dropout and untied embeddings. gpt-oss (2025) uses what its model card calls an "unconventional" SwiGLU: the clamp above, $z\,\sigma(1.702z)$ as the gate activation, and a multiply by $(\text{up} + 1)$.
- **Non-gated squared-ReLU experts (2026).** NVIDIA's Nemotron 3 Ultra ([model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16), June 2026) and Nemotron 3.5 Lightning 30B-A3B ([model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16), August 2026) set `mlp_hidden_act: relu2` and store only up and down projections per expert. Amazon's Ergo ([vLLM post](https://vllm.ai/blog/2026-12-01-amazon-ergo), December 2026, 1.1T total / 55B active) does the same. It also RMS-normalizes each active expert's output with a learned per-expert scale *before* the routing-weighted sum, applies pre- and post-RMSNorm in FP32 around every block, and adds each block's output to an FP32 residual stream through a learned per-channel gate. vLLM notes that standard SwiGLU MoE kernels cannot express these experts or the per-expert norm.
- **MLP width.** Wider than the 8/3 parameter match (3.5-5.4×, table above). In MoE models (DeepSeek-V3, Kimi K2, Qwen3 MoE, gpt-oss) each expert is a small SwiGLU MLP; M11 covers this.
- **Norm placement for stability.** OLMo 2 and OLMo 3 32B put the RMSNorm on sub-block outputs ("reordered norm") and add QK-norm, reporting fewer loss spikes. Reflection's Beam ([arXiv 2611.26358](https://arxiv.org/abs/2611.26358), November 2026, 501B total / 23.4B active) uses SandwichNorm with $1/\sqrt{L}$ output gains, the depth-scaled fp32 residual above, untied embeddings and a logit soft cap of 30. Sber's GigaChat 4 ([report](https://giga.chat/blog/en/posts/gigachat-4-tech-report), November 2026) uses GatedNorm, the RMSNorm output $y$ times a learned bounded gate: $2y \odot \sigma(W_2\,\mathrm{SiLU}(W_1 y))$, where $2\sigma(0) = 1$ keeps the scale at a zero gate input. It adds the residual warm-up above and clips SwiGLU at 10. M10 and M12 compare these choices.

## Common mistakes and misconceptions

- "The universal approximation theorem means a big enough MLP will learn any function" → It only says suitable weights *exist* for a wide enough network; it says nothing about how many units, whether SGD finds them, or generalization.
- "SwiGLU is just a different activation, drop-in for GELU" → SwiGLU is a different *MLP*: three matrices and an elementwise product. To compare at equal parameters you must shrink $f$ to about $\tfrac83 d$.
- "RMSNorm is a lossy shortcut, and BatchNorm would also work with a big enough batch" → RMSNorm matches LayerNorm quality at LLM scale and is cheaper. BatchNorm's batch statistics are meaningless for token-by-token generation, however big the batch.
- "Pre-norm makes the residual stream normalized" → Pre-norm normalizes only each sub-block's *input*. The stream itself grows with depth, hence the final norm and the small output-projection init.
- "Weight tying is always better because it has fewer parameters" → It saves $Vd$ parameters (big for small models) but forces input and output roles into one matrix. At 30B+ scale most labs untie.
- "Dropout always improves generalization, so keep 0.1" → In single-epoch pretraining on trillions of tokens there is no overfitting to prevent; dropout costs loss per FLOP and memory. Use it for small-data fine-tuning.
- "The embedding layer is a matmul with a one-hot vector, so it costs $2Vd$ FLOPs" → It is an index lookup with no FLOPs. The output head is the expensive matmul ($2Vd$ FLOPs per token).
- "A widened residual stream just needs a learned mixing matrix" → An unconstrained mixing matrix, multiplied over every layer, can blow up or kill the skip path, like any product of Jacobians. mHC makes it doubly stochastic (largest singular value 1); Qwen's Gated Residual and SimpleHC drop the mixing matrix and keep only learned read and write gates, with the same gain.

## Read more

- [GLU Variants Improve Transformer (Shazeer, 2020)](https://arxiv.org/abs/2002.05202) — SwiGLU and GeGLU, the 2/3 width reduction, and the results table.
- [Gaussian Error Linear Units (Hendrycks and Gimpel, 2016)](https://arxiv.org/abs/1606.08415) — GELU, and the SiLU as a related function.
- [Root Mean Square Layer Normalization (Zhang and Sennrich, 2019)](https://arxiv.org/abs/1910.07467) — RMSNorm, its invariance properties and speed numbers.
- [On Layer Normalization in the Transformer Architecture (Xiong et al., 2020)](https://arxiv.org/abs/2002.04745) — why pre-norm trains without long warmup.
- [A Mathematical Framework for Transformer Circuits (Elhage et al., 2021)](https://transformer-circuits.pub/2021/framework/index.html) — the residual stream view.
- [Using the Output Embedding to Improve Language Models (Press and Wolf, 2016)](https://arxiv.org/abs/1608.05859) — weight tying.
- [Drop Dropout on Single-Epoch Language Model Pretraining (Liu et al., 2025)](https://arxiv.org/abs/2505.24788) — evidence that dropout hurts single-epoch pretraining.
- [mHC: Manifold-Constrained Hyper-Connections (DeepSeek, 2025)](https://arxiv.org/abs/2512.24880) — widened residual streams with a doubly stochastic mixing matrix; Sinkhorn-Knopp, recomputation and the 6.7% overhead.
- [On the Design of Hyper-Connections: Simplification, Stability, and Scalability (Zhang et al., 2026)](https://arxiv.org/abs/2611.05984) — SimpleHC: which parts of HC matter, gates without mixing, 2.4% overhead vs about 7% for mHC.
- [Attention Residuals (Kimi Team, 2026)](https://arxiv.org/abs/2603.15031) — softmax attention over depth instead of a fixed residual sum; Block AttnRes.
- [On the Design of Qwen3.8-Next Architecture (Qwen Team, 2026)](https://arxiv.org/abs/2608.30320) — Gated Residual and its ablation against pre-norm and mHC.
- [Beam Model Technical Report (Reflection Team, 2026)](https://arxiv.org/abs/2611.26358) — a full 2026 block recipe: SandwichNorm with $1/\sqrt{L}$ output gains, depth-scaled fp32 residual, untied embeddings, logit soft cap.

## Key terms

- **Linear layer** — $y = Wx + b$; in LLMs usually without $b$.
- **MLP / FFN** — linear, nonlinearity, linear; applied to each token independently in a transformer.
- **Universal approximation theorem** — a wide enough one-hidden-layer MLP can approximate any continuous function on a bounded region.
- **ReLU** — $\max(0, z)$; cheap, can produce dead units. Squared ReLU, $\mathrm{ReLU}(z)^2$, is used in non-gated 2026 MoE experts.
- **GELU** — $z\,\Phi(z)$; a smooth ReLU used by BERT and GPT-2/3.
- **SiLU / Swish** — $z\,\sigma(z)$ (Swish: $z\,\sigma(\beta z)$); smooth, similar in shape to GELU.
- **Gated linear unit (GLU)** — elementwise product of a gated projection and a linear projection of the same input.
- **SwiGLU / GeGLU** — GLU MLPs with a SiLU or GELU gate; SwiGLU is the default LLM MLP.
- **SwiGLU clamping** — capping the gate and linear branches (gpt-oss at 7, DeepSeek-V4 at 10) to remove activation outliers.
- **Gated attention** — a per-head sigmoid gate on the attention output, before the output projection.
- **BatchNorm** — normalizes each feature across the batch; unsuitable for autoregressive LMs.
- **LayerNorm** — normalizes each token's vector by its own mean and variance, with gain and bias.
- **RMSNorm** — divides each token's vector by its root mean square and applies a gain; no mean, no bias.
- **Pre-norm / post-norm** — normalization before the sub-block inside the residual branch, or after the residual add.
- **Residual stream** — the running sum $x_\ell$ that every sub-block reads from and adds to.
- **Depth-scaled residual** — rescaling the stream by $1/\sqrt{n}$ after $n$ sub-layers (Beam); same function under RMSNorm reads, but the stream grows much less with depth.
- **SandwichNorm** — RMSNorm on both the input and the output of every sub-block.
- **Residual warm-up (ProRes)** — scaling each layer's write by a coefficient that ramps from $\alpha_0$ to 1 early in training, shallow layers first.
- **Hyper-Connections (HC) / mHC** — $n$ parallel residual streams with learned read, write and mixing weights; mHC constrains the mixing matrix to be doubly stochastic.
- **Doubly stochastic matrix** — non-negative matrix whose rows and columns each sum to 1; products of them stay doubly stochastic, with largest singular value 1.
- **Gated Residual (GR)** — Qwen's 4-branch residual with an elementwise gated read and a scalar gated write, and no mixing matrix.
- **SimpleHC** — HC with identity transitions (no stream mixing) and learned read and write gates; matches mHC at lower cost.
- **Attention Residuals (AttnRes)** — each layer's input is a softmax-weighted sum of earlier layer outputs, using one learned pseudo-query per layer.
- **Embedding (table)** — $V \times d$ matrix whose rows are looked up by token ID.
- **Output head (unembedding, LM head)** — linear map from $d$ to $V$ logits.
- **Weight tying** — using one matrix for both the embedding and the output head.
- **Dropout** — randomly zeroing activations with probability $p$ during training (inverted: survivors scaled by $1/(1-p)$).
