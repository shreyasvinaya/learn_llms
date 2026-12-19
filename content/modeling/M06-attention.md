# M06 · Attention From Scratch

> Attention is the only part of a transformer where positions exchange information; every 30-40B model you will build spends a large share of its parameters, FLOPs and inference memory on it, and every efficiency trick (GQA, MLA, FlashAttention, sparse and linear attention) is a modification of the few lines in this lesson.

## Learning goals

- You can explain why attention replaced recurrent networks: the fixed-size state bottleneck, sequential computation and long gradient paths.
- You can describe attention as a soft, differentiable dictionary lookup with queries, keys and values.
- You can write scaled dot-product attention from scratch and derive why the scores are divided by $\sqrt{d_k}$.
- You can build a causal mask, explain why it makes parallel training match left-to-right generation, and extend it to packed documents.
- You can implement multi-head attention and track every tensor shape from `(B, T, d_model)` to the output projection and back.
- You can compute the time, memory and parameter cost of attention for a real 32B model at 4k and 32k context.
- You can explain what induction heads and attention sinks are, why they matter in practice, and how 2025-2026 models replace sinks with a learned sink logit or an output gate.
- You can explain why softmax attention fades as the number of keys grows, and how a length-dependent logit scale counters it.

## Watch first

- **Core:** [Attention in transformers, step-by-step | Deep Learning Chapter 6](https://www.youtube.com/watch?v=eMlx5fFNoYc) — 3Blue1Brown, ~26 min. Watch for the geometric picture of queries and keys, the attention pattern as a grid, masking, and how multiple heads add up.
- [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY) — Andrej Karpathy, ~1 h 56 min. Watch the self-attention section: the "averaging the past" trick with a lower-triangular matrix, then single-head and multi-head attention in PyTorch, and the $1/\sqrt{d_k}$ scaling demonstration.
- [Attention is all you need (Transformer) - Model explanation (including math), Inference and Training](https://www.youtube.com/watch?v=bCz4OMemCcA) — Umar Jamil, ~58 min. Watch for the shape-by-shape walk through multi-head attention and the causal mask.
- [A Walkthrough of In-Context Learning and Induction Heads Part 1 of 2 (w/ Charles Frye)](https://www.youtube.com/watch?v=dCkQQYwPxdM) — Neel Nanda, ~64 min. Watch for what an induction head does, the phase change in the loss curve, and why it needs two layers.

## Why attention

### The bottleneck of recurrent networks

Before 2017, sequence models were mostly **recurrent neural networks** (RNNs, LSTMs, GRUs). An RNN keeps a hidden state $h_t \in \mathbb{R}^{d}$ and updates it one token at a time: $h_t = f(h_{t-1}, x_t)$. Everything the model knows about the past must fit into that one vector. Three problems follow.

1. **Fixed-size bottleneck.** To answer a question about a fact 3,000 tokens back, the network must have kept it in $h_t$ through 3,000 updates, while also keeping everything else that might matter later. In early sequence-to-sequence translation, the encoder compressed a whole source sentence into a single vector and quality fell off quickly with sentence length.
2. **Sequential computation.** $h_t$ depends on $h_{t-1}$, so the $T$ steps of a training sequence cannot run in parallel. GPUs need large parallel matmuls; a loop over 8,192 time steps leaves them idle.
3. **Long gradient paths.** The gradient from position $t$ to position $t-k$ passes through $k$ Jacobians. Gating (LSTM) helps, but information still decays over long distances.

Bahdanau, Cho and Bengio (2014) added **attention** to an RNN translation model: at each output step, the decoder looked back at *all* encoder states and took a weighted average of them, with weights computed from the current decoder state. Vaswani et al. (2017) then removed the recurrence entirely ("Attention Is All You Need"). In a transformer every position reads every earlier position directly: one step of path length between any two tokens, and all positions computed in parallel as matrix multiplications.

(Modern recurrent designs — linear attention, Mamba, gated DeltaNet — fix the parallelism problem and come back in hybrids; see M09.)

### Attention as a soft dictionary lookup

A Python dictionary maps a query to the value of the *one* key that matches exactly:

```python
d = {"cat": v1, "dog": v2, "car": v3}
d["cat"]  # -> v1
```

Attention makes this differentiable. Every position publishes a **key** $k_j$ (what it offers) and a **value** $v_j$ (what it hands over if chosen). A position that wants information issues a **query** $q_i$ (what it is looking for). Instead of an exact match it computes a similarity score between its query and every key, turns the scores into weights that sum to 1 with a softmax, and returns the weighted average of the values:

$$
\text{out}_i = \sum_j \alpha_{ij} v_j, \qquad \alpha_{ij} = \frac{\exp(s_{ij})}{\sum_{j'} \exp(s_{ij'})}, \qquad s_{ij} = \text{score}(q_i, k_j).
$$

If one key matches far better than the rest, $\alpha_{ij}$ is close to one-hot and you get the hard lookup back. If several match, you get a blend. Because every step is differentiable, the network *learns* what to put in queries, keys and values. In a language model, a pronoun's query can learn to look for keys that mark "recent noun, singular, human", and the value can carry the noun's identity.

## Scaled dot-product attention

### Queries, keys and values

In self-attention all three come from the same input sequence. Let $X \in \mathbb{R}^{T \times d_{\text{model}}}$ be the $T$ token vectors (rows) entering the layer, with $d_{\text{model}}$ the model width (the residual stream, see M04). Three learned matrices project them:

$$
Q = X W_Q, \quad K = X W_K, \quad V = X W_V, \qquad W_Q, W_K \in \mathbb{R}^{d_{\text{model}} \times d_k}, \; W_V \in \mathbb{R}^{d_{\text{model}} \times d_v}.
$$

$d_k$ is the query/key dimension and $d_v$ the value dimension (in LLMs both equal the head dimension $d_{\text{head}}$, usually 64 or 128). Why separate projections instead of comparing $X$ with itself? Because "what I am looking for", "what I contain for matching" and "what I pass on" are different things. A token "it" looks for a noun but passes on pronoun information; separate $W_Q$, $W_K$, $W_V$ let the model learn each role.

### The formula

Scaled dot-product attention computes all scores at once as a matrix product:

$$
\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V.
$$

- $Q K^\top \in \mathbb{R}^{T \times T}$: entry $(i, j)$ is the dot product $q_i \cdot k_j$, the score of query $i$ against key $j$.
- $\sqrt{d_k}$: the scale factor (next section).
- $M$: a mask added to the scores; $0$ where attention is allowed, $-\infty$ where it is not (causal masking, below).
- The softmax is taken **along each row**, so for every query the weights over keys sum to 1.
- Multiplying by $V \in \mathbb{R}^{T \times d_v}$ gives one $d_v$-vector per query.

The dot product is the simplest similarity function; Bahdanau's original attention used a small MLP ("additive attention"). Dot products won because they are one big matmul, which GPUs run at full speed.

### Why divide by sqrt(d_k)

Suppose the components of $q$ and $k$ are independent with mean 0 and variance 1 (roughly what normalized activations and a good initialization give). The dot product is a sum of $d_k$ terms:

$$
q \cdot k = \sum_{m=1}^{d_k} q_m k_m, \qquad \mathbb{E}[q_m k_m] = 0, \qquad \operatorname{Var}(q_m k_m) = \mathbb{E}[q_m^2]\,\mathbb{E}[k_m^2] = 1.
$$

Variances of independent terms add, so $\operatorname{Var}(q \cdot k) = d_k$ and the standard deviation is $\sqrt{d_k}$. With $d_k = 128$, raw scores have a standard deviation of about 11.3. Dividing by $\sqrt{d_k}$ brings it back to 1, whatever the head dimension.

Why does a large spread hurt? The softmax is sensitive to *differences* between logits. With a spread of ±11, the largest score is usually many units above the rest, and the softmax becomes nearly one-hot. Its Jacobian is $\partial \alpha_i / \partial s_j = \alpha_i(\delta_{ij} - \alpha_j)$; when $\alpha$ is one-hot every entry is close to 0, so almost no gradient flows back into $Q$ and $K$, and the layer stops learning *where* to attend. At initialization you want soft, spread-out attention that gradient descent can sharpen gradually.

A quick check in PyTorch:

```python
import torch
torch.manual_seed(0)
for d in (16, 128, 1024):
    q, k = torch.randn(10000, d), torch.randn(10000, d)
    s = (q * k).sum(-1)
    print(d, f"std(q.k)={s.std():.2f}", f"std after /sqrt(d)={(s / d**0.5).std():.2f}")
# softmax saturation: 8 keys, unscaled vs scaled logits
torch.manual_seed(1)
d = 128
q, K = torch.randn(d), torch.randn(8, d)
print("unscaled max weight", (K @ q).softmax(-1).max().item())
print("scaled   max weight", (K @ q / d**0.5).softmax(-1).max().item())
```

It prints standard deviations of about 4.0, 11.3 and 32.0 before scaling and 1.0 after; with 8 random keys, the largest attention weight is about 0.83 unscaled and about 0.30 scaled.

Two caveats. The scale only fixes the variance *at initialization*: during training, $W_Q$ and $W_K$ can grow and push logits up again, which is one cause of loss spikes at scale. That is why OLMo 2, Qwen3, Gemma 3 and DeepSeek-V4 (April 2026) add **QK-norm** (RMSNorm on each head's queries and keys before the dot product; see M10 and M12). DeepSeek-V4 reports that RMSNorm on its queries and KV entries keeps attention logits from exploding, so it did not need the QK-Clip fix that Kimi K2 used with the Muon optimizer. And the factor is a convention: muP-style parameterizations use $1/d_k$ instead, and the scale can be folded into $W_Q$.

### Scaling with context length

$\sqrt{d_k}$ makes the scores independent of the head size. It does nothing about the *number of keys*. Take one key whose score is $\Delta$ above $n-1$ keys with equal scores. Its weight is $e^{\Delta} / (e^{\Delta} + n - 1)$. With $\Delta = 5$, that is 0.035 at $n = 4{,}096$ keys and 0.0011 at $n = 131{,}072$. To keep the weight at 0.5, the margin must be $\Delta = \ln(n-1)$: 8.3 at 4k and 11.8 at 128k. So a head that was trained at 4k and has learned to pick one key becomes flat ("attention fading") at long context, unless its logits grow with $n$.

**Scalable-Softmax** ([Nakanishi, January 2025](https://arxiv.org/abs/2501.19399)) adds that growth directly: it multiplies the query by $s \log n$ before the softmax, with $s$ a learned scalar per layer and head and $n$ the number of keys. Reflection's Beam (November 2026, 501B total parameters) uses a variant that depends on the query position $p$. It multiplies the logits by $(1 + p/2048)^{0.1}$, which the report calls a "root-compression" form for stability. The factor is 1.00 at $p = 0$, 1.33 at 32k and 1.52 at 128k. The report uses it to improve length extrapolation (M08, M14). In code, it is one multiply on `q` before `F.scaled_dot_product_attention`.

### A from-scratch implementation

With batch and head dimensions in front, attention is three lines. This version matches PyTorch's fused kernel `F.scaled_dot_product_attention`:

```python
import math, torch
import torch.nn.functional as F

def attention(q, k, v, causal=True):
    # q, k, v: (batch, heads, seq, d_head)
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)        # (B, H, T, T)
    if causal:
        T = q.size(-2)
        mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
        scores = scores.masked_fill(~mask, float("-inf"))      # block the future
    weights = scores.softmax(dim=-1)                          # each row sums to 1
    return weights @ v                                        # (B, H, T, d_head)

B, H, T, Dh = 2, 4, 16, 32
q, k, v = (torch.randn(B, H, T, Dh) for _ in range(3))
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print(torch.allclose(attention(q, k, v), ref, atol=1e-5))     # True
```

In real training code you call `F.scaled_dot_product_attention` (or a FlashAttention kernel directly): it computes the same function without ever storing the $T \times T$ matrix (see "The cost of attention" and M09).

## Causal masking

### The mask

A decoder-only LM is trained to predict token $t+1$ from tokens $1..t$ (M05). If position $t$ could attend to position $t+1$, it would simply copy the answer and learn nothing useful. The **causal mask** forbids attention to later positions:

$$
M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}
$$

Adding $-\infty$ before the softmax gives $\exp(-\infty) = 0$, so the forbidden weights are exactly zero and the remaining weights still sum to 1. For $T = 4$ the allowed pattern is lower triangular:

```text
          key 1  key 2  key 3  key 4
query 1     ✓
query 2     ✓      ✓
query 3     ✓      ✓      ✓
query 4     ✓      ✓      ✓      ✓
```

Every row has at least one allowed entry (the diagonal: a token always sees itself), so no row is all $-\infty$, which would give `NaN` after the softmax. That `NaN` case does appear with padding masks or some document masks when a query has no valid key — a classic bug to guard against.

Masking must happen **before** the softmax. Zeroing the weights *after* the softmax leaves rows that no longer sum to 1, and, worse, the normalizer was computed with future scores, so information from the future leaks into the weights of past positions.

### Training and generation with the same mask

The causal mask is what makes teacher forcing (M05) consistent with generation. With the mask, the output at position $t$ is a function of tokens $1..t$ only. So:

- In **training**, one forward pass over $T$ tokens computes all $T$ next-token predictions, each seeing exactly the prefix it would see at generation time.
- In **generation**, you append one token and only need the new row of the attention matrix: the new query against all previous keys and values. Earlier keys and values never change (they cannot see the new token), so you store them instead of recomputing them. That stored set is the **KV cache** (M18).

You can test causality directly: change the last token of an input and check that the outputs at all earlier positions are unchanged (the multi-head snippet below does this).

### Document masking in packed sequences

Pretraining packs several documents into one fixed-length sequence (e.g. 8,192 tokens) separated by end-of-text tokens. With a plain causal mask, the second document can attend to the end of the first, unrelated one. A **document mask** (block-diagonal causal mask) only allows attention within the same document. Llama 3 used such a mask and reported limited impact in standard pre-training but importance in continued pre-training on very long sequences. DeepSeek-V4 (2026) switched to it ("sample-level attention masking") after DeepSeek-V3 had trained without it; with 1M-token sequences, unrelated documents in one row are the norm. Packing and its masks are covered in D09 and M15.

## Multi-head attention

### Why several heads

One attention head computes one set of weights per query: one "question" per token per layer. But a token often needs several things at once — the previous token, the subject of the sentence, the matching open bracket. A single softmax has to compromise between them. **Multi-head attention** runs $h$ attention operations in parallel, each with its own projections into a smaller $d_{\text{head}} = d_{\text{model}} / h$ dimensional space, then concatenates and mixes the results:

$$
\text{head}_i = \operatorname{Attention}(X W_Q^{(i)}, X W_K^{(i)}, X W_V^{(i)}), \qquad
\operatorname{MHA}(X) = \operatorname{Concat}(\text{head}_1, \dots, \text{head}_h)\, W_O,
$$

with $W_Q^{(i)}, W_K^{(i)}, W_V^{(i)} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{head}}}$ and the output projection $W_O \in \mathbb{R}^{h\,d_{\text{head}} \times d_{\text{model}}}$.

Because $h \cdot d_{\text{head}} = d_{\text{model}}$ in the standard design, multi-head attention costs the same parameters and FLOPs as one big head; you are not paying for more heads, you are splitting the same width into independent subspaces with independent softmaxes. $W_O$ is what lets heads combine: each head writes its result into the residual stream through its slice of $W_O$.

### Shapes end to end

In code you never loop over heads. You compute all heads' projections with one matmul and reshape:

```python
import torch, torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dh = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)  # W_Q, W_K, W_V fused
        self.out = nn.Linear(d_model, d_model, bias=False)      # W_O

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)                  # 3 x (B, T, D)
        # (B, T, D) -> (B, T, h, dh) -> (B, h, T, dh): each head sees its own slice
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (B, h, T, dh)
        y = y.transpose(1, 2).contiguous().view(B, T, D)        # concat heads
        return self.out(y)                                      # mix heads

x = torch.randn(2, 10, 512)
mha = MultiHeadAttention(512, 8)
print(mha(x).shape, sum(p.numel() for p in mha.parameters()))  # (2, 10, 512), 1,048,576
# causality check: changing a future token must not change earlier outputs
x2 = x.clone(); x2[:, -1] += 1.0
print(torch.allclose(mha(x)[:, :-1], mha(x2)[:, :-1], atol=1e-6))  # True
```

Shape trace for a Llama 3 8B-sized layer ($d_{\text{model}} = 4{,}096$, $h = 32$, $d_{\text{head}} = 128$; ignoring GQA, which shrinks K and V — see M09), batch $B$, sequence $T$:

| Step | Tensor | Shape |
|---|---|---|
| input (after RMSNorm) | $X$ | `(B, T, 4096)` |
| fused projection | $X W_{QKV}$ | `(B, T, 12288)` |
| split | $Q, K, V$ | 3 × `(B, T, 4096)` |
| view as heads | | `(B, T, 32, 128)` |
| transpose | | `(B, 32, T, 128)` |
| scores $QK^\top/\sqrt{128}$ | | `(B, 32, T, T)` |
| softmax · $V$ | | `(B, 32, T, 128)` |
| transpose + reshape (concat) | | `(B, T, 4096)` |
| output projection $W_O$ | | `(B, T, 4096)` → added to the residual stream |

Two details trip people up. The `transpose` puts heads next to batch so the matmul treats `(B, h)` as batch dimensions. And after transposing back, the tensor is not contiguous in memory, so `view` needs `.contiguous()` first (or use `reshape`).

The head dimension need not equal $d_{\text{model}}/h$. Qwen3-32B has $d_{\text{model}} = 5{,}120$ but 64 query heads of 128, so its query width is $64 \times 128 = 8{,}192$; $W_O$ maps 8,192 back to 5,120. Heads of 128 dims are the common choice for dense models because they suit tensor-core matmul tiles and FlashAttention kernels. Models that keep only a few full-attention layers make them wider instead: the Qwen3.5/3.6 and Qwen4 attention layers use heads of 256 with only 2 key/value heads, and DeepSeek-V4 uses 512-dim heads.

Kernel support also limits the choice. FlashAttention-4 is still a `4.0.0` beta (beta44, 16 December 2026). On Blackwell (B200) it accepts head sizes up to 128, DeepSeek's 192/128 query/value split and 256; a rewritten 256-dim backward pass became the default on 11 November 2026. A 512-dim kernel arrived on 16 December 2026, but it is forward-only: the [code](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/interface.py) still rejects a 512-dim backward pass ([releases](https://github.com/Dao-AILab/flash-attention/releases)). So FlashAttention-4 can serve DeepSeek-V4-style 512-dim heads but cannot yet train them. Before you fix an unusual head size, check that your kernel has a fast forward *and* backward pass for it on your GPU.

### Parameter count

With $h\,d_{\text{head}} = d_{\text{model}} = d$ and no biases (modern LLMs drop them):

$$
P_{\text{attn}} = \underbrace{3 d^2}_{W_Q, W_K, W_V} + \underbrace{d^2}_{W_O} = 4d^2.
$$

For $d = 512$ that is $4 \times 512^2 = 1{,}048{,}576$, which the snippet above prints. For $d = 4{,}096$ it is about 67.1M parameters per layer. Combined with the MLP (about $8d^2$ for a 4x-wide MLP), this gives the classic $\approx 12 d^2$ per block (M07).

### Worked example: the attention layer of a 32B model

Qwen3-32B: $d_{\text{model}} = 5{,}120$, 64 layers, 64 query heads and 8 key/value heads of $d_{\text{head}} = 128$ (grouped-query attention; M09 explains it — here we only count).

- $W_Q$: $5{,}120 \times 8{,}192 = 41.9$M.
- $W_K$, $W_V$: $5{,}120 \times (8 \times 128) = 5.24$M each.
- $W_O$: $8{,}192 \times 5{,}120 = 41.9$M.
- Per layer: about 94.4M. Over 64 layers: about 6.04B, roughly 18% of the 32.8B total. The MLPs hold most of the rest.

Without GQA (64 key/value heads), $W_K$ and $W_V$ would each be 41.9M, giving 167.8M per layer — and, more importantly, an 8x larger KV cache.

## The cost of attention

### Time: quadratic in sequence length

For one head and one sequence, computing $QK^\top$ takes $T \times T$ dot products of length $d_{\text{head}}$: $2T^2 d_{\text{head}}$ FLOPs (a multiply and an add each). Multiplying the $T \times T$ weights by $V$ costs the same again. Over all heads, attention costs about

$$
\text{FLOPs}_{\text{attn}} \approx 4\,T^2\, h\, d_{\text{head}} \quad \text{per layer, forward},
$$

or $4\,T\,h\,d_{\text{head}}$ per token. A causal mask means only about half the pairs are needed, and good kernels skip the masked half, so the effective cost is about $2\,T^2\,h\,d_{\text{head}}$. Compare this with the projections and MLP, which cost about $2N$ FLOPs per token in total ($N$ = parameter count; M07), independent of $T$. So:

- At short context, the weight matmuls dominate and attention's $T^2$ term is a rounding error.
- As $T$ grows, attention's share grows linearly per token, and at some length it dominates.

### Memory: the n x n score matrix

A naive implementation materializes the score matrix: $B \times h \times T \times T$ numbers per layer, and keeps the softmax output for the backward pass. That is $O(T^2)$ memory, and it breaks first. **FlashAttention** computes exactly the same result in tiles, keeping running softmax statistics, and never stores the full matrix, so memory becomes $O(T)$ while FLOPs stay $O(T^2)$ (M09). At inference, the dominant memory is instead the **KV cache**, which grows linearly with $T$ (M18).

### Worked example: attention at 32k context

Qwen3-32B again ($h\,d_{\text{head}} = 64 \times 128 = 8{,}192$, 64 layers, $2N \approx 65.6$ GFLOP of weight FLOPs per token).

**FLOPs per token at context $T$ (causal):** $2\,T \times 8{,}192 \times 64$.

- $T = 4{,}096$: $2 \times 4{,}096 \times 8{,}192 \times 64 \approx 4.3$ GFLOP per token, about 6.5% on top of 65.6 GFLOP.
- $T = 32{,}768$: $\approx 34.4$ GFLOP per token, about 52% on top of the weight FLOPs. Long-context training is noticeably more expensive per token, which is one reason labs train mostly at 4k-8k and extend context late (M14).

**Naive score-matrix memory at $T = 32{,}768$**, bf16 (2 bytes), batch 1:

- One head: $32{,}768^2 \times 2$ bytes $= 2^{31}$ bytes $= 2$ GiB.
- One layer, 64 heads: 128 GiB, more than an 80 GB H100 holds, for a single layer of a single sequence. Without FlashAttention-style tiling, 32k-context training would be impossible on this model.

**KV cache at $T = 32{,}768$** (for orientation; derivation in M18): $2 \times 64 \text{ layers} \times 8 \text{ KV heads} \times 128 \times 2 \text{ bytes} \times 32{,}768 = 8$ GiB per sequence. With 64 KV heads (no GQA) it would be 64 GiB.

## What heads learn

Interpretability work has found recurring head types. Two matter for an engineer: induction heads, which explain much of in-context learning, and attention sinks, which change how you build long-context inference and even the attention formula.

### Induction heads

An **induction head** implements the rule: "if the current token is $A$, find an earlier place where $A$ occurred, and predict the token that came after it." Given `... Harry Potter ... Harry`, it predicts `Potter`. It works by composing two heads in different layers:

1. A **previous-token head** in an earlier layer writes into each position $j$ the identity of token $j-1$. Now position $j$ (holding `Potter`) also carries "preceded by `Harry`".
2. The **induction head** in a later layer uses the current token (`Harry`) as its query and searches for keys that say "preceded by `Harry`" (prefix matching). It finds the position of `Potter` and copies `Potter`'s identity through its value and output projection (copying).

Because the key for step 2 depends on the output of step 1, induction heads need at least two layers; one-layer attention-only models cannot form them. Olsson et al. (Anthropic, 2022) showed that induction heads appear abruptly during training — for their models, roughly between 2.5 and 5 billion training tokens — and that this coincides with a visible bump in the loss curve and a jump in in-context learning (loss on late tokens in a context drops much more than on early ones). They argued, with six lines of evidence, that induction heads may be the mechanism behind the majority of in-context learning in large transformers, and a general source of it at any size; the evidence is causal (ablations) for small attention-only models and mainly correlational for large models with MLPs.

Practical uses: the "induction bump" is a sanity check in small-scale runs (if it never appears, something is broken, for example the causal mask or positional encoding), and repeated-random-token sequences give a cheap test of copying ability.

### Attention sinks

The softmax forces each query's weights to sum to 1. When a head has nothing useful to read for a given query, it still must put its weight somewhere. Trained LLMs learn to dump it on the first token (or on a few early tokens or delimiters), whose value vector is nearly zero or harmless. These positions are **attention sinks**. They receive a large share of attention across many heads and layers regardless of content.

Why you should care:

- **Streaming and sliding windows.** Xiao et al. (2023) found that window attention, which keeps only the most recent keys and values, collapses once the first tokens fall out of the window. Keeping the KV of just the first few tokens (they used 4) restores performance; their StreamingLLM ran Llama-2, MPT, Falcon and Pythia stably over up to 4 million tokens. They also showed that a dedicated learnable sink token in pretraining helps.
- **Quantization and outliers.** Sinks go together with **massive activations**: a few hidden-state values up to about 100,000x larger than others, nearly input-independent, acting as bias terms (Sun et al., 2024). They make activation quantization harder (M18).

Barbero et al. (2025) argue sinks are useful, not a bug: they let deep models avoid over-mixing token representations. So 2025-2026 models do not forbid "attend to nothing"; they give heads a cleaner way to do it than hijacking the first token.

**Learned sink logit.** Give head $h$ one extra learned scalar $z'_h$ that acts like the score of an invisible key with a zero value:

$$
\alpha_{ij} = \frac{\exp(s_{ij})}{\sum_{k} \exp(s_{ik}) + \exp(z'_h)}.
$$

The weights over real keys now sum to *less* than 1, and can be near 0 when the head has nothing to read. gpt-oss (August 2025) uses this, and DeepSeek-V4 (April 2026) uses it in all its compressed-attention layers. In code it is one extra column that you drop after the softmax:

```python
import torch
scores = torch.tensor([[2.0, 1.0, 0.0]])            # one query, three real keys
sink = torch.tensor([2.0])                          # learned z'_h for this head
w = torch.cat([scores, sink.expand(1, 1)], dim=-1).softmax(-1)[:, :-1]
print(w, w.sum().item())                            # weights sum to 0.60, not 1
```

**Output gate.** Gated attention (Qiu et al., Qwen team, 2025; a NeurIPS 2025 best paper) multiplies each head's output by a sigmoid gate computed from the layer input, $o'_i = o_i \odot \sigma(x_i W_g)$, where $\odot$ is elementwise product. A head can now switch its output off directly, so it no longer needs a sink. In their 15B-total-parameter MoE trained on 400B tokens, the average attention on the first token fell from 46.7% to 4.8%, the largest hidden activation from about 1,053 to 94, and perplexity improved from 6.03 to 5.76. Qwen3-Next (September 2025), Qwen3.5/3.6 (2026) and Qwen4 (December 2026) all ship this gate.

Reflection's Beam report (November 2026) compares the two options directly. Beam already had QK-norm, but the team still saw significant activation outliers after the attention output projection. They tried attention sinks and a *headwise* gate (one scalar per head) in preliminary experiments. Both were "less effective in either reducing gradient spikes or in promoting long-context modeling" than an *elementwise* gate (one value per channel of each head): $g_h = \sigma(G_h x + b_h)$, where $x$ is the RMS-normalized layer input, and each head has its own learned $d_{\text{head}} \times d_{\text{model}}$ matrix $G_h$ and bias vector $b_h$ of size $d_{\text{head}}$. The bias starts at $-2.5$ and $G_h$ starts very small, so every gate starts near $\sigma(-2.5) \approx 0.076$ and the attention branch starts almost switched off.

StepFun's Step 3.5 Flash report ([February 2026](https://arxiv.org/abs/2602.10604)) points the same way. In a 100B-total, 10B-active MoE with three 512-token sliding-window layers per full-attention layer, a headwise gate beat a learned sink token on all six pretraining benchmarks it reports (average 62.46 to 64.43).

The engineering takeaway: in a model without these mechanisms, do not evict early tokens in long-context inference, and expect outlier activations around them. For a new 30-40B design, add a learned sink logit or an output gate; each costs almost nothing. In the two 2026 comparisons, a gate did better than a sink (StepFun, Reflection), and an elementwise gate did better than a headwise one (Reflection). Each is one lab's ablation at one setting, not a law. A sink still beats nothing: in Xiaomi's 32B dense ablation for MiMo-V2-Flash ([January 2026](https://arxiv.org/abs/2601.02780)), a hybrid with 128-token sliding-window layers scored MMLU 54.9 without a sink and 58.3 with one, against 57.3 for all-global attention (M10). There is also a kernel difference. The sink logit changes the softmax, so it must be inside the attention kernel (FlashAttention-4 takes it as `learnable_sink`, one value per head, with a gradient). The gate multiplies the kernel's output, so it works with any kernel. Attention sinks in long-context practice continue in M08.

## How frontier labs do it

The core operation in every 2024-2026 frontier model is still the scaled dot-product, causally masked, multi-head softmax attention of this lesson. What changed is around it, and since late 2025 also *how many tokens and layers* get it:

- **Fewer K/V heads.** Llama 3 (8B, 70B, 405B) and Qwen3-32B use grouped-query attention with 8 KV heads; gpt-oss-120b uses 64 query heads and 8 KV heads of dimension 64; Qwen3.5/3.6 and Qwen4 attention layers use only 2 KV heads; DeepSeek-V3 and Kimi K2 use multi-head latent attention (MLA), which compresses keys and values into a small latent. All reduce the KV cache (M09, M18).
- **Head dimension decoupled from width.** Qwen3-32B: $d_{\text{model}} = 5{,}120$ but $64 \times 128 = 8{,}192$ query width. 128 is the standard head size in dense models; gpt-oss uses 64, and so does Meta's Muse Spark Open ([October 2026](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B); 816B total, 128 query and 16 KV heads); the 2026 hybrids use 256 (Qwen3.5, Qwen4) or 512 (DeepSeek-V4) in their few attention layers.
- **QK-norm** for logit stability: OLMo 2 normalizes queries and keys with RMSNorm; Qwen3 drops Qwen2's QKV bias and adds QK-norm; Gemma 3 replaced Gemma 2's attention-logit soft-capping with QK-norm; DeepSeek-V4 RMS-normalizes queries and KV entries and needs no QK-Clip (M10, M12). Reflection's Beam (November 2026) keeps the learnable QK-norm gains: removing them would bound the logits strictly, but it hurt long-context extrapolation in their tests.
- **Sinks by design.** gpt-oss (2025), MiMo-V2-Flash (January 2026) and DeepSeek-V4 (April 2026): a learned per-head sink logit in the softmax denominator. Qwen3-Next, Qwen3.5/3.6 and Qwen4: a sigmoid output gate after attention (NeurIPS 2025 best paper), which removes the first-token sink and the massive activations. Step 3.5 Flash (February 2026): a headwise gate, chosen after it beat sink tokens in an ablation. Muse Spark Open (October 2026): an output gate and an output norm on the attention block, plus QK-norm. Beam (November 2026) uses the elementwise gate on top of QK-norm, after attention sinks and a headwise gate did worse in its preliminary experiments.
- **Full attention in fewer places (superseded: full attention in every layer, for long-context flagships).** Local/global mixes: gpt-oss alternates 128-token banded-window layers with dense layers; Gemma 3/4 interleave local and global layers; Beam (November 2026) uses 5 sliding-window layers of 512 tokens per global layer, RoPE only in the local layers and no positional encoding (NoPE) in the global ones, with 48 query and 8 KV heads of 128. Linear-attention hybrids: Qwen3-Next and its successors keep softmax attention in 1 of every 4 layers and use Gated DeltaNet in the rest (in Qwen4 those attention layers are also sparse: Qwen Sparse Attention, a budget of 2,048 tokens per query). Sparse selection: DeepSeek-V3.2 (December 2025) adds a small "lightning indexer" that picks the top 2,048 keys for each query, so the softmax runs over 2,048 keys instead of all $T$. Compression: DeepSeek-V4 attends over keys and values compressed 4x (then sparsely selected) or 128x, plus a 128-token sliding window. Each is still `softmax(QK^T/sqrt(d) + M) V` over a smaller or cheaper set of keys (M09). A dense GQA baseline remains the right first design for a 30-40B model at 32k-128k context.
- **Logits that grow with context length.** Beam multiplies attention logits by $(1 + p/2048)^{0.1}$ at query position $p$, a variant of Scalable-Softmax that the report uses to improve length extrapolation; Beam's mid-training trains at up to 512K tokens, and the report states a 1M-token effective context (see "Scaling with context length"). Mistral Large 4 (October 2026, [report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B), Section 3.2) learns the scale instead: when it turned its sliding-window layers into full-context layers, it added SSMax (a learned per-head query scale) together with learnable RoPE frequencies, which beat fixed YaRN downstream at nearly the same training loss (M08).
- **Document masking** in packed sequences: Llama 3 (2024), with the main benefit in long-sequence continued pretraining; DeepSeek-V4 adopted it in 2026 after V3 trained without it.
- **No materialized $T \times T$ matrix.** Everyone trains with FlashAttention-family kernels or `F.scaled_dot_product_attention` (M09). Your own from-scratch attention is for understanding and testing, not for the 32B run. Pick the head size and the sink-or-gate choice together with the kernel: FlashAttention-4's 512-dim Blackwell kernel (December 2026) is still forward-only (see "Shapes end to end").
- **No biases, no dropout** in attention projections for most modern LLMs (M04, M10).

## Common mistakes and misconceptions

- "Attention weights are a learned parameter matrix" → The weights $\alpha_{ij}$ are computed fresh for every input from queries and keys; the learned parameters are $W_Q$, $W_K$, $W_V$, $W_O$.
- "Divide by $\sqrt{d_k}$ to normalize the output" → The scale keeps the *scores'* variance at about 1 so the softmax does not saturate and gradients flow; it does nothing to the value outputs directly.
- "Apply the causal mask by zeroing weights after the softmax" → Mask with $-\infty$ *before* the softmax; zeroing afterwards breaks normalization and leaks future information into the normalizer.
- "More heads means more parameters and compute" → With $h \cdot d_{\text{head}} = d_{\text{model}}$, MHA costs $4d^2$ parameters for any $h$; heads split the width into independent subspaces.
- "Attention is always the dominant cost" → At 4k context in a 32B model it adds about 6.5% to per-token FLOPs; it becomes comparable to the weight FLOPs only around 32k and beyond. Memory for a naive $T \times T$ matrix is the first thing that breaks, which FlashAttention fixes.
- "Attention is order-aware" → Without positional information, self-attention is permutation-equivariant: shuffling the inputs shuffles the outputs. The causal mask gives a weak ordering signal; models add RoPE (M08).
- "Attention sinks are a bug to remove" → They are a learned way to let heads do nothing; evicting them breaks streaming inference. Remove them only with an alternative (learned sink bias, output gate).
- "`view` works after `transpose`" → The transposed tensor is not contiguous; call `.contiguous()` first or use `reshape`.

## Lab

**L03 · Attention, Multi-Head, GQA and RoPE** (`labs/l03_attention/`). You implement the causal mask, scaled dot-product attention and a multi-head attention module, and check them against `torch.nn.functional.scaled_dot_product_attention`; the same lab later adds grouped-query attention (M09) and RoPE (M08). For this lesson, do `causal_mask`, `scaled_dot_product_attention` and the multi-head parts of `MultiHeadAttention`. Two differences from the snippet above: the lab keeps separate `wq`, `wk`, `wv`, `wo` matrices instead of one fused `qkv`, and its `forward` also calls `repeat_kv` (an identity when `n_kv_heads == n_heads`), so write that small function now too. RoPE can wait: the MHA test uses `rope=False`.

```bash
uv run pytest tests/labs/test_l03_attention.py                          # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l03_attention.py      # your attempt
LAB_TARGET=exercise uv run pytest tests/labs/test_l03_attention.py -k "causal_mask or sdpa or repeat_kv or mha_matches"   # only this lesson's parts
```

## Read more

- [Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau et al., 2014)](https://arxiv.org/abs/1409.0473) — the first attention mechanism, added to an RNN translator.
- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762) — scaled dot-product and multi-head attention; Section 3.2 has the $\sqrt{d_k}$ argument.
- [A Mathematical Framework for Transformer Circuits (Elhage et al., 2021)](https://transformer-circuits.pub/2021/framework/index.html) — the residual-stream view of heads, QK and OV circuits, composition.
- [In-context Learning and Induction Heads (Olsson et al., 2022)](https://arxiv.org/abs/2209.11895) — induction heads, the phase change, and the in-context learning link.
- [Efficient Streaming Language Models with Attention Sinks (Xiao et al., 2023)](https://arxiv.org/abs/2309.17453) — the attention-sink phenomenon and StreamingLLM.
- [Massive Activations in Large Language Models (Sun et al., 2024)](https://arxiv.org/abs/2402.17762) — huge, constant activations that create sinks.
- [Why do LLMs attend to the first token? (Barbero et al., 2025)](https://arxiv.org/abs/2504.02732) — sinks as a mechanism against over-mixing.
- [Gated Attention for Large Language Models (Qiu et al., 2025)](https://arxiv.org/abs/2505.06708) — a sigmoid output gate that removes sinks; NeurIPS 2025 best paper; used in Qwen3-Next, Qwen3.5 and Qwen4.
- [DeepSeek-V4 (DeepSeek-AI, 2026)](https://arxiv.org/abs/2606.19348) — Section 2.3: learned sink logits, query/KV RMSNorm and compressed attention; Section 4.1: sample-level (document) masking.
- [Beam Model Technical Report (Reflection, November 2026)](https://arxiv.org/abs/2611.26358) — Section 2.1.1: a full 2026 attention block with 5:1 local/global layers, RoPE-local/NoPE-global, QK-norm with kept gains, an elementwise output gate chosen over sinks, and position-dependent logit scaling.
- [FlashAttention (Dao et al., 2022)](https://arxiv.org/abs/2205.14135) — exact attention without the $T \times T$ matrix; preview for M09.
- [gpt-oss-120b & gpt-oss-20b Model Card (OpenAI, 2025)](https://arxiv.org/abs/2508.10925) — Section 2: GQA, banded attention and learned sink bias in a 2025 model.

## Key terms

- **Self-attention** — each position computes a weighted average of value vectors from positions of the same sequence, with weights from query-key similarity.
- **Query, key, value** — learned projections of each token: what it looks for, what it is matched by, and what it passes on.
- **Scaled dot-product attention** — $\operatorname{softmax}(QK^\top/\sqrt{d_k} + M)V$.
- **Attention weights** — the softmax outputs $\alpha_{ij}$; each query's weights over keys sum to 1.
- **$d_k$ / head dimension** — the size of query and key vectors per head; usually 64 or 128.
- **Causal mask** — adds $-\infty$ to scores for keys after the query so a position cannot see the future.
- **Document mask** — a block-diagonal causal mask that stops packed documents from attending to each other.
- **Multi-head attention (MHA)** — $h$ attention operations in parallel on $d_{\text{model}}/h$-sized subspaces, concatenated and mixed by $W_O$.
- **Output projection $W_O$** — the matrix that maps concatenated head outputs back to the residual stream.
- **Permutation equivariance** — without positional information, reordering inputs reorders outputs the same way.
- **KV cache** — stored keys and values of past tokens, reused at each generation step.
- **FlashAttention** — a tiled, exact attention kernel with memory linear in sequence length.
- **Induction head** — a head that finds an earlier occurrence of the current token and copies the token that followed it.
- **Previous-token head** — a head that moves each token's predecessor identity into its position.
- **Attention sink** — a position (usually the first token) that absorbs a large share of attention regardless of content.
- **Massive activation** — a rare hidden-state value orders of magnitude larger than others, tied to attention sinks.
- **QK-norm** — normalizing queries and keys before the dot product to keep attention logits bounded.
- **Sink logit** — a learned per-head scalar added to the softmax denominator so a head's weights on real keys can sum to less than 1.
- **Attention fading** — the flattening of softmax weights as the number of keys grows, so a head can no longer focus on one key.
- **Scalable-Softmax** — multiplying attention logits by a factor that grows with context length (e.g. $s \log n$) so attention stays sharp at long context.
- **Gated attention** — a sigmoid gate, computed from the layer input, that scales each head's output elementwise and removes the need for a sink.
