# M07 · The Transformer and Decoder-Only Architecture

> Every 30-40B open model of 2025-2026 (Qwen3-32B, Olmo 3 32B, Gemma 4 31B, Muse Glimmer 30B, Qwen4-35B-A3B) is a decoder-only stack of residual blocks; if you can draw that block, count its parameters and estimate its FLOPs, you can size your model, your data and your GPU budget before you write a training script.

## Learning goals

- You can draw the 2017 encoder-decoder Transformer and say what each of its three attention types does.
- You can explain the difference between encoder-only, encoder-decoder and decoder-only models, and give four reasons decoder-only won for LLMs.
- You can write a pre-norm decoder block in PyTorch and explain why pre-norm trains more stably than post-norm.
- You can trace the full forward pass from token IDs to loss, with the tensor shape at every step.
- You can count the parameters of a real model (e.g. Qwen3-32B) from its config, and explain when the $12 L d^2$ shortcut is wrong.
- You can estimate FLOPs per token ($\approx 2N$ forward, $\approx 6N$ training) and turn that into a training budget in GPU-days.

## Watch first

- [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY) — Andrej Karpathy, ~1 h 56 min. The best single video for this lesson: watch how the block is built up one piece at a time (self-attention, multi-head, MLP, residuals, LayerNorm) and how each addition lowers the validation loss.
- [Transformers, the tech behind LLMs | Deep Learning Chapter 5](https://www.youtube.com/watch?v=wjZofJX0v4M) — 3Blue1Brown, ~27 min. Visual intuition for embeddings, the unembedding matrix and where the parameters of GPT-3 live.
- [Stanford CS336 Lang. Modeling from Scratch | Spring 2025 | Lec. 3: Architectures, Hyperparameters](https://www.youtube.com/watch?v=ptFiH_bHnJw) — Tatsunori Hashimoto, Stanford Online, ~87 min. A survey of what real LLMs chose: pre-norm vs post-norm, RMSNorm, MLP ratios, head dims, depth/width. Watch the first half for this lesson; the rest previews M10.
- [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) — Andrej Karpathy, ~4 h. Watch the first 82 minutes (Section 1): loading GPT-2 weights, the forward pass and loss, overfitting one batch, weight tying (1:06) and the std-0.02 / residual-scaling init (1:13).
- [Attention is all you need (Transformer) - Model explanation (including math), Inference and Training](https://www.youtube.com/watch?v=bCz4OMemCcA) — Umar Jamil, ~58 min. A slow, careful walk through the original encoder-decoder, including cross-attention and how training differs from inference.

## The 2017 Transformer

### The problem it solved

The Transformer was introduced by Vaswani et al. in "Attention Is All You Need" (2017) for machine translation: read a German sentence, write an English one. Before it, the best systems were recurrent networks (RNNs/LSTMs) with attention bolted on. An RNN must process token $t$ after token $t-1$, so a 1,000-token sentence needs 1,000 sequential steps, and information from token 1 reaches token 1,000 only through 999 nonlinear updates. The Transformer removed recurrence entirely: every token looks at every other token in one attention step (see M06), and all positions are computed in parallel. That parallelism is what made it possible to train on GPUs at scale, and it is the reason the architecture survived when its original task (translation) stopped being the point.

### Encoder, decoder and three kinds of attention

The original model has two stacks.

- The **encoder** reads the source sentence. Each of its $N = 6$ layers has (1) bidirectional self-attention, where every source token can attend to every other source token, and (2) a position-wise feed-forward network (FFN, also called the MLP). Its output is one vector per source token.
- The **decoder** writes the target sentence one token at a time. Each of its 6 layers has (1) **causal (masked) self-attention** over the target tokens produced so far, (2) **cross-attention**, where queries come from the decoder and keys/values come from the encoder output, and (3) an FFN.

So there are three attention types: encoder self-attention (bidirectional), decoder self-attention (causal) and decoder-to-encoder cross-attention. Each sub-layer is wrapped in a residual connection followed by LayerNorm: $x \leftarrow \mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))$. This is **post-norm**, and we will see below why modern LLMs moved the norm.

```mermaid
flowchart LR
  S[source tokens] --> SE[embed + sinusoidal pos] --> E1["Encoder x6: self-attn (bidirectional) + FFN"]
  T[target tokens so far] --> TE[embed + sinusoidal pos] --> D1["Decoder x6: causal self-attn + cross-attn + FFN"]
  E1 -- "keys, values" --> D1
  D1 --> L[linear + softmax over vocab] --> Y[next target token]
```

### Shapes and hyperparameters of the original model

The base model used $d_{\text{model}} = 512$ (the width of every token vector), $h = 8$ heads of size $d_k = d_v = 64$, an FFN inner size $d_{ff} = 2048 = 4 d_{\text{model}}$, 6 encoder and 6 decoder layers, sinusoidal position encodings (see M08), and a shared source/target vocabulary of about 37k byte-pair tokens for English-German. It had about 65M parameters; the "big" model ($d_{\text{model}} = 1024$, $d_{ff} = 4096$, 16 heads) had about 213M and reached 28.4 BLEU on WMT 2014 English-German. Two details from this paper are still in every LLM: the $4\times$ FFN expansion (modern SwiGLU MLPs use about $\tfrac{8}{3}\times$ to keep the same parameter count, see M10) and the $1/\sqrt{d_k}$ scaling inside attention (M06).

## Encoder-only, encoder-decoder and decoder-only

### Three families

After 2017 the two halves were split apart and each became a model family.

| Family | Attention pattern | Pretraining objective | Classic example | Still used in 2026 for |
|---|---|---|---|---|
| Encoder-only | bidirectional | masked language modeling (MLM): predict ~15% of tokens that were masked | BERT (2018): 110M base, 340M large | embeddings, retrieval, classifiers (e.g. ModernBERT, 2024; FineWeb-Edu's quality classifier is a classification head on Snowflake-arctic-embed) |
| Encoder-decoder | bidirectional encoder + causal decoder with cross-attention | span corruption: replace spans of the input with sentinel tokens, decoder writes the missing spans | T5 (2019), up to 11B | some translation, speech and efficiency-focused models (e.g. T5Gemma, 2025, adapted from decoder-only Gemma) |
| Decoder-only | causal | next-token prediction on all tokens | GPT-2 (2019), GPT-3 (2020, 175B) | essentially every general-purpose LLM: Llama 3/4, Qwen3 to Qwen4, DeepSeek-V3/V4, Gemma 3/4, OLMo 2/3, gpt-oss |

The difference is almost entirely the **attention mask** and the **objective**. A decoder-only model is just the Transformer decoder with the cross-attention sub-layer deleted: causal self-attention + MLP, repeated $L$ times.

```mermaid
flowchart TB
  subgraph Encoder-only
    A1[all tokens see all tokens] --> A2[predict masked tokens]
  end
  subgraph Encoder-decoder
    B1[encoder: input sees input] --> B2[decoder: causal + cross-attn to encoder] --> B3[predict output tokens]
  end
  subgraph Decoder-only
    C1[token t sees tokens 1..t] --> C2[predict token t+1 at every position]
  end
```

### Why decoder-only won for LLMs

There is no single theorem; there are several practical reasons that compound at scale.

1. **Every token is a training example.** With next-token prediction, a sequence of $T$ tokens gives $T$ prediction targets (well, $T-1$). BERT's MLM predicts only the ~15% masked tokens, so for the same compute it gets far fewer supervised predictions per sequence. T5's span corruption also predicts only a fraction of tokens.
2. **One objective covers every task.** Translation, question answering, code and chat are all "continue this text". GPT-3 (Brown et al., 2020) showed that a large enough decoder-only model does tasks from a prompt with a few examples (in-context learning), with no task-specific head or fine-tuning.
3. **Zero-shot evidence.** Wang et al. (2022) trained 5B-parameter causal decoders, non-causal decoders and encoder-decoders on more than 170B tokens with two objectives. Causal decoder-only models with plain language modeling showed the strongest zero-shot generalization after purely self-supervised pretraining. Non-causal models (encoder-decoders and prefix LMs) trained with MLM did best only after an extra multitask fine-tuning stage. For a general model that is prompted rather than fine-tuned per task, the decoder-only result is the one that matters.
4. **Generation is cheap and simple.** Causal attention means the keys and values of past tokens never change, so they can be cached (the KV cache, see M18). One stack, one cache, one sampling loop. An encoder-decoder needs two stacks, two kinds of attention and a split between "input" and "output" that chat and agents do not naturally have (a multi-turn conversation is one long stream where yesterday's output is today's input).
5. **Engineering gravity.** Once GPT-style models worked, every kernel (FlashAttention), parallelism scheme, inference server and RL pipeline was optimized for one homogeneous stack of identical blocks. A new architecture must now beat not just the old model but its whole tooling ecosystem.

What decoder-only gives up: a token cannot see the tokens to its right. For a classifier or an embedding model, bidirectional context is better, which is why encoders survive in retrieval and data-filtering pipelines (you will use one in D05).

### A 2026 twist: causal encoder-decoders

In 2026 the encoder-decoder split came back, but inside a decoder-only model. The idea starts with YOCO ([Sun et al., 2024](https://arxiv.org/abs/2405.05254)). A lower "self-decoder" builds one global KV cache. An upper "cross-decoder" attends to that cache instead of making its own. DeepSeek-V4.1-Flash (Sep 2026) ships a refined version. It calls it a **Causal Encoder-Decoder (CED)**. Of its 40 layers, the bottom 20 are a causal encoder. In the top 20 decoder layers, the global keys and values (the ones that cover the whole context) are projected from the encoder's last hidden state $H_{L/2}$ with per-layer weights. They are not computed from the layer's own input. The decoder layers also have sliding-window attention (attention to only the last few tokens), and that local KV still comes from each layer's own input.

Every layer is still causal, and the model still generates left to right. So it keeps the main decoder-only advantages above. What changes is the cost of **prefill**: the step that reads the whole prompt before the first output token. The decoder's global KV for the prompt depends only on the encoder output, so prefill runs only the bottom 20 layers over the prompt. It also replays the last sliding-window's worth of prompt tokens through the decoder, to rebuild the decoder's local KV. DeepSeek reports 8B active parameters per token in prefill and 16B in decode, so prefill compute is nearly halved, with performance "comparable to the baseline". For FLOP accounting (the $2N$ rule is derived below, with $N$ the active parameters): generated tokens still cost $2N$ forward, but prompt tokens cost about $2 \cdot N/2$. Agent workloads read far more tokens than they write, so this saving is large. Note the difference from 2017: the split is by **depth**, not by input versus output. Every token, prompt or generated, enters the encoder layers, so a multi-turn conversation is still one stream.

## Anatomy of a decoder block

### The two sub-layers

A modern decoder block has two sub-layers, each with a norm and a residual connection.

$$
\begin{aligned}
h &= x + \mathrm{Attn}\big(\mathrm{Norm}_1(x)\big) \\
x' &= h + \mathrm{MLP}\big(\mathrm{Norm}_2(h)\big)
\end{aligned}
$$

Symbols: $x \in \mathbb{R}^{T \times d}$ is the input to the block ($T$ tokens, each a $d$-dimensional vector, $d = d_{\text{model}}$); $\mathrm{Attn}$ is causal multi-head self-attention from M06 (it mixes information **across tokens**); $\mathrm{MLP}$ is applied to each token independently (it transforms information **within a token**); $\mathrm{Norm}$ is LayerNorm or RMSNorm (M04); $x'$ is the block output, same shape as $x$.

A useful mental model: attention is "communication" between positions, the MLP is "computation" at each position. Roughly two thirds of the parameters of a dense LLM live in the MLPs.

The classic GPT-2 MLP is $\mathrm{MLP}(u) = W_2\, \mathrm{GELU}(W_1 u)$ with $W_1 \in \mathbb{R}^{4d \times d}$ and $W_2 \in \mathbb{R}^{d \times 4d}$. Modern LLMs use a gated MLP (SwiGLU): $W_2\,(\mathrm{SiLU}(W_1 u) \odot W_3 u)$, three matrices instead of two. The details (SwiGLU, RMSNorm, QK-norm, no biases) are M10's subject; here we only need the shape of the block.

### The residual stream

Read the equations again: the block never overwrites $x$, it **adds** to it. Stack $L$ blocks and the final hidden state is

$$
x_L = x_0 + \sum_{\ell=1}^{L} \big(\mathrm{Attn}_\ell(\cdot) + \mathrm{MLP}_\ell(\cdot)\big),
$$

where $x_0$ is the token embedding. Anthropic's "A Mathematical Framework for Transformer Circuits" (2021) calls this running sum the **residual stream**: a $d$-dimensional channel that every layer reads from (through its norm and input projections) and writes to (through its output projection). Two consequences matter for building models:

- **Gradients have a highway.** $\partial x_L / \partial x_\ell = I + (\text{terms through later sub-layers})$. The identity term means the loss gradient reaches layer 1 without being multiplied by $L$ Jacobians, which is why 64- or 126-layer models train at all.
- **The stream grows.** Each layer adds a vector, so the norm of $x_\ell$ tends to grow with depth. GPT-2 counteracts this at initialization by scaling the init of each residual output projection by $1/\sqrt{2L}$ (two residual writes per block); you will see this in Karpathy's GPT-2 video and in the lab.

The single $d$-wide sum $x + F(x)$ was the residual of every major released model from 2017 to 2025. In 2026 three labs shipped **widened or learned residual streams**: DeepSeek-V4 (April 2026) uses manifold-constrained hyper-connections (mHC), which keep $n = 4$ parallel streams mixed by a learned doubly-stochastic matrix so the identity path survives; Qwen's Qwen3.8-Next/Qwen4 design uses a 4-branch Gated Residual; Kimi K3 uses Attention Residuals, where each layer attends over earlier layers' outputs. The block's inner structure in this lesson does not change; M04 covers these designs. The default for a first 30B model is still the plain residual sum.

### Pre-norm vs post-norm

Where you put the norm decides whether the identity highway exists.

- **Post-norm** (2017 Transformer, BERT): $x' = \mathrm{Norm}(x + F(x))$. The norm sits **on** the residual path, so every layer rescales the whole stream. The gradient to early layers passes through $L$ norm Jacobians.
- **Pre-norm** (GPT-2 onward, Llama, Qwen, DeepSeek, gpt-oss): $x' = x + F(\mathrm{Norm}(x))$. The norm only touches the **input of the branch**; the residual path is a clean sum.

Xiong et al. (2020) analyzed this with mean-field theory: in post-norm Transformers, the expected gradients of the parameters near the output layer are large at initialization, so training is unstable without a careful learning-rate warmup. With pre-norm, gradients are well-behaved at initialization, and they could train without warmup. In practice, pre-norm is the default because it lets you train deep models with large learning rates without losing runs. Liu et al. (2020) report that post-norm often reaches slightly better final quality when it does train stably, which is why people keep looking for hybrids.

Pre-norm has a cost: because the stream is never normalized, its scale grows with depth (Xiong et al. show this in their analysis), so you add a **final norm** after the last block, before the output projection. The final norm gives the LM head an input of fixed scale, whatever the depth and however the stream drifts during training. Forgetting it is a silent bug: with a small init (std 0.02) the stream starts small, so the first loss still looks like $\ln V$ and a tiny model still trains, but your model is no longer the architecture whose hyperparameters you copied.

Three variants used in 2024-2026 frontier models:

| Placement | Formula | Used by |
|---|---|---|
| Pre-norm | $x + F(\mathrm{Norm}(x))$ | GPT-2/3, Llama 3/4, Qwen3, DeepSeek-V3, gpt-oss |
| "Sandwich" (pre + post) | $x + \mathrm{Norm}_{\text{post}}(F(\mathrm{Norm}_{\text{pre}}(x)))$ | Gemma 2 and Gemma 3 |
| Reordered / output norm | $x + \mathrm{Norm}(F(x))$ | OLMo 2, together with QK-norm |

OLMo 2 reports that neither the reordered norm nor QK-norm helped much alone, but together they reduced the growth and spikiness of the gradient norm. Note that the OLMo 2 variant still keeps the residual path clean: the norm is on the branch output, not on the sum. That is the real lesson: **keep normalization off the residual highway**.

### Code: one pre-norm decoder block

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """Pre-norm decoder block: causal self-attention + MLP, each with a residual."""

    def __init__(self, d: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)  # fused Q, K, V projections
        self.proj = nn.Linear(d, d, bias=False)      # attention output projection
        self.norm2 = nn.RMSNorm(d)
        self.up = nn.Linear(d, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, d)
        B, T, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).split(d, dim=-1)
        # (B, T, d) -> (B, n_heads, T, d_head)
        q, k, v = (t.view(B, T, self.n_heads, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, d))       # residual 1
        x = x + self.down(F.gelu(self.up(self.norm2(x))))           # residual 2
        return x
```

This is deliberately the GPT-2 shape (MHA, GELU MLP) with RMSNorm; position information (RoPE) is added in M08 and GQA in M09. The lab builds the modern version.

## The full forward pass

### Step by step with shapes

Let $B$ be the batch size, $T$ the sequence length, $d$ the model width, $V$ the vocabulary size and $L$ the number of blocks.

1. **Tokens.** Integer IDs `idx` of shape $(B, T)$, produced by the tokenizer (M05).
2. **Embedding.** Look up rows of the embedding matrix $E \in \mathbb{R}^{V \times d}$: $x_0 = E[\text{idx}]$, shape $(B, T, d)$. This is a gather, not a matrix multiply: it costs memory bandwidth, essentially zero FLOPs. GPT-2 also adds a learned position embedding here; RoPE models add nothing here and instead rotate $q$ and $k$ inside attention (M08).
3. **$L$ blocks.** $x_\ell = \mathrm{Block}_\ell(x_{\ell-1})$, shape stays $(B, T, d)$.
4. **Final norm.** $\hat{x} = \mathrm{Norm}_f(x_L)$, required in pre-norm models.
5. **Logits.** $z = \hat{x}\, W_U^\top$ with the unembedding (output head, "LM head") $W_U \in \mathbb{R}^{V \times d}$; shape $(B, T, V)$. Entry $z_{b,t,v}$ is the unnormalized log-probability that token $v$ comes after position $t$.
6. **Loss.** Shift by one: the prediction at position $t$ is scored against the token at $t+1$ (teacher forcing, M05). With $p = \mathrm{softmax}(z)$,

$$
\mathcal{L} = -\frac{1}{B(T-1)} \sum_{b=1}^{B} \sum_{t=1}^{T-1} \log p_{b,t}\big(\text{idx}_{b,t+1}\big).
$$

At initialization a well-built model should output nearly uniform probabilities, so the loss should start near $\ln V$: about $\ln 50257 \approx 10.8$ nats for GPT-2's vocabulary and $\ln 151936 \approx 11.9$ nats for Qwen3's. If your first loss is far above that, your init or your output scaling is wrong.

### Code: the whole model

```python
class GPT(nn.Module):
    def __init__(self, V: int, d: int, L: int, n_heads: int, tie: bool = True) -> None:
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.blocks = nn.ModuleList(Block(d, n_heads, 4 * d) for _ in range(L))
        self.norm_f = nn.RMSNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        if tie:
            self.head.weight = self.emb.weight  # weight tying: W_U = E
        for p in self.parameters():             # GPT-2 style init; nn.Embedding's default std=1
            if p.dim() == 2:                    # would make the first loss far above ln V
                nn.init.normal_(p, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.emb(idx)                       # (B, T, d)
        for blk in self.blocks:
            x = blk(x)                          # (B, T, d)
        logits = self.head(self.norm_f(x))      # (B, T, V)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())
        return logits, loss

# targets are idx shifted left by one: x = data[:, :-1], y = data[:, 1:]
```

### Weight tying and the output head

**Weight tying** sets $W_U = E$: the same matrix maps tokens to vectors and vectors to token scores. It saves $V d$ parameters and, at small scale, slightly improves quality because rare tokens' embeddings get gradient from the output side too. GPT-2 ties. At large scale the saved parameters are a small fraction, and labs usually untie: Qwen3 ties for 0.6B, 1.7B and 4B but not for 8B, 14B and 32B; Llama 3 8B and 70B do not tie; SmolLM3-3B ties. Exceptions near 30B: Gemma 3 27B and [Granite 4.1 30B](https://huggingface.co/ibm-granite/granite-4.1-30b) (Apr 2026) tie. Why untie at scale? [Lopardo et al. (Mar 2026)](https://arxiv.org/abs/2603.26663) find that a tied matrix is shaped mainly for output prediction, because output gradients dominate early in training, and that this weakens the early layers (tied vs untied OLMo-1B runs, checked on Pythia and Qwen3).

Tying also locks in **embedding scaling**: constant multipliers on the embedding or the logits (Gemma multiplies embeddings by $\sqrt{d}$, M04). Tied models can use them, but must keep them as explicit constants. Granite 4.1 30B's config multiplies embeddings by 12, residual branches by 0.175 and divides logits by 16. A constant on an untied matrix can be folded into its weights, but one tied matrix cannot absorb both $\times 12$ on input and $\div 16$ on output. [Granite 4.2 30B](https://huggingface.co/ibm-granite/granite-4.2-30b) (Aug 2026), post-trained from the same 4.1 base, ships untied with all three multipliers at 1.0 (IBM gives no reason).

The output head is expensive in **memory** as well as compute. The logits tensor has $B \cdot T \cdot V$ entries: for one 4,096-token sequence with $V = 151{,}936$ that is $6.2 \times 10^8$ numbers, about 1.2 GB in bf16 and 2.5 GB in fp32, before the backward pass stores anything. This is why production trainers fuse the head with the cross-entropy and compute it in chunks without ever materializing full logits.

## Counting parameters

### Derivation of $12 L d^2$

Take the GPT-2/GPT-3 block: multi-head attention where $n_h \cdot d_h = d$, and a 2-matrix MLP with $d_{ff} = 4d$. Ignore biases and norm weights (they are $O(d)$, negligible next to $O(d^2)$).

- Attention: $W_Q, W_K, W_V, W_O$, each $d \times d$: $4d^2$.
- MLP: $W_1$ ($d \times 4d$) and $W_2$ ($4d \times d$): $8d^2$.
- Per block: $12 d^2$. For $L$ blocks: $N_{\text{non-emb}} \approx 12 L d^2$.

Add embeddings: $V d$ for the input, plus another $V d$ if untied, plus $T_{\max} d$ for learned absolute positions.

Check on GPT-2 small ($L = 12$, $d = 768$, $V = 50257$, context 1,024): $12 \cdot 12 \cdot 768^2 = 84.9$M, token embeddings $50257 \cdot 768 = 38.6$M, position embeddings $1024 \cdot 768 = 0.8$M; total 124.3M, matching the famous "124M" (the exact count with biases and LayerNorms is 124.4M). Check on GPT-3 ($L = 96$, $d = 12288$): $12 \cdot 96 \cdot 12288^2 = 173.9$B, i.e. "175B" once embeddings are added.

### The general formula for modern blocks

$12Ld^2$ bakes in two assumptions that 2025 models break: full multi-head attention (every head has its own K and V) and a 2-matrix MLP at $4d$. The general count per block, with $n_h$ query heads, $n_{kv}$ key/value heads (GQA, M09), head size $d_h$, and a SwiGLU MLP of inner size $d_{ff}$:

$$
N_{\text{block}} = \underbrace{d\, n_h d_h}_{W_Q} + \underbrace{2\, d\, n_{kv} d_h}_{W_K,\,W_V} + \underbrace{n_h d_h\, d}_{W_O} + \underbrace{3\, d\, d_{ff}}_{\text{gate, up, down}} + \underbrace{2d}_{\text{norms}}
$$

$$
N = L \cdot N_{\text{block}} + V d\,(1 \text{ if tied else } 2) + d_{\text{final norm}}.
$$

```python
def count_params(L, d, n_h, n_kv, d_h, d_ff, V, tied):
    attn = d * n_h * d_h + 2 * d * n_kv * d_h + n_h * d_h * d
    mlp = 3 * d * d_ff
    block = attn + mlp + 2 * d          # + tiny QK-norm weights if present
    return L * block + V * d * (1 if tied else 2) + d

print(count_params(64, 5120, 64, 8, 128, 25600, 151936, tied=False) / 1e9)  # 32.76
```

### Worked example: Qwen3-32B

From the Hugging Face config of Qwen3-32B: $L = 64$, $d = 5120$, $n_h = 64$ query heads, $n_{kv} = 8$ KV heads, $d_h = 128$, $d_{ff} = 25600$, $V = 151936$, untied embeddings.

- $W_Q$: $5120 \times 8192 = 41.9$M (note $n_h d_h = 8192 > d = 5120$: the attention width is larger than the model width).
- $W_K, W_V$: $2 \times 5120 \times 1024 = 10.5$M (GQA: only 8 KV heads).
- $W_O$: $8192 \times 5120 = 41.9$M. Attention total: 94.4M.
- SwiGLU MLP: $3 \times 5120 \times 25600 = 393.2$M.
- Per block: 487.6M. Times 64 blocks: **31.2B** non-embedding.
- Embeddings: $151936 \times 5120 = 0.78$B, times 2 for untied: **1.56B**.
- Total: **32.8B**, which matches Qwen's published 32.8B total and 31.2B non-embedding.

The shortcut $12 L d^2 = 12 \cdot 64 \cdot 5120^2 = 20.1$B is about 35% too low, because the MLP is $5\times$ wide with three matrices ($15 d^2$ instead of $8 d^2$) and attention is $3.6d^2$ instead of $4d^2$. Use the shortcut for GPT-style mental math; use the general formula for real configs. The same function gives 8.03B for Llama 3 8B and 70.6B for Llama 3 70B, matching their names.

### Worked example: what does "32B" count?

Run `count_params` on the [config](https://huggingface.co/IFM/K2-Horizon-32B) of K2-Horizon-32B (MBZUAI IFM, Sep 2026, a fully open dense model): $L = 64$, $d = 5120$, 64 query / 8 KV heads of size 128, $d_{ff} = 26624$, $V = 250{,}624$, untied. The blocks give **32.21B**. The two embedding tables give $2 \times 250{,}624 \times 5120 = 2.57$B. The total, 34,779,304,960, is exactly the count Hugging Face reads from the checkpoint. The model card confirms that the name "excludes the input embedding and output (LM head) layers" (32.2B without, 34.8B with). Qwen3-32B is named by its total (32.8B). With a 250k vocabulary, untied, the gap is 7%. Check which number a name uses before you compare models or put it into $6N$.

2026 releases add two more kinds of parameters that names often leave out:

- **Multi-token prediction (MTP) modules.** An extra block after the main stack predicts token $t+2$ and adds a weighted loss term (M19). DeepSeek-V3's 685B checkpoint is "671B of the Main Model weights" plus "14B of the Multi-Token Prediction (MTP) Module weights" ([model card](https://huggingface.co/deepseek-ai/DeepSeek-V3)). In training the module runs on every token, so its FLOPs add to $6N$; at inference it can be discarded or used as a drafter.
- **Extra lookup tables.** [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Dec 2026) is "35B with 3B activated, plus 20B n-gram embedding and 2B MTP", and its checkpoint holds about 56.8B parameters. N-gram tables are a gather, like the token embedding: they add stored parameters but almost no FLOPs, and Qwen says they need no extra accelerator memory (M11).

Rule: count from `config.json`, and say which count you mean (total, non-embedding, active, with or without MTP).

## FLOPs per token: 2N forward, 6N training

### Forward: 2 FLOPs per parameter

A linear layer $y = W u$ with $W \in \mathbb{R}^{m \times n}$ does $m n$ multiplies and $m n$ adds per token: $2mn$ FLOPs (floating-point operations), i.e. **2 FLOPs per weight**. Almost all the parameters of a Transformer are in such matrices and each is used once per token, so

$$
C_{\text{forward}} \approx 2N \text{ FLOPs per token}.
$$

Two refinements. (1) The input embedding is a lookup, not a matmul, so strictly $N$ here excludes it. The output head is a real matmul ($2Vd$ FLOPs per token) and does count. (Kaplan et al., 2020, list the head's $2 d V$ FLOPs in their Table 1 but leave them, with all embedding parameters, out of their non-embedding $N$ and their total.) (2) Attention scores add FLOPs that are not attached to any parameter: per layer, $q k^\top$ costs $2 T d_{\text{attn}}$ and multiplying by $V$ costs another $2 T d_{\text{attn}}$ per token for a query that sees $T$ keys, where $d_{\text{attn}} = n_h d_h$. With a causal mask a token sees on average $T/2$ keys, so the attention term is about $2 L\, T\, d_{\text{attn}}$ per token forward. This is the same number as the term in Kaplan et al.'s Table 1 (they count only $qk^\top$, over the full context):

$$
C_{\text{forward}} \approx 2N + 2 L\, T\, d_{\text{attn}}.
$$

### Backward: twice the forward

For each matmul $y = W u$ the backward pass computes two products of the same size as the forward one: the gradient with respect to the input, $\partial \mathcal{L}/\partial u = W^\top \partial \mathcal{L}/\partial y$ (needed to keep backpropagating), and the gradient with respect to the weight, $\partial \mathcal{L}/\partial W = (\partial \mathcal{L}/\partial y)\, u^\top$ (needed for the update). That is $2 \times 2N = 4N$. Total:

$$
C_{\text{train}} \approx 6N \text{ FLOPs per token}, \qquad C_{\text{total}} \approx 6 N D
$$

for $D$ training tokens. If you use full activation recomputation (re-running the forward during backward to save memory, M13), the hardware actually does about $8N$ per token, but MFU (model FLOPs utilization) is still reported with $6N$ so that numbers are comparable.

For a **mixture-of-experts** model (M11), each token passes through only a few experts, so $N$ in $2N$ and $6N$ is the **active** parameter count, not the total. Qwen3.6-35B-A3B and Qwen4-35B-A3B (2026) store about 35B parameters (Qwen4 adds 20B of N-gram embedding tables on top, M11) but activate about 3B per token: per token they cost about as much compute as a 3B dense model, while they need the memory of a 35B one. That trade is why many 2026 open releases at the learner's size are MoE (M11). A same-data test at this size: in [K2-Horizon](https://arxiv.org/abs/2611.21003) (Nov 2026) a 36B-A4B MoE (which also routes the attention value projections, "MoVA") "nearly matches a 32B dense model trained on the same data, with one-seventh the active parameters". At the end of pretraining (1.1M steps) the dense model still leads by 1.2-3.7 points on MMLU, GSM8K, HellaSwag and HumanEval. The block skeleton and the counting method in this lesson stay the same.

### When the attention term matters

For Qwen3-32B ($N \approx 32.8$B, $L = 64$, $d_{\text{attn}} = 8192$), $2N \approx 65.5$ GFLOPs per token. The attention term $2 L T d_{\text{attn}}$ is:

| Context $T$ | Attention FLOPs/token (forward) | Fraction of $2N$ |
|---|---|---|
| 4,096 | 4.3 GFLOPs | 7% |
| 32,768 | 34.4 GFLOPs | 52% |
| 131,072 | 137 GFLOPs | 210% |

At the 4k sequences used for most of pretraining, $6N$ is a fine estimate. In long-context stages (M08, M14) attention dominates and $6N$ badly underestimates the cost, which is one reason long-context training is done for only a few percent of tokens, and one motivation for the efficient attention in M09.

### Worked example: training budget for a 32B model

- **Chinchilla-optimal.** Hoffmann et al. (2022) found compute-optimal training uses about 20 tokens per parameter. For a 32B model: $D = 640$B tokens and $C = 6 \cdot 32 \times 10^9 \cdot 640 \times 10^9 = 1.23 \times 10^{23}$ FLOPs.
- **What labs actually do.** Qwen3 pretrained its models on about 36T tokens. For Qwen3-32B that is about 1,100 tokens per parameter, far past Chinchilla, because a smaller model trained longer is cheaper to serve (M12 covers why). Our estimate (Qwen did not publish it): $C \approx 6 \cdot 32.8 \times 10^9 \cdot 36 \times 10^{12} \approx 7.1 \times 10^{24}$ FLOPs.
- **Sanity check against a published number.** Llama 3 405B on 15.6T tokens: $6 \cdot 405 \times 10^9 \cdot 15.6 \times 10^{12} = 3.79 \times 10^{25}$, and Meta reports $3.8 \times 10^{25}$ FLOPs. The formula works.
- **GPU-days.** An H100 SXM has a peak of about 989 TFLOP/s for dense bf16. At 40% MFU, 2,048 H100s deliver $2048 \cdot 989 \times 10^{12} \cdot 0.4 \approx 8.1 \times 10^{17}$ FLOP/s. The 36T-token run takes $7.1 \times 10^{24} / 8.1 \times 10^{17} \approx 8.7 \times 10^6$ s, about **101 days**. The Chinchilla-optimal run takes under 2 days on the same cluster.

## Training a tiny GPT end to end

Everything above fits in about 200 lines of PyTorch, and you should write them once yourself. The loop is:

1. Tokenize a text corpus into one long array of IDs (byte-level is fine for a tiny model).
2. Sample random windows of $T+1$ tokens; inputs are the first $T$, targets the last $T$.
3. Forward, cross-entropy loss, `loss.backward()`, clip the global gradient norm (e.g. to 1.0), AdamW step with a warmup + decay schedule (M02, M12), zero gradients.
4. Every few hundred steps, measure validation loss and sample some text.

What to expect on a laptop CPU or a single GPU with a model of a few million parameters on a few MB of text: loss starts near $\ln V$, drops fast as the model learns character and word frequencies (this is the bigram stage from M05), then slowly as it learns longer-range structure; samples go from noise to plausible words to locally grammatical text. If validation loss rises while training loss falls, you are overfitting a tiny dataset: that is fine for a lab and not something you will see in a single-epoch pretraining run.

Debug checklist, in the order that catches most bugs: initial loss $\approx \ln V$; the model can overfit a single batch to near-zero loss; changing token $t+1$ in the input does not change the logits at positions $\le t$ (tests the causal mask); parameter count matches your formula.

## How frontier labs do it

- **Everyone ships the same skeleton.** Llama 3 (2024), Qwen3 (2025), DeepSeek-V3 (2024), Gemma 3 (2025), OLMo 2 (2025), gpt-oss (2025) and Kimi K2 (2025) are all decoder-only stacks with RMSNorm kept off the residual path. The differences are inside the block (GQA vs MLA, dense vs MoE MLP, sliding-window layers) and are covered in M09-M11.
- **2026: still decoder-only, but the blocks are no longer identical.** Most 2026 open models interleave layer types in a fixed pattern: Qwen3.5/3.6 (Feb/Apr 2026, [model card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)) and [Qwen4](https://github.com/QwenLM/Qwen4) (Dec 2026) repeat 3 Gated DeltaNet (linear-attention) layers then 1 attention layer; Gemma 4 (2026) and Muse Glimmer 30B (Meta, Aug 2026) mix sliding-window and global attention layers; [DeepSeek-V4](https://arxiv.org/abs/2606.19348) (Apr 2026) interleaves two kinds of compressed attention. Each layer is still a causal token mixer + MLP with pre-norm residuals, and the forward pass, loss and $6N$ accounting of this lesson apply unchanged. What changed is the token mixer (M09) and, at the frontier, the residual stream (see "The residual stream").
- **Shapes of real 30-40B dense models.** Qwen3-32B: 64 layers, $d = 5120$, 64 query / 8 KV heads of size 128, $d_{ff} = 25600$, vocab 151,936, untied (config). OLMo 2 32B: 64 layers, $d = 5120$, 40 query / 8 KV heads, $d_{ff} = 27648$, vocab 100,352 (config and paper). Gemma 3 27B: 62 layers, $d = 5376$, 32 query / 16 KV heads of size 128, $d_{ff} = 21504$, vocab 262,208 (config). Gemma 4 31B (2026): 60 layers ([model card](https://gemma.ai/models/gemma-4/model-card/)). K2-Horizon-32B (Sep 2026): 64 layers, $d = 5120$, 64 query / 8 KV heads, $d_{ff} = 26624$, vocab 250,624, untied (config); its report says it copies Qwen3-32B's depth, width and heads. [Muse Glimmer 30B](https://arxiv.org/abs/2610.24628) (Aug 2026; report Oct 2026): 52 layers, $d = 6656$, 32 query / 2 KV heads of size 128, SwiGLU $d_{ff} = 19968$, vocab 202,048 (paper). Note the depth: about 50-64 layers at $d \approx 5$-7k. Llama 3 70B uses 80 layers at $d = 8192$; Llama 3 405B uses 126 layers at $d = 16384$.
- **Norm placement is still being tuned.** Qwen3 states RMSNorm with pre-normalization plus QK-norm and removed the QKV biases of Qwen2. Gemma 3 uses both pre-norm and post-norm with RMSNorm and replaced Gemma 2's logit soft-capping with QK-norm. OLMo 2 moved to output norms on each sub-layer plus QK-norm and added a z-loss term on the output softmax, all for stability.
- **Decoder-only for chat, encoders in the data pipeline.** FineWeb-Edu's educational-quality classifier is a regression head on Snowflake-arctic-embed, an encoder. Google's Encoder-Decoder Gemma work (Zhang et al., 2025; released as T5Gemma) adapts decoder-only Gemma checkpoints into encoder-decoders and reports a better quality/efficiency trade-off after fine-tuning; it is a reminder that "decoder-only won" is about general pretrained models, not every deployment.
- **Encoder-decoder by depth, for cheap prefill (2026).** [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) (Sep 2026; 552B-backbone multimodal MoE, 45T pretraining tokens, 1M context) splits its 40 causal layers into a 20-layer encoder and a 20-layer decoder whose global KV comes from the encoder output (see "A 2026 twist: causal encoder-decoders"). Prefill activates 8B parameters per token, decode 16B. Every layer is causal and the model still generates autoregressively. The lesson for a builder: when long agent prompts dominate your serving cost, layer layout can cut prefill FLOPs without leaving the decoder-only family.
- **Depth vs width (2026).** At 30-40B the aspect ratio $d/L$ is about 64-128: Granite 4.1 30B 64, Qwen3-32B, OLMo 2 32B and K2-Horizon-32B 80, Muse Glimmer 30B 128. [DepthBench](https://arxiv.org/abs/2609.32534) (Sep 2026) held size and recipe fixed (400M models, checked at 1.6B) and swept $d/L$ from 76 down to 9.1. A standard pre-norm stack gained little and could get worse as it got deeper and narrower; hyper-connections (HC) and full Attention Residuals kept improving. Depth also costs at fixed $N$: $12Ld^2$ stays put, but terms in $Ld$ grow. From $d/L = 76$ to 9.1, their 400M models went from about 3.0 to 4.4 TFLOPs of prefill per 4K-token sequence, with over 2x the KV cache. For a plain pre-norm 30B, copy a proven shape; go deeper only with a residual design that uses depth ("The residual stream").
- **Parameter counts need a footnote (2026).** Names mix conventions: K2-Horizon-32B is named by its non-embedding count, Qwen3-32B by its total, and Qwen4-35B-A3B and DeepSeek-V3 list MTP modules or N-gram tables apart from the headline number. Recompute from the config (see "Worked example: what does "32B" count?").
- **Compute is quoted as $6ND$.** Llama 3's $3.8 \times 10^{25}$ FLOPs and most MFU numbers in tech reports use this approximation.

## Common mistakes and misconceptions

- "Decoder-only models use the Transformer decoder exactly as in 2017" → They use the decoder without cross-attention: causal self-attention + MLP. There is no encoder to attend to.
- "Encoder-decoder models are obsolete" → They lost as general pretrained LLMs, but encoders are still the right tool for embeddings, retrieval and quality classifiers, and adapted encoder-decoders (T5Gemma) are competitive for some fine-tuned tasks.
- "Pre-norm and post-norm differ only cosmetically" → Post-norm puts the norm on the residual path and makes early training unstable without warmup; pre-norm keeps an identity path for gradients but needs a final norm before the LM head.
- "A 32B model has $12 L d^2$ parameters" → That formula assumes full MHA and a $4d$ two-matrix MLP. For Qwen3-32B it gives 20.1B; the real count with GQA and a $5d$ SwiGLU MLP is 31.2B non-embedding, 32.8B total.
- "Training costs $2N$ FLOPs per token" → $2N$ is the forward pass. The backward pass computes input gradients and weight gradients, another $4N$, so training is $6N$ (plus about $2N$ more if you recompute activations).
- "$6N$ is accurate at any sequence length" → The attention-score term $2LTd_{\text{attn}}$ grows with context; for a 32B model at 32k tokens it is about half of $2N$.
- "The embedding lookup is a big matmul" → It is a gather with almost no FLOPs. The output head ($d \to V$) is the expensive one, both in FLOPs and in logits memory.
- "Loss starting at 50 means the model is just untrained" → An untrained but correctly initialized model starts near $\ln V$ (about 10.8 for $V = 50257$). Much higher means a bug: bad init (e.g. unit-variance embeddings feeding a tied head) or wrong output scaling.

## Lab

**L04 · Train a Tiny Modern GPT** (`labs/l04_tiny_gpt/`). You build a decoder-only model with RMSNorm, RoPE, SwiGLU and GQA, count its parameters with the general formula from this lesson, and train it with AdamW, warmup + cosine/WSD schedule and gradient clipping on a small built-in text until the loss clearly drops. This lab is shared with M10 (the modern block components) and M12 (the training recipe); do the architecture and parameter-counting parts after this lesson.

Run the reference solution's tests, then your own attempt:

```bash
uv run pytest tests/labs/test_l04_tiny_gpt.py
LAB_TARGET=exercise uv run pytest tests/labs/test_l04_tiny_gpt.py
```

## Read more

- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762) — the original encoder-decoder; read sections 3.1-3.3 and Table 3.
- [BERT (Devlin et al., 2018)](https://arxiv.org/abs/1810.04805) — the encoder-only family and the masked-LM objective.
- [T5: Exploring the Limits of Transfer Learning (Raffel et al., 2019)](https://arxiv.org/abs/1910.10683) — the encoder-decoder family, span corruption, and a large architecture/objective comparison.
- [Language Models are Few-Shot Learners (Brown et al., 2020)](https://arxiv.org/abs/2005.14165) — GPT-3; the decoder-only scaling case and in-context learning.
- [What Language Model Architecture and Pretraining Objective Work Best for Zero-Shot Generalization? (Wang et al., 2022)](https://arxiv.org/abs/2204.05832) — the controlled comparison behind "decoder-only for zero-shot".
- [On Layer Normalization in the Transformer Architecture (Xiong et al., 2020)](https://arxiv.org/abs/2002.04745) — why pre-norm trains without warmup.
- [Scaling Laws for Neural Language Models (Kaplan et al., 2020)](https://arxiv.org/abs/2001.08361) — Table 1 is the source of the $2N$ / $6N$ FLOP accounting.
- [DeepSeek-V4.1-Flash (DeepSeek-AI, Sep 2026)](https://arxiv.org/abs/2609.19969) — Section 2.2 describes the Causal Encoder-Decoder: a decoder-only model whose top half reads KV from the bottom half, nearly halving prefill compute.
- [A Mathematical Framework for Transformer Circuits (Elhage et al., 2021)](https://transformer-circuits.pub/2021/framework/index.html) — the residual-stream view of the decoder.
- [2 OLMo 2 Furious (OLMo team, 2025)](https://arxiv.org/abs/2501.00656) — a fully open 32B-scale recipe, with ablations on norm placement and QK-norm.
- [Qwen3 Technical Report (2025)](https://arxiv.org/abs/2505.09388) — Table 1 lists the dense model shapes you can check your parameter counts against.
- [nanoGPT (Karpathy)](https://github.com/karpathy/nanoGPT) — the reference minimal GPT training code that the lab follows in spirit.

## Key terms

- **Transformer** — architecture built from attention and per-token MLPs with residual connections, introduced in 2017.
- **Encoder** — stack with bidirectional self-attention that turns an input sequence into contextual vectors.
- **Decoder** — stack with causal self-attention that generates tokens left to right; in the 2017 model it also has cross-attention.
- **Cross-attention** — attention whose queries come from one sequence (decoder) and keys/values from another (encoder output).
- **Decoder-only model** — a stack of causal self-attention + MLP blocks trained with next-token prediction; the GPT family.
- **Causal encoder-decoder (CED)** — a decoder-only stack split by depth: the top layers take their global KV from the bottom layers' output, so prefill runs only the bottom half (DeepSeek-V4.1-Flash, 2026; after YOCO).
- **Masked language modeling (MLM)** — objective that hides ~15% of tokens and predicts them from both sides (BERT).
- **Span corruption** — T5's objective: replace input spans with sentinel tokens and generate the missing spans.
- **Residual stream** — the running sum of the embedding and all sub-layer outputs that every layer reads from and writes to.
- **Pre-norm** — $x + F(\mathrm{Norm}(x))$; the norm is on the branch input, keeping an identity path.
- **Post-norm** — $\mathrm{Norm}(x + F(x))$; the norm is on the residual path (2017 Transformer, BERT).
- **Final norm** — the norm applied after the last block of a pre-norm model, before the LM head.
- **LM head / unembedding** — the $d \to V$ linear map that turns hidden states into logits.
- **Weight tying** — using the same matrix for the input embedding and the LM head.
- **Non-embedding parameters** — parameters excluding the embedding (and often the LM head); the $N$ in scaling laws.
- **FLOPs per token** — floating-point operations to process one token; about $2N$ forward and $6N$ for a training step.
- **MFU (model FLOPs utilization)** — achieved model FLOP/s (counted as $6N$ per token) divided by the hardware's peak FLOP/s.
- **Teacher forcing** — training each position to predict the true next token given the true previous tokens, all positions in parallel.
