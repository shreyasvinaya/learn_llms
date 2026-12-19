# M09 · Efficient Attention and Sequence Mixers

> At 30-40B parameters, attention is where long context turns into money: the KV cache sets how many users fit on a GPU, the score computation sets prefill speed, and the choice between GQA, MLA, sliding windows, sparse attention and linear-attention hybrids is the most important architecture decision you make after "dense or MoE".

## Learning goals

- You can derive the KV-cache size of any attention variant (MHA, MQA, GQA, MLA, sliding window, hybrid) in GiB for a real model, context length and batch size.
- You can explain how MLA compresses keys and values into a latent, why it needs a decoupled RoPE key, and why at inference it behaves like MQA.
- You can explain FlashAttention's tiling and online softmax, derive the rescaling update, and say why it is exact and what versions 2-4 changed.
- You can explain how NSA and DSA *select* tokens and how DeepSeek-V4's CSA/HCA *compress* them, and say which shrink the stored KV cache and which only cut compute and bytes read.
- You can write linear attention, Mamba-2 and gated DeltaNet as recurrences on a fixed-size state and explain their recall weakness.
- You can describe the main hybrid layouts (Jamba, MiniMax-01, Qwen3-Next to Qwen4, Kimi Linear to K3.1, Ling), and use the 2026 evidence on windows, sinks and the "agentic penalty" to pick an attention design for your own 30-40B model.

## Watch first

- [How Attention Got So Efficient [GQA/MLA/DSA]](https://www.youtube.com/watch?v=Y-o545eYjXM) — Jia-Bin Huang, ~29 min. KV caching through MQA, GQA and MLA to DSA.
- [How DeepSeek Rewrote the Transformer [MLA]](https://www.youtube.com/watch?v=0VLAoVGf_74) — Welch Labs, ~18 min. Caching a low-rank latent, and "weight absorption".
- [FlashAttention - Tri Dao | Stanford MLSys #67](https://www.youtube.com/watch?v=gMOAud7hZg4) — Stanford MLSys Seminars, ~59 min. The author on IO-awareness, tiling and recomputation.
- [Linear Attention and Beyond (Interactive Tutorial with Songlin Yang)](https://www.youtube.com/watch?v=d0HJvGSWw8A) — Sasha Rush, ~1 h 27 min. The flash-linear-attention author on gating, the delta rule and chunkwise training.
- [Stanford CS25: Transformers United V6 I On the Tradeoffs of State Space Models and Transformers](https://www.youtube.com/watch?v=OyimE74UMF8) — Stanford Online (guest speaker Albert Gu), ~1 h 17 min, April 2026. The Mamba author on what SSMs do well and badly, and why hybrids win.

## Where the cost of attention goes

Know which resource you are short of. Self-attention for one head computes

$$
S = \frac{QK^\top}{\sqrt{d_h}}, \qquad P = \operatorname{softmax}_{\text{row}}(S + M), \qquad O = PV,
$$

where $Q, K, V \in \mathbb{R}^{N \times d_h}$ are the queries, keys and values of $N$ tokens, $d_h$ is the head dimension, and $M$ is the causal mask ($0$ on and below the diagonal, $-\infty$ above). A layer has $n_h$ query heads; the model has $L$ layers.

### Prefill vs decode

- **Prefill** processes the whole prompt at once. The $QK^\top$ and $PV$ products are large matrix multiplications, so prefill is usually **compute-bound**. Their cost is $\approx 4 N^2 d_h$ FLOPs per head per layer (two matmuls, 2 FLOPs per multiply-add), halved by the causal mask: quadratic in prompt length.
- **Decode** generates one token at a time. Each new query reads the keys and values of every earlier token, with tiny arithmetic per byte, so decode is **memory-bandwidth-bound**: the time per token is roughly (weights read + KV cache read) / HBM bandwidth.

A quick sanity number: for Qwen3-32B ($L = 64$ layers, $n_h = 64$ query heads, $d_h = 128$), the attention FLOPs for one decoded token at position $s = 32{,}768$ are $4 \cdot s \cdot n_h d_h \cdot L = 4 \cdot 32768 \cdot 8192 \cdot 64 \approx 6.9 \times 10^{10}$ FLOPs. The weight matmuls cost $2N_{\text{params}} \approx 2 \cdot 32.8 \times 10^9 = 6.6 \times 10^{10}$ FLOPs. So at 32k context, attention already costs as much as the rest of the model, and it grows linearly with $s$ while the weight cost stays fixed.

### The KV cache formula

During decode we cache every past token's keys and values. Per token, each layer stores one key and one value vector per **key-value head**. With $n_{kv}$ KV heads, $b$ bytes per element, sequence length $s$ and batch size $B$:

$$
\text{KV bytes} = 2 \cdot L \cdot n_{kv} \cdot d_h \cdot b \cdot s \cdot B .
$$

The leading 2 is for K and V. Every method in this lesson shrinks one factor: $n_{kv}$ (MQA, GQA), $n_{kv} d_h$ as a whole (MLA), $s$ in most layers (sliding windows), the number of stored entries per token (compressed attention), the part of $s$ that is read per step (sparse selection), or the dependence on $s$ altogether (linear attention and SSMs).

```python
def kv_cache_bytes(layers: int, kv_heads: int, head_dim: int, seq: int,
                   batch: int = 1, bytes_per_el: int = 2) -> int:
    """KV-cache size in bytes for standard (MHA/MQA/GQA) attention."""
    return 2 * layers * kv_heads * head_dim * bytes_per_el * seq * batch

GiB = 2**30
print(kv_cache_bytes(64, 8, 128, 32_768) / GiB)   # Qwen3-32B, bf16: 8.0 GiB
```

## MQA, GQA and MLA: shrinking the KV cache

### Multi-query and grouped-query attention

**Intuition.** In multi-head attention (MHA) every query head has its own key and value head, so $n_{kv} = n_h$. But heads mostly differ in *what they look for* (queries), less in *what is stored* (keys and values). So share the stored part.

- **Multi-query attention (MQA)** (Shazeer, 2019) keeps $n_h$ query heads but only **one** K head and **one** V head: $n_{kv} = 1$. The KV cache shrinks by a factor $n_h$. The cost: some quality loss and training instability at scale.
- **Grouped-query attention (GQA)** (Ainslie et al., 2023) is the middle ground: split the $n_h$ query heads into $n_{kv}$ groups; heads in a group share one K/V head. $n_{kv} = n_h$ is MHA, $n_{kv} = 1$ is MQA. The GQA paper converts an MHA checkpoint by mean-pooling each group's K/V heads and "uptraining" with about 5% of the pretraining compute.

**Math.** For query head $i$ in group $g(i) = \lfloor i \cdot n_{kv} / n_h \rfloor$:

$$
o_i = \operatorname{softmax}\!\left(\frac{q_i K_{g(i)}^\top}{\sqrt{d_h}}\right) V_{g(i)} .
$$

The FLOPs of the attention itself do not change (each query head still does its own $QK^\top$ and $PV$). What changes is the bytes read during decode, by a factor $n_h / n_{kv}$, and the K/V projection weights. In code this is one `repeat_interleave`, or better, a kernel that reads each K/V head once for the whole group:

```python
import torch
import torch.nn.functional as F

B, T, n_h, n_kv, d_h = 2, 16, 8, 2, 64
q = torch.randn(B, n_h, T, d_h)
k = torch.randn(B, n_kv, T, d_h)
v = torch.randn(B, n_kv, T, d_h)
# Each K/V head serves n_h // n_kv = 4 query heads.
k_rep = k.repeat_interleave(n_h // n_kv, dim=1)
v_rep = v.repeat_interleave(n_h // n_kv, dim=1)
out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
# PyTorch >= 2.5 can do this without copying: enable_gqa=True
out2 = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
assert torch.allclose(out, out2, atol=1e-5)
```

In 2024-2026, GQA with 8 KV heads is the default for dense models: Llama 3, Qwen3-32B (64 query, 8 KV), OLMo 2 32B (40 query, 8 KV), gpt-oss, Granite 4.1 30B (32 query, 8 KV). Gemma 3 27B uses 32 query and 16 KV heads.

### Multi-head latent attention (MLA)

**Intuition.** GQA shares K/V by a fixed grouping. MLA (DeepSeek-V2, 2024; also V3, Kimi K2) learns a low-rank compression instead: each token's hidden state $h_t \in \mathbb{R}^{d}$ is projected down to one small **latent vector** $c_t$, and only $c_t$ is cached. Per-head keys and values are *reconstructed* from $c_t$ by up-projections. All heads still get distinct keys and values, constrained to a shared low-dimensional subspace.

**Math.** With compression dimension $d_c$:

$$
c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{d_c}, \qquad k_{t,i}^{C} = W_i^{UK} c_t^{KV}, \qquad v_{t,i} = W_i^{UV} c_t^{KV},
$$

where $W^{DKV}$ is the down-projection and $W_i^{UK}, W_i^{UV}$ are the up-projections for head $i$.

**Weight absorption.** At inference you never build $k_{t,i}^C$. The attention logit for head $i$ is

$$
q_{t,i}^\top k_{s,i}^{C} = q_{t,i}^\top W_i^{UK} c_s^{KV} = \big(W_i^{UK\top} q_{t,i}\big)^\top c_s^{KV},
$$

so you can fold $W_i^{UK}$ into the query side, and likewise fold $W_i^{UV}$ into the output projection. Every head then attends directly over the cached latents $c_s$: **at decode time MLA is multi-query attention with a key/value of size $d_c$ shared by all heads**. DeepSeek calls this the "MQA mode" of MLA; it matters again for DSA.

**Why the decoupled RoPE key.** RoPE (see M08) multiplies keys by a position-dependent rotation $R_s$. If you applied it to $k_{s,i}^C$, the logit would become $q^\top R_{t}^\top R_s W_i^{UK} c_s$, and the position-dependent matrix sits between $q$ and $W_i^{UK}$, so absorption fails and all past keys would need recomputing every step. MLA's fix is to carry position in a separate small part: a per-head RoPE query $q_{t,i}^R$ and one **shared** RoPE key $k_t^R = \operatorname{RoPE}(W^{KR} h_t) \in \mathbb{R}^{d_h^R}$, concatenated to the content part:

$$
q_{t,i} = [\,q_{t,i}^C ;\, q_{t,i}^R\,], \qquad k_{t,i} = [\,k_{t,i}^C ;\, k_t^R\,].
$$

The cache per token per layer is $c_t^{KV}$ plus $k_t^R$: $d_c + d_h^R$ elements. DeepSeek-V2/V3 use $d_c = 512 = 4 d_h$ and $d_h^R = 64 = d_h/2$ (with $d_h = 128$), so the cache is $576$ elements per token per layer. The DeepSeek-V2 paper calls this "equal to GQA with only 2.25 groups" ($576 / (2 \cdot 128) = 2.25$), reports a 93.3% smaller KV cache than their earlier 67B MHA model, and finds MLA matching or beating MHA (one lab's result; Kimi K2, GLM-5 and Mistral Large 4 also chose MLA).

### Worked example: KV cache for a 32B model at 32k context

Reference dense model, Qwen3-32B: $L = 64$, $n_h = 64$, $n_{kv} = 8$, $d_h = 128$, bf16 ($b = 2$ bytes).

Per token: $2 \cdot 64 \cdot 8 \cdot 128 \cdot 2 = 262{,}144$ bytes $= 256$ KiB.

| Variant (same 64 layers, $d_h = 128$) | KV heads | per token | 32,768 tokens, batch 1 |
|---|---|---|---|
| MHA | 64 | 2 MiB | 64 GiB |
| GQA (actual Qwen3-32B) | 8 | 256 KiB | **8 GiB** (8.59 GB) |
| MQA | 1 | 32 KiB | 1 GiB |

So 16 users at 32k context need $16 \times 8 = 128$ GiB of KV cache for GQA-8, more than the $\approx 65$ GB of bf16 weights. MHA would need 1 TiB, which is why nobody ships it at this size.

Now DeepSeek-V3 with MLA ($L = 61$): $(512 + 64) \cdot 61 \cdot 2 = 70{,}272$ bytes $\approx 68.6$ KiB per token, so **2.14 GiB at 32k** and 8.58 GiB at 128k, for a 671B-parameter model. If V3 instead used MHA with its 128 heads (key dim 192 = 128 + 64, value dim 128), the cache would be $61 \cdot 128 \cdot (192 + 128) \cdot 2 \approx 4.77$ MiB per token, about $71\times$ larger. (An FP8 cache halves all these numbers.)

## Sliding-window and local/global interleaving

### Sliding-window attention

**Intuition.** Most of what a token needs is nearby. **Sliding-window attention (SWA)** lets token $t$ attend only to tokens in $(t - W, t]$ (Longformer, 2020; Mistral 7B, 2023, used $W = 4096$ in every layer). The mask becomes a band:

$$
M_{ts} = \begin{cases} 0 & t - W < s \le t \\ -\infty & \text{otherwise.} \end{cases}
$$

Costs become $O(NW)$ compute and $O(W)$ cache per layer: the cache is a **rolling buffer** of the last $W$ tokens, position $s$ at slot $s \bmod W$.

Information still travels further than $W$ because layers stack: after $L$ layers a token can be influenced by tokens up to $L \cdot W$ back (Mistral 7B: $32 \cdot 4096 \approx 131$k tokens in theory). In practice it degrades over these hops, so pure SWA is weak at long-range retrieval (M08).

### Interleaving local and global layers

The fix is to **mix** layers: most local (cheap), a few global (full attention, can retrieve anything). Only global layers keep a full-length cache.

| Model | Local : global | Window | Notes |
|---|---|---|---|
| Gemma 2 (2024) | 1 : 1 (alternating) | 4,096 | global span 8,192 |
| Gemma 3 (2025) | 5 : 1 | 1,024 | RoPE base 10k on local layers, 1M on global |
| gpt-oss-120b / 20b (2025) | 1 : 1 (alternating) | 128 | dense layers extended to 131,072 tokens with YaRN |
| OLMo 3 7B / 32B (2025) | 3 : 1 | 4,096 | context 65,536 for 32B |
| Gemma 4 31B (2026, from its config) | 5 : 1 | 1,024 | 50 local + 10 global; global layers use 4 KV heads of dim 512 with keys reused as values ($K = V$) |
| Muse Glimmer 30B (Meta, Aug 2026) | 3 : 1 | 2,048 | dense; NoPE on global layers |
| MiMo-V2-Flash (Xiaomi, Jan 2026) | 5 : 1 | 128 | 309B / 15B MoE; learned sink bias |
| Step 3.5 Flash (StepFun, Feb 2026) | 3 : 1 | 512 | 196B / 11B MoE; head-wise output gate |
| Amazon Ergo (Dec 2026) | 3 : 1 | 512 | 1.1T / 55B agentic MoE; NoPE global layers |

### Small windows need a sink or a gate

gpt-oss adds a learned per-head scalar to the **softmax denominator**, so a head can put weight on "nothing" instead of spreading probability over the 128 visible tokens ("similar to off-by-one attention and attention sinks", per its model card). Short windows need this because the usual sink token (the first token, M08) has scrolled out of view.

2026 ablations show this detail decides whether SWA works, and that a bigger window can be worse. In Xiaomi's MiMo-V2-Flash report (Jan 2026, 32B dense ablations), a 128-token window without a sink dropped MMLU from 57.3 (all global) to 54.9; with the learned sink it reached 58.3. After long-context extension and SFT, SWA-128 with sink matched or beat all-global (RULER-32k 89.4 vs 89.4, MRCR 34.4 vs 32.5, reasoning average 46.3 vs 42.4), while a **larger** 512 window with sink fell behind (RULER-32k 84.7, MRCR 19.6). Their hypothesis: regularization and a cleaner split (local layers for nearby context, global for long range); they call it setup-specific.

StepFun's Step 3.5 Flash (Feb 2026) uses a head-wise sigmoid gate on the attention output instead, a data-dependent sink: in a 100B-A10B ablation (3:1, window 512) it beat learned sink tokens by about 2 points on average. Plain 3:1 still trailed full attention, so they also raised SWA query heads from 64 to 96.

### Worked example: Gemma 3 27B and gpt-oss KV cache

Gemma 3 27B: 62 layers, 16 KV heads, $d_h = 128$, bf16. Per token per layer: $2 \cdot 16 \cdot 128 \cdot 2 = 8{,}192$ bytes. With a 5:1 pattern over 62 layers there are 10 global and 52 local layers.

At $s = 32{,}768$:

- global: $10 \cdot 8192 \cdot 32768 = 2.5$ GiB
- local: $52 \cdot 8192 \cdot 1024 = 0.41$ GiB (capped at the window)
- total $\approx 2.91$ GiB, against $62 \cdot 8192 \cdot 32768 = 15.5$ GiB if all layers were global, i.e. **19%** of the all-global cache.

At 128k: 10.4 GiB versus 62 GiB. The local part stays flat; the few global layers dominate.

gpt-oss-120b (36 layers, 8 KV heads, $d_h = 64$, 18 dense + 18 banded with $W = 128$) at 131,072 tokens: $18 \cdot 2 \cdot 8 \cdot 64 \cdot 2 \cdot 131072 = 4.5$ GiB, versus 9.0 GiB if all 36 layers were dense.

## FlashAttention: IO-aware exact attention

### Why naive attention is memory-bound

A GPU has small, fast on-chip SRAM (a few hundred KB per streaming multiprocessor) and large, slower HBM (80-192 GB, a few TB/s). Naive attention computes $S$, writes it to HBM, reads it back for softmax, writes $P$, reads it back for $PV$. For $N = 32{,}768$ the score matrix of one head in bf16 is $32768^2 \cdot 2$ bytes $= 2$ GiB; for 64 heads it is 128 GiB per sequence per layer. Even when it fits, the elementwise softmax spends its time moving bytes.

FlashAttention (Dao et al., 2022) never writes $S$ or $P$ to HBM. It splits $Q$ into row blocks and $K, V$ into column blocks sized to fit in SRAM, and for each query block streams over all key/value blocks, keeping a running output. The paper's IO analysis: standard attention needs $\Theta(Nd_h + N^2)$ HBM accesses; FlashAttention needs $\Theta(N^2 d_h^2 / M)$, where $M$ is the SRAM size. With $d_h^2 \approx 16$k and $M$ around 100 KB (tens of thousands of elements), $d_h^2/M$ is well below 1. Memory for the forward pass drops from $O(N^2)$ to $O(N)$.

### Online softmax and tiling

The obstacle: each row of softmax needs the max and sum over *all* columns, but we see one block of columns at a time. **Online softmax** keeps three running quantities per query row: the max $m$, the normalizer $\ell$, and the unnormalized output $\tilde{o}$.

Start with $m = -\infty$, $\ell = 0$, $\tilde{o} = 0$. For each key/value block $j$ with scores $s_j = q K_j^\top / \sqrt{d_h}$ (a row vector):

$$
m' = \max\big(m, \max(s_j)\big), \qquad
\ell' = e^{m - m'}\,\ell + \sum e^{s_j - m'}, \qquad
\tilde{o}' = e^{m - m'}\,\tilde{o} + e^{s_j - m'} V_j .
$$

At the end, $o = \tilde{o} / \ell$.

**Derivation.** After processing blocks $1..j$ with running max $m$, the invariants are $\ell = \sum_{\text{seen } k} e^{s_k - m}$ and $\tilde{o} = \sum_{\text{seen } k} e^{s_k - m} v_k$. When the max changes to $m'$, every old term must be re-expressed relative to $m'$: $e^{s_k - m'} = e^{s_k - m} \cdot e^{m - m'}$. So multiply the old $\ell$ and $\tilde{o}$ by $e^{m - m'}$ and add the new block's terms. After the last block, $\tilde{o}/\ell = \sum_k e^{s_k - m} v_k / \sum_k e^{s_k - m} = \sum_k \operatorname{softmax}(s)_k v_k$, the exact attention output. Subtracting the max keeps every exponent $\le 0$, so nothing overflows.

```python
import torch

def flash_attention_ref(q, k, v, block=64):
    """Single-head, non-causal attention computed block by block with online softmax.

    q: (N, d), k: (N, d), v: (N, d). Never materializes the full N x N matrix.
    """
    N, d = q.shape
    scale = d ** -0.5
    m = torch.full((N, 1), float("-inf"))
    l = torch.zeros(N, 1)
    o = torch.zeros(N, d)
    for j in range(0, N, block):
        s = (q @ k[j:j + block].T) * scale                 # (N, block) scores
        m_new = torch.maximum(m, s.max(dim=1, keepdim=True).values)
        p = torch.exp(s - m_new)                           # block probabilities, unnormalized
        corr = torch.exp(m - m_new)                        # rescale factor for old stats
        l = corr * l + p.sum(dim=1, keepdim=True)
        o = corr * o + p @ v[j:j + block]
        m = m_new
    return o / l

q, k, v = (torch.randn(256, 64, dtype=torch.float64) for _ in range(3))
ref = torch.softmax(q @ k.T / 8.0, dim=-1) @ v
assert torch.allclose(flash_attention_ref(q, k, v), ref, atol=1e-10)
```

The real kernel runs query blocks in parallel and keeps $m$, $\ell$, $\tilde{o}$ on chip.

**Backward pass.** FlashAttention stores only the output $O$ and the per-row log-sum-exp $\text{LSE} = m + \log \ell$ ($N$ numbers per head). In the backward pass it **recomputes** $S$ and $P = \exp(S - \text{LSE})$ block by block from $Q$ and $K$. That adds FLOPs but removes the $O(N^2)$ activation memory, and the backward pass is still faster than the naive one because FLOPs replace HBM traffic.

### Why FlashAttention is exact

FlashAttention is not an approximation: the online-softmax update is an algebraic identity, so in exact arithmetic it returns the same $O$ as the textbook formula; only floating-point rounding differs, from a different summation order. The 2020-2021 "efficient attention" approximations (low-rank, random features, fixed sparse patterns) changed the function and often lost quality. FlashAttention changed **how** attention is computed, not **what**, so every frontier stack uses it (or cuDNN's fused attention) without a quality debate.

### FlashAttention-2, -3 and -4

Each version targets the bottleneck of a GPU generation:

- **FlashAttention-2** (Dao, 2023; A100). Fewer non-matmul FLOPs (divide by $\ell$ once at the end), parallelism over the sequence too, and a better split of work between warps: 50-73% of A100 peak in the forward pass, about $2\times$ FA1.
- **FlashAttention-3** (Shah et al., 2024; H100, where FA2 reached only 35%). Uses Hopper's asynchronous hardware: producer warps load tiles with TMA while consumer warps run matmuls; "ping-pong" scheduling overlaps one warpgroup's softmax with another's matmuls; FP8 with block quantization and a Hadamard transform for outliers. Up to 740 TFLOPs/s in FP16 (75%), close to 1.2 PFLOPs/s in FP8.
- **FlashAttention-4** (Zadouri et al., March 2026, MLSys 2026; B200). From H100 to B200, tensor-core throughput more than doubled but `exp` units and shared-memory bandwidth did not, so the exponential became the bottleneck. FA4 pipelines matmuls fully asynchronously and computes part of the `exp2` calls in software on FMA units: up to 1,613 TFLOPs/s in BF16 (71%), $1.3\times$ over cuDNN 9.13.

The algorithm (tiling + online softmax + recomputation) is fixed since 2022; each version re-balances it for a new ratio of matmul, memory and exponential throughput. To build the kernel yourself, see Umar Jamil's [7.5-hour derivation in Triton](https://www.youtube.com/watch?v=zy8ChVd_oTM).

## Sparse and compressed attention

FlashAttention makes full attention fast, but the work is still $O(N^2)$ in prefill and $O(N)$ bytes per decoded token. Does each query need *all* past tokens? Fixed patterns (strided, block-local) lost quality; the 2025-2026 designs are **learned, content-dependent** and **trained with the sparsity on**. Keep two ideas apart:

- **Selection** (NSA, DSA): store every token; each query reads a chosen few. Saves compute and bytes read.
- **Compression** (DeepSeek-V4's CSA/HCA): merge several tokens into one stored entry. Saves stored bytes too, at the cost of detail.

### Native Sparse Attention (NSA)

NSA (Yuan et al., DeepSeek-AI and collaborators, February 2025; ACL 2025) gives each query three branches and mixes them with learned gates:

$$
o_t = \sum_{c \in \{\text{cmp},\, \text{slc},\, \text{win}\}} g_t^{c}\, \operatorname{Attn}\!\big(q_t,\, \tilde{K}_t^{c},\, \tilde{V}_t^{c}\big), \qquad g_t^c \in [0, 1],
$$

where $g_t^c$ comes from an MLP with a sigmoid on the input.

1. **Compressed (cmp):** the past is cut into blocks of $l = 32$ tokens with stride $d = 16$; a small learned MLP turns each block into one key and one value: a coarse view of everything.
2. **Selected (slc):** the attention scores from the compressed branch rank blocks of $l' = 64$ tokens; the query attends at full resolution to the top $n = 16$ blocks (including 1 fixed initial block and 2 local blocks).
3. **Window (win):** the last $w = 512$ tokens, so local patterns do not dominate the other branches.

At 64k context this is about $4{,}095$ compressed $+\ 16 \cdot 64 = 1{,}024$ selected $+\ 512$ window $\approx 5.6$k tokens instead of 65,536, $11.6\times$ fewer, matching the paper's $11.6\times$ decoding speedup (by memory access). **Hardware alignment:** all query heads of a GQA group share the same selected blocks, so the kernel loads each selected block once per group in contiguous chunks; per-head token-level selection would mean scattered reads that lose to FlashAttention. A 27B-total / 3B-active MoE trained on 270B tokens with NSA matched or beat full attention.

### DeepSeek Sparse Attention (DSA)

DSA (DeepSeek-V3.2-Exp, September 2025; DeepSeek-V3.2 paper, December 2025) is simpler and was added to an existing model by continued training. It has two parts:

1. A **lightning indexer**: a few cheap heads that score every past token $s$ for query $t$:
$$
I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}\, \operatorname{ReLU}\!\big(q_{t,j}^{I} \cdot k_s^{I}\big),
$$
where $H^I$ is the (small) number of indexer heads, $q^I, k^I$ are indexer queries and keys, and $w_{t,j}$ are per-query head weights. ReLU (for throughput) and FP8 keep it cheap.
2. **Top-k token selection**: the main attention runs only over the $k = 2048$ tokens with the highest $I_{t,s}$.

V3.2 builds DSA on MLA's **MQA mode**: each selected latent entry is shared by all query heads, so one selection serves all heads. The main attention cost goes from $O(L^2)$ to $O(Lk)$ in sequence length $L$; the indexer is still $O(L^2)$ but far cheaper per pair than MLA.

**Training recipe (from the V3.2 paper).** (1) Dense warm-up: freeze the model and train only the indexer for 1,000 steps (16 sequences of 128K tokens, about 2.1B tokens) with a KL loss to the main model's attention distribution. (2) Sparse training: turn on top-k selection and train everything for 15,000 steps (480 sequences of 128K tokens, about 943.7B tokens); the indexer input is detached so the indexer learns only from its KL loss and the main model only from the language-modeling loss.

**Adoption.** DSA became the standard way to add sparse attention to an existing model: GLM-5 (Feb 2026), Mistral Large 4 (Oct 2026; 15.1B-token indexer warm-up, then 198B joint-training tokens) and Kimi K3.1 Pro (Nov 2026, in a linear hybrid). Qwen4's QSA (Dec 2026) is a block-level variant with a compressed indexer. MiniMax's MSA (June 2026) picks 128-token blocks per GQA group; MiniMax-M4 (Dec 2026) runs MSA2 on shared-KV MQA in **every** layer, sparse from the first pretraining stage (24K context). As with NSA, speedups need contiguous blocks shared by many heads. The indexer still scans the whole prefix, but adjacent layers select nearly the same tokens and can share selections (IndexCache, in Tencent's Hy4; Multi-layer Indexer, Nov 2026, up to 14.5% faster decode than IndexCache).

**What selection does not save.** NSA, DSA, QSA and MSA cut compute and **bytes read** per query, but any past token might be selected later, so the full KV cache (plus indexer keys) is still **kept**. Long-context latency improves; capacity per GPU does not.

### Compressed attention in DeepSeek-V4: CSA and HCA

**Intuition.** DSA reads few tokens but stores all of them. DeepSeek-V4 (April 2026; V4-Pro 1.6T / 49B active, V4-Flash 284B / 13B, 1M context) also cuts what is *stored*: it merges blocks of consecutive tokens into one KV entry.

- **Compressed Sparse Attention (CSA):** every $m = 4$ tokens become one KV entry, a learned softmax-weighted sum of their KV vectors (neighboring blocks overlap). A lightning indexer then picks the top-$k$ compressed entries for each query ($k = 512$ in Flash, 1,024 in Pro).
- **Heavily Compressed Attention (HCA):** blocks of $m' = 128$ tokens, no overlap, and **dense** attention over all compressed entries (only 8,192 entries at 1M tokens).
- Both use **shared-KV MQA**: one 512-dim entry is key and value for all query heads (64 in Flash, 128 in Pro), stored as 64 RoPE dimensions in BF16 and 448 in FP8. A branch over the last 128 raw tokens covers local detail. Layers interleave CSA and HCA.

**Worked estimate.** One entry costs $64 \cdot 2 + 448 \cdot 1 = 576$ bytes. Per original token, a CSA layer stores $576/4 = 144$ bytes and an HCA layer $576/128 = 4.5$ bytes. If about half of V4-Pro's 61 layers are CSA, that is about $30 \cdot 144 + 31 \cdot 4.5 \approx 4.5$ KB per token, ignoring indexer keys and the fixed 128-token window. Compare 70.3 KB for V3's MLA in BF16 and $2 \cdot 61 \cdot 8 \cdot 128 \cdot 2 \approx 250$ KB for a BF16 GQA-8 baseline. The report gives about 2% of that GQA baseline at 1M tokens ($4.5/250 = 1.8\%$ in our estimate), and 10% of V3.2's KV cache and 27% of its per-token FLOPs (Flash: 7% and 10%).

DeepSeek-V4.1-Flash (Sep 2026) goes further: CSA2 shares KV entries across layers and stores them in FP4, 890 bytes per token. Compression is lossy, must be trained in, and must be checked on long-context agentic tasks (see "Choosing a design").

## Linear attention and state-space models

Everything so far still keeps a cache that grows with $s$. The other family replaces the growing cache with a **fixed-size state**, making decode $O(1)$ in memory and time per token.

### Linear attention as an RNN

Write causal softmax attention for one query as $o_t = \sum_{s \le t} \operatorname{sim}(q_t, k_s)\, v_s / \sum_{s \le t} \operatorname{sim}(q_t, k_s)$ with $\operatorname{sim}(q, k) = \exp(q^\top k / \sqrt{d_h})$. Katharopoulos et al. (2020, "Transformers are RNNs") replace the similarity by a dot product of feature maps, $\operatorname{sim}(q, k) = \phi(q)^\top \phi(k)$. Then the sum factorizes:

$$
o_t = \frac{\Big(\sum_{s \le t} v_s \phi(k_s)^\top\Big)\phi(q_t)}{\Big(\sum_{s\le t}\phi(k_s)\Big)^{\!\top}\phi(q_t)} = \frac{S_t\, \phi(q_t)}{z_t^\top \phi(q_t)}, \qquad S_t = S_{t-1} + v_t \phi(k_t)^\top .
$$

Here $S_t \in \mathbb{R}^{d_v \times d_k}$ is the **state** (a matrix memory), and $z_t$ is a running sum of keys. Generation is an RNN: update $S$, read with $q$; memory per head is $d_k d_v$ numbers, whatever $s$ is. Modern variants drop $z$ and use simple $\phi$ (identity or SiLU) with normalization elsewhere.

**Training in parallel.** Token-by-token recurrence is slow on GPUs. The **chunkwise** form splits the sequence into chunks of $C$ tokens (say 64): within a chunk compute an attention-like masked matmul ($O(C^2 d)$, tensor-core friendly), and between chunks pass the state $S$. Total cost is $O(N C d + N d^2)$, linear in $N$. The flash-linear-attention (FLA) library implements this for most variants.

**The forgetting problem.** Plain linear attention only *adds* to $S$; nothing is ever removed, so the memory fills with interference. Every successful successor adds a way to forget or overwrite:

- **Decay / gating:** $S_t = \alpha_t S_{t-1} + v_t k_t^\top$ with a data-dependent scalar $\alpha_t \in (0, 1)$ per head (Mamba-2 style), or a per-channel gate $S_t = S_{t-1}\operatorname{Diag}(\alpha_t) + v_t k_t^\top$ (Gated Linear Attention, 2023).

### Mamba and Mamba-2

**Mamba** (Gu and Dao, 2023) comes from state-space models: a continuous system $h'(\tau) = A h(\tau) + B x(\tau)$, $y = C h$, discretized with step size $\Delta$ to $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$, $y_t = C_t h_t$ with $\bar{A}_t = \exp(\Delta_t A)$. Earlier SSMs (S4) had fixed $A, B, C, \Delta$: they ran as a long convolution but could not choose *by content* what to remember. Mamba's change is **selectivity**: $B_t$, $C_t$ and $\Delta_t$ are functions of the input $x_t$. A large $\Delta_t$ resets the state toward the input; a small one keeps the past. Being time-varying, Mamba uses a hardware-aware parallel scan instead of a convolution.

**Mamba-2** (Dao and Gu, 2024) restricts $A_t$ to a scalar times the identity per head, $A_t = a_t I$. Then the whole layer can be written as

$$
y = \big(L \circ C B^\top\big) x, \qquad L_{ts} = \prod_{r = s+1}^{t} a_r \ \ (s \le t), \quad L_{ts} = 0 \ (s > t),
$$

which is **masked linear attention** with $C \leftrightarrow Q$, $B \leftrightarrow K$, $x \leftrightarrow V$ and a decay mask $L$. The paper calls this **state space duality (SSD)**: the same layer is an RNN (for decode) and a masked matmul (for chunked training on tensor cores). This allowed much larger states than Mamba-1, and is why "SSM" and "gated linear attention" are now one family.

**Mamba-3** (March 2026) adds a more expressive discretization, a complex-valued state update for state tracking, and a multi-input multi-output (MIMO) update that does more compute per decode step without more latency. At 1.5B it reports +0.6 points over Gated DeltaNet (+1.8 with MIMO) and Mamba-2's perplexity at half the state size.

### DeltaNet and Gated DeltaNet

**Intuition.** Treat $S$ as a key-to-value table with $S k \approx v$ for stored pairs. Adding $v_t k_t^\top$ blindly corrupts whatever was stored near $k_t$. The **delta rule** instead does one step of online regression: read what the memory currently returns for $k_t$, and correct it toward $v_t$.

**Math.** Take one gradient step with learning rate $\beta_t \in (0, 1)$ on $\tfrac12 \lVert S k_t - v_t \rVert^2$ (keys $L_2$-normalized):

$$
S_t = S_{t-1} - \beta_t (S_{t-1} k_t - v_t) k_t^\top = S_{t-1}\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top .
$$

With $\beta_t = 1$ the old value at $k_t$ is fully replaced. DeltaNet (Schlag et al. 2021; parallelized by Yang et al. 2024 with a chunkwise WY algorithm) uses this update.

**Gated DeltaNet** (Yang et al., ICLR 2025) combines a gate $\alpha_t$ for fast global forgetting with the delta rule for targeted overwriting:

$$
S_t = S_{t-1}\Big(\alpha_t \big(I - \beta_t k_t k_t^\top\big)\Big) + \beta_t v_t k_t^\top, \qquad o_t = S_t q_t .
$$

**Kimi Delta Attention (KDA)** (Kimi Linear, October 2025) makes the gate a per-channel diagonal $\operatorname{Diag}(\alpha_t)$: each key dimension forgets at its own rate.

```python
import torch

def gated_delta_rule(q, k, v, alpha, beta):
    """Naive recurrent Gated DeltaNet for one head (for understanding, not speed).

    q, k: (T, d_k) with k L2-normalized; v: (T, d_v); alpha, beta: (T,) in (0, 1).
    State S: (d_v, d_k), read as o_t = S_t q_t.
    """
    T, d_k = k.shape
    S = torch.zeros(v.shape[1], d_k)
    out = []
    for t in range(T):
        kt, vt = k[t], v[t]
        S = alpha[t] * (S - beta[t] * torch.outer(S @ kt, kt))   # decay + erase old value at kt
        S = S + beta[t] * torch.outer(vt, kt)                     # write new value at kt
        out.append(S @ q[t])
    return torch.stack(out)

T, d = 8, 16
k = torch.nn.functional.normalize(torch.randn(T, d), dim=-1)
o = gated_delta_rule(torch.randn(T, d), k, torch.randn(T, d),
                     alpha=torch.full((T,), 0.95), beta=torch.full((T,), 0.5))
print(o.shape)  # torch.Size([8, 16])
```

Production layers add a short causal convolution on $q, k, v$ (kernel size 4 in Qwen3-Next and Kimi Linear configs), output gates and normalization, and use chunkwise kernels.

### The recall problem

A fixed state of $d_k \times d_v$ numbers per head cannot store an unbounded number of distinct key-value pairs. On **associative recall** ("earlier the text said `key → value`; now `key → ?`") and **copying** tasks, pure linear-attention and SSM models fall behind attention as the number of items grows: Zoology (Arora et al., 2023) traced most of the gap to recall, and "Repeat After Me" (Jelassi et al., 2024) showed transformers copy long strings that same-size SSMs cannot. Attention's cache is lossless. This is the root reason the field moved from "replace attention" to "keep a little attention".

## Hybrid models

### Hybrid layouts in practice

A **hybrid** stacks mostly linear/SSM layers (cheap, fixed state, good at local and "gist" modeling) with a few full-attention layers (exact retrieval). The pattern repeats in blocks:

```mermaid
flowchart TB
  subgraph Block["Repeated block (e.g. Qwen3-Next: x12)"]
    A1["Gated DeltaNet + MoE"] --> A2["Gated DeltaNet + MoE"] --> A3["Gated DeltaNet + MoE"] --> A4["Gated attention (full, GQA) + MoE"]
  end
```

| Model (date) | Mixers | Ratio linear : full | Size | Notes |
|---|---|---|---|---|
| Jamba (AI21, Mar 2024) | Mamba + attention | 7 : 1 | 52B / 12B MoE | KV cache 4 GB at 256K vs 32 GB for Mixtral |
| MiniMax-01 (Jan 2025) | Lightning (linear) attention + softmax | 7 : 1 | 456B / 45.9B, 80 layers | 1M-token training |
| Nemotron-H (NVIDIA, Apr 2025) | Mamba + attention | mostly Mamba | 8B, 56B | up to 3$\times$ faster inference (reported) |
| Qwen3-Next-80B-A3B (Sep 2025) | Gated DeltaNet + gated attention | 3 : 1 | 80B / 3B, 48 layers | <10% of Qwen3-32B's training cost; >10$\times$ throughput beyond 32K |
| Kimi Linear (Oct 2025) | KDA + MLA | 3 : 1 | 48B / 3B | NoPE in MLA layers; up to 75% less KV cache, 6$\times$ decode throughput at 1M vs full MLA |
| Qwen3.5 (Feb 2026) | Gated DeltaNet + gated attention | 3 : 1 | 397B-A17B; dense 27B (64 layers) | specs from model cards |
| Olmo Hybrid (Ai2, Apr 2026) | Gated DeltaNet + full attention | 3 : 1 | 7B dense | Olmo 3 7B with window layers swapped for GDN; beats it: the cleanest controlled comparison |
| Kimi K3 (Jul 2026) | KDA + gated MLA | 3 : 1 (69 + 24 layers) | 2.8T / 104B MoE | MLA layers use NoPE; 1M context |
| Qwen4-35B-A3B (Dec 2026) | Gated DeltaNet + QSA sparse attention | 3 : 1 (40 layers) | 35B / 3B MoE | 1,048,576-token native context |

Two design details recur:

- **Gated attention.** The attention layers of Qwen3-Next to Qwen4, Kimi K3 and Muse Glimmer 30B multiply the attention output by a learned gate. Qwen's is a head-specific sigmoid gate, $o' = o \odot \sigma(x W_g)$ (Kimi K3's is channel-wise). The Qwen paper (NeurIPS 2025 Best Paper; 30 variants at 15B MoE and 1.7B dense) reports better loss and stability and no attention sink. It costs one projection; make it a default.
- **Position.** Linear layers are causal recurrences that already know order. Kimi Linear and K3 drop RoPE from their MLA layers; Qwen3-Next to Qwen4 apply RoPE to only 64 of 256 head dimensions (partial RoPE, M08).

For scale: Qwen3.5-27B has 48 Gated DeltaNet layers with 48 value heads of $128 \times 128$ state each: $48 \cdot 48 \cdot 128 \cdot 128 = 37.7$M numbers, 144 MiB in fp32 (the state dtype in its config), the same at 1k or 1M tokens. Its 16 full-attention layers (4 KV heads, $d_h = 256$) cost $16 \cdot 2 \cdot 4 \cdot 256 \cdot 2 = 64$ KiB per token: 2 GiB at 32k and 16 GiB at 262,144 tokens. Qwen3-32B: 8 GiB (32k), 64 GiB (262k).

### Hybrid trends in 2026

- **The ratio is a knob.** Shipped ratios run from 3:1 (Qwen, Kimi) and 4:1 (Olmicro) to 7:1 (Ling-2.5 to 3.2, Ai2's next Olmo). At 7:1 only 1 layer in 8 grows a cache, and recall rests on those few layers.
- **Linear plus sparse global layers.** The few global layers are becoming sparse: Qwen4 (GDN + QSA), Kimi K3.1 Pro (KDA + gated DSA), GLM-5.3-Flash ("combining sparse and linear attention", ratio not stated), Mistral 5 Flash Preview (below). Linear layers cut stored memory; sparse global layers still store every token but read only the top $k$. Baidu's [ERNIE-5.5-Flash-Base](https://huggingface.co/baidu/ERNIE-5.5-Flash-Base) (Oct 2026) compresses instead: 37 layers it calls HCA (one entry per 128 tokens) plus 6 MLA-DSA layers; its card reports HCA plus MLA beat HCA plus CSA at a comparable KV budget.
- **Retrofits.** Ant converted the trained GQA Ling-2.0 into a 7:1 Lightning : MLA hybrid with about 400B migration tokens, then about 9.2T tokens of continued pretraining and mid-training (Ling-2.6 report, Jun 2026).
- **State stability.** KDA+ (Nov 2026) traced Gated DeltaNet-2's long-context training failures to an asymmetric channel-wise erase that let the state grow exponentially. KDA's symmetric update plus separate erase and write gates bounds growth to $O(\sqrt{T})$ and gained 6.80 points on 128K RULER (1.6B, recurrent-only). Log state norms.

### Choosing a design: the 2026 evidence

Three families compete for long context:

| Family | 2025-2026 examples | Saves | Main risk |
|---|---|---|---|
| Sparse selection | DSA (DeepSeek-V3.2, GLM-5, Mistral Large 4), QSA (Qwen4), MSA (MiniMax-M3/M4) | compute and bytes read | no capacity gain; indexer cost; custom kernels |
| Compression | MLA, local/global windows, CSA/HCA (DeepSeek-V4) | stored KV and bytes read | lossy; must be trained in |
| Linear/SSM hybrid | Gated DeltaNet (Qwen3.5-Qwen4, Olmo Hybrid), KDA (Kimi Linear, K3), Lightning (Ling), Mamba-2 (NVIDIA Nemotron) | stored KV (only 1 layer in 4-8 grows) and decode compute | recall; less mature serving |

**The agentic penalty.** Two 2026 reports show short-context metrics hiding the cost of aggressive KV savings:

- **MiniMax-M2** (May 2026 report). A sliding-window hybrid matched full attention on MMLU (85.6 vs 85.5) but lost on RULER-128K common-word extraction (72.0 vs 90.0) and, after SFT, on SWE-bench Verified (50.2 vs 54.7) and $\tau^2$-Bench telecom (21.0 vs 32.5). M2 shipped full GQA attention.
- **Mistral Large 4** (Oct 2026). MLA with 1 full-attention layer in 4 and 512-token windows elsewhere, plus cross-layer KV sharing and YOCO, cut the KV cache $16\times$ at negligible perplexity cost, but SFT checkpoints were poor on long-context agentic tasks: SWE-bench fell with windows, and again with cross-layer sharing. They did **model surgery** mid-pretraining back to (almost) full attention (keeping YOCO), then converted to DSA.

**The penalty depends on the configuration.** MiMo-V2-Flash's 128-token window with a sink matched or beat all-global attention on long-context tasks (above), and Amazon's agentic-coding Ergo (Dec 2026) ships 512-token windows at 1M context. Sinks or gates, window size and other cuts (Mistral also shared KV across layers) all matter. Mistral's next model, Mistral 5 Flash Preview (Dec 2026, 422B / 24B), is a linear hybrid: per its config, 40 linear-attention layers ("GDP" in the card) and 12 NoPE MQA global layers (one KV head, dim 256) with DSA (top 2,048), which keep every token. The card gives no ablation. IBM's Granite 4.1 (Apr 2026) dropped Granite 4.0-H's 9:1 Mamba-2 hybrid for dense GQA, unexplained.

Rule: never pick a layout on perplexity or short benchmarks. Compare candidates at target context, after a short SFT, on agentic and long-context retrieval tasks.

The decision rule for a 30-40B model:

1. **Default: GQA (8 KV heads) full attention, plus FlashAttention** and an FP8 KV cache at serving time. Every stack supports it; MiniMax-M2 and Granite 4.1 30B shipped it.
2. **Local/global interleaving** (3:1 or 5:1) is still standard at your size (Gemma 4 31B, Olmo 3 32B, Muse Glimmer 30B) and cuts the cache about 3-6$\times$ at long context. Give local layers a sink or output gate, sweep the window (128 to 4K) rather than assume bigger is safer, and run the agentic check.
3. **Consider MLA** if KV-cache capacity at long context is the binding cost and your serving stack supports it (vLLM and SGLang do). It costs more engineering.
4. **Add DSA-style selection** when long-context latency is the binding cost: to an existing model (V3.2, GLM-5, Mistral Large 4, Kimi K3.1 Pro) or from the start (MiniMax-M4). It does not shrink the cache.
5. **Consider a 3:1 linear hybrid** (Gated DeltaNet or KDA) to serve very long contexts at high concurrency (agent trajectories, RL rollouts), if you have kernel support (FLA, vLLM/SGLang) and the evaluation budget to catch recall regressions. Olmo Hybrid, Qwen3.5-27B and Qwen4-35B-A3B show it works at your size.

## How frontier labs do it

- **Dense, 30B class:** full GQA-8 (Llama 3, Qwen3-32B, Granite 4.1 30B). Meta's Muse Glimmer 30B (Aug 2026), the closest published design to a 30-40B target, is GQA 32:2 with 3:1 local (2,048) : global.
- **Local/global windows:** in 2026 windows shrank to 128-512 tokens ([MiMo-V2-Flash](https://arxiv.org/abs/2601.02780), [Step 3.5 Flash](https://arxiv.org/abs/2602.10604), Amazon's [Ergo](https://huggingface.co/Amazon-FMR/Ergo), [layout](https://lmsys.org/blog/2026-12-01-amazon-ergo)). LG's K-EXAONE (Jan 2026, 3:1) cut the window from EXAONE 4.0's 4,096 to 128; the 1.02T MiMo-V2.5-Pro (Apr 2026) runs 6:1 with 128.
- **DeepSeek:** MLA (V2/V3) → DSA (V3.2, 2025) → CSA/HCA ([V4](https://arxiv.org/abs/2606.19348), Apr 2026) → cross-layer reuse plus FP4 KV, 890 bytes per token ([V4.1-Flash](https://arxiv.org/abs/2609.19969), Sep 2026).
- **Moonshot:** Kimi K2 (Jul 2025) uses MLA with 64 heads, not 128 (83% more inference FLOPs at 128k for 0.5-1.2% better loss). Kimi Linear and [Kimi K3](https://arxiv.org/abs/2607.24653) are 3:1 KDA : MLA with NoPE; [K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) (Nov 2026) swaps in gated DSA.
- **Qwen:** 3:1 Gated DeltaNet : gated attention since Qwen3-Next (Sep 2025); [Qwen4](https://github.com/QwenLM/Qwen4) (Dec 2026) makes the attention layers sparse (QSA).
- **Ant:** [Ring-2.5-1T](https://huggingface.co/inclusionAI/Ring-2.5-1T) (Feb 2026) and [Ling-2.6](https://arxiv.org/abs/2606.15079) (the retrofit above); Ling-3.2-flash uses 7:1 KDA : gated MLA.
- **Ai2:** Olmo 3 (3:1 window : full) → Olmo Hybrid (Apr 2026, GDN) → [Olmicro](https://allenai.org/blog/olmicro) (Nov 2026, 275M-2.7B, 4:1 GDN, NoPE) → [next Olmo](https://allenai.org/blog/google-cloud-neurips) (Dec 2026 preview: 7:1 KDA, 72.6B / 4.1B MoE).
- **MiniMax:** linear hybrid (01, Jan 2025) → full GQA (M2, Oct 2025) → block-sparse [MSA](https://arxiv.org/abs/2606.13392) (M3, June 2026) → [MSA2](https://arxiv.org/abs/2612.07395) in every layer, plus SSD offload of the KV cache ([M4](https://arxiv.org/abs/2612.11484), Dec 2026).
- **Mistral:** Large 4 (Oct 2026, above) → [Mistral 5 Flash Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) (Dec 2026), 40 : 12 linear : DSA (95B / 6.7B Nano preview: 32 : 8).
- **DSA elsewhere:** GLM-5, Tencent's Hy4 (its drafter reuses the indices).
- **Edge:** Liquid AI's [LFM3](https://arxiv.org/abs/2612.00514) (Nov 2026, 1.73B backbone), found by hardware-in-the-loop search on devices: 13 gated short convolutions, 5 SWA (window 256) and 6 global GQA layers, all attention with per-head sigmoid output gates. Its cache, 12 KiB per token (1.6 GB at 128K, 16-bit), equals that of the linear hybrid Qwen3.5-2B. SWA gave "the best trade-off between quality and speed" of the sub-quadratic operators tried (no numbers).
- **Kernels:** FlashAttention-2/3/4 or cuDNN for training; FLA for linear-attention layers; DeepSeek's FlashMLA for MLA and DSA decode.

## Common mistakes and misconceptions

- "FlashAttention approximates attention to make it fast" → It computes the same function in a different order, without writing the $N \times N$ matrix to HBM. Differences are floating-point rounding.
- "GQA reduces attention FLOPs" → Each query head still does its own $QK^\top$ and $PV$. GQA cuts KV-cache bytes, which bound decode.
- "Sparse attention (NSA, DSA) shrinks the KV cache" → Selection cuts compute and bytes read; the full cache (plus indexer keys) is still stored because any token can be selected later. Only compression (MLA, windows, CSA/HCA) or a fixed state shrinks storage.
- "Sliding-window layers cannot see beyond $W$ tokens" → Reach grows by $W$ per layer, up to $L \cdot W$, but lossily; hence the global layers.
- "MLA caches one compressed vector, so its cache is $d_c$ per token" → It also caches the shared RoPE key: $512 + 64 = 576$ elements per token per layer in DeepSeek-V3.
- "Linear attention / Mamba makes attention obsolete" → A fixed-size state loses on recall and copying; every strong 2025-2026 linear-attention model keeps some (full or sparse) attention layers.
- "If perplexity and MMLU do not move, the KV-saving layout is free" → MiniMax-M2 and Mistral Large 4 saw window and KV-sharing designs match on short benchmarks but lose on 128k retrieval and agentic tasks after SFT. Evaluate those.
- "KV cache in GB = $L \cdot n_{kv} \cdot d_h \cdot s$" → Forgot the factor 2 for K and V and the bytes per element (2 for bf16); also 1 GiB $= 2^{30}$ bytes, not $10^9$.

## Lab

**L03 · Attention, RoPE and GQA** (`labs/l03_attention/`), shared with M06 and M08. Its attention module takes `n_kv_heads`: with `n_kv_heads == n_heads` it is multi-head attention, with `n_kv_heads == 1` it is MQA, and anything between is GQA. After this lesson, run the GQA tests and check that you can say why a GQA layer's K/V projections, and its KV cache, shrink by `n_heads / n_kv_heads`.

```bash
uv run pytest tests/labs/test_l03_attention.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l03_attention.py   # your attempt
```


## Read more

- [GQA](https://arxiv.org/abs/2305.13245) — GQA and checkpoint uptraining.
- [DeepSeek-V2](https://arxiv.org/abs/2405.04434) — Section 2.1 is the definitive MLA description, with decoupled RoPE and the KV-cache table.
- [FlashAttention](https://arxiv.org/abs/2205.14135), [FlashAttention-2](https://arxiv.org/abs/2307.08691), [FlashAttention-3](https://arxiv.org/abs/2407.08608), [FlashAttention-4](https://arxiv.org/abs/2603.05451) — read FA1's Algorithm 1 and IO analysis first.
- [Native Sparse Attention](https://arxiv.org/abs/2502.11089) — three branches, and why sparsity must be hardware-aligned and trained natively.
- [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) and [DeepSeek-V4](https://arxiv.org/abs/2606.19348) — the DSA indexer and its two-stage training (V3.2, Section 2); CSA/HCA and the KV accounting at 1M tokens (V4, Section 2.3).
- [Mamba-2](https://arxiv.org/abs/2405.21060) and [Gated DeltaNet](https://arxiv.org/abs/2412.06464) — state space duality, and the delta-rule layer used from Qwen3-Next to Qwen4.
- [Kimi Linear](https://arxiv.org/abs/2510.26692) — KDA, a 3:1 hybrid with MLA, and a controlled comparison with full attention.
- [MiMo-V2-Flash](https://arxiv.org/abs/2601.02780) — the 32B window and sink ablation.
- [The MiniMax-M2 Series](https://arxiv.org/abs/2605.26494) — the window vs full-attention ablation (Tables 2-3); blog: [Why Did M2 End Up as a Full Attention Model?](https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model)
- [Mistral Large 4 technical report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/assets/technical_report.pdf) — Section 3: the agentic penalty, model surgery, DSA conversion.
- [Zoology](https://arxiv.org/abs/2312.04927) — why associative recall is the weak point of fixed-state models.

## Key terms

- **KV cache** — stored keys and values of past tokens, $2 L n_{kv} d_h b s B$ bytes for standard attention.
- **MQA / GQA** — all query heads share one K/V head (MQA), or each group of query heads shares one ($1 < n_{kv} < n_h$, GQA).
- **MLA** — multi-head latent attention: cache a low-rank latent $c_t$ (plus a shared RoPE key), rebuild per-head K/V from it.
- **Weight absorption** — folding MLA's up-projections into the query and output projections.
- **Decoupled RoPE** — MLA's small separate RoPE query/key part that carries position.
- **Sliding-window attention (SWA)** — each token attends only to the last $W$ tokens (a rolling buffer).
- **Local/global interleaving** — many SWA layers mixed with a few full-attention layers (e.g. 5:1).
- **Sink bias** — a learned per-head term in the softmax denominator that lets a head attend to "nothing".
- **Online softmax** — softmax block by block with a running max and normalizer, rescaled by $e^{m - m'}$.
- **NSA** — Native Sparse Attention: compressed, selected and sliding-window branches mixed by learned gates.
- **DSA** — DeepSeek Sparse Attention: a lightning indexer scores past tokens and the main attention uses the top $k$ (2048).
- **CSA / HCA** — DeepSeek-V4's compressed attention: one KV entry per 4 tokens plus top-$k$ selection (CSA), or one per 128 tokens, attended densely (HCA).
- **Agentic penalty** — loss on long-context agentic tasks from KV-saving designs that look free on perplexity (Mistral Large 4's term).
- **Linear attention** — factorizable attention, run as an RNN over a matrix state $S_t$.
- **State space duality (SSD)** — Mamba-2's result that a scalar-decay SSM equals masked linear attention.
- **Delta rule** — $S_t = S_{t-1}(I - \beta k k^\top) + \beta v k^\top$, overwriting the value stored at key $k$.
- **Gated DeltaNet** — delta rule plus a decay gate $\alpha_t$; KDA makes the gate per-channel.
- **Gated attention** — attention output multiplied by a learned sigmoid gate.
