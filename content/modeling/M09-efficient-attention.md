# M09 · Efficient Attention and Sequence Mixers

> At 30-40B parameters, attention is where long context turns into money: the KV cache sets how many users fit on a GPU, the score computation sets prefill speed, and the choice between GQA, MLA, sliding windows, sparse attention and linear-attention hybrids is the most important architecture decision you make after "dense or MoE".

## Learning goals

- You can derive the KV-cache size of any attention variant (MHA, MQA, GQA, MLA, sliding window, hybrid) and compute it in GiB for a real model at a given context length and batch size.
- You can explain how MLA compresses keys and values into a latent vector, why it needs a decoupled RoPE key, and why at inference it behaves like multi-query attention.
- You can explain FlashAttention's tiling and online softmax, derive the rescaling update, and say why the result is exact and what FlashAttention-2, -3 and -4 changed.
- You can explain how Native Sparse Attention and DeepSeek Sparse Attention *select* tokens and how DeepSeek-V4's CSA/HCA *compress* them, and say which of these shrink the stored KV cache and which only cut compute and bytes read.
- You can write linear attention, Mamba-2 and gated DeltaNet as recurrences on a fixed-size state and explain the recall weakness that a fixed state brings.
- You can describe the layer layouts of the main hybrids (Jamba, MiniMax-01, Qwen3-Next to Qwen4, Kimi Linear and Kimi K3), and use the 2026 "agentic penalty" evidence to pick an attention design for your own 30-40B model.

## Watch first

- [How Attention Got So Efficient [GQA/MLA/DSA]](https://www.youtube.com/watch?v=Y-o545eYjXM) — Jia-Bin Huang, ~29 min. The clearest walk from KV caching through MQA, GQA and MLA to DeepSeek Sparse Attention. Watch it first.
- [How DeepSeek Rewrote the Transformer [MLA]](https://www.youtube.com/watch?v=0VLAoVGf_74) — Welch Labs, ~18 min. Visual intuition for caching a low-rank latent, and the "weight absorption" trick.
- [FlashAttention - Tri Dao | Stanford MLSys #67](https://www.youtube.com/watch?v=gMOAud7hZg4) — Stanford MLSys Seminars, ~59 min. The author on IO-awareness, tiling and recomputation. The GPU memory hierarchy slide is the whole argument.
- [Linear Attention and Beyond (Interactive Tutorial with Songlin Yang)](https://www.youtube.com/watch?v=d0HJvGSWw8A) — Sasha Rush, ~1 h 27 min. The flash-linear-attention author on gating, the delta rule and chunkwise training.
- [Stanford CS25: Transformers United V6 I On the Tradeoffs of State Space Models and Transformers](https://www.youtube.com/watch?v=OyimE74UMF8) — Stanford Online (guest speaker Albert Gu), ~1 h 17 min, April 2026. The Mamba author on what SSMs do well and badly versus attention, and why hybrids win.

## Where the cost of attention goes

Before optimizing attention, know which resource you are short of. Self-attention for one head computes

$$
S = \frac{QK^\top}{\sqrt{d_h}}, \qquad P = \operatorname{softmax}_{\text{row}}(S + M), \qquad O = PV,
$$

where $Q, K, V \in \mathbb{R}^{N \times d_h}$ are the queries, keys and values of $N$ tokens, $d_h$ is the head dimension, and $M$ is the causal mask ($0$ on and below the diagonal, $-\infty$ above). A layer has $n_h$ query heads; the model has $L$ layers.

### Prefill vs decode

- **Prefill** processes the whole prompt at once. The $QK^\top$ and $PV$ products are large matrix multiplications, so prefill is usually **compute-bound**. Their cost is $\approx 4 N^2 d_h$ FLOPs per head per layer (two matmuls, 2 FLOPs per multiply-add), halved by the causal mask. This grows with the square of the prompt length.
- **Decode** generates one token at a time. Each new token's query must read the keys and values of every earlier token. The arithmetic per byte read is tiny, so decode is **memory-bandwidth-bound**: the time per token is roughly (weights read + KV cache read) / HBM bandwidth.

A quick sanity number: for Qwen3-32B ($L = 64$ layers, $n_h = 64$ query heads, $d_h = 128$), the attention FLOPs for one decoded token at position $s = 32{,}768$ are $4 \cdot s \cdot n_h d_h \cdot L = 4 \cdot 32768 \cdot 8192 \cdot 64 \approx 6.9 \times 10^{10}$ FLOPs. The weight matmuls cost $2N_{\text{params}} \approx 2 \cdot 32.8 \times 10^9 = 6.6 \times 10^{10}$ FLOPs. So at 32k context, attention already costs as much compute as the whole rest of the model, and it keeps growing linearly with $s$ while the weight cost stays fixed.

### The KV cache formula

During decode we cache every past token's keys and values so we do not recompute them. Per token, each layer stores one key vector and one value vector per **key-value head**. With $n_{kv}$ KV heads, $b$ bytes per element, sequence length $s$ and batch size $B$:

$$
\text{KV bytes} = 2 \cdot L \cdot n_{kv} \cdot d_h \cdot b \cdot s \cdot B .
$$

The leading 2 is for K and V. Everything in this lesson is a way to shrink one of these factors: $n_{kv}$ (MQA, GQA), $n_{kv} d_h$ as a whole (MLA), $s$ in most layers (sliding windows), the number of stored entries per token (compressed attention), the part of $s$ that is read per step (sparse selection), or the dependence on $s$ altogether (linear attention and SSMs).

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

- **Multi-query attention (MQA)** (Shazeer, 2019) keeps $n_h$ query heads but only **one** K head and **one** V head: $n_{kv} = 1$. The KV cache shrinks by a factor $n_h$. The cost is some quality loss and training instability at scale.
- **Grouped-query attention (GQA)** (Ainslie et al., 2023) is the middle ground: split the $n_h$ query heads into $n_{kv}$ groups; heads in a group share one K/V head. $n_{kv} = n_h$ is MHA, $n_{kv} = 1$ is MQA. The GQA paper also showed you can convert an MHA checkpoint by mean-pooling the K/V heads of each group and "uptraining" with about 5% of the original pretraining compute.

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

In 2024-2026, GQA with 8 KV heads is the default for dense models: Llama 3 8B/70B/405B, Qwen3-32B (64 query heads, 8 KV heads), OLMo 2 32B (40 query, 8 KV), gpt-oss (64 query, 8 KV). Gemma 3 27B uses 32 query and 16 KV heads.

### Multi-head latent attention (MLA)

**Intuition.** GQA shares K/V across heads by a fixed grouping. MLA (DeepSeek-V2, 2024; also DeepSeek-V3, Kimi K2) instead learns a low-rank compression: each token's hidden state $h_t \in \mathbb{R}^{d}$ is projected down to one small **latent vector** $c_t$, and only $c_t$ is cached. Per-head keys and values are *reconstructed* from $c_t$ by up-projections. All heads still get distinct keys and values, but they are constrained to a shared low-dimensional subspace.

**Math.** With compression dimension $d_c$:

$$
c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{d_c}, \qquad k_{t,i}^{C} = W_i^{UK} c_t^{KV}, \qquad v_{t,i} = W_i^{UV} c_t^{KV},
$$

where $W^{DKV}$ is the down-projection and $W_i^{UK}, W_i^{UV}$ are the up-projections for head $i$.

**Weight absorption.** At inference you never build $k_{t,i}^C$. The attention logit for head $i$ is

$$
q_{t,i}^\top k_{s,i}^{C} = q_{t,i}^\top W_i^{UK} c_s^{KV} = \big(W_i^{UK\top} q_{t,i}\big)^\top c_s^{KV},
$$

so you can fold $W_i^{UK}$ into the query side, and likewise fold $W_i^{UV}$ into the output projection. Every head then attends directly over the cached latents $c_s$: **at decode time MLA is multi-query attention with a key/value of size $d_c$ shared by all heads**. DeepSeek's papers call this the "MQA mode" of MLA, and it matters again for DSA below.

**Why the decoupled RoPE key.** RoPE (see M08) multiplies keys by a position-dependent rotation $R_s$. If you applied it to $k_{s,i}^C$, the logit would become $q^\top R_{t}^\top R_s W_i^{UK} c_s$, and the position-dependent matrix sits between $q$ and $W_i^{UK}$, so the absorption above no longer works; you would have to recompute all past keys every step. MLA's fix is to carry position in a separate small part: a per-head RoPE query $q_{t,i}^R$ and one **shared** RoPE key $k_t^R = \operatorname{RoPE}(W^{KR} h_t) \in \mathbb{R}^{d_h^R}$, concatenated to the content part:

$$
q_{t,i} = [\,q_{t,i}^C ;\, q_{t,i}^R\,], \qquad k_{t,i} = [\,k_{t,i}^C ;\, k_t^R\,].
$$

The cache per token per layer is $c_t^{KV}$ plus $k_t^R$: $d_c + d_h^R$ elements. DeepSeek-V2/V3 use $d_c = 512 = 4 d_h$ and $d_h^R = 64 = d_h/2$ (with $d_h = 128$), so the cache is $576$ elements per token per layer. The DeepSeek-V2 paper puts this as "equal to GQA with only 2.25 groups" ($576 / (2 \cdot 128) = 2.25$) and reports it cut the KV cache by 93.3% relative to their earlier 67B MHA model. DeepSeek-V2 reports MLA matching or beating MHA in its ablations (one lab's result; Kimi K2, GLM-5 and Mistral Large 4 also chose MLA).

### Worked example: KV cache for a 32B model at 32k context

Take Qwen3-32B as the reference dense model: $L = 64$, $n_h = 64$, $n_{kv} = 8$, $d_h = 128$, bf16 ($b = 2$ bytes).

Per token: $2 \cdot 64 \cdot 8 \cdot 128 \cdot 2 = 262{,}144$ bytes $= 256$ KiB.

| Variant (same 64 layers, $d_h = 128$) | KV heads | per token | 32,768 tokens, batch 1 |
|---|---|---|---|
| MHA | 64 | 2 MiB | 64 GiB |
| GQA (actual Qwen3-32B) | 8 | 256 KiB | **8 GiB** (8.59 GB) |
| MQA | 1 | 32 KiB | 1 GiB |

So a batch of 16 users at 32k context needs $16 \times 8 = 128$ GiB of KV cache for GQA-8, more than the $\approx 65$ GB of bf16 weights. With MHA it would need 1 TiB. This is why nobody ships MHA at this size.

Now DeepSeek-V3 with MLA ($L = 61$): $(512 + 64) \cdot 61 \cdot 2 = 70{,}272$ bytes $\approx 68.6$ KiB per token, so **2.14 GiB at 32k** and 8.58 GiB at 128k, for a 671B-parameter model. If V3 instead used MHA with its 128 heads (key dim 192 = 128 + 64, value dim 128), the cache would be $61 \cdot 128 \cdot (192 + 128) \cdot 2 \approx 4.77$ MiB per token, about $71\times$ larger. (Serving stacks often store the cache in FP8, which halves all these numbers.)

## Sliding-window and local/global interleaving

### Sliding-window attention

**Intuition.** Most of what a token needs is nearby. **Sliding-window attention (SWA)** lets token $t$ attend only to tokens in $(t - W, t]$ for a window $W$ (Longformer, 2020, used it for long documents; Mistral 7B, 2023, used $W = 4096$ in every layer). The mask becomes a band:

$$
M_{ts} = \begin{cases} 0 & t - W < s \le t \\ -\infty & \text{otherwise.} \end{cases}
$$

Costs become $O(NW)$ compute and $O(W)$ cache per layer: the cache is a **rolling buffer** of the last $W$ tokens (Mistral's term), with position $s$ stored at slot $s \bmod W$.

Information still travels further than $W$ because layers stack: after $L$ layers a token can be influenced by tokens up to $L \cdot W$ back (Mistral 7B: $32 \cdot 4096 \approx 131$k tokens in theory). In practice information degrades over these hops, so pure SWA is weak at long-range retrieval. Long-context needle tests (see M08) catch this.

### Interleaving local and global layers

The modern fix is to **mix** layers: most layers are local (sliding window, cheap), a few are global (full causal attention, which can retrieve anything). Only the global layers keep a full-length cache.

| Model | Local : global | Window | Notes |
|---|---|---|---|
| Gemma 2 (2024) | 1 : 1 (alternating) | 4,096 | global span 8,192 |
| Gemma 3 (2025) | 5 : 1 | 1,024 | RoPE base 10k on local layers, 1M on global |
| gpt-oss-120b / 20b (2025) | 1 : 1 (alternating) | 128 | dense layers extended to 131,072 tokens with YaRN |
| OLMo 3 7B / 32B (2025) | 3 : 1 | 4,096 | context 65,536 for 32B |
| Gemma 4 31B (2026, from its config) | 5 : 1 | 1,024 | 50 local + 10 global layers; global layers use 4 KV heads of dim 512 and reuse keys as values ($K = V$) |
| Muse Glimmer 30B (Meta, Aug 2026) | 3 : 1 | 2,048 | dense; RoPE only on local layers, global layers have no position encoding |

Gemma 4's $K = V$ halves what a global layer stores: one vector per KV head is both key and value (the report credits its global-cache optimizations together with up to 37.5% savings).

gpt-oss adds a learned per-head bias in the **softmax denominator**, so a head can put weight on "nothing" instead of spreading probability over the 128 visible tokens (the model card calls it "similar to off-by-one attention and attention sinks"). This matters for short windows, where the usual sink token (the first token, M08) has scrolled out of view.

### Worked example: Gemma 3 27B and gpt-oss KV cache

Gemma 3 27B: 62 layers, 16 KV heads, $d_h = 128$, bf16. Per token per layer: $2 \cdot 16 \cdot 128 \cdot 2 = 8{,}192$ bytes. With a 5:1 pattern over 62 layers there are 10 global and 52 local layers.

At $s = 32{,}768$:

- global: $10 \cdot 8192 \cdot 32768 = 2.5$ GiB
- local: $52 \cdot 8192 \cdot 1024 = 0.41$ GiB (capped at the window)
- total $\approx 2.91$ GiB, against $62 \cdot 8192 \cdot 32768 = 15.5$ GiB if all layers were global, i.e. **19%** of the all-global cache.

At 128k context the gap widens: 10.4 GiB versus 62 GiB. The local part stays flat; the cost is dominated by the few global layers.

gpt-oss-120b (36 layers, 8 KV heads, $d_h = 64$, 18 dense + 18 banded with $W = 128$) at 131,072 tokens: $18 \cdot 2 \cdot 8 \cdot 64 \cdot 2 \cdot 131072 = 4.5$ GiB, versus 9.0 GiB if all 36 layers were dense.

## FlashAttention: IO-aware exact attention

### Why naive attention is memory-bound

A GPU has a small, fast on-chip memory (SRAM: registers and shared memory, a few hundred KB per streaming multiprocessor) and a large, slower off-chip memory (HBM: 80-192 GB, a few TB/s). Naive attention computes $S$, writes it to HBM, reads it back for softmax, writes $P$, reads it back for $PV$. For $N = 32{,}768$ the score matrix of one head in bf16 is $32768^2 \cdot 2$ bytes $= 2$ GiB; for 64 heads it is 128 GiB per sequence per layer. That does not fit, and even when it fits, the elementwise softmax spends its time moving bytes, not computing.

FlashAttention (Dao et al., 2022) never writes $S$ or $P$ to HBM. It splits $Q$ into row blocks and $K, V$ into column blocks sized to fit in SRAM, and for each query block streams over all key/value blocks, keeping a running output. The paper's IO analysis: standard attention needs $\Theta(Nd_h + N^2)$ HBM accesses; FlashAttention needs $\Theta(N^2 d_h^2 / M)$, where $M$ is the SRAM size. With $d_h = 128$ ($d_h^2 \approx 16$k) and an SRAM of around 100 KB (the paper's typical value, tens of thousands of elements), $d_h^2/M$ is well below 1, so far fewer bytes move. Memory for the forward pass drops from $O(N^2)$ to $O(N)$.

### Online softmax and tiling

The obstacle is softmax: each row of $P$ needs the maximum and the sum over *all* columns, but we only see one block of columns at a time. The **online softmax** trick keeps three running quantities per query row: the max $m$, the normalizer $\ell$, and the unnormalized output $\tilde{o}$.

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

The real kernel runs the outer loop over query blocks in parallel across thread blocks, and keeps $m$, $\ell$, $\tilde{o}$ in registers and shared memory.

**Backward pass.** FlashAttention stores only the output $O$ and the per-row log-sum-exp $\text{LSE} = m + \log \ell$ ($N$ numbers per head). In the backward pass it **recomputes** $S$ and $P = \exp(S - \text{LSE})$ block by block from $Q$ and $K$. That adds FLOPs but removes the $O(N^2)$ activation memory, and because the extra FLOPs replace HBM traffic the backward pass is still faster than the naive one.

### Why FlashAttention is exact

FlashAttention is not an approximation: the online-softmax update is an algebraic identity, so in exact arithmetic it returns the same $O$ as the textbook formula. The only difference is floating-point rounding from a different order of summation, which is of the same size as the rounding in any other correct implementation. This distinguishes it from the "efficient attention" approximations of 2020-2021 (low-rank, random features, fixed sparse patterns), which changed the function and often lost quality. FlashAttention changed **how** attention is computed, not **what** is computed, which is why every frontier training stack uses it (or a vendor equivalent such as cuDNN's fused attention) without any quality discussion.

### FlashAttention-2, -3 and -4

Each version targets the bottleneck of a GPU generation:

- **FlashAttention-2** (Dao, 2023; A100). Fewer non-matmul FLOPs (keep $\tilde{o}$ unnormalized and divide once at the end), parallelism over the sequence as well as batch and heads, and a better split of work between warps. Reported 50-73% of A100 peak in the forward pass, about $2\times$ FlashAttention-1.
- **FlashAttention-3** (Shah et al., 2024; H100, where FA2 reached only 35% utilization). Uses Hopper's asynchronous hardware: producer warps load tiles with the Tensor Memory Accelerator (TMA) while consumer warps run matmuls; "ping-pong" scheduling overlaps one warpgroup's softmax with another's matmuls; FP8 with block quantization and a Hadamard transform that spreads outliers. Reported up to 740 TFLOPs/s in FP16 (75%) and close to 1.2 PFLOPs/s in FP8.
- **FlashAttention-4** (Zadouri et al., March 2026, MLSys 2026; B200). From H100 to B200, tensor-core throughput more than doubled but the units that compute `exp` and the shared-memory bandwidth did not, so the softmax exponential became the bottleneck. FA4 pipelines matmuls fully asynchronously and computes part of the `exp2` calls in software on the ordinary FMA units. Reported up to 1,613 TFLOPs/s in BF16 (71%), $1.3\times$ over cuDNN 9.13. Written in CuTe-DSL (Python).

The lesson: the algorithm (tiling + online softmax + recomputation) is fixed since 2022; each new version re-balances it for the new ratio of matmul throughput to memory bandwidth to exponential throughput. If you want to build the kernel yourself, Umar Jamil's [7.5-hour derivation in Triton](https://www.youtube.com/watch?v=zy8ChVd_oTM) is the most complete walkthrough.

## Sparse and compressed attention

FlashAttention makes full attention fast, but the work is still $O(N^2)$ in prefill and $O(N)$ bytes per decoded token. Sparse attention asks: does each query need *all* past tokens? Fixed patterns (strided, block-local) lost quality. The 2025-2026 designs are **learned and content-dependent**, and **trained with the sparsity on**, not bolted on after training. Keep two ideas apart:

- **Selection** (NSA, DSA): store every token, but let each query read only a chosen few. Saves compute and bytes read.
- **Compression** (DeepSeek-V4's CSA/HCA): merge several tokens into one stored entry. Saves stored bytes too, at the cost of detail.

### Native Sparse Attention (NSA)

NSA (Yuan et al., DeepSeek-AI with Peking University and University of Washington, February 2025; ACL 2025) gives each query three branches and mixes them with learned gates:

$$
o_t = \sum_{c \in \{\text{cmp},\, \text{slc},\, \text{win}\}} g_t^{c}\, \operatorname{Attn}\!\big(q_t,\, \tilde{K}_t^{c},\, \tilde{V}_t^{c}\big), \qquad g_t^c \in [0, 1],
$$

where $g_t^c$ comes from an MLP with a sigmoid on the input.

1. **Compressed (cmp):** the past is cut into blocks of $l = 32$ tokens with stride $d = 16$; a small learned MLP turns each block into one key and one value. This gives a coarse view of everything.
2. **Selected (slc):** the attention scores from the compressed branch rank blocks of $l' = 64$ tokens; the query attends at full resolution to the top $n = 16$ blocks (including 1 fixed initial block and 2 local blocks).
3. **Window (win):** a sliding window of $w = 512$ recent tokens, so local patterns do not dominate the other two branches.

At 64k context this is about $4{,}095$ compressed $+\ 16 \cdot 64 = 1{,}024$ selected $+\ 512$ window $\approx 5.6$k tokens instead of 65,536, about $11.6\times$ fewer, matching the paper's $11.6\times$ decoding speedup (by memory access volume). **Hardware alignment:** all query heads of a GQA group share the same selected blocks, so the kernel loads each selected KV block once for the whole group in contiguous chunks; per-head token-level selection would be scattered memory reads and would lose to FlashAttention. A 27B-total / 3B-active MoE trained on 270B tokens with NSA matched or beat full attention.

### DeepSeek Sparse Attention (DSA)

DSA (DeepSeek-V3.2-Exp, September 2025; DeepSeek-V3.2 paper, December 2025) is simpler and was added to an existing model by continued training. It has two parts:

1. A **lightning indexer**: a few cheap heads that score every past token $s$ for query $t$:
$$
I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}\, \operatorname{ReLU}\!\big(q_{t,j}^{I} \cdot k_s^{I}\big),
$$
where $H^I$ is the (small) number of indexer heads, $q^I, k^I$ are indexer queries and keys, and $w_{t,j}$ are per-query head weights. ReLU (not softmax) was chosen for throughput, and the indexer runs in FP8.
2. **Top-k token selection**: the main attention runs only over the $k = 2048$ tokens with the highest $I_{t,s}$.

Because V3.2 inherits MLA, DSA is built on MLA's **MQA mode**: each selected latent entry is shared by all query heads, so one selection serves all heads. The main attention cost goes from $O(L^2)$ to $O(Lk)$ in sequence length $L$; the indexer is still $O(L^2)$ but far cheaper per pair than MLA.

**Training recipe (from the V3.2 paper).** (1) Dense warm-up: freeze the model, train only the indexer for 1,000 steps (16 sequences of 128K tokens each, about 2.1B tokens) with a KL-divergence loss to the main model's attention distribution. (2) Sparse training: turn on top-k selection and train everything for 15,000 steps (480 sequences of 128K tokens, about 943.7B tokens); the indexer input is detached so the indexer learns only from its KL loss and the main model only from the language-modeling loss.

**Adoption.** DSA became the standard way to add sparse attention to an existing model: GLM-5 (Feb 2026) adopted it, and Mistral Large 4 (Oct 2026) converted to it (15.1B-token KL warm-up of the indexers, then 198B tokens of joint training). Qwen4's QSA (Dec 2026) is a block-level variant with a compressed indexer; MiniMax's MSA (June 2026, MiniMax-M3) picks 128-token blocks per GQA group. As with NSA, sparsity gives real speedups only if the kernel reads contiguous blocks shared by many heads. The indexer still scans the whole prefix; since adjacent layers select nearly the same tokens, a layer can reuse the previous layer's selection (Multi-layer Indexer, Nov 2026: up to 14.5% faster decode than the IndexCache cross-layer-reuse baseline on V3.2, no retraining).

**What selection does not save.** NSA, DSA, QSA and MSA reduce the compute and the **bytes read** per query, but any past token might be selected later, so the full KV cache (plus the indexer keys) must still be **kept**. Latency and throughput at long context improve; capacity per GPU does not.

### Compressed attention in DeepSeek-V4: CSA and HCA

**Intuition.** DSA reads few tokens but stores all of them. DeepSeek-V4 (preview report, April 2026; V4-Pro 1.6T total / 49B active, V4-Flash 284B / 13B, 1M-token context) also cuts what is *stored*: it merges blocks of consecutive tokens into one KV entry, then attends over those entries.

- **Compressed Sparse Attention (CSA):** every block of $m = 4$ tokens becomes one KV entry, a learned softmax-weighted sum of the tokens' KV vectors (neighboring blocks overlap). A lightning indexer then picks the top-$k$ compressed entries for each query ($k = 512$ in Flash, 1,024 in Pro).
- **Heavily Compressed Attention (HCA):** blocks of $m' = 128$ tokens, no overlap, and **dense** attention over all compressed entries (only 8,192 entries at 1M tokens).
- Both use **shared-KV MQA**: one 512-dim entry is both key and value for all query heads (64 in Flash, 128 in Pro), stored as 64 RoPE dimensions in BF16 and 448 in FP8. A branch over the last 128 uncompressed tokens covers local detail. Layers interleave CSA and HCA.

**Worked estimate.** One entry costs $64 \cdot 2 + 448 \cdot 1 = 576$ bytes. Per original token, a CSA layer stores $576/4 = 144$ bytes and an HCA layer $576/128 = 4.5$ bytes. If about half of V4-Pro's 61 layers are CSA, that is about $30 \cdot 144 + 31 \cdot 4.5 \approx 4.5$ KB per token, ignoring indexer keys and the fixed 128-token window. Compare 70.3 KB for V3's MLA in BF16 and $2 \cdot 61 \cdot 8 \cdot 128 \cdot 2 \approx 250$ KB for a BF16 GQA-8 baseline. The report gives about 2% of that GQA baseline at 1M tokens ($4.5/250 = 1.8\%$ in our estimate), and 10% of V3.2's KV cache and 27% of its per-token FLOPs (Flash: 7% and 10%).

DeepSeek-V4.1-Flash (Sep 2026) went further: CSA2 reuses KV entries across layers and stores them in FP4, for 890 bytes per token in HBM. Compression is lossy and must be trained in, and (see "Choosing a design") such cuts must be checked on long-context agentic tasks, not perplexity.

## Linear attention and state-space models

Everything so far still keeps a cache that grows with $s$. The other family replaces the growing cache with a **fixed-size state**, making decode $O(1)$ in memory and time per token.

### Linear attention as an RNN

Write causal softmax attention for one query as $o_t = \sum_{s \le t} \operatorname{sim}(q_t, k_s)\, v_s / \sum_{s \le t} \operatorname{sim}(q_t, k_s)$ with $\operatorname{sim}(q, k) = \exp(q^\top k / \sqrt{d_h})$. Katharopoulos et al. (2020, "Transformers are RNNs") replace the similarity by a dot product of feature maps, $\operatorname{sim}(q, k) = \phi(q)^\top \phi(k)$. Then the sum factorizes:

$$
o_t = \frac{\Big(\sum_{s \le t} v_s \phi(k_s)^\top\Big)\phi(q_t)}{\Big(\sum_{s\le t}\phi(k_s)\Big)^{\!\top}\phi(q_t)} = \frac{S_t\, \phi(q_t)}{z_t^\top \phi(q_t)}, \qquad S_t = S_{t-1} + v_t \phi(k_t)^\top .
$$

Here $S_t \in \mathbb{R}^{d_v \times d_k}$ is the **state** (a matrix memory), and $z_t$ is a running sum of keys. Generation is an RNN: update $S$, read with $q$. Memory per head is $d_k d_v$ numbers, independent of $s$. Modern variants drop the normalizer $z$ and use simple $\phi$ (identity or SiLU) with normalization elsewhere.

**Training in parallel.** Running the recurrence token by token is slow on GPUs. The **chunkwise** form splits the sequence into chunks of $C$ tokens (say 64): within a chunk compute an attention-like masked matmul ($O(C^2 d)$, tensor-core friendly), and between chunks pass the state $S$. Total cost is $O(N C d + N d^2)$, linear in $N$. The flash-linear-attention (FLA) library implements this for most variants.

**The forgetting problem.** Plain linear attention only *adds* to $S$; nothing is ever removed, so the memory fills with interference. Every successful successor adds a way to forget or overwrite:

- **Decay / gating:** $S_t = \alpha_t S_{t-1} + v_t k_t^\top$ with a data-dependent scalar $\alpha_t \in (0, 1)$ per head (Mamba-2 style), or a per-channel gate $S_t = S_{t-1}\operatorname{Diag}(\alpha_t) + v_t k_t^\top$ (Gated Linear Attention, 2023).

### Mamba and Mamba-2

**Mamba** (Gu and Dao, 2023) comes from state-space models: a continuous system $h'(\tau) = A h(\tau) + B x(\tau)$, $y = C h$, discretized with step size $\Delta$ to $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$, $y_t = C_t h_t$ with $\bar{A}_t = \exp(\Delta_t A)$. Earlier SSMs (S4) had fixed $A, B, C, \Delta$, so the model could be run as a long convolution, but it could not decide *based on content* what to remember. Mamba's change is **selectivity**: $B_t$, $C_t$ and $\Delta_t$ are functions of the input $x_t$. A large $\Delta_t$ resets the state toward the current input; a small one keeps the past. Because the system is now time-varying, Mamba uses a hardware-aware parallel scan instead of a convolution.

**Mamba-2** (Dao and Gu, 2024) restricts $A_t$ to a scalar times the identity per head, $A_t = a_t I$. Then the whole layer can be written as

$$
y = \big(L \circ C B^\top\big) x, \qquad L_{ts} = \prod_{r = s+1}^{t} a_r \ \ (s \le t), \quad L_{ts} = 0 \ (s > t),
$$

which is **masked linear attention** with $C \leftrightarrow Q$, $B \leftrightarrow K$, $x \leftrightarrow V$ and a decay mask $L$. The paper calls this **state space duality (SSD)**: the same layer is an RNN (for decode) and a masked matmul (for chunked training on tensor cores). This allowed much larger states than Mamba-1 and is why "SSM" and "gated linear attention" are now best seen as one family.

**Mamba-3** (March 2026) keeps this view and changes three things: a more expressive discretization, a complex-valued state update for richer state tracking, and a multi-input multi-output (MIMO) update that does more compute per decode step without more latency. At 1.5B it reports +0.6 points average accuracy over Gated DeltaNet (+1.8 with MIMO) and Mamba-2's perplexity at half the state size.

### DeltaNet and Gated DeltaNet

**Intuition.** Treat $S$ as a key-to-value lookup table that should satisfy $S k \approx v$ for stored pairs. Adding $v_t k_t^\top$ blindly corrupts whatever was already stored near $k_t$. The **delta rule** instead does one step of online regression: read what the memory currently returns for $k_t$, and correct it toward $v_t$.

**Math.** Take one gradient step with learning rate $\beta_t \in (0, 1)$ on $\tfrac12 \lVert S k_t - v_t \rVert^2$ (keys $L_2$-normalized):

$$
S_t = S_{t-1} - \beta_t (S_{t-1} k_t - v_t) k_t^\top = S_{t-1}\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top .
$$

With $\beta_t = 1$ the old value at $k_t$ is fully replaced. DeltaNet (Schlag et al. 2021; parallelized over sequence length by Yang et al. 2024 with a chunkwise WY-representation algorithm) uses this update.

**Gated DeltaNet** (Yang, Kautz and Hatamizadeh, ICLR 2025) combines both mechanisms: a gate $\alpha_t$ for fast global forgetting and the delta rule for targeted overwriting:

$$
S_t = S_{t-1}\Big(\alpha_t \big(I - \beta_t k_t k_t^\top\big)\Big) + \beta_t v_t k_t^\top, \qquad o_t = S_t q_t .
$$

**Kimi Delta Attention (KDA)** (Kimi Linear, October 2025) refines the gate from a scalar per head to a per-channel diagonal $\operatorname{Diag}(\alpha_t)$, i.e. each key dimension forgets at its own rate.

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

A fixed state of $d_k \times d_v$ numbers per head cannot store an unbounded number of distinct key-value pairs. On **associative recall** ("earlier the text said `key → value`; now `key → ?`") and **copying** tasks, pure linear-attention and SSM models fall behind attention as the number of items grows: Zoology (Arora et al., 2023) traced most of the gap to recall, and "Repeat After Me" (Jelassi et al., 2024) showed transformers copy long strings that same-size SSMs cannot. Attention's cache is lossless: it can always look back. This is the root reason the field moved from "replace attention" to "keep a little attention".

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
| MiniMax-01 (Jan 2025) | Lightning (linear) attention + softmax | 7 : 1 | 456B / 45.9B, 80 layers | 1M-token training context |
| Nemotron-H (NVIDIA, Apr 2025) | Mamba + attention | majority of layers Mamba | 8B, 56B | reported up to 3$\times$ faster inference than similar transformers |
| Qwen3-Next-80B-A3B (Sep 2025) | Gated DeltaNet + gated attention | 3 : 1 | 80B / 3B, 48 layers | under 10% of Qwen3-32B's training cost; >10$\times$ throughput beyond 32K |
| Kimi Linear (Oct 2025) | KDA + MLA | 3 : 1 | 48B / 3B | MLA layers use NoPE; up to 75% less KV cache and up to 6$\times$ decode throughput at 1M vs full MLA |
| Qwen3.5 (Feb 2026) | Gated DeltaNet + gated attention | 3 : 1 | 397B-A17B; dense 27B (64 layers) | specs from model cards (no text-only report) |
| Olmo Hybrid (Ai2, Apr 2026) | Gated DeltaNet + full attention | 3 : 1 | 7B dense | Olmo 3 7B with its window layers replaced by GDN; beats Olmo 3 7B and "scales significantly more efficiently": the cleanest controlled comparison |
| Kimi K3 (Jul 2026) | KDA + gated MLA | 3 : 1 (69 + 24 layers) | 2.8T / 104B MoE | MLA layers use NoPE; 1M context |
| Qwen4-35B-A3B (Dec 2026) | Gated DeltaNet + QSA sparse attention | 3 : 1 (40 layers) | 35B / 3B MoE | 1,048,576-token native context |

Two design details recur:

- **Gated attention.** The attention layers of Qwen3-Next to Qwen4, Kimi K3 and Muse Glimmer 30B multiply the attention output by a learned gate. Qwen's version is a head-specific sigmoid gate after attention, $o' = o \odot \sigma(x W_g)$ (Kimi K3's report describes a channel-wise output gate). The Qwen paper (NeurIPS 2025 Best Paper; 30 variants of 15B MoE and 1.7B dense models) reports better loss and stability and removes the attention sink. It costs one projection; treat it as a default for a new design.
- **Position.** Linear layers are causal recurrences, so they already know order. Kimi Linear and K3 drop RoPE from their MLA layers entirely; Qwen3-Next to Qwen4 apply RoPE to only 64 of 256 head dimensions (partial RoPE, see M08).

Worked number, for scale. Qwen3.5-27B has 48 Gated DeltaNet layers with 48 value heads of $128 \times 128$ state each: $48 \cdot 48 \cdot 128 \cdot 128 = 37.7$M numbers, 144 MiB in fp32 (the state dtype in its config), the same at 1k or 1M tokens. Its 16 full-attention layers (4 KV heads, $d_h = 256$) cost $16 \cdot 2 \cdot 4 \cdot 256 \cdot 2 = 64$ KiB per token: 2 GiB at 32k and 16 GiB at 262,144 tokens. Compare Qwen3-32B at 8 GiB (32k) and 64 GiB (262k).

### Choosing a design: the 2026 evidence

Three families now compete for long context:

| Family | 2025-2026 examples | Saves | Main risk |
|---|---|---|---|
| Sparse selection | DSA (DeepSeek-V3.2, GLM-5, Mistral Large 4), QSA (Qwen4), MSA (MiniMax-M3/M4) | compute and bytes read | no capacity gain; indexer cost; custom kernels |
| Compression | MLA, local/global windows, CSA/HCA (DeepSeek-V4) | stored KV and bytes read | lossy; must be trained in |
| Linear/SSM hybrid | Gated DeltaNet (Qwen3.5-Qwen4, Olmo Hybrid), KDA (Kimi Linear, K3), Mamba-2 (NVIDIA Nemotron) | stored KV (only 1 layer in 4 grows) and decode compute | recall; less mature serving |

**The agentic penalty.** Two 2026 reports show that short-context metrics hide the cost of aggressive KV savings:

- **MiniMax-M2** (series report, May 2026). A sliding-window hybrid matched full attention on MMLU (85.6 vs 85.5) but lost on RULER-128K common-word extraction (72.0 vs 90.0), and after SFT on SWE-bench Verified (50.2 vs 54.7) and $\tau^2$-Bench telecom (21.0 vs 32.5). M2 shipped full GQA attention in all 62 layers.
- **Mistral Large 4** (technical report, Oct 2026). MLA with 1 full-attention layer in 4 and 512-token windows elsewhere, plus cross-layer KV sharing and YOCO, cut the KV cache $16\times$ at negligible perplexity cost. But SFT checkpoints were poor on long-context agentic tasks (SWE-bench, BrowseComp); SWE-bench fell going from full attention to windows, and again with cross-layer sharing. They did **model surgery** mid-pretraining back to (almost) full attention (they kept YOCO), then converted to DSA.

Rule: never pick an attention layout on perplexity or short benchmarks. Compare candidates at your target context, after a short SFT, on agentic and long-context retrieval tasks.

The decision rule for a 30-40B model:

1. **Default: GQA (8 KV heads) full attention, plus FlashAttention** and an FP8 KV cache at serving time. Every stack supports it; MiniMax-M2 shipped it, and Mistral Large 4 went back to (almost) full attention after its KV-saving design failed.
2. **Local/global interleaving** (3:1 or 5:1) is still standard at your size (Gemma 4 31B, Olmo 3 32B, Muse Glimmer 30B) and cuts the cache about 3-6$\times$ at long context. Use windows of 1K-4K (Mistral's failed design used 512), and run the agentic check above before you commit.
3. **Consider MLA** if KV-cache capacity at long context is the binding cost and your serving stack supports it (vLLM and SGLang do). It costs more engineering than GQA.
4. **Add DSA-style selection by continued pretraining** when long-context latency is the binding cost (V3.2, GLM-5, Mistral Large 4 all did this to an existing model). It does not shrink the cache.
5. **Consider a 3:1 linear hybrid** (Gated DeltaNet or KDA) to serve very long contexts at high concurrency (agent trajectories, RL rollouts), if you have kernel support (FLA, vLLM/SGLang hybrid caches) and the evaluation budget to catch recall regressions. Olmo Hybrid, Qwen3.5-27B and Qwen4-35B-A3B show it works at your size.

## How frontier labs do it

- **Meta:** Llama 3 (2024) uses GQA-8 full attention at 8B-405B, with document masking. Muse Glimmer 30B (Aug 2026), the closest published design to a 30-40B target, is dense with GQA 32:2, 3:1 local (2,048 window) : global, RoPE only on local layers and gated attention.
- **Qwen:** Qwen3-32B (Apr 2025) uses GQA-8 full attention with QK-norm (M10). Qwen3-Next, Qwen3.5 and Qwen3.6 (Sep 2025-Apr 2026) use 3:1 Gated DeltaNet : gated attention; Qwen4-35B-A3B (Dec 2026, [repo](https://github.com/QwenLM/Qwen4)) swaps the attention layers for QSA and has a 1M-token native context.
- **DeepSeek:** MLA (V2/V3, 2024); DSA added by continued training (V3.2, Sep-Dec 2025); CSA/HCA compressed attention at 10% of V3.2's KV cache at 1M tokens ([V4](https://arxiv.org/abs/2606.19348), Apr 2026); cross-layer KV reuse plus an FP4 KV cache, 890 bytes per token ([V4.1-Flash](https://arxiv.org/abs/2609.19969), Sep 2026).
- **Moonshot:** Kimi K2 (Jul 2025) uses MLA with 64 heads instead of 128; its report says 128 heads would cost 83% more inference FLOPs at 128k for 0.5-1.2% better validation loss. Kimi Linear (Oct 2025, KDA : MLA) and [Kimi K3](https://arxiv.org/abs/2607.24653) (Jul 2026, KDA : gated MLA; 2.8T / 104B active, 1M context) are 3:1 hybrids with NoPE in the MLA layers.
- **Google:** Gemma 2 (1:1, window 4,096), Gemma 3 (5:1, window 1,024), Gemma 4 (2026: 5:1, window 1,024, $K = V$ in global layers).
- **OpenAI gpt-oss (Aug 2025):** alternating 128-token banded and dense layers, GQA-8, learned softmax sinks, YaRN to 131,072 tokens.
- **Ai2:** Olmo 3 (Nov 2025) 3:1 window (4,096) : full; Olmo Hybrid (Apr 2026) swaps the window layers for Gated DeltaNet.
- **MiniMax:** linear hybrid (01, Jan 2025) → full GQA attention (M2, Oct 2025) → block-sparse attention on GQA ([MSA](https://arxiv.org/abs/2606.13392), June 2026, M3) → [MSA2](https://arxiv.org/abs/2612.07395) (Dec 2026, M4).
- **Mistral Large 4 (Oct 2026), GLM-5 (Feb 2026):** MLA MoEs with DSA added by continued training; Mistral's report documents the agentic penalty.
- **Kernels:** FlashAttention-2/3 or cuDNN in every training stack; FlashAttention-4 on Blackwell; the FLA library for linear-attention layers; DeepSeek's FlashMLA for MLA and DSA decode.

## Common mistakes and misconceptions

- "FlashAttention approximates attention to make it fast" → It computes exactly the same function; it only changes the order of operations and avoids writing the $N \times N$ matrix to HBM. Differences are floating-point rounding.
- "GQA reduces attention FLOPs" → Each query head still does its own $QK^\top$ and $PV$. GQA cuts KV-cache bytes and K/V projection parameters, which is what decode is bound by.
- "Sparse attention (NSA, DSA) shrinks the KV cache" → Selection reduces compute and bytes read per query; the full cache (plus indexer keys) must still be stored because any token can be selected later. Only compression (MLA, windows, CSA/HCA) or a fixed state shrinks storage.
- "Sliding-window layers cannot see beyond $W$ tokens" → Reach grows by $W$ per layer, up to $L \cdot W$, but lossily; hence the global layers.
- "MLA caches one compressed vector, so its cache is $d_c$ per token" → It also caches the shared decoupled RoPE key: $d_c + d_h^R = 512 + 64 = 576$ elements per token per layer in DeepSeek-V3.
- "Linear attention / Mamba makes attention obsolete" → A fixed-size state loses on associative recall and copying; every strong 2025-2026 linear-attention model is a hybrid with some full attention.
- "If perplexity and MMLU do not move, the KV-saving layout is free" → MiniMax-M2 and Mistral Large 4 both saw sliding-window and KV-sharing designs match on perplexity and short benchmarks but lose on 128k retrieval and agentic tasks after SFT. Evaluate long-context agentic tasks before choosing.
- "KV cache in GB = $L \cdot n_{kv} \cdot d_h \cdot s$" → Forgot the factor 2 for K and V and the bytes per element (2 for bf16, 1 for FP8); also 1 GiB $= 2^{30}$ bytes $\ne$ 1 GB $= 10^9$ bytes.

## Lab

**L03 · Attention, RoPE and GQA** (`labs/l03_attention/`). The lab is shared with M06 and M08. Its attention module takes `n_kv_heads`: with `n_kv_heads == n_heads` it is multi-head attention, with `n_kv_heads == 1` it is MQA, and anything between is GQA. After this lesson, run the GQA tests and check that you can say why a GQA layer's K/V projections, and its KV cache, shrink by `n_heads / n_kv_heads`.

```bash
uv run pytest tests/labs/test_l03_attention.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l03_attention.py   # your attempt
```


## Read more

- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) — GQA and checkpoint uptraining.
- [DeepSeek-V2](https://arxiv.org/abs/2405.04434) — Section 2.1 is the definitive MLA description, with the KV-cache comparison table and decoupled RoPE.
- [FlashAttention](https://arxiv.org/abs/2205.14135), [FlashAttention-2](https://arxiv.org/abs/2307.08691), [FlashAttention-3](https://arxiv.org/abs/2407.08608), [FlashAttention-4](https://arxiv.org/abs/2603.05451) — read FA1's Algorithm 1 and IO analysis first; the others show how hardware changes the kernel.
- [Native Sparse Attention](https://arxiv.org/abs/2502.11089) — the three-branch design and why sparsity must be hardware-aligned and trained natively.
- [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) — Section 2 has the DSA indexer and the two-stage training recipe.
- [DeepSeek-V4](https://arxiv.org/abs/2606.19348) — Section 2.3: CSA/HCA compressed attention, shared-KV MQA, and the KV/FLOPs accounting at 1M tokens.
- [Transformers are SSMs (Mamba-2)](https://arxiv.org/abs/2405.21060) — state space duality: SSMs and linear attention as one family.
- [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464) — the layer used by Qwen3-Next to Qwen4 and Olmo Hybrid.
- [Kimi Linear](https://arxiv.org/abs/2510.26692) — KDA, a 3:1 hybrid with MLA, and a controlled comparison with full attention.
- [The MiniMax-M2 Series](https://arxiv.org/abs/2605.26494) — the sliding-window-hybrid vs full-attention ablation (Tables 2-3); read with MiniMax's earlier blog [Why Did M2 End Up as a Full Attention Model?](https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model).
- [Mistral Large 4 technical report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/assets/technical_report.pdf) — Section 3: the agentic penalty of a 16x KV cut, model surgery back to (almost) full attention, and DSA conversion.
- [Zoology: Measuring and Improving Recall in Efficient Language Models](https://arxiv.org/abs/2312.04927) — why associative recall is the weak point of fixed-state models.

## Key terms

- **KV cache** — stored keys and values of past tokens, size $2 L n_{kv} d_h b s B$ bytes for standard attention.
- **MQA / GQA** — all query heads share one K/V head (MQA), or each group of query heads shares one ($1 < n_{kv} < n_h$, GQA).
- **MLA** — multi-head latent attention: cache a low-rank latent $c_t$ (plus a shared RoPE key) and reconstruct per-head K/V from it.
- **Weight absorption** — folding MLA's up-projections into the query and output projections so attention runs directly on cached latents.
- **Decoupled RoPE** — MLA's separate small RoPE query/key part that carries position, keeping the latent part position-free.
- **Sliding-window attention (SWA)** — each token attends only to the last $W$ tokens; cache is a rolling buffer of $W$ entries.
- **Local/global interleaving** — mixing many SWA layers with a few full-attention layers (e.g. 5:1 in Gemma 3).
- **Online softmax** — computing softmax block by block with a running max and normalizer, rescaling by $e^{m - m'}$.
- **NSA** — Native Sparse Attention: compressed, selected and sliding-window branches mixed by learned gates.
- **DSA** — DeepSeek Sparse Attention: a lightning indexer scores past tokens and the main attention uses the top $k$ (2048).
- **CSA / HCA** — DeepSeek-V4's compressed attention: merge every 4 tokens into one KV entry and select top-$k$ (CSA), or merge every 128 and attend densely (HCA).
- **Agentic penalty** — the loss on long-context agentic tasks from KV-saving designs that looks free on perplexity (Mistral Large 4's term).
- **Linear attention** — attention with a factorizable similarity, computable as an RNN over a matrix state $S_t$.
- **State space duality (SSD)** — Mamba-2's result that a scalar-decay SSM equals masked linear attention.
- **Delta rule** — state update $S_t = S_{t-1}(I - \beta k k^\top) + \beta v k^\top$ that overwrites the value stored at key $k$.
- **Gated DeltaNet** — delta rule plus a decay gate $\alpha_t$; KDA makes the gate per-channel.
- **Gated attention** — attention whose output is multiplied by a learned per-head sigmoid gate.
