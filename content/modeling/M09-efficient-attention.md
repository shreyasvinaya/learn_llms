# M09 · Efficient Attention and Sequence Mixers

> At 30-40B parameters, attention is where long context turns into money: the KV cache sets how many users fit on a GPU, the score computation sets prefill speed, and the choice between GQA, MLA, sliding windows, sparse attention and linear-attention hybrids is the most important architecture decision you make after "dense or MoE".

## Learning goals

- You can derive the KV-cache size of any attention variant (MHA, MQA, GQA, MLA, sliding window, hybrid) and compute it in GiB for a real model at a given context length and batch size.
- You can explain how MLA compresses keys and values into a latent vector, why it needs a decoupled RoPE key, and why at inference it behaves like multi-query attention.
- You can explain FlashAttention's tiling and online softmax, derive the rescaling update, and say why the result is exact and what FlashAttention-2, -3 and -4 changed.
- You can explain how Native Sparse Attention and DeepSeek Sparse Attention pick tokens, what they save (compute and memory bandwidth) and what they do not save (KV-cache capacity).
- You can write linear attention, Mamba-2 and gated DeltaNet as recurrences on a fixed-size state and explain the recall weakness that a fixed state brings.
- You can describe the layer layouts of Jamba, MiniMax-01, Qwen3-Next, Qwen3.5 and Kimi Linear, and decide when a hybrid is worth it for your own 30-40B model.

## Watch first

- [How Attention Got So Efficient [GQA/MLA/DSA]](https://www.youtube.com/watch?v=Y-o545eYjXM) — Jia-Bin Huang, ~29 min. The clearest single walk from KV caching through MQA, GQA, MLA (including decoupled RoPE) to DeepSeek Sparse Attention. Watch it first, then read the math here.
- [How DeepSeek Rewrote the Transformer [MLA]](https://www.youtube.com/watch?v=0VLAoVGf_74) — Welch Labs, ~18 min. Visual intuition for why caching a low-rank latent instead of per-head keys and values works, and the "weight absorption" trick.
- [FlashAttention - Tri Dao | Stanford MLSys #67](https://www.youtube.com/watch?v=gMOAud7hZg4) — Stanford MLSys Seminars, ~59 min. The author explains IO-awareness, tiling and recomputation. Watch for the GPU memory hierarchy slide: it is the whole argument.
- [Linear Attention and Beyond (Interactive Tutorial with Songlin Yang)](https://www.youtube.com/watch?v=d0HJvGSWw8A) — Sasha Rush, ~1 h 27 min. The author of the flash-linear-attention library explains linear attention, gating, the delta rule and chunkwise training. Watch for the "state as a memory you write to" framing.
- [Stanford CS25: Transformers United V6 I On the Tradeoffs of State Space Models and Transformers](https://www.youtube.com/watch?v=OyimE74UMF8) — Stanford Online (guest speaker Albert Gu), ~1 h 17 min, April 2026. The Mamba author on what SSMs are good and bad at compared with attention, and why hybrids win in practice.

## Where the cost of attention goes

Before optimizing attention, know which resource you are short of. Self-attention for one head computes

$$
S = \frac{QK^\top}{\sqrt{d_h}}, \qquad P = \operatorname{softmax}_{\text{row}}(S + M), \qquad O = PV,
$$

where $Q, K, V \in \mathbb{R}^{N \times d_h}$ are the queries, keys and values of $N$ tokens, $d_h$ is the head dimension, and $M$ is the causal mask ($0$ on and below the diagonal, $-\infty$ above). A layer has $n_h$ query heads; the model has $L$ layers.

### Prefill vs decode

Inference has two phases with different bottlenecks.

- **Prefill** processes the whole prompt at once. The $QK^\top$ and $PV$ products are large matrix multiplications, so prefill is usually **compute-bound**. Their cost is $\approx 4 N^2 d_h$ FLOPs per head per layer (two matmuls, 2 FLOPs per multiply-add), halved by the causal mask. This grows with the square of the prompt length.
- **Decode** generates one token at a time. Each new token's query must read the keys and values of every earlier token. The arithmetic per byte read is tiny, so decode is **memory-bandwidth-bound**: the time per token is roughly (weights read + KV cache read) / HBM bandwidth.

A quick sanity number: for Qwen3-32B ($L = 64$ layers, $n_h = 64$ query heads, $d_h = 128$), the attention FLOPs for one decoded token at position $s = 32{,}768$ are $4 \cdot s \cdot n_h d_h \cdot L = 4 \cdot 32768 \cdot 8192 \cdot 64 \approx 6.9 \times 10^{10}$ FLOPs. The weight matmuls cost $2N_{\text{params}} \approx 2 \cdot 32.8 \times 10^9 = 6.6 \times 10^{10}$ FLOPs. So at 32k context, attention already costs as much compute as the whole rest of the model, and it keeps growing linearly with $s$ while the weight cost stays fixed.

### The KV cache formula

During decode we cache every past token's keys and values so we do not recompute them. Per token, each layer stores one key vector and one value vector per **key-value head**. With $n_{kv}$ KV heads, $b$ bytes per element, sequence length $s$ and batch size $B$:

$$
\text{KV bytes} = 2 \cdot L \cdot n_{kv} \cdot d_h \cdot b \cdot s \cdot B .
$$

The leading 2 is for K and V. Everything in the first half of this lesson is a way to shrink one of these factors: $n_{kv}$ (MQA, GQA), $n_{kv} d_h$ as a whole (MLA), $s$ in most layers (sliding windows), the part of $s$ that is read per step (sparse attention), or the dependence on $s$ altogether (linear attention and SSMs).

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

The cache per token per layer is $c_t^{KV}$ plus $k_t^R$: $d_c + d_h^R$ elements. DeepSeek-V2/V3 use $d_c = 512 = 4 d_h$ and $d_h^R = 64 = d_h/2$ (with $d_h = 128$), so the cache is $576$ elements per token per layer. The DeepSeek-V2 paper puts this as "equal to GQA with only 2.25 groups" ($576 / (2 \cdot 128) = 2.25$) and reports it cut the KV cache by 93.3% relative to their earlier 67B MHA model. MLA also compresses queries (DeepSeek-V3: $d_c' = 1536$) to save activation memory in training; that does not affect the cache.

**Quality.** The DeepSeek-V2 paper reports MLA matching or beating MHA in its ablations, while GQA and MQA lose quality. Treat that as "reported in one lab's ablation", but note that Kimi K2 (2025) also chose MLA.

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
| Gemma 4 31B (2026, from its config) | 5 : 1 | 1,024 | 50 local + 10 global layers |

The Gemma 3 report states the goal directly: reduce "the KV-cache memory that tends to explode with long context" by "increasing the ratio of local to global attention layers, and keeping the span on local attention short."

gpt-oss adds one more detail: each head has a learned bias added to the **softmax denominator**, so a head can put weight on "nothing" instead of being forced to spread probability over the 128 visible tokens. The model card describes it as "similar to off-by-one attention and attention sinks". This matters most for short windows, where the usual attention-sink token (the first token, see M08) has scrolled out of view.

### Worked example: Gemma 3 27B and gpt-oss KV cache

Gemma 3 27B: 62 layers, 16 KV heads, $d_h = 128$, bf16. Per token per layer: $2 \cdot 16 \cdot 128 \cdot 2 = 8{,}192$ bytes. With a 5:1 pattern over 62 layers there are 10 global and 52 local layers.

At $s = 32{,}768$:

- global: $10 \cdot 8192 \cdot 32768 = 2.5$ GiB
- local: $52 \cdot 8192 \cdot 1024 = 0.41$ GiB (capped at the window)
- total $\approx 2.91$ GiB, against $62 \cdot 8192 \cdot 32768 = 15.5$ GiB if all layers were global, i.e. **19%** of the all-global cache.

At 128k context the gap widens: 10.4 GiB versus 62 GiB. The local part stays flat; the cost is dominated by the few global layers.

gpt-oss-120b (36 layers, 8 KV heads, $d_h = 64$, 18 dense + 18 banded with $W = 128$) at 131,072 tokens: $18 \cdot 2 \cdot 8 \cdot 64 \cdot 2 \cdot 131072 = 4.5$ GiB, versus 9.0 GiB if all 36 layers were dense.

The same arithmetic for OLMo 3 32B (64 layers, 8 KV heads, 16 global + 48 local with $W = 4096$) at 65,536 tokens gives 4.75 GiB versus 16 GiB.

## FlashAttention: IO-aware exact attention

### Why naive attention is memory-bound

A GPU has a small, fast on-chip memory (SRAM: registers and shared memory, a few hundred KB per streaming multiprocessor) and a large, slower off-chip memory (HBM: 80-192 GB, a few TB/s). Naive attention computes $S$, writes it to HBM, reads it back for softmax, writes $P$, reads it back for $PV$. For $N = 32{,}768$ the score matrix of one head in bf16 is $32768^2 \cdot 2$ bytes $= 2$ GiB; for 64 heads it is 128 GiB per sequence per layer. That does not fit, and even when it fits, the elementwise softmax spends its time moving bytes, not computing.

FlashAttention (Dao et al., 2022) never writes $S$ or $P$ to HBM. It splits $Q$ into row blocks and $K, V$ into column blocks sized to fit in SRAM, and for each query block streams over all key/value blocks, keeping a running output. The paper's IO analysis: standard attention needs $\Theta(Nd_h + N^2)$ HBM accesses; FlashAttention needs $\Theta(N^2 d_h^2 / M)$, where $M$ is the SRAM size. With $d_h = 128$ and $M$ around 100k elements, $d_h^2/M$ is well below 1, so far fewer bytes move. Memory for the forward pass drops from $O(N^2)$ to $O(N)$.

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

- **FlashAttention-2** (Dao, 2023; A100). Fewer non-matmul FLOPs (keep $\tilde{o}$ unnormalized and divide once at the end), parallelism over the sequence dimension as well as batch and heads (good for long sequences with small batches), and a better split of work between warps inside a block (split $Q$ across warps instead of $K$, which avoids shared-memory reductions). The paper reports 50-73% of the A100's peak FLOPs/s in the forward pass, about $2\times$ FlashAttention-1.
- **FlashAttention-3** (Shah, Bikshandi, Zhang, Thakkar, Ramani, Dao, 2024; H100). On H100, FlashAttention-2 reached only 35% utilization. FA3 uses Hopper's asynchronous hardware: producer warps load tiles with the Tensor Memory Accelerator (TMA) while consumer warps run the matmuls; "ping-pong" scheduling overlaps the softmax of one warpgroup with the matmuls of another; and FP8 support with block quantization and "incoherent processing" (a random orthogonal Hadamard transform that spreads outliers). Reported: up to 740 TFLOPs/s in FP16 (75% utilization), close to 1.2 PFLOPs/s in FP8, and 2.6$\times$ lower FP8 error than a baseline FP8 attention.
- **FlashAttention-4** (Zadouri, Hoehnerbach, Shah, Liu, Thakkar, Dao, arXiv March 2026, MLSys 2026; B200). From H100 to B200, BF16 tensor-core throughput rose from about 1 to 2.25 PFLOPs/s while the special-function units that compute `exp` and the shared-memory bandwidth did not grow. So the softmax exponential became the bottleneck. FA4 uses fully asynchronous matmul pipelines and emulates part of the `exp2` calls in software on the regular FMA units, alongside the hardware exponential unit. Reported: up to 1613 TFLOPs/s in BF16 (71% utilization), $1.3\times$ over cuDNN 9.13 (arXiv v1 numbers; the MLSys version reports slightly different figures). Kernels are written in CuTe-DSL (Python).

The lesson: the algorithm (tiling + online softmax + recomputation) is fixed since 2022; each new version re-balances it for the new ratio of matmul throughput to memory bandwidth to exponential throughput. If you want to build the kernel yourself, Umar Jamil's [7.5-hour derivation in Triton](https://www.youtube.com/watch?v=zy8ChVd_oTM) is the most complete walkthrough.

## Sparse attention: NSA and DSA

FlashAttention makes full attention fast, but the work is still $O(N^2)$ in prefill and $O(N)$ bytes per decoded token. Sparse attention asks: does each query need *all* past tokens? Fixed patterns (strided, block-local) lost quality. The 2025 designs are **learned and content-dependent**, and **trained with the sparsity on**, not bolted on after training.

### Native Sparse Attention (NSA)

NSA (Yuan et al., DeepSeek-AI with Peking University and University of Washington, February 2025; ACL 2025) gives each query three branches and mixes them with learned gates:

$$
o_t = \sum_{c \in \{\text{cmp},\, \text{slc},\, \text{win}\}} g_t^{c}\, \operatorname{Attn}\!\big(q_t,\, \tilde{K}_t^{c},\, \tilde{V}_t^{c}\big), \qquad g_t^c \in [0, 1],
$$

where $g_t^c$ comes from an MLP with a sigmoid on the input.

1. **Compressed (cmp):** the past is cut into blocks of $l = 32$ tokens with stride $d = 16$; a small learned MLP turns each block into one key and one value. This gives a coarse view of everything.
2. **Selected (slc):** the attention scores from the compressed branch rank blocks of $l' = 64$ tokens; the query attends at full resolution to the top $n = 16$ blocks (including 1 fixed initial block and 2 local blocks).
3. **Window (win):** a sliding window of $w = 512$ recent tokens, so local patterns do not dominate the other two branches.

At 64k context this is about $4{,}095$ compressed tokens $+\ 16 \cdot 64 = 1{,}024$ selected $+\ 512$ window $\approx 5.6$k tokens attended instead of 65,536, about $11.6\times$ fewer, which matches the paper's reported $11.6\times$ decoding speedup (measured by memory access volume). Training speedups at 64k were reported as up to $9.0\times$ forward and $6.0\times$ backward. **Hardware alignment:** all query heads of a GQA group share the same selected blocks, so the kernel loads each selected KV block once for the whole group in contiguous chunks; per-head token-level selection would be scattered memory reads and would lose to FlashAttention. The paper trained a 27B-total / 3B-active MoE on about 270B tokens with NSA from scratch and reported it matching or beating full attention.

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

**What sparse attention does not save.** Both NSA and DSA reduce the compute and the **bytes read** per query, but any past token might be selected later, so the full KV cache (plus, for DSA, the indexer keys) must still be **kept**. Capacity per GPU does not improve the way it does with GQA, MLA or SWA; latency and throughput at long context do.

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

A fixed state of $d_k \times d_v$ numbers per head cannot store an unbounded number of distinct key-value pairs. On **associative recall** ("earlier the text said `key → value`; now `key → ?`") and **copying** tasks, pure linear-attention and SSM models fall behind attention as the number of items grows: Zoology (Arora et al., 2023) traced most of the quality gap between gated-convolution/linear models and attention to recall, and "Repeat After Me" (Jelassi et al., 2024) showed that transformers copy long strings that same-size SSMs cannot. Attention's cache is lossless: it can always look back. This is the root reason the field moved from "replace attention" to "keep a little attention".

Worked number, for scale. Qwen3.5-27B (a 2026 dense hybrid, from its config) has 48 Gated DeltaNet layers with 48 value heads of $128 \times 128$ state each: $48 \cdot 48 \cdot 128 \cdot 128 = 37.7$M numbers, 72 MiB in bf16 (144 MiB in fp32), the same at 1k or 1M tokens. Its 16 full-attention layers (4 KV heads, $d_h = 256$) cost $16 \cdot 2 \cdot 4 \cdot 256 \cdot 2 = 64$ KiB per token: 2 GiB at 32k and 16 GiB at 262,144 tokens. Compare Qwen3-32B at 8 GiB (32k) and 64 GiB (262k).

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
| Jamba (AI21, Mar 2024) | Mamba + attention | 7 : 1 | 52B total / 12B active MoE | KV cache 4 GB at 256K vs 32 GB for Mixtral (reported) |
| MiniMax-01 (Jan 2025) | Lightning (linear) attention + softmax | 7 : 1 | 456B / 45.9B, 80 layers | 1M-token training context |
| Nemotron-H (NVIDIA, Apr 2025) | Mamba + attention | majority of layers Mamba | 8B, 56B | reported up to 3$\times$ faster inference than similar transformers |
| Qwen3-Next-80B-A3B (Sep 2025) | Gated DeltaNet + gated attention | 3 : 1 | 80B / 3B, 48 layers | reported 10% of Qwen3-32B's training cost and >10$\times$ throughput beyond 32K context |
| Kimi Linear (Oct 2025) | KDA + MLA | 3 : 1 | 48B / 3B | MLA layers use NoPE; up to 75% less KV cache and up to 6$\times$ decode throughput at 1M vs full MLA |
| Qwen3.5 (Feb 2026) | Gated DeltaNet + gated attention | 3 : 1 | 397B-A17B flagship; dense 27B (64 layers) | brings the Qwen3-Next layout into the main model line |

Two design details recur:

- **Gated attention.** The full-attention layers in Qwen3-Next and Qwen3.5 apply a head-specific sigmoid gate after attention, $o' = o \odot \sigma(x W_g)$. The Qwen paper on it (2025) reports better loss and stability over 30 variants of 15B MoE and 1.7B dense models, and that it mitigates the attention-sink effect.
- **Position.** Linear layers are causal recurrences, so they already know order. Kimi Linear drops RoPE from its MLA layers entirely; Qwen3-Next applies RoPE to only 64 of 256 head dimensions (partial RoPE, see M08).

### When a hybrid makes sense

The counter-example is as important as the examples. **MiniMax-M2 (October 2025) went back to full attention** after MiniMax-01's hybrid. Their blog post explains why: hybrids matched full attention on standard benchmarks at small scale but showed deficits in complex multi-hop reasoning at larger scale; evaluation signals for those failures are expensive to get; linear attention was more sensitive to numerical precision; prefix caching and speculative decoding were not yet mature for recurrent states; and a sliding-window hybrid attempt degraded as context grew. In their words, "efficient attention still has some way to go before it can definitively beat full attention." MiniMax M3 (June 2026) then moved to sparse attention rather than linear attention (reported: a GQA backbone with learned block selection, "MiniMax Sparse Attention").

So the decision rule for a 30-40B model:

1. **Default: GQA (8 KV heads) full attention, plus FlashAttention.** It is what every stack supports, every inference engine optimizes, and every recipe was tuned for. Add **3:1 or 5:1 sliding-window interleaving** (OLMo 3, Gemma 3) if long-context serving cost matters; it is low risk and well supported.
2. **Consider MLA** if KV-cache capacity at long context is the binding cost and your serving stack supports it (vLLM and SGLang do for DeepSeek-style models). It costs more engineering than GQA.
3. **Consider sparse attention (DSA-style)** when prefill and decode latency at 64k-1M context is the binding cost; it does not shrink the cache.
4. **Consider a linear/SSM hybrid** (3:1 Gated DeltaNet or KDA to full attention) when you will serve very long contexts (agent trajectories, long reasoning traces, long RL rollouts) at high concurrency, and you have kernel support (FLA, vLLM/SGLang hybrid caches) and the evaluation budget to catch multi-hop and retrieval regressions at scale. Qwen3.5-27B shows a dense hybrid at your target size is now a shipped option, not a research toy.

## How frontier labs do it

- **Llama 3 (Meta, 2024):** GQA with 8 KV heads at 8B, 70B and 405B; full attention in every layer; document masking during pretraining so tokens do not attend across documents packed into one sequence.
- **Qwen3 dense (Alibaba, May 2025):** GQA, 8 KV heads for Qwen3-32B, full attention, QK-norm (see M10). **Qwen3-Next (Sep 2025)** and **Qwen3.5 (Feb 2026)** switched to 3:1 Gated DeltaNet : gated attention hybrids.
- **DeepSeek-V2/V3 (2024) and Kimi K2 (2025):** MLA with $d_c = 512$, $d_h^R = 64$. Kimi K2 cut heads from DeepSeek-V3's 128 to 64; its report says 128 heads would mean 83% more inference FLOPs at 128k context for only about 0.5-1.2% better validation loss.
- **DeepSeek-V3.2 (Sep-Dec 2025):** DSA on top of MLA, top-2048 tokens, added by about 945B tokens of continued training, to cut long-context serving cost.
- **Gemma 2 / 3 (Google, 2024-2025):** local/global interleaving, 1:1 with a 4,096 window then 5:1 with a 1,024 window. The 2026 Gemma 4 31B config keeps 5:1 with a 1,024 window.
- **gpt-oss (OpenAI, Aug 2025):** alternating 128-token banded and dense layers, GQA with 8 KV heads, learned per-head softmax-denominator bias ("sinks"), YaRN to 131,072 tokens.
- **OLMo 3 (Ai2, Nov-Dec 2025):** 3:1 sliding window (4,096) to full attention, YaRN applied for 65K context.
- **Hybrids:** AI21 Jamba (2024), MiniMax-01 (2025), NVIDIA Nemotron-H (2025), Moonshot Kimi Linear (2025). Moonshot's Kimi K3 (July 2026) is reported by vLLM's launch post as a KDA-plus-periodic-full-attention MoE with 1M context. MiniMax went hybrid, then back to full attention (M2), then to sparse attention (M3).
- **Kernels:** FlashAttention-2/3 (and cuDNN fused attention) in essentially every training stack; FlashAttention-4 for Blackwell (2026); the FLA library for linear-attention layers.

## Common mistakes and misconceptions

- "FlashAttention approximates attention to make it fast" → It computes exactly the same function; it only changes the order of operations and avoids writing the $N \times N$ matrix to HBM. Differences are floating-point rounding.
- "GQA reduces attention FLOPs" → Each query head still does its own $QK^\top$ and $PV$. GQA cuts KV-cache bytes and K/V projection parameters, which is what decode is bound by.
- "Sparse attention (NSA, DSA) shrinks the KV cache" → It reduces compute and bytes read per query; the full cache (plus indexer keys for DSA) must still be stored because any token can be selected later.
- "Sliding-window layers cannot see beyond $W$ tokens" → Information propagates $W$ tokens per layer, so the theoretical reach is $L \cdot W$; but it is lossy, which is why every modern design keeps some global layers.
- "MLA caches one compressed vector, so its cache is $d_c$ per token" → It also caches the shared decoupled RoPE key: $d_c + d_h^R = 512 + 64 = 576$ elements per token per layer in DeepSeek-V3.
- "Linear attention / Mamba makes attention obsolete" → A fixed-size state loses on associative recall and copying; all strong 2025-2026 linear-attention models are hybrids with some full attention, and MiniMax-M2 returned to full attention after scale-up problems.
- "KV cache in GB = $L \cdot n_{kv} \cdot d_h \cdot s$" → Forgot the factor 2 for K and V and the bytes per element (2 for bf16, 1 for FP8); also 1 GiB $= 2^{30}$ bytes $\ne$ 1 GB $= 10^9$ bytes.

## Read more

- [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) — Shazeer 2019, the MQA paper; short and clear on why decode is memory-bound.
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) — GQA and checkpoint uptraining.
- [DeepSeek-V2](https://arxiv.org/abs/2405.04434) — Section 2.1 is the definitive MLA description, with the KV-cache comparison table and decoupled RoPE.
- [FlashAttention](https://arxiv.org/abs/2205.14135), [FlashAttention-2](https://arxiv.org/abs/2307.08691), [FlashAttention-3](https://arxiv.org/abs/2407.08608), [FlashAttention-4](https://arxiv.org/abs/2603.05451) — read FA1's Algorithm 1 and IO analysis first; the others show how hardware changes the kernel.
- [Native Sparse Attention](https://arxiv.org/abs/2502.11089) — the three-branch design and why sparsity must be hardware-aligned and trained natively.
- [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) — Section 2 has the DSA indexer and the two-stage training recipe.
- [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786) — local/global ratio and window ablations against KV-cache memory.
- [Transformers are SSMs (Mamba-2)](https://arxiv.org/abs/2405.21060) — state space duality: SSMs and linear attention as one family.
- [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464) — the layer used by Qwen3-Next and Qwen3.5.
- [Kimi Linear](https://arxiv.org/abs/2510.26692) — KDA, a 3:1 hybrid with MLA, and a controlled comparison with full attention.
- [Why Did M2 End Up as a Full Attention Model?](https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model) — MiniMax's candid account of hybrid attention failing at scale; read before betting on a hybrid.
- [Zoology: Measuring and Improving Recall in Efficient Language Models](https://arxiv.org/abs/2312.04927) — why associative recall is the weak point of fixed-state models.

## Key terms

- **KV cache** — stored keys and values of past tokens, size $2 L n_{kv} d_h b s B$ bytes for standard attention.
- **Prefill / decode** — processing the prompt in parallel (compute-bound) vs generating one token at a time (memory-bandwidth-bound).
- **MQA** — multi-query attention: all query heads share one K/V head.
- **GQA** — grouped-query attention: query heads in a group share one K/V head; $n_{kv}$ between 1 and $n_h$.
- **MLA** — multi-head latent attention: cache a low-rank latent $c_t$ (plus a shared RoPE key) and reconstruct per-head K/V from it.
- **Weight absorption** — folding MLA's up-projections into the query and output projections so attention runs directly on cached latents.
- **Decoupled RoPE** — MLA's separate small RoPE query/key part that carries position, keeping the latent part position-free.
- **Sliding-window attention (SWA)** — each token attends only to the last $W$ tokens; cache is a rolling buffer of $W$ entries.
- **Local/global interleaving** — mixing many SWA layers with a few full-attention layers (e.g. 5:1 in Gemma 3).
- **Online softmax** — computing softmax block by block with a running max and normalizer, rescaling by $e^{m - m'}$.
- **IO-aware** — designed to minimize reads and writes between HBM and on-chip SRAM, not just FLOPs.
- **NSA** — Native Sparse Attention: compressed, selected and sliding-window branches mixed by learned gates.
- **DSA** — DeepSeek Sparse Attention: a lightning indexer scores past tokens and the main attention uses the top $k$ (2048).
- **Linear attention** — attention with a factorizable similarity, computable as an RNN over a matrix state $S_t$.
- **Selective SSM (Mamba)** — a state-space recurrence whose parameters $B_t, C_t, \Delta_t$ depend on the input.
- **State space duality (SSD)** — Mamba-2's result that a scalar-decay SSM equals masked linear attention.
- **Delta rule** — state update $S_t = S_{t-1}(I - \beta k k^\top) + \beta v k^\top$ that overwrites the value stored at key $k$.
- **Gated DeltaNet** — delta rule plus a decay gate $\alpha_t$; KDA makes the gate per-channel.
- **Hybrid model** — a stack mixing linear/SSM layers with some full-attention layers, often 3:1 or 7:1.
- **Gated attention** — attention whose output is multiplied by a learned per-head sigmoid gate.
