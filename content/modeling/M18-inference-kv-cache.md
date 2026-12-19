# M18 · Inference: KV Cache, Batching and Quantization

> A 30-40B model is trained once but served billions of times: the KV cache decides how many users fit on a GPU, batching decides what a token costs, and quantization decides whether the model fits on one GPU or needs two.

## Learning goals

- You can explain why prefill is compute-bound and decode is memory-bandwidth-bound, using arithmetic intensity and the roofline of a real GPU.
- You can compute the KV-cache size of a GQA or MLA model at any context length and batch size, turn it into "how many concurrent users fit", and compare it with 2026 compressed caches.
- You can implement greedy, temperature, top-k, top-p and min-p sampling and repetition/frequency/presence penalties, and say what each one fixes.
- You can explain continuous batching, PagedAttention, prefix caching (RadixAttention), chunked prefill and disaggregated prefill/decode, and which problem each one solves.
- You can compare weight quantization (INT8, INT4 with GPTQ or AWQ), FP8, MXFP4 and NVFP4, and KV-cache quantization by bits per value, memory saved and quality risk, and explain why 2026 labs train 4-bit experts in with QAT.
- You can pick a tensor-parallel degree for a 32B model and reason about TTFT, TPOT, throughput and goodput.

## Watch first

- **Core:** [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 10: Inference](https://www.youtube.com/watch?v=fcgPYo3OtV0) — Stanford Online (Percy Liang), ~83 min. How "decode is memory-bound" follows from FLOPs and bytes.
- [How LLM Serving Actually Works](https://www.youtube.com/watch?v=T4SRu-trimA) — Jia-Bin Huang, ~42 min. A tour of a modern server: scheduler, KV cache, batching, paging, prefix caching.
- [Fast LLM Serving with vLLM and PagedAttention](https://www.youtube.com/watch?v=5ZlavKF_98U) — Anyscale (vLLM authors Woosuk Kwon, Zhuohan Li), ~32 min. Why KV memory fragments, and how paging and copy-on-write sharing fix it.
- [How LLMs survive in low precision | Quantization Fundamentals](https://www.youtube.com/watch?v=qoQJq5UwV1c) — Julia Turc, ~21 min. Number formats, scales and outliers.
- [Quantization explained with PyTorch - Post-Training Quantization, Quantization-Aware Training](https://www.youtube.com/watch?v=0VdNflU08yA) — Umar Jamil, ~51 min. Symmetric vs asymmetric quantization, calibration and granularity, with code.

## Prefill and decode

### Two phases, two bottlenecks

- **Prefill.** The whole prompt of $T$ tokens goes through the model in one forward pass. Every weight matrix multiplies a $T \times d$ activation matrix. This is the same shape of work as training, and it keeps the GPU's tensor cores busy: prefill is **compute-bound**. Its output is the first generated token and the keys and values of all prompt tokens (the KV cache, next section).
- **Decode.** Each later step feeds **one** new token per sequence. Every weight matrix now multiplies a $1 \times d$ vector (or a $B \times d$ matrix for a batch of $B$ sequences). To do that, the GPU must still read **every weight** from high-bandwidth memory (HBM), and also each sequence's KV cache. The math is tiny compared with the bytes moved: decode is **memory-bandwidth-bound**.

The key consequence: a decode step for 1 user and for 64 users take almost the same time, because the time goes into reading the weights once. Batching is nearly free throughput, until the users' KV caches become the main read.

### Arithmetic intensity and the roofline

**Arithmetic intensity** (AI) is FLOPs done per byte moved from memory:

$$
\text{AI} = \frac{\text{FLOPs}}{\text{bytes read and written}} .
$$

A GPU can do at most $F$ FLOP/s (peak compute) and move at most $W$ bytes/s (HBM bandwidth). A kernel takes at least

$$
t \ge \max\!\left(\frac{\text{FLOPs}}{F},\ \frac{\text{bytes}}{W}\right).
$$

This is the **roofline model**. The two terms are equal when $\text{AI} = F / W$, the **ridge point**. Below it you are memory-bound (more FLOPs are free); above it you are compute-bound.

For an H100 SXM: $F \approx 989$ TFLOP/s dense BF16 and $W = 3.35$ TB/s, so the ridge point is

$$
\frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295 \ \text{FLOPs/byte}.
$$

**Linear layers.** Multiply activations $X \in \mathbb{R}^{B \times d_{in}}$ by a BF16 weight $W \in \mathbb{R}^{d_{in} \times d_{out}}$. FLOPs: $2 B d_{in} d_{out}$ (one multiply and one add per term). Bytes: $2 d_{in} d_{out}$ for the weight plus $2B(d_{in} + d_{out})$ for activations. When $B \ll d$, the weight dominates:

$$
\text{AI}_{\text{linear}} \approx \frac{2 B d_{in} d_{out}}{2 d_{in} d_{out}} = B \ \text{FLOPs/byte}.
$$

So the intensity of a decode step equals the number of tokens in the batch. You need roughly $B \gtrsim 295$ tokens per step before an H100 stops being bandwidth-bound on BF16 weights. With FP8 weights (1 byte each) the intensity doubles to $2B$, but the FP8 peak also doubles (about 1,979 TFLOP/s dense), so the ridge in tokens stays near 295. Prefill with $T = 8{,}192$ tokens has $\text{AI} \approx 8192$: far above the ridge, compute-bound.

**Attention during decode.** Each sequence has its own KV cache, so batching does **not** raise attention's intensity. For one new query token, each cached K or V element (2 bytes) is used by the $g = n_h / n_{kv}$ query heads that share it, at about 2 FLOPs each. So $\text{AI}_{\text{attn}} \approx g$ FLOPs/byte: 8 for Qwen3-32B ($n_h = 64$, $n_{kv} = 8$). That is far below the ridge at any batch size. This is why long-context decode is dominated by KV reads, and why MLA (see M09), where all 128 heads share one cached latent, has much higher decode intensity than GQA.

### Worked example: decode speed limit for a 32B model

Qwen3-32B has 32.8B parameters ($L = 64$ layers, $d = 5120$, 64 query heads, 8 KV heads, $d_h = 128$).

**Batch-1 decode on one H100, BF16.** Weights: $32.8 \times 10^9 \times 2 = 65.6$ GB. Each token must read them all:

$$
t_{\text{token}} \ge \frac{65.6 \times 10^9}{3.35 \times 10^{12}} = 19.6\ \text{ms} \quad\Rightarrow\quad \le 51\ \text{tokens/s}.
$$

The FLOPs for that token are $2 \times 32.8 \times 10^9 = 6.6 \times 10^{10}$, which the H100 could do in 0.07 ms. The GPU's tensor cores are idle more than 99% of the time. With FP8 weights (32.8 GB) the bound halves to 9.8 ms (about 102 tokens/s). This is the first reason to quantize: **decode speed at small batch is set by bytes of weights**, not by FLOPs.

**Prefill of an 8,192-token prompt.** Linear layers: $2 N T = 2 \times 32.8 \times 10^9 \times 8192 = 5.37 \times 10^{14}$ FLOPs. Causal attention adds about $2 T^2 n_h d_h L = 2 \times 8192^2 \times 64 \times 128 \times 64 = 7.0 \times 10^{13}$ FLOPs. Total $6.1 \times 10^{14}$ FLOPs: 0.61 s at 100% of peak, about 1.2 s at a realistic 50% utilization. Here bytes do not matter: the weights are read once for 8,192 tokens.

```python
def decode_ms(params: float, bytes_per_param: float, bw: float = 3.35e12) -> float:
    """Lower bound on batch-1 decode time per token: read every weight once."""
    return params * bytes_per_param / bw * 1e3

def prefill_s(params: float, T: int, L: int, n_h: int, d_h: int,
              peak: float = 989e12, mfu: float = 0.5) -> float:
    """Prefill time: 2NT for linear layers + 2 T^2 n_h d_h L for causal attention."""
    flops = 2 * params * T + 2 * T**2 * n_h * d_h * L
    return flops / (peak * mfu)

print(decode_ms(32.8e9, 2))                      # 19.6 ms  (BF16)
print(decode_ms(32.8e9, 1))                      # 9.8 ms   (FP8)
print(prefill_s(32.8e9, 8192, 64, 64, 128))      # ~1.23 s at 50% MFU
```

## The KV cache

### What is stored and why

In causal attention, the output at position $t$ needs the keys and values of all positions $s \le t$. Without a cache, generating token $t+1$ would recompute the keys and values of the whole prefix: $O(t)$ work per layer per step, $O(T^2)$ total. A token's keys and values never change once computed (later tokens cannot affect earlier ones), so we store them.

Per layer, per token, the cache holds one key vector and one value vector **per KV head**, after the K/V projections and after RoPE is applied to the keys (see M08). Queries are not cached: each query is used once, at its own step. With a cache, a decode step computes Q, K, V only for the new token, appends its K and V, and attends over the whole cache.

A common bug: when you feed new tokens with a cache, the new query at index $i$ sits at absolute position $\text{pos} + i$, where pos is the number of cached tokens. The causal mask and the position ids (RoPE angles, or learned absolute positions as in L05) must both use that offset.

```python
import torch
import torch.nn.functional as F

def attend_with_cache(q, k_new, v_new, cache_k, cache_v, pos):
    """q, k_new, v_new: (B, H, t, d). cache_*: (B, H, max_len, d), filled up to pos."""
    t = q.shape[2]
    cache_k[:, :, pos:pos + t] = k_new
    cache_v[:, :, pos:pos + t] = v_new
    k, v = cache_k[:, :, :pos + t], cache_v[:, :, :pos + t]
    # Query i is at absolute position pos + i and may see keys 0..pos+i.
    q_pos = torch.arange(pos, pos + t)[:, None]
    k_pos = torch.arange(pos + t)[None, :]
    mask = k_pos <= q_pos                                   # (t, pos+t) boolean
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
```

### The size formula

For standard attention (MHA, MQA or GQA) with $L$ layers, $n_{kv}$ KV heads of size $d_h$, $b$ bytes per element, $s$ tokens per sequence and $B$ sequences:

$$
\text{KV bytes} = 2 \cdot L \cdot n_{kv} \cdot d_h \cdot b \cdot s \cdot B .
$$

The 2 is for K and V. For MLA (DeepSeek-V2/V3, Kimi K2; derived in M09) each layer caches one latent of size $d_c$ plus one shared RoPE key of size $d_h^R$, with no separate V and no per-head copies:

$$
\text{KV bytes}_{\text{MLA}} = L \cdot (d_c + d_h^R) \cdot b \cdot s \cdot B .
$$

Always say whether you mean GB ($10^9$ bytes) or GiB ($2^{30}$ bytes); they differ by 7.4%.

### Worked example: GQA vs MLA at 32k context

**Qwen3-32B (GQA, BF16).** Per token: $2 \times 64 \times 8 \times 128 \times 2 = 262{,}144$ bytes $= 256$ KiB. At $s = 32{,}768$: $256\ \text{KiB} \times 32768 = 8$ GiB (8.59 GB) per sequence. If it were MHA (64 KV heads) it would be 64 GiB per sequence, as large as the weights.

**DeepSeek-V3 (MLA, BF16).** $L = 61$, $d_c = 512$, $d_h^R = 64$: $61 \times 576 \times 2 = 70{,}272$ bytes $\approx 68.6$ KiB per token, so 2.14 GiB at 32k: about a quarter of Qwen3-32B's cache, for a model with 20 times more total parameters.

| Model | Attention | Per token | 32,768 tokens | 131,072 tokens |
|---|---|---|---|---|
| Qwen3-32B | GQA, 8 KV heads | 256 KiB | 8.0 GiB | 32 GiB |
| Qwen3-32B, FP8 cache | GQA, 8 KV heads | 128 KiB | 4.0 GiB | 16 GiB |
| DeepSeek-V3 | MLA, 512 + 64 | 68.6 KiB | 2.14 GiB | 8.6 GiB |
| DeepSeek-V4.1-Flash (2026) | compressed + FP4, HBM part | 890 B | 27.8 MiB | 111 MiB |

### The 2026 frontier: compressed KV

GQA and MLA store one entry per token per layer. The 2026 DeepSeek models also **compress along the sequence**: several neighbouring tokens are merged into one cached entry, most layers then attend sparsely to a selected subset of those entries, and the cache itself is stored in fewer bits.

- **DeepSeek-V4** (preview report, Apr 2026; [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)) interleaves Compressed Sparse Attention (4 tokens merged per entry, then top-k selection) and Heavily Compressed Attention (128 tokens per entry). At 1M tokens, V4-Pro needs 10% (V4-Flash 7%) of the KV cache of DeepSeek-V3.2.
- **DeepSeek-V4.1-Flash** (Sep 2026; [arXiv 2609.19969](https://arxiv.org/abs/2609.19969)) adds cross-layer KV reuse and an **FP4 KV cache**. The part that must always stay in HBM is **890 bytes per token**, about 1/4 of V4-Flash. The persistent prefix cache (host memory or SSD) is about 1/8 of V4-Flash's.

Worked comparison at 1M tokens for one sequence: Qwen3-32B (GQA, BF16) would need $262{,}144 \times 2^{20}$ bytes $= 256$ GiB, more than three H100s. DeepSeek-V3 (MLA, BF16) would need 68.6 GiB (its real limit is 128k tokens). V4.1-Flash needs $890 \times 2^{20}$ bytes $\approx 0.87$ GiB, about 295 times less than Qwen3-32B. This is why 1M-token context became a normal 2026 product: the KV cache, not the weights, was the barrier.

### How many users fit on the GPU

Serve Qwen3-32B in BF16 on two H100s (160 GB) with tensor parallelism. Assume the engine may use 90% of GPU memory, here 144 GB (vLLM's default before v0.34, Nov 2026; it now sizes the cache from free memory). Weights take 65.6 GB, leaving about 78 GB (73 GiB) for the KV cache (a little less after activations and CUDA graphs).

- BF16 cache: $73 / 8 \approx 9$ sequences at full 32k context.
- FP8 cache: about 18 sequences.
- FP8 weights and FP8 cache: $(144 - 32.8)$ GB $= 103.6$ GiB free, about 25 sequences.

Now the decode step for 9 sequences at 32k: bytes read are weights (65.6 GB) plus caches ($9 \times 8.59 = 77.3$ GB) $= 143$ GB, over $2 \times 3.35$ TB/s $= 6.7$ TB/s, so 21.3 ms per step and $9 / 0.0213 \approx 420$ tokens/s in total. The KV reads now exceed the weight reads. At long context, **the KV cache is both the capacity limit and the speed limit**, which is why frontier models cut it with GQA, MLA, sliding windows or hybrids (M09), and serving stacks quantize it.

## Sampling

The model outputs logits $z \in \mathbb{R}^{V}$ over a vocabulary of $V$ tokens. A **decoding strategy** turns them into a token.

### Greedy and temperature

**Greedy**: pick $\arg\max_i z_i$. Deterministic; good for short factual answers and for testing. For long open-ended text, greedy and beam search tend to fall into repetition loops; Holtzman et al. (2019) called this "neural text degeneration".

**Temperature** $\tau > 0$ rescales logits before the softmax:

$$
p_i(\tau) = \frac{\exp(z_i / \tau)}{\sum_j \exp(z_j / \tau)} .
$$

$\tau < 1$ sharpens the distribution (as $\tau \to 0$ it becomes greedy); $\tau > 1$ flattens it. Temperature does not change the ranking of tokens, only how much mass the tail gets. That is the problem: at $\tau = 1$ a 150k-token vocabulary has a long tail of junk tokens with large total mass. Truncation methods cut that tail.

### Top-k, top-p and min-p

- **Top-k**: keep the $k$ most likely tokens, renormalize. Simple, but the right $k$ depends on context: after "The capital of France is" one token deserves the mass; after "My favourite food is", hundreds.
- **Top-p (nucleus) sampling** (Holtzman et al., 2019): sort tokens by probability and keep the smallest set whose cumulative probability is at least $p$ (e.g. $p = 0.9$). The set shrinks when the model is confident and grows when it is not.
- **Min-p** (Nguyen et al., ICLR 2025): keep tokens with $p_i \ge p_{\min} \cdot \max_j p_j$. The threshold scales with the top token's probability. When the model is confident ($\max p = 0.9$, $p_{\min} = 0.1$) only tokens above 0.09 survive; when it is unsure ($\max p = 0.05$) tokens above 0.005 survive. It stays coherent at high temperature, where top-p's cumulative cut lets in many junk tokens from a flat distribution.

Order matters; a common pipeline: penalties, temperature, top-k, top-p, min-p, renormalize, sample.

```python
import torch

def sample(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0,
           top_p: float = 1.0, min_p: float = 0.0) -> int:
    """Sample one token id from 1-D logits with the usual filters."""
    if temperature == 0:
        return int(logits.argmax())
    z = logits / temperature
    if top_k > 0:
        kth = torch.topk(z, top_k).values[-1]
        z = z.masked_fill(z < kth, float("-inf"))
    if top_p < 1.0:
        sorted_z, idx = torch.sort(z, descending=True)
        cum = sorted_z.softmax(-1).cumsum(-1)
        drop = cum - sorted_z.softmax(-1) >= top_p      # mass *before* this token already >= p
        z[idx[drop]] = float("-inf")
    if min_p > 0.0:
        p = z.softmax(-1)
        z = z.masked_fill(p < min_p * p.max(), float("-inf"))
    return int(torch.multinomial(z.softmax(-1), 1))
```

**Worked example.** Probabilities after temperature: $[0.50, 0.20, 0.15, 0.10, 0.05]$.

- Top-k with $k = 2$ keeps $\{0.50, 0.20\}$ → renormalized $[0.714, 0.286]$.
- Top-p with $p = 0.8$: cumulative sums are $0.50, 0.70, 0.85, \dots$; the smallest prefix reaching 0.8 has 3 tokens → $[0.588, 0.235, 0.176]$.
- Min-p with $p_{\min} = 0.25$: threshold $0.25 \times 0.50 = 0.125$ keeps 3 tokens (0.50, 0.20, 0.15), the same set here.

### Repetition, frequency and presence penalties

Three penalties push the model away from tokens it has already used. Let $c_i$ be how many times token $i$ appears in the context (or only in the output, depending on the implementation).

- **Repetition penalty** (CTRL, Keskar et al., 2019) with $\theta > 1$: for every token already seen, divide its logit by $\theta$ if positive, multiply by $\theta$ if negative. CTRL suggested $\theta \approx 1.2$. It is multiplicative, so its effect depends on the logit's scale.
- **Frequency penalty** $\alpha_f$: $z_i \leftarrow z_i - \alpha_f c_i$. Grows with each repeat.
- **Presence penalty** $\alpha_p$: $z_i \leftarrow z_i - \alpha_p \mathbb{1}[c_i > 0]$. A flat push toward new tokens.

All three are blunt: they also penalize tokens that *must* repeat (variable names in code, closing brackets). For reasoning and code models, labs usually recommend temperature plus top-p or top-k with no or tiny penalties, and fix repetition in training.

## Serving many requests

Requests arrive constantly, with varied prompt and output lengths. Goal: keep the batch large without running out of KV memory or making any user wait too long.

```mermaid
flowchart LR
    R[Incoming requests] --> S[Scheduler]
    S -->|new: prefill chunk| M[Model forward pass]
    S -->|running: 1 decode token each| M
    M --> K[(Paged KV cache)]
    K --> M
    M --> P[Sampler]
    P -->|token| S
    P -->|done: free blocks| K
```

### Continuous batching

**Static batching** waits for $B$ requests, runs them together, and returns when the *longest* finishes. A request that wanted 10 tokens waits for one that wanted 2,000, and its slot sits idle.

**Continuous batching** (iteration-level scheduling, Orca, OSDI 2022) makes the scheduling decision at **every decode step**: finished sequences leave the batch at once and waiting requests join at once. Sequences in a batch then have different lengths and cache positions. Linear layers do not care (they see a flat list of tokens); attention runs per sequence on its own cache, with variable-length ("ragged") kernels. Every modern engine does this; it is the biggest single throughput gain over naive serving.

### PagedAttention

Continuous batching makes memory hard to manage: output lengths are unknown. A contiguous `max_len` buffer per request wastes most of itself (internal fragmentation), and holes between buffers waste more (external fragmentation).

**PagedAttention** (Kwon et al., vLLM, SOSP 2023) borrows virtual memory from operating systems:

- The KV cache is split into fixed-size **blocks** (16 tokens in the paper; vLLM v0.34, Nov 2026, raised its default to 64).
- Each sequence has a **block table** mapping its logical blocks (tokens 0-15, 16-31, ...) to physical blocks anywhere in GPU memory.
- New blocks are allocated only when a sequence crosses a block boundary, so waste is at most one partly-filled block per sequence.
- The attention kernel follows the block table to gather keys and values.
- Blocks are **reference-counted**: sequences that share a prefix (parallel samples of one prompt, beam search) share physical blocks, with copy-on-write when one of them diverges.

The vLLM paper reports 2-4x higher throughput than FasterTransformer and Orca at the same latency, with "near-zero waste in KV cache memory". When memory runs out anyway, the scheduler **preempts** a sequence: frees its blocks and later recomputes them (the default in vLLM V1) or swaps them to CPU memory.

**Worked example.** Qwen3-32B, BF16, 256 KiB per token: a 16-token block is 4 MiB (across all layers). With 73 GiB of cache memory you have about 18,700 blocks, or 299,000 token slots, shared by however many sequences are running. A request with a 1,000-token prompt that has produced 37 tokens uses $\lceil 1037 / 16 \rceil = 65$ blocks and wastes 3 slots. With 64-token blocks it uses 17 blocks and wastes 51 slots: fewer block-table entries, a little more waste, and prefix-cache hits only at 64-token boundaries.

### Prefix caching and RadixAttention

Many requests share a prefix: the same system prompt, the same few-shot examples, the earlier turns of a chat, many RL rollouts (sampled answers; M17) of one prompt. Their prefill gives identical KV entries, so compute them once.

- **Automatic prefix caching** (vLLM): each full block is identified by a hash of its tokens *and all tokens before it*. A new request looks up its blocks by hash and skips prefill for every hit. Freed blocks stay in an LRU pool until memory is needed.
- **RadixAttention** (SGLang, Zheng et al., 2023): keep all cached prefixes in a **radix tree** (a compressed trie over token sequences). Matching a new request is a walk down the tree; eviction removes least-recently-used leaves. The scheduler also orders requests to maximize prefix hits. The SGLang paper reports up to 6.4x higher throughput on workloads like agents, few-shot prompts and multi-turn chat.

Prefix caching is why API providers charge less for "cached input tokens", and why the fixed part of a prompt goes first.

When HBM is too small for all reusable prefixes, the cache moves down a hierarchy: HBM, host RAM, SSD. Mooncake (below) and DeepSeek-V4 (2026, on-disk KV for shared prefixes) work this way. A small KV per token makes these tiers cheap: a 100k-token agent history is 24 GiB for Qwen3-32B in BF16, but 85 MiB at V4.1-Flash's 890 B/token.

### Chunked prefill

A long prefill stalls decodes in the same step: with a 32k-token prompt, every running user waits for the whole prefill before their next token.

**Chunked prefill** (Sarathi-Serve, Agrawal et al., 2024) splits each prompt into chunks and builds every step from a fixed **token budget**: first all running decodes (1 token each), then as much prefill as fits. Mixing the compute-heavy prefill chunk with memory-bound decodes also fills the GPU better. It reports 2.6-3.7x more serving capacity than vLLM under latency targets.

vLLM's V1 engine enables chunked prefill by default. The budget is `max_num_batched_tokens`: smaller (e.g. 2,048) gives smoother inter-token latency for running users, larger gives faster time-to-first-token and higher throughput.

### Disaggregated prefill and decode

Prefill wants compute and is judged by time-to-first-token; decode wants bandwidth and big batches and is judged by time-per-output-token. On the same GPUs they interfere, and no single parallelism layout suits both.

**Disaggregation** runs them on **separate GPU pools**: prefill workers compute the KV cache, ship it over the network to decode workers, which generate the rest. DistServe (OSDI 2024) reports serving 7.4x more requests, or meeting 12.6x tighter latency targets. Splitwise (2024) and Mooncake (Moonshot AI's system for Kimi) use the same idea.

The cost is moving the cache. For Qwen3-32B, an 8,192-token prompt has $8192 \times 256$ KiB $= 2$ GiB of KV cache. Over one 400 Gb/s (50 GB/s) network link that takes about 43 ms, acceptable next to a ~1 s prefill. Small KV caches (MLA, FP8 or FP4 caches) make disaggregation cheaper.

## Quantization

### The basic recipe: scales and groups

Quantization stores a tensor with fewer bits and a **scale**. Symmetric $n$-bit integer quantization of a group of values $w$:

$$
s = \frac{\max_j |w_j|}{q_{\max}}, \qquad \hat q_j = \operatorname{round}\!\left(\frac{w_j}{s}\right) \in [-q_{\max}, q_{\max}], \qquad \hat w_j = s \, \hat q_j ,
$$

with $q_{\max} = 127$ for INT8 and $7$ for INT4. Asymmetric quantization adds a zero point $z$ so the range $[\min w, \max w]$ maps to $[0, 2^n - 1]$ (in practice the range is widened to include 0, so that 0.0 comes back exactly). Rounding to a grid of step $s$ gives an error roughly uniform in $[-s/2, s/2]$, with mean squared error $s^2 / 12$.

The scale is set by the **largest** value in the group, so one outlier makes $s$ large and crushes all other values to a few levels. The fix is **granularity**: one scale per tensor (coarse), per output channel (row), or per **group** of $g$ consecutive values (e.g. $g = 128$). Smaller groups mean smaller errors but more scale storage. The effective bits per weight are

$$
\text{bits/weight} = n + \frac{\text{bits per scale}}{g}.
$$

INT4 with a 16-bit scale per 128 weights costs $4 + 16/128 = 4.125$ bits.

```python
import torch

def quantize_groupwise(w: torch.Tensor, bits: int = 4, group: int = 128):
    """Symmetric group-wise quantization of a 2-D weight. Returns int codes and scales."""
    qmax = 2 ** (bits - 1) - 1
    wg = w.reshape(-1, group)
    scale = wg.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(wg / scale), -qmax, qmax).to(torch.int8)
    return q, scale

def dequantize(q: torch.Tensor, scale: torch.Tensor, shape) -> torch.Tensor:
    return (q.float() * scale).reshape(shape)

w = torch.randn(4096, 4096) * 0.02
q, s = quantize_groupwise(w)
err = (dequantize(q, s, w.shape) - w).pow(2).mean().sqrt() / w.std()
print(f"relative RMS error {err:.3f}")   # about 0.12 for 4-bit (0.0065 for 8-bit), g=128
```

Two families differ in *what* is quantized:

- **Weight-only** (W4A16, W8A16): weights stored in low precision, dequantized to BF16 inside the matmul kernel. Saves memory and bandwidth, so it speeds up **decode** (bandwidth-bound) but not prefill (compute still in BF16).
- **Weight and activation** (W8A8 in INT8 or FP8, W4A4 in FP4): the matmul itself runs in low precision on low-precision tensor cores. Speeds up both phases, but activations have outliers, which is harder.

### Weight-only INT8 and INT4: GPTQ and AWQ

Rounding each weight to the nearest level (**round-to-nearest**, RTN) is fine at 8 bits and often acceptable at 4 bits with small groups. Two post-training methods do better at 4 bits and below, using a small **calibration set** (a few hundred sequences) to see which errors matter.

**GPTQ** (Frantar et al., 2022). Goal: for each linear layer with calibration inputs $X$, find quantized $\hat W$ minimizing the output error $\lVert W X - \hat W X \rVert_2^2$. The error's curvature is the Hessian $H = 2 X X^\top$. GPTQ quantizes the columns of $W$ one at a time and, after each one, **updates the not-yet-quantized columns** to compensate for the error just made (the Optimal Brain Surgeon update):

$$
\delta_F = -\frac{w_q - \operatorname{quant}(w_q)}{[H_F^{-1}]_{qq}} \, (H_F^{-1})_{:,q},
$$

where $q$ is the column just quantized and $F$ the set of remaining columns. With a Cholesky trick it runs fast: the paper quantizes 175B-parameter models to 3-4 bits in about 4 GPU hours with negligible accuracy loss.

**AWQ** (Lin et al., MLSys 2024 best paper). Observation: protecting only about 1% of "salient" weights greatly reduces the error, and salience is decided by **activation** size, not weight size (a weight that multiplies a large activation matters more). Instead of keeping those weights in high precision, AWQ multiplies the salient input channels by a scale $s > 1$ and divides the activations by $s$:

$$
y = W x = (W \operatorname{diag}(s)) (\operatorname{diag}(s)^{-1} x) .
$$

Scaling up a channel shrinks its relative rounding error (the group scale barely changes), and the inverse scale is folded into the previous layer. AWQ picks $s = s_x^{\alpha}$ from per-channel activation magnitudes $s_x$, searching $\alpha \in [0, 1]$ on the calibration set. No backpropagation, so it overfits the calibration data less than GPTQ.

For W8A8 INT8 the problem is **activation outliers** (a few feature dimensions with huge values); SmoothQuant ([Xiao et al., 2022](https://arxiv.org/abs/2211.10438)) moves them into the weights with the same per-channel scaling trick.

### FP8 and FP4 formats: MXFP4 and NVFP4

Floating-point formats spend bits on an exponent: a wide range with roughly constant relative error, which suits bell-shaped distributions.

| Format | Bits (sign/exp/mantissa) | Largest value | Typical scaling |
|---|---|---|---|
| FP8 E4M3 | 1/4/3 | 448 | per tensor, per row, or per 128-block |
| FP8 E5M2 | 1/5/2 | 57,344 | gradients (training) |
| FP4 E2M1 | 1/2/1 | 6 | needs a fine-grained block scale |

FP4 E2M1 can represent only $\pm\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$: 15 distinct values. It is usable only with a scale per small block:

- **MXFP4** (OCP Microscaling spec, 2023): blocks of **32** E2M1 values share one **E8M0** scale, an 8-bit power of two. Cost: $4 + 8/32 = 4.25$ bits per value. Power-of-two scales are cheap in hardware but coarse: the block maximum can land far from the top of the FP4 range.
- **NVFP4** (NVIDIA Blackwell): blocks of **16** E2M1 values share an **FP8 E4M3** scale, plus one FP32 scale per tensor that keeps the E4M3 scales in range. Cost: $4 + 8/16 = 4.5$ bits. The finer blocks and non-power-of-two scales give lower error than MXFP4.

Blackwell tensor cores multiply these formats natively, so FP4 is a real W4A4 compute format, not only a storage format. Hopper (H100) has FP8 tensor cores but no FP4.

**Memory for a 32.8B model:**

| Precision | Bits/weight | Weights |
|---|---|---|
| BF16 | 16 | 65.6 GB |
| FP8 / INT8 | 8 (+ small scale cost) | 32.8 GB |
| INT4, $g = 128$, FP16 scale | 4.125 | 16.9 GB |
| MXFP4 | 4.25 | 17.4 GB |
| NVFP4 | 4.5 | 18.5 GB |

So a 32B model fits on a single 24 GB consumer GPU at 4 bits (with a small KV cache), on one 80 GB H100 at FP8 with about 36 GiB left for the cache (at 90% memory use), and needs two H100s at BF16 for useful batch sizes.

### KV-cache quantization

The KV cache is quantized separately; at long context it is the larger read.

- **FP8 KV cache** halves the cache and is the safe default. vLLM exposes it as `kv_cache_dtype="fp8"` (E4M3 or E5M2); without calibration the scales default to 1.0, and calibrated per-tensor or per-head scales are better.
- **Lower bits** need care with outliers. KIVI (Liu et al., ICML 2024) found that keys have outlier **channels**, so it quantizes keys per channel and values per token, at 2 bits, keeping a small window of recent tokens in full precision. **TurboQuant** (Google, ICLR 2026) needs no training or calibration: a random rotation spreads outliers, PolarQuant quantizes without per-block scales, and a 1-bit QJL code corrects the residual. It reports 3-bit caches and at least 6x less KV memory.
- **Mixed and 4-bit caches in production (2026).** DeepSeek-V4 keeps the RoPE dimensions in BF16 (position information is sensitive to rounding) and the rest in FP8. DeepSeek-V4.1-Flash stores its main cache in FP4 and adds QAT in post-training so the model learns that format, safer than quantizing a finished model's cache. vLLM v0.31 (Oct 2026) made that cache the V4.1 default on SM100 (B200-class) GPUs.
- **4-bit KV for any model (late 2026).** SGLang's experimental NVFP4 cache (Sep 2026) uses about 56% of FP8's bytes; on Qwen3.8-27B it lost 1.6 points on SWE-bench Verified against FP8 and gave 26-30% more decode throughput ([LMSYS](https://www.lmsys.org/blog/2026-09-16-nvfp4-kv-cache)). Hopper has no FP4 tensor cores, so dequantizing can eat the saving; [BiTonic](https://arxiv.org/abs/2612.13790) (Dec 2026) keeps FP4 storage, attends in FP8, and reports 1.83-2.07x throughput over a BF16 cache in vLLM.
- **Measure the system, not the ratio.** In a May 2026 benchmark, compression ratio predicted end-to-end results poorly: 4-bit KIVI was most stable, SnapKV (pruning) fastest at long context ([Agrawal and Mayer](https://arxiv.org/abs/2607.05399)).

### Quality trade-offs

Rules of thumb:

- **8-bit (FP8 or INT8) weights**, with per-row or per-block scales, are close to lossless for 30B+ models. Even so, Meta found FP8 Llama 3 405B sometimes produced corrupted answers that benchmarks missed. The fix: first and last layers and all self-attention in BF16, row-wise scales, dynamic scale factors capped at 1,200.
- **4-bit weights by post-training quantization** (GPTQ, AWQ, or round-to-nearest MXFP4/NVFP4) lose a little on most benchmarks and more on long generations, reasoning, code and multilingual tasks. Long chain-of-thought accumulates small errors over thousands of tokens.
- **Quantization-aware training (QAT)**: simulate the quantizer in the forward pass during (post-)training, with straight-through gradients (the rounding is skipped in the backward pass), so the weights adapt to the grid. Then the 4-bit model *is* the model. For reasoning MoE models, **4-bit QAT of the expert weights is the 2026 standard**:

| Model (date) | Weights | Activations / KV | How |
|---|---|---|---|
| gpt-oss (Aug 2025) | MXFP4 MoE weights | BF16 | MoE weights quantized during post-training |
| Kimi K2 Thinking (Nov 2025) | INT4 weight-only MoE | BF16 | QAT in post-training; ~2x generation speed |
| GLM-5 (Feb 2026) | INT4 | FP8 rollouts in RL | "INT4 QAT in the SFT stage" |
| Nemotron 3 Super (Mar 2026) | NVFP4 *pretraining* on 25T tokens | some layers kept in BF16 | low precision from step one |
| DeepSeek-V4 (Apr 2026) | MXFP4 routed experts, FP8 for most others | KV: BF16 RoPE dims + FP8 rest | FP4 QAT of experts and indexer in post-training |
| Kimi K3 (Jul 2026) | MXFP4 experts; attention, router, shared experts higher | MXFP8 expert inputs | QAT from SFT through RL; rollouts use the same format |
| Inkling 2 Small (Nov 2026) | NVFP4 expert forward passes; last sixth of layers MXFP8 | NVFP4 expert inputs; MXFP8 backward pass | same numerics from pretraining through RL; 20% faster RL than MXFP8 |
| MiniMax-M4 (Dec 2026) | block-scaled FP4 routed experts and indexer q/k | FP8 attention q/k/v | QAT from the 1M-context mid-training stage |

The pattern: experts (most of the parameters, and robust) go to 4 bits; attention, routers, embeddings and the output head stay higher. Training, RL rollouts and serving share one format, so the served model is the trained model. For a 32B dense model: FP8 on Hopper, NVFP4 or MXFP4 with QAT on Blackwell.

By late 2026 labs ship 4-bit checkpoints, sometimes as the default: Amazon's Ergo (Dec 2026, 1.1T) defaults to MXFP4 (626 GB vs 2.22 TB in BF16); Command A+ and Sarvam-105B ship W4A4. Sarvam's split is typical: routed experts W4A4; attention, the first MLP and shared experts MXFP8; router and head BF16. FP4 RL rollouts work if the train/rollout mismatch is corrected (TRACE, TRIAGE, Oct 2026: up to 5.4x and 2.3x faster rollouts).

**Below 2 bits: Ternary Bonsai (late 2026).** PrismML's Ternary Bonsai 2 (Sep 2026) and [2.5](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) (Nov 2026) store almost every weight of Qwen3.8-27B as $\{-1, 0, +1\}$ times one FP16 scale per 128 weights, in a fixed Hadamard-rotated basis. The group formula with $n = \log_2 3$ gives $1.585 + 16/128 \approx 1.71$ bits per weight; the shipped file is 1.76 (5.93 GB vs 53.8 GB in FP16). PrismML's [report](https://github.com/PrismML-Eng/Bonsai-demo/blob/main/bonsai-2-5-27b-whitepaper.pdf) (method not disclosed) shows two things:

- **Failure is uneven.** Bonsai 2 kept 98% of FP16 on a 20-benchmark suite but 63% on agentic coding; 2.5, same size, keeps 90% (SWE-bench Verified 75.6 vs 80.6). A conventional 2.5-bit build scored 79.5 on τ²-Bench but 46.5 on AppWorld: in about one task in five it marked the task done before seeing any tool output.
- **Bytes set only the lower bound.** At release, a 2.16-bit packing decoded faster than the 1.76-bit one (118 vs 89 tokens/s on an H200): unpacking dense trits costs arithmetic. Newer kernels reversed that.

- **Bigger models tolerate quantization better.**
- **Measure on your own workload**: long-generation evals, reward-model score distributions and side-by-side win rates, not only perplexity.

## Parallel inference and latency metrics

### Tensor parallelism at inference

**Tensor parallelism** (TP, Megatron-LM; see M13 for the training view) splits each layer's matrices across $p$ GPUs. In a transformer block:

- QKV and MLP up/gate projections are split **by columns**: each GPU computes its share of heads and of the MLP hidden units with no communication.
- The attention output and MLP down projections are split **by rows**: each GPU produces a partial sum, and one **all-reduce** combines them.

So there are 2 all-reduces per layer per forward pass. Each all-reduce moves a $B \times d$ activation: for Qwen3-32B, $d = 5120$, that is 10 KiB per token in BF16, 128 times per token (64 layers × 2). At small batch these are latency-bound small messages, so TP needs NVLink and is almost always kept **inside one node** (TP ≤ 8).

TP at inference buys **capacity** (weights plus cache spread over $p$ GPUs) and **latency** (each GPU reads $1/p$ of the weights per step, so bandwidth-bound decode gets nearly $p$ times faster, minus all-reduce time).

Each GPU also holds $1/p$ of the KV heads. With 8 KV heads, TP up to 8 needs no duplicates; beyond that KV heads are replicated, wasting cache memory. For throughput rather than latency, run several independent replicas (**data parallelism**). Pipeline parallelism splits layers across nodes when the model does not fit in one. MoE models add **expert parallelism** (M11, M13).

For a 32B dense model the usual choices are: FP8 on one H100 (cheapest), or BF16 / FP8 on 2-4 GPUs with TP for lower latency and more cache.

### TTFT, TPOT and throughput

- **TTFT** (time to first token): queueing time + prefill. Users feel it as responsiveness.
- **TPOT** (time per output token, also inter-token latency, ITL): the time between generated tokens after the first. Users feel it as streaming speed; reasoning models and agents read their own tokens, so they want much lower TPOT.
- **End-to-end latency** for $n$ output tokens: $\text{E2E} = \text{TTFT} + (n - 1) \cdot \text{TPOT}$. With TTFT = 0.3 s, TPOT = 25 ms and 500 output tokens: $0.3 + 499 \times 0.025 = 12.8$ s.
- **Throughput**: output tokens per second per GPU (or per dollar), all users together.
- **Goodput** (DistServe; not M22's training goodput): the request rate the system can serve while meeting both a TTFT and a TPOT target, for example P99 TTFT < 1 s and P99 TPOT < 50 ms. This is the number that matters for cost.

The core trade-off: a bigger batch raises throughput (weights are read once for more tokens) but raises TPOT for everyone (each step reads more KV and does more work). Report latency as percentiles (P50, P99) at a stated request rate and input/output lengths.

## How frontier labs do it

- **DeepSeek-V3 (Dec 2024)** serves with **disaggregated** prefill and decode. Prefill's unit is 32 GPUs (attention TP4 + DP8, MoE expert parallelism EP32). Decode's unit is 320 GPUs (attention TP4 + DP80, EP320, one expert per GPU). Weights are FP8 natively (M13), and MLA keeps the cache small.
- **Llama 3 405B (Meta, 2024)**: BF16 needs 16 H100s; FP8 fits one 8-GPU machine with up to 50% higher prefill throughput.
- **DeepInfer (DeepSeek, 2026)**: DeepSeek's production engine, open-sourced (Apache 2.0) for offline V4.1-Flash inference: expert parallelism, DSpark drafting (M19), batch-invariant inference, on SM100 GPUs and Ascend 950 ([repo](https://github.com/deepseek-ai/DeepInfer)).
- **Engines and the cluster layer**: vLLM, SGLang (v1.0, Dec 2026) and TensorRT-LLM are the standards. Above the engine, cluster layers such as NVIDIA Dynamo or Mooncake add KV-aware routing, KV offload to host and SSD, and disaggregation.
- **Deterministic serving for RL (2026)**: in RL (M17) an engine samples answers and a trainer rescores them; any mismatch biases training. Batch composition changes reduction order inside kernels, so a request's tokens can depend on its batch; batch-invariant kernels (SGLang, DeepInfer) fix this. Thinking Machines' [KL0](https://thinkingmachines.ai/news/zero-train-inference-mismatch/) (Dec 2026) made trainer and sampler bitwise identical and found real bugs: BF16-truncated LM-head logits, scheduler races that corrupted KV-cache state, an off-by-one sliding window. Under KL0, nonzero KL on a synchronous step is a bug, not noise.

## Common mistakes and misconceptions

- "Decode is slow because the model does a lot of math" → A batch-1 decode step of a 32B model needs 66 GFLOPs, about 0.07 ms on an H100, but must read 65.6 GB of weights, about 20 ms. It is bound by memory bandwidth; batching and smaller weights help, faster FLOPs do not.
- "Batching speeds up attention in decode too" → Batching amortizes weight reads only. Each sequence reads its own KV cache, so attention's intensity stays at about $n_h / n_{kv}$ FLOPs/byte no matter the batch size.
- "KV cache = $L \cdot n_{kv} \cdot d_h \cdot s$ bytes" → Multiply by 2 for K and V, by bytes per element (2 for BF16, 1 for FP8), and by batch size; use $n_{kv}$, not the number of query heads.
- "Prefix caching or PagedAttention changes the model's outputs" → Both store exactly the same keys and values; they change memory layout and reuse, not math (outside tiny floating-point differences from batching, which batch-invariant kernels remove).
- "INT4 weight-only quantization makes prefill 4x faster" → Weight-only formats dequantize to BF16 before the matmul, so they speed up bandwidth-bound decode; prefill needs low-precision compute (FP8 or FP4 activations too).
- "Standard benchmarks prove a quantized model is fine" → FP8 Llama 3 405B sometimes gave corrupted answers despite strong benchmark scores; test long generations and response-quality distributions.

## Lab

**L05 · KV Cache and Sampling** (`labs/l05_kv_cache_sampling/`). You add a pre-allocated KV cache to a tiny decoder-only transformer, get the causal-mask offset and position ids right, and prove that cached and uncached logits match token by token and in uneven chunks. Then you write the samplers (greedy to min-p) and check their frequencies against the exact filtered distributions.

```bash
uv run pytest tests/labs/test_l05_kv_cache_sampling.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l05_kv_cache_sampling.py   # your attempt
```

Stretch: time generation with and without the cache, convert the lab to GQA, and check that Qwen3-32B's cache at 32k context is 8 GiB.

**L21 · MLA, YaRN and Quantization** (`labs/l21_mla_yarn_quant/`). Shared with M08 and M09. Here you use its quantization part: group-wise INT8 and INT4 weight quantization (one scale per group) and the loss change it causes in a small model.

```bash
uv run pytest tests/labs/test_l21_mla_yarn_quant.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l21_mla_yarn_quant.py   # your attempt
```

## Read more

- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — the vLLM paper: fragmentation and block tables.
- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu) — iteration-level scheduling, the origin of continuous batching.
- [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104) — RadixAttention and cache-aware scheduling.
- [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310) — chunked prefill and stall-free batching.
- [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670) — why to split the phases, and the goodput metric.
- [Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/abs/2407.00079) — how Moonshot serves Kimi in production.
- [GPTQ](https://arxiv.org/abs/2210.17323) and [AWQ](https://arxiv.org/abs/2306.00978) — the two standard post-training weight quantizers.
- [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969) — cross-layer reuse, FP4 cache, 890 B/token.
- [Microscaling Data Formats](https://arxiv.org/abs/2310.10537) and [Introducing NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) — MX block scales; NVFP4's two-level scaling.
- [KIVI](https://arxiv.org/abs/2402.02750) and [TurboQuant](https://arxiv.org/abs/2504.19874) — per-channel keys, per-token values; training-free 3-bit KV by rotation.
- [Zero train-inference mismatch (KL0)](https://thinkingmachines.ai/news/zero-train-inference-mismatch/) — bitwise-identical sampler and trainer (Dec 2026).
- [Turning Up the Heat: Min-p Sampling](https://arxiv.org/abs/2407.01082) — min-p compared with top-p and top-k.

## Key terms

- **Prefill / decode** — the compute-bound pass over the whole prompt / the memory-bound one-token-per-sequence steps after it.
- **Arithmetic intensity** — FLOPs per byte moved from memory; compare with the GPU's ridge point $F / W$ (about 295 FLOPs/byte for an H100 in BF16).
- **KV cache** — stored keys and values of past tokens; $2 L n_{kv} d_h b s B$ bytes for GQA, $L (d_c + d_h^R) b s B$ for MLA.
- **Top-k / top-p / min-p** — keep the $k$ best tokens / the smallest set with mass $\ge p$ / tokens with probability $\ge p_{\min} \cdot p_{\max}$.
- **Continuous batching** — adding and removing sequences from the running batch at every decode step.
- **PagedAttention** — KV cache stored in fixed-size blocks mapped by a per-sequence block table, like virtual memory pages.
- **Prefix caching / RadixAttention** — reusing KV blocks of shared prompt prefixes; SGLang keeps them in a radix tree with LRU eviction.
- **Chunked prefill** — splitting prompts into chunks that share each step's token budget with running decodes.
- **Disaggregated serving** — separate GPU pools for prefill and decode, with the KV cache sent between them.
- **Group-wise quantization** — one scale per group of $g$ values; costs $n + (\text{scale bits})/g$ bits per value.
- **GPTQ** — post-training quantization that quantizes columns one by one and corrects the rest using the inverse Hessian $H = 2XX^\top$.
- **AWQ** — post-training quantization that scales up activation-salient channels before quantizing.
- **MXFP4 / NVFP4** — 4-bit E2M1 floats with a shared scale per 32 values (E8M0) / per 16 values (E4M3 plus per-tensor FP32).
- **QAT** — quantization-aware training: simulating the quantizer during training so weights adapt to it.
- **Compressed KV cache** — several tokens merged into one cache entry (DeepSeek-V4's CSA/HCA), often with sparse selection and 8- or 4-bit storage.
- **Batch-invariant kernels** — kernels whose output for a request does not depend on the rest of the batch.
- **TTFT / TPOT** — time to first token / time per output token after the first.
- **Goodput** — request rate served while meeting latency targets.
