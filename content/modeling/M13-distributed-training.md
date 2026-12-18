# M13 · Distributed Training at Scale

> A 32B model needs about 524 GB just for its weights, gradients and Adam states, and about $3 \times 10^{24}$ FLOPs to pretrain on 15T tokens; no single GPU can hold or compute that, so the parallelism layout you choose decides whether the run fits, how fast it goes and whether it survives a month of hardware failures.

## Learning goals

- You can break training memory into parameters, gradients, optimizer states and activations, and compute each for a real model (16 bytes/param for mixed-precision Adam).
- You can explain all-reduce, reduce-scatter, all-gather, broadcast and all-to-all, and estimate their time with the ring cost model.
- You can say exactly what ZeRO-1, ZeRO-2, ZeRO-3 and FSDP shard, and what each costs in communication.
- You can describe Megatron tensor parallelism, sequence parallelism, pipeline schedules (GPipe, 1F1B, interleaved, Zero Bubble, DualPipe), context parallelism and expert parallelism, and which collective each one uses.
- You can choose TP/PP/DP/CP/EP degrees for a given model, sequence length and cluster, and explain why TP stays inside a node.
- You can compute MFU, GPU-hours and expected failures per day, and pick a checkpoint interval.
- You can size a 32B dense pretraining run end to end: memory per GPU, step time, communication time and wall-clock days.

## Watch first

- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 7: Parallelism 1](https://www.youtube.com/watch?v=l1RJcDjzK8M) — Percy Liang and Tatsunori Hashimoto, Stanford Online, ~84 min. The cleanest lecture-length introduction: collectives, data parallelism, ZeRO/FSDP, tensor and pipeline parallelism, and why the network hierarchy shapes everything.
- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 8: Parallelism 2](https://www.youtube.com/watch?v=LHpr5ytssLo) — Percy Liang and Tatsunori Hashimoto, Stanford Online, ~75 min. Implements the collectives and the parallel strategies in code with `torch.distributed`; watch it right after Lecture 7.
- [Lecture 48: The Ultra Scale Playbook](https://www.youtube.com/watch?v=1E8GDR8QXKw) — Nouamane Tazi (Hugging Face), GPU MODE, ~3 h. A chaptered walk through data, tensor, context, pipeline and expert parallelism and "5D" combinations, based on thousands of real scaling runs. Use the chapters; the DP (0:51:50) and PP (2:11:20) parts are the most useful.
- [How Thousands of GPUs Train One AI: 5 Ways They Work Together](https://www.youtube.com/watch?v=SlNxNpaNPdA) — Jia-Bin Huang, ~40 min. Short animated overview of the five axes, including zig-zag ring attention, Zero Bubble and DualPipe. Good as a recap after reading this lesson.

## Why one GPU is not enough

An H100 has 80 GB of memory and about 989 TFLOP/s of dense BF16 compute. Two separate walls stop you from training a 32B model on it: **memory** (the model state does not fit) and **time** (even if it fit, it would take centuries). Distributed training splits the memory and the work across thousands of GPUs while keeping the math identical to single-GPU training.

### Where the memory goes

Write $N$ for the number of parameters. In standard mixed-precision training with Adam (see M02 for Adam and M12 for BF16), each parameter needs:

| Item | Precision | Bytes per parameter |
|---|---|---|
| Working weights (used in forward/backward) | BF16 | 2 |
| Gradients | BF16 | 2 |
| Master weights | FP32 | 4 |
| Adam first moment $m$ | FP32 | 4 |
| Adam second moment $v$ | FP32 | 4 |
| **Total "model states"** | | **16** |

The ZeRO paper (Rajbhandari et al., 2019) writes this as $2\Psi + 2\Psi + K\Psi = 16\Psi$ with $\Psi = N$ and $K = 12$ for the optimizer's FP32 copy plus two moments. For Qwen3-32B ($N \approx 32.76 \times 10^9$, from its config: 64 layers, $d_{model} = 5120$, 64 query heads and 8 KV heads of dimension 128, MLP width 25,600, vocabulary 151,936, untied embeddings):

$$16 \times 32.76 \times 10^9 \text{ bytes} \approx 524 \text{ GB} \;(\approx 488 \text{ GiB}).$$

That is 6.5 H100s worth of memory before a single activation is stored. Some frameworks keep gradients or the gradient-accumulation buffer in FP32 (4 bytes), which pushes the total to 18 bytes/param; DeepSeek-V3 stores Adam moments in BF16 to save memory (DeepSeek-AI, 2024). The 16 bytes/param rule is the baseline to remember.

### Activation memory

The backward pass needs intermediate tensors from the forward pass. Their size scales with tokens, not parameters. Use $s$ = sequence length, $b$ = micro-batch size (sequences per GPU per forward pass), $h$ = hidden size $d_{model}$, $a$ = number of attention heads, $L$ = number of layers.

Korthikanti et al. (2022) counted the stored tensors of a GPT-style layer (GeLU MLP with 4× width, dropout, 16-bit activations) and got

$$\text{activation bytes per layer} = s\,b\,h\left(34 + \frac{5\,a\,s}{h}\right).$$

The $34\,sbh$ part comes from the inputs of every matmul, the LayerNorm inputs, the GeLU input and the dropout masks. The $5as^2b$ part is the $s \times s$ attention score matrix, its softmax and its dropout mask, one per head. **FlashAttention (M09) removes the second term** because it never stores the $s \times s$ matrix; it saves only the output and a per-row log-sum-exp and recomputes scores in the backward pass.

Modern blocks differ (SwiGLU, GQA, RMSNorm, no dropout), so redo the count for your block. For a Qwen3-32B layer in BF16 (2 bytes/element) with FlashAttention:

| Saved tensor | Size (elements) | Bytes |
|---|---|---|
| RMSNorm input (attention) | $sbh$ | $2\,sbh$ |
| QKV projection input | $sbh$ | $2\,sbh$ |
| $Q$ (64 heads × 128 = 8,192 wide $= 1.6h$) | $1.6\,sbh$ | $3.2\,sbh$ |
| $K, V$ (8 KV heads × 128 = 1,024 wide each) | $0.4\,sbh$ | $0.8\,sbh$ |
| Attention output (8,192 wide; also the $W_O$ input) | $1.6\,sbh$ | $3.2\,sbh$ |
| RMSNorm input (MLP) and MLP input | $2\,sbh$ | $4\,sbh$ |
| Gate, up, and gate·up product (width $5h$ each) | $3 \times 5\,sbh$ | $30\,sbh$ |
| **Total** (ignoring small tensors such as QK-norm inputs and softmax statistics) | | $\approx 45\,sbh$ |

At $s = 4096$, $b = 1$, $h = 5120$: $sbh = 2.1 \times 10^7$, so one layer stores about 0.95 GB, and 64 layers store **about 61 GB per 4096-token sequence**. Add the logits for the loss: $s \times V \times 4$ bytes in FP32 $= 4096 \times 151{,}936 \times 4 \approx 2.5$ GB. Activations, not weights, are often what decide your parallelism at long context: at $s = 32{,}768$ the same model stores about 485 GB of activations per sequence.

### Activation recomputation

**Activation recomputation** (also called activation checkpointing or rematerialization) trades compute for memory: keep only some tensors in the forward pass and recompute the rest during the backward pass.

- **Full recomputation** keeps only each layer's input ($2\,sbh$ bytes per layer) and reruns the layer's forward during backward. For the 32B example: $2 \times 2.1 \times 10^7 \times 64 \approx 2.7$ GB per sequence plus one layer's working set (~1 GB). The cost is one extra forward pass: about $8N$ FLOPs per token instead of $6N$, so roughly 33% more compute.
- **Selective recomputation** (Korthikanti et al., 2022) recomputes only the cheap-to-recompute, expensive-to-store parts (originally the attention softmax/dropout region; with FlashAttention this is already done inside the kernel). Others recompute only the SwiGLU activation or the norms. DeepSeek-V3 recomputes all RMSNorm operations and the MLA up-projections in backward (DeepSeek-AI, 2024).

In PyTorch, recomputation is one wrapper:

```python
import torch
from torch.utils.checkpoint import checkpoint

class Block(torch.nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.norm = torch.nn.RMSNorm(d)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(d, 4 * d), torch.nn.GELU(), torch.nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.norm(x))

blocks = torch.nn.ModuleList(Block(512) for _ in range(8))
x = torch.randn(4, 1024, 512, requires_grad=True)
for blk in blocks:
    # only x (the block input) is saved; the block's forward reruns in backward
    x = checkpoint(blk, x, use_reentrant=False)
x.sum().backward()
```

Recomputation changes two efficiency numbers differently. **MFU** (model FLOPs utilization) counts only the $6N$ FLOPs per token the model needs; **HFU** (hardware FLOPs utilization) also counts the recomputed FLOPs. Recomputation raises HFU but never MFU, so always compare runs by MFU.

## Collectives: the vocabulary of distributed training

Every parallelism strategy is a pattern of a few communication operations called **collectives**, implemented on NVIDIA GPUs by NCCL. Every later section is "which collective, how big, over which GPUs".

### The five operations

Let $P$ GPUs each hold a buffer of $S$ bytes.

- **Broadcast**: one GPU's buffer is copied to all GPUs.
- **Reduce-scatter**: element-wise sum (or mean) over all GPUs, and GPU $i$ ends up with only the $i$-th $1/P$ slice of the result.
- **All-gather**: each GPU holds a $1/P$ slice; afterwards every GPU holds the full concatenation.
- **All-reduce**: element-wise sum over all GPUs, every GPU ends up with the full result. **All-reduce = reduce-scatter + all-gather.** This identity is the key to ZeRO.
- **All-to-all**: each GPU splits its buffer into $P$ pieces and sends piece $j$ to GPU $j$ (a transpose of data across GPUs). Used to dispatch tokens to experts (EP) and to swap sequence-sharding for head-sharding (Ulysses CP).

```mermaid
flowchart LR
  subgraph RS[reduce-scatter]
    A1["GPU0: a0 a1"] --> R1["GPU0: a0+b0"]
    B1["GPU1: b0 b1"] --> R2["GPU1: a1+b1"]
  end
  subgraph AG[all-gather]
    R1 --> G1["GPU0: (a0+b0) (a1+b1)"]
    R2 --> G2["GPU1: (a0+b0) (a1+b1)"]
  end
```

### The cost model

A simple and useful model: sending $S$ bytes over a link takes $\alpha + S/B$ seconds, where $\alpha$ is latency (microseconds) and $B$ is bandwidth (bytes/s). For big tensors the $S/B$ term dominates.

**Ring all-reduce.** Arrange the $P$ GPUs in a ring and split the buffer into $P$ chunks of $S/P$ bytes. Reduce-scatter takes $P-1$ steps; in each step every GPU sends one chunk to its neighbour and adds the chunk it receives. After $P-1$ steps, GPU $i$ holds the fully summed chunk $i$. The all-gather takes another $P-1$ steps that pass the finished chunks around. Bytes sent per GPU:

$$\underbrace{\frac{P-1}{P}S}_{\text{reduce-scatter}} + \underbrace{\frac{P-1}{P}S}_{\text{all-gather}} = \frac{2(P-1)}{P}\,S \approx 2S.$$

So $T_{\text{all-reduce}} \approx 2S/B$, almost independent of $P$. That is why data parallelism scales: adding GPUs does not raise the per-GPU traffic. (NCCL's tree algorithms cut the latency term at large $P$.) Reduce-scatter and all-gather each cost $\approx S/B$. All-to-all sends $\frac{P-1}{P}S$ per GPU, but to $P-1$ different destinations, which stresses the network differently.

A ring all-reduce in plain Python, to make the chunk bookkeeping concrete:

```python
import numpy as np

def ring_allreduce(bufs: list[np.ndarray]) -> list[np.ndarray]:
    """Sum P equal-length buffers with the ring algorithm (simulated)."""
    p = len(bufs)
    chunks = [np.array_split(b.astype(float), p) for b in bufs]
    # reduce-scatter: after p-1 steps, rank r owns the full sum of chunk (r+1) % p
    for step in range(p - 1):
        sends = [(r, (r - step) % p, chunks[r][(r - step) % p].copy()) for r in range(p)]
        for r, c, data in sends:
            chunks[(r + 1) % p][c] += data
    # all-gather: pass the finished chunks around the ring
    for step in range(p - 1):
        sends = [(r, (r + 1 - step) % p, chunks[r][(r + 1 - step) % p].copy()) for r in range(p)]
        for r, c, data in sends:
            chunks[(r + 1) % p][c] = data
    return [np.concatenate(c) for c in chunks]

bufs = [np.arange(8) * (r + 1) for r in range(4)]
out = ring_allreduce(bufs)
assert all(np.allclose(o, sum(bufs)) for o in out)
```

### The hardware: NVLink, InfiniBand and GPU generations

Bandwidth is not uniform. GPUs in one server (a "node", usually 8 GPUs) talk over **NVLink/NVSwitch**; nodes talk over **InfiniBand** (IB) or RDMA over Converged Ethernet (RoCE), typically one 400 Gb/s NIC per GPU. Note bits vs bytes: 400 Gb/s is 50 GB/s.

| GPU | HBM | HBM bandwidth | Dense BF16 | NVLink per GPU |
|---|---|---|---|---|
| H100 SXM | 80 GB | 3.35 TB/s | ~989 TFLOP/s (1,979 with sparsity) | 900 GB/s |
| H200 SXM | 141 GB | 4.8 TB/s | ~989 TFLOP/s (same compute as H100) | 900 GB/s |
| H800 (China export H100) | 80 GB | — | same as H100 | 160 GB/s (as reported by DeepSeek) |
| B200 (HGX, 8 per server) | ~180 GB (1.4 TB per 8) | ~8 TB/s | ~2.25 PFLOP/s (36 PF sparse per 8 GPUs, dense is half) | 1.8 TB/s |
| GB200 NVL72 (per GPU) | ~186 GB (372 GB per 2-GPU superchip) | ~8 TB/s (16 TB/s per superchip) | ~2.5 PFLOP/s (10 PF sparse per superchip) | 1.8 TB/s; 72 GPUs in one NVLink domain, 130 TB/s total |
| GB300 NVL72 (Blackwell Ultra, per GPU, 2025) | 288 GB HBM3e | ~8 TB/s | ~2.5 PFLOP/s (same BF16 as GB200; the gain is FP4) | 1.8 TB/s, 72-GPU NVLink domain |

Sources: NVIDIA product pages for H100, H200, HGX B200, GB200 NVL72 and GB300 NVL72; NVIDIA marketing numbers are "with sparsity", so halve them for dense training math. NVLink figures are bidirectional totals (900 GB/s on H100 = 450 GB/s each way). Next: NVIDIA's Vera Rubin (288 GB HBM4 per GPU, NVLink 6 at 3.6 TB/s per GPU) was announced for production shipments in the second half of 2026; plan with Hopper/Blackwell numbers until you have real allocations. The key ratio: NVLink (450-900 GB/s on Hopper) is roughly 10-20× faster than IB (50 GB/s per GPU). DeepSeek-V3 quotes NVLink 160 GB/s vs IB 50 GB/s, "roughly 3.2 times", on its H800 cluster, which is why its design avoids tensor parallelism. GB200 NVL72 changes the picture by making the fast domain 72 GPUs instead of 8.

## Data parallelism

### DDP: replicate and all-reduce

**Data parallelism (DP)**: every GPU holds a full copy of the model, processes a different slice of the global batch, and averages gradients with an all-reduce before the optimizer step. The math equals single-GPU training with the global batch, because the gradient of a mean loss is the mean of per-shard gradients.

PyTorch's `DistributedDataParallel` (DDP) groups gradients into buckets (~25 MB by default) and launches each bucket's all-reduce as soon as backward has produced it, so communication overlaps with the rest of backward. Communication per step is $\approx 2 \times 2N$ bytes per GPU (BF16 gradients, ring all-reduce).

DDP's limit: every GPU still stores all 16 bytes/param. For 32B that is 524 GB per GPU. Plain DP cannot train anything above roughly 4B parameters on an 80 GB GPU.

### ZeRO stages 1-3 and FSDP

The insight of **ZeRO** (Zero Redundancy Optimizer; Rajbhandari et al., 2019): with $N_d$ data-parallel replicas, the optimizer states, gradients and parameters are stored $N_d$ times. Shard them instead, so each GPU owns $1/N_d$ of each, and fetch what you need just in time.

| Stage | What is sharded over $N_d$ GPUs | Bytes per param per GPU | 32B, $N_d = 64$ |
|---|---|---|---|
| DDP | nothing | $16$ | 524 GB |
| ZeRO-1 ($P_{os}$) | optimizer states (12 B) | $4 + 12/N_d$ | 137 GB |
| ZeRO-2 ($P_{os+g}$) | + gradients (2 B) | $2 + 14/N_d$ | 72.7 GB |
| ZeRO-3 ($P_{os+g+p}$) / FSDP | + parameters (2 B) | $16/N_d$ | 8.2 GB |

**How each stage communicates.**

- **ZeRO-1**: replace the gradient all-reduce by a reduce-scatter (each GPU gets the summed gradient for the slice it owns), run Adam on that slice, then all-gather the updated BF16 weights. Reduce-scatter + all-gather = all-reduce, so **ZeRO-1 and ZeRO-2 cost the same communication as DDP**: $2\Psi$ in the ZeRO paper's units.
- **ZeRO-2**: also free each gradient bucket after its reduce-scatter, so full gradients never accumulate.
- **ZeRO-3 / FSDP**: parameters are sharded too. Before each layer's forward, all-gather its weights; drop them after use; all-gather them again for backward; reduce-scatter its gradients. Volume $3\Psi$, i.e. **1.5× DDP**. Because the per-layer all-gathers are prefetched while the previous layer computes, the overhead is often small when the per-GPU batch is large enough.

**FSDP** (Fully Sharded Data Parallel; Zhao et al., 2023) is PyTorch's implementation of ZeRO-3. FSDP2 (the current version, `torch.distributed.fsdp.fully_shard`) shards each parameter along dimension 0 as a `DTensor`, which composes cleanly with tensor parallelism. Two important variants:

- **HSDP** (hybrid sharding): shard within a group (say 64 GPUs) and replicate across groups. All-gathers stay inside the group (fast), and only a gradient all-reduce crosses groups.
- **No reshard after forward**: keep gathered parameters until backward to save one all-gather, at the cost of memory. Llama 3 did this: "for model shards we do not reshard after forward computation to avoid an extra all-gather communication during backward passes" (Llama Team, 2024).

**What ZeRO does not shard: activations.** ZeRO-3 over 1,024 GPUs gives you 0.5 GB of model state per GPU for a 32B model, but each GPU still runs full layers on its own sequences, so it still needs the ~61 GB of activations per 4096-token sequence computed above (or 3-4 GB with full recomputation). When activations do not fit even with recomputation, or when the per-GPU batch becomes too small to hide FSDP's communication, you need to split the model's computation itself.

### Sharding a matrix optimizer: Muon (2025-2026)

ZeRO assumes an **element-wise** optimizer: Adam updates each number from its own gradient and moments, so ZeRO can flatten all parameters into one buffer and cut it anywhere, even through the middle of a matrix. **Muon** (M02), now used for the matrix weights of DeepSeek-V4, Kimi K2/K3, GLM-5 and Qwen's 2026 models, orthogonalizes each whole momentum matrix with Newton-Schulz iterations, so it needs full matrices.

That work is not small. One iteration on an $m \times n$ matrix ($m \le n$) costs about $4m^2n + 2m^3$ FLOPs. For all matrices of the Qwen3-32B shape, 5 iterations cost about $3.6 \times 10^{15}$ FLOPs per optimizer step: only 0.2% of an 8M-token step's $1.6 \times 10^{18}$ FLOPs, but about 9 s per GPU (at $3.96 \times 10^{14}$ FLOP/s) if every data-parallel rank did all of it, about 4.5 times the 2 s step. So split the work across ranks, with whole matrices as the unit:

- **Distributed Muon** (Moonshot, Feb 2025): ZeRO-1, plus an all-gather of each gradient matrix inside the DP group before Newton-Schulz; each rank keeps only its slice of the result.
- **Whole-matrix assignment** (DeepSeek-V4, 2026): each rank owns complete matrices, balanced by a knapsack algorithm and padded to equal bucket size so reduce-scatter still works (under 10% memory overhead). Beyond a cap on the ZeRO degree, extra DP groups compute updates redundantly. The many small expert matrices are split evenly without cutting any matrix.
- **Fetch only what you own**: GLM-5 limits all-gathers to the shards of parameters each rank owns; Kimi K3 pulls them with peer-to-peer sends.

Rule: with Muon, balance ranks by orthogonalization work, not parameter count, and never cut a matrix.

## Tensor parallelism and sequence parallelism

### Megatron column and row splits

**Tensor parallelism (TP)** splits each weight matrix across $t$ GPUs so every GPU does $1/t$ of each matmul. Megatron-LM (Shoeybi et al., 2019) found the split that needs only one all-reduce per MLP and one per attention block in the forward pass.

Take the MLP $Y = \phi(XA)\,B$ with $X \in \mathbb{R}^{(sb) \times h}$, $A \in \mathbb{R}^{h \times f}$, $B \in \mathbb{R}^{f \times h}$ and an element-wise nonlinearity $\phi$.

1. Split $A$ by **columns**: $A = [A_1, \dots, A_t]$. GPU $i$ computes $Z_i = \phi(X A_i)$. Because $\phi$ is element-wise, $\phi(XA) = [\phi(XA_1), \dots, \phi(XA_t)]$, so no communication is needed.
2. Split $B$ by **rows**: $B = [B_1; \dots; B_t]$. GPU $i$ computes $Y_i = Z_i B_i$. Then $Y = \sum_i Y_i$, so **one all-reduce** produces $Y$ on every GPU.

The backward pass mirrors this: one all-reduce on the input gradient. For SwiGLU, the gate and up matrices are both column-split. For attention, split by **heads**: each GPU owns $a/t$ query heads (and the matching KV heads), computes attention locally, and the output projection $W_O$ is row-split, followed by one all-reduce. With GQA it is simplest when $t$ divides the number of KV heads (Qwen3-32B has 8, which matches TP=8); larger $t$ forces you to replicate KV heads.

```python
import torch

torch.manual_seed(0)
sb, h, f, t = 16, 64, 256, 4
X, A, B = torch.randn(sb, h), torch.randn(h, f), torch.randn(f, h)
full = torch.nn.functional.gelu(X @ A) @ B

A_cols = A.chunk(t, dim=1)   # column-parallel first matmul
B_rows = B.chunk(t, dim=0)   # row-parallel second matmul
partials = [torch.nn.functional.gelu(X @ A_cols[i]) @ B_rows[i] for i in range(t)]  # one per GPU
assert torch.allclose(sum(partials), full, atol=1e-3)   # sum(partials) is the all-reduce
```

**Cost.** Each transformer layer does 2 all-reduces forward and 2 backward, each of an activation tensor of $s \cdot b \cdot h$ elements. For the 32B model at $s=4096$, $b=1$: one message is $4096 \times 5120 \times 2$ bytes $= 42$ MB; a ring all-reduce over $t=8$ sends $2 \cdot \frac{7}{8} \cdot 42 \approx 73$ MB per GPU; four per layer and 64 layers give about **18.8 GB per GPU per micro-batch**. The compute for that micro-batch is $6N \cdot 4096 / 8$ FLOPs per GPU, about 0.25 s at 40% MFU on H100. Over NVLink (~450 GB/s per direction) the communication is ~42 ms; over IB (50 GB/s) it would be ~376 ms, longer than the compute. **That is why TP is kept inside one NVLink domain (TP ≤ 8 on HGX servers).** TP communication sits on the critical path (each layer waits for it), unlike DP gradients which overlap with backward. PyTorch's Async TP and Megatron's TP-comm-overlap split the matmuls into chunks to hide part of it.

TP divides parameters, gradients, optimizer states *and* most activations by $t$, and it does not need a large batch. Its costs: frequent blocking communication and smaller per-GPU matmuls.

### Sequence parallelism

Plain TP leaves some activations replicated on every TP rank: the inputs to the norms, dropout and residual adds (the $10\,sbh$ term in Korthikanti's Equation 2). **Sequence parallelism (SP)** (Korthikanti et al., 2022) shards these along the sequence dimension. The all-reduce after the row-parallel matmul becomes a reduce-scatter (output sharded by sequence), and the input to the next column-parallel matmul is rebuilt with an all-gather. Since reduce-scatter + all-gather = all-reduce, **SP costs no extra communication** and divides all activations by $t$:

$$\text{activations per layer with TP + SP} = \frac{s\,b\,h}{t}\left(34 + \frac{5as}{h}\right).$$

Together with selective recomputation, the paper reports a 5× reduction in activation memory, over 90% less recomputation overhead, and 54.2% MFU for a 530B model on 2,240 A100s (vs 42.1% with full recomputation). For the 32B example, TP=8 + SP cuts ~61 GB of activations per sequence to about 7.6 GB.

Note the name clash: Megatron "sequence parallelism" shards only the non-attention parts inside a TP group. Splitting the whole sequence, attention included, across GPUs is **context parallelism** (below).

## Pipeline parallelism

### GPipe and the bubble

**Pipeline parallelism (PP)** splits the model by layers into $p$ **stages** on different GPUs. Stage $k$ sends its output activations to stage $k+1$ with point-to-point sends, which are small and cheap, so PP is the natural way to cross slow inter-node links.

Naively, only one stage works at a time. GPipe (Huang et al., 2018) splits the batch into $m$ **micro-batches** and streams them: all $m$ forwards, then all $m$ backwards, then one optimizer step. The idle time at the start and end is the **pipeline bubble**. With forward time $t_f$ and backward time $t_b$ per micro-batch per stage, the bubble lasts $(p-1)(t_f+t_b)$ while useful work is $m(t_f + t_b)$, so

$$\text{bubble fraction} = \frac{t_{\text{bubble}}}{t_{\text{ideal}}} = \frac{p-1}{m}.$$

(This is Megatron's definition; as a share of the total step it is $\frac{p-1}{m+p-1}$.) With $p = 8$ and $m = 8$ the bubble is 87.5% of the ideal time; with $m = 32$ it falls to 21.9%. You want $m \gg p$, but $m$ is limited by the global batch size: $m = $ global batch / (DP × micro-batch size).

GPipe's problem is memory: it holds activations for all $m$ micro-batches at once.

### 1F1B and interleaved schedules

**1F1B** (one-forward-one-backward; from PipeDream, Narayanan et al., 2018, made synchronous in Megatron, Narayanan et al., 2021): after a warm-up of up to $p-1$ forwards (fewer on later stages), each stage alternates one forward and one backward. The bubble is the same $(p-1)/m$, but each stage holds at most $p$ micro-batches of activations instead of $m$. This is the default schedule.

**Interleaved 1F1B** (Narayanan et al., 2021): give each GPU $v$ non-contiguous chunks of layers ("virtual stages"; e.g. with 4 GPUs and 16 layers, GPU 0 holds layers 0-1 and 8-9). Each virtual stage is $v$ times shorter, so the bubble shrinks to

$$\text{bubble fraction} = \frac{p-1}{v \cdot m},$$

at the cost of $v$ times more point-to-point messages. Example: $p=8$, $m=32$, $v=4$ gives 5.5% instead of 21.9%. That paper trained a 1T-parameter model at 502 PFLOP/s on 3,072 A100s (52% of peak per GPU) with interleaving adding over 10% throughput. Llama 3 also modified the schedule to allow any number of micro-batches, balance memory between first and last stages (the first stage holds the embedding and the most warm-up micro-batches; the last holds the output layer and loss), and run on 16K GPUs with PP=16.

### Zero Bubble and DualPipe

**Zero Bubble** (Qi et al., 2023) splits the backward pass into two parts: $B$ (gradient with respect to the layer's input, which the previous stage is waiting for) and $W$ (gradient with respect to the weights, which nobody waits for). Scheduling $W$ later fills bubbles. The ZB1P schedule's bubble is $(p-1)(F + B - 2W)$ vs $(p-1)(F+B)$ for 1F1B, using DeepSeek's notation where $F$, $B$, $W$ are the times of the three chunks.

**DualPipe** (DeepSeek-V3, 2024) feeds micro-batches from both ends of the pipeline at once and pairs each forward chunk with a backward chunk so that one's computation hides the other's communication (critical for MoE all-to-all). Its bubble is $(p/2 - 1)(F\&B + B - 3W)$, where $F\&B$ is an overlapped forward-plus-backward chunk. The price: two copies of the parameters per GPU (each GPU holds a stage from each direction) and $p+1$ micro-batches of peak activations. DeepSeek-V3 used PP=16 with DualPipe.


PP's costs: the bubble, the need for many micro-batches, stage imbalance and complex code. Its strength: small, inter-node-friendly communication.

## Context parallelism and ring attention

At 128K tokens, even TP=8 with SP leaves too many activations per GPU, and a single sequence is already a big batch. **Context parallelism (CP)** splits each sequence into $c$ chunks on $c$ GPUs, for every layer including attention. Everything except attention is per-token, so it needs no communication. Attention needs every query to see all earlier keys and values. Three ways:

- **Ring attention** (Liu et al., 2023): GPUs form a ring; each keeps its query chunk and passes its K/V chunk to the next GPU. In $c-1$ steps every query chunk meets every K/V chunk. Partial results are merged with the online-softmax trick from FlashAttention (M09), and sending the next K/V block overlaps with computing on the current one.
- **All-gather CP** (Llama 3): all-gather the full K and V, then compute attention for the local queries. The all-gather is exposed but simple, supports arbitrary masks (document masks), and with GQA the K/V tensors are small: Llama 3 notes K/V are much smaller than Q, and attention compute is $O(S^2)$ versus $O(S)$ communication.
- **Ulysses** (Jacobs et al., 2023, DeepSpeed): an all-to-all switches from sequence-sharded to head-sharded, each GPU runs full-sequence attention for $a/c$ heads, and another all-to-all switches back. The CP degree is limited by the number of (KV) heads.

**Load balancing.** With a causal mask, the last chunk of the sequence does far more attention work than the first. Llama 3 splits the sequence into $2c$ chunks and gives rank $i$ chunks $i$ and $2c - 1 - i$ ("zig-zag"), so every rank gets one cheap and one expensive chunk.

Llama 3 405B used CP=16 (with TP=8, PP=16, DP=8 on 16,384 GPUs) for its 131,072-token stage, at 38% MFU.

**CP for 2026 attention variants.** What CP must exchange depends on the attention type (M09). DeepSeek-V4 trains to 1M tokens with *compressed* attention, where every $m$ consecutive KV entries are merged into one. Its two-stage CP first sends each rank's last $m$ uncompressed KV entries to the next rank (a compression block can straddle two ranks), then all-gathers the compressed KV, which is $m$ times smaller than raw K/V ($m = 4$ or 128 in V4), so the all-gather CP of Llama 3 becomes cheap. Linear-attention layers (Gated DeltaNet, Kimi's KDA) carry a fixed-size recurrent state instead of a growing KV cache, so Kimi K3's CP exchanges state fragments with one all-gather, a cost that does not grow with the chunk length.

## Expert parallelism

In a mixture-of-experts layer (M11), each token goes to $k$ of $E$ experts. **Expert parallelism (EP)** places different experts on different GPUs. Each MoE layer then needs two all-to-alls: **dispatch** (send each token's hidden state to the GPUs holding its chosen experts) and **combine** (send the results back). Attention and the rest of the block still use DP/TP/CP.

All-to-all is the hardest collective for the network: every GPU talks to every other, and the traffic per pair depends on routing, so load imbalance turns directly into stragglers. DeepSeek-V3 (671B total, 37B active) shows how far engineering goes:

- 64-way EP spanning 8 nodes, PP=16 with DualPipe, ZeRO-1 DP, and no TP at all.
- **Node-limited routing**: each token is sent to at most 4 nodes, so the slow IB hop happens at most 4 times; tokens are then forwarded inside the node over the faster NVLink.
- Custom all-to-all kernels that use only 20 of the H800's 132 streaming multiprocessors (SMs), leaving the rest for compute, with communication hidden behind computation by DualPipe.

EP divides the expert parameters (the bulk of an MoE) by the EP degree without splitting any matmul, which is why it is preferred to TP for experts.

## Putting it together: 3D, 4D and 5D parallelism

### The device mesh

Real runs combine strategies on a multi-dimensional **device mesh**. With $G$ GPUs:

$$G = \text{DP} \times \text{PP} \times \text{CP} \times \text{TP} \quad (\text{EP usually reuses the DP×CP ranks for the expert layers}).$$

"3D parallelism" is DP+TP+PP (Megatron, 2021); Llama 3 calls DP+TP+PP+CP "4D"; adding EP gives the "5D" of the Hugging Face Ultra-Scale Playbook. Map dimensions to hardware by how much and how often they communicate:

```mermaid
flowchart LR
  TP["TP (+SP): blocking all-reduce every layer<br/>innermost: inside NVLink domain"] --> CP["CP: K/V exchange every attention layer<br/>inside node or nearby nodes"]
  CP --> EP["EP: all-to-all every MoE layer<br/>within a few nodes"]
  EP --> PP["PP: small point-to-point per micro-batch<br/>crosses nodes easily"]
  PP --> DP["DP/FSDP: big gradient sync once per step, overlapped<br/>outermost: across the whole cluster"]
```

Llama 3's ordering was [TP, CP, PP, DP], innermost to outermost, for exactly this reason.

In PyTorch the mesh is a first-class object. A 2D FSDP + TP setup (from the PyTorch TP tutorial, using FSDP2):

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

# 256 GPUs = 32 nodes x 8 GPUs: TP inside a node, FSDP across nodes
mesh = init_device_mesh("cuda", (32, 8), mesh_dim_names=("dp", "tp"))
for block in model.layers:  # model: your Transformer
    parallelize_module(block, mesh["tp"], {
        "attention.wq": ColwiseParallel(), "attention.wk": ColwiseParallel(),
        "attention.wv": ColwiseParallel(), "attention.wo": RowwiseParallel(),
        "feed_forward.w1": ColwiseParallel(), "feed_forward.w3": ColwiseParallel(),
        "feed_forward.w2": RowwiseParallel(),
    })
    fully_shard(block, mesh=mesh["dp"])   # ZeRO-3 over the dp dimension
fully_shard(model, mesh=mesh["dp"])
```

### Rules of thumb for choosing degrees

1. **Start with FSDP/ZeRO only.** If model states fit and you can keep a per-GPU batch large enough to hide the all-gathers, this is the simplest and often fastest choice. Dense models of tens of billions of parameters are commonly trained this way with activation recomputation; TorchTitan's reported results use 1D (FSDP) for 8B and 2D (FSDP + TP) for 70B.
2. **Add TP (≤ GPUs per NVLink domain)** when activations do not fit or the per-GPU batch would become too small (the global batch is fixed by optimization, M12, so more GPUs means fewer sequences per GPU).
3. **Add PP across nodes** for very large models when TP=8 is not enough, and keep $m \ge 4p$ or use interleaving.
4. **Add CP** for long sequences (32K+) when one sequence's activations do not fit.
5. **Add EP** for MoE; keep its all-to-all inside as few nodes as possible.
6. **Keep the global batch fixed** while scaling: $\text{global batch} = \text{DP} \times \text{micro-batch} \times \text{grad-accum steps}$ (× sequence length in tokens). Llama 3 went from 43% MFU at 8K GPUs with DP=64 to 41% at 16K GPUs with DP=128, because the batch per DP group had to halve to keep 16M tokens per step.

## Efficiency: MFU and where time goes

**Model FLOPs utilization** (PaLM; Chowdhery et al., 2022):

$$\text{MFU} = \frac{\text{tokens/s} \times \text{FLOPs per token}}{\#\text{GPUs} \times \text{peak FLOP/s per GPU}}, \qquad \text{FLOPs per token} \approx 6N + 12\,L\,d_{attn}\,s,$$

where $6N$ is forward + backward for the matmuls with weights (M07, M12) and the second term is the attention score and value matmuls (PaLM's formula, with $d_{attn}$ = heads × head dimension = 8,192 for Qwen3-32B). At $s = 4096$ the attention term is about 13% of $6N$ for Qwen3-32B; at 32K it equals $6N$ if counted over the full $s \times s$ matrix, or about half if you only count the causal half that FlashAttention computes. Always say which convention you use.

Reference points (BF16 unless noted):

| Run | Hardware | MFU |
|---|---|---|
| PaLM 540B (2022) | 6,144 TPU v4 | 46.2% |
| Megatron 530B with SP + selective recompute (2022) | 2,240 A100 | 54.2% |
| Llama 3 405B, 8K context (2024) | 8K-16K H100 | 41-43% |
| Llama 3 405B, 128K context with CP=16 | 16K H100 | 38% |
| Olmo 3 32B (2025) | H100, OLMo-core, seq 8192 | ~41% (1,960 tokens/s/GPU) |
| Mistral Large 4, 1T-total MoE (2026), FP8 matmuls | 3,840 GB200 | 36% (against BF16 peak; 94.1% goodput) |

Check the Olmo 3 number yourself: $6 \times 32 \times 10^9 \times 1960 / 989 \times 10^{12} \approx 38\%$ from the $6N$ term alone; adding attention FLOPs at 8,192 tokens brings it to about the reported 41%.

Where the other ~60% goes: communication not hidden behind compute, pipeline bubbles, memory-bound kernels (norms, activations, optimizer step, softmax), recomputation (lowers MFU, not HFU), data loading, stragglers and kernel launch overhead. Tools that move MFU: `torch.compile` for fusion, FlashAttention (FlashAttention-4, Mar 2026, is the Blackwell version: up to 1,613 TFLOP/s BF16 on B200, 71% of peak), fused cross-entropy (avoids materializing 2.5 GB logits), FP8 matmuls (M12; DeepSeek-V3, TorchTitan Float8), communication/computation overlap, and larger micro-batches.

## Fault tolerance and checkpointing

Synchronous training is as reliable as its weakest GPU: one failure stops all of them. The best public data is from Llama 3 405B: in a 54-day snapshot on up to 16K H100s there were **466 job interruptions, 419 unexpected**. About 78% of unexpected interruptions were confirmed or suspected hardware issues, and GPU problems alone (faulty GPUs 30.1%, HBM3 memory 17.2%, and others) were 58.7%. Six were **silent data corruption** (wrong results without a crash). Meta still reached more than 90% effective training time, with manual intervention needed only three times.

Scale that to your run. Llama 3's rate is $419 / 54 / 16{,}384 \approx 4.7 \times 10^{-4}$ unexpected failures per GPU per day. On 2,048 GPUs that is about **0.97 failures per day**, a mean time between failures (MTBF) of ~25 hours.

**Checkpoint interval.** If writing a checkpoint stalls training for $\delta$ seconds and the MTBF is $M$, Young's (1974) approximation for the interval that minimizes expected lost time is

$$\tau \approx \sqrt{2\,\delta\,M}.$$

With $\delta = 60$ s and $M = 25$ h, $\tau \approx 54$ min. Each failure then costs on average $\tau/2$ of recomputed work plus restart time. A full 32B checkpoint (BF16 weights + FP32 master + two FP32 moments, 14 bytes/param) is about 460 GB, written in parallel as one shard per GPU.

Practices that keep effective training time high:

- **Sharded, asynchronous checkpoints**: copy the shard to CPU memory (seconds), then write to storage in the background (PyTorch Distributed Checkpoint, `torch.distributed.checkpoint.async_save`; Olmo 3 uses asynchronous checkpoint writing).
- **Fast restart**: pre-warmed spare nodes, cached containers, quick NCCL initialization; Meta reduced job startup and checkpointing time explicitly.
- **Hang detection**: NCCL watchdogs and the PyTorch NCCL flight recorder (Meta's main tool for diagnosing hangs at 16K GPUs).
- **Health checks and straggler detection**: burn-in tests, removal of slow nodes, monitoring for loss spikes that come from silent data corruption.

## Frameworks

- **Megatron-Core** (NVIDIA): the reference implementation of TP, SP, interleaved PP, CP, EP and the distributed optimizer (ZeRO-1); highest raw performance on NVIDIA hardware. **NeMo** builds recipes, data pipelines and post-training on top of it.
- **TorchTitan** (PyTorch; Liang et al., 2024): PyTorch-native 4D parallelism (FSDP2, TP/SP, async TP, PP, CP) on `DTensor`/`DeviceMesh`, with Float8, `torch.compile` and distributed checkpointing. The paper reports 65% (8B, 1D), 13% (70B, 2D) and 30% (405B, 3D) speedups over optimized baselines on H100s.
- **DeepSpeed** (Microsoft): the original ZeRO stages, ZeRO-Offload/Infinity (CPU/NVMe offload) and Ulysses.
- Also: **OLMo-core** (Ai2), **nanotron**/**picotron** (Hugging Face), **MaxText** (JAX/TPU).

For a 30-40B dense model, FSDP2-based stacks (TorchTitan, OLMo-core) and Megatron-Core are both proven. If you train with Muon, check that your stack shards it by whole matrices (above) before you commit.

## Worked example: sizing a 32B run

Goal: pretrain a Qwen3-32B-shaped dense model ($N = 32.76$B) on $D = 15$T tokens at sequence length 4,096, on 2,048 H100s. (Lab L12 builds this calculator.)

**1. Compute and time.**

$$C = 6ND = 6 \times 32.76 \times 10^9 \times 15 \times 10^{12} = 2.95 \times 10^{24} \text{ FLOPs}.$$

At 40% MFU an H100 delivers $0.40 \times 989 \times 10^{12} = 3.96 \times 10^{14}$ FLOP/s. GPU-hours $= 2.95 \times 10^{24} / 3.96 \times 10^{14} / 3600 \approx 2.07$M. On 2,048 GPUs: ~1,011 hours ≈ **42 days** of pure training (add ~10% for failures and restarts). At \$2 per GPU-hour, about \$4.1M.

**2. Model states.** 524 GB in total. Options:

- FSDP (ZeRO-3) over 64 GPUs (8 nodes, HSDP across the 32 groups): 8.2 GB per GPU.
- TP=8 + ZeRO-1 over DP=256: BF16 weights $2N/8 = 8.2$ GB, BF16 grads 8.2 GB, optimizer $12N/(8 \times 256) = 0.19$ GB, total ~16.6 GB.

**3. Activations per 4,096-token sequence.** ~61 GB without recomputation (too much next to everything else on an 80 GB GPU). Options: full recomputation (~2.7 GB + one layer's ~1 GB working set, +33% FLOPs), or TP=8 + SP (7.6 GB, no recompute).

**4. Batch layout.** Target global batch ~8M tokens = 2,048 sequences. With TP=8: DP = 256, so 8 sequences per DP rank per step: micro-batch 1, gradient accumulation 8.

**5. Step time and communication (TP=8 + ZeRO-1 layout).**

- Compute per step: $6N \times 8.4 \times 10^6 / (2048 \times 3.96 \times 10^{14}) \approx 2.0$ s.
- DP gradient sync (reduce-scatter + all-gather of each GPU's 8.2 GB BF16 gradient shard over 256 ranks on IB at 50 GB/s): $2 \cdot \frac{255}{256} \cdot 8.2 / 50 \approx 0.33$ s, overlapped with the last micro-batch's backward. Fine.
- TP all-reduces: 18.8 GB per GPU per micro-batch over NVLink, ~42 ms vs ~250 ms compute: ~15% if not overlapped. Fine inside a node; impossible across IB.

**6. Long-context stage (32K tokens).** Activations grow 8×: ~485 GB per sequence without recompute, ~61 GB with TP=8 + SP. Add CP=2-4 (zig-zag, all-gather K/V; with 8 KV heads the K/V tensors are 1/8 the size of Q) and/or selective recomputation. Attention FLOPs now rival the $6N$ term, so expect lower MFU (Llama 3: 43% → 38%).

**7. Reliability.** ~1 unexpected failure per day on 2,048 GPUs at Llama 3's rate. Checkpoint every ~1 hour with async sharded saves; budget ~5-10% of wall-clock for failures.

Both layouts work for a 32B dense model. An FSDP-only layout with recomputation is simpler (no model surgery); a TP+PP layout matters more as models and contexts grow. For a real-world reference point at this size, Ai2 reports that Olmo 3 32B's first 5.5T pretraining tokens took ~9.5 days on 512 H100s plus ~35 days on 1,024, including crash recoveries.

## How frontier labs do it

- **Llama 3 405B (Meta, 2024)**: up to 16,384 H100s on 400 Gb/s RoCE; 4D parallelism ordered [TP, CP, PP, DP] (TP=8, PP=16, DP=64-128 at 8K context, 41-43% MFU; CP=16 at 131K, 38%); FSDP without re-sharding after forward; all-gather CP with zig-zag chunks; 466 interruptions in 54 days and still >90% effective training time.
- **DeepSeek-V3 (DeepSeek, Dec 2024)**: 2,048 H800s; PP=16 with DualPipe, EP=64 across 8 nodes, ZeRO-1 DP, no TP; FP8 matmuls. 2.664M H800 GPU-hours for 14.8T pretraining tokens (2.788M with context extension and post-training, \$5.576M at \$2/GPU-hour), with no irrecoverable loss spikes or rollbacks.
- **Llama 4 (Meta, Apr 2025)**: Behemoth pretrained in FP8 on 32K GPUs at 390 TFLOPs/GPU. FP8 matmuls are now the default for large runs (M12).
- **Olmo 3 32B (Ai2, Nov 2025)**: OLMo-core on 1,024 H100s, ~41% MFU, `torch.compile`, async checkpointing; about 56 days from start of pretraining to the Think 32B checkpoint, about \$2.75M at \$2/H100-hour. The most transparent public reference at this lesson's size.
- **GLM-5 (Zhipu, Feb 2026)** and **DeepSeek-V4 (DeepSeek, Apr 2026)**: both train with Muon and both had to rewrite the ZeRO optimizer for it (whole-matrix bucket assignment in V4, owner-only all-gathers in GLM-5; see "Sharding a matrix optimizer"). V4 also keeps a modified DualPipe, adds two-stage CP for compressed attention, and trains up to 1M-token sequences. [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)
- **Kimi K3 (Moonshot, Jul 2026)**, 2.8T total / 104B active: PP with virtual stages + EP + ZeRO-1 DP + "pipeline ZeRO-2" gradient sharding with gradients offloaded to CPU + KDA context parallelism, and peer-to-peer Muon. [arXiv 2607.24653](https://arxiv.org/abs/2607.24653)
- **Mistral Large 4 (Mistral, autumn 2026)**, 1T total / 52B active: 3,840 GB200 GPUs, 45 days, about 4.15M GPU-hours, 36% MFU, 94.1% goodput. Wide EP over the larger GB200 NVLink domain, activation offload to the Grace CPU, ZeRO-2, fine-grained recomputation. [Technical report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/assets/technical_report.pdf)
- **What changed with GB200/GB300 NVL72**: the NVLink domain is 72 GPUs instead of 8, so EP and TP/CP groups no longer have to fit in one 8-GPU server. The "TP ≤ 8" rule becomes "TP and EP inside the NVLink domain".
- **RL infrastructure is now its own distributed system.** Agentic RL needs thousands of sandboxes next to the GPUs. DeepSeek's DSec (Sep 2026) runs about 3M sandboxes per day, more than 380,000 at once, and keeps stateful rollouts separate from preemptible GPU training ([arXiv 2609.22978](https://arxiv.org/abs/2609.22978)). Budget CPU and sandbox capacity, not only GPUs (M17).

## Common mistakes and misconceptions

- "A 32B model needs 64 GB to train (2 bytes × 32B)" → That is only the BF16 weights. Mixed-precision Adam needs ~16 bytes/param (524 GB) plus activations, which can be larger still.
- "ZeRO-3 shards everything, so memory is solved" → ZeRO/FSDP shards model states, not activations. Each GPU still stores activations for its own sequences; you need recomputation, TP+SP or CP for those.
- "ZeRO-1/2 add communication" → Reduce-scatter + all-gather has the same volume as the all-reduce DDP already does. Only ZeRO-3/FSDP adds traffic (1.5×).
- "More TP is always better because it splits everything" → TP puts blocking collectives in every layer. Beyond one NVLink domain (8 GPUs on HGX) it is slower than the compute it saves; use PP or FSDP across nodes.
- "Pipeline parallelism is free if the model is split evenly" → The bubble is $(p-1)/m$ of ideal time; with too few micro-batches (small global batch), a deep pipeline wastes most of the step.
- "High GPU utilization in `nvidia-smi` means good MFU" → `nvidia-smi` utilization only says a kernel was running. MFU counts useful model FLOPs; recomputation, memory-bound kernels and waiting on communication all hide behind 100% "utilization".
- "ZeRO works with any optimizer" → ZeRO cuts flat buffers through the middle of matrices, which is fine for element-wise Adam but breaks Muon, whose update needs whole matrices. Assign whole matrices to ranks (DeepSeek-V4) or gather them before Newton-Schulz (Distributed Muon).
- "Failures are rare at this scale" → At Llama 3's measured rate, a 2,048-GPU job has about one unexpected interruption per day. Plan checkpoints and restarts as part of the design.

## Lab

**L12 · LLM Sizing Calculator** (`labs/l12_sizing/`). You write the functions behind this lesson's worked example: parameter count for a dense or MoE config, training FLOPs ($6ND$), Chinchilla-optimal tokens, GPU-hours and cost from peak FLOP/s and MFU, model-state memory per GPU for DDP and ZeRO-1/2/3 (16 bytes/param split as 2 + 2 + 12), and KV-cache bytes. Then `plan()` applies them to a Qwen3-32B-shaped run. Its demo uses 36T tokens (Qwen3's reported pretraining size) and \$2.50 per GPU-hour, so its totals (about 5.0M GPU-hours, ~100 days on 2,048 GPUs) are larger than the 15T-token example above. Stretch goals add activation memory (the Korthikanti formula), TP/PP degrees and attention FLOPs.

```bash
uv run pytest tests/labs/test_l12_sizing.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l12_sizing.py   # your attempt
```

## Read more

- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) — Rajbhandari et al., 2019. The 16Ψ memory breakdown, the three stages and their communication volumes.
- [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277) — Zhao et al., 2023. How ZeRO-3 is built in PyTorch: units, prefetching, hybrid sharding.
- [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) — Shoeybi et al., 2019. The column/row tensor-parallel split.
- [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473) — Narayanan et al., 2021. 3D parallelism, interleaved 1F1B, how to choose degrees.
- [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) — Korthikanti et al., 2022. The activation-memory formula, sequence parallelism, selective recomputation.
- [Zero Bubble Pipeline Parallelism](https://arxiv.org/abs/2401.10241) — Qi et al., 2023. Splitting backward into input and weight gradients to fill bubbles.
- [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889) — Liu et al., 2023. The ring form of context parallelism.
- [DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509) — Jacobs et al., 2023. All-to-all sequence/head parallelism for long sequences.
- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) — Llama Team, 2024. Section 3.3: 4D parallelism, the MFU table, CP and the reliability statistics.
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — DeepSeek-AI, 2024. Section 3: DualPipe, EP all-to-all kernels, memory savings, FP8, cost.
- [TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training](https://arxiv.org/abs/2410.06511) — Liang et al., 2024. Composable FSDP2/TP/PP/CP with measured speedups; code at [github.com/pytorch/torchtitan](https://github.com/pytorch/torchtitan).
- [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) — Hugging Face, 2025. A long interactive guide to 5D parallelism with memory/communication calculators and benchmarks.

## Key terms

- **Model states** — Parameters, gradients and optimizer states; 16 bytes/param for mixed-precision Adam.
- **Activation recomputation** — Discarding forward activations and recomputing them in backward to save memory at the cost of extra FLOPs.
- **Collective** — A communication operation involving a group of GPUs (all-reduce, reduce-scatter, all-gather, broadcast, all-to-all).
- **Ring all-reduce** — All-reduce as reduce-scatter + all-gather around a ring; each GPU sends $2(P-1)S/P$ bytes.
- **Data parallelism (DP/DDP)** — Full model replica per GPU, different data, gradients averaged by all-reduce.
- **ZeRO-1/2/3** — Sharding optimizer states / + gradients / + parameters across data-parallel ranks.
- **FSDP / FSDP2** — PyTorch's ZeRO-3; FSDP2 shards parameters as DTensors via `fully_shard`.
- **HSDP** — Hybrid sharding: FSDP within a group, replication across groups.
- **Whole-matrix sharding** — Assigning complete weight matrices to ranks so a matrix optimizer such as Muon can orthogonalize them; ZeRO's flat-buffer split cuts matrices.
- **Tensor parallelism (TP)** — Splitting each weight matrix across GPUs (column then row split), with all-reduces inside every layer.
- **Sequence parallelism (SP)** — Sharding the non-matmul activations of a TP group along the sequence dimension, at no extra communication.
- **Pipeline parallelism (PP)** — Splitting layers into stages on different GPUs and streaming micro-batches through them.
- **Pipeline bubble** — Idle time in a pipeline schedule; $(p-1)/m$ of ideal time for GPipe/1F1B, $(p-1)/(vm)$ interleaved.
- **1F1B** — Pipeline schedule alternating one forward and one backward per stage after warm-up, limiting stored activations to $p$ micro-batches.
- **DualPipe** — DeepSeek-V3's bidirectional pipeline schedule that overlaps computation with communication.
- **Context parallelism (CP)** — Splitting each sequence across GPUs for all layers, exchanging K/V for attention (ring or all-gather).
- **Expert parallelism (EP)** — Placing MoE experts on different GPUs, with all-to-all dispatch and combine.
- **Device mesh** — A multi-dimensional arrangement of GPUs, one axis per parallelism type.
- **MFU** — Model FLOPs utilization: useful model FLOP/s divided by peak hardware FLOP/s.
- **HFU** — Hardware FLOPs utilization: like MFU but also counting recomputed FLOPs.
- **NVLink / InfiniBand** — Fast intra-node GPU interconnect / inter-node network (400 Gb/s = 50 GB/s per GPU typical).
- **Silent data corruption** — A hardware fault that produces wrong numbers without crashing.
- **MTBF** — Mean time between failures; sets the checkpoint interval via $\tau \approx \sqrt{2\delta M}$.
