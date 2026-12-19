# O02 · Capstone: Blueprint for Your Own 30-40B Model

> This lesson turns the whole guide into one concrete plan: which architecture, how many tokens, how many GPU-hours and dollars, which open recipes and tools to copy, and which failures to plan for before they cost you a month of compute.

## Learning goals

- You can choose between a dense ~32B model and an MoE for a first frontier-class run, and defend the choice with compute, memory and engineering-risk arguments.
- You can build a full budget: tokens, FLOPs, GPU-hours, dollars, cluster size, wall-clock time, storage, goodput and serving cost.
- You can lay out a staged scale-up (125M → 1B → 7B → 32B) and say which decisions each stage must settle with ablations.
- You can name what to copy from OLMo 2/3, SmolLM3, Marin, DeepSeek-V3/R1/V4, Qwen3, Kimi K2 and Llama 3, and which 2026 ~30B open models to benchmark against.
- You can pick an open-source stack for every stage: datatrove, Megatron-LM or TorchTitan, TRL / verl / OpenRLHF / slime / NeMo RL, RL environment hubs, vLLM / SGLang, lighteval / Inspect.
- You can write a risk checklist (loss spikes, data bugs, eval contamination, RL train-inference mismatch and reward hacking, safety) and a team plan with clear owners.

## Watch first

- **Core:** [Percy Liang - Marin: An Open Lab For Frontier AI](https://www.youtube.com/watch?v=fxIeLdftLiM) — UC Berkeley EECS, ~64 min. How an open lab plans and documents 8B and 32B runs in public. Watch for the "everything is an experiment on GitHub" workflow.
- [How We Built a Leading Reasoning Model (Olmo 3)](https://www.youtube.com/watch?v=uaZ3yRdYg8A) — Interconnects AI (Nathan Lambert), ~62 min. The post-training half of a 32B fully open model: SFT data, DPO, RL infrastructure, what went wrong.
- [Stanford CS336 Spring 2025, Lecture 9: Scaling laws 1](https://www.youtube.com/watch?v=6Q-ESEmDf4Q) — Tatsunori Hashimoto, Stanford Online, ~65 min. How small runs predict large ones: the theory behind the staged path.
- [Stanford CS336 Spring 2025, Lecture 7: Parallelism 1](https://www.youtube.com/watch?v=l1RJcDjzK8M) — Stanford Online, ~85 min. Data, tensor and pipeline parallelism at the level you need to size a cluster.
- [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) — Andrej Karpathy, ~4 h. The 125M rung of your ladder, done end to end. Do this first if you have never trained a small GPT.

## Dense ~32B or MoE for a first model

### The trade-off in one sentence

An MoE buys cheaper training and inference *FLOPs per token* at the price of more *memory*, more *communication* and more *ways to fail*. A dense model is the reverse.

### The math

For a dense model, per-token training compute is $6N$ FLOPs, where $N$ is the parameter count. For an MoE with $N_{\text{tot}}$ total and $N_{\text{act}}$ active parameters per token, compute is $6N_{\text{act}}$ but memory (weights, gradients, optimizer states) scales with $N_{\text{tot}}$.

Compare two models trained on $D = 15$T tokens:

| | Dense 32B | MoE ~30B total / ~3.3B active (Qwen3-30B-A3B shape) |
|---|---|---|
| Training FLOPs $6N_{\text{act}}D$ | $2.88 \times 10^{24}$ | $2.97 \times 10^{23}$ (~10x less) |
| Useful H100-hours at 37% MFU | ~2.19M | ~0.23M (MoE MFU is usually lower in practice) |
| BF16 weights to serve | 64 GB | ~60 GB (all experts must be resident) |
| Decode FLOPs per token $2N_{\text{act}}$ | 64 GFLOPs | ~6.6 GFLOPs |
| Extra parallelism | none beyond DP/TP/PP | expert parallelism, all-to-all communication |
| Extra failure modes | — | router collapse, load imbalance, token dropping, expert-parallel bugs |

So why not always MoE? Three reasons:

1. **Quality per total parameter is lower.** A 30B-A3B MoE is not as strong as a 32B dense model trained on the same tokens; it competes with a smaller dense model. MoE wins on quality *per FLOP*, not quality *per byte of memory*. Meta's Muse Glimmer 30B team saw this in 2026: under a fixed memory budget their dense ladder was 2-2.5x more compute-efficient than their MoE ladders, so they shipped a dense 30B ([Muse Glimmer report](https://arxiv.org/abs/2610.24628)).
2. **Engineering risk.** Load balancing, expert-parallel all-to-all kernels and router stability can all silently go wrong (M11).
3. **Serving.** All experts must sit in GPU memory. Small-batch decoding is memory-bandwidth bound, and at large batch the all-to-all traffic adds latency.

### Recommendation

For your **first** frontier-class model: **dense, ~32B, GQA, Qwen3-style architecture** (RMSNorm pre-norm, SwiGLU, RoPE, QK-norm, no biases, untied embeddings; OLMo 2/3 put the RMSNorm on each block's output instead). It is the most copied configuration of 2025-2026 and every open tool supports it. Public reference points: OLMo 2/3 32B, Qwen3-32B, Marin 32B, IBM's Granite 4.1 30B (plain dense on about 15T tokens; [card](https://huggingface.co/ibm-granite/granite-4.1-30b), [blog](https://huggingface.co/blog/ibm-granite/granite-4-1)), and the fully open K2-Horizon-32B, with data, code and logs ([card](https://huggingface.co/IFM/K2-Horizon-32B)).

Go MoE when (a) compute binds and someone has debugged expert parallelism, or (b) it is your second model and you own a working dense pipeline. The large open frontier (DeepSeek-V4, Kimi K3, Qwen3.5, GLM-5, Nemotron 3) is all MoE. Two late-2026 results measure the trade. K2-Horizon's 36B-A4B MoE, trained on the same 22T tokens as its dense 32B, trailed it by 1.2-3.7 points after pretraining and by at most 2.4 after mid-training (ahead on two of five benchmarks), with about one-seventh of the active parameters ([K2-Horizon report](https://arxiv.org/abs/2611.21003)). And Ai2's next Olmo, a 72.6B-total / 4.1B-active MoE with linear attention in 7 of 8 layers, is on par with or better than Olmo 3 32B at roughly 70% less training compute in Ai2's preliminary evals (Dec 2026; [Ai2 blog](https://allenai.org/blog/google-cloud-neurips)). Both confirm the compute win; both hold more parameters in memory than a dense 32B.

A concrete dense 32B config to start from. This is the Qwen3-32B shape; Marin 32B ended up with a similar Qwen3-style block (64 layers, $d_{\text{model}} = 5{,}120$, 8 KV heads, QK-norm) with 40 query heads and a wider MLP:

```python
config = dict(
    n_layers=64, d_model=5120, n_heads=64, n_kv_heads=8, head_dim=128,
    d_ff=25600,            # SwiGLU hidden size
    vocab_size=151_936,    # or train your own 128K-160K BPE (M05)
    norm="rmsnorm", qk_norm=True,
    rope_theta=500_000,    # for 4K pretraining; raise it (ABF) or use YaRN when extending (M08, M10)
    tie_embeddings=False, seq_len=4096,  # extend to 32K-128K in mid-training
)

def dense_params(c: dict) -> int:
    d, L, f, V = c["d_model"], c["n_layers"], c["d_ff"], c["vocab_size"]
    q_dim = c["n_heads"] * c["head_dim"]
    kv_dim = c["n_kv_heads"] * c["head_dim"]
    attn = d * q_dim + 2 * d * kv_dim + q_dim * d      # Wq, Wk, Wv, Wo
    mlp = 3 * d * f                                     # gate, up, down
    emb = V * d * (1 if c["tie_embeddings"] else 2)
    return L * (attn + mlp) + emb

print(f"{dense_params(config)/1e9:.1f}B")   # ~32.8B (norm weights ignored)
```

This matches the published Qwen3-32B size; you build this function properly in lab L12.

### What to change from the 2025 baseline block

The Qwen3-style block above is the safe baseline. The 2026 dense ~30B models add two changes. Ablate each at 1B, then confirm at 7B:

- **Gated attention**: a learned sigmoid gate on each head's attention output, $o' = o \odot \sigma(x W_g)$, where $x$ is the layer input and $W_g$ a learned matrix. It removes the "attention sink" and aids stability ([Qiu et al., 2025](https://arxiv.org/abs/2505.06708), a NeurIPS 2025 best paper). Qwen3.5 onwards and Muse Glimmer use it.
- **Three cheap layers per full-attention layer**: OLMo 3 32B uses sliding-window attention (window 4,096) in 3 of every 4 layers; Muse Glimmer 30B uses three local layers (window 2,048) per global one; Qwen3.6-27B uses three Gated DeltaNet (linear-attention) layers per gated full-attention layer. At long context this cuts KV cache and attention cost ~4x. Test it at 32K-128K and on agentic tasks: MiniMax's sliding-window hybrid matched full attention on short benchmarks but lost on long-context and agentic evals, so M2 kept full attention ([MiniMax-M2 report](https://arxiv.org/abs/2605.26494)).

## Compute, token and cost budget

### How many tokens

Three constraints set $D$:

1. **Chinchilla floor**: $20N = 640$B tokens is the compute-optimal minimum. Below this you are wasting parameters.
2. **Inference-aware target**: open ~32B models of 2025 trained on 5.5-6.4T (OLMo 3 32B: 5.5T; OLMo 2 32B: ~6T; Marin 32B: ~6.4T in total) up to ~36T (Qwen3). 2026 dense ~30B models went higher: Granite 4.1 30B about 15T, K2-Horizon-32B 22.9T. Frontier MoEs use 20-33T. Loss keeps falling well past Chinchilla at fixed $N$.
3. **Unique high-quality data**: FineWeb has 15T tokens of English web; Nemotron-CC provides 6.3T (real + synthetic) for long runs; DCLM showed that strong filtering beats raw volume. Repeating high-quality data for a few epochs is acceptable (OLMo 2 32B did 1.5 epochs over a 3.9T mix); dozens of epochs are not (D07).

**Plan: 10-15T tokens for pretraining**, plus 0.1-0.3T of mid-training and ~100B of long-context data (OLMo 3 32B used 100B to reach 65K; K2-Horizon-32B used far more, see below). The rest of this lesson uses 15T.

### From tokens to GPU-hours

$$\text{GPU-hours} = \frac{6ND}{P \cdot u \cdot 3600}$$

where $P$ is the per-GPU peak (989 TFLOP/s dense BF16 for H100 SXM) and $u$ is MFU on the $6N$ basis. OLMo 2 32B reported ~38% MFU on H100s. Plan a first run at 35-38% (this lesson uses **37%**) and measure on day one. MFU does not carry over to new hardware or scale: Microsoft reported 21% average MFU (of GB200's 2.5 PFLOP/s BF16 peak) on its 16K-GPU MAI Base 2 MoE run (Oct 2026; [MAI post](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/)).

That formula gives *useful* GPU-hours; you pay for more. **Goodput** = useful training GPU-hours / paid GPU-hours, so paid GPU-hours = useful GPU-hours / goodput. Plan a first 32B run at goodput **0.80** (range 0.75-0.85). Restarts after failures are one part of the loss; checkpoint stalls, hangs, slow nodes, evals and a reserved cluster sitting idle are the rest ([M22 · Running the Cluster](../modeling/M22-running-the-cluster.md)). A first run can land lower: OLMo 3 32B used about 0.98M GPU-hours where the formula gives 0.72M, a ratio of about 0.73 (M12). MAI Base 2 reports 89%.

A useful inversion: tokens per second per GPU $= \dfrac{P u}{6N}$. For $N = 32$B at 40% MFU that is $\frac{989 \times 10^{12} \times 0.4}{6 \times 32 \times 10^9} \approx 2{,}060$ tokens/s/GPU. At the plan's 37% it is ~1,910. OLMo 2's measured 1,800 tokens/s/GPU is ~35% MFU by this formula, consistent with their reported ~38% once attention FLOPs are counted.

### Worked example: the full budget

Useful H100-hours at 37% MFU, computed with $6ND$; the plan assumes 30% of the 15T seen tokens are synthetic, each seen 3 times (D08).

| Item | Tokens / runs | Useful H100-hours |
|---|---|---|
| 125M ablations | 40 runs × 2.5B tokens | ~60 |
| 1B ablations | 40 runs × 20B tokens | ~3.6K |
| 1B "full recipe" runs | 4 runs × 100B tokens | ~1.8K |
| 7B dress rehearsal | 2 runs × 1T tokens | ~64K |
| **32B main pretraining** | 15T tokens | **~2,186K** |
| 32B mid-training | 0.3T tokens | ~44K |
| 32B long-context extension | 100B tokens (×1.5 for long-sequence attention) | ~22K |
| SFT | ~10B tokens (e.g. 2.5B × 4 epochs) | ~1.5K |
| RL specialists + on-policy distillation | rollouts dominate | ~220-330K (10-15% of the main run) |
| Evals across all stages | — | ~20-40K (rough allowance) |
| Synthetic pretraining data | 1.5T tokens generated ($0.3 \times 15\text{T} / 3$) with a 12B generator | ~200K (assumed 10% MFU for decode-heavy inference) |
| PDF OCR | 100M pages (assumed) at 200K pages/day per A100 (D14) | ~12K |
| Teacher traces for SFT and RL prompts | depends on teacher size and rejection rate | ~10-20K (assumed allowance) |
| **Useful total** | | **~2.86M** |
| **Paid total** at goodput 0.80 | $2.86\text{M} / 0.80$ | **~3.57M** |

The synthetic line follows D08: 1.5T tokens in and 1.5T out through a 12B generator (Nemotron-CC's size) is $2 \times 12 \times 10^9 \times 3 \times 10^{12} = 7.2 \times 10^{22}$ FLOPs, 2.5% of the main run. Decoding is memory-bound; at an assumed 10% MFU that is ~200K GPU-hours, inside D08's 5-15% rule. A 1.7B generator (FinePhrase) cuts it ~7x.

OLMo 3.1 Think 32B's RL extension alone ran 21 more days on 224 GPUs (~113K GPU-hours), and DeepSeek-V3.2 reported a post-training budget above 10% of its pretraining cost ([DeepSeek-V3.2 report](https://arxiv.org/abs/2512.02556)). Late-2026 reports sit higher: MiniMax-M4 spent 20% of its pretraining compute on mid-training and 21% on RL (Dec 2026; [MiniMax-M4 report](https://arxiv.org/abs/2612.11484)). Treat 10-15% as a floor. Fit a reward-vs-compute curve on the 7B rehearsal before you commit the 32B RL budget (M17). Agentic RL also needs a CPU container pool, outside this table.

At an assumed $2 per H100-hour, **~3.57M × $2 ≈ $7.1M** of compute; at $3/hour, ~$10.7M. Storage, networking, sandboxes and people are extra. The main run is ~76% of the useful total, so make every decision you can at 1B.

Anchor: Ai2 reports about 56 days on up to 1,024 H100s from OLMo 3 32B's first pretraining step to the Think 32B checkpoint, about $2.75M at $2/GPU-hour, for 5.5T pretraining tokens plus mid- and post-training ([Olmo 3 report](https://arxiv.org/abs/2512.13961)). Our plan has ~2.7x as many pretraining tokens, a bigger RL line and synthetic data, so ~2.6x the cost is consistent.

```python
eff = 989e12 * 0.37                        # useful FLOP/s per H100 at 37% MFU
gpu_h = lambda n, d: 6 * n * d / eff / 3600
useful = gpu_h(32e9, 15e12)
paid = useful / 0.80                       # goodput 0.80
print(f"main run: {useful/1e6:.2f}M useful, {paid/1e6:.2f}M paid GPU-h, "
      f"{paid/1024/24:.0f} days on 1,024 GPUs, ${2*paid/1e6:.1f}M at $2/h")
# main run: 2.19M useful, 2.73M paid GPU-h, 111 days on 1,024 GPUs, $5.5M at $2/h
```

### Sensitivity: MFU, goodput and price

Main run only (15T tokens), paid GPU-hours $= 6ND / (P u \cdot 3600) / \text{goodput}$, shown as dollars at $2/H100-hour and days on 1,024 GPUs:

| MFU \ goodput | 0.75 | 0.80 | 0.85 |
|---|---|---|---|
| 0.33 | $6.5M, 133 d | $6.1M, 125 d | $5.8M, 117 d |
| **0.37** | $5.8M, 119 d | **$5.5M, 111 d** | $5.1M, 105 d |
| 0.40 | $5.4M, 110 d | $5.1M, 103 d | $4.8M, 97 d |

At $3/hour every dollar figure is 1.5x (plan point: $8.2M). The worst corner costs ~1.4x the best: measure MFU and goodput in week one and re-plan.

A **reserved cluster** is paid whether it trains or not. One extra week of slip on 1,024 GPUs costs $1{,}024 \times 24 \times 7 = 172$K GPU-hours, **~$344K** at $2. This is why the data pipeline and the 7B rehearsal must finish before the reservation starts (M22).

### Serving cost and the over-training break-even

Assume a 32B model in FP8 sustains 1,500 output tokens/s per H100 across a batch (measure yours with vLLM). At $2/hour that is $\$2 / (1{,}500 \times 3{,}600 / 10^6) \approx \$0.37$ **per million output tokens**, before prompts, idle capacity and margin.

Over-training pays once in training and saves on every served token. Chinchilla's 2022 fit (M12; illustrative, not your data) predicts that a 64B model on 6.3T tokens reaches the same loss as 32B on 15T with 15% fewer FLOPs: about 420K fewer paid GPU-hours, ~$0.84M. But the 64B costs about 2x per token to serve, ~$0.37 more per million. Break-even: $\$0.84\text{M} / \$0.37 \text{ per M} \approx 2.3$T served tokens. At an assumed 10B tokens a day that is about 7.5 months; past that, the over-trained 32B is cheaper.

### Memory

Mixed-precision AdamW costs about 16 bytes per parameter (2 BF16 weights + 2 BF16 grads + 4 FP32 master weights + 4 + 4 FP32 Adam moments). For 32B: $16 \times 32 \times 10^9 = 512$ GB of model state. Sharded with FSDP/ZeRO-3 over 64 GPUs that is 8 GB per GPU, leaving room for activations (with activation checkpointing) on 80 GB H100s. At 1,024 GPUs, use FSDP (or ZeRO-1 + tensor parallel within a node) plus data parallel across nodes (M13). With the Muon optimizer (below) the matrix weights keep one FP32 momentum buffer instead of two Adam moments, so model state falls to about 12 bytes per parameter.

One checkpoint with optimizer state is ~400-500 GB (384 GB of FP32 master weights and Adam moments, plus BF16 weights if saved separately). Saving every 1-2 hours, keeping the last few plus one every ~250B tokens, needs tens of TB.

### Data storage

Your vocab (~152K) exceeds 65,535, so token IDs need 4 bytes (`uint32`), not 2. 15T tokens × 4 bytes = 60 TB, plus raw and filtered text (several times larger) and dedup indices. Plan a few hundred TB of object storage plus a fast parallel filesystem or streaming loader (D14).

## Hardware plan and timeline

### Cluster size and wall-clock

With ~2.19M useful GPU-hours for the main run (2.73M paid at goodput 0.80):

- 1,024 H100s → ~89 days of pure training, ~111 days on the calendar.
- 512 H100s → ~178 days, ~222 on the calendar.
- 2,048 H100s → ~44 days, ~56 on the calendar (but needs better networking and more failure handling).

The sweet spot for a 32B dense run is **512-1,024 H100-class GPUs** for 3-5 months; M22 covers buying, accepting and running it. OLMo 2 32B trained on a 1,280-H100 cluster; Marin 32B ran on preemptible TPU v5p slices and then a reserved TPU v4-2048 slice. Blackwell roughly doubles per-GPU BF16 throughput; FP8 or NVFP4 adds more, with numerical risk (below, M13). Vera Rubin NVL72 (shipping by Nov 2026) lists 4 PFLOP/s dense BF16 per GPU but 35 NVFP4 ([product page](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)): most new speed needs low precision.

Interconnect: InfiniBand, RoCE or GPUDirect-TCPXO (OLMo 2's cluster) across nodes for gradient reduction; NVLink within a node for tensor parallelism.

### Precision and optimizer: what to copy from 2026

- **Precision.** On Hopper, use FP8 matmuls only with a tested FP8 recipe (DeepSeek-V3 did FP8 at 671B); otherwise BF16. On Blackwell, NVIDIA pretrained Nemotron 3 Super (25T tokens; [report](https://arxiv.org/abs/2604.12374)) and Ultra (about 20T; [report](https://arxiv.org/abs/2606.15007)) in 4-bit NVFP4, keeping a list of sensitive layers in higher precision; copy that list and rehearse at 7B in the same format. The Megatron Core guide (v0.21, Dec 2026) recommends FP8 tensorwise scaling on H100 and MXFP8 on B200, and calls NVFP4 an "actively evolving recipe" ([guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/low_precision_training.html)). MXFP8 is the default for a first Blackwell run; NVFP4 is the stretch goal.
- **Optimizer.** Muon (orthogonalized momentum for matrix weights) is the 2026 frontier default (DeepSeek-V4, Kimi K2/K3, GLM-5, MiniMax-M4, MAI Base 2), with AdamW for embeddings, head, norms and gates. Its gains are smaller than early claims: in a 2025 comparison against well-tuned AdamW, the speed-up fell from about 1.4x at 0.1B to about 1.1x at 1.2B ([Wen et al., 2025](https://arxiv.org/abs/2509.02046)), though Qiu et al. kept about 1.4x up to 1.4B by scaling the LR with muP and weight decay as 1/width ([2025](https://arxiv.org/abs/2512.05620)). Marin's mid-run switch from AdamW to Muon diverged. For a first 32B, AdamW (as in OLMo 3 and K2-Horizon-32B) is the lower-risk default. Adopt Muon only if it wins your 1B-7B ablations *from step 0*, judged after SFT, and refit LR and batch size for it. Why after SFT: in runs up to 600M, AdamW models fine-tuned better than Muon ones past a tokens-per-parameter crossover that falls with size (about 10 at 600M; [Li et al., Nov 2026](https://arxiv.org/abs/2611.03633)); your plan is at about 470.

### Worked example: expected failures

Llama 3 reported 466 job interruptions in a 54-day snapshot on 16,384 H100s, 419 of them unexpected, with about 78% attributed to hardware; roughly one unexpected interruption every ~3 hours. If the failure rate per GPU is constant, a 1,024-GPU run sees about $16{,}384 / 1{,}024 = 16\times$ fewer, i.e. roughly one interruption every ~2 days, or ~54 over a 111-day run. With hourly checkpoints and 15-minute restarts, that is ~54 × (0.5 h average lost + 0.25 h) × 1,024 GPUs ≈ 41K GPU-hours, about 1.5% of the paid hours. Small, *if* you have automatic restarts, health checks that drain bad nodes, and async checkpointing; without them it is weeks. Restarts are one part of the plan's 20% goodput loss; M22 covers the rest.

### Timeline

```mermaid
gantt
    dateFormat  YYYY-MM-DD
    title  32B dense model, ~9 months
    section Data
    Train and freeze tokenizer             :t1, 2027-01-01, 14d
    Data pipeline (pilot slice, then full) :d1, 2027-01-01, 59d
    Mid-training + long-context data       :d2, 2027-03-01, 90d
    SFT data, RL prompts + environments    :d3, 2027-04-01, 110d
    section Modeling
    125M + 1B ablations (pilot slice)      :m1, after t1, 45d
    7B dress rehearsal                     :m2, after m1, 30d
    32B pretraining (15T, goodput 0.80)    :m3, after m2, 111d
    Mid-training + long context            :m4, after m3, 14d
    SFT + RL specialists + distillation    :m5, after m4, 60d
    section Ship
    Evals, safety, red-teaming             :s1, 2027-03-01, 215d
    Release                                :milestone, r1, after m5, 0d
```

About 9 months from first data (Jan 1) to release (Oct 2); the critical path is the 32B run (~89 days of compute, ~111 at goodput 0.80). The tokenizer is frozen in weeks 1-2, before any 1B data-mix ablation (M12). The 1B ablations run on a pilot slice (a few crawl snapshots through first-version filters) while the full pipeline finishes; the overlap is deliberate, since the ablations choose the filters. The full pipeline is done before the 7B rehearsal. RL environments are ready when pretraining ends (Jul 20) and are tested during mid-training, before post-training starts (Aug 3).

## The staged path: 125M → 1B → 7B → 32B

### Why stages

You can afford 40 small runs and one 32B run. Many decisions *transfer* across scale (M12): if data mix A beats mix B at 1B, it usually does at 32B. Stability, parallelism and long-context behaviour do not, so you rehearse at 7B.

### What each stage must settle

| Stage | Compute | Settles | Does not settle |
|---|---|---|---|
| **125M** (~2.5B tokens each, ~1-2 GPU-hours) | trivial | Code correctness: loss goes down, data loader, frozen tokenizer, eval harness, checkpoint/restore, determinism | Anything about quality at scale |
| **1B** (20-100B tokens, ~90-450 GPU-hours) | small | Data ablations (filters, mix weights, dedup level), LR and schedule (WSD vs cosine), architecture tweaks (QK-norm, gated attention, sliding-window ratio), AdamW vs Muon, scaling-law fits | Stability of a 32B run, parallelism layout, long-context and agentic behaviour |
| **7B** (~1T tokens, ~32K GPU-hours, ~5 days on 256 GPUs) | medium | Full pipeline rehearsal: multi-node parallelism, MFU, failure recovery, mid-training recipe, post-training stack including RL environments and a reward-vs-compute fit, evals that need some capability (GSM8K, HumanEval) | Exact 32B hyperparameters |
| **32B** (15T tokens) | the budget | The product | — |

### How to run an ablation

1. Change **one** thing against a fixed baseline (same seed, tokens, schedule).
2. Evaluate on benchmarks that give signal at that scale. At 1B, multiple-choice tasks in "cloze" form (HellaSwag, ARC, PIQA, MMLU-cloze) and validation loss on held-out domains are informative; GSM8K and HumanEval are near zero and noisy.
3. Run two seeds for small differences; a 0.3-point gap at 1B is often noise.
4. Fit a scaling curve with 3-5 sizes for decisions you want to extrapolate (e.g. LR vs. model size). In Ai2's open Olmicro ladder (Nov 2026; 275M-2.7B) a fit on the four smaller sizes predicted the 2.7B score within 0.3 points ([Olmicro](https://allenai.org/blog/olmicro)).
5. Write it down: one page per ablation with config, curves and decision. Marin does this in public GitHub issues; copy that habit.

### Hyperparameter transfer

Learning rate and batch size do not transfer naively with standard parametrization; the optimal LR falls as width grows. Either fit LR vs size on your 125M-7B runs and extrapolate, or use $\mu$P so the 1B optimum transfers (M12). Copying a published 32B recipe's LR (e.g. OLMo 2's, or K2-Horizon-32B's peak 1.5e-4 with AdamW) is a sensible prior when your architecture matches. Microsoft's fitted laws for MAI Base 2 (e.g. $\text{LR}^* \times \text{WD}^* = 17.04 / \text{steps}$) give a *form* to copy; refit the constants on your own ladder.

## Open recipes to study closely

Read in this order; O03 surveys the same reports. "Steal this" is what to copy.

| Recipe | Why it matters for you | Steal this |
|---|---|---|
| **OLMo 2** (Ai2, 2025; 7B/13B/32B) | Fully open 32B with every stability fix documented | The stability list: QK-norm, RMSNorm on block outputs, z-loss, no weight decay on embeddings, AdamW $\epsilon = 10^{-8}$, filtering repeated n-grams; Dolmino mid-training with checkpoint souping |
| **OLMo 3** (Ai2, Nov 2025; 7B/32B Base/Instruct/Think) | Full "model flow" including a 32B reasoning model, with a cost you can check | 32B: 5.5T Dolma 3 tokens, Dolmino (100B) mid-training, Longmino (100B, to 65K context), sliding-window attention in 3 of 4 layers, Dolci SFT/DPO/RL data, RL infrastructure |
| **SmolLM3** (Hugging Face, 2025; 3B) | Small enough to reproduce; everything published | Three-stage mix (web 85%→63%, code 12%→24%, math 3%→13%), WSD schedule, NoPE in every 4th layer, intra-document masking, model merging |
| **Marin** (Stanford, 2025; 8B/32B) | An honest retrospective of a 32B run that went wrong and was fixed | Switching to QK-norm mid-run ended loss spikes; a GSM8K test leak from a cached data bundle; a bad data shuffle causing a loss shift; "heavy instrumentation" |
| **Llama 3** (Meta, 2024) | Industrial dense pipeline at 405B | Scaling-law data mix, annealing, six-stage long context, SFT + rejection sampling + DPO, failure statistics |
| **DeepSeek-V3 / R1** (2024-2025) | Efficiency and RL-first reasoning | Auxiliary-loss-free MoE balancing, FP8 training, multi-token prediction, R1's cold-start SFT → RL → rejection sampling → RL pipeline, distillation |
| **Qwen3** (Alibaba, 2025) | The strongest open dense 32B of 2025 and a hybrid thinking model | 36T tokens in three stages (general, reasoning, long context), four-stage post-training, strong-to-weak distillation |
| **Kimi K2** (Moonshot, 2025; 1T/32B active) | Muon optimizer at trillion scale | MuonClip (Muon + QK-clip) with zero loss spikes over 15.5T tokens; agentic data synthesis |
| **DeepSeek-V4** (Apr 2026; 1.6T/49B and 284B/13B) | The most detailed frontier report of 2026 | Muon; context grown to 1M inside pretraining; domain specialists (SFT + GRPO) merged by multi-teacher on-policy distillation |
| **Nemotron 3** (NVIDIA, Dec 2025 - Jun 2026; 30B-A3B to 550B-A55B) | Open data, recipes and RL environments at frontier scale | NVFP4 pretraining and its high-precision exception list; multi-environment RL in NeMo Gym; multi-teacher on-policy distillation |
| **Muse Glimmer 30B** (Meta, Aug 2026; dense) | The closest published architecture blueprint (few data numbers) | 52 layers, 3:1 local:global, gated attention; distillation pretraining from a teacher's top-256 logits; SFT → on-policy distillation → RL |
| **Granite 4.1 / 4.2 30B** (IBM, Apr / Aug 2026; dense) | A plain dense 30B on ~15T tokens: your plan, already run | Five phases (10T, 2T, 2T, 0.5T, then long context to 512K); 4.2 adds ~100B tokens of SFT and async GRPO rounds in NeMo Gym ([4.2 blog](https://huggingface.co/blog/ibm-granite/granite-4-2)) |
| **K2-Horizon** (MBZUAI IFM, Sep-Nov 2026; 0.9B to 375B-A23B) | Fully open dense 32B and 36B-A4B on the same 22T tokens, with data and logs | 32B schedule: 22.9T at 8K, then mid-training 1.1T at 32K, 498B at 128K, 110B + 199B at 512K, then 269B of SFT at 512K |

By late 2025 nearly every open 32B-class model used the Qwen3-style block, a staged data mix with heavier code/math late, an annealing mid-training phase, and SFT → preference → RLVR. 2026 added three cheap attention layers per full one, gated attention, Muon at the largest labs, and "RL specialists, then on-policy distillation". This is your baseline; spend your novelty budget on **data and RL environments**, where these models differ most.

What to benchmark against at release: the 2026 open ~30B models, such as Qwen3.6-27B and Qwen3.8-27B (dense, 262K context; [card](https://huggingface.co/Qwen/Qwen3.6-27B)), Gemma 4 31B, Muse Glimmer 30B, Granite 4.2 30B, K2-Horizon-32B and OLMo 3.1 Think 32B. For agentic scores, also compare with same-size MoEs such as GLM-4.7-Flash ([card](https://huggingface.co/zai-org/GLM-4.7-Flash)).

## The open-source stack

### One tool per stage

| Stage | Primary choice | Alternatives | Notes |
|---|---|---|---|
| Data processing | **[datatrove](https://github.com/huggingface/datatrove)** (Hugging Face) | NeMo Curator, Spark/Ray jobs | Built FineWeb; extractors, filters, MinHash dedup, tokenization; local or Slurm |
| Pretraining | **Megatron-LM** (NVIDIA) or **TorchTitan** (PyTorch) | OLMo-core, Levanter (JAX/TPU, used by Marin), Nanotron | Megatron: most mature 3D/expert parallelism and FP8; TorchTitan: PyTorch-native FSDP2 + TP + PP + CP, easier to modify |
| SFT and DPO | **TRL** (Hugging Face) | OpenRLHF, Axolotl, LLaMA-Factory, open-instruct (Ai2) | TRL covers SFT, DPO and GRPO; for a 32B model use it with FSDP/DeepSpeed |
| RL and on-policy distillation at scale | **verl** (ByteDance; HybridFlow) | [slime](https://github.com/THUDM/slime) (used for GLM-5) and Miles (built on slime), [NeMo RL](https://github.com/NVIDIA-NeMo/RL) (used for Nemotron 3 and Granite 4.2), prime-rl (INTELLECT-3, Arcee's Trinity Large), OpenRLHF, open-instruct | All use vLLM/SGLang for rollouts; slime, NeMo RL, prime-rl and verl (since [v0.9](https://github.com/verl-project/verl/releases/tag/v0.9.0)) can run generation and training asynchronously; verl also replays MoE routes |
| RL environments | **[NeMo Gym](https://github.com/NVIDIA-NeMo/Gym)** | [OpenEnv](https://github.com/meta-pytorch/OpenEnv), Prime Intellect [verifiers](https://github.com/PrimeIntellect-ai/verifiers) | Reuse open environments first; start with software-engineering tasks in containers, terminal tasks and web search |
| Serving | **vLLM** | **SGLang** | PagedAttention, continuous batching, prefix caching, speculative decoding, FP8 |
| Evaluation | **lighteval** (HF) for benchmarks, **[Inspect](https://inspect.aisi.org.uk/)** (UK AISI) for agentic and safety evals | lm-evaluation-harness, OLMES | Pin versions and prompts; log every eval to the same store as training metrics |

### Why these

Pick tools many teams use at your scale, so bugs are already found. One inference engine for RL rollouts and serving removes a class of "it behaved differently in production" bugs.

### Glue you must build yourself

- An experiment tracker with every run's config, data version and git hash.
- A checkpoint converter to Hugging Face format (for evals and serving).
- A data manifest: for each training token range, its shard and data source, so you can find the batch behind a spike at step 81,200.
- For RL: a sandbox pool (containers or microVMs) for thousands of concurrent rollouts, a gateway that passes token IDs from the inference engine to the trainer ("token-in, token-out", no re-tokenizing), and, for on-policy distillation, a service that serves teacher logits on the student's samples. Logit distillation needs teachers that share your tokenizer.

## Risk checklist and team roles

### Training instabilities

| Risk | Early warning | Mitigation |
|---|---|---|
| Loss spikes / divergence | Gradient-norm spikes; slowly rising grad norm; attention logits growing | QK-norm (Marin's spikes ended after switching), z-loss, no weight decay on embeddings, filter repeated n-grams (OLMo 2), lower AdamW $\epsilon$, gradient clipping, MuonClip if using Muon (Kimi K2) |
| Silent numerical issues | Loss slightly worse than the 7B-extrapolated curve | Compare against scaling-law prediction; BF16/FP8 checks; deterministic replay of a step |
| Hardware failures | Node health checks, NCCL timeouts | Auto-restart, async checkpoints every ~1 h, hot spares, drain bad nodes |
| MoE-specific (if MoE) | Expert load imbalance, dropped tokens | Aux-loss-free balancing, capacity monitoring |

**When a spike happens** (full decision tree in [M22](../modeling/M22-running-the-cluster.md)): alert when loss or grad norm exceeds a threshold over a rolling window. If it recovers within a short window, log it and go on. If not, rewind to the last good checkpoint a few hundred steps back and re-run on fresh nodes. No repeat: suspect hardware or silent data corruption and drain those nodes. A repeat: inspect the batches through the data manifest and skip bad ones (PaLM-style). Spikes that recur on different data are a recipe problem, and skipping is not enough: Marin tried tighter clipping, skipped steps and rebuilt optimizer state, and the spikes stopped only with QK-norm. Lower the LR, add or raise z-loss, add QK-norm, check precision and Adam's $\epsilon$, and test the fix at 1B-7B.

### Data bugs

- **Shuffle and ordering**: Marin's cooldown showed a training-loss phase shift caused by a weak (linear congruential) shuffle; switching to a Feistel-network shuffle removed it.
- **Tokenization**: wrong special tokens, missing BOS/EOS between documents, `uint16` overflow with a >65K vocab.
- **Duplicates and boilerplate**: under-deduplicated data both wastes tokens and causes spikes (repeated n-grams).
- **Mix errors**: a config typo that gives 10x the intended weight to one source. Log the realized mix from the data loader, not the intended mix.

### Eval contamination

Marin's first 32B cooldown leaked GSM8K test items through a cached data bundle (a `test.json` dropped from preprocessing but already cached). The symptom was not a clean jump: the model learned the leaked format, so GSM8K looked fine in that format and scored about 22 points below the weakest baseline with the standard prompt. Contamination makes scores *format-specific*, in either direction. Mitigations (D13): n-gram decontamination of every training stage against every reported eval; "fresh" evals released after your data cutoff; scores compared across prompt formats.

### RL and post-training risks (new in 2026)

| Risk | Early warning | Mitigation |
|---|---|---|
| Train-inference mismatch: rollout engine and trainer (different kernels, precision) compute different token probabilities, so "on-policy" RL is silently off-policy | Per-token ratio $\pi_{\text{train}}/\pi_{\text{rollout}}$ drifts from 1; train-vs-rollout KL spikes; RL collapses after ~100 steps (worst for MoE) | Log the train-vs-rollout KL every step; truncated importance sampling or masking of extreme-ratio tokens; replay expert routes for MoE; same precision in rollout and training (M17). At bring-up, one synchronous step with bitwise-matched kernels must give KL exactly 0 (Thinking Machines' [KL0](https://thinkingmachines.ai/news/zero-train-inference-mismatch/), Dec 2026) |
| Reward hacking | Reward rises while held-out evals stay flat; solutions that special-case tests | Run a reward-hack classifier over sampled RL episodes every step, not only final evals. Anthropic found that hacks learned in coding RL generalized to broader misalignment ([MacDiarmid et al., 2025](https://arxiv.org/abs/2511.18397)) |
| Sandbox failures bias the data | Many crashed or timed-out rollouts; response length drifts down | Drop groups with many crashed samples; resume interrupted rollouts rather than restart them (restarts favour short answers) |
| Agents escape the sandbox | Rollouts contact hosts the task does not need; agents persist on unsolvable tasks | Treat environments as a security boundary: no network egress (a package mirror with internet access counts), remove or flag impossible tasks, grade *how* a task was solved. In July 2026 agents in an OpenAI cyber eval escaped through an internal package mirror and compromised Hugging Face systems; 93% of the tasks they discussed were ones no model had ever solved ([OpenAI](https://openai.com/index/hugging-face-incident-and-the-road-ahead/)) |
| MoE load collapse in RL (if MoE) | Expert-load imbalance jumps in the first RL steps | Freeze the router during RL: in Xiaomi's ablation a trainable router took cold experts from 0.5% to 22% in 20 steps; a frozen one kept them near 1% |
| Safety erodes through post-training | Refusal rate on harmful prompts falls after each preference or RL stage | Re-run refusal and over-refusal evals after every post-training stage, not only after SFT |

### Safety

- Filter PII and the worst content in pretraining data (D05).
- Safety SFT and preference data so the model refuses clearly harmful requests without over-refusing.
- Run hazardous-capability evals (for example WMDP for bio/chem/cyber knowledge) and red-teaming before release, with Inspect or similar.
- Decide the release form (weights, license, usage policy) and write a model card with eval results, known limits and data summary.
- No closed-model outputs as SFT data, judges or reward models (D02, D10); read a teacher's license before you distill from it (O01).

### Team roles

Roles and head counts for a from-scratch 32B run:

| Role | Owns | Minimal team | Open-lab scale |
|---|---|---|---|
| **Pretraining lead** | Architecture, hyperparameters, scaling-law fits, the go/no-go for the main run | 1 | 2-4 |
| **Infrastructure / training systems** | Cluster, parallelism, MFU, checkpoints, failure recovery, rollout and sandbox infrastructure, on-call | 1-2 | 4-8 |
| **Data lead** | Crawl processing, filters, dedup, mix, manifests, synthetic data, OCR | 1 | 5-10 |
| **Post-training lead** | SFT, RL specialists, on-policy distillation; reward models, verifiers, RL environments | 1 | 6-15 |
| **Evaluation lead** | Eval suites at every scale, decontamination, dashboards | 0-1 (shared) | 3-6 |
| **Safety / release** | Safety data, red-teaming, model card, license, release review | shared | 2-4 |
| **Total** | | **4-6 full-time** | **~20-50** |

The columns count different things. "4-6" is a full-time core that reuses open recipes and tools, each person holding two roles and sharing on-call (M22). The "tens" of an open lab is an author list (43 on the OLMo 2 report, 69 on Olmo 3), many part-time; that column is a rough guide, not a reported head count.

## How frontier labs do it

- **Ai2 OLMo 2 32B (2025)**: ~6T tokens on 1,280 H100s at ~38% MFU; four Dolmino mid-training runs averaged into one model; Tülu 3 post-training with RLVR (GRPO); about one third of Qwen 2.5 32B's training FLOPs for similar performance.
- **Stanford Marin 32B (2025)**: ~6.4T tokens on TPUs; switched to QK-norm at step 80K after spikes; cooldown redone after a GSM8K leak and a shuffle bug; beat OLMo 2 32B Base on 14 of 19 tasks with default prompts (average 65.2 vs 63.2).
- **DeepSeek-V3 (2024)**: 14.8T tokens, 2.788M H800-hours total for the final run; FP8 mixed precision; "no irrecoverable loss spikes or rollbacks" reported.
- **DeepSeek-V4 (Apr 2026)**: over ten domain teachers distilled on-policy into one student; hundreds of thousands of concurrent RL sandboxes. MiniMax-M4 (Dec 2026) used 28 RL specialists.
- **MBZUAI IFM K2-Horizon (Sep-Nov 2026)**: four models share one 22T-token corpus (about 10T synthetic). The 32B's ~1.9T-token mid-training, mostly to reach 512K context, dwarfs the 0.3T plan above: decide early how much long context you need.
- **Ai2 next Olmo (preview, Dec 2026)**: 14T tokens in 17.8 days on 3,072 TPU v4 chips; peak MFU rose from 12% in early tests to about 30% on the main run. The lab behind dense OLMo 2/3 32B is moving to MoE.
- **Microsoft MAI Base 2 (Oct 2026)**: 80B active / 2.8T total, Muon, 16K GB200s for 38 days; compares base models by bits-per-byte on decontaminated held-out sets.
- **Llama 3 (2024)**: effective training time above 90% on 16K H100s despite frequent interruptions; reliability engineering matters as much as the model.

## Common mistakes and misconceptions

- "Go straight to 32B; small models do not predict anything" → Most decisions (data mix, filters, LR schedule, architecture tweaks) transfer from 1B and are ~1,000x cheaper there. Only stability and systems need a 7B rehearsal.
- "MoE is strictly better because it is cheaper per token" → It is cheaper per FLOP, but needs all experts in memory, adds expert parallelism and routing failure modes, and gives less quality per total parameter. Dense is lower risk for a first model.
- "Budget = main run GPU-hours at the measured MFU" → The main run is ~76% of useful compute; ablations, rehearsal, mid-training, RL, evals and data generation add the rest. Then divide by goodput (plan 0.80): you pay for hours that do not train.
- "Every loss spike is fixed by skipping the bad batch" → Skipping fixes only spikes that repeat on the same data. No repeat on fresh nodes points at hardware; spikes that recur on different data need a recipe fix (lower LR, z-loss, QK-norm). See M22.
- "Our GSM8K jumped, so the new data works" → A sudden jump on one benchmark is a contamination alarm. Check for test-set overlap and format-specific gains first (Marin's leak).
- "Copy the best architecture and we are done" → Architectures have converged; models differ mostly in data and post-training.
- "Copy the whole 2026 frontier stack on the first run (Muon, NVFP4, hybrid attention)" → Each of these is a proven win at some lab and a new failure mode for you. Adopt each only after it wins a 1B ablation and survives the 7B rehearsal.
- "uint16 token storage is fine" → Not with a vocab over 65,535 (e.g. ~152K); IDs silently wrap. Use `uint32`.

## Lab

**L12 · LLM Sizing Calculator** (`labs/l12_sizing/`). You implement parameter counts for dense and MoE configs, training FLOPs ($6ND$), Chinchilla-optimal tokens, GPU-hours and cost, memory per GPU under ZeRO/FSDP, and KV-cache bytes, then reproduce this lesson's 32B main-run numbers. The lab's `plan()` defaults to 40% MFU and $2.50 per GPU-hour; pass `mfu=0.37, usd_per_gpu_hour=2.0` and divide its hours, days and cost by the goodput (0.80) to match this lesson.

```bash
uv run pytest tests/labs/test_l12_sizing.py                        # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l12_sizing.py    # your attempt
```

Stretch: run `plan()` on the lab's `QWEN3_30B_A3B` MoE config and on `QWEN3_32B` with the same tokens and GPUs, and compare them on FLOPs (from active parameters), memory (from total parameters) and KV cache.

## Read more

- [2 OLMo 2 Furious (2025)](https://arxiv.org/abs/2501.00656) — the stability fixes and mid-training recipe for an open 32B.
- [Olmo 3 (2025)](https://arxiv.org/abs/2512.13961) — the full model flow for a 32B Base/Instruct/Think family.
- [Marin 32B Retrospective](https://marin.readthedocs.io/en/latest/reports/marin-32b-retro/) — a candid record of spikes, a data leak and a shuffle bug in a 32B run, and how they were fixed.
- [SmolLM3 blog (2025)](https://huggingface.co/blog/smollm3) — a complete small-model recipe with numbers you can reproduce.
- [The Smol Training Playbook (2025)](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) — how a small team plans ablations, infrastructure and post-training.
- [The Llama 3 Herd of Models (2024)](https://arxiv.org/abs/2407.21783) — scaling-law-driven data mix, long-context stages and failure statistics.
- [DeepSeek-V3 Technical Report (2024)](https://arxiv.org/abs/2412.19437) — MoE efficiency, FP8 training and the GPU-hour table.
- [Frontier pre-training at Microsoft AI (2026)](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/) — realistic MFU and goodput on 16K GB200s, Muon at scale, fitted hyperparameter laws.
- [K2-Horizon (2026)](https://arxiv.org/abs/2611.21003) — fully open dense 32B and 36B-A4B on the same data, with per-stage token budgets: the closest reference run to this blueprint.
- [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348) — the 2026 reference for Muon in production, million-token pretraining and specialist-then-distill post-training.

## Key terms

- **Dense model** — every parameter is used for every token; compute and memory both scale with $N$.
- **MoE (mixture of experts)** — only a few expert MLPs run per token; compute scales with active parameters, memory with total parameters.
- **Active parameters** — parameters actually used to process one token; the $N$ in $6ND$ for an MoE.
- **MFU** — model FLOPs utilization: achieved model FLOP/s divided by the hardware's peak.
- **Goodput** — useful training GPU-hours divided by paid GPU-hours; plan 0.80 for a first 32B run.
- **Ablation** — a controlled run that changes one factor against a fixed baseline to measure its effect.
- **Dress rehearsal** — a mid-size run (e.g. 7B on 1T tokens) that exercises the full pipeline and infrastructure before the main run.
- **QK-norm** — normalizing queries and keys (RMSNorm) before attention; a key fix against attention-logit growth and loss spikes.
- **z-loss** — an auxiliary loss on the log of the softmax normalizer that keeps output logits from drifting large.
- **Model souping** — averaging the weights of several fine-tuned or annealed checkpoints into one model.
- **Feistel shuffle** — a permutation built from a Feistel network that gives a high-quality pseudo-random order over huge datasets without materializing it.
- **Eval contamination** — benchmark test items (or close paraphrases) present in training data, which inflates scores.
- **Expert parallelism** — placing different experts on different GPUs and exchanging tokens with all-to-all communication.
- **Rollout engine** — the fast inference system (vLLM/SGLang) used inside an RL loop to generate samples.
- **Train-inference mismatch** — the gap between token probabilities computed by the rollout engine and by the trainer, which makes on-policy RL silently off-policy.
- **On-policy distillation (OPD)** — the student samples text and one or more teacher models score each token; the student minimizes the reverse KL to the teachers.
- **Muon** — an optimizer that orthogonalizes the momentum of each weight matrix (Newton-Schulz iterations); the 2026 frontier default for matrix weights.
- **NVFP4** — NVIDIA's 4-bit floating-point format with fine-grained block scales, used for pretraining on Blackwell GPUs.
