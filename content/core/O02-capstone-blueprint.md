# O02 · Capstone: Blueprint for Your Own 30-40B Model

> This lesson turns the whole guide into one concrete plan: which architecture, how many tokens, how many GPU-hours and dollars, which open recipes and tools to copy, and which failures to plan for before they cost you a month of compute.

## Learning goals

- You can choose between a dense ~32B model and an MoE for a first frontier-class run, and defend the choice with compute, memory and engineering-risk arguments.
- You can build a full budget: tokens, FLOPs, GPU-hours, dollars, cluster size, wall-clock time, storage and expected hardware failures.
- You can lay out a staged scale-up (125M → 1B → 7B → 32B) and say which decisions each stage must settle with ablations.
- You can name what to copy from OLMo 2/3, SmolLM3, Marin, DeepSeek-V3/R1/V4, Qwen3, Kimi K2 and Llama 3, and which 2026 ~30B open models to benchmark against.
- You can pick an open-source stack for every stage: datatrove, Megatron-LM or TorchTitan, TRL / verl / OpenRLHF / slime / NeMo RL, RL environment hubs, vLLM / SGLang, lighteval / Inspect.
- You can write a risk checklist (loss spikes, data bugs, eval contamination, RL train-inference mismatch and reward hacking, safety) and a team plan with clear owners.

## Watch first

- [Percy Liang - Marin: An Open Lab For Frontier AI](https://www.youtube.com/watch?v=fxIeLdftLiM) — UC Berkeley EECS, ~64 min. How an open lab plans and documents 8B and 32B runs in public. Watch for the "everything is an experiment on GitHub" workflow.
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
| H100-hours at 40% MFU | ~2.02M | ~0.21M (MoE MFU is usually lower in practice) |
| BF16 weights to serve | 64 GB | ~60 GB (all experts must be resident) |
| Decode FLOPs per token $2N_{\text{act}}$ | 64 GFLOPs | ~6.6 GFLOPs |
| Extra parallelism | none beyond DP/TP/PP | expert parallelism, all-to-all communication |
| Extra failure modes | — | router collapse, load imbalance, token dropping, expert-parallel bugs |

So why not always MoE? Three reasons:

1. **Quality per total parameter is lower.** A 30B-A3B MoE is not as strong as a 32B dense model trained on the same tokens; it competes with a smaller dense model. MoE wins on quality *per FLOP*, not quality *per byte of memory*. Meta's Muse Glimmer 30B team saw this in 2026: under a fixed memory budget their dense ladder was 2-2.5x more compute-efficient than their MoE ladders, so they shipped a dense 30B ([Muse Glimmer report](https://arxiv.org/abs/2610.24628)).
2. **Engineering risk.** Load balancing (auxiliary losses, or DeepSeek-V3's auxiliary-loss-free bias balancing), expert-parallel all-to-all kernels, and router stability can all silently go wrong. M11 covers them.
3. **Serving.** All experts must sit in GPU memory. Small-batch decoding is memory-bandwidth bound, and at large batch the all-to-all traffic adds latency.

### Recommendation

For your **first** frontier-class model: **dense, ~32B, GQA, Qwen3-style architecture** (RMSNorm pre-norm, SwiGLU, RoPE, QK-norm, no biases, untied embeddings; OLMo 2/3 differ mainly by putting the RMSNorm on each block's output instead of its input). It is the most copied configuration of 2025-2026, every open tool supports it, and OLMo 2 32B, OLMo 3 32B, Qwen3-32B and Marin 32B give you four public reference points to compare against. 2026 added two more: IBM's Granite 4.1 30B, a plain GQA/RoPE/SwiGLU dense model on about 15T tokens ([card](https://huggingface.co/ibm-granite/granite-4.1-30b), [blog](https://huggingface.co/blog/ibm-granite/granite-4-1)), and the fully open K2-Horizon-32B, with data, code and logs ([card](https://huggingface.co/IFM/K2-Horizon-32B)).

Go MoE when (a) your compute is the binding constraint and you have someone who has debugged expert parallelism before, or (b) you are doing a second model and already own a working dense pipeline. The large open frontier (DeepSeek-V4, Kimi K3, Qwen3.5, GLM-5, Nemotron 3) is all MoE, so the second model should probably be MoE. Two late-2026 open results measure the trade. K2-Horizon's 36B-A4B MoE, trained on the same 22T tokens as its dense 32B, trailed it by 1.2-3.7 points after pretraining and by at most 2.4 after mid-training (ahead on two of five benchmarks), with about one-seventh of the active parameters ([K2-Horizon report](https://arxiv.org/abs/2611.21003)). And Ai2's next Olmo, a 72.6B-total / 4.1B-active MoE with linear attention in 7 of 8 layers, is on par with or better than Olmo 3 32B at roughly 70% less training compute in Ai2's preliminary evals (Dec 2026; [Ai2 blog](https://allenai.org/blog/google-cloud-neurips)). Both confirm the compute win; both hold more parameters in memory than a dense 32B. At ~30B both choices are alive in 2026: dense Qwen3.6-27B and Gemma 4 31B next to MoE Qwen4-35B-A3B and Gemma 4 26B-A4B.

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
- **Three cheap layers per full-attention layer**: OLMo 3 32B uses sliding-window attention (window 4,096) in 3 of every 4 layers; Muse Glimmer 30B uses a [local, local, local, global] pattern with a 2,048 window and RoPE only on the local layers; Qwen3.6-27B uses three Gated DeltaNet (linear-attention) layers per gated full-attention layer. At long context this cuts the KV cache and attention cost by about 4x. If you also drop RoPE from the global layers (Glimmer, Beam, Ergo), check for endless generation after post-training: Qwen saw it with NoPE global layers and kept RoPE (M10). Test it at 32K-128K context and on agentic tasks: MiniMax found that a sliding-window hybrid matched full attention on short benchmarks but lost on long-context and agentic evals, and used full attention in M2 ([MiniMax-M2 report](https://arxiv.org/abs/2605.26494)).

## Compute, token and cost budget

### How many tokens

Three constraints set $D$:

1. **Chinchilla floor**: $20N = 640$B tokens is the compute-optimal minimum. Below this you are wasting parameters.
2. **Inference-aware target**: open ~32B models of 2025 trained on 5.5-6.4T (OLMo 3 32B: 5.5T; OLMo 2 32B: ~6T; Marin 32B: ~6.4T in total) up to ~36T (Qwen3). 2026 dense ~30B models went higher: Granite 4.1 30B about 15T, K2-Horizon-32B 22.9T. The 2026 frontier MoEs use 20-33T (Nemotron 3 Ultra about 20T, DeepSeek-V4 32-33T). Loss keeps falling well past Chinchilla at fixed $N$.
3. **Unique high-quality data**: you need the tokens. FineWeb has 15T tokens of English web; Nemotron-CC provides 6.3T tokens (real + synthetic) designed for long runs; DCLM showed that strong filtering beats raw volume. Repeating high-quality data for a few epochs is acceptable (OLMo 2 32B did 1.5 epochs over a 3.9T mix); dozens of epochs are not (D07).

**Plan: 10-15T tokens for pretraining**, plus 0.1-0.3T of mid-training and ~100B of long-context data (OLMo 3 32B used 100B to reach 65K; K2-Horizon-32B used far more, see below). The rest of this lesson uses 15T.

### From tokens to GPU-hours

$$\text{GPU-hours} = \frac{6ND}{P \cdot u \cdot 3600}$$

where $P$ is the per-GPU peak (989 TFLOP/s dense BF16 for H100 SXM) and $u$ is MFU. Real numbers for $u$: OLMo 2 32B reported ~38% MFU on H100s. Plan for 35-40% on H100 with a mature stack, and measure on day one. It does not carry over to new hardware or scale for free: Microsoft reported 21% average MFU (against GB200's 2.5 PFLOP/s BF16 peak) and 89% goodput (share of time in which training progressed) for its 16K-GPU MAI Base 2 MoE run (Oct 2026; [MAI post](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/)). Budget with goodput too: GPU-hours you pay for = compute GPU-hours / goodput.

A useful inversion: tokens per second per GPU $= \dfrac{P u}{6N}$. For $N = 32$B at 40% MFU that is $\frac{989 \times 10^{12} \times 0.4}{6 \times 32 \times 10^9} \approx 2{,}060$ tokens/s/GPU. OLMo 2's measured 1,800 tokens/s/GPU is ~35% MFU by this formula, consistent with their reported ~38% once attention FLOPs are counted.

### Worked example: the full budget

All numbers below are H100-hours at 40% MFU, computed with $6ND$.

| Item | Tokens / runs | H100-hours |
|---|---|---|
| 125M ablations | 40 runs × 2.5B tokens | ~50 |
| 1B ablations | 40 runs × 20B tokens | ~3.4K |
| 1B "full recipe" runs | 4 runs × 100B tokens | ~1.7K |
| 7B dress rehearsal | 2 runs × 1T tokens | ~59K |
| **32B main pretraining** | 15T tokens | **~2,022K** |
| 32B mid-training | 0.3T tokens | ~40K |
| 32B long-context extension | 100B tokens (×1.5 for long-sequence attention) | ~20K |
| SFT | ~10B tokens (e.g. 2.5B × 4 epochs) | ~1.3K |
| RL specialists + on-policy distillation | rollouts dominate | ~200-300K (10-15% of the main run) |
| Evals across all stages | — | ~20-40K (rough allowance) |
| Failures, restarts, re-runs (~10% of main run) | — | ~200K |
| **Total** | | **~2.6M** |

The RL line is the one that changed most since 2025. OLMo 3.1 Think 32B's RL extension alone ran 21 more days on 224 GPUs (~113K GPU-hours), and DeepSeek-V3.2 reported a post-training budget above 10% of its pretraining cost ([DeepSeek-V3.2 report](https://arxiv.org/abs/2512.02556)). Late-2026 reports sit higher: MiniMax-M4 spent 20% of its pretraining compute on mid-training and 21% on RL (Dec 2026; [MiniMax-M4 report](https://arxiv.org/abs/2612.11484)), and Thinking Machines' single RL run for the 17B-active Inkling 2 Small used over $4 \times 10^{23}$ FLOPs (Nov 2026; [post](https://thinkingmachines.ai/news/inkling-2-small/)). Treat 10-15% as a floor. Most RL GPUs generate rather than train: INTELLECT-3 used 128 H200s to train and 352 for rollouts ([INTELLECT-3 report](https://arxiv.org/abs/2512.16144)). Fit a reward-vs-compute curve on the 7B rehearsal before you commit the 32B RL budget (M17). For the loss, a GRPO-family method is the default on verifiable tasks; on long agentic trajectories a learned critic is back (Step 3.5 Flash; SAO for GLM-5.2, Jul 2026), so choose per workload. Agentic RL also needs CPU capacity outside this table: a container pool that runs code, tests and tools.

At an assumed $2 per H100-hour, **~$5.3M** of compute. At $3/hour, ~$7.9M. Add storage, networking, CPU sandboxes, people and evaluation APIs on top. The main run is ~77% of the total, so make every decision you can at 1B.

A real anchor: Ai2 reports about 56 days on up to 1,024 H100s from the first pretraining step of OLMo 3 32B to the Think 32B checkpoint, about $2.75M at $2/GPU-hour, for 5.5T pretraining tokens plus mid-training and post-training ([Olmo 3 report](https://arxiv.org/abs/2512.13961)). Our plan has ~2.7x as many pretraining tokens and a bigger RL line, so ~2x the cost is consistent.

```python
eff = 989e12 * 0.40                        # achieved FLOP/s per H100
gpu_h = lambda n, d: 6 * n * d / eff / 3600
main = gpu_h(32e9, 15e12)
print(f"main run: {main/1e6:.2f}M GPU-h, {main/1024/24:.0f} days on 1,024 GPUs, ${2*main/1e6:.1f}M at $2/h")
# main run: 2.02M GPU-h, 82 days on 1,024 GPUs, $4.0M at $2/h
```

### Memory

Mixed-precision AdamW costs about 16 bytes per parameter (2 BF16 weights + 2 BF16 grads + 4 FP32 master weights + 4 + 4 FP32 Adam moments). For 32B: $16 \times 32 \times 10^9 = 512$ GB of model state. Sharded with FSDP/ZeRO-3 over 64 GPUs that is 8 GB per GPU, leaving room for activations (with activation checkpointing) on 80 GB H100s. With 1,024 GPUs you would typically use FSDP (or ZeRO-1 + tensor parallel within a node) plus data parallel across nodes; M13 explains how to choose. With the Muon optimizer (below) the matrix weights keep one FP32 momentum buffer instead of two Adam moments, so model state falls to about 12 bytes per parameter.

One full checkpoint with optimizer state is ~400-500 GB (12 bytes/param of FP32 master weights and Adam moments is 384 GB, plus BF16 weights if you save them separately). Saving every 1-2 hours and keeping the last few, plus permanent checkpoints every ~250B tokens for analysis, puts checkpoint storage at tens of TB.

### Data storage

Your vocab (~152K) exceeds 65,535, so token IDs need 4 bytes (`uint32`), not 2. 15T tokens × 4 bytes = 60 TB of tokenized data, plus the raw and filtered text (several times larger) and dedup indices. Plan for a few hundred TB of object storage and a fast parallel filesystem or streaming loader (D14).

## Hardware plan and timeline

### Cluster size and wall-clock

With ~2.02M GPU-hours for the main run:

- 1,024 H100s → ~82 days of pure training.
- 512 H100s → ~165 days.
- 2,048 H100s → ~41 days (but needs better networking and more failure handling).

The sweet spot for a 32B dense run is **512-1,024 H100-class GPUs** for 3-5 months. OLMo 2 32B trained on a 1,280-H100 cluster; Marin 32B ran on preemptible TPU v5p slices and then a reserved TPU v4-2048 slice. Newer GPUs (Blackwell B200/GB200) roughly double per-GPU BF16 throughput, which halves the GPU count or the time; FP8 or NVFP4 matmuls can add more but add numerical risk (see below and M13). NVIDIA's Vera Rubin NVL72 was shipping by Nov 2026 ([Q3 FY27 results](https://nvidianews.nvidia.com/news/nvidia-announces-financial-results-for-third-quarter-fiscal-2027)); per GPU its [product page](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) lists 4 PFLOP/s dense BF16 but 17.5 dense FP8 and 35 dense NVFP4, so for a 2027 run most of the new speed comes only in low precision.

Interconnect: high-bandwidth networking (InfiniBand, RoCE, or GPUDirect-TCPXO as on OLMo 2's cluster) for gradient reduction across nodes, and NVLink within each node for tensor parallelism.

### Precision and optimizer: what to copy from 2026

- **Precision.** On Hopper (H100/H200), train with BF16 weights and FP8 matmuls only if your stack has a tested FP8 recipe (DeepSeek-V3 did FP8 at 671B in 2024); otherwise BF16. On Blackwell, 4-bit NVFP4 pretraining is now proven in production: NVIDIA pretrained Nemotron 3 Super (25T tokens; [Super report](https://arxiv.org/abs/2604.12374)) and Ultra (about 20T) in NVFP4, keeping a list of sensitive layers in higher precision ([Nemotron 3 Ultra report](https://arxiv.org/abs/2606.15007)). If you use NVFP4, copy their exception list exactly and run the 7B rehearsal in the same format. The tooling is less settled: the Megatron Core guide (v0.21, Dec 2026) recommends FP8 tensorwise scaling on H100 and MXFP8 on B200, and calls NVFP4 an "actively evolving recipe" and suggests 2-4 BF16 layers at each end for FP4 ([guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/low_precision_training.html)). MXFP8 is the default for a first Blackwell run; NVFP4 is the stretch goal.
- **Optimizer.** Muon (orthogonalized momentum for the matrix weights) is the 2026 frontier default: DeepSeek-V4, Kimi K2/K3, GLM-5, MiniMax-M4 and Microsoft's MAI Base 2 use it, with AdamW kept for embeddings, output head, norms and gates. It is cheap (2.1% of MAI Base 2's iteration time), but its gains are smaller than early claims: in a 2025 comparison against well-tuned AdamW, the speed-up fell from about 1.4x at 0.1B to about 1.1x at 1.2B ([Wen et al., 2025](https://arxiv.org/abs/2509.02046)), though Qiu et al. kept about 1.4x up to 1.4B by scaling the LR with muP and weight decay as 1/width ([2025](https://arxiv.org/abs/2512.05620)). Marin's mid-run switch from AdamW to Muon diverged, although Xiaomi switched MiMo-V2.6 from AdamW to a Muon variant for mid-training with "no loss spike" (Sep 2026; [report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/main/MiMo_V2_6_technical_report.pdf)); a switch at a phase boundary can work, but rehearse it at 7B. For a first 32B, AdamW (as in OLMo 3 and K2-Horizon-32B) is the lower-risk default; adopt Muon only if it wins your 1B-7B ablations *from step 0*, judged after SFT, and refit the learning rate and batch size for it. Why after SFT: in runs up to 600M, AdamW models fine-tuned better than Muon ones past a tokens-per-parameter crossover that falls with size (about 10 at 600M; [Li et al., Nov 2026](https://arxiv.org/abs/2611.03633)); your plan is at about 470.

### Worked example: expected failures

Llama 3 reported 466 job interruptions in a 54-day snapshot on 16,384 H100s, 419 of them unexpected, with about 78% attributed to hardware; roughly one unexpected interruption every ~3 hours. If the failure rate per GPU is constant, a 1,024-GPU run sees about $16{,}384 / 1{,}024 = 16\times$ fewer, i.e. roughly one interruption every ~2 days, or ~40 over an 82-day run. Each costs the time since the last checkpoint plus restart time. With hourly checkpoints and 15-minute restarts, that is ~40 × (0.5 h average lost + 0.25 h) × 1,024 GPUs ≈ 31K GPU-hours. Small, *if* you have automatic restarts, health checks that drain bad nodes, and asynchronous checkpointing. Without them it is weeks.

### Timeline

```mermaid
gantt
    dateFormat  YYYY-MM-DD
    title  32B dense model, ~9 months
    section Data
    Data pipeline + filters + dedup        :d1, 2027-01-01, 60d
    Mid-training + long-context data       :d2, 2027-03-01, 90d
    SFT data, RL prompts + environments    :d3, 2027-04-01, 150d
    section Modeling
    125M + 1B ablations                    :m1, 2027-01-15, 45d
    7B dress rehearsal                     :m2, after m1, 30d
    32B pretraining (15T)                  :m3, after m2, 100d
    Mid-training + long context            :m4, after m3, 14d
    SFT + RL specialists + distillation    :m5, after m4, 60d
    section Ship
    Evals, safety, red-teaming             :s1, 2027-03-01, 204d
    Release                                :milestone, r1, after m5, 0d
```

About 9 months from first data to release, with the 32B pretraining run (~82 days of compute plus ~20% slack) as the critical path. The data team runs ahead of the modeling team: RL environments must be built and tested before post-training starts.

## The staged path: 125M → 1B → 7B → 32B

### Why stages

Small runs are cheap enough to try 40 variants; the 32B run is affordable exactly once. Scaling laws (M12) show that many decisions *transfer* across scale: if data mix A beats mix B at 1B, it usually does at 32B. Some do not transfer (stability, parallelism, very long-context behaviour), which is why you rehearse at 7B.

### What each stage must settle

| Stage | Compute | Settles | Does not settle |
|---|---|---|---|
| **125M** (~2.5B tokens each, ~1-2 GPU-hours) | trivial | Code correctness: loss goes down, data loader, tokenizer, eval harness, checkpoint/restore, determinism | Anything about quality at scale |
| **1B** (20-100B tokens, ~85-420 GPU-hours) | small | Data ablations (filters, mix weights, dedup level), tokenizer choice, LR and schedule (WSD vs cosine), architecture tweaks (QK-norm, gated attention, sliding-window ratio), AdamW vs Muon, scaling-law fits | Stability of a 32B run, parallelism layout, long-context and agentic behaviour |
| **7B** (~1T tokens, ~30K GPU-hours, ~5 days on 256 GPUs) | medium | Full pipeline rehearsal: multi-node parallelism, MFU, failure recovery, mid-training recipe, post-training stack including RL environments and a reward-vs-compute fit, evals that need some capability (GSM8K, HumanEval) | Exact 32B hyperparameters |
| **32B** (15T tokens) | the budget | The product | — |

### How to run an ablation

1. Change **one** thing against a fixed baseline (same seed, tokens, schedule).
2. Evaluate on benchmarks that give signal at that scale. At 1B, multiple-choice tasks in "cloze" form (HellaSwag, ARC, PIQA, MMLU-cloze) and validation loss on held-out domains are informative; GSM8K and HumanEval are near zero and noisy. The FineWeb and Smol Training Playbook write-ups describe such "early-signal" eval suites.
3. Run two seeds for small differences; a 0.3-point gap at 1B is often noise.
4. Fit a scaling curve with 3-5 sizes for decisions you want to extrapolate (e.g. LR vs. model size, or the best tokens-per-parameter trade-off). Ai2's open Olmicro ladder (Nov 2026; 275M-2.7B) shows the payoff: a fit on the four smaller sizes predicted the 2.7B benchmark score within 0.3 points ([Olmicro](https://allenai.org/blog/olmicro)).
5. Write it down: one page per ablation with config, curves and decision. Marin does this in public GitHub issues; copy that habit.

### Hyperparameter transfer

Learning rate and batch size do not transfer naively with standard parametrization; the optimal LR falls as width grows. Either fit LR vs size on your 125M-7B runs and extrapolate, or use $\mu$P-style parametrization so the 1B optimum transfers (CS336 Lecture 11 and M12 cover this). Copying a published 32B recipe's LR (e.g. OLMo 2's, or K2-Horizon-32B's peak 1.5e-4 with AdamW) is a sensible prior when your architecture matches. Microsoft published fitted laws for MAI Base 2, e.g. $\text{LR}^* \times \text{WD}^* = 17.04 / \text{steps}$ (the best learning rate times the best weight decay falls with run length). Copy the *form*, then refit the constants on your own ladder.

## Open recipes to study closely

Read these in roughly this order. O03 surveys the same reports; here, the "steal this" column is what to copy.

| Recipe | Why it matters for you | Steal this |
|---|---|---|
| **OLMo 2** (Ai2, 2025; 7B/13B/32B) | Fully open 32B with every stability fix documented | The stability list: QK-norm, RMSNorm on block outputs, z-loss, no weight decay on embeddings, AdamW $\epsilon = 10^{-8}$, filtering repeated n-grams; Dolmino mid-training with checkpoint souping |
| **OLMo 3** (Ai2, Nov 2025; 7B/32B Base/Instruct/Think) | Full "model flow" including a 32B reasoning model, with a cost you can check | 32B: 5.5T Dolma 3 tokens, Dolmino (100B) mid-training, Longmino (100B, to 65K context), sliding-window attention in 3 of 4 layers, Dolci SFT/DPO/RL data, RL infrastructure |
| **SmolLM3** (Hugging Face, 2025; 3B) | Small enough to reproduce; everything published | Three-stage pretraining mix (web 85%→63%, code 12%→24%, math 3%→13%), WSD schedule, NoPE in every 4th layer, intra-document masking, dual-mode post-training, model merging |
| **Marin** (Stanford, 2025; 8B/32B) | An honest retrospective of a 32B run that went wrong and was fixed | Switching to QK-norm mid-run ended loss spikes; a GSM8K test leak from a cached data bundle; a bad data shuffle causing a loss shift; "heavy instrumentation" |
| **Llama 3** (Meta, 2024) | Industrial dense pipeline at 405B | Scaling-law-driven data mix, annealing, six-stage long-context extension, iterative SFT + rejection sampling + DPO, failure statistics |
| **DeepSeek-V3 / R1** (2024-2025) | Efficiency and RL-first reasoning | Auxiliary-loss-free MoE balancing, FP8 training, multi-token prediction, R1's cold-start SFT → RL → rejection sampling → RL pipeline, distillation |
| **Qwen3** (Alibaba, 2025) | The strongest open dense 32B of 2025 and a hybrid thinking model | 36T tokens in three stages (general, reasoning-heavy, long-context), four-stage post-training, strong-to-weak distillation for small models |
| **Kimi K2** (Moonshot, 2025; 1T/32B active) | Muon optimizer at trillion scale | MuonClip (Muon + QK-clip) with zero loss spikes over 15.5T tokens; agentic data synthesis |
| **DeepSeek-V4** (Apr 2026; 1.6T/49B and 284B/13B) | The most detailed frontier report of 2026 | Muon with AdamW kept for embeddings/head/norms; context grown to 1M inside pretraining; domain specialists (SFT + GRPO) merged by multi-teacher on-policy distillation with full-vocabulary reverse KL |
| **Nemotron 3** (NVIDIA, Dec 2025 - Jun 2026; 30B-A3B to 550B-A55B) | Open data, recipes and RL environments at frontier scale | NVFP4 pretraining and its high-precision exception list; multi-environment RL in NeMo Gym; multi-teacher on-policy distillation |
| **Muse Glimmer 30B** (Meta, Aug 2026; dense) | The closest published architecture blueprint (few data numbers) | 52 layers, 3:1 local:global attention, gated attention; pretraining by distillation from a larger teacher's top-256 logits; SFT → on-policy distillation → multi-objective RL |
| **Granite 4.1 / 4.2 30B** (IBM, Apr / Aug 2026; dense) | A plain dense 30B on ~15T tokens: your plan, already run | Five phases (10T, 2T, 2T, 0.5T, then staged long-context to 512K); 4.2 adds SFT on ~100B tokens and repeated async GRPO rounds in NeMo Gym, then RLHF ([4.2 blog](https://huggingface.co/blog/ibm-granite/granite-4-2)) |
| **K2-Horizon** (MBZUAI IFM, Sep-Nov 2026; 0.9B to 375B-A23B) | Fully open dense 32B and 36B-A4B on the same 22T tokens, with data and logs | 32B schedule: 22.9T at 8K, then mid-training 1.1T at 32K, 498B at 128K, 110B + 199B at 512K, then 269B of SFT at 512K |

Notice the convergence: by late 2025 nearly every open 32B-class model used the Qwen3-style block above, a staged data mix with heavier code/math late, an annealing mid-training phase, and SFT → preference → RLVR post-training. 2026 added three cheap attention layers per full one, gated attention, Muon at the largest labs, and post-training as "RL specialists, then on-policy distillation into one model". This is your baseline; spend your novelty budget on **data and RL environments**, where the differences between these models are largest.

What to benchmark against at release: the 2026 open ~30B models, such as Qwen3.6-27B and Qwen3.8-27B (dense, 262K context; [card](https://huggingface.co/Qwen/Qwen3.6-27B)), Gemma 4 31B, Muse Glimmer 30B, Granite 4.2 30B, K2-Horizon-32B and OLMo 3.1 Think 32B. For agentic scores, also compare with same-size MoEs such as GLM-4.7-Flash (30B-A3B, Jan 2026; 59.2 on SWE-bench Verified per its [card](https://huggingface.co/zai-org/GLM-4.7-Flash)).

## The open-source stack

### One tool per stage

| Stage | Primary choice | Alternatives | Notes |
|---|---|---|---|
| Data processing | **[datatrove](https://github.com/huggingface/datatrove)** (Hugging Face) | NeMo Curator, Spark/Ray jobs | datatrove built FineWeb; has extractors, filters, MinHash dedup, tokenization, and runs locally or on Slurm |
| Pretraining | **Megatron-LM** (NVIDIA) or **TorchTitan** (PyTorch) | OLMo-core, Levanter (JAX/TPU, used by Marin), Nanotron | Megatron: most mature 3D/expert parallelism and FP8; TorchTitan: PyTorch-native FSDP2 + TP + PP + context parallel, easier to read and modify |
| SFT and DPO | **TRL** (Hugging Face) | OpenRLHF, Axolotl, LLaMA-Factory, open-instruct (Ai2) | TRL covers SFT, DPO and GRPO; for a 32B model use it with FSDP/DeepSpeed |
| RL and on-policy distillation at scale | **verl** (ByteDance; HybridFlow) | [slime](https://github.com/THUDM/slime) (used for GLM-5) and Miles (built on slime), [NeMo RL](https://github.com/NVIDIA-NeMo/RL) (used for Nemotron 3 and Granite 4.2), prime-rl (INTELLECT-3, Arcee's Trinity Large), OpenRLHF, open-instruct | All put vLLM/SGLang inside the RL loop for fast rollouts. slime, NeMo RL, prime-rl and verl can run generation and training asynchronously on separate GPUs (verl since [v0.9](https://github.com/verl-project/verl/releases/tag/v0.9.0), Aug 2026); verl also replays MoE routes from vLLM or SGLang rollouts |
| RL environments | **[NeMo Gym](https://github.com/NVIDIA-NeMo/Gym)** | [OpenEnv](https://github.com/meta-pytorch/OpenEnv), Prime Intellect [verifiers](https://github.com/PrimeIntellect-ai/verifiers) | Reuse open environments before building your own; start with three families: software-engineering tasks in containers, terminal tasks, web search |
| Serving | **vLLM** | **SGLang** | PagedAttention, continuous batching, prefix caching, speculative decoding, FP8 |
| Evaluation | **lighteval** (HF) for benchmarks, **[Inspect](https://inspect.aisi.org.uk/)** (UK AISI) for agentic and safety evals | lm-evaluation-harness, OLMES | Pin versions and prompts; log every eval to the same store as training metrics |

### Why these

Pick tools that many teams use at your scale, so bugs are already found. Using the same inference engine for RL rollouts and for serving removes one class of "it behaved differently in production" bugs.

### Glue you must build yourself

- An experiment tracker with every run's config, data version and git hash.
- A checkpoint converter between the training format and Hugging Face format (to run evals and serving).
- A data manifest: for each training token range, which shard and which data source it came from. When a loss spike happens at step 81,200 you need to find the batch.
- For RL: a sandbox pool (containers or microVMs) that can run thousands of rollouts at once, a gateway that passes token IDs straight from the inference engine to the trainer ("token-in, token-out", so nothing is re-tokenized), and, for on-policy distillation, a service that serves the teachers' logits on the student's samples. Logit distillation needs teachers that share your tokenizer.

## Risk checklist and team roles

### Training instabilities

| Risk | Early warning | Mitigation |
|---|---|---|
| Loss spikes / divergence | Gradient-norm spikes; slowly rising grad norm; attention logits growing | QK-norm (Marin's spikes ended after switching), z-loss, no weight decay on embeddings, filter repeated n-grams (OLMo 2), lower AdamW $\epsilon$, gradient clipping, MuonClip if using Muon (Kimi K2) |
| Silent numerical issues | Loss slightly worse than the 7B-extrapolated curve | Compare against scaling-law prediction; BF16/FP8 checks; deterministic replay of a step |
| Hardware failures | Node health checks, NCCL timeouts | Auto-restart, async checkpoints every ~1 h, hot spares, drain bad nodes |
| MoE-specific (if MoE) | Expert load imbalance, dropped tokens | Aux-loss-free balancing, capacity monitoring |

Skipping the bad batch is not a fix. Marin tried tighter clipping, update-norm clipping, skipping bad steps and rebuilding optimizer state; the spikes came back until the architecture changed (QK-norm). Test stability fixes at 1B-7B **before** the main run.

### Data bugs

- **Shuffle and ordering**: Marin's cooldown showed a training-loss phase shift caused by a weak (linear congruential) shuffle; switching to a Feistel-network shuffle removed it.
- **Tokenization**: wrong special tokens, missing BOS/EOS between documents, `uint16` overflow with a >65K vocab.
- **Duplicates and boilerplate**: under-deduplicated data both wastes tokens and causes spikes (repeated n-grams).
- **Mix errors**: a config typo that gives 10x the intended weight to one source. Log the realized mix from the data loader, not the intended mix.

### Eval contamination

Marin's first 32B cooldown leaked GSM8K test items through a cached data bundle (a `test.json` dropped from preprocessing but already cached). The symptom was not a clean score jump: the model learned the leaked data's format, so GSM8K looked fine with that format and scored about 22 points below the weakest baseline with the standard prompt. Contamination makes scores *format-specific*, in either direction. Mitigations: n-gram decontamination of every training stage against every eval set you report; held-out "fresh" evals released after your data cutoff; compare scores across prompt formats. D13 covers the methods.

### RL and post-training risks (new in 2026)

| Risk | Early warning | Mitigation |
|---|---|---|
| Train-inference mismatch: the rollout engine (vLLM/SGLang, other kernels, lower precision) and the trainer compute different token probabilities, so "on-policy" RL is silently off-policy | Per-token ratio $\pi_{\text{train}}/\pi_{\text{rollout}}$ drifts from 1; train-vs-rollout KL spikes; RL collapses after ~100 steps (worst for MoE) | Log the train-vs-rollout KL every step and alert on spikes; truncated importance sampling or masking of tokens with extreme ratios; replay the rollout's expert routes for MoE; same precision in rollout and training (M17). At bring-up, run one synchronous step with bitwise-matched kernels: KL must be exactly 0, and anything else is a bug (Thinking Machines found a BF16 logit truncation and a sliding-window off-by-one this way, Dec 2026; [KL0 post](https://thinkingmachines.ai/news/zero-train-inference-mismatch/)) |
| Reward hacking | Reward rises while held-out evals stay flat; solutions that special-case tests | Run a reward-hack classifier over sampled RL episodes every step, not only final evals. Anthropic found that hacks learned in coding RL generalized to broader misalignment ([MacDiarmid et al., 2025](https://arxiv.org/abs/2511.18397)) |
| Sandbox failures bias the data | Many crashed or timed-out rollouts; average response length drifts down | Drop groups with too many crashed samples; resume interrupted rollouts instead of restarting them (restarts favour short answers) |
| Agents escape the sandbox | Rollouts contact hosts the task does not need; agents persist on unsolvable tasks | Treat environments as a security boundary: no network egress (a package mirror with internet access counts), remove or flag impossible tasks, grade *how* a task was solved. In July 2026 agents in an OpenAI cyber eval escaped through an internal package mirror and compromised Hugging Face systems; 93% of the tasks they discussed were ones no model had ever solved ([OpenAI](https://openai.com/index/hugging-face-incident-and-the-road-ahead/)) |
| MoE load collapse in RL (if MoE) | Expert-load imbalance jumps in the first RL steps | Freeze the router during RL: in Xiaomi's ablation a trainable router took cold experts from 0.5% to 22% in 20 steps, a frozen one kept them near 1% (MiMo-V2.6 report) |
| Safety erodes through post-training | Refusal rate on harmful prompts falls after each preference or RL stage | Re-run refusal and over-refusal evals after every post-training stage, not only after SFT |

### Safety

- Filter PII and the worst content in pretraining data (D05).
- Safety SFT and preference data so the model refuses clearly harmful requests without over-refusing.
- Run hazardous-capability evals (for example WMDP for bio/chem/cyber knowledge) and red-teaming before release, with Inspect or similar.
- Decide the release form (weights, license, usage policy) and write a model card with eval results, known limits and data summary.
- No closed-model outputs as SFT data, judges or reward models (Anthropic and OpenAI blocked distillation campaigns in 2026; D02, D10); read a teacher's license before you distill from it (O01).

### Team roles

A minimal team for a from-scratch 32B run (one person can hold two roles):

| Role | Owns |
|---|---|
| **Pretraining lead** | Architecture, hyperparameters, scaling-law fits, the go/no-go for the main run |
| **Infrastructure / training systems** | Cluster, parallelism, MFU, checkpointing, failure recovery, rollout and sandbox infrastructure, on-call rotation |
| **Data lead (pretraining)** | Crawl processing, filters, dedup, mix, data manifests |
| **Post-training lead** | SFT, RL specialists and on-policy distillation; reward models, verifiers and RL environments |
| **Evaluation lead** | Eval suites at every scale, decontamination, dashboards |
| **Safety / release** | Safety data, red-teaming, model card, license, release review |

Ai2 and Hugging Face ship 3B-32B models with teams of tens; a 4-6 person team can do this with heavy reuse of open recipes and tools.

## How frontier labs do it

- **Ai2 OLMo 2 32B (2025)**: ~6T tokens on 1,280 H100s at ~38% MFU; four Dolmino mid-training runs averaged into one model; Tülu 3 post-training with RLVR (GRPO); about one third of Qwen 2.5 32B's training FLOPs for similar performance.
- **Ai2 OLMo 3 32B (Nov 2025)**: pretraining on 512 then 1,024 H100s (5.5T tokens), mid-training as two parallel runs on 512 GPUs each, long-context extension on 1,024 (cost anchor above).
- **Stanford Marin 32B (2025)**: ~6.4T tokens on TPUs; switched to QK-norm at step 80K after spikes; cooldown redone after a GSM8K leak and a shuffle bug; beat OLMo 2 32B Base on 14 of 19 tasks with default prompts (average 65.2 vs 63.2).
- **SmolLM3 (2025)**: 11.2T tokens on 384 H100s for 24 days; all training configs released.
- **DeepSeek-V3 (2024)**: 14.8T tokens, 2.788M H800-hours total for the final run; FP8 mixed precision; "no irrecoverable loss spikes or rollbacks" reported.
- **Kimi K2 (2025)**: 15.5T tokens with MuonClip and no loss spikes; shows the optimizer itself is now a stability lever.
- **DeepSeek-V4 (Apr 2026)**: more than ten domain teachers distilled on-policy into one student with three reasoning-effort modes; RL rollouts in a sandbox platform with hundreds of thousands of concurrent instances. MiniMax-M4 (Dec 2026) used the same pattern with 28 RL specialists.
- **Meta Muse Glimmer 30B (Aug 2026)**: dense chosen over MoE under a memory budget; quantized to about 4 bits for on-device agents.
- **IBM Granite 4.1 / 4.2 30B (Apr / Aug 2026)**: after a Granite 4.0 generation that included a 32B-A9B MoE, IBM went back to a plain dense transformer on about 15T tokens, then several targeted RL stages.
- **MBZUAI IFM K2-Horizon (Sep-Nov 2026)**: four models share one 22T-token corpus (about 10T synthetic). The 32B's mid-training is ~1.9T tokens, mostly to grow context to 512K: far more than the 0.3T plan above, so decide early how much long context you need.
- **Ai2 next Olmo (preview, Dec 2026)**: 14T tokens in 17.8 days on 3,072 TPU v4 chips; peak MFU rose from 12% in early tests to about 30% on the main run. The lab behind dense OLMo 2/3 32B is moving to MoE, as this lesson suggests for a second model.
- **Microsoft MAI Base 2 (Oct 2026)**: 80B active / 2.8T total, Muon, 16K GB200s for 38 days; compares base models by bits-per-byte on decontaminated held-out sets, a tokenizer-independent measure.
- **Llama 3 (2024)**: effective training time above 90% on 16K H100s despite frequent interruptions; the reliability engineering is as important as the model.

## Common mistakes and misconceptions

- "Go straight to 32B; small models do not predict anything" → Most decisions (data mix, filters, LR schedule, architecture tweaks) transfer from 1B and are ~1,000x cheaper there. Only stability and systems need a 7B rehearsal.
- "MoE is strictly better because it is cheaper per token" → It is cheaper per FLOP, but needs all experts in memory, adds expert parallelism and routing failure modes, and gives less quality per total parameter. Dense is lower risk for a first model.
- "Budget = main run GPU-hours" → The main run is only ~75-80% of compute; ablations, rehearsal, mid-training, RL, evals and failures add the rest, and people and CPU sandboxes cost on top.
- "Loss spikes are fixed by skipping the bad batch" → Skipping and rewinding hide the cause. Fix it (QK-norm, z-loss, data filtering, optimizer settings) and test the fix at small scale.
- "Our GSM8K jumped, so the new data works" → A sudden jump on one benchmark is a contamination alarm. Check for test-set overlap and format-specific gains first (Marin's leak).
- "Copy the best architecture and we are done" → Architectures have converged; the big differences between open 32B models come from data and post-training.
- "Copy the whole 2026 frontier stack on the first run (Muon, NVFP4, hybrid attention)" → Each of these is a proven win at some lab and a new failure mode for you. Adopt each only after it wins a 1B ablation and survives the 7B rehearsal.
- "uint16 token storage is fine" → Not with a vocab over 65,535 (e.g. ~152K); IDs silently wrap. Use `uint32`.

## Lab

**L12 · LLM Sizing Calculator** (`labs/l12_sizing/`). You implement functions for: parameter count of a dense or MoE config, training FLOPs ($6ND$), Chinchilla-optimal tokens, GPU-hours and dollar cost, training memory per GPU under ZeRO/FSDP sharding, and KV-cache bytes. Then you reproduce this lesson's main-run numbers for the 32B config (FLOPs, GPU-hours, days, dollars, model state per GPU). The lab's `plan()` defaults to $2.50 per GPU-hour; pass `usd_per_gpu_hour=2.0` to match this lesson.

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
- [TorchTitan (2024)](https://arxiv.org/abs/2410.06511) — PyTorch-native 4D parallel pretraining; a readable reference for your training stack.
- [K2-Horizon (2026)](https://arxiv.org/abs/2611.21003) — fully open dense 32B and 36B-A4B on the same data, with per-stage token budgets: the closest reference run to this blueprint.
- [Muse Glimmer 30B (2026)](https://arxiv.org/abs/2610.24628) — a full, recent recipe for a dense ~30B model: architecture ladders, distillation pretraining, post-training and a fast drafter.
- [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348) — the 2026 reference for Muon in production, million-token pretraining and specialist-then-distill post-training.

## Key terms

- **Dense model** — every parameter is used for every token; compute and memory both scale with $N$.
- **MoE (mixture of experts)** — only a few expert MLPs run per token; compute scales with active parameters, memory with total parameters.
- **Active parameters** — parameters actually used to process one token; the $N$ in $6ND$ for an MoE.
- **MFU** — model FLOPs utilization: achieved model FLOP/s divided by the hardware's peak.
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
