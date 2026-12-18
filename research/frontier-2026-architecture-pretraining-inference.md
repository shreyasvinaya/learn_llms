# Frontier digest, December 2026: architecture, pretraining, numerics, distributed training, long context, inference

Verified on 2026-12-18 against primary sources (arXiv, official reports, model cards, official repos and blogs). Every number below was read in the linked source. Where a source is secondary or missing, the item says so.

How to use this file: each item lists **what it is**, **key numbers**, **why it matters**, the **source**, and **Update lessons** with the concrete edit. The ranked list of edits is at the end.

Lesson IDs: M02 optimizers, M04 building blocks, M08 position/long context, M09 efficient attention, M10 architecture recipe, M11 MoE, M12 pretraining, M13 distributed, M14 mid-training, M18 inference, M19 speculative decoding, M20 emerging architectures, O02 capstone, O03 tech reports.

---

## 1. The big picture in one paragraph

By late 2026 the open frontier has converged on: (a) fine-grained MoE with 1 shared expert and aux-loss-free (bias) balancing; (b) **Muon** for matrix weights with AdamW kept for embeddings, head, norms and gates (DeepSeek-V4, Kimi K2/K3, GLM-5, Qwen3.8/Qwen4); (c) **widened residual streams** (DeepSeek mHC, Qwen Gated Residual, Kimi Attention Residuals); (d) **long-context attention that is either sparse (DSA-style indexer + top-k), compressed (CSA/HCA), or hybrid linear (Gated DeltaNet/KDA 3:1)**; (e) **FP8 training as default and FP4 now used in production** (NVFP4 pretraining at NVIDIA; FP4/MXFP4 QAT of expert weights at DeepSeek, Kimi, Zhipu); (f) **MTP heads reused as speculative drafters**, now joined by parallel/diffusion drafters (DFlash, DSpark). The counter-trend is important: aggressive KV compression and sliding windows cost **agentic** quality that perplexity does not show (MiniMax-M2, Mistral Large 4).

---

## 2. DeepSeek line

### 2.1 DeepSeek-V3 (Dec 2024) — baseline to compare against
- What: 671B-total / 37B-active MoE with MLA, aux-loss-free balancing, MTP.
- Numbers: 14.8T tokens; about 2.788M H800 GPU-hours for full training.
- Why: still the reference design most 2025-2026 open models copy (Kimi K2, GLM-5, Mistral Large 3/4 all borrow MLA/DSA/DeepSeekMoE pieces).
- Source: https://arxiv.org/abs/2412.19437
- Update lessons: O03 keep as the anchor row of the "DeepSeek line" table; M12 keep as the compute worked example (2.788M GPU-h).

### 2.2 DeepSeek-R1 (Jan 2025; Nature 2025)
- What: reasoning via large-scale RL without human-labeled reasoning traces; distillation into small models.
- Numbers: arXiv v1 22 Jan 2025, v2 4 Jan 2026; published in Nature vol. 645, pp. 633-638 (2025).
- Why: established RL-for-reasoning as a standard post-training stage; the Nature version is the citable peer-reviewed form.
- Source: https://arxiv.org/abs/2501.12948
- Update lessons: O03 cite the Nature reference alongside arXiv.

### 2.3 DeepSeek-V3.1 (Aug 2025)
- What: one model with thinking and non-thinking modes (switched by chat template); longer context extension.
- Numbers: 32K extension phase raised 10x to 630B tokens; 128K phase 209B tokens; trained with the **UE8M0 FP8 scale format** (power-of-two scales) for weights and activations.
- Why: shows how much token budget a serious long-context stage now gets, and that FP8 scale format is co-designed with hardware.
- Source: https://huggingface.co/deepseek-ai/DeepSeek-V3.1
- Update lessons: M14 add the 630B/209B token numbers to the long-context stage; M18 mention UE8M0 (E8M0) scales as the MX-style scale type.

### 2.4 DeepSeek-V3.2-Exp and V3.2 (Sep/Dec 2025): DeepSeek Sparse Attention (DSA)
- What: the only architecture change from V3.1-Terminus is DSA: a **lightning indexer** (few heads, ReLU-scored dot products, FP8-capable) scores all previous tokens; each query then attends to the **top-2048** tokens. Added by continued training, not from scratch.
- Numbers: indexer-only dense warm-up 1,000 steps x 16 x 128K = 2.1B tokens (LR 1e-3); sparse training 15,000 steps x 480 x 128K = 943.7B tokens (LR 7.3e-6). Core attention O(L^2) -> O(Lk). Post-training budget "exceeding 10% of the pre-training cost". Agentic synthesis: 1,827 synthesized general-agent environments; 24,667 code-agent, 50,275 search-agent, 4,417 general-agent, 5,908 code-interpreter tasks. V3.2-Speciale: gold-level IMO 2025 (35/42), IOI 2025 (492/600).
- Why: DSA became an industry pattern: GLM-5, Mistral Large 4 and Qwen (QSA) all adopted DSA-like indexers. Note the indexer still scans the whole prefix (O(L^2) but cheap), which later work attacks.
- Sources: https://arxiv.org/abs/2512.02556 ; kernels and code: https://github.com/deepseek-ai/DeepSeek-V3.2-Exp
- Update lessons: M09 add a full DSA subsection (indexer formula, top-k=2048, KL warm-up then sparse training, token budgets above); M08 add "convert a dense model to sparse attention by continued pretraining" as a long-context technique; O03 add V3.2 row with ">10% of pretraining compute on RL".

### 2.5 mHC: Manifold-Constrained Hyper-Connections (Dec 2025; ICML 2026)
- What: Hyper-Connections widen the residual stream into n parallel streams with learned mixing; mHC constrains the residual mixing matrix to be **doubly stochastic** (Sinkhorn-Knopp projection onto the Birkhoff polytope) so the identity-mapping property survives depth.
- Numbers: 6.7% extra training time at expansion n=4 with fused TileLang kernels (authors' in-house run). Used in DeepSeek-V4 with n=4 and 20 Sinkhorn iterations.
- Why: first widely adopted change to the residual connection since pre-norm. Three labs now ship widened residuals (DeepSeek mHC, Qwen Gated Residual, Kimi AttnRes).
- Source: https://arxiv.org/abs/2512.24880
- Update lessons: M04 add "beyond x + f(x): widened residual streams (HC, mHC)" to the residual-connection section with the doubly-stochastic constraint and n=4; M10 add a "residual stream" row to the recipe table.

### 2.6 Engram: Conditional Memory via Scalable Lookup (Jan 2026)
- What: hashed N-gram embedding tables injected at specific layers, a "second sparsity axis" (lookup memory) next to MoE (conditional compute).
- Numbers: U-shaped scaling law for splitting parameters between experts and Engram memory; an Engram-27B model (26.7B total parameters) beats an iso-parameter, iso-FLOPs MoE-27B baseline; a 100B-parameter table offloaded to host RAM costs under 3% overhead.
- Why: Qwen3.8-Flash-Next and Qwen4 shipped N-gram embeddings (51B and 20B parameters) prefetched from host memory. It is a cheap way to add parameters without FLOPs or HBM.
- Source: https://arxiv.org/abs/2601.07372 (code: https://github.com/deepseek-ai/Engram)
- Update lessons: M11 add "conditional memory (Engram / N-gram embeddings)" as a sibling of MoE with the U-shaped allocation law; M10 mention N-gram embedding tables in the 2026 recipe.

### 2.7 DeepSeek-V4 preview: Pro and Flash (arXiv 2606.19348; listing says v1 submitted 26 Apr 2026)
- What: two MoE models with 1M-token context. Three headline changes: **hybrid compressed attention (CSA + HCA)**, **mHC** residuals, **Muon** optimizer.
- Architecture numbers:

| | V4-Flash | V4-Pro |
|---|---|---|
| Total / active | 284B / 13B | 1.6T / 49B |
| Layers / hidden | 43 / 4096 | 61 / 7168 |
| Routed / shared / active experts | 256 / 1 / 6 | 384 / 1 / 6 |
| Expert intermediate dim | 2048 | 3072 |
| CSA compression m / top-k | 4 / 512 | 4 / 1024 |
| HCA compression m' | 128 | 128 |
| Query heads x head dim | 64 x 512 | 128 x 512 |
| Sliding window | 128 | 128 |
| mHC expansion / Sinkhorn iters | 4 / 20 | 4 / 20 |
| MTP depth | 1 | 1 |
| Pretraining tokens | 32T | 33T |
| Max batch | 75.5M tokens | 94.4M tokens |

- Attention: CSA compresses KV entries by 4x and then applies DSA-style sparse selection; HCA compresses by 128x and stays dense; layers interleave CSA and HCA. First layers: Flash uses pure sliding window, Pro uses HCA. The indexer runs in FP4. KV cache mixes BF16 (RoPE dims) and FP8 (other dims).
- Efficiency at 1M tokens vs V3.2: Pro 27% of single-token FLOPs and 10% of KV cache; Flash about 10% FLOPs and 7% KV. KV cache is about 2% of a BF16 GQA-8 (d_head 128) baseline.
- MoE: affinity changed from sigmoid to **sqrt(softplus)**; aux-loss-free bias balancing (bias update speed 0.001) plus a small sequence-wise loss (0.0001); the first 3 MoE layers use **hash routing**.
- Optimizer: Muon for most matrices (momentum 0.95, weight decay 0.1, update RMS rescaled to 0.18 so AdamW learning rates carry over; hybrid Newton-Schulz: 8 steps with (3.4445, -4.7750, 2.0315) then 2 steps with (2, -1.5, 0.5)); AdamW (beta 0.9/0.95, eps 1e-20, wd 0.1) for embeddings, head, RMSNorm weights, mHC biases and gates. No QK-Clip needed because queries and KV entries are RMS-normalized.
- Schedule: sequence length 4K -> 16K -> 64K -> 1M; Flash trains dense attention for the first 1T tokens and introduces sparse attention at 64K. Flash LR: 2,000-step warmup, hold 2.7e-4, cosine to 2.7e-5 (Pro: 2.0e-4 -> 2.0e-5). MTP loss weight 0.3, then 0.1 when LR decay starts.
- Stability: **anticipatory routing** (route with parameters from t - dt; about 20% wall-clock overhead, switched on only after a loss spike); **SwiGLU clamping** (linear part clamped to [-10, 10], gate capped at 10).
- Numerics: FP4 (MXFP4, 1x32 sub-blocks nested inside 128x128 FP8 E4M3 blocks) QAT for routed expert weights and the indexer QK path in post-training; indexer scores cast FP32 -> BF16 for 2x faster top-k at 99.7% KV recall.
- Post-training: per-domain experts trained with SFT + GRPO RL, merged into one model by **on-policy distillation** (student minimizes reverse KL to teachers).
- Infra: fused fine-grained-EP MoE mega-kernel (open-sourced as MegaMoE2 in DeepGEMM; 1.50-1.73x over non-fused baselines for general inference, up to 1.96x for RL rollouts), TileLang kernels, batch-invariant deterministic kernels, DeepGEMM replacing cuBLAS, hybrid ZeRO for Muon, two-stage context parallelism for compressed attention, on-disk KV cache.
- Why: the most detailed frontier report of 2026; it moves attention from "sparse" to "compressed + sparse", and makes Muon, widened residuals and FP4 experts the reference choices.
- Source: https://arxiv.org/abs/2606.19348
- Update lessons: M09 add a CSA/HCA section with the table and KV numbers; M11 add sqrt(softplus) gating, hash routing in early layers, anticipatory routing; M02 add the V4 Muon recipe (update-RMS 0.18, hybrid Newton-Schulz coefficients, which params stay on AdamW); M04 add SwiGLU clamping as a stability tool; M12 add V4 LR/batch/schedule numbers; M13 add hybrid ZeRO for Muon and context parallelism for compressed attention; M18 add mixed BF16/FP8 KV cache and FP4 experts; O03 replace the current V4 stub with this full row.

### 2.8 Papers released with or after V4
- **DSpark** (6 Jul 2026, DeepSeek authors incl. Wenfeng Liang): speculative decoding with a parallel drafter plus a light sequential module to stop "suffix decay", and per-request verification length chosen from estimated prefix-survival probability and engine throughput. In DeepSeek-V4 production serving it raised per-user generation speed by **60-85%** over the MTP-1 baseline at matched throughput. Source: https://arxiv.org/abs/2607.05147. Update lessons: M19 add as the 2026 production example of "beyond MTP-1"; M18 note batch-aware verification length.
- **DSec, DeepSeek Elastic Compute** (19 Sep 2026): sandbox platform for agentic RL: about 160 nodes per unit, about 3M sandboxes/day, more than 380,000 concurrent, more than 5,000 creations/s; decouples stateful rollouts from preemptible GPU training. Source: https://arxiv.org/abs/2609.22978. Update lessons: M13 add one paragraph "RL rollout infrastructure is now a distributed-systems problem of its own"; O02 budget CPU/sandbox capacity, not only GPUs.
- **DeepSeek-V4.1-Flash** (17 Sep 2026): multimodal MoE, 552B backbone, 1M context, **Causal Encoder-Decoder (CED)** that activates 16B params in decode but only 8B in prefill; **CSA2** with cross-layer KV reuse plus **FP4 KV cache** cuts the always-in-HBM KV footprint to **890 bytes/token** (about 1/4 of V4-Flash); "SWA Bounded Replay" cuts the persistent (SSD/host) KV to about 1/8 of V4-Flash; 45T multimodal pretraining tokens. Source: https://arxiv.org/abs/2609.19969. Latest checkpoint: DeepSeek-V4.1-Flash-1214 (adds parallel tool calling): https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214. Update lessons: M18 use 890 B/token as the 2026 "state of the art KV cost" worked example against GQA and MLA; M09 mention cross-layer KV reuse.
- **Not confirmed:** DeepSeek-V4.1-Pro, V4.2 and "V5" have no primary source as of 2026-12-18 (only third-party speculation). Do not describe them in lessons.
- Third-party follow-ups worth one line: Multi-layer Indexer (Nov 2026; reuse the previous indexer layer's top-k so each indexer runs concurrently with attention; no retraining; combined with IndexCache it decodes up to 14.5% faster than IndexCache alone on V3.2 and reaches 1.32x the unmodified model's decode throughput at 128K): https://arxiv.org/abs/2611.03768. Update lessons: M09 one line under DSA "indexer cost and cross-layer index reuse".

---

## 3. Qwen line

### 3.1 Qwen3 (May 2025)
- What: dense and MoE family 0.6B-235B, unified thinking / non-thinking modes with thinking budget, 119 languages, Apache 2.0.
- Source: https://arxiv.org/abs/2505.09388
- Update lessons: none new (already in M10/M12); keep as the dense-32B reference.

### 3.2 Gated attention (May 2025; NeurIPS 2025 Best Paper)
- What: head-specific sigmoid gate on the SDPA output, o' = o * sigmoid(x W_g).
- Numbers: 30 variants of 15B MoE and 1.7B dense models on 3.5T tokens; removes the attention sink; used in Qwen3-Next and later. Named one of four NeurIPS 2025 best papers.
- Sources: https://arxiv.org/abs/2505.06708 ; https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/
- Update lessons: M09/M10 add "NeurIPS 2025 best paper" and make the gate a default recommendation for a new 32B design; M04 mention it next to GLU gates. (Also used in Meta's Muse Glimmer 30B, see 7.2.)

### 3.3 Qwen3-Next-80B-A3B (Sep 2025)
- What: 3:1 Gated DeltaNet : gated attention hybrid, ultra-sparse MoE, MTP.
- Numbers: 80B total, about 3B active; 512 experts, 10 routed + 1 shared; 262,144 native context, extensible to 1,010,000.
- Source: https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct
- Update lessons: M09 already covers; confirm numbers.

### 3.4 Qwen3.5 (Feb 2026) and Qwen3.6 (Apr 2026)
- What: the Qwen3-Next layout became the main line, now natively multimodal (early fusion).
- Numbers (Qwen3.5-397B-A17B card): 60 layers, hidden 4096, layout 15 x (3 x (Gated DeltaNet -> MoE) -> 1 x (Gated Attention -> MoE)); GDN 64 V heads / 16 QK heads, d=128; gated attention 32 Q / 2 KV heads, d=256, RoPE on 64 dims (partial RoPE); 512 experts, 10 routed + 1 shared, expert dim 1024; vocab 248,320; 262K native, 1.01M extensible. Qwen3.6-35B-A3B: 40 layers, hidden 2048, 10 x (3 GDN + 1 gated attention), 256 experts, 8 routed + 1 shared.
- Missing: I found **no standalone Qwen3.5 text-model technical report**; specs come from model cards. The Qwen3.5-Omni report (https://arxiv.org/abs/2604.15804) confirms the Hybrid-Attention MoE with GDN.
- Sources: https://huggingface.co/Qwen/Qwen3.5-397B-A17B ; https://huggingface.co/Qwen/Qwen3.6-35B-A3B
- Update lessons: M09/M10 cite the model cards for the 3.5 layout numbers (partial RoPE 64 of 256 dims; 2 KV heads); O03 add Qwen3.5/3.6 rows and say "no text-only tech report".

### 3.5 Qwen3.8-Flash-Next design report and Qwen4 (Aug-Dec 2026)
- What: "On the Design of Qwen3.8-Next Architecture" (Qwen Team, dated 2026-08-26, PDF in the Qwen4 repo). Qwen3.8-Flash-Next: 125B total, 6B active, plus 51B of N-gram embedding tables held in host memory. Four components: (1) GDN + full attention 3:1, with the full-attention layers replaced at continued-pretraining time by **Qwen Sparse Attention (QSA)** (micro-block scoring with a compressed lightweight indexer, indexer cost O(n^2/r)); (2) **Gated Residual (GR)**: residual stream widened to 4 branches, read through an elementwise gate; (3) a single **N-gram embedding layer** at layer 2; (4) **Muon** (8 Newton-Schulz steps).
- Numbers: leads the 397B-A17B predecessor on 8 of 14 base benchmarks and trails by at most 2.6 points elsewhere, at 1/3 active params, 1/3 tokens, about 1/9 training FLOPs. QSA at 1M context: 7.6x faster prefill and 4.9x faster decode than dense attention (kernel level). FlashQLA: 2-3x forward, about 2x backward over a Triton baseline. **Batch-size warmup is unnecessary** with the new recipe: ramping 6.3M -> 25.2M tokens ended no better and cost 18.8% more optimizer steps (10.8B-A0.89B MoE, 4T tokens). Stable at 4x the optimal LR in stress tests (the previous structure spiked); the full run had no loss spike without QK-clip or SwiGLU-clip. NoPE in the full-attention layers looked equal in pretraining but caused more endless generation after post-training, so they kept RoPE. Loss and benchmarks disagree: bigger N-gram vocab lowers loss monotonically, accuracy saturates.
- Qwen4-35B-A3B (HF, Dec 2026): 35B total, 3B active, plus 20B N-gram embedding and 2B MTP; 40 layers, hidden 2048; 10 x (3 GDN + 1 QSA); QSA indexer MQA with 4 query heads, budget 512 blocks or 2048 tokens; 256 experts, 8 routed + 1 shared; N-gram vocab 10M (bigrams/trigrams at layer 2); gated residual 4 branches, rank 256; **1,048,576 native context**; Apache 2.0. The Qwen4 README says Qwen4 shares architecture and training techniques with Qwen4-Max; no Qwen4-Max numbers are published.
- Sources: https://github.com/QwenLM/Qwen4 (report: https://github.com/QwenLM/Qwen4/blob/main/tech_report.pdf) ; https://huggingface.co/Qwen/Qwen4-35B-A3B
- Update lessons: M09 add QSA as the Qwen version of DSA; M04 add GR next to mHC; M11 add N-gram embeddings; M12 add the batch-size-warmup result (contrast with Mistral Large 4, which ramps); M08 add the NoPE-vs-RoPE post-training finding; M02 add "Muon shifts optimal LR and batch size up, refit your scaling law"; O03 add the Qwen4 row; O02 note Qwen4-35B-A3B is a direct open reference at the learner's size.

---

## 4. Moonshot (Kimi) line

### 4.1 Kimi K2 (Jul 2025) and K2 Thinking (Nov 2025)
- What: 1T total / 32B active MoE trained with **MuonClip** (Muon + QK-clip).
- Numbers: 15.5T tokens "with zero loss spike". K2 Thinking: INT4 weight-only **QAT** on MoE weights during post-training, about 2x generation speed, all benchmarks reported at INT4; 200-300 sequential tool calls; 256K context.
- Sources: https://arxiv.org/abs/2507.20534 ; https://www.kimi.com/blog/kimi-k2-thinking.html
- Update lessons: M18 add "QAT for INT4 MoE weights is now standard for reasoning models (K2 Thinking, GLM-5 INT4 QAT, V4 FP4 QAT)".

### 4.2 Kimi Linear (Oct 2025)
- What: Kimi Delta Attention (KDA, Gated DeltaNet with finer-grained gating) interleaved 3:1 with MLA; MLA layers use NoPE.
- Numbers: 48B total / 3B active; up to 75% less KV cache and up to 6x decode throughput at 1M context; beats full MLA under the same recipe (authors' claim).
- Source: https://arxiv.org/abs/2510.26692
- Update lessons: M09 already covered; M08 note "NoPE in global layers, position carried by the linear layers".

### 4.3 Kimi K2.5 (Jan 2026; report Feb 2026)
- What: K2 base continued as a native multimodal agent model (MoonViT-3D encoder).
- Source: https://arxiv.org/abs/2602.02276
- Update lessons: O03 one line.

### 4.4 Attention Residuals (Mar 2026)
- What: replace the fixed sum of residuals with softmax attention over earlier layers' outputs (a learned pseudo-query per layer); **Block AttnRes** attends over block summaries to cut memory from O(Ld) to O(Nd).
- Numbers: tested in Kimi Linear 48B-A3B on 1.4T tokens; more uniform output magnitudes and gradients across depth; gains on all evaluated tasks.
- Source: https://arxiv.org/abs/2603.15031
- Update lessons: M04 add as the third widened/learned residual design.

### 4.5 Kimi K3 (27 Jul 2026)
- What: 2.8T total / 104B active hybrid MoE, KDA + Gated MLA (3:1) with Attention Residuals.
- Numbers: 93 layers (69 KDA + 24 MLA), hidden 7,168; 896 routed experts, 16 active, 2 shared; latent MoE width 3584; MLA layers NoPE; **Per-Head Muon** (Newton-Schulz per head block of Q/K/V) plus K2's weight clipping; MXFP4 expert weights + MXFP8 activations via QAT from SFT on; most stored activations kept in block-wise FP8 (with offload) to save memory in pretraining; context 8K -> 64K in pretraining, 256K -> 1M in cooldown; one MTP layer fine-tuned into an EAGLE-3-style drafter unrolled 7 steps; stability: RMSNorm before routed up-projection, SiTU-GLU, lower-bounded decay in KDA. Parallelism: PP with virtual stages + EP + ZeRO-1 DP + pipeline ZeRO-2 + CP. Post-training: 9 RL experts (3 domains x 3 effort levels) merged by multi-teacher on-policy distillation.
- Missing: pretraining token count is not stated in the parts I read.
- Source: https://arxiv.org/abs/2607.24653
- Update lessons: M09 replace "reported by vLLM's launch post" with the K3 report itself; M02 add per-head Muon; M13 add the K3 parallelism stack; M19 add "MTP layer fine-tuned into EAGLE-3-style drafter"; O03 add the K3 row.

---

## 5. Zhipu (GLM) and MiniMax

### 5.1 GLM-4.5 (Jul 2025)
- Numbers: 355B total / 32B active (Air: 106B); about 23T tokens; hybrid thinking.
- Source: https://arxiv.org/abs/2508.06471
- Update lessons: O03 one row.

### 5.2 GLM-5 (Feb 2026)
- What: 744B total / 40B active, 80 layers (fewer layers to cut EP communication), 256 experts, MLA (head dim 256, "Muon Split"), DSA added by continued pretraining, 3 MTP layers with shared parameters, Muon optimizer, async RL infra "slime".
- Numbers: 28.5T tokens total; mid-training 32K (1T tokens) -> 128K (500B) -> 200K (50B); DSA warm-up 1,000 steps then 20B tokens sparse adaptation; INT4 QAT in SFT; FP8 rollouts.
- Source: https://arxiv.org/abs/2602.15763
- Update lessons: M09 "DSA adopted outside DeepSeek"; M14 add the GLM-5 context-extension token schedule; M02 Muon at 744B; O03 add a GLM-5 row.

### 5.3 MiniMax-M1 (Jun 2025)
- Numbers: 456B total / 45.9B active, lightning-attention hybrid, 1M context, CISPO RL; full RL on 512 H800 for about 3 weeks, $534,700.
- Source: https://arxiv.org/abs/2506.13585
- Update lessons: O03 keep.

### 5.4 MiniMax-M2 series report (May 2026): why it went back to full attention
- What: 229.9B total / 9.8B active, 62 layers, hidden 3,072, **full GQA attention in every layer** (48 Q / 8 KV heads), 256 experts top-8 with sigmoid gating + bias.
- Numbers: hybrid SWA matched full attention on short benchmarks (MMLU 85.6 vs 85.5) but lost on long context: RULER-128K CWE **72.0 vs 90.0**, MQ 93.0 vs 99.0; MTOB e-k ChrF 27.2 vs 44.8. After SFT, full attention led on SWE-verified (54.7 vs 50.2), tau2-telecom (32.5 vs 21.0). Pretraining 29.2T tokens (19.9T constant + 9.3T decay); context 8K -> 32K -> 192K.
- Why: the clearest published evidence that "efficient attention" ablations at short context mislead.
- Source: https://arxiv.org/abs/2605.26494
- Update lessons: M09 add this table to "when a hybrid is worth it"; M08 add "evaluate long-context changes at 128K and on agentic tasks, not on MMLU".

### 5.5 MiniMax Sparse Attention 2 (Dec 2026)
- What: sparse attention designed for GPU arithmetic intensity: shared-KV MQA main branch with large heads, block-max indexer with learned softmax-pooled keys, **2-layer lookahead** indexer (index from earlier hidden states, so KV can be fully offloaded during decode); MagiSparse context parallelism.
- Numbers: deployed in every attention layer of MiniMax-M4; 4x smaller per-token per-layer KV than MiniMax-M3; in FP8, 4.48x (prefill) and 8.00x (decode) the sparse-attention TFLOP/s of MSA v1.
- Note: M3 and M4 have no standalone report that I found; this paper is the primary source for them.
- Source: https://arxiv.org/abs/2612.07395
- Update lessons: M09 add a line on "sparse attention must raise arithmetic intensity to give real speedups"; M18 add KV offload enabled by lookahead indexing.

---

## 6. Western open models

### 6.1 gpt-oss (Aug 2025)
- Numbers: 120b: 117B total / 5.1B active, 36 layers, 128 experts top-4; 20b: 21B / 3.6B, 24 layers, 32 experts top-4; 128K context; GQA group size 8; alternating dense and **banded (128-token) sliding-window** layers; per-head **learned softmax-denominator bias (attention sink)**; MXFP4 MoE weights (120b fits 80 GB).
- Sources: https://arxiv.org/abs/2508.10925 ; https://openai.com/index/introducing-gpt-oss/
- Update lessons: already widely covered; M09 confirm 128-token band and learned sink.

### 6.2 Llama 4 (Apr 2025)
- Numbers: Scout 109B/17B, 16 experts, 10M context (trained at 256K), **iRoPE** (NoPE layers interleaved with RoPE + inference-time attention temperature scaling); Maverick 400B/17B, 128 routed + 1 shared; Behemoth about 2T/288B, FP8 on 32K GPUs at 390 TFLOPs/GPU; more than 30T tokens; MetaP for per-layer LR/init.
- Source: https://ai.meta.com/blog/llama-4-multimodal-intelligence/
- Update lessons: M08 keep iRoPE; M13 keep 390 TFLOPs/GPU FP8 figure.

### 6.3 Gemma 3 (Mar 2025) and Gemma 4 (Apr-Jul 2026)
- Gemma 3: 5:1 local:global, 1024-token window, 128K (1B: 32K), RoPE base 1M global / 10K local, QK-norm replaces soft-capping, 27B on 14T tokens, logit distillation (256 sampled logits). Source: https://arxiv.org/abs/2503.19786
- Gemma 4: E2B, E4B (Per-Layer Embeddings), encoder-free 12B, 31B dense (60 layers), 26B-A4B MoE (25.2B / 3.8B active, 128 experts top-8 + 1 shared); window 512 (small) or 1024; 256K context for 12B/26B/31B; global layers use **unified K and V** and **proportional RoPE (p-RoPE)**; last layer always global; vocab 262K. Sources: https://gemma.ai/models/gemma-4/model-card/ ; https://arxiv.org/abs/2607.02770
- Update lessons: M10 add Gemma 4 31B dense and 26B-A4B as size-matched references; M09 add "unified KV" (K=V sharing in global layers) as a KV saving; M08 add p-RoPE.

### 6.4 Olmo 3 (Nov 2025; report Dec 2025), Olmo 3.1, Olmo Hybrid (Apr 2026)
- Olmo 3: 7B and 32B dense, fully open; SWA (window 4096) on 3 of 4 layers, last layer full; Dolma 3 Mix about 5.9T tokens (the 32B run stopped at 5.5T); Dolmino mid-training 100B; Longmino long-context 50B (7B) / 100B (32B) tokens to 65K; peak LR 3e-4 (7B) / 6e-4 (32B), 2,000 warmup steps; about 56 days to Think 32B on 1,024 H100s, about $2.75M at $2/GPU-h. Olmo 3.1 Think 32B: same RL run continued 21 more days on 224 GPUs. Source: https://arxiv.org/abs/2512.13961
- Olmo Hybrid 7B: replaces Olmo 3's SWA layers with Gated DeltaNet (3:1); outperforms Olmo 3 7B and "scales significantly more efficiently". Source: https://arxiv.org/abs/2604.03444
- Next Olmo (72.6B MoE, 14T tokens, early 2027): only secondary coverage found; do not cite as fact.
- Update lessons: O02 use Olmo 3 32B's $2.75M / 56 days / 1,024 H100 as the most transparent cost anchor for a 32B; M14 add Dolmino/Longmino token counts; M09 add Olmo Hybrid as the cleanest controlled hybrid-vs-transformer comparison.

### 6.5 Mistral Large 3 (Dec 2025) and Mistral Large 4 (2026)
- Mistral Large 3: 675B total / 41B active (card also says 673B / 39B LM + 2.5B vision), granular MoE, 256K context, trained on 3,000 H200, Apache 2.0; FP8 and NVFP4 checkpoints, EAGLE draft model. Sources: https://mistral.ai/news/mistral-3 ; https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512
- Mistral Large 4 (tech report on HF): 1T total / 52B active, 128 routed experts top-4 + 1 shared, 1M context, pretrained on 3,840 GB200 (report; the card says about 3,800) for 45 days, about 4.15M GPU-hours, 36% MFU. Key lesson, "**agentic penalty on architecture**": the original design (MLA with 1-in-4 full attention, SWA window 512, cross-layer attention sharing, YOCO) cut KV cache 16x with negligible perplexity loss, but SFT checkpoints were poor on agentic tasks. They did **model surgery** mid-pretraining back to (almost) full attention (kept YOCO in the second half), added LeRoPE (learned RoPE frequencies) and SSMax (per-head query scaling), then converted to DSA (indexer warm-up 15.1B tokens by KL distillation, then 198B tokens joint training, one indexer shared across layer groups). Other numbers: MoE granularity 4 (8 would save about 4.3% FLOPs but cost about 5% speed); load-balancing loss computed per EP group; AdamW betas (0.975, 0.975); batch ramp 40M -> 80M -> 160M tokens (last 50% of tokens at final size); NVFP4 checkpoint 606 GB, served on 4x GB300. Source: https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B (report: https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/assets/technical_report.pdf)
- Update lessons: M09 add the "agentic penalty" box (16x KV cut looked free on perplexity, was not); M10 add "do not decide attention layout on perplexity alone"; M12 add per-EP-group balance loss and the batch ramp schedule (and contrast with Qwen's "no warmup"); M14 add model surgery (SWA->full, removing KV sharing by copying KV weights from the nearest KV-producing layer) as a mid-training technique; M02 add AdamW (0.975, 0.975).

### 6.6 NVIDIA Nemotron 3 (Dec 2025 - Jun 2026)
- Family: hybrid Mamba-2 + attention + MoE, up to 1M context; Super and Ultra use **LatentMoE**, **NVFP4 pretraining** and MTP. Source: https://arxiv.org/abs/2512.20856
- Super (Apr 2026): 120B / 12B active, 88 layers, 25T tokens in **NVFP4**; LatentMoE: experts run in a 1024-dim latent (hidden 4096), 512 experts top-22, cutting all-to-all traffic by d/l = 4x; BF16 kept for last 15% of layers, latent projections, MTP, QKV/attention projections, embeddings; Mamba output projection in MXFP8; 2D block scaling for weights, Hadamard transforms on wgrad inputs, stochastic rounding for gradients; an ablation that promoted all tensors to MXFP8 at 19T tokens (1T before annealing) and ran to 20.6T improved loss but not downstream accuracy, so the final model stayed NVFP4 for the whole run. 2 shared-weight MTP layers, mean acceptance length 3.45 at draft length 7. Long context: 34B tokens at 1M, then 17B alternating 1M/4K. Source: https://arxiv.org/abs/2604.12374
- Ultra (Jun 2026): 550B / 55B active, 20T text tokens, NVFP4 pretraining, MTP, 1M context, multi-teacher on-policy distillation. Source: https://arxiv.org/abs/2606.15007
- Update lessons: M18/M12 NVFP4 is now a production pretraining format (25T tokens), with the exact high-precision exceptions list; M11 add LatentMoE; M19 add Nemotron MTP acceptance numbers; M20/M09 hybrid Mamba-MoE at 550B.

### 6.7 SmolLM3 (Jul 2025)
- Numbers: 3B, about 11T tokens in 3 stages; GQA (4 groups); NoPE on every 4th layer; intra-document masking; no weight decay on embeddings; context 4K -> 32K -> 64K (50B tokens each), YaRN to 128K; APO; linear merge (0.9 APO soup + 0.1 mid-training) recovered long-context RULER.
- Source: https://huggingface.co/blog/smollm3
- Update lessons: O02 keep as the best fully documented small recipe for the 1B/3B ablation rungs; M14 add the merge trick.

---

## 7. Dense ~30B references (directly relevant to O02)

### 7.1 Qwen4-35B-A3B (see 3.5) and Gemma 4 31B (see 6.3)

### 7.2 Meta Muse Glimmer 30B (Aug 2026; report Oct 2026)
- What: Meta Superintelligence Labs' open (Apache 2.0) on-device agentic model, **dense** 29.6B.
- Numbers: 52 layers, hidden 6,656, 32 Q / 2 KV heads (GQA 16:1), head dim 128, SwiGLU 19,968; repeating [local, local, local, global] with **2,048-token window**; RoPE (theta 500,000) **only on local layers** (global layers NoPE); gated attention; vocab 202,048; 128K+ context. Pretraining by **logit distillation** from Muse Spark (top-256 logits; KL for 95% of training, then cross-entropy on the last 5%); checkpoint averaging; two mid-training phases (domain infusion; 32K -> 128K with agentic data); post-training SFT -> on-policy distillation -> multi-objective RL; post-training quantization to under 20 GB; **DFlash drafter** (5 layers, block 16, features from 5 target layers).
- Source: https://arxiv.org/abs/2610.24628
- Update lessons: O02 add as the closest published blueprint to the learner's target (dense 30B, full recipe); M10 add it to the side-by-side table; M12 add "distillation pretraining from a larger in-house teacher" (also Gemma); M19 DFlash in production.

---

## 8. Closed frontier models: what the cards disclose

- **Gemini 3 Pro** model card (Nov 2025): states a **sparse mixture-of-experts transformer**, trained on TPUs with JAX and Pathways. No sizes. Source: https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-3-Pro-Model-Card.pdf. Later cards (Gemini 3.7 Flash, Gemini 4 Argon/Neon/Hydrogen) are listed at https://deepmind.google/models/model-cards/ ; The Gemini 4 Argon card page (published 13 October 2026) says "a large scale sparse mixture-of-experts (MoE)", trained on TPUs; no sizes (https://deepmind.google/models/model-cards/gemini-4-argon/).
- **OpenAI GPT-5.5** system card (Apr 2026): safety and preparedness content; no architecture. Source: https://deploymentsafety.openai.com/gpt-5-5
- **Anthropic Claude** system cards (2026, e.g. Opus 4.6, Opus 5, Sonnet 5.5, Haiku 5.5): describe training-data mix and knowledge cutoffs, no architecture or parameter counts (search-level check). Example: https://www-cdn.anthropic.com/ceaf5c7ff2783855203fde8208ec311252dced5b/Claude%20Opus%205%20System%20Card.pdf
- Update lessons: O03 add a short "what closed cards tell you" box: architecture class at most (Gemini: sparse MoE), otherwise nothing; never infer sizes from rumors.

---

## 9. Optimizers (M02, M12)

- **Muon is Scalable** (Feb 2025): weight decay + per-parameter update-scale matching makes Muon work out of the box; about 2x compute efficiency vs AdamW in their scaling laws; Moonlight 16B-A3B on 5.7T tokens. https://arxiv.org/abs/2502.16982
- **Fantastic Pretraining Optimizers and Where to Find Them** (Sep 2025): 10 optimizers, 0.1B-1.2B, 1-8x Chinchilla; with well-tuned baselines the speedup of matrix optimizers (Muon, SOAP) falls from about 1.4x at 0.1B to about 1.1x at 1.2B. https://arxiv.org/abs/2509.02046
- **2026 adoption**: Muon for matrix weights in DeepSeek-V4, Kimi K2/K3 (per-head Muon), GLM-5 (Muon Split), Qwen3.8/Qwen4; AdamW stays on embeddings, output head, norms, routers, gates. Qwen reports that Muon + their architecture shifts the optimal LR and batch size upward and that fused matrices must be split before orthogonalization. Mistral Large 4 stayed on AdamW with betas (0.975, 0.975).
- Update lessons: M02 add a "Muon in production, 2026" subsection: parameter split, update-RMS matching (0.18 in V4), Newton-Schulz steps (8-10), per-head/split variants, QK-clip only when queries/keys are not normalized; and the honest caveat from Fantastic Optimizers (gains shrink with scale under careful tuning). M12 add "refit LR/batch scaling laws when you change the optimizer".

## 10. Numerics: FP8 and FP4 (M18, M12, M13)

- **NVFP4 pretraining** (NVIDIA, Sep 2025): 12B model on 10T tokens in NVFP4, loss and accuracy comparable to FP8, with random Hadamard transforms, 2D weight scaling, stochastic rounding, selective BF16 layers. https://arxiv.org/abs/2509.25149 . Production: Nemotron 3 Super (25T tokens) and Ultra pretrained in NVFP4 (6.6).
- **FP4 for experts via QAT** in post-training: DeepSeek-V4 (MXFP4 experts + FP4 indexer), Kimi K3 (MXFP4 experts, MXFP8 activations), Kimi K2 Thinking and GLM-5 (INT4), Mistral Large 4 (calibrated NVFP4 PTQ, 606 GB).
- **FP4 KV cache** in DeepSeek-V4.1-Flash (890 B/token).
- Update lessons: M18 add a "2026 precision map" table (weights / activations / KV / indexer per model); M12 add NVFP4 pretraining as an option on Blackwell with the exceptions list; O02 decide FP8 (Hopper) vs NVFP4 (Blackwell) in the hardware plan.

## 11. Distributed training and kernels (M13)

- **FlashAttention-4** (Mar 2026, MLSys 2026): Blackwell co-design in CuTe-DSL; up to 1.3x over cuDNN 9.13 and 2.7x over Triton on B200 BF16, up to 1,613 TFLOP/s (71% utilization). https://arxiv.org/abs/2603.05451
- DeepSeek-V4 infra (2.7), Kimi K3 parallelism stack (4.5), Mistral Large 4 (ZeRO-2, fine-grained recomputation, activation CPU offload, SM margin for overlapping streams), Qwen (Muon step in a CUDA graph; DP gradient buffer partitioned by orthogonalization cost).
- Update lessons: M13 add FA4 to the FlashAttention history; add "Muon changes your sharding: partition by Newton-Schulz cost, not parameter count" (Qwen, DeepSeek hybrid ZeRO); add context parallelism for compressed/sparse attention (V4, MSA2 MagiSparse).

## 12. Long context (M08, M14)

- Native 1M context is now common: DeepSeek-V4 (4K->16K->64K->1M), Qwen4 (1,048,576 native), Kimi K3 (256K->1M in cooldown), Nemotron 3 Super (34B tokens at 1M), Mistral Large 4 (1M).
- Position encoding trends: NoPE on global/MLA layers when local or linear layers carry position (Kimi Linear, K3, Muse Glimmer, Llama 4 iRoPE); partial RoPE (Qwen3.5: 64 of 256 dims); learned RoPE frequencies (LeRoPE) + per-head query scaling (SSMax) in Mistral Large 4; p-RoPE in Gemma 4. Counter-evidence: Qwen saw NoPE cause endless generation after post-training.
- Update lessons: M08 add a "2026 position-encoding choices" table with the counter-evidence; M14 add a table of long-context token budgets (V3.1 630B/209B; GLM-5 1T/500B/50B; Olmo 3 50-100B; Nemotron Super 34B+17B; SmolLM3 2x50B).

## 13. Attention variants and sequence mixers (M09)

- Sparse: NSA (Feb 2025; compressed + selected tokens, natively trainable): https://arxiv.org/abs/2502.11089 ; DSA (2.4); QSA (3.5); MSA2 (5.5); CSA/HCA (2.7).
- Linear/SSM hybrids: Gated DeltaNet (https://arxiv.org/abs/2412.06464) in Qwen3-Next/3.5/3.6/4 and Olmo Hybrid; KDA in Kimi Linear/K3; Mamba-2 in Nemotron 3. **Mamba-3** (Mar 2026, ICLR 2026 oral): complex-valued state transitions (equivalent to data-dependent rotary), exponential-trapezoidal discretization, MIMO update; +0.6 points over Gated DeltaNet at 1.5B, same perplexity as Mamba-2 at half the state size. https://arxiv.org/abs/2603.15569
- Evidence against over-compression: MiniMax-M2 (5.4), Mistral Large 4 (6.5).
- Update lessons: M09 restructure the decision section into three families (sparse-select, compress, linear-hybrid) with the two counter-examples; add Mamba-3.

## 14. Mixture of experts (M11)

- New in 2025-2026: sqrt(softplus) affinities and hash routing for the first MoE layers (V4); LatentMoE (Nemotron); load-balance loss per EP group (Mistral L4); granularity 4 vs 8 trade-off (Mistral: 4.3% FLOPs vs 5% speed); conditional memory as a second sparsity axis (Engram, Qwen N-gram embeddings); anticipatory routing for spike recovery (V4); very high expert counts (Kimi K3 896 experts, 16 active, 2 shared; Qwen3.5 512, 10+1).
- Update lessons: M11 add a "2026 MoE knobs" table with these rows.

## 15. Inference and speculative decoding (M18, M19)

- MTP as drafter is standard (V3/V4 MTP-1, Qwen3-Next+ MTP, Nemotron 2-layer MTP, GLM-5 3 MTP layers, Kimi K3 MTP->EAGLE-3-style).
- **EAGLE-3** (Mar 2025): training-time test, multi-layer feature fusion; up to 6.5x, about 1.4x over EAGLE-2, 1.38x throughput at batch 64 in SGLang. https://arxiv.org/abs/2503.01840
- **DFlash** (Feb 2026, ICML 2026): block-diffusion drafter that drafts a whole block in one forward pass conditioned on target features; over 6x lossless, up to 2.5x more speedup than EAGLE-3. https://arxiv.org/abs/2602.06036 . Follow-up DDTree builds draft trees from the block drafter: https://arxiv.org/abs/2604.12989 . In production in Muse Glimmer 30B.
- **DSpark** (2.8): +60-85% per-user speed over MTP-1 in DeepSeek-V4 serving.
- Mistral Large 4: prefill-decode disaggregation, optimized decode context parallelism (+51% decode interactivity), an adapted **DSpark** drafter trained on 70B tokens (+90% decode interactivity vs no speculation and +15% vs an EAGLE-3 baseline at 8 concurrent requests), NVFP4 routed experts on 4x GB300.
- Update lessons: M19 add a "2026 drafters" section: MTP-1 baseline -> EAGLE-3 -> parallel/diffusion drafters (DFlash, DSpark) and the batch-aware verification length idea; M18 add the KV-per-token comparison (GQA vs MLA vs V4 CSA/HCA vs V4.1 890 B).

## 16. Looped / recurrent-depth models (M20)

- Recurrent depth (Geiping et al., Feb 2025): https://arxiv.org/abs/2502.05171 ; Mixture-of-Recursions (Jul 2025): https://arxiv.org/abs/2507.10524
- **Ouro / LoopLM** (Oct 2025, revised Oct 2026): 1.4B and 2.6B looped models on 7.7T tokens with an entropy-regularized learned-depth objective; match models up to 12B; advantage attributed to knowledge manipulation, not capacity. https://arxiv.org/abs/2510.25741
- **Parcae** (Apr 2026): looping as a dynamical system; instability from large spectral norms of injection parameters, fixed with a negative-diagonal parameterization; up to 6.3% lower perplexity than prior looped models; at 1.3B reaches up to 87.5% of a 2x-larger Transformer; loops and data should scale together. https://arxiv.org/abs/2604.12946
- **Loopie** (Jul 2026): looped MoE (20B-A2B, 6B-A0.6B) that beats compute-matched vanilla baselines incl. a 30B-A3B. https://arxiv.org/abs/2607.16051
- Update lessons: M20 add Parcae (stability) and Loopie (compute-matched win) to the looped section; state that no frontier lab has shipped a looped flagship as of Dec 2026.

## 17. Diffusion language models (M20)

- LLaDA (Feb 2025): https://arxiv.org/abs/2502.09992 ; Mercury (Jun 2025): https://arxiv.org/abs/2506.17298 ; Gemini Diffusion (blog only, no tech report found): https://deepmind.google/models/gemini-diffusion/
- **LLaDA2.0** (Dec 2025): first 100B diffusion LM, made by **converting** AR models with block-level WSD (grow block size, full-sequence diffusion, shrink back to block diffusion); mini 16B and flash 100B MoE. https://arxiv.org/abs/2512.15745
- **DiffusionGemma** (Jul 2026): 25.2B / 3.8B-active MoE fine-tuned from Gemma 4 with under 10% of the AR model's tokens; 256-token blocks; about 20 tokens per forward pass, about 1,500 output tokens/s on one H100; can still decode AR. https://arxiv.org/abs/2608.00146
- Mercury 2: blog claims only; no technical report found.
- Update lessons: M20 change the framing from "train a diffusion LM from scratch" to "convert a strong AR model (LLaDA2.0, DiffusionGemma)"; note diffusion also enters via drafters (DFlash).

---

## Top 10 changes to the guide (ranked)

1. **O03, M09, M11, M02, M12: replace the DeepSeek-V4 stub with the full V4 report** (CSA/HCA compressed+sparse attention, mHC, Muon recipe, sqrt-softplus + hash routing, anticipatory routing, SwiGLU clamp, FP4 expert QAT, 27%/10% FLOPs/KV at 1M, 32-33T tokens) and add the V4-era papers: V4.1-Flash (890 B/token KV), DSpark, DSec. Say plainly that V4.1-Pro/V5 have no primary source.
2. **M09, M10, M08: add the "agentic penalty" evidence.** MiniMax-M2 (SWA hybrid: RULER-128K 72 vs 90) and Mistral Large 4 (16x KV cut looked free on perplexity, failed agentic SFT, needed model surgery back to full attention + DSA). Rule for the learner: never pick an attention layout on short-context perplexity.
3. **M09: restructure long-context attention into three families with 2026 exemplars**: sparse-select (DSA in V3.2/GLM-5/ML4, QSA in Qwen4, MSA2), compressed (V4 CSA/HCA), linear hybrids (Gated DeltaNet in Qwen3.5-Qwen4 and Olmo Hybrid, KDA in Kimi K3, Mamba-2/3 in Nemotron). Add Mamba-3.
4. **M02, M12: make Muon the default 2026 pretraining optimizer section**, with the exact production split (matrices on Muon; embeddings/head/norms/routers/gates on AdamW), update-RMS matching, Newton-Schulz steps, per-head/split variants, and the caveat that careful baselines shrink gains to about 1.1x at 1.2B. Add "refit LR/batch scaling laws when changing optimizer" (Qwen).
5. **M04, M10: add widened/learned residual streams** (mHC doubly-stochastic, Qwen Gated Residual, Kimi Attention Residuals) and gated attention (NeurIPS 2025 best paper) as default building blocks.
6. **O02, M10: add the size-matched 2026 blueprints**: Meta Muse Glimmer 30B (dense, 52 layers, 3:1 local:global with 2,048 window, RoPE on local only, gated attention, distillation pretraining, DFlash drafter), Qwen4-35B-A3B (GDN+QSA, N-gram embeddings, gated residual, 1M context), Gemma 4 31B / 26B-A4B, Olmo 3 32B cost anchor ($2.75M, 56 days, 1,024 H100).
7. **M18, M12, O02: add a 2026 precision map**: NVFP4 pretraining in production (Nemotron 3 Super 25T tokens, with the BF16/MXFP8 exception list), FP4/INT4 QAT of experts (V4, K3, K2 Thinking, GLM-5), FP4 KV cache (V4.1-Flash), and the FP8-vs-NVFP4 hardware decision.
8. **M19: add the 2026 drafter generation**: MTP-1 as baseline, EAGLE-3, block-diffusion drafters (DFlash, DDTree), DSpark (+60-85% over MTP-1 in production), Nemotron MTP acceptance 3.45 at depth 7, Kimi K3 MTP->EAGLE-3-style drafter.
9. **M11: add a "2026 MoE knobs" table**: conditional memory (Engram, N-gram embeddings), LatentMoE, per-EP-group balance loss, granularity trade-off, very high expert counts (K3: 896/16/2), hash routing in early layers.
10. **M20, M14, M08: refresh emerging architectures and long-context schedules**: looped models now have stability theory and compute-matched wins (Parcae, Loopie, Ouro) but no shipped flagship; diffusion LMs are now made by converting AR models (LLaDA2.0 100B, DiffusionGemma); add a long-context token-budget table and the position-encoding choices (NoPE on global layers, partial RoPE, LeRoPE+SSMax, p-RoPE) with Qwen's NoPE counter-evidence; add mid-training model surgery (ML4) and batch-ramp vs no-warmup (ML4 vs Qwen).
