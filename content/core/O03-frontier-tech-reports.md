# O03 · Frontier Tech Reports 2025-2026: What Changed

> A 30-40B model built in 2027 competes with the models described in these reports, so you must know what they did, what they hid, and which of their choices you should copy.

## Learning goals

- You can read an LLM tech report and fill a one-page "report card", including what is missing.
- You can back out training FLOPs, tokens per parameter and an approximate MFU from a report's numbers, and check that they agree.
- You can tell the story of the DeepSeek line (V3 → R1 → V3.1/V3.2 → V4 → V4.1-Flash) and say what each step changed.
- You can tell the story of the Qwen line (Qwen3 → Qwen3-Next → Qwen3.5 → Qwen4) and how its "thinking mode" design moved.
- You can compare the other open frontier reports (Kimi, GLM, MiniMax, gpt-oss, Meta, Gemma, OLMo, Mistral, Nemotron and the 2026 newcomers) on the same axes.
- You can say what closed-lab cards disclose and what they confirm.
- You can state the December 2026 consensus for architecture, data, training, RL and inference, and find the lesson that teaches each part.

## Watch first

- [A Visual Tour of Modern LLM Architectures](https://www.youtube.com/watch?v=CepbWmGie0E) — Sebastian Raschka, ~39 min (March 2026). 2026 block diagrams side by side. Watch for how few parts differ: attention and MoE.
- [The Big LLM Architecture Comparison](https://www.youtube.com/watch?v=rNlULI-zGcw) — Sebastian Raschka, ~87 min (September 2025). The 2025 baseline, from DeepSeek-V3 to gpt-oss. Watch for the reasons each lab gives for its choice.
- [How language model post-training is done today](https://www.youtube.com/watch?v=6yIMb0K-aS4) — Nathan Lambert (Interconnects AI), ~54 min (January 2025). Watch for the SFT → preference → RL order, which 2026 reports change.
- [On-Policy Distillation & Using Synthetic Data in Post-Training | Post-Training Course, Lecture 7](https://www.youtube.com/watch?v=6nyJ8y8ghsE) — Nathan Lambert, ~50 min (June 2026). The method DeepSeek-V4, Nemotron 3 Ultra and Kimi K3 use to merge specialists into one model. Watch for why it gives a dense signal on the student's own mistakes.

## How to read an LLM tech report

A tech report is a lab's description of its own model: part science paper, part product launch. Pull the same facts from every report so you can compare models, and notice what is left out.

### What to extract: the report card

Write "not disclosed" for empty fields; an empty field is information too.

| Field | What to write down | Where it usually is |
|---|---|---|
| Architecture | Dense or MoE; total and active parameters; layers; hidden size; attention type (GQA, MLA, sparse, linear hybrid); experts (routed, shared, active); context length; position encoding | "Architecture" section, config table, Hugging Face `config.json` |
| Data | Token count; sources; filters; synthetic share; languages; tokenizer and vocabulary size | "Pre-training data" section |
| Training | Optimizer; learning-rate schedule; batch size; precision (BF16, FP8, FP4); context-length stages; stability tricks | "Pre-training" and "Infrastructure" sections |
| Compute | GPU type and count; GPU-hours; days; cost | One sentence, or absent |
| Post-training | SFT size; preference method; RL algorithm; reward sources; distillation; thinking modes | "Post-training" section |
| Evals | Which benchmarks; which settings (tools, effort level, context strategy, harness); which baselines | Results tables |

### What is usually missing

Expect these gaps; do not fill them with guesses:

- **The data mix.** Reports give the token count and a few categories, almost never per-source proportions, never the raw data. DeepSeek-V4 gives no mix; Gemma 4 not even a token count. Reflection's Beam report (November 2026) is a rare exception, with shares and epoch counts.
- **Failed runs and ablations at scale.** You see the final recipe, rarely what was dropped (Mistral Large 4 is an exception).
- **Exact compute.** DeepSeek-V3 gave GPU-hours per stage; Mistral Large 4 about 4.15M GB200 GPU-hours at 36% MFU; gpt-oss-120b 2.1M H100-hours; K-EXAONE (January 2026) its training FLOPs. Most give only a cluster size, or nothing.
- **Post-training data and RL environments.** The algorithm name and maybe hyperparameters, rarely the prompts or environments.
- **Decontamination details.** Most reports say "we decontaminated"; few say how (OLMo 3 does).
- **Evaluation settings.** A score without effort level, tool access, context strategy and harness is hard to compare.

An audit of 64 release reports ("LLMs Exposed", arXiv v2, December 2026; coded by LLMs, not yet human-checked) counts this: only 5 of 64 give mix, token count and compute together, only 23 of 71 claims about a lab's own new component (32%) have a controlled test, and none states a repeated pretraining run.

Two more traps: a model card is not a tech report, and third-party summaries often add numbers the lab never published. Cite the lab's own document, or write "reported".

### Back out compute from a report

The most useful number to compute yourself is training compute:

$$C \approx 6\,N_{\text{act}}\,D$$

where $C$ is training FLOPs, $N_{\text{act}}$ is the number of parameters used per token (all parameters for a dense model, the active parameters for an MoE), and $D$ is the number of training tokens. The factor 6 is 2 FLOPs per parameter for the forward pass (one multiply, one add) and 4 for the backward pass. The formula ignores attention FLOPs, which matter at long context, so treat it as a lower bound (see M12 for the derivation).

If the report also gives GPU-hours $H$, back out throughput per GPU and model FLOPs utilization (MFU):

$$\text{throughput} = \frac{C}{H \times 3600\ \text{s/h}}, \qquad \text{MFU} = \frac{\text{throughput}}{\text{peak FLOP/s of the GPU}}$$

Two more ratios help: **tokens per active parameter** $D/N_{\text{act}}$ (Chinchilla-optimal is about 20; modern models go far beyond it because inference cost depends on model size, not training tokens), and **total-to-active ratio** $N_{\text{tot}}/N_{\text{act}}$ (how sparse the MoE is).

```python
def report_compute(n_active: float, tokens: float, gpu_hours: float | None = None,
                   peak_flops: float = 989e12) -> dict[str, float]:
    """6*N*D training FLOPs, tokens per active param, and implied MFU if GPU-hours are known."""
    c = 6 * n_active * tokens
    out = {"flops": c, "tokens_per_param": tokens / n_active}
    if gpu_hours:
        tput = c / (gpu_hours * 3600)
        out |= {"tflops_per_gpu": tput / 1e12, "mfu_vs_bf16_peak": tput / peak_flops}
    return out

# DeepSeek-V3 pretraining: 37B active, 14.8T tokens, 2.664M H800 GPU-hours
print({k: round(v, 3) for k, v in report_compute(37e9, 14.8e12, 2.664e6).items()})
# {'flops': 3.2856e+24, 'tokens_per_param': 400.0, 'tflops_per_gpu': 342.593, 'mfu_vs_bf16_peak': 0.346}
```

### Worked example: DeepSeek-V3's compute, checked

DeepSeek-V3 reports 671B total and 37B active parameters, 14.8T pretraining tokens, and 2.788M H800 GPU-hours for the full run, of which 2.664M are pretraining (the rest is 119K for context extension and 5K for post-training).

- $C = 6 \times 37 \times 10^9 \times 14.8 \times 10^{12} = 3.29 \times 10^{24}$ FLOPs.
- Throughput $= 3.29 \times 10^{24} / (2.664 \times 10^6 \times 3600) = 3.43 \times 10^{14}$ FLOP/s $= 343$ TFLOP/s per GPU.
- The H800 has the same compute as an H100: about 989 TFLOP/s dense BF16, about 1,979 TFLOP/s dense FP8. Against the BF16 peak that is 35% MFU; against the FP8 peak (DeepSeek trained most GEMMs in FP8) it is about 17%.
- Tokens per active parameter: $14.8\text{T} / 37\text{B} = 400$, 20 times Chinchilla.

The check passes: 343 TFLOP/s per GPU is believable for a large MoE with heavy all-to-all traffic; 2,000 TFLOP/s would mean the report, or your reading, is wrong. The habit to build: **check that a report's numbers agree with each other**.

### How to read 2026 benchmark numbers

Four settings change 2026 scores by 10 points or more:

1. **Effort level.** DeepSeek-V4 reports "Non-think", "High" and "Max" modes with different context windows (8K, 128K, 384K tokens); headlines are usually Max.
2. **Tools on or off.** Humanity's Last Exam (HLE) moves a lot with search and code tools: Qwen3.5-397B-A17B reports 28.7 without and 48.3 with them.
3. **Context strategy for long agent runs.** On BrowseComp, Qwen3.5 reports 69.0 with simple context folding and 78.6 with a "discard-all" strategy. Same model, different harness.
4. **Benchmark version.** Terminal-Bench 2.0, 2.1, 3.0 and 4.0 are different test sets. OpenAI stopped reporting SWE-bench Verified in February 2026: at least 59.4% of 138 audited hard problems had flawed tests, and frontier models could reproduce some original fixes (contamination). On the repaired SWE-Bench Pro V2 (October 2026) agents reach 99.4%; only its 51-task Hard split still separates them.

Rule: compare two numbers only when all four settings match (benchmark design: M21).

## The DeepSeek line: V3 → R1 → V3.2 → V4

DeepSeek's reports are the most detailed series; if you read one in full, read this one.

```mermaid
flowchart LR
  V3["V3 (Dec 2024)<br/>671B-A37B MoE, MLA,<br/>aux-loss-free, MTP, FP8"] --> R1["R1 (Jan 2025)<br/>large-scale RL for reasoning"]
  R1 --> V31["V3.1 (Aug 2025)<br/>think + non-think in one model"]
  V31 --> V32["V3.2 (Dec 2025)<br/>DeepSeek Sparse Attention,<br/>agentic RL > 10% of pretrain cost"]
  V32 --> V4["V4 (Apr 2026)<br/>CSA/HCA compressed attention,<br/>mHC, Muon, 1M context, OPD"]
  V4 --> V41["V4.1-Flash (Sep 2026)<br/>multimodal, 890 B/token KV"]
```

### DeepSeek-V3 (December 2024): the anchor

V3 is the design most 2025-2026 open MoE models start from: 671B total / 37B active, 61 layers, **Multi-head Latent Attention** (MLA: keys and values compressed into a 512-dimensional latent plus a 64-dimensional RoPE part, so the KV cache is small; M09), 256 routed experts (8 active) plus 1 shared, **auxiliary-loss-free load balancing** (a per-expert bias steers routing instead of a loss term; M11), **multi-token prediction** (MTP, later reused as a speculative drafter; M19) and FP8 mixed-precision training.

### DeepSeek-R1 (January 2025): RL makes reasoning

R1 showed that large-scale RL with verifiable rewards (math answers, code tests) produces long chain-of-thought reasoning, first without supervised reasoning traces (R1-Zero), then with a small cold-start SFT set. It used GRPO, a PPO variant without a value network (M17). Its effect: an RL stage after SFT became standard, and "thinking" models became a product category.

### DeepSeek-V3.1 and V3.2 (August-December 2025): one model, sparse attention, agentic RL

**V3.1** put thinking and non-thinking modes into one model, switched by the chat template, and grew long-context extension to 630B tokens at 32K and 209B at 128K.

**V3.2** (V3.2-Exp in September, report in December 2025) made one architecture change: **DeepSeek Sparse Attention (DSA)**. A small "lightning indexer" (few heads, ReLU-scored dot products) scores every earlier token, and each query attends only to the top 2,048. Core attention cost falls from $O(L^2)$ to $O(Lk)$ with $k = 2048$; the indexer is still $O(L^2)$ but cheap. DSA was added by **continued training**: about 2.1B tokens to warm up the indexer against dense attention, then about 944B tokens of sparse training at 128K.

V3.2's post-training matters as much. The RL budget "exceeds 10% of the pre-training cost", with agentic data from 1,827 synthesized environments plus real code and search tasks. It documents the tricks that make RL on an MoE stable: replay the routing chosen at sampling time ("keep routing"), reuse the sampler's top-p mask, and mask off-policy negative sequences (M17).

### DeepSeek-V4 (April 2026): compressed attention, mHC, Muon

The V4 preview report ("Towards Highly Efficient Million-Token Context Intelligence", arXiv 2606.19348) describes two MoE models with a 1M-token context:

| | V4-Flash | V4-Pro |
|---|---|---|
| Total / active parameters | 284B / 13B | 1.6T / 49B |
| Layers / hidden size | 43 / 4,096 | 61 / 7,168 |
| Routed / shared / active experts | 256 / 1 / 6 | 384 / 1 / 6 |
| CSA compression $m$ / top-$k$ | 4 / 512 | 4 / 1,024 |
| HCA compression $m'$ | 128 | 128 |
| Sliding window | 128 tokens | 128 tokens |
| Pretraining tokens | 32T | 33T |
| Max batch | 75.5M tokens | 94.4M tokens |

Three headline changes:

1. **Hybrid compressed attention.** Compressed Sparse Attention (CSA) merges every $m = 4$ tokens into one KV entry and then picks the top-$k$ entries with a DSA-style indexer. Heavily Compressed Attention (HCA) merges every $m' = 128$ tokens and attends to all of them densely. Layers interleave the two, plus a 128-token sliding window for local detail. At 1M tokens, V4-Pro needs about 27% of V3.2's single-token FLOPs and 10% of its KV cache; V4-Flash about 10% and 7% (M09).
2. **mHC (manifold-constrained hyper-connections).** The residual stream is widened into $n = 4$ streams mixed by a learned doubly stochastic matrix (rows and columns sum to 1, via Sinkhorn iterations), so the identity path survives through depth (M04).
3. **Muon** for most weight matrices, the update rescaled to RMS 0.18 so AdamW learning rates carry over; AdamW stays on embeddings, head, norms and mHC gates (M02).

Also worth copying: context grows inside pretraining (4K → 16K → 64K → 1M); "anticipatory routing" and SwiGLU clamping against loss spikes; MXFP4 quantization-aware training of routed experts in post-training (M18).

Post-training changed shape. V3.2 ran one mixed RL stage. V4 trains **specialists** (math, code, agents, instruction following...), each with SFT then GRPO, and then distills more than ten specialist teachers into one student by **on-policy distillation**: the student samples, and its loss is the reverse KL to the teachers on its own samples, over the full vocabulary (M15). Preferences are handled inside RL by a generative reward model (the actor judges, with rubrics), not a separate scalar reward model. The authors place V4-Pro-Max "approximately 3 to 6 months" behind the closed frontier.

### After V4: V4.1-Flash, DSpark and DSec

- **DeepSeek-V4.1-Flash** (report 17 September 2026): natively multimodal (45T tokens, 552B backbone parameters); 16B active parameters in decode but only 8B in prefill; CSA2 (cross-layer KV reuse, FP4 KV cache) brings the in-GPU KV footprint to **890 bytes per token**.
- **DSpark** (July 2026): a parallel speculative drafter; in V4 serving it raised per-user speed by 57-85% over the MTP-1 baseline at matched throughput (M19).
- **DSec** (September 2026): the agentic-RL sandbox platform, over 380,000 concurrent sandboxes (M13, M17).

As of 2026-12-18 there is **no primary source** for a DeepSeek-R2, a V4.1-Pro or a "V5". Do not describe them.

### Worked example: KV cache per token across generations

The KV cache (M18) decides how many long requests fit on a GPU. Bytes per token, BF16 (2 bytes) unless noted:

- **A dense GQA 32B** (64 layers, 8 KV heads, head dimension 128): $2 \times 64 \times 8 \times 128 \times 2 = 262{,}144$ bytes = 256 KiB per token. The first 2 is for K and V.
- **DeepSeek-V3 MLA** (61 layers, one 512 + 64 = 576-dimensional latent per layer): $61 \times 576 \times 2 = 70{,}272$ bytes ≈ 68.6 KiB per token.
- **Qwen3.5-397B-A17B** (only 15 of 60 layers use full attention, 2 KV heads, head dimension 256; the 45 Gated DeltaNet layers keep a fixed-size state instead of a cache): $15 \times 2 \times 2 \times 256 \times 2 = 30{,}720$ bytes = 30 KiB per token.
- **DeepSeek-V4.1-Flash** (CSA2, FP4 KV, cross-layer reuse): 890 bytes per token, as reported.

At a 128K-token context (131,072 tokens), one sequence needs 32 GiB for the GQA model, 8.6 GiB with MLA, 3.75 GiB for Qwen3.5 and about 0.11 GiB for V4.1-Flash. A ratio of about 295x: this is why 1M-token context became a 2026 default.

## The Qwen line: Qwen3 → Qwen3-Next → Qwen3.5 → Qwen4

### Qwen3 (May 2025)

The Qwen3 report covers six dense models (0.6B to 32B) and two MoE models (30B-A3B and 235B-A22B), all Apache 2.0. Pretraining used 36T tokens in 119 languages: over 30T at 4K context, about 5T reasoning-heavy tokens, then hundreds of billions at 32K. The architecture is the plain 2025 recipe: GQA, RoPE, SwiGLU, RMSNorm pre-norm, QK-norm. Qwen3-32B is still the most copied dense reference at the learner's size (O02).

Two post-training ideas matter. First, **hybrid thinking**: one model with thinking and non-thinking modes, switched by `/think` and `/no_think` flags. Second, small models were trained by **strong-to-weak distillation** from the big ones instead of their own RL. Its table shows on-policy distillation beat RL for Qwen3-8B at about one tenth of the GPU-hours (1,800 versus 17,920), a result that shaped 2026 pipelines (M15).

### Hybrid thinking: on, split, then effort levels

1. **Hybrid** (Qwen3, May 2025): one model, thinking on or off.
2. **Split** (Qwen3-2507, July 2025): separate Instruct and Thinking models, because one model doing both cost quality.
3. **One model with graded effort** (2026): DeepSeek-V4 (Non-think / High / Max), Kimi K3 (low / high / max), Qwen3.8-27B (`reasoning_effort` xhigh / medium / low), Mistral Large 4 (high / medium / low). What made one model work again: give each effort level its own training signal (an RL expert per level in K3, a context window and length budget per mode in V4, teachers of different verbosity in Mistral), then distill into one student.

A template detail: MiniMax found that dropping earlier reasoning between tool calls hurt agents; DeepSeek keeps it within a tool loop, Qwen3.8 by default (`preserve_thinking`). Serve the template RL saw (M15, M17).

### Qwen3-Next and gated attention (2025)

**Qwen3-Next-80B-A3B** (September 2025) became the main line: 80B total, about 3B active, 512 experts, MTP, and a **3:1 hybrid** of Gated DeltaNet layers (linear attention with a fixed-size state, M09) and full-attention layers, trained at about 9.3% of Qwen3-32B's compute.

Its full-attention layers use **gated attention**: a head-specific sigmoid gate on the attention output, $o' = o \odot \sigma(x W_g)$, where $o$ is the attention output, $x$ the layer input, $W_g$ a learned matrix and $\sigma$ the sigmoid. The gate adds a cheap non-linearity and removes the "attention sink" (dumping attention on the first token).

### Qwen3.5 and Qwen3.6 (2026): hybrid becomes the main line

Qwen3.5 (February 2026) made the Qwen3-Next layout the natively multimodal flagship. The Qwen3.5-397B-A17B card gives 60 layers in the layout 15 × (3 × Gated DeltaNet + 1 × gated attention), each followed by MoE; 512 experts (10 routed + 1 shared); 2 KV heads of dimension 256 with RoPE on only 64 dimensions (partial RoPE); a 248,320-entry vocabulary; 262K native context; 201 languages. Qwen3.6-35B-A3B (April 2026) is the small version.

There is **no Qwen3.5 text-model technical report**; the numbers come from cards, the blog and the Qwen3.5-Omni report. Always say which source a number came from.

### Qwen3.8-Next design report and Qwen4 (August-December 2026)

The Qwen4 repository ships a design report, "On the Design of Qwen3.8-Next Architecture" (Qwen3.8-Flash-Next: 125B total, 6B active, plus 51B of N-gram embedding tables in host memory). Its four components:

1. **Gated DeltaNet + Qwen Sparse Attention (QSA)** at 3:1; QSA is DSA-style sparse attention with a block-level indexer.
2. **Gated Residual**: 4 residual branches read through a gate, Qwen's answer to mHC.
3. **An N-gram embedding layer** at layer 2: a hashed lookup table of bigrams and trigrams that adds parameters without FLOPs, the idea of DeepSeek's Engram (M11). Meituan's LongCat-Flash-Lite (January 2026) adds a sizing rule: keep such tables at or below about 50% of total parameters.
4. **Muon** with 8 Newton-Schulz steps.

Useful negative results: a batch-size warm-up gave no gain and cost 18.8% more optimizer steps; NoPE in the full-attention layers looked equal in pretraining but caused more endless generation after post-training, so they kept RoPE.

**Qwen4-35B-A3B** (Hugging Face, December 2026) is the open model with this design: 35B total and 3B active, plus 20B of N-gram embeddings (a 10M-entry bigram/trigram vocabulary at layer 2) and a 2B MTP module; 40 layers, hidden size 2,048, layout 10 × (3 × Gated DeltaNet + 1 × QSA), 256 experts with 8 routed + 1 shared, and a **1,048,576-token native context**, under Apache 2.0. The README says a flagship Qwen4-Max shares the architecture; no numbers are published for it.

A dense sibling at your size: **Qwen3.8-27B** (August 2026), with the same 3:1 Gated DeltaNet : gated-attention layout (64 layers, hidden size 5,120); card only.

## Other open frontier reports

### Moonshot Kimi: K2 to K3

- **Kimi K2** (July 2025): 1.04T total / 32B active, MLA, 384 experts (8 active + 1 shared), trained on 15.5T tokens with **MuonClip** (Muon plus "QK-clip", which rescales query and key weights when attention logits grow too large) "with zero loss spike". Rephrasing knowledge-heavy text beat repeating it (D08).
- **K2 Thinking** (November 2025): INT4 quantization-aware training of MoE weights. **Kimi Linear** (October 2025): Kimi Delta Attention (KDA, a finer-gated Gated DeltaNet) at 3:1 with MLA.
- **K2.5** (January 2026) and **K2.6** (April 2026): K2 continued on about 15T vision and text tokens; Parallel-Agent RL trains an orchestrator over sub-agents (300 in K2.6).
- **Kimi K3** (July 2026): 2.8T total / 104B active, KDA + gated MLA at 3:1, **Attention Residuals** (each layer attends over earlier layers' outputs instead of summing them), a latent MoE with 896 routed experts (16 active, 2 shared), per-head Muon, MXFP4 expert weights by QAT, 1M context. Post-training: nine RL experts (3 domains × 3 effort levels) merged by multi-teacher on-policy distillation. No token count.
- **K3.1 Pro** (weights November 2026): more post-training plus a retrofit: the 24 gated MLA layers became **gated DeepSeek Sparse Attention**, giving a KDA + sparse hybrid. Moonshot removed cyber data from mid-training and RL of the open weights so as not to "extend the absolute frontier of cyber capability".

### Zhipu GLM-4.5 and GLM-5

- **GLM-4.5** (July 2025): 355B / 32B active, about 23T tokens.
- **GLM-5** (February 2026): 744B / 40B active, 80 layers, MLA, **DSA added by continued pretraining** (about 20B tokens of sparse adaptation, versus about 944B for DeepSeek-V3.2), 3 shared-weight MTP layers, Muon, and the async RL framework *slime* with "token-in-token-out" (the trainer gets token IDs from the inference engine, never re-tokenized text). 28.5T tokens in total: 27T pretraining plus about 1.55T of mid-training at 32K → 128K → 200K.
- **GLM-5.1 to 5.3** (April-August 2026): the GLM-5 design (5.2 adds a shared indexer) with large agentic gains; the GLM-5.3 card says it shares GLM-5.2's base and "every gain comes from post-training". GLM-5.2's agentic RL used SAO (July 2026), which replaces GRPO's group of rollouts with **one rollout per prompt plus a learned critic**. GLM-5.3-Flash (320B / 18B active) is a new base: sparse + linear attention with mHC, on 30T multimodal tokens.

### MiniMax: M1, M2 and the return to full attention

- **MiniMax-M1** (June 2025): 456B / 45.9B active, a "lightning attention" (linear) hybrid, and the CISPO RL algorithm (M17).
- **MiniMax-M2 series report** (May 2026): M2 is 229.9B / 9.8B active with **full GQA attention in every layer**. The report explains why: a sliding-window hybrid matched full attention on short benchmarks (MMLU 85.6 vs 85.5) but lost badly at long context (RULER-128K CWE 72.0 vs 90.0) and after SFT on agentic tasks (SWE-bench Verified 50.2 vs 54.7; τ²-Bench telecom 21.0 vs 32.5).
- **MiniMax Sparse Attention** (MSA, June 2026, in M3) and **MSA2**: block-sparse attention with a light indexer. MiniMax-M4 (report December 2026; 2.74T / 66B active) uses MSA2 in every layer from the start of pretraining, and gives a budget line: mid-training cost 20% and RL 21% of pretraining compute.

### OpenAI gpt-oss

gpt-oss-120b (117B / 5.1B active, 36 layers, 128 experts with top-4) and gpt-oss-20b (21B / 3.6B active) were released in August 2025 under Apache 2.0 with a model card. Notable choices: attention layers alternate between dense and a 128-token banded sliding window; each head has a learned bias in the softmax denominator (a learned "attention sink"); MoE weights ship in MXFP4 so the 120b model fits on one 80 GB GPU. Post-training and data are barely described.

### Meta: Llama 4 and Muse Glimmer 30B

**Llama 4** (April 2025) came as a blog post, not a report: Scout (109B / 17B active) and Maverick (400B / 17B active), more than 30T tokens, iRoPE (layers without position encoding interleaved with RoPE layers). Its first LMArena score came from an unreleased chat-tuned variant (M21).

**Muse Glimmer 30B** (August 2026, report October 2026, Apache 2.0) is a close published blueprint for this guide's target: a **dense** 29.6B model (including a 1.8B image encoder), 52 layers, hidden size 6,656, 32 query heads and 2 KV heads (GQA 16:1), head dimension 128, SwiGLU 19,968, gated attention, a repeating [local, local, local, global] pattern with a 2,048-token window, RoPE (θ = 500,000) only in local layers and no position encoding in global layers. It was pretrained by **logit distillation** from Muse Spark (KL to the teacher's top-256 logits for 95% of training, then cross-entropy), and ships a DFlash block-diffusion drafter (M19).

Worked example: its KV cache at 128K tokens. Global layers: 13 layers × 2 (K, V) × 2 heads × 128 × 2 bytes = 13,312 bytes per token, times 131,072 tokens = 1.63 GiB. Local layers keep only 2,048 tokens: 39 × 1,024 bytes × 2,048 ≈ 78 MiB. Total ≈ 1.70 GiB, against 6.5 GiB if all 52 layers were global. The 3:1 local:global split cut KV memory by almost 4x.

Meta also released **Muse Spark Open** (October 2026): 816B / 42B active, GQA with gated attention and QK-norm, BF16 and NVFP4 weights, a custom license, and no token count. **Muse Glimmer 1.5** (December 2026, card only): same architecture and size, 1M+ context, quantization-aware-distilled NVFP4 and INT4-weight checkpoints, DeepSWE v1.1 up from 4.4 to 74.1.

### Google Gemma 3 and Gemma 4

- **Gemma 3** (March 2025): 1B to 27B dense; 5:1 local:global attention with a 1,024-token window; QK-norm; 27B trained on 14T tokens by distillation from a larger teacher (256 sampled logits per token).
- **Gemma 4** (models April 2026, report July 2026): dense E2B, E4B, 12B and **31B**, and a 26B-A4B MoE; local:global attention (512- or 1,024-token window); global layers share one tensor for keys and values; up to 256K context; a thinking mode. The report gives no token count and says only that post-training is "similar" to Gemma 3. Google's releases page lists no new general-purpose Gemma LLM after June 2026.

### Ai2 OLMo 3 and Olmo Hybrid

**OLMo 3** (November-December 2025) is a fully transparent recipe at 32B: data, code, checkpoints and logs are public. 7B and 32B dense, sliding windows on 3 of 4 layers, about 5.5T pretraining tokens for the 32B, then mid-training and long-context extension to 65K. Olmo 3 Think 32B took about 56 days on 1,024 H100s, about $2.75M at $2 per GPU-hour, a public cost anchor for a 32B model (O02). **Olmo Hybrid** (April 2026) replaced the sliding-window layers with Gated DeltaNet at 3:1 and beat Olmo 3 7B in a controlled comparison. In December 2026 Ai2 previewed its next Olmo, due early 2027: a 72.6B / 4.1B-active MoE with KDA and full attention at 7:1 on 14T tokens, which Ai2 reports as on par with or better than Olmo 3 32B at about 70% less training compute.

### Mistral Large 3 and Large 4

**Mistral Large 3** (December 2025): 675B / 41B active, Apache 2.0; only a release post and model card.

**Mistral Large 4** (2026 report on Hugging Face): about 1T total / 52B active, 128 routed experts with 4 active + 1 shared, 1M context, 3,840 GB200 GPUs. Its Section 3, "Agentic penalty on architecture", is a key negative result. The original design used MLA with 1 full-attention layer in 4, 512-token sliding windows elsewhere, cross-layer KV sharing (CLA) and YOCO (second-half layers reuse the first half's KV cache). Together these cut the KV cache **16x** with negligible perplexity loss. But short SFT runs on intermediate checkpoints gave poor agentic scores, worst on long-context tasks (SWE-bench, BrowseComp). Before the second pretraining phase they did **model surgery**: removed the sliding windows and CLA (kept YOCO), trained on, and later converted to DSA (about 15.1B tokens of indexer warm-up, then 198B tokens of sparse training). Lesson: *models with the same language-modeling loss can differ a lot on agentic tasks.* License: a modified-MIT "Mistral Ecosystem Open-Weight License", not Apache 2.0.

**Mistral 5 Nano and Flash** (previews, 17 December 2026; 95B / 7B and 422B / 24B active) were pretrained jointly by Mistral and NVIDIA's Nemotron team, then post-trained by Mistral. No architecture or token details yet.

### NVIDIA Nemotron 3

The Nemotron 3 family (December 2025 to October 2026) mixes **Mamba-2** layers (a state-space sequence mixer, M09), a few attention layers and MoE; NVIDIA releases most data and recipes.

- **Nemotron 3 Nano** (30B-A3B, December 2025): 25T tokens.
- **Nemotron 3 Super** (120B / 12B active, March 2026; report April 2026): **pretrained in NVFP4** (4-bit floating point with fine-grained scales) on 25T tokens, some layers kept in BF16; **LatentMoE**, where experts work in a smaller latent dimension to cut all-to-all traffic; 2 MTP layers.
- **Nemotron 3 Ultra** (550B / 55B active, June 2026): 20T text tokens in NVFP4, SFT + RL + multi-teacher on-policy distillation (MOPD).
- **Nemotron 3.5** (October 2026): Super becomes multimodal via specialist teachers plus MOPD; Lightning is a text-only 30B-A3B.
- **Nemotron-Labs Cascade-3** (18 December 2026, report pending): Nemotron 3 Nano post-trained with Cascade RL and MOPD; 95.3 on the card's "SWE Pro V2" (79.2 Hard).

### 2026 newcomers: sliding windows come back

MiniMax-M2 and Mistral Large 4 do not mean "never use sliding windows". Many 2026 reports ship small-window hybrids; one ablation shows why.

- **MiMo-V2-Flash** (Xiaomi, January 2026; 309B / 15B active): 5 sliding-window (SWA) layers per global layer, a **128-token** window, and a learned per-head **attention-sink bias** in the softmax denominator (as in gpt-oss). Its 32B dense ablation: all-global attention scored MMLU 57.3 and MRCR (long-context) 32.5; SWA-128 without a sink 54.9 MMLU; SWA-128 with a sink 58.3 and 34.4; SWA-512 with a sink 58.3 but 19.6 MRCR. The sink is essential, and the smaller window won at long context.
- **The same family elsewhere:** K-EXAONE (LG, January 2026; 236B / 23B active, 3:1, window cut from 4,096 to 128), Step 3.5 Flash (StepFun, February 2026; 196B / 11B, 3:1, window 512, head-wise gated attention instead of sink tokens), Reflection **Beam** (November 2026; 501B / 23.4B, 5:1, window 512) and Amazon **Ergo** (December 2026; 1.1T / 55B, 3:1 and window 512 per its config). Trinity Large (Arcee, 400B / 13B) pairs 3:1 with a 4,096-token window. Recurring parts: a sink or output gate, QK-norm, and RoPE only on local layers (NoPE on global ones).
- **Step 5 Preview** (StepFun; card September 2026, [training overview](https://platform.stepfun.ai/blog/inside-step-5-preview) October 2026; 600B / 27B active, 92 layers) joins both families: gated 3:1 SWA (window 512) with **sparse GQA** global layers, whose DSA-style indexer picks 512 blocks of 8 tokens, cutting indexer and top-k cost 8x. Stability fixes: FP32 hidden states and gradients (activation peaks almost 10x lower), RMSNorm γ in FP32 (scale 1 + γ: γ = -1 turns a channel off, and BF16 is imprecise there), and clamping only 0.00004% of gradients per layer. RL trainer and sampler logprobs match bitwise at staleness 0 (rollouts from current weights; under 10% overhead).

So the agentic penalty depends on the configuration (sink or gate, window size, extra KV cuts such as Mistral's CLA) and shows only in the right evals. Copy a published layout exactly, then rerun the 128K and post-SFT agentic checks (M09). Other 2026 reports that change what you should do:

- **Beam** is the most complete 2026 Western recipe: 23.8T tokens from 13.7T unique (English web 35.0%, code 35.5% at 2.3 epochs, STEM 23.9% at 2.1 epochs, multilingual 5.0%); AdamC with every hyperparameter listed; mid-training of 850B tokens at 32K then 100B at 512K, resetting the optimizer per stage; 6,144 GB300 GPUs for under 4 weeks at 21% MFU.
- **K2-Horizon** (MBZUAI IFM; report November 2026): six fully open models, including a **dense 32B** and a 36B-A4B MoE on the same 22T-token corpus (about 10T synthetic). The 32B saw 21.9T tokens, then mid-training at 32K → 128K → 512K (1.1T, 0.50T, then 0.31T tokens). After pretraining the MoE trails the dense model by 1.2-3.7 points on four benchmarks.
- **Stability notes.** Step 3.5 Flash: Muon's Newton-Schulz iteration in BF16 caused loss spikes, fixed by running just that iteration in FP16; expert activation blow-ups stopped only with activation clipping inside the experts. Trinity Large fixed router collapse with six simultaneous changes and cannot say which mattered.
- **RL.** MiMo-V2.6 (Xiaomi, September 2026): with a trainable router, cold experts rose from 0.5% to 22% in 20 RL steps; a frozen router stayed near 1% (K-EXAONE also freezes it). MiMo-V2.6 switched from AdamW to a Muon variant ("Muown") at mid-training "with no loss spike", and gives RL costs: $0.9M (Flash) and $2.6M (Pro; about 44% rollout, 44% training, 13% grading). Step 3.5 Flash, Step 5 and SAO (GLM-5.2) bring back a learned critic.
- **Off NVIDIA.** Meituan's [LongCat-2.0](https://huggingface.co/meituan-longcat/LongCat-2.0) (July 2026; 1.6T / about 48B active, MIT, no report) trained and deployed "entirely on AI ASIC superpods": over 35T tokens, LongCat Sparse Attention (a DSA successor), 135B N-gram embedding parameters. LongCat-2.5 (November 2026) serves W4A4 experts (INT4 weights and activations) on "domestic AI accelerators", about 43% faster than W8A8.

### Side by side: the numbers

Training compute from $C = 6 N_{\text{act}} D$ for models whose reports give both numbers (rounded):

| Model (date) | Total / active | Tokens | $C$ (FLOPs) | Tokens per active param |
|---|---|---|---|---|
| DeepSeek-V3 (Dec 2024) | 671B / 37B | 14.8T | $3.3 \times 10^{24}$ | 400 |
| Qwen3-235B-A22B (May 2025) | 235B / 22B | 36T | $4.8 \times 10^{24}$ | 1,636 |
| Kimi K2 (Jul 2025) | 1.04T / 32B | 15.5T | $3.0 \times 10^{24}$ | 484 |
| OLMo 3 32B (Nov 2025) | 32B dense | ~5.7T (5.5T + 0.2T mid/long) | $1.1 \times 10^{24}$ | 178 |
| K-EXAONE (Jan 2026) | 236B / 23B | 11T | $1.5 \times 10^{24}$ (report: $1.52 \times 10^{24}$) | 478 |
| Step 3.5 Flash (Feb 2026) | 196B / 11B | 17.2-17.6T | $1.2 \times 10^{24}$ | ~1,600 |
| GLM-5 (Feb 2026) | 744B / 40B | 28.5T | $6.8 \times 10^{24}$ | 712 |
| Nemotron 3 Super (Mar 2026) | 120B / 12B | 25T | $1.8 \times 10^{24}$ | 2,083 |
| DeepSeek-V4-Flash (Apr 2026) | 284B / 13B | 32T | $2.5 \times 10^{24}$ | 2,462 |
| DeepSeek-V4-Pro (Apr 2026) | 1.6T / 49B | 33T | $9.7 \times 10^{24}$ | 673 |
| MiniMax-M2 (May 2026) | 229.9B / 9.8B | 29.2T | $1.7 \times 10^{24}$ | 2,980 |
| MAI Base 2 (Oct 2026, closed) | 2.8T / 80B | 50T (multimodal) | $2.4 \times 10^{25}$ | 625 |
| Beam (Nov 2026) | 501B / 23.4B | 23.8T | $3.3 \times 10^{24}$ | 1,017 |
| K2-Horizon 32B (Nov 2026) | 32B dense | ~23.8T (21.9T + 1.9T mid) | $4.6 \times 10^{24}$ | ~740 |

Three checks from 2026. K-EXAONE states its own FLOPs, and they equal $6ND$. Step 3.5 Flash gives 17.2T tokens in its introduction and 17.6T in Section 4.2: note the disagreement, do not resolve it by guessing. MAI Base 2 ran on 16k GB200 GPUs for 38 days at 21% MFU against a 2.5 PFLOP/s BF16 peak: $16{,}000 \times 38 \times 86{,}400 \times 2.5 \times 10^{15} \times 0.21 \approx 2.8 \times 10^{25}$ FLOPs, about 15% above $6ND$ (probably attention FLOPs and rounding).

Two patterns: text-only token counts sit at 11-36T, while natively multimodal runs reach 45-50T (V4.1-Flash 45T, MiMo-V2.6-Flash 48T, MAI Base 2 50T). Open-model compute sits at about $1$-$10 \times 10^{24}$ FLOPs; MAI Base 2 is well above that band. A dense 32B on 15T tokens ($2.9 \times 10^{24}$, see O02) is inside the open band.

## What closed labs disclose

Closed labs publish **system cards** or **model cards**: safety and deployment documents, not tech reports.

### Anthropic, OpenAI and Google

- **Anthropic** publishes a system card per Claude model (2026: Opus 4.6 to Fable 5.2 and Mythos 5.2, "two configurations of a new large language model"). Cards give data sources in general terms, the cutoff, safety and alignment evaluations, reward-hacking classifiers over RL episodes, and threshold decisions. **No architecture, parameter count, token count or RL algorithm.**
- **OpenAI** cards (2026: GPT-5.5 to GPT-6.3 Astra on 11 December) cover preparedness evaluations, safeguards and chain-of-thought monitoring. The GPT-6.3 Astra card adds one training fact: frontier RL runs in an "offline world" of cached web content, not the live internet. No architecture details; beyond gpt-oss, OpenAI's only architecture disclosure is the small open Privacy Filter (April 2026; 1.5B total / 50M active, "similar architecture to gpt-oss").
- **Google DeepMind**: the Gemini 3 Pro card (November 2025) states a **sparse mixture-of-experts transformer** trained on TPUs with JAX and Pathways. The Gemini 4 Argon card (October 2026) says Argon "is not a modification or a fine-tune of a prior model": a fresh pretrain. No sizes.
- **Microsoft AI** broke the pattern. Its October 2026 post describes MAI Base 2: an MoE with 80B active / 2.8T total, Muon, a 50T-token mix, the cluster and MFU used above, 89% goodput, and fitted scaling laws for learning rate and weight decay. No weights. **xAI**'s Grok 4.6 card (August 2026) places it in a "1.5T-scale model family" and describes "supplemental training" on model-generated and engineering data before SFT and RL.

### What the cards confirm

- **Sparse MoE at the frontier** (Gemini and MAI state it outright).
- **RL-trained reasoning with graded effort levels** at all three big labs.
- **Synthetic data and filtering** (dedup, quality and safety classifiers) in pretraining.
- **Agentic RL and its risks**: reward-hacking classifiers, chain-of-thought monitoring, and capability thresholds now crossed for cyber and bio (OpenAI "Critical" cyber for GPT-6 Astra; Anthropic "CB-1", not CB-2, for Opus 5.5).

## Trend summary, December 2026

Each row is a default for a 30-40B model, with its lesson.

### Architecture

| Trend | Evidence | Lesson |
|---|---|---|
| Fine-grained MoE, 1-2 shared experts, bias-based balancing, high expert counts | DeepSeek V3/V4, Qwen3.5 (512), Kimi K3 (896) | M11 |
| Long-context attention is sparse (DSA, QSA, MSA2), compressed (CSA/HCA) or a linear hybrid (Gated DeltaNet, KDA, Mamba-2) at 3:1 to 7:1 | V3.2, V4, GLM-5, Qwen3.5-Qwen4, Kimi K3/K3.1 Pro, Nemotron 3, MiniMax-M4, Ai2 Olmo preview | M09 |
| Or small-window local:global (128-512 tokens) with a sink or gate, NoPE global layers | MiMo-V2, Step 3.5, K-EXAONE, Beam; Step 5 (sparse, partial-RoPE globals) | M09, M08 |
| Judge attention layouts at 128K and on agentic tasks after SFT, not on perplexity | MiniMax-M2, Mistral Large 4, MiMo-V2 | M09, M21 |
| Gated attention and QK-norm as default stabilizers | Qwen3-Next onward, Muse Spark Open, Beam | M06, M10 |
| Widened or learned residual streams | DeepSeek and GLM-5.3-Flash mHC, Qwen Gated Residual, Kimi Attention Residuals | M04 |
| N-gram embedding tables as a second sparsity axis | DeepSeek Engram, Qwen4, LongCat-Flash-Lite | M11 |
| MTP heads or parallel drafters for speculative decoding | V3/V4, GLM-5, Qwen, MiniMax-M4 | M19 |

### Data

| Trend | Evidence | Lesson |
|---|---|---|
| 11-36T text tokens (45-50T multimodal); context grows inside pretraining | V4, Qwen3, Beam, MAI Base 2 | M12, D09 |
| Rephrasing and synthetic data instead of more epochs (code and STEM about 2 epochs) | Kimi K2, K2-Horizon (~10T synthetic), Beam | D08, D07 |
| Filter templated and model-generated web text (about 31% of filtered web tokens were AI-written by Aug 2026) | DeepSeek-V4/V4.1-Flash, GLM-5; [Russell et al.](https://arxiv.org/abs/2609.40295) | D03, D05 |
| Native multimodal pretraining in the main line | Qwen3.5, Kimi K2.5, V4.1-Flash, GLM-5.3-Flash | D06, M20 |
| Thousands of executable agentic environments with verified tests | V3.2 (1,827), GLM-5 (10K+ SWE) | D12 |

### Pretraining and numerics

| Trend | Evidence | Lesson |
|---|---|---|
| Muon for matrix weights, AdamW for embeddings, head, norms (Beam's AdamC is an exception) | V4, Kimi, GLM-5, Qwen4, Step 3.5, MAI Base 2, MiniMax-M4 | M02 |
| FP8 default; FP4 in production (NVFP4 pretraining, FP4 QAT of experts) | Nemotron 3 Super, V4, Kimi K3, MiniMax-M4, MiMo-V2.6 | M12, M18 |
| Distillation pretraining from a larger in-house teacher | Gemma 3, Muse Glimmer | M12, M15 |

### Post-training and RL

| Trend | Evidence | Lesson |
|---|---|---|
| Short SFT, specialist RL, then multi-teacher on-policy distillation into one model | V4, Kimi K3, Nemotron 3 Ultra, MiniMax-M4 | M15, M17 |
| RL budget 10-21% of pretraining; agentic sandboxes are the main workload | V3.2, MiniMax-M4, V4 (DSec) | M17 |
| Preferences via generative reward models with rubrics inside RL | V3.2, V4, GLM-5, Kimi K3 | M16 |
| Train-inference mismatch is the main RL stability problem: routing replay, masking, frozen router | V3.2, GLM-5, MiMo-V2.6, K-EXAONE | M17 |
| A learned critic returns for long agentic runs | Step 3.5 Flash, Step 5, SAO (GLM-5.2) | M17 |
| One model, graded effort levels | V4, K3, Qwen3.8, Mistral Large 4, closed models | M17 |
| RL and eval sandboxes are a security boundary; closed-model outputs are off limits as training data or graders | OpenAI-Hugging Face incident (Jul 2026), Anthropic and OpenAI distillation bans (2026) | M21, D12, D02, D10 |

### Inference

| Trend | Evidence | Lesson |
|---|---|---|
| KV cache below 1 KiB per token; 1M context standard | V4.1-Flash, Qwen4 | M18, M08 |
| Speculative decoding beyond MTP-1: block-diffusion drafters, DSpark | Muse Glimmer (DFlash), V4, K-EXAONE 2.0 | M19 |
| Low-bit serving formats are trained for, not added after | MXFP4 gpt-oss, V4 and Kimi K3 experts; LongCat-2.5 W4A4 | M18 |

### What this means for a 30-40B build

Four published blueprints match your size: **Qwen3-32B** (plain dense, safest), **Muse Glimmer 30B** (dense, 3:1 local:global, distillation pretraining), **K2-Horizon 32B** (dense and fully open, with its per-stage token schedule) and **Qwen4-35B-A3B** (hybrid MoE with N-gram memory). OLMo 3 32B adds a cost anchor. O02 turns this into a plan: a dense ~32B first model, adopting 2026 ideas one at a time, each with an ablation.

## How frontier labs do it

- **DeepSeek**: one or two changes per release, new attention by continued pretraining, infrastructure published.
- **Qwen**: cards first, reports later or never. **Moonshot**: full reports (K2, K3) and an attention retrofit (K3.1 Pro).
- **Zhipu, Mistral and MiniMax**: attention changes backed by ablations.
- **2026 newcomers** (Xiaomi, StepFun, LG, Arcee, Reflection): local:global hybrids with sinks or gates, Muon, frozen routers in RL, and frank stability notes. **Meituan** trains and serves 1.6T models off NVIDIA.
- **NVIDIA, Ai2 and MBZUAI**: release data, checkpoints and logs.
- **Google and Meta**: mid-size models distilled from in-house teachers.
- **Closed labs**: safety cards without sizes; Microsoft AI alone published full pretraining numbers.

## Common mistakes and misconceptions

- "The tech report tells you how to reproduce the model" → It gives the architecture and part of the recipe; data mixes, failed runs, RL environments and compute are usually missing. Plan your own ablations.
- "A 1.6T MoE costs as much to train as a 1.6T dense model" → Compute scales with **active** parameters: V4-Pro (49B active, 33T tokens) needs about $9.7 \times 10^{24}$ FLOPs, like a dense 50B.
- "If an efficient attention variant matches perplexity, it is free" → MiniMax-M2 and Mistral Large 4 lost at 128K and on agentic tasks after SFT; MiMo-V2-Flash's 128-token window with a learned sink did not. Test at long context and after post-training.
- "DeepSeek-V4 just made attention sparser" → It **compresses** KV entries (4x in CSA, 128x in HCA) and then selects sparsely in CSA; KV cache at 1M is 10% of V3.2's for Pro, 7% for Flash.
- "Hybrid thinking is a solved Qwen3 feature" → Qwen split it in July 2025; the 2026 answer is graded effort levels, each with its own training signal, merged by distillation.
- "Closed models are probably N parameters, based on price or speed" → Only Microsoft (MAI Base 2: 2.8T / 80B active) and xAI ("1.5T-scale" Grok family) gave sizes in 2026. For Claude, GPT and Gemini write "not disclosed".

## Read more

- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — the anchor design and a GPU-hour breakdown per stage.
- [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) — DeepSeek Sparse Attention by continued training and a detailed agentic-RL recipe.
- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) — CSA/HCA, mHC, Muon, OPD.
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) — hybrid thinking and the OPD-versus-RL cost table.
- [Qwen4 repository and design report](https://github.com/QwenLM/Qwen4) — Qwen3.8-Next/Qwen4 design, with negative results.
- [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653) — 2.8T MoE with KDA, Attention Residuals and nine-expert OPD.
- [The MiniMax-M2 Series](https://arxiv.org/abs/2605.26494) — sliding-window hybrid versus full attention on long-context and agent tasks.
- [Mistral Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) — model card with the report; read Section 3.
- [Muse Glimmer 30B](https://arxiv.org/abs/2610.24628) — a close published blueprint for a dense 30B model.
- [Beam Model Technical Report](https://arxiv.org/abs/2611.26358) — exact data mix with epochs, AdamC settings, mid-training budgets.
- [K2-Horizon](https://arxiv.org/abs/2611.21003) — a fully open dense 32B and same-data 36B-A4B MoE, with per-stage token counts.
- [Frontier pre-training at Microsoft AI](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/) — the one closed-lab pretraining disclosure: Muon at 2.8T, MFU, scaling laws.

## Key terms

- **System card / model card** — a short safety and deployment document; for closed models, usually without architecture.
- **Active parameters** — the parameters used per token in an MoE; training FLOPs scale with these, memory with total parameters.
- **Tokens per parameter** — training tokens / active parameters; about 20 is Chinchilla-optimal, 2026 models use hundreds to thousands.
- **MFU (model FLOPs utilization)** — achieved model FLOP/s divided by the hardware peak FLOP/s.
- **MLA (multi-head latent attention)** — caches a small shared latent per token instead of per-head keys and values.
- **DSA (DeepSeek Sparse Attention)** — a cheap indexer scores all earlier tokens and each query attends only to the top-k (2,048 in V3.2).
- **CSA / HCA** — DeepSeek-V4's compressed sparse attention (4x, then top-k) and heavily compressed attention (128x, dense).
- **Gated DeltaNet / KDA** — linear-attention layers with a fixed-size state and learned forgetting.
- **Attention sink (learned)** — a per-head softmax bias that lets a head attend to "nothing"; it makes tiny sliding windows work.
- **mHC (manifold-constrained hyper-connections)** — a residual stream widened to parallel streams mixed by a doubly stochastic matrix.
- **N-gram embedding / Engram** — a hashed lookup table of short token sequences: parameters without FLOPs.
- **Muon** — an optimizer that orthogonalizes each weight matrix's momentum update with Newton-Schulz iterations.
- **On-policy distillation (OPD)** — the student samples outputs and matches teacher probabilities on them (reverse KL); merges specialists.
- **Agentic penalty** — Mistral's name for agentic-task losses from KV-cache cuts that perplexity hides.
- **Model surgery** — changing the architecture mid-training, then training on to recover.
