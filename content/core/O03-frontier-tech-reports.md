# O03 · Frontier Tech Reports 2025-2026: What Changed

> A 30-40B model built in 2027 competes with the models described in these reports, so you must know what they did, what they hid, and which of their choices you should copy.

## Learning goals

- You can read an LLM tech report and fill a one-page "report card": architecture, data, tokens, compute, post-training, evals, and what is missing.
- You can back out training FLOPs, tokens per parameter and an approximate MFU from the numbers a report gives.
- You can tell the story of the DeepSeek line (V3 → R1 → V3.1/V3.2 → V4 → V4.1-Flash) and say what each step changed.
- You can tell the story of the Qwen line (Qwen3 → Qwen3-Next → Qwen3.5/3.6 → Qwen3.8-Next → Qwen4) and how its "thinking mode" design moved.
- You can compare the other open frontier reports (Kimi, GLM, MiniMax, gpt-oss, Llama 4 / Muse Glimmer, Gemma, OLMo, Mistral, Nemotron) on the same axes.
- You can say what closed-lab system cards disclose and what they do not, and which trends they confirm.
- You can state the December 2026 consensus for architecture, data, training, RL and inference, and find the lesson in this guide that teaches each part in depth.

## Watch first

- [A Visual Tour of Modern LLM Architectures](https://www.youtube.com/watch?v=CepbWmGie0E) — Sebastian Raschka, ~39 min (March 2026). A side-by-side walk through DeepSeek, Qwen3-Next, Kimi and Nemotron block diagrams. Watch for how few parts actually differ between models: the attention block and the MoE block.
- [The Big LLM Architecture Comparison](https://www.youtube.com/watch?v=rNlULI-zGcw) — Sebastian Raschka, ~87 min (September 2025). The 2025 baseline: MLA, MoE, norm placement, sliding windows, from DeepSeek-V3 to gpt-oss. Watch for the reasons each lab gives for its choice, not only the choice.
- [How language model post-training is done today](https://www.youtube.com/watch?v=6yIMb0K-aS4) — Nathan Lambert (Interconnects AI), ~54 min (January 2025). The post-training pipeline as it stood when R1 appeared. Watch for the SFT → preference → RL order, which the 2026 reports then change.
- [On-Policy Distillation & Using Synthetic Data in Post-Training | Post-Training Course, Lecture 7](https://www.youtube.com/watch?v=6nyJ8y8ghsE) — Nathan Lambert, ~50 min (June 2026). The method that DeepSeek-V4, Nemotron 3 Ultra and (a month later) Kimi K3 use to merge specialist models into one. Watch for why on-policy distillation gives a dense signal on the student's own mistakes.

## How to read an LLM tech report

A tech report is a lab's description of its own model: part science paper, part product launch. It chooses what to tell. Your job is to pull out the same facts from every report, so that you can compare models, and to notice what is left out.

### What to extract: the report card

Fill the same card for every report. If a field is empty, write "not disclosed". An empty field is information too.

| Field | What to write down | Where it usually is |
|---|---|---|
| Architecture | Dense or MoE; total and active parameters; layers; hidden size; attention type (GQA, MLA, sparse, linear hybrid); experts (routed, shared, active); context length; position encoding | "Architecture" section, config table, Hugging Face `config.json` |
| Data | Token count; sources; filters; synthetic share; languages; tokenizer and vocabulary size | "Pre-training data" section |
| Training | Optimizer; learning-rate schedule; batch size; precision (BF16, FP8, FP4); context-length stages; stability tricks | "Pre-training" and "Infrastructure" sections |
| Compute | GPU type and count; GPU-hours; days; cost | Often only in one sentence, or absent |
| Post-training | SFT size; preference method; RL algorithm; reward sources; distillation; thinking modes | "Post-training" section |
| Evals | Which benchmarks; which settings (tools, effort level, context strategy, harness); which baselines | Results tables |

### What is usually missing

Expect these gaps, and do not fill them with guesses:

- **The data mix.** Reports give the total token count and a few categories. They almost never give proportions per source, and never the raw data. DeepSeek-V4 gives 32T and 33T tokens but no mix proportions. Gemma 4 does not give a token count at all.
- **Failed runs and ablations at scale.** You see the final recipe. You rarely see what was tried and dropped. Mistral Large 4 is the exception that proves how much this matters (see below).
- **Exact compute and cost.** DeepSeek-V3 gave GPU-hours per stage; Mistral Large 4 gives about 4.15M GB200 GPU-hours and a 36% MFU; the gpt-oss card gives 2.1M H100-hours for gpt-oss-120b. Most others give nothing, or give only a cluster size.
- **Post-training data sizes and the RL environment list.** You get the algorithm name (GRPO, CISPO, a clipped policy gradient) and maybe a hyperparameter table. You rarely get the prompts or environments.
- **Decontamination details.** Most reports say "we decontaminated". Few say how. OLMo 3 is the exception.
- **Evaluation settings.** A score without the effort level, tool access, context strategy and harness is hard to compare.

Two more traps: a Hugging Face model card is not a tech report (Qwen3.5 has only a card and a blog), and third-party summaries often add numbers the lab never published. Cite the lab's own document, or write "reported".

### Back out compute from a report

The most useful number to compute yourself is training compute:

$$C \approx 6\,N_{\text{act}}\,D$$

where $C$ is training FLOPs, $N_{\text{act}}$ is the number of parameters used per token (all parameters for a dense model, the active parameters for an MoE), and $D$ is the number of training tokens. The factor 6 is 2 FLOPs per parameter for the forward pass (one multiply, one add) and 4 for the backward pass. The formula ignores attention FLOPs, which matter at long context, so treat it as a lower bound (see M12 for the derivation).

If the report also gives GPU-hours $H$, you can back out the achieved throughput per GPU and the model FLOPs utilization (MFU):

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

The check passes: 343 TFLOP/s per GPU is believable for a large MoE with heavy all-to-all traffic. A result of 2,000 TFLOP/s would mean the report, or your reading of it, is wrong. The habit to build: **check that a report's numbers agree with each other**.

### How to read 2026 benchmark numbers

In 2026 a score needs its settings. Four settings change scores by 10 points or more:

1. **Effort level.** DeepSeek-V4 reports "Non-think", "High" and "Max" modes, evaluated with different context windows (8K, 128K and 384K tokens). The headline numbers are usually from Max.
2. **Tools on or off.** Humanity's Last Exam (HLE) moves a lot with search and code tools: Qwen3.5-397B-A17B reports 28.7 without and 48.3 with them.
3. **Context strategy for long agent runs.** On BrowseComp, Qwen3.5 reports 69.0 with simple context folding and 78.6 with a "discard-all" strategy. Same model, different harness.
4. **Benchmark version.** Terminal-Bench 2.0, 2.1 and 4.0 are different test sets. SWE-bench Verified (80.2-80.8% for every model that reports it in DeepSeek-V4's comparison table) is saturated; SWE-bench Pro is not.

M21 teaches benchmark design and contamination. Here, the rule is simple: compare two numbers only when all four settings match.

## The DeepSeek line: V3 → R1 → V3.2 → V4

DeepSeek's reports are the most detailed in the field. If you read only one series in full, read this one.

```mermaid
flowchart LR
  V3["V3 (Dec 2024)<br/>671B-A37B MoE, MLA,<br/>aux-loss-free, MTP, FP8"] --> R1["R1 (Jan 2025)<br/>large-scale RL for reasoning"]
  R1 --> V31["V3.1 (Aug 2025)<br/>think + non-think in one model"]
  V31 --> V32["V3.2 (Dec 2025)<br/>DeepSeek Sparse Attention,<br/>agentic RL > 10% of pretrain cost"]
  V32 --> V4["V4 (Apr 2026)<br/>CSA/HCA compressed attention,<br/>mHC, Muon, 1M context, OPD"]
  V4 --> V41["V4.1-Flash (Sep 2026)<br/>multimodal, 890 B/token KV"]
```

### DeepSeek-V3 (December 2024): the anchor

V3 is the design most 2025-2026 open MoE models start from: 671B total / 37B active, 61 layers, **Multi-head Latent Attention** (MLA: keys and values are compressed into a 512-dimensional latent plus a 64-dimensional RoPE part, so the KV cache is small; see M09), a fine-grained MoE with 256 routed experts (8 active) plus 1 shared expert, **auxiliary-loss-free load balancing** (a per-expert bias steers routing instead of a loss term; see M11), **multi-token prediction** (MTP, one extra prediction depth, later reused as a speculative-decoding drafter; see M19) and FP8 mixed-precision training. It trained on 14.8T tokens for 2.788M H800 GPU-hours.

### DeepSeek-R1 (January 2025): RL makes reasoning

R1 showed that large-scale reinforcement learning with verifiable rewards (math answers, code tests) produces long chain-of-thought reasoning, first without any supervised reasoning traces (R1-Zero), then with a small cold-start SFT set (R1). It used GRPO, a PPO variant without a value network (M17), and distilled R1 traces into small dense models. The paper was later published in *Nature* (vol. 645, 2025). Its main effect on the field: an RL stage after SFT became standard, and "thinking" models became a product category.

### DeepSeek-V3.1 and V3.2 (August-December 2025): one model, sparse attention, agentic RL

**V3.1** put thinking and non-thinking modes into one model, switched by the chat template. Its long-context extension grew to 630B tokens at 32K and 209B tokens at 128K, much more than V3. It also used the UE8M0 FP8 scale format (power-of-two scales).

**V3.2** (V3.2-Exp in September, final report in December 2025) made one architecture change: **DeepSeek Sparse Attention (DSA)**. A small "lightning indexer" (few heads, ReLU-scored dot products, FP8-capable) scores every earlier token, and each query attends only to the top 2,048. The core attention cost falls from $O(L^2)$ to $O(Lk)$ with $k = 2048$; the indexer is still $O(L^2)$ but very cheap. DSA was added by **continued training**, not from scratch: about 2.1B tokens to warm up the indexer by matching dense attention, then about 944B tokens of sparse training at 128K.

V3.2's post-training is just as important. The RL budget "exceeds 10% of the pre-training cost", and the agentic RL data came from 1,827 synthesized environments plus real code and search tasks, about 85,000 prompts in total. It also documents the stability tricks that make RL on an MoE work: replay the routing chosen at sampling time ("keep routing"), reuse the sampler's top-p mask, and mask off-policy negative sequences (M17). V3.2-Speciale reached gold-medal level on IMO 2025 and IOI 2025.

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

1. **Hybrid compressed attention.** Compressed Sparse Attention (CSA) merges every $m = 4$ tokens into one KV entry and then picks the top-$k$ entries with a DSA-style indexer. Heavily Compressed Attention (HCA) merges every $m' = 128$ tokens and attends to all of them densely. Layers interleave the two, plus a 128-token sliding window for local detail. At 1M tokens, V4-Pro needs about 27% of V3.2's single-token FLOPs and 10% of its KV cache; V4-Flash about 10% and 7%. This moves the field from "sparse" to "compressed and sparse" attention (M09).
2. **mHC (manifold-constrained hyper-connections).** The residual stream is widened into $n = 4$ parallel streams mixed by a learned matrix constrained to be doubly stochastic (rows and columns sum to 1, enforced by 20 Sinkhorn iterations), so the identity path survives through depth (M04).
3. **Muon** for most weight matrices, with the update rescaled to an RMS of 0.18 so that AdamW learning rates carry over; AdamW stays on embeddings, the output head, RMSNorm weights and mHC biases and gates (M02).

Other details worth copying: context grows inside pretraining (4K → 16K → 64K → 1M); document masking across packed sequences; "anticipatory routing" and SwiGLU clamping for loss-spike recovery; FP4 (MXFP4) quantization-aware training of routed expert weights in post-training (M18).

Post-training changed shape. V3.2 ran one mixed RL stage. V4 trains **specialists** (math, code, agents, instruction following...), each with SFT then GRPO, and then distills more than ten specialist teachers into one student by **on-policy distillation**: the student samples, and its loss is the reverse KL to the teachers on its own samples, computed over the full vocabulary (M15). Thinking effort became graded: Non-think, Think High and Think Max, evaluated with context windows of 8K, 128K and 384K tokens; the API exposed low / high / max when V4-Pro became generally available (August 2026). Preferences are handled inside RL by a generative reward model (the actor itself judges, with rubrics), not by a separate scalar reward model. The authors place V4-Pro-Max "approximately 3 to 6 months" behind the closed frontier.

### After V4: V4.1-Flash, DSpark and DSec

- **DeepSeek-V4.1-Flash** (report 17 September 2026): the line goes natively multimodal (45T multimodal pretraining tokens, 552B backbone parameters). A "Causal Encoder-Decoder" activates 16B parameters per token in decode but only 8B in prefill. A new attention variant (CSA2) with cross-layer KV reuse and an FP4 KV cache brings the always-in-GPU-memory KV footprint to **890 bytes per token**, about a quarter of V4-Flash. The newest checkpoint, DeepSeek-V4.1-Flash-1214 (14 December 2026), adds parallel tool calls.
- **DSpark** (July 2026): a speculative-decoding method with a parallel drafter; in V4 serving it raised per-user generation speed by 60-85% for V4-Flash and 57-78% for V4-Pro over the MTP-1 baseline, at matched throughput (M19).
- **DSec** (September 2026): the sandbox platform behind agentic RL: over 380,000 concurrent sandboxes and about 3 million per day in production. RL infrastructure is now a distributed-systems project of its own (M13, M17).

As of 2026-12-18 there is **no primary source** for a DeepSeek-R2, a V4.1-Pro or a "V5". Do not describe them.

### Worked example: KV cache per token across generations

The KV cache (M18) decides how many long requests fit on a GPU. Compare bytes per token, all in BF16 (2 bytes) unless noted:

- **A dense GQA 32B** (64 layers, 8 KV heads, head dimension 128): $2 \times 64 \times 8 \times 128 \times 2 = 262{,}144$ bytes = 256 KiB per token. The first 2 is for K and V.
- **DeepSeek-V3 MLA** (61 layers, one 512 + 64 = 576-dimensional latent per layer): $61 \times 576 \times 2 = 70{,}272$ bytes ≈ 68.6 KiB per token.
- **Qwen3.5-397B-A17B** (only 15 of 60 layers use full attention, 2 KV heads, head dimension 256; the 45 Gated DeltaNet layers keep a fixed-size state instead of a cache): $15 \times 2 \times 2 \times 256 \times 2 = 30{,}720$ bytes = 30 KiB per token.
- **DeepSeek-V4.1-Flash** (CSA2, FP4 KV, cross-layer reuse): 890 bytes per token, as reported.

At a 128K-token context (131,072 tokens), one sequence needs 32 GiB for the GQA model, 8.6 GiB with MLA, 3.75 GiB for Qwen3.5 and about 0.11 GiB for V4.1-Flash. The GQA-to-V4.1 ratio is about 295x. This is why 1M-token context became a default in 2026: the architecture made it cheap.

## The Qwen line: Qwen3 → Qwen3-Next → Qwen3.5 → Qwen4

### Qwen3 (May 2025)

The Qwen3 report covers six dense models (0.6B to 32B) and two MoE models (30B-A3B and 235B-A22B), all Apache 2.0. Pretraining used 36T tokens in 119 languages and dialects, in three stages: over 30T tokens at 4K context, about 5T reasoning-heavy tokens with faster learning-rate decay, then hundreds of billions of tokens at 32K. The architecture is the plain 2025 recipe: GQA, RoPE, SwiGLU, RMSNorm pre-norm, and QK-norm. Qwen3-32B is still the most copied dense reference at the learner's target size (O02).

Two post-training ideas from Qwen3 matter. First, **hybrid thinking**: one model with a thinking mode and a non-thinking mode, switched by `/think` and `/no_think` flags, with a thinking budget. Second, small models were trained by **strong-to-weak distillation** from the big ones instead of their own RL. The report's table shows on-policy distillation beat RL for Qwen3-8B at about one tenth of the GPU-hours (1,800 versus 17,920), a result that later shaped every 2026 pipeline (M15).

### Hybrid thinking: on, split, then effort levels

The "one model or two" question went back and forth:

1. **Hybrid** (Qwen3, May 2025): one model, thinking on or off.
2. **Split** (Qwen3-2507, July 2025): Qwen released separate Instruct and Thinking models, because one model doing both cost quality.
3. **One model with graded effort** (2026): DeepSeek-V4 (Non-think / High / Max), Kimi K3 (low / high / max), Qwen3.8-27B (`reasoning_effort` xhigh / medium / low), Mistral Large 4 (high / medium / low). What made one model work again: give each effort level its own training signal, then distill them into one student. Kimi K3 trains a separate RL expert per effort level and merges all nine experts by multi-teacher on-policy distillation; DeepSeek-V4 gives each mode its own context window and length budget; Mistral Large 4 distills from teacher checkpoints of different verbosity.

A related template issue: keeping earlier reasoning in the context. MiniMax found that dropping reasoning between tool calls hurt agents; DeepSeek keeps it within a tool loop and Qwen3.8 by default (`preserve_thinking`). The serving template must match what RL saw (M15, M17).

### Qwen3-Next and gated attention (2025)

**Qwen3-Next-80B-A3B** (September 2025) was the experiment that became the main line: 80B total, about 3B active, 512 experts with 10 routed + 1 shared, MTP, a 262K-token native context, and a **3:1 hybrid** of Gated DeltaNet layers (a linear-attention layer with a fixed-size state, M09) and full-attention layers. It trained on a 15T-token subset of Qwen3's corpus at about 9.3% of Qwen3-32B's compute.

Its full-attention layers use **gated attention**: a head-specific sigmoid gate on the attention output, $o' = o \odot \sigma(x W_g)$, where $o$ is the attention output, $x$ the layer input, $W_g$ a learned matrix and $\sigma$ the sigmoid. The gate adds a cheap non-linearity and removes the "attention sink" (the habit of dumping attention on the first token). The gated-attention paper won a NeurIPS 2025 best paper award.

### Qwen3.5 and Qwen3.6 (2026): hybrid becomes the main line

Qwen3.5 (February 2026) made the Qwen3-Next layout the flagship and made it natively multimodal. The model card for Qwen3.5-397B-A17B gives 60 layers, hidden size 4,096, the layout 15 × (3 × Gated DeltaNet + 1 × gated attention), each followed by an MoE layer; 512 experts with 10 routed + 1 shared; gated attention with 32 query heads, 2 KV heads, head dimension 256 and RoPE on only 64 of those dimensions (partial RoPE); a vocabulary of about 250K entries (248,320 after padding; up from about 150K); 262K native context, extensible to about 1M. Languages grew from 119 to 201. Qwen3.6-35B-A3B (April 2026) is the small version of the same layout.

There is **no Qwen3.5 text-model technical report**. The numbers come from model cards, the release blog and the Qwen3.5-Omni report. This is a common situation in 2026: read the card, and say which source a number came from.

### Qwen3.8-Next design report and Qwen4 (August-December 2026)

The Qwen4 repository ships a design report, "On the Design of Qwen3.8-Next Architecture", about Qwen3.8-Flash-Next (125B total, 6B active, plus 51B parameters of N-gram embedding tables held in host memory). Its four components:

1. **Gated DeltaNet + Qwen Sparse Attention (QSA)** at 3:1; QSA is Qwen's DSA-style sparse attention with a compressed block-level indexer.
2. **Gated Residual**: the residual stream widened to 4 branches read through a gate, Qwen's answer to DeepSeek's mHC.
3. **An N-gram embedding layer** at layer 2: a large hashed lookup table of bigrams and trigrams that adds parameters without adding FLOPs, the same idea as DeepSeek's Engram paper (M11).
4. **Muon** with 8 Newton-Schulz steps.

The report also has useful negative results: a batch-size warm-up gave no gain and cost 18.8% more optimizer steps; NoPE (no position encoding) in the full-attention layers looked equal in pretraining but caused more endless generation after post-training, so they kept RoPE.

**Qwen4-35B-A3B** (Hugging Face, December 2026) is the open model with this design. Its model card gives 35B total and 3B active, plus 20B of N-gram embeddings (a 10M-entry bigram/trigram vocabulary at layer 2) and a 2B MTP module; 40 layers, hidden size 2,048, layout 10 × (3 × Gated DeltaNet + 1 × QSA), QSA with 16 query heads and 2 KV heads and an indexer budget of 512 blocks (2,048 tokens), 256 experts with 8 routed + 1 shared, a 4-branch gated residual, and a **1,048,576-token native context**, under Apache 2.0. The README says it shares its architecture with a flagship Qwen4-Max, for which no numbers are published.

A dense sibling matters for your target size: **Qwen3.8-27B** (August 2026) is a dense 27B model with the same 3:1 Gated DeltaNet : gated-attention layout (64 layers, hidden size 5,120, 262K native context), `reasoning_effort` levels and `preserve_thinking` on by default. It has a model card but no tech report.

## Other open frontier reports

### Moonshot Kimi: K2 to K3

- **Kimi K2** (July 2025): 1.04T total / 32B active, MLA, 384 experts with 8 active + 1 shared, trained on 15.5T tokens with **MuonClip** (Muon plus "QK-clip", which rescales query and key weights when attention logits grow too large) "with zero loss spike". It also showed that rephrasing knowledge-heavy text beats repeating it for multiple epochs (D08).
- **Kimi K2 Thinking** (November 2025): INT4 weight-only quantization-aware training of the MoE weights during post-training, about 2x faster generation, 200-300 sequential tool calls.
- **Kimi Linear** (October 2025): 48B / 3B active, Kimi Delta Attention (a finer-gated Gated DeltaNet) at 3:1 with MLA; up to 75% less KV cache and up to 6x decode throughput at 1M tokens (authors' claims).
- **Kimi K2.5** (January 2026; report February 2026): K2 continued on about 15T mixed vision and text tokens; Parallel-Agent RL that trains an orchestrator to split work across sub-agents.
- **Kimi K3** (July 2026): 2.8T total / 104B active, Kimi Delta Attention + gated MLA at 3:1, **Attention Residuals** (each layer attends over earlier layers' outputs instead of summing them), a latent MoE (experts in a 3,584-dimensional latent) with 896 routed experts, 16 active and 2 shared, per-head Muon, MXFP4 expert weights by quantization-aware training, 1M context reached in the cooldown. Post-training: nine RL experts (3 domains × 3 effort levels) merged by multi-teacher on-policy distillation. The authors claim about 2.5x K2's scaling efficiency and say K3 still trails the best closed models. The total pretraining token count is not stated.

### Zhipu GLM-4.5 and GLM-5

- **GLM-4.5** (July 2025; report August 2025): 355B / 32B active (Air: 106B), about 23T tokens, hybrid thinking.
- **GLM-5** (February 2026): 744B / 40B active, 80 layers (fewer layers to cut expert-parallel communication), MLA, **DSA added by continued pretraining** (about 20B tokens of sparse adaptation, versus about 944B for DeepSeek-V3.2), 3 MTP layers with shared weights, Muon, and the asynchronous RL framework *slime* with "token-in-token-out" (the trainer receives token IDs from the inference engine, never re-tokenized text). The paper gives 28.5T tokens in total: a 27T-token pretraining corpus plus about 1.55T tokens of mid-training in context stages 32K (1T tokens) → 128K (500B) → 200K (50B).

### MiniMax: M1, M2 and the return to full attention

- **MiniMax-M1** (June 2025): 456B / 45.9B active, a "lightning attention" (linear) hybrid with 1M context, and the CISPO RL algorithm (M17). The full RL run took 512 H800 GPUs for about 3 weeks, at a reported $534,700.
- **MiniMax-M2 series report** (May 2026): M2 is 229.9B / 9.8B active, 62 layers, and **full GQA attention in every layer**. The report explains why they left the hybrid. A sliding-window hybrid matched full attention on short benchmarks (MMLU 85.6 vs 85.5) but lost badly at long context (RULER-128K CWE 72.0 vs 90.0) and after SFT on agentic tasks (SWE-bench Verified 50.2 vs 54.7; τ²-Bench telecom 21.0 vs 32.5). Pretraining used 29.2T tokens (19.9T at constant learning rate plus 9.3T in the decay).
- **MiniMax Sparse Attention** (MSA, June 2026, in MiniMax-M3) and **MSA2** (December 2026): their next answer, a block-sparse attention with a light indexer. MSA2 is designed for high arithmetic intensity on GPUs and is used in every attention layer of MiniMax-M4 (2.74T total / 66B active).

### OpenAI gpt-oss

gpt-oss-120b (117B / 5.1B active, 36 layers, 128 experts with top-4) and gpt-oss-20b (21B / 3.6B active) were released in August 2025 under Apache 2.0, with a model card on arXiv. Notable choices: attention layers alternate between dense and a 128-token banded sliding window; each head has a learned bias in the softmax denominator (a learned "attention sink"); MoE weights ship in MXFP4 so that the 120b model fits on one 80 GB GPU; post-training is described only in outline ("large-scale distillation and reinforcement learning" in the abstract, "similar CoT RL techniques as OpenAI o3" in the body). It was OpenAI's first open-weight LLM since GPT-2, and the card says almost nothing about data.

### Meta: Llama 4 and Muse Glimmer 30B

**Llama 4** (April 2025) came as a blog post, not a full report: Scout (109B / 17B active, 16 experts, 10M-token context), Maverick (400B / 17B active, 128 routed + 1 shared), and a preview of Behemoth (about 2T / 288B active). More than 30T tokens; iRoPE (layers without position encoding interleaved with RoPE layers); FP8 training of Behemoth at 390 TFLOP/s per GPU on 32K GPUs. Its launch also became an evaluation lesson: the LMArena score Meta first showed came from an experimental chat-tuned variant, not the released model (M21).

**Muse Glimmer 30B** (released August 2026, report October 2026, Meta Superintelligence Labs, Apache 2.0) is the closest published blueprint to this guide's target: a **dense** 29.6B model (about 27.8B in the language model plus a 1.8B image encoder), 52 layers, hidden size 6,656, 32 query heads and 2 KV heads (GQA 16:1), head dimension 128, SwiGLU 19,968, gated attention, a repeating [local, local, local, global] pattern with a 2,048-token window, RoPE (θ = 500,000) only in local layers and no position encoding in global layers. It was pretrained by **logit distillation** from the larger Muse Spark (KL to the teacher's top-256 logits for 95% of training, then ordinary cross-entropy for the last 5%), and ships a DFlash block-diffusion drafter for speculative decoding (M19).

Worked example: its KV cache at 128K tokens. Global layers: 13 layers × 2 (K, V) × 2 heads × 128 × 2 bytes = 13,312 bytes per token, times 131,072 tokens = 1.63 GiB. Local layers keep only 2,048 tokens: 39 × 1,024 bytes × 2,048 ≈ 78 MiB. Total ≈ 1.70 GiB, against 6.5 GiB if all 52 layers were global. The 3:1 local:global split cut KV memory by almost 4x.

### Google Gemma 3 and Gemma 4

- **Gemma 3** (March 2025): 1B to 27B dense; 5:1 local:global attention with a 1,024-token window; 128K context; QK-norm instead of logit soft-capping; 27B trained on 14T tokens; distillation from a larger teacher using 256 sampled logits per token.
- **Gemma 4** (models April 2026, report July 2026): dense E2B, E4B, an encoder-free 12B (raw image patches and audio go straight into the transformer), a **31B dense** (30.7B, 60 layers) and a 26B-A4B MoE (25.2B total, 3.8B active); local:global attention with a 512- or 1,024-token window and the last layer always global; global layers share one tensor for keys and values ("unified K and V") and use proportional RoPE; up to 256K context; a thinking mode switched on by `<|think|>` in the system prompt. The report does not give the token count, and says only that post-training is "similar" to Gemma 3. Do not claim it uses RL or on-policy distillation.

### Ai2 OLMo 3 and Olmo Hybrid

**OLMo 3** (November-December 2025) is the most transparent recipe at 32B: data, code, checkpoints and logs are all public. 7B and 32B dense; sliding-window attention (window 4,096) on 3 of every 4 layers; a Dolma 3 pretraining mix of about 5.9T tokens (the 7B saw all of it; the 32B run was stopped at 5.5T); Dolmino mid-training (100B tokens); Longmino long-context extension to 65K (100B tokens for the 32B). Olmo 3 Think 32B took about 56 days on 1,024 H100s, about $2.75M at $2 per GPU-hour, the best public cost anchor for a 32B model (O02). **Olmo Hybrid** (April 2026) replaced the sliding-window layers with Gated DeltaNet at 3:1 and beat Olmo 3 7B, the cleanest controlled hybrid-versus-transformer comparison so far.

### Mistral Large 3 and Large 4

**Mistral Large 3** (December 2025): 675B / 41B active, 256K context, Apache 2.0, trained on 3,000 H200 GPUs; there is no full tech report, only the release post and model card.

**Mistral Large 4** (2026 technical report on Hugging Face): about 1T total and 52B active (49B without embeddings and output layer), 128 routed experts with 4 active + 1 shared, 1M context, pretrained on 3,840 GB200 GPUs. Its Section 3 is the most valuable negative result of the year, titled "Agentic penalty on architecture". The original design used MLA with 1 full-attention layer in 4, 512-token sliding windows elsewhere, cross-layer KV sharing (CLA) and YOCO (second-half layers reuse the first half's KV cache). Together these cut the KV cache **16x**, and early ablations showed negligible perplexity loss. But short SFT runs on intermediate checkpoints showed poor agentic scores, worst on long-context tasks (SWE-bench, BrowseComp). Before the second pretraining phase they did **model surgery**: removed the sliding windows and CLA (kept YOCO) to get an (almost) full-attention model, trained on, and later converted to DSA (about 15.1B tokens of indexer warm-up by KL distillation, then 198B tokens of joint sparse training). Lesson: *models with the same language-modeling loss can differ a lot on agentic tasks.* Post-training: multi-teacher distillation from checkpoints of different verbosity gives high / medium / low effort. Serving: calibrated NVFP4 quantization brings the checkpoint to 606 GB, on four GB300 GPUs. License: a modified-MIT "Mistral Ecosystem Open-Weight License", not Apache 2.0.

### NVIDIA Nemotron 3

The Nemotron 3 family (December 2025 to October 2026) is a hybrid of **Mamba-2** layers (a state-space sequence mixer, M09), a few attention layers, and MoE, with up to 1M context, and NVIDIA releases most data and recipes.

- **Nemotron 3 Nano** (30B-A3B, December 2025): 25T tokens.
- **Nemotron 3 Super** (120B / 12B active, March 2026; report April 2026): the first Nemotron 3 model **pretrained in NVFP4** (4-bit floating point with fine-grained scales) on 25T tokens, with a list of layers kept in BF16; **LatentMoE**, where experts work in a smaller latent dimension to cut all-to-all traffic; 2 MTP layers for speculative decoding.
- **Nemotron 3 Ultra** (550B / 55B active, June 2026): 20T text tokens in NVFP4, SFT + RL + multi-teacher on-policy distillation (MOPD).
- **Nemotron 3.5 Super and Lightning** (October 2026): Super (120B / 12B active) becomes multimodal through specialist teachers plus MOPD; Lightning is a text-only 30B / 3B-active model.

### Side by side: the numbers

Training compute from $C = 6 N_{\text{act}} D$ for models whose reports give both numbers (rounded):

| Model (date) | Total / active | Tokens | $C$ (FLOPs) | Tokens per active param |
|---|---|---|---|---|
| DeepSeek-V3 (Dec 2024) | 671B / 37B | 14.8T | $3.3 \times 10^{24}$ | 400 |
| Qwen3-235B-A22B (May 2025) | 235B / 22B | 36T | $4.8 \times 10^{24}$ | 1,636 |
| Kimi K2 (Jul 2025) | 1.04T / 32B | 15.5T | $3.0 \times 10^{24}$ | 484 |
| OLMo 3 32B (Nov 2025) | 32B dense | ~5.7T (5.5T + 0.2T mid/long) | $1.1 \times 10^{24}$ | 178 |
| GLM-5 (Feb 2026) | 744B / 40B | 28.5T | $6.8 \times 10^{24}$ | 712 |
| Nemotron 3 Super (Mar 2026) | 120B / 12B | 25T | $1.8 \times 10^{24}$ | 2,083 |
| DeepSeek-V4-Flash (Apr 2026) | 284B / 13B | 32T | $2.5 \times 10^{24}$ | 2,462 |
| DeepSeek-V4-Pro (Apr 2026) | 1.6T / 49B | 33T | $9.7 \times 10^{24}$ | 673 |
| MiniMax-M2 (May 2026) | 229.9B / 9.8B | 29.2T | $1.7 \times 10^{24}$ | 2,980 |

Two patterns: token counts converged on 15-36T (25-33T typical in 2026), and training compute sits in a narrow band of about $1$-$10 \times 10^{24}$ FLOPs. A dense 32B on 15T tokens ($2.9 \times 10^{24}$, see O02) is inside that band.

## What closed labs disclose

Closed labs publish **system cards** (Anthropic, OpenAI) or **model cards** (Google): safety and deployment documents, not tech reports.

### Anthropic, OpenAI and Google

- **Anthropic** publishes a system card for each Claude model (2026: from Opus 4.6 in February to Fable 5.2 and Mythos 5.2 in November). The cards give training-data sources in general terms (public web, public and private datasets, opted-in user data, synthetic data), the knowledge cutoff, "adaptive thinking" with effort levels, safety and alignment evaluations (including evaluation awareness and interpretability audits), reward-hacking classifiers run over RL episodes during training, and capability-threshold decisions. They give **no architecture, parameter count, token count or RL algorithm**.
- **OpenAI** publishes cards on its Deployment Safety Hub (2026 examples: GPT-5.5, the GPT-5.6 preview, GPT-6 Astra, GPT-6.2, and GPT-6.3 Astra on 11 December). They cover preparedness evaluations (bio, cyber, self-improvement), safeguards such as classifiers that can intervene during generation, and chain-of-thought monitoring. GPT-6 Astra (September 2026) is OpenAI's first model at the **Critical** cyber level of its Preparedness Framework. **No architecture details.** The only architecture OpenAI disclosed in this period is gpt-oss's.
- **Google DeepMind**: the Gemini 3 Pro model card (November 2025) states a **sparse mixture-of-experts transformer** trained on TPUs with JAX and Pathways, says RL used multi-step reasoning and theorem-proving data, and lists data categories and processing steps. No sizes. Later cards (Gemini 3.1 to 3.8, and the Gemini 4 Argon, Carbon, Hydrogen and Neon cards of October-November 2026) follow the same pattern or refer back to earlier cards for architecture.

### What the cards confirm

The cards confirm the open-report trends:

- **Sparse MoE at the frontier** (Gemini states it outright).
- **RL-trained long reasoning with graded effort levels**: all three labs ship effort or "thinking level" controls.
- **Synthetic data and data filtering** (dedup, quality and safety classifiers) as standard parts of pretraining.
- **Agentic RL and its risks**: reward-hacking classifiers over RL episodes, chain-of-thought monitoring, and formal capability thresholds now being crossed for cyber and bio (OpenAI "Critical" cyber for GPT-6 Astra; Anthropic treats Opus 5.5 as having "CB-1" chemical and biological capabilities, but not CB-2).

The rule: never infer a closed model's size from rumors or API prices. If the card does not say it, write "not disclosed".

## Trend summary, December 2026

Each row is a default for a 30-40B model, with the lesson that teaches it.

### Architecture

| Trend | Evidence | Lesson |
|---|---|---|
| Fine-grained MoE, 1-2 shared experts, bias-based (auxiliary-loss-free) balancing; very high expert counts | DeepSeek V3/V4, Qwen3.5 (512), Kimi K3 (896, 16 active) | M11 |
| Long-context attention is sparse (DSA, QSA), compressed (CSA/HCA) or a linear hybrid (Gated DeltaNet, KDA, Mamba-2) at about 3:1 | V3.2, V4, GLM-5, Qwen3.5-Qwen4, Kimi Linear/K3, Nemotron 3 | M09 |
| Do not pick an attention layout on short-context perplexity: check 128K and agentic tasks after SFT | MiniMax-M2, Mistral Large 4 | M09, M21 |
| Gated attention and QK-norm (or normalized queries and keys) as default stabilizers | Qwen3-Next onward, Muse Glimmer, V4 | M06, M10 |
| Widened or learned residual streams | DeepSeek mHC, Qwen Gated Residual, Kimi Attention Residuals | M04 |
| Conditional memory: N-gram embedding tables as a second sparsity axis | DeepSeek Engram, Qwen3.8-Next and Qwen4 | M11 |
| MTP heads, reused as speculative drafters | V3/V4, GLM-5, Qwen3-Next+, Nemotron 3 | M19 |

### Data

| Trend | Evidence | Lesson |
|---|---|---|
| 25-36T pretraining tokens; context grows inside pretraining | V4 (4K → 1M), Qwen3 (36T), GLM-5, MiniMax-M2 | M12, D09 |
| Rephrasing and synthetic data instead of more epochs | Kimi K2, Nemotron-CC v2.1 | D08 |
| Filter templated and model-generated web text | DeepSeek-V4, GLM-5 | D03, D05 |
| Native multimodal pretraining in the main line | Qwen3.5, Kimi K2.5, V4.1-Flash, Gemma 4 | D06, M20 |
| Agentic data: thousands of executable environments with verified tests | V3.2 (1,827 environments), GLM-5 (10K+ SWE), Mistral Large 4 | D12 |

### Pretraining and numerics

| Trend | Evidence | Lesson |
|---|---|---|
| Muon for matrix weights, AdamW for embeddings, head, norms and gates | V4, Kimi K2/K3, GLM-5, Qwen3.8/Qwen4 | M02 |
| FP8 is the default; FP4 in production (NVFP4 pretraining, FP4/INT4 QAT of experts) | Nemotron 3 Super, V4, Kimi K2 Thinking/K3, GLM-5 | M12, M18 |
| Distillation pretraining from a larger in-house teacher | Gemma 3, Muse Glimmer | M12, M15 |

### Post-training and RL

| Trend | Evidence | Lesson |
|---|---|---|
| Short SFT, then specialist RL, then multi-teacher on-policy distillation into one model (superseding weight merging of specialists) | DeepSeek-V4, Kimi K3, Nemotron 3 Ultra / 3.5 Super, GLM-5 (cross-stage) | M15, M17 |
| RL budget of 10% or more of pretraining (V3.2); agentic RL with persistent sandboxes as the main workload | V3.2, V4 (DSec), Qwen3.5, MiniMax-M2 (Forge), Kimi K3 | M17 |
| Preferences handled by generative reward models with rubrics inside RL, not offline DPO | V3.2, V4, GLM-5, Kimi K3 | M16 |
| Train-inference mismatch is the main RL stability problem: routing replay, masking, unified precision | V3.2, GLM-5, Kimi K3 | M17 |
| One model, graded effort levels | V4, K3, Qwen3.8, Mistral Large 4, closed models | M17 |

### Inference

| Trend | Evidence | Lesson |
|---|---|---|
| KV cache below 1 KiB per token at the frontier; 1M context as standard | V4.1-Flash (890 B), Qwen4 (1,048,576 native) | M18, M08 |
| Speculative decoding beyond MTP-1: EAGLE-3, block-diffusion drafters, DSpark | Muse Glimmer (DFlash), V4 serving | M19 |
| Low-bit serving formats are trained for, not added after | MXFP4 gpt-oss and V4 experts, NVFP4 Mistral Large 4 | M18 |

### What this means for a 30-40B build

Three published blueprints match your size: **Qwen3-32B** (plain dense, safest), **Muse Glimmer 30B** (dense, 3:1 local:global, distillation pretraining) and **Qwen4-35B-A3B** (hybrid MoE with N-gram memory). OLMo 3 32B adds an open data pipeline and a cost anchor. O02 turns this into a plan: a dense ~32B first model, adopting 2026 ideas one at a time, each with an ablation.

## How frontier labs do it

- **DeepSeek** (V3, R1 in *Nature*, V3.2, V4, plus mHC, Engram, DSpark, DSec): change one or two things per release, add new attention by continued pretraining, publish the infrastructure.
- **Qwen**: many sizes, fast; model cards first, reports later or never (no Qwen3.5 text report); the Qwen3.8-Next design report gives honest negative results.
- **Moonshot (Kimi)**: scale (K2 1T, K3 2.8T) and optimizer work (MuonClip, per-head Muon); quantization-aware training of low-bit experts for serving.
- **Zhipu (GLM-5)** and **Mistral (Large 4)**: adopted DeepSeek Sparse Attention by continued training; Mistral documented the "agentic penalty" and fixed it by model surgery between pretraining phases.
- **MiniMax**: linear hybrid (M1) → full attention (M2) → block-sparse attention (MSA in M3, hardware-aware MSA2 in M4), each move backed by ablations.
- **NVIDIA (Nemotron 3)** and **Ai2 (OLMo 3)**: release data and recipes, not only weights; NVIDIA ran 25T-token NVFP4 pretraining.
- **Google (Gemma)** and **Meta (Muse Glimmer)**: mid-size models pretrained by distillation from larger in-house teachers.
- **Closed labs**: safety-focused system and model cards; only Google states an architecture class (sparse MoE).

## Common mistakes and misconceptions

- "The tech report tells you how to reproduce the model" → It tells you the architecture and part of the recipe. Data mixes, failed runs, RL environments and exact compute are usually missing. Plan to rediscover them with your own ablations.
- "An MoE with 1.6T parameters costs as much to train as a 1.6T dense model" → Training compute scales with **active** parameters: $6 N_{\text{act}} D$. V4-Pro (49B active, 33T tokens) needs about $9.7 \times 10^{24}$ FLOPs, the same order as a dense 50B model on 33T tokens.
- "If an efficient attention variant matches perplexity, it is free" → MiniMax-M2 and Mistral Large 4 both found equal short-context quality but large losses at 128K and on agentic tasks after SFT. Test at long context and after post-training.
- "DeepSeek-V4 just made attention sparser" → It **compresses** KV entries (4x in CSA, 128x in HCA) and then selects sparsely in CSA; KV cache at 1M is 10% of V3.2's for Pro, 7% for Flash.
- "Hybrid thinking is a solved Qwen3 feature" → Qwen split it into two models in July 2025; the 2026 answer is one model with graded effort levels, each given its own training signal (per-level experts, teachers or length budgets) and merged by distillation.
- "A model card number and a tech report number are equally reliable" → Cards are short and sometimes updated; reports explain how a number was measured. Qwen3.5 has only a card; say so when you cite it.
- "Closed models are probably N parameters, based on price or speed" → No closed lab disclosed parameter counts in 2025-2026. Write "not disclosed".
- "Benchmark scores from two reports can be compared directly" → Only if effort level, tool access, context strategy, harness and benchmark version match.

## Read more

- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — the anchor design (MLA, aux-loss-free MoE, MTP, FP8) and the clearest GPU-hour breakdown per training stage.
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948) — RL for reasoning; arXiv v2 (January 2026) carries the *Nature* journal reference.
- [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) — DeepSeek Sparse Attention by continued training and the most detailed open agentic-RL recipe.
- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) — the most detailed frontier report of 2026: CSA/HCA, mHC, Muon, OPD.
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) — the dense and MoE family, hybrid thinking and the OPD-versus-RL cost table.
- [Qwen4 repository and design report](https://github.com/QwenLM/Qwen4) — Qwen3.8-Next/Qwen4 design: GDN + QSA, Gated Residual, N-gram embeddings, Muon.
- [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653) — 2.8T MoE with KDA, Attention Residuals and nine-expert OPD.
- [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763) — DSA outside DeepSeek, Muon at 744B, async agentic RL.
- [The MiniMax-M2 Series](https://arxiv.org/abs/2605.26494) — the clearest ablation of sliding-window hybrid versus full attention on long-context and agent tasks.
- [Mistral Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) — model card with the technical report; read Section 3, "Agentic penalty on architecture".
- [Muse Glimmer 30B](https://arxiv.org/abs/2610.24628) — the closest published blueprint to a dense 30B frontier model.
- [Olmo 3](https://arxiv.org/abs/2512.13961) — the fully open 32B recipe with data, decontamination and cost.

## Key terms

- **Tech report** — a lab's own technical description of a model: architecture, data, training, post-training and evals, with chosen omissions.
- **System card / model card** — a short deployment document, mostly about safety and intended use; for closed models, usually without architecture details.
- **Active parameters** — the parameters used per token in an MoE; training FLOPs scale with these, memory with total parameters.
- **Tokens per parameter** — training tokens divided by (active) parameters; about 20 is Chinchilla-optimal, 2026 models use hundreds to thousands.
- **MFU (model FLOPs utilization)** — achieved model FLOP/s divided by the hardware peak FLOP/s.
- **MLA (multi-head latent attention)** — attention that caches a small shared latent per token instead of full per-head keys and values.
- **DSA (DeepSeek Sparse Attention)** — a cheap indexer scores all earlier tokens and each query attends only to the top-k (2,048 in V3.2).
- **CSA / HCA** — DeepSeek-V4's compressed sparse attention (compress 4x, then top-k) and heavily compressed attention (compress 128x, dense).
- **Gated DeltaNet / KDA** — linear-attention layers with a fixed-size state and learned forgetting; used 3:1 with full or sparse attention in Qwen and Kimi hybrids.
- **mHC (manifold-constrained hyper-connections)** — a residual stream widened to several parallel streams mixed by a doubly stochastic matrix.
- **N-gram embedding / Engram** — a large hashed lookup table of short token sequences that adds parameters without adding FLOPs.
- **Muon** — an optimizer that orthogonalizes the momentum update of each weight matrix with Newton-Schulz iterations.
- **On-policy distillation (OPD)** — the student samples its own outputs and is trained to match teacher probabilities on them (reverse KL); used to merge specialists.
- **Effort level** — a user-selectable reasoning budget (for example low / high / max) in a single model.
- **Agentic penalty** — Mistral's name for the loss in agentic task quality caused by aggressive KV-cache compression that perplexity does not reveal.
- **Model surgery** — changing a model's architecture partway through training (for example sliding-window to full attention, as Mistral did between pretraining phases) and continuing training to recover.
