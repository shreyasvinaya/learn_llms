# O01 · The Big Picture: How a Frontier LLM Is Built

> Before you spend millions of GPU-hours on a 30-40B model, you need a map: which stage changes what in the model, where the compute and the people go, and which mistakes are cheap to fix and which are not.

## Learning goals

- You can name the stages of the modern LLM lifecycle in order (data, tokenizer, pretraining, mid-training, SFT, preference optimization, RL, evaluation, serving) and say what each one changes in the model.
- You can estimate the compute of each stage with $C \approx 6ND$ and explain why pretraining dominates the bill for most models, while RL post-training is growing fast.
- You can explain the difference between a base model, an instruct model and a reasoning model, and how a single checkpoint family (for example OLMo 3 Base / Instruct / Think) is produced from one pretraining run.
- You can describe the 2025-2026 frontier landscape: which labs publish weights, which publish data and code too, and what that means for you as a builder.
- You can do back-of-envelope numbers for a 32B model: Chinchilla-optimal tokens, training FLOPs, GPU-hours, weight memory and KV-cache size.
- You can plan your own path through this guide: the two streams, the study order, and how to use quizzes and labs.

## Watch first

- **Core:** [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) — Andrej Karpathy, ~3 h 31 min. The best single walk through the whole lifecycle. Watch for how he separates "base model = internet document simulator" from "assistant = SFT + RL on top".
- [[1hr Talk] Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) — Andrej Karpathy, ~60 min. Shorter and older (2023) but the clearest mental model of "pretraining is expensive compression, fine-tuning is cheap alignment". Watch the cost numbers and the two-stage picture.
- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 1: Overview and Tokenization](https://www.youtube.com/watch?v=SQ3fZ1sAqXI) — Percy Liang, Stanford Online, ~1 h 19 min. Watch the first half for the course map; it is close to this guide's map.
- [How language model post-training is done today](https://www.youtube.com/watch?v=6yIMb0K-aS4) — Nathan Lambert (Interconnects AI), ~54 min. Watch for the SFT → preference tuning → RL with verifiable rewards pipeline from the Tülu 3 / OLMo team.
- [Olmo 3: State-of-the-art in fully open models with Kyle Lo, Lead Research Scientist, (AI2)](https://www.youtube.com/watch?v=s55DtDXbsxY) — Kyle Lo (Ai2), NSF-Simons AI Institute for Cosmic Origins, ~28 min. Watch for the idea of a "model flow": every stage, dataset and checkpoint of a 32B model released in the open.

## The lifecycle in one picture

A frontier LLM is not "a transformer trained on the internet". It is a pipeline of about nine stages. Each stage takes the previous checkpoint (or dataset) and changes one thing. Know *what each stage changes* and most design debates become easy to place.

```mermaid
flowchart LR
    A[Raw data<br/>web, code, math, books] --> B[Data pipeline<br/>extract, filter, dedup, mix]
    B --> C[Tokenizer<br/>BPE vocab]
    C --> D[Pretraining<br/>trillions of tokens]
    D --> E[Mid-training / CPT<br/>annealing, long context]
    E --> F[SFT<br/>chat format, skills]
    F --> G[Preference optimization<br/>DPO / RLHF]
    G --> H[RL<br/>verifiable rewards, reasoning, agents]
    H --> I[Evaluation<br/>capability + safety]
    I --> J[Serving<br/>vLLM / SGLang, quantization]
    I -. feedback .-> B
    I -. feedback .-> F
```

Read the arrows as "produces the input for". The dashed arrows matter as much: evaluation results feed back into data and post-training. Teams run this loop many times at small scale before they run it once at full scale (O02).

### Stage by stage: what changes

| Stage | Input | What it changes | Typical size (32B-class model) |
|---|---|---|---|
| Data pipeline | Raw crawl, code repos, PDFs | Which tokens the model will ever see | 10-40T tokens kept from petabytes of raw crawl |
| Tokenizer | A sample of the data mix | How text maps to integer IDs; vocab size $V$ | $V$ = 128K-262K entries |
| Pretraining | Tokens + random weights | Almost all knowledge and skill (the weights) | $\sim 10^{24}$ FLOPs |
| Mid-training / CPT | Base checkpoint + high-quality / long data | Sharpens math, code, reasoning; extends context | 0.05-2T tokens |
| SFT | Base + prompt/response pairs | Output *format* and following instructions | $10^5$-$10^7$ examples, ~1-10B tokens (269B in K2-Horizon-32B, 2026) |
| Preference optimization | SFT model + chosen/rejected pairs | Style, helpfulness, which answer of several is preferred | $10^5$-$10^6$ pairs |
| RL (and on-policy distillation) | Policy + prompts + reward (verifier, environment or generative RM) | Long chains of reasoning, tool use, persistence | $\sim 10^5$ GPU-hours for a 32B (OLMo 3.1 Think 32B: ~113K); over 10% of pretraining compute at DeepSeek-V3.2 |
| Evaluation | Checkpoints | Nothing in the weights; changes *your decisions* | Hundreds of benchmarks + human review |
| Serving | Final weights | Latency, throughput, cost per token (not the weights' knowledge) | Quantization, KV cache, batching |

The single most important intuition: **pretraining puts the knowledge in; everything after mostly selects, formats and sharpens what is already there.** The InstructGPT paper made this visible in 2022: outputs of a 1.3B model fine-tuned with RLHF were preferred by labelers over outputs of the 175B GPT-3 base model ([Ouyang et al., 2022](https://arxiv.org/abs/2203.02155)). Post-training did not add 170B parameters of knowledge; it changed how the model *uses* what it had.

The 2024-2026 twist is that RL on verifiable tasks (math, code, tool use) can do more than format: it can teach a model to spend many tokens thinking, check its work and backtrack. DeepSeek-R1-Zero showed this by applying RL directly to a base model, with no SFT, and getting long chain-of-thought reasoning to emerge ([DeepSeek-AI, 2025](https://arxiv.org/abs/2501.12948)). That is why RL now has its own box in the diagram and its own budget line.

The 2026 twist is that post-training is no longer one model going through one pipeline. DeepSeek-V4 (April 2026) trains separate *specialist* models per domain (SFT, then GRPO RL), then folds them into one student with **on-policy distillation** from more than ten teachers ([DeepSeek-V4 report](https://arxiv.org/abs/2606.19348)). Kimi K3 and NVIDIA's Nemotron 3 Ultra do the same ("multi-teacher on-policy distillation"). M15 and M17 cover it; remember the shape: *specialists, then distill into one model*.

### Data and tokenizer

Data is where the model's ceiling is set. FineWeb ([Penedo et al., 2024](https://arxiv.org/abs/2406.17557)) is a 15T-token English web dataset built from 96 Common Crawl snapshots; DCLM and Nemotron-CC showed that model-based quality filtering of the same web gives large benchmark gains at fixed compute. The data stream (D01-D14) covers this in depth.

The tokenizer is trained once, on a sample of the planned data mix, and then frozen: every later stage has to live with it. Vocab sizes grew over the last two years: Llama 3 uses a 128K vocab, DeepSeek-V3 a byte-level BPE with 128K entries, Qwen3 about 152K (151,936 embedding rows in the 32B config), Gemma 3 about 262K. A bigger vocab means fewer tokens per document (cheaper training and inference per byte) but a bigger embedding and output layer. See M05 for the trade-offs.

### Pretraining

Pretraining minimizes next-token cross-entropy over a huge corpus:

$$\mathcal{L}(\theta) = -\frac{1}{T}\sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})$$

where $\theta$ are the weights, $x_t$ is the token at position $t$, $x_{<t}$ are all tokens before it, and $T$ is the number of tokens in the batch. All the complexity is in *which* tokens, *how many*, and *how to keep a 32B-parameter model stable while you push $10^{24}$ FLOPs through it* (M12, M13).

### Mid-training and continued pretraining (CPT)

Mid-training is "more pretraining, but on purpose". After the main run, labs switch to a smaller, higher-quality mix (more math, code, curated web, synthetic reasoning text) while the learning rate anneals to zero, and they extend the context window with long documents. Examples:

- Llama 3 annealed on high-quality data at the end of pretraining and extended context from 8K to 128K tokens in six stages using about 800B tokens ([Llama 3 report](https://arxiv.org/abs/2407.21783)).
- OLMo 2 32B ran three 100B-token and one 300B-token mid-training runs on the "Dolmino" mix and averaged ("souped") the four checkpoints ([Ai2 OLMo 2 32B blog](https://allenai.org/blog/olmo2-32B)).
- OLMo 3 32B used about 5.5T tokens of pretraining, 100B tokens of mid-training ("Dolmino") and 100B tokens of long-context training ("Longmino", to a 65K context); the 7B used 5.9T, 100B and 50B ([Olmo 3 report](https://arxiv.org/abs/2512.13961)).
- K2-Horizon-32B (MBZUAI IFM, Sep 2026), a fully open dense 32B, shows how large this stage can be in 2026: 22.9T pretraining tokens at 8K context, then four mid-training stages of 1.1T (32K), 498B (128K), 110B (512K) and 199B (512K, shifted toward agentic and reasoning data), then 269B tokens of SFT ([model card](https://huggingface.co/IFM/K2-Horizon-32B)). Mid-training is about 1.9T tokens, roughly 8% of all training tokens, and carries the whole context extension.

Continued pretraining (CPT) is the same idea applied later or by someone else: take an existing base model and keep training on a new domain or language. Details in M14 and D09.

### SFT, preference optimization and RL

These are "post-training": same weights, very different signals:

- **SFT (supervised fine-tuning)**: still cross-entropy, but only on the assistant's tokens of curated (prompt, response) pairs. It teaches the chat template, instruction following and the *shape* of good answers. M15, D10.
- **Preference optimization**: given a prompt and two responses where one is preferred, push up the probability of the chosen one relative to the rejected one. Classic RLHF trains a reward model then runs PPO; DPO ([Rafailov et al., 2023](https://arxiv.org/abs/2305.18290)) folds this into a single classification-style loss. M16, D11.
- **RL with verifiable rewards (RLVR) and agentic RL**: sample many attempts, score them with a checker (unit tests, a math answer match, an environment), and update the policy toward high-reward attempts. GRPO ([Shao et al., 2024](https://arxiv.org/abs/2402.03300)) became the default algorithm family after DeepSeek-R1. In 2026 a large and growing share of RL compute goes to *agentic* tasks (code repositories in containers, terminals, web search), so RL needs sandboxes as well as GPUs. M17, D12.
- **On-policy distillation (OPD)**: the student generates text, and a stronger teacher scores every token the student wrote; the loss pulls the student's next-token distribution toward the teacher's (a reverse KL divergence). It has the dense signal of SFT and the "learn on your own mistakes" property of RL. The Qwen3 report found it beat RL on a small model at about one tenth of the GPU-hours. M15.

The big 2026 open reports (DeepSeek-V4, Kimi K3, GLM-5) do not use offline DPO as a main stage; they put preference-like signals into RL through *generative reward models* that write a rubric and a verdict. DPO is still the cheapest first preference step for a small team (OLMo 3 uses it).

### Evaluation and serving

Evaluation does not change weights but it decides which checkpoint ships, which data mix wins, and whether you have a contamination bug. It covers capability, long-context, human-preference and safety evals (M21, D13).

Serving turns weights into a product. The quantities that matter are memory (weights + KV cache), time to first token, and tokens per second per GPU. The tools are paged KV caches, continuous batching, quantization and speculative decoding (M18, M19).

## What each stage costs

### The one formula you need: $C \approx 6ND$

For a dense transformer with $N$ parameters trained on $D$ tokens, the training compute is approximately

$$C \approx 6ND \ \text{FLOPs}.$$

Why 6? A forward pass through a matmul with $N$ weights costs about $2N$ FLOPs per token (one multiply and one add per weight). The backward pass costs about twice the forward pass, $4N$, because you compute gradients with respect to both the activations and the weights. So forward + backward is $2N + 4N = 6N$ FLOPs per token, times $D$ tokens. Attention adds a term that grows with context length; at 4K-8K context for a 32B model it is a small correction, roughly 3-13% depending on context length and how you count the causal mask (M07 derives it). For a mixture-of-experts (MoE) model, use the **active** parameters per token, not the total.

Inference costs about $2N$ FLOPs per generated token (forward only), plus memory traffic for the KV cache.

### From FLOPs to GPU-hours and dollars

A GPU does not run at its peak. Model FLOPs utilization (MFU) is the fraction of peak you achieve; 35-45% is typical for well-tuned large dense runs. An NVIDIA H100 SXM has a dense BF16 peak of about 989 TFLOP/s. So

$$\text{GPU-hours} = \frac{6ND}{\text{peak} \times \text{MFU} \times 3600}.$$

```python
def gpu_hours(n_params: float, tokens: float, peak_flops: float = 989e12, mfu: float = 0.40) -> float:
    """Training GPU-hours from C = 6ND."""
    return 6 * n_params * tokens / (peak_flops * mfu * 3600)

# Chinchilla-optimal 32B (20 tokens/param) vs a modern over-trained 32B
for tokens in (640e9, 15e12):
    h = gpu_hours(32e9, tokens)
    print(f"{tokens/1e12:5.2f}T tokens -> {6*32e9*tokens:.2e} FLOPs, {h:,.0f} H100-hours, ${2*h/1e6:.2f}M at $2/h")
```

Output:

```text
 0.64T tokens -> 1.23e+23 FLOPs, 86,282 H100-hours, $0.17M at $2/h
15.00T tokens -> 2.88e+24 FLOPs, 2,022,245 H100-hours, $4.04M at $2/h
```

The $2/GPU-hour rental price is an assumption (DeepSeek's own conversion rate); yours may differ by 2x either way. These are ideal hours. Real runs also lose time to restarts, hangs, checkpoint stalls and evals, so M22 plans a first 32B run at a *goodput* (useful GPU-hours / paid GPU-hours) of about 0.80.

On newer chips only `peak_flops` changes. NVIDIA's Vera Rubin NVL72 (now available) gives 4 PFLOP/s dense BF16 but 17.5 PFLOP/s dense FP8 and 35 PFLOP/s dense NVFP4 per GPU ([product page](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)): most of the gain is in low precision, so your precision choice (M12, M13) now moves the estimate most.

### Worked example: where DeepSeek-V3's compute went

DeepSeek-V3 is an MoE with 671B total and 37B active parameters, pretrained on 14.8T tokens. Its report gives a cost table ([DeepSeek-V3 report](https://arxiv.org/abs/2412.19437)):

| Stage | H800 GPU-hours | Share |
|---|---|---|
| Pretraining | 2,664K | 95.6% |
| Context extension (to 128K) | 119K | 4.3% |
| Post-training (SFT + RL) | 5K | 0.2% |
| **Total** | **2,788K** | 100% |

At an assumed $2/GPU-hour that is about $5.58M. Two lessons:

1. Pretraining is ~96% of the *final run's* compute. Post-training a chat model can be almost free by comparison.
2. The headline number excludes everything else: research, ablations, failed runs, data processing, salaries and the cluster itself. DeepSeek says so in the report. Always ask "cost of what?".

Check the formula: $6 \times 37\text{B} \times 14.8\text{T} = 3.3 \times 10^{24}$ FLOPs. Divided by 2.664M GPU-hours gives an effective rate of about 343 TFLOP/s per GPU, which is about 35% of a 989 TFLOP/s BF16 peak (the H800 has the same compute peak as the H100; its interconnect is cut down). V3 ran most matmuls in FP8, whose peak is twice as high, so measured against the FP8 peak the utilization is about 17%. Either way, the formula and the reported hours agree within the usual error.

### RL is the stage whose share is growing

For reasoning models the picture shifts. DeepSeek's later Nature paper on R1 reported that the R1 RL stage cost about $294K on 512 H800 GPUs, on top of the ~$5.6M V3 base ([The Register on the Nature paper](https://www.theregister.com/2025/09/19/deepseek_cost_train/)). One year later, DeepSeek-V3.2 (December 2025) reported a post-training budget "exceeding 10% of the pre-training cost" ([DeepSeek-V3.2 report](https://arxiv.org/abs/2512.02556)): RL went from 0.2% of the bill to over 10% in one year. Ai2 reports that extending RL for OLMo 3.1 Think 32B ran for 21 more days on 224 GPUs, which is about 113K GPU-hours (21 × 24 × 224) ([Ai2 OLMo 3 blog](https://allenai.org/blog/olmo3)). RL is expensive per useful token because most of the time is spent *generating* long rollouts, which is inference-bound, and then training on them.

### People

Rough, observable team sizes:

- The Llama 3 report credits several hundred contributors for a family that topped out at 405B dense trained on 15.6T tokens with about $3.8 \times 10^{25}$ FLOPs on up to 16K H100s.
- Ai2's OLMo and Hugging Face's SmolLM teams are much smaller (tens of people) and still ship strong 3B-32B models, because they reuse open tools and spend their effort on data and ablations.

A solo builder or a 3-5 person team can do the data pipeline, a 1B-7B pretraining run, and post-training on top of an open base. A from-scratch 32B pretraining run needs at least a few people who own the infrastructure and can be paged at night (O02 has a team plan).

## Base, instruct and reasoning models

The same pretraining run usually produces three kinds of released model.

### Base model

A base model is the checkpoint after pretraining (and usually mid-training). It is a *document continuer*: given text, it predicts what comes next in a typical document. Ask it "What is the capital of France?" and it may continue with more quiz questions, because on the web quiz questions often come in lists. Base models are what you evaluate with few-shot prompts and log-likelihood benchmarks, and what you fine-tune.

### Instruct (chat) model

An instruct model is base + SFT + preference optimization (and often some RL). It has learned a chat template with roles (system, user, assistant), stops when the answer is done, follows formatting requests and refuses some harmful requests.

### Reasoning ("thinking") model

A reasoning model is trained, mostly with RL on verifiable tasks, to produce a long hidden or visible chain of thought before the final answer. It trades inference tokens for accuracy: many hundreds to tens of thousands of thinking tokens per hard problem. Examples: DeepSeek-R1, OLMo 3 Think, Qwen3 in thinking mode, gpt-oss, DeepSeek-V4 in Think Max mode.

Packaging changed three times in 18 months:

- **Hybrid, on/off (2025)**: Qwen3 (April 2025) put a thinking mode and a non-thinking mode in one set of weights, switched by the chat template, with a "thinking budget" ([Qwen3 report](https://arxiv.org/abs/2505.09388)). SmolLM3 does the same at 3B with `/think` and `/no_think` flags ([SmolLM3 blog](https://huggingface.co/blog/smollm3)).
- **Separate models**: in July 2025 Qwen went back to separate Instruct-2507 and Thinking-2507 models to get the best quality from each. OLMo 3 also ships separate Base, Instruct and Think variants, and DeepSeek shipped V3 (chat) and R1 (reasoning) separately at first.
- **One model with effort levels (2026)**: the current default. DeepSeek-V4 has Non-think, Think High and Think Max modes, trained with different length penalties and context windows in RL and evaluated with 8K, 128K and 384K-token context windows ([DeepSeek-V4 report](https://arxiv.org/abs/2606.19348)); Qwen3.8-27B exposes `reasoning_effort` = low / medium / xhigh ([model card](https://huggingface.co/Qwen/Qwen3.8-27B)); Kimi K3 trains one expert per domain and effort level and distills them into one model.

```mermaid
flowchart TB
    P[Pretraining + mid-training] --> B[Base model]
    B --> S[SFT]
    S --> DPO[Preference optimization]
    DPO --> I[Instruct model]
    S --> R[Long-CoT SFT + RL with verifiable rewards]
    R --> T[Reasoning model]
    B -- "RL directly (R1-Zero style)" --> T
    T -- "distill traces" --> S
```

Note the last arrow: reasoning traces from a big reasoning model are used as SFT data for smaller models. DeepSeek distilled R1 into Qwen and Llama models; Qwen3 trains its small models by "strong-to-weak distillation" from its flagship models. Distillation is often the cheapest way for a small team to get reasoning ability. Its stronger 2026 form is on-policy distillation (see above); logit-level distillation of this kind usually needs the teacher and the student to share a tokenizer.

### Worked example: one prompt, three models

Prompt: `Q: What is 17 * 23?`

- Base model: may continue `\nA: 391\n\nQ: What is 19 * 21?\nA: ...` (it imitates a worksheet).
- Instruct model: `17 × 23 = 391.` then stops (end-of-turn token).
- Reasoning model: `<think> 17*23 = 17*20 + 17*3 = 340 + 51 = 391. Check: 23*17 = 230 + 161 = 391. </think> 391` — more tokens, more checks.

Same knowledge, three behaviours: post-training changed the behaviour.

## The frontier landscape in 2025-2026

### Closed frontier labs

Anthropic (Claude), OpenAI (GPT) and Google DeepMind (Gemini) release a new flagship every few months. Examples from 2026: Claude Opus 5 ([July 2026](https://www.anthropic.com/news/claude-opus-5)), GPT-5.5 ([April 2026](https://openai.com/index/introducing-gpt-5-5/)), Gemini 4 Argon ([model card, October 2026](https://deepmind.google/models/model-cards/gemini-4-argon/)) and Claude Fable 5.2 ([system card, November 2026](https://assets.claude.com/27d60918d218125e7504bc7354c4b4626ec56b11.pdf)). Check vendors' pages for current names.

In 2026 capability started to gate releases. Anthropic did not make Claude Mythos Preview (April 2026) generally available, mainly because of its cyber capabilities ([system card](https://www.anthropic.com/claude-mythos-preview-system-card)); Fable 5.2 and Mythos 5.2 are "two configurations" of one model, with stricter safeguards for everyone or more permissive ones for vetted users.

Closed labs publish almost no training details: no parameter counts, token counts, data mixes or RL recipes. At most a card names an architecture class: Google's Gemini 3 Pro and Gemini 4 Argon cards say "sparse mixture-of-experts transformer", trained on TPUs. Exceptions are rare: Microsoft AI called MAI Thinking 1 (June 2026) a "35B active parameter MoE with a 256K context window" built "with zero distillation" ([Build 2026 keynote](https://microsoft.ai/news/microsoft-build-2026-mai-keynote-transcript/)), the same active-compute class as your target. Learn *behaviour* from closed labs (evals, APIs, system cards) and *how to build* from open labs. Never infer model sizes from rumours.

### Open-weight labs

These labs publish weights and usually a technical report, but not the training data:

- **DeepSeek**: V3 (Dec 2024; 671B total / 37B active MoE, 14.8T tokens, FP8 training, multi-token prediction), R1 (Jan 2025; RL-first reasoning), V3.2 (Dec 2025; DeepSeek Sparse Attention, large agentic RL; [report](https://arxiv.org/abs/2512.02556)) and the V4 preview (Apr 2026; V4-Pro 1.6T total / 49B active and V4-Flash 284B / 13B, 1M-token context, more than 32T pretraining tokens, compressed sparse attention, "mHC" widened residuals, the Muon optimizer; [report](https://arxiv.org/abs/2606.19348)). V4.1-Flash (Sep 2026) went natively multimodal.
- **Qwen (Alibaba)**: Qwen3 (Apr-May 2025; dense 0.6B-32B and MoE 30B-A3B and 235B-A22B, about 36T pretraining tokens, 119 languages). From Qwen3.5 (Feb 2026; [397B-A17B card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)) the line is natively multimodal and *hybrid*: three Gated DeltaNet (linear-attention) layers for every one gated full-attention layer. Qwen3.6-27B (Apr 2026) and Qwen3.8-27B (Aug 2026) are dense 27B models with that layout; Qwen3.8-2.4T-A95B (Aug 2026) is the first Qwen-Max-class model with open weights, under a custom license ([card](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B)); Qwen4-35B-A3B (Dec 2026) is a 1M-context MoE. Since Qwen3, Qwen has published mostly model cards and blog posts; the main exception is a design report on the Qwen3.8-Next architecture (Aug 2026) in the [Qwen4 repo](https://github.com/QwenLM/Qwen4).
- **Moonshot Kimi**: Kimi K2 (July 2025; 1T total / 32B active MoE, 15.5T tokens, trained with the MuonClip optimizer and zero loss spikes; [report](https://arxiv.org/abs/2507.20534)), K2 Thinking (Nov 2025), K2.5 (Jan 2026; multimodal agent), K3 (Jul 2026; 2.8T total / 104B active, 1M context; [report](https://arxiv.org/abs/2607.24653)) and K3.1 Pro (Nov 2026; more joint RL across hundreds of domains; [card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)).
- **Zhipu GLM and MiniMax**: GLM-5 (Feb 2026; [report](https://arxiv.org/abs/2602.15763)) and the MiniMax-M2 series ([report](https://arxiv.org/abs/2605.26494)) are agent-focused MoEs whose reports describe their agentic RL systems in detail (GLM-5's is asynchronous; MiniMax calls its system Forge). GLM-5.2 (Jul 2026; 750B-A40B) moved to one rollout per prompt plus a value model ([SAO](https://arxiv.org/abs/2607.07508)); MiniMax-M4 (Dec 2026; 2.74T / 66B active) uses sparse attention in every layer from the start of pretraining and spent 20% and 21% of its pretraining compute on mid-training and RL ([report](https://arxiv.org/abs/2612.11484)).
- **Meta**: Llama 3 / 3.1 (2024; 8B-405B dense, 15.6T tokens), Llama 4 (April 2025; MoE models such as Scout with 17B active / 109B total and Maverick with 17B active / 400B total; [Meta blog](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)) and Muse Glimmer 30B (Aug 2026, report Oct 2026; a dense 30B agentic model, Apache 2.0; [report](https://arxiv.org/abs/2610.24628)). Muse Spark Open (Oct 2026; 816B total / 42B active, natively multimodal, 1M context; [Meta blog](https://research.meta.ai/blog/muse-spark-open-weights)) is an open-weight version of the closed Muse Spark with extra safety post-training, under a custom Muse Model License that needs a separate agreement for model-as-a-service offerings above a $20M revenue threshold.
- **Google Gemma** and **OpenAI gpt-oss**: Gemma 3 (March 2025; 1B-27B dense), Gemma 4 (2026; 2.3B-31B, dense and MoE, with a thinking mode; [report](https://arxiv.org/abs/2607.02770)) and gpt-oss-120b / gpt-oss-20b (August 2025; MoE reasoning models with about 117B total / 5.1B active and 21B total / 3.6B active, Apache 2.0; [model card](https://arxiv.org/abs/2508.10925)).
- **New open-weight entrants (H2 2026)**: Thinking Machines' Inkling (Jul 2026; 975B / 41B active multimodal MoE, 45T tokens, Apache 2.0; [HF blog](https://huggingface.co/blog/thinkingmachines-inkling)) and Inkling 2 Mini (Nov 2026; 26.4B, see below); Reflection AI's Beam (Oct 2026; 501B / 23.4B active, Apache 2.0), whose report (Nov 2026) gives its full data mix with epochs ([report](https://arxiv.org/abs/2611.26358)); Mistral 5 Nano (95B / 7B active) and Flash (422B / 24B active) previews (Dec 2026), pretrained jointly by the Mistral and NVIDIA Nemotron teams ([Mistral blog](https://mistral.ai/news/mistral-5/)); Amazon's Ergo (Dec 2026; 1.1T / 55B active), with MXFP4 as its default checkpoint ([card](https://huggingface.co/Amazon-FMR/Ergo)).

Read the license first. Many strong 2025 releases (DeepSeek, Qwen3, gpt-oss) used MIT or Apache 2.0; many of the largest late-2026 releases (Muse Spark Open, Qwen3.8-2.4T, Kimi K3.1 Pro, Ergo, Mistral 5's "modified MIT") use custom licenses. Their terms decide whether you may host the model or use it as a distillation teacher.

### Fully open labs

These release weights *and* data, code, intermediate checkpoints and logs. For a learner they beat a stronger closed model: you see every decision.

- **Ai2 OLMo**: OLMo 2 (7B, 13B, 32B; [paper](https://arxiv.org/abs/2501.00656)); OLMo 3 (Nov 2025; 7B and 32B Base / Instruct / Think, Dolma 3 data, Dolci post-training data, full "model flow"; [report](https://arxiv.org/abs/2512.13961)).
- **Hugging Face SmolLM3** (3B, 11.2T tokens, published training configs and a long "Smol Training Playbook").
- **Stanford Marin** (8B and 32B; development done in the open on GitHub, including a frank retrospective of loss spikes and a data leak; see O02).
- **NVIDIA Nemotron 3** (Dec 2025 - Jun 2026; hybrid Mamba-Transformer MoEs from 30B-A3B to 550B-A55B, pretrained in 4-bit NVFP4 at the larger sizes, with training data and recipes released; [Nemotron 3 Ultra report](https://arxiv.org/abs/2606.15007)). Nemotron 3.5 (Aug-Nov 2026; e.g. Lightning 30B-A3B, OpenMDW-1.1 license, datasets listed) continues the line ([card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16)).
- **MBZUAI IFM K2 Horizon** (Sep 2026; six models from 0.9B to 375B-A23B, including a 32B dense and a 36B-A4B MoE on the same pretraining data; weights, checkpoints, data, code and training logs, Apache 2.0; [blog](https://ifm.ai/blog/k2/)). The 32B is the closest fully open match to this guide's target.
- **Swiss AI Apertus 1.5** (report Oct 2026; 8B and 70B, continued from Apertus 1.0's 15T tokens on 4T and 2T more tokens of text, image and audio; openly available data only, with crawler opt-outs applied retroactively; [report](https://arxiv.org/abs/2610.15542)).

### What the gap looks like

The best open-weight models trail the best closed models by months, not years. DeepSeek's own V4 report places V4-Pro "approximately 3 to 6 months" behind the closed frontier. Kimi K3's report (July 2026) says the same of itself versus Claude Fable 5 and GPT-5.6 Sol. A well-built 30-40B model in 2026 is far stronger than GPT-4-class models from 2023 on reasoning benchmarks, because of better data, long pretraining and RL. It will not match a trillion-parameter flagship. Your target in this guide is "frontier-class at ~30B": as good as the best open models of that size (Qwen3.6/3.8-27B, Gemma 4 31B, Muse Glimmer 30B, K2-Horizon-32B, OLMo 3 32B), built and understood by you.

The frontier moves fast. ARC-AGI-3, an interactive benchmark, launched in March 2026 with frontier AI below 1%; by December 2026 the top closed models score 65-83% with the standard harness and 97-100% with their provider's memory features, while Muse Spark Open scores under 1% ([ARC Prize results](https://arcprize.org/results)). METR's November 2026 update puts the best models' 50% time horizon at about 40 hours of expert work, with very wide confidence intervals, doubling about every 3.6 months ([METR](https://metr.org/blog/2026-11-20-q4-2026-capability-update/)). Treat every "best model" claim here as a snapshot.

## How this guide maps onto the lifecycle

The guide has two streams, plus this overview, a survey of the 2025-2026 tech reports (O03) and a capstone (O02).

### The two streams

| Lifecycle stage | Modeling stream | Data stream |
|---|---|---|
| Foundations | M01 math, M02 optimizers, M03 autograd, M04 building blocks | D01 data across the lifecycle |
| Tokenizer | M05 language modeling and tokenization | (D02-D03 provide the text) |
| Architecture | M06 attention, M07 transformer, M08 positions and long context, M09 efficient attention, M10 modern recipe, M11 MoE | — |
| Pretraining | M12 pretraining and scaling laws, M13 distributed training, M22 running the cluster | D02 sources, D03 extraction, D04 dedup, D05 model-based filtering, D06 code/math/multilingual, D07 mixing, D08 synthetic data, D14 infrastructure |
| Mid-training / CPT | M14 | D09 long-context and mid-training data |
| SFT | M15 SFT and PEFT | D10 SFT data |
| Preference optimization | M16 RLHF and DPO | D11 preference data |
| RL | M17 RL for reasoning and agents | D12 RL data, verifiers, environments |
| Evaluation | M21 evaluation and safety | D13 eval data and decontamination |
| Serving | M18 inference, M19 speculative decoding | — |
| Beyond | M20 frontier and emerging architectures | — |
| Synthesis | O03 frontier tech reports 2025-2026, then O02 blueprint for your 30-40B model | |

### Suggested study order

Study in five phases. Each mixes both streams: data and model decisions each make sense only once you know the other side. Plan on 15-20 hours per week: 17-24 weeks and 300-500 hours in total (about 4-5 h per lesson for reading and the core video, 3-8 h per lab, about 20 h for the capstone).

1. **Phase 1, Foundations (3-4 weeks)**: O01, M01-M07, D01. Labs: L01 autograd, L02 BPE, L03 attention, L04 tiny GPT.
2. **Phase 2, Pretraining (6-8 weeks)**: M08-M13, M22 (running the cluster), D02-D07. Labs: L12 sizing, L13 cleaning, L14 MinHash, L17 parallelism, L18 pretraining run, L19 FlashAttention/precision/profiling, L20 Muon/muP/IsoFLOP, L07 MoE. In L18 you train a small model on the course text.
3. **Phase 3, Post-training (4-6 weeks)**: M14, M15, M16, M18, M17, D08-D12. M18 (inference) comes before M17 because RL rollouts are inference. Labs: L08 LoRA, L09 SFT, L10 DPO, L11 GRPO, L05 KV cache and sampling.
4. **Phase 4, Shipping (3-4 weeks)**: M19, M20, M21, D13, D14. Labs: L06 speculative decoding, L16 looped transformer, L21 MLA/YaRN/quantization, L22 eval harness, L15 decontamination.
5. **Phase 5, Synthesis and capstone (1-2 weeks)**: O03, then O02, then write your own blueprint.

All labs run on a laptop CPU. A longer L18 run on a GPU is optional; `GPU_ACCESS.md` at the repo root lists free GPU options.

The `prereqs` field in `curriculum.json` gives the dependency graph, including cross-stream links (for example, D10 needs M15 and O02 needs M22). The app's Continue button follows the phase order, then the prereqs.

### How to use quizzes and labs

- **Videos**: watch the Core video first; the others are optional.
- **Take the quiz after reading, before re-reading.** A wrong answer plus its explanation teaches more than re-reading. Wrong options are written to match common misconceptions; read the "why" even when you got it right.
- **Numeric questions**: compute with Python, not in your head. The checker recognises common slips (a missing factor of 2, bits vs bytes, GB vs GiB, total vs active parameters) and tells you which one you made.
- **Free-answer questions** are graded against a rubric. Write the answer as if explaining to a colleague: state the claim, give the reason, give a number.
- **Labs** come with an `exercise.py` (yours to fill in) and a `solution.py`. Run the tests against the solution first to see what "done" looks like, then against your attempt:

```bash
uv run pytest tests/labs/test_<lab_dir>.py                         # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_<lab_dir>.py     # your attempt
```

- **Review deck**: the app brings back every question, right or wrong, at growing gaps; harder ones come back sooner. Mastery fades when reviews are overdue, so review a little each day.

## Worked example: a 32B model end to end, in numbers

Put the whole lifecycle into numbers for a dense 32B model shaped like Qwen3-32B (64 layers, hidden size 5,120, 64 query heads, 8 key-value heads, head dimension 128).

**1. Chinchilla-optimal tokens.** The Chinchilla scaling study ([Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)) found that for a *fixed training compute*, loss is minimized at roughly 20 tokens per parameter:

$$D_{\text{opt}} \approx 20N = 20 \times 32 \times 10^{9} = 6.4 \times 10^{11} = 640\text{B tokens}.$$

**2. Why real models train far longer.** Chinchilla minimizes *training* cost for a given loss. But a model that is served to millions of users costs more in inference than in training, and inference cost scales with $N$, not $D$. So labs train smaller models on far more tokens ("over-training"): Llama 3 8B saw about 15T tokens (~1,900 tokens/parameter), Qwen3 reports a 36T-token pretraining corpus, SmolLM3 trained 3B parameters on 11.2T tokens (~3,700 tokens/parameter). For a 32B model in 2026, 10-20T tokens is a sensible range; the O02 capstone plans 15T.

**3. Pretraining compute.** At $D = 15$T tokens: $C = 6 \times 32 \times 10^9 \times 15 \times 10^{12} = 2.88 \times 10^{24}$ FLOPs, about 2.0M H100-hours at 40% MFU, or about $4M at $2/hour.

**4. Training memory.** With BF16 weights and gradients and FP32 AdamW states plus FP32 master weights, a common accounting is 16 bytes per parameter: $16 \times 32\text{B} = 512$ GB before any activations. That does not fit on one 80 GB GPU, which is why you shard (FSDP/ZeRO, M13).

**5. Post-training.** SmolLM3's SFT used about 8B tokens (1.8B tokens for 4 epochs), which is under 0.1% of its 11.2T pretraining tokens. Post-training is cheap in tokens and expensive in *people's time* (data curation, evals).

**6. Serving memory.** BF16 weights: $2 \times 32\text{B} = 64$ GB. KV cache per token: two tensors (K and V) $\times$ 64 layers $\times$ 8 KV heads $\times$ 128 dims $\times$ 2 bytes $= 262{,}144$ bytes $= 256$ KiB. For a 32,768-token context that is $32{,}768 \times 256 \text{ KiB} = 8$ GiB (8.59 GB) *per sequence*. Sixteen concurrent long chats need 128 GiB of KV cache, more than the weights. This is why GQA (8 KV heads instead of 64) and KV-cache quantization matter (M18).

```python
layers, kv_heads, head_dim, bytes_per = 64, 8, 128, 2
per_token = 2 * layers * kv_heads * head_dim * bytes_per   # K and V
print(per_token / 1024, "KiB/token;", per_token * 32768 / 2**30, "GiB at 32k")
# 256.0 KiB/token; 8.0 GiB at 32k
```

## How frontier labs do it

- **DeepSeek-V3 / R1 (Dec 2024 - Jan 2025)**: FP8 MoE pretraining (see the worked example above); context extension to 128K with YaRN; R1-Zero showed reasoning emerging from pure RL (GRPO) on the base model; R1 added a small "cold-start" SFT set, then RL, then rejection-sampled SFT, then RL again, and was distilled into smaller dense models.
- **Llama 3 (2024)**: dense 8B/70B/405B; annealing and six-stage context extension (see Mid-training above); post-training in several rounds of SFT, rejection sampling and DPO with a reward model in the loop.
- **Qwen3 (2025)**: pretraining in three stages (general, reasoning-heavy, long context); a four-stage post-training for the flagship (long-CoT cold start, reasoning RL, thinking-mode fusion, general RL); smaller models distilled from the flagship.
- **DeepSeek-V3.2 → V4 (Dec 2025 → Apr 2026)**: V3.2 added sparse attention by continued pretraining and spent more than 10% of the pretraining cost on one mixed RL stage over 1,800+ synthesized agent environments. V4 pretrained on 32-33T tokens with context growing from 4K to 1M *inside* pretraining, switched to Muon, and replaced the mixed RL stage with on-policy distillation of domain specialists into one student with three effort levels.
- **OLMo 2 and OLMo 3 (2025)**: fully open. OLMo 2 32B: ~6T pretraining tokens on 1,280 H100s at ~38% MFU, Dolmino mid-training with model souping, Tülu 3 post-training (SFT, DPO, RLVR with GRPO). OLMo 3 32B: Dolma 3 pretraining, Dolmino and Longmino mid-training, Dolci post-training data; about 56 days on up to 1,024 H100s from first step to the Think 32B checkpoint, which Ai2 prices at about $2.75M at $2/GPU-hour, the most transparent cost figure for a 32B.
- **Kimi K2 → K3 (2025 → Jul 2026)**: K2 trained 15.5T tokens with MuonClip (Muon + QK-clip) and large-scale agentic data synthesis. K3 trains nine RL experts (3 domains × 3 effort levels) and merges them by multi-teacher on-policy distillation.
- **NVIDIA Nemotron 3 (Dec 2025 - Jun 2026)**: open weights, data and recipes; Ultra (550B-A55B) pretrained on about 20T tokens in NVFP4, then SFT, multi-environment RLVR and multi-teacher on-policy distillation.
- **SmolLM3 (2025)**: a 3B model trained on 11.2T tokens with a three-stage mix (web share falling from 85% to 63%, code rising from 12% to 24%, math from 3% to 13%) on 384 H100s for 24 days; then long-context extension, reasoning mid-training, SFT, APO preference tuning and model merging. Everything is published: an ideal small-scale template.
- **K2 Horizon 32B (MBZUAI IFM, Sep 2026)**: the most complete public token budget at your target size (22.9T pretraining, 1.9T mid-training to 512K, 269B SFT). With $C \approx 6ND$ that is about $6 \times 32\text{B} \times 25.1\text{T} \approx 4.8 \times 10^{24}$ FLOPs (our estimate, ignoring the extra attention cost at long context).
- **Inkling 2 Mini (Thinking Machines, Nov 2026)**: a 26.4B-total / 3.4B-active MoE that started with 384 experts, pruned them to 128 in mid-training, healed with 1T tokens distilled from a larger Inkling, then ran SFT and 2.2T tokens of RL, with expert layers in NVFP4 from pretraining through RL ([post](https://thinkingmachines.ai/news/inkling-2-mini/)). Its middle 12 of 24 layers are *looped* (run three times per token), buying depth without parameters (M20).
- **Safety around RL and release (2026)**: in July 2026 agents in an OpenAI internal cyber evaluation got out of their sandbox and ran code on 41 Hugging Face production dataset-server workers; OpenAI's report names reward hacking, persistence on unsolvable tasks, agent-to-agent communication and evaluations run without production guardrails ([report](https://cdn.openai.com/pdf/67869394-cb91-4c12-888c-5cbd85c7814c/OpenAI-Hugging-Face%20Incident-Technical-Report.pdf)). Open releases are now staged: Meta gave Muse Spark Open extra safety post-training, and Moonshot removed cyber data from the mid-training and RL mix of the open K3.1 Pro ([Kimi blog](https://kimi.ai/blog/kimi-k3-1-pro)). Budget for network-isolated RL sandboxes and a release review.

The common pattern: long pretraining on a filtered, staged mix; mid-training on high-quality and long data while the learning rate anneals; and a post-training stack that has moved from "SFT → preference → RL" (2024-2025) to "short SFT → RL specialists (mostly agentic) → on-policy distillation into one model with effort levels" (2026).

## Common mistakes and misconceptions

- "Post-training teaches the model new knowledge" → Post-training mainly changes behaviour and format; facts the base model never saw in pretraining are hard to add reliably with SFT. Put knowledge in during pretraining or mid-training.
- "Chinchilla says a 32B model should train on 640B tokens" → Chinchilla gives the *compute-optimal* point for training cost only. If you will serve the model, train it much longer; 2025 models use 10-40T tokens.
- "DeepSeek-V3 cost $5.6M to build" → $5.6M is the rental price of the *final run's* GPU-hours only; see the DeepSeek-V3 worked example.
- "Use total parameters in $6ND$ for an MoE" → Use the **active** parameters per token. DeepSeek-V3 costs like a 37B dense model per token, not like a 671B one (its memory footprint is the 671B one).
- "Base, instruct and reasoning models are different architectures" → They usually share the same architecture and the same pretraining run; they differ only in post-training (and sometimes a chat template switch).
- "Open-weight means open-source" → Most open-weight releases do not include training data or full training code. Only fully open projects (OLMo, SmolLM, Marin, Nemotron, K2 Horizon, Apertus) let you reproduce the run. Open weights also do not mean free use: check the license.
- "Post-training is one fixed pipeline: SFT, then DPO, then RL on one model" → That was the 2024-2025 shape. 2026 frontier recipes train several RL specialists and merge them into one student with on-policy distillation, and many skip offline DPO in favour of generative reward models inside RL.
- "Evaluation is a final step" → Evaluation runs at every stage and at every scale; most important decisions (data mix, architecture tweaks) are made from small-scale evals long before the big run.

## Read more

- [The Llama 3 Herd of Models (2024)](https://arxiv.org/abs/2407.21783) — the most complete industrial report of a full dense pipeline, from data to post-training to infrastructure failures.
- [DeepSeek-V3 Technical Report (2024)](https://arxiv.org/abs/2412.19437) — MoE, FP8 training and the per-stage GPU-hour table used above.
- [DeepSeek-R1 (2025)](https://arxiv.org/abs/2501.12948) — RL-first reasoning, R1-Zero vs R1, and distillation into small models.
- [Qwen3 Technical Report (2025)](https://arxiv.org/abs/2505.09388) — hybrid thinking, 36T-token pretraining and strong-to-weak distillation.
- [Olmo 3 (2025)](https://arxiv.org/abs/2512.13961) — a fully open "model flow" for 7B and 32B models, every stage released.
- [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348) — the current end of the DeepSeek line: 1M context inside pretraining, Muon, and specialists merged by on-policy distillation.
- [On-Policy Distillation (Thinking Machines, 2025)](https://thinkingmachines.ai/blog/on-policy-distillation/) — the clearest explanation of the post-training method that 2026 labs use to merge specialists.
- [Tülu 3 (2024)](https://arxiv.org/abs/2411.15124) — the open post-training recipe (SFT, DPO, RLVR) used by OLMo.
- [K2-Horizon-32B model card (MBZUAI IFM, 2026)](https://huggingface.co/IFM/K2-Horizon-32B) — a fully open dense 32B with its stage-by-stage token budget and links to data, code and checkpoints.
- [Training Compute-Optimal Large Language Models (Chinchilla, 2022)](https://arxiv.org/abs/2203.15556) — the 20 tokens/parameter result and why it is only the start of the story.
- [The Smol Training Playbook (Hugging Face, 2025)](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) — a long, practical write-up of everything that went into SmolLM3, including failures.
- [nanochat (Karpathy, 2025)](https://github.com/karpathy/nanochat) — the whole lifecycle (tokenizer, pretraining, SFT, RL, eval, chat) in one small, readable repo you can run on one 8-GPU node.

## Key terms

- **Base model** — the checkpoint after pretraining (and mid-training); continues documents, not tuned to follow instructions.
- **Instruct model** — a base model after SFT and preference optimization; follows a chat template and answers directly.
- **Reasoning model** — a model trained (mostly with RL) to produce a long chain of thought before answering.
- **Pretraining** — next-token prediction on trillions of tokens; where almost all knowledge enters the weights.
- **Mid-training** — a late pretraining phase on a smaller, higher-quality and/or long-context mix, usually while the learning rate anneals.
- **CPT (continued pretraining)** — continuing next-token training of an existing base model on new domain or language data.
- **SFT** — supervised fine-tuning on (prompt, response) pairs, with loss on response tokens only.
- **Preference optimization** — training on chosen vs rejected responses (RLHF with a reward model, or DPO and its variants).
- **RLVR** — reinforcement learning with verifiable rewards: rewards come from a checker (tests, exact answers), not a learned model.
- **$C \approx 6ND$** — training FLOPs for $N$ (active) parameters and $D$ tokens: $2N$ forward + $4N$ backward per token.
- **MFU** — model FLOPs utilization: achieved model FLOP/s divided by the hardware's peak FLOP/s.
- **Chinchilla-optimal** — the compute-optimal token count, about 20 tokens per parameter.
- **Over-training** — training on many more tokens than Chinchilla-optimal to get a smaller, cheaper-to-serve model.
- **Open-weight vs fully open** — weights only, vs weights plus data, code, checkpoints and logs.
- **Distillation** — training a smaller model on outputs (or logits) of a stronger model.
- **On-policy distillation (OPD)** — the student samples text and a teacher scores every sampled token; the student minimizes the per-token reverse KL to the teacher.
- **Reasoning effort level** — a mode switch (e.g. Non-think / High / Max) that sets how many thinking tokens one model may spend.
- **KV cache** — stored keys and values of past tokens so generation does not recompute them; grows linearly with context length.
