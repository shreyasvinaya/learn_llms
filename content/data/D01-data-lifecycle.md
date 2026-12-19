# D01 · Data Across the LLM Lifecycle

> For a 30-40B model, architecture choices move your benchmarks by a few points, but data choices move them by ten or more. You need to know what data every stage eats, how much of it, and how a data team decides what goes in.

## Learning goals

- You can name the data each stage of the lifecycle needs (pretraining, mid-training, SFT, preference, RL, evaluation) and what each kind of data changes in the model.
- You can give the order of magnitude for each stage: trillions of tokens, billions of tokens, millions of examples, hundreds of thousands of pairs, tens of thousands of prompts, thousands of eval items.
- You can compute a token budget for a 30-40B model (Chinchilla-optimal vs over-trained), split it into sources, and check how many epochs each source would need.
- You can explain why quality beats quantity at a fixed compute budget, and why data, not architecture, is the main difference between labs.
- You can draw the standard pretraining data pipeline and the post-training data flywheel and say what each box does.
- You can plan a data ablation with a small proxy model, estimate its cost, and say which metrics to trust at small scale.

## Watch first

- **Core:** [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) — Andrej Karpathy, ~3 h 31 min. Watch the first ~15 minutes: he walks through the FineWeb pipeline (Common Crawl → URL filter → text extraction → language filter → dedup → PII removal) and shows what the filtered web text actually looks like. Later chapters show where SFT and RL data come from.
- [How to Create an LLM Dataset | FineWeb Overview](https://www.youtube.com/watch?v=vB9pHTZKoGQ) — Hugging Face, ~28 min. Watch for how every filter decision was made with a small-model ablation instead of intuition.
- [Ludwig Schmidt: DataComp-LM: In Search of the Next Generation of Language Model Training Sets](https://www.youtube.com/watch?v=IsNqSmTPiWQ) — IFML, ~48 min. Watch for the idea of a data benchmark: fix the model and the training code, vary only the data, and measure.
- [How language model post-training is done today](https://www.youtube.com/watch?v=6yIMb0K-aS4) — Nathan Lambert (Interconnects AI), ~53 min. Watch for the post-training data: SFT mixes, preference pairs, and verifiable-reward prompts, and how they are regenerated round after round.

## Why data is the main lever

### Quality vs quantity

Think of a language model as a compressor of its training distribution. Whatever is in the data, the model learns to predict: textbooks and clean code, but also cookie banners, spam, SEO keyword lists and machine-translated junk. Every token of junk costs the same compute as a token of a textbook. So at a **fixed compute budget**, removing bad tokens and replacing them with good ones is free capability.

Training compute for a dense model is

$$C \approx 6ND$$

where $C$ is FLOPs, $N$ is the number of (active) parameters and $D$ is the number of training tokens (O01 derives the 6). For a fixed $C$ and $N$, $D$ is fixed. The only question is *which* $D$ tokens. That is the data team's job.

The evidence that quality wins is strong and recent:

- **FineWeb-Edu (2024).** Hugging Face asked Llama-3-70B-Instruct to score 460,000 web pages for educational value on a 0-5 scale, trained a small classifier on those labels, and kept only pages with score $\geq 3$. This removed most of FineWeb (15T tokens) and left 1.3T tokens. In their 350B-token ablation, MMLU went from 33% to 37% and ARC from 46% to 57% compared with unfiltered FineWeb ([Penedo et al., 2024](https://arxiv.org/abs/2406.17557)).
- **DCLM (2024).** DataComp-LM fixed the model and training code and let participants vary only the data. Their best filtered set trained a 7B model to 64% 5-shot MMLU on 2.6T tokens, about the same as Llama 3 8B (66%) with 6.6x less compute ([Li et al., 2024](https://arxiv.org/abs/2406.11794)).

But quality has a price: **unique tokens**. Model-based filters like FineWeb-Edu and DCLM remove about 90% of the data ([Nemotron-CC, 2024](https://arxiv.org/abs/2412.02595)). That is fine for a 1T-token run, but a 15T-token run would then repeat the small high-quality set many times. Nemotron-CC showed the trade-off: a strict high-quality subset beats DCLM by 5.6 MMLU points at 1T tokens, while for a 15T-token horizon a larger, more diverse 6.3T-token set (4.4T real + 1.9T synthetic rephrased) is what lets an 8B model beat Llama 3.1 8B by 5 MMLU points. So "quality vs quantity" is really "quality vs quantity **at your token horizon**":

- Short horizon (few tokens per parameter): filter hard, keep only the best.
- Long horizon (hundreds of tokens per parameter, which is where a 32B model in 2026 lives): keep more, rank by quality, upsample the best, rephrase the medium, and repeat no source more than a few times.

The gap between the two is closing. Generative Curation (Dec 2026) lets an LLM, guided by a written specification, do both HTML extraction and filtering. On a fixed Common Crawl pool it kept 13.5x as many tokens as DCLM and 1.3x as many as Nemotron-CC, and models from 157M to 2.9B parameters reached up to 12.9% lower bits per byte than both. A distilled fastText-plus-small-transformer cascade agrees with the LLM on 94.6% of decisions and built a released 17.1T-token corpus, Atlantic-CC ([GC-LLM](https://arxiv.org/abs/2612.02061)). Better filters give you more good tokens, not only fewer bad ones.

### Data as the differentiator between labs

By 2025 the frontier architecture recipe had largely converged: decoder-only transformer, RMSNorm, SwiGLU, RoPE, GQA or MLA, often MoE (see M10 and M11). Every serious lab knows it. Training frameworks are open (Megatron, TorchTitan). What is *not* shared:

- The **filtered pretraining corpus** and the classifiers that built it. Llama 3, Qwen3 and DeepSeek-V3 publish token counts and rough mix ratios, not the data. Some 2026 reports give less: Meta's Muse Glimmer 30B report (Oct 2026), which this course uses as an architecture blueprint, names its sources and filters but gives no token count or mix ([Muse Glimmer](https://arxiv.org/abs/2610.24628)).
- The **mix and schedule**: how much code, math and multilingual data, and how it changes over training.
- The **post-training data**: human preference annotations, SFT demonstrations, RL prompt sets and environments. These cost the most per example and are the most closely held.

A useful test: when two open-weight models of the same size and architecture differ by 10 points on a benchmark, look at the data section of their reports first. A late-2026 audit of the 64 model release reports linked from the Hugging Face transformers library found that only 5 give the data mix, token count and compute together (single author, values coded by LLMs and not yet checked by a human) ([LLMs Exposed](https://arxiv.org/abs/2611.20003)). Fully open projects (OLMo, SmolLM, Nemotron, K2-Horizon, DCLM) are the exception, and they are why you can learn this at all.

## What data each stage needs

Each stage of the lifecycle (O01) has a different *unit* of data, a different *source*, and changes a different thing in the model.

```mermaid
flowchart LR
    P[Pretraining<br/>10-40T tokens<br/>web, code, math, books] --> M[Mid-training<br/>0.1-2T tokens<br/>high-quality, long, reasoning]
    M --> S[SFT<br/>10^5-10^6 examples<br/>prompt, response]
    S --> D[Preference<br/>10^5 pairs<br/>prompt, chosen, rejected]
    D --> R[RL<br/>10^4-10^5 prompts<br/>+ verifier or environment]
    R --> E[Evaluation<br/>10^2-10^4 items per benchmark<br/>held out]
    E -. decisions .-> P
    E -. decisions .-> S
```

### Pretraining data

- **Unit:** raw documents, tokenized and packed into fixed-length sequences. No labels: the target is the next token.
- **Sources:** filtered web crawl (most of it), code, math, books, scientific papers, encyclopedias, forums, multilingual web (D02 lists them all).
- **What it changes:** almost all knowledge and general skill. This is where facts, languages and coding ability enter the weights.
- **Scale:** trillions of tokens, and still growing. 2024: Llama 3 15.6T, DeepSeek-V3 14.8T. 2025: Kimi K2 15.5T; Qwen3 36T in three stages (over 30T general, about 5T reasoning-heavy, then hundreds of billions at 32K context) ([Qwen3 report](https://arxiv.org/abs/2505.09388)); Nemotron 3 Nano 25T ([NVIDIA, Dec 2025](https://arxiv.org/abs/2512.20848)); OLMo 3 a 5.9T-token mix sampled from a ~9.3T-token pool ([Ai2 OLMo 3 blog](https://allenai.org/blog/olmo3)). 2026: DeepSeek-V4-Flash 32T and V4-Pro 33T ([DeepSeek-V4, Apr 2026](https://arxiv.org/abs/2606.19348)); Nemotron 3 Ultra about 20T ([NVIDIA, Dec 2026](https://huggingface.co/blog/nvidia/open-data-behind-nemotron-models)); Reflection AI's Beam 23.8T ([Beam, Nov 2026](https://arxiv.org/abs/2611.26358)); and, at your exact target size, the fully open K2-Horizon 32B dense model about 22T ([K2-Horizon, Nov 2026](https://arxiv.org/abs/2611.21003)).
- **A 2026 twist:** the web now contains a lot of model-generated text. DeepSeek-R1's authors note that some crawled pages contain many OpenAI-model answers, and DeepSeek-V4 added filters that remove "batched auto-generated and templated content" from web data to reduce the risk of model collapse (a model trained on its own kind of output slowly loses diversity). A Sep 2026 study measured the size of the problem: after FineWeb quality filtering, an AI-text detector (Pangram) labelled 27.5% of June 2026 web tokens as AI-generated, and 31.1% by August. Across 800 pretraining runs with different AI:human ratios, wild AI text first helped data-starved models and then hurt them, and it hurt models with a large human-token budget almost at once. Their advice: filter AI text when you want the model to predict human text, repeat human text before adding AI web text, and report validation loss on human and AI text separately ([Wild AI web text, Sep 2026](https://arxiv.org/abs/2609.40295)). For a 2026-27 crawl, plan an AI-text detector as a filter step.

### Mid-training data

- **Unit:** still documents and next-token loss, but a different mix, usually in the last 1-10% of training while the learning rate decays to zero (M14 covers the training side).
- **Sources:** the best web data (top quality buckets), math and code at high weight, instruction-like and question-answer text, synthetic reasoning traces, and long documents for context extension (D09).
- **What it changes:** sharpens math, code and reasoning; extends context length; makes the base model a better starting point for post-training.
- **Scale:** tens of billions to about 2T tokens. OLMo 3: 100B tokens sampled from a ~2.2T-token "Dolmino" pool, then 50B (7B model) or 100B (32B model) long-context tokens from a 639B-token "Longmino" pool ([OLMo 3 report](https://arxiv.org/abs/2512.13961)). SmolLM3: 100B tokens of long-context training plus 35B tokens of reasoning data seen for 4 epochs ([SmolLM3 blog](https://huggingface.co/blog/smollm3)). OLMo 2 32B: two Dolmino samples of 100B and 300B tokens. A 2026 high end is K2-Horizon 32B: four mid-training stages of 1.1T tokens at 32K context, 498B at 128K, 110B at 512K and 199B at 512K, about 1.9T in all, or about 8% of its pretraining tokens ([model card](https://huggingface.co/IFM/K2-Horizon-32B)). Long-context tokens cost more compute each than short ones, so mid-training's share of compute can be large: MiniMax-M4 (Dec 2026) reports mid-training at 20% and RL at 21% of its pretraining compute ([MiniMax-M4](https://arxiv.org/abs/2612.11484)).

### SFT data

- **Unit:** a conversation: system prompt, user turns, assistant turns (possibly with tool calls), rendered through a chat template. Loss only on assistant tokens (M15).
- **Sources:** human-written demonstrations, responses generated by stronger models, rejection-sampled outputs of your own model, long chain-of-thought traces (D10).
- **What it changes:** format, instruction following, the switch from "continue this document" to "answer this user", and (for reasoning models) the habit of thinking before answering.
- **Scale:** hundreds of thousands to a few million examples, a few billion tokens. Tülu 3 SFT: 939,344 prompts ([Tülu 3](https://arxiv.org/abs/2411.15124)). DeepSeek-V3: 1.5M instances. DeepSeek-R1 stage-3 SFT: about 800K samples (about 600K reasoning, 200K non-reasoning) ([DeepSeek-R1](https://arxiv.org/abs/2501.12948)). SmolLM3: 1.8B tokens. The top end is growing: Nemotron 3 Nano trained on over 18M SFT samples.

### Preference data

- **Unit:** a triple (prompt, chosen response, rejected response), sometimes a ranking or a scalar rating (D11).
- **Sources:** human annotators comparing two model outputs, or an LLM judge doing the same (AI feedback). Best when the responses come from the model being trained (on-policy).
- **What it changes:** which of several plausible answers the model prefers: helpfulness, tone, safety, length, refusals (M16).
- **Scale:** $10^5$ to $10^6$ pairs. Tülu 3 DPO mix: 271,409 pairs for the 8B model, 334,302 for the 70B. Llama 3 collected new human preference annotations in each of six post-training rounds ([Llama 3](https://arxiv.org/abs/2407.21783)).

### RL prompts, verifiers and environments

- **Unit:** a prompt plus a way to score an answer: a reference answer and a checker (math), unit tests (code), a constraint checker (instruction following), or a full environment (a repo and a test suite, a browser, a tool API) (D12).
- **Sources:** competition math and code, synthetic tasks, real software repositories, agent environments.
- **What it changes:** long reasoning, self-correction, tool use, persistence on multi-step tasks (M17). The model generates its own training trajectories; the prompt set only defines the *questions*.
- **Scale:** thousands to hundreds of thousands of prompts. Tülu 3 RLVR: 29,946 prompts (7,473 GSM8K, 7,500 MATH, 14,973 instruction-following constraints). Qwen3's reasoning RL used only 3,995 carefully chosen query-verifier pairs. The updated DeepSeek-R1 paper (Table 4) lists about 146K RL prompts: math 26K, code 17K, STEM 22K, logic 15K, general 66K. NVIDIA's seven public RL blends for the 550B Nemotron 3 Ultra hold about 338,000 prompts, about a quarter of them for instruction following ([NVIDIA, Dec 2026](https://huggingface.co/blog/nvidia/open-data-behind-nemotron-models)). Each prompt is sampled many times (for example 8-64 rollouts each), so the number of *generated* tokens is huge even though the prompt set is small.
- **2025-2026 shift: environments, not only prompts.** DeepSeek-V3.2 (Dec 2025) trained agents on about 85K tasks: 24,667 code-agent tasks and 5,908 code-interpreter tasks in real environments, 50,275 search-agent tasks, and 4,417 general-agent tasks in 1,827 environments that an agent synthesized itself; its RL compute exceeded 10% of the pretraining cost ([DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)). Building and checking environments is now a large part of the data team's work (D12).

### Evaluation data

- **Unit:** held-out items with a known answer or a grading rubric.
- **Sources:** public benchmarks, private held-out sets, human or LLM-judge rubrics (D13, M21).
- **What it changes:** nothing in the weights. It changes *your decisions*, which is why contamination (eval items leaking into training data) is so damaging.
- **Scale:** tens to tens of thousands of items per benchmark. MMLU has 14,042 test questions; HumanEval 164 problems; GPQA Diamond 198 questions; AIME 30 problems per year. Small sets mean large error bars: on a 30-question test, one question is 3.3 points.

### Scale at a glance

| Stage | Unit | Typical count | Tokens | Who makes it |
|---|---|---|---|---|
| Pretraining | document | billions of docs | $10^{13}$ (10-40T) | crawl + filtering pipeline |
| Mid-training | document | millions of docs | $10^{11}$-$10^{12}$ (0.1-2T) | top filtered buckets + synthetic |
| SFT | conversation | $10^5$-$10^7$ | $10^9$-$10^{10}$ | humans + stronger models |
| Preference | (prompt, chosen, rejected) | $10^5$-$10^6$ | $10^8$-$10^9$ | annotators or LLM judges |
| RL | prompt + verifier/env | $10^3$-$10^5$ | prompts small; rollouts large | curated + synthetic tasks and environments |
| Eval | item | $10^1$-$10^4$ per benchmark | tiny | benchmark authors + you |

The single most useful number: SmolLM3 used 1.8B SFT tokens against 11.2T pretraining tokens, a ratio of $1.8 \times 10^9 / 1.12 \times 10^{13} \approx 0.016\%$. Post-training data is tiny in tokens and huge in *effort per token*.

## Token budgets for a 30-40B model

### Chinchilla-optimal vs over-trained

The Chinchilla study ([Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)) found that for a fixed training compute $C$, loss is minimized with roughly

$$D_{\text{opt}} \approx 20N.$$

Derivation sketch: with $C = 6ND$, minimizing a loss of the form $L(N, D) = E + A/N^{\alpha} + B/D^{\beta}$ under the constraint gives $N_{\text{opt}} \propto C^{a}$ and $D_{\text{opt}} \propto C^{b}$ with $a \approx b \approx 0.5$, so $D/N$ is roughly constant, and their fits put that constant near 20 (M12 does the full derivation).

For $N = 32 \times 10^9$: $D_{\text{opt}} = 20 \times 32 \times 10^9 = 6.4 \times 10^{11} = 640$B tokens. For $N = 36 \times 10^9$: 720B tokens.

But Chinchilla minimizes *training* compute for a given loss. You will *serve* the model, and serving cost scales with $N$, so every lab trains smaller models far longer than Chinchilla says. Typical 2025-2026 ratios:

| Model | Params | Tokens | Tokens per parameter |
|---|---|---|---|
| Chinchilla-optimal 32B | 32B | 0.64T | 20 |
| OLMo 3 32B (2025) | 32B | 5.5T | ~170 |
| OLMo 2 32B (2025) | 32B | ~6T | ~190 |
| Your 32B at 15T | 32B | 15T | ~470 |
| K2-Horizon 32B (2026) | 32B | ~22T | ~690 |
| Qwen3-32B (2025) | 32B | ~36T | ~1,100 |
| Llama 3 8B (2024) | 8B | ~15T | ~1,900 |
| SmolLM3 (2025) | 3B | 11.2T | ~3,700 |

(OLMo 3 32B trained on 5.5T of its 5.9T-token mix; Qwen3 reports 36T tokens for the whole family.) For K2-Horizon the report gives 21.92T pretraining tokens and the model card 22.9T; either way about 700 tokens per parameter. For MoE models, count tokens per *active* parameter, since compute follows active parameters: DeepSeek-V4-Pro is 33T / 49B ≈ 670.

For a 30-40B model in 2026, a pretraining budget of **10-20T tokens** is a sensible target for a first run with limited compute (O02 makes the final choice: 15T); the best-funded labs now go to 20-36T, and K2-Horizon's fully open 32B dense run (2026) used about 22T. At 15T tokens and 32B parameters the run costs $6 \times 32 \times 10^9 \times 15 \times 10^{12} = 2.88 \times 10^{24}$ FLOPs.

### How many unique tokens can you get?

A 15T-token budget raises the real data question: **do you have 15T good tokens?**

- Epoch AI estimates the effective stock of human-generated public text at about 300T tokens (90% CI 100T-1,000T), and projects it will be fully used by frontier training runs sometime between 2026 and 2032 ([Villalobos et al.](https://arxiv.org/abs/2211.04325); [Epoch AI summary](https://epoch.ai/blog/will-we-run-out-of-data-limits-of-llm-scaling-based-on-human-generated-data)).
- But most of that is low quality. After strict quality filtering, English web gives a few trillion tokens: FineWeb-Edu 1.3T, Nemotron-CC 4.4T real tokens across all quality buckets.

When you lack unique tokens you have three tools:

1. **Repeat.** Muennighoff et al. found that up to about 4 epochs of repetition gives negligible change in loss compared with fresh data, and returns then decay to zero ([Muennighoff et al., 2023](https://arxiv.org/abs/2305.16264)). D07 covers the details. Frontier runs now repeat on purpose: Reflection AI's Beam (Nov 2026) trained on 23.8T tokens drawn from 13.7T unique tokens, 1.73 epochs on average, with a mix of 35% English web, 5% multilingual web, 35.5% code and 23.9% STEM. In 2026 there is a further reason to repeat: repeated human text is safer than fresh crawl that is about 30% AI-written.
2. **Rephrase.** Rewrite medium-quality documents with an LLM into cleaner or more varied forms (D08). Kimi K2 found that 10 rephrasings seen once (28.94 SimpleQA accuracy) beat the raw text seen 10 times (23.76). Synthetic tokens are now a large share of open corpora: K2-Horizon's pipelines made about 10T synthetic tokens for its 22T-token corpus, and nearly 17% of that corpus is reasoning trajectories.
3. **Widen.** Add multilingual web, more code, PDFs (Qwen3 used Qwen2.5-VL to extract text from a large volume of PDF-like documents), transcripts.

### Worked example: where 15T tokens come from

Split a 15T budget for a 32B model into source categories, then check epochs against the unique tokens you can get. Pool sizes below are **assumptions for illustration** (D02 builds a real inventory with licenses):

```python
budget = 15e12  # tokens
mix  = {"web_en": 0.60, "web_multilingual": 0.10, "code": 0.15,
        "math": 0.07, "books_papers_wiki": 0.05, "synthetic": 0.03}
pool = {"web_en": 6.3e12,           # Nemotron-CC-sized English web (real + rephrased)
        "web_multilingual": 3.0e12, # assumed, after filtering
        "code": 0.8e12,             # assumed, permissive + deduplicated
        "math": 0.15e12,            # assumed, math web + papers
        "books_papers_wiki": 0.4e12,# assumed
        "synthetic": 0.5e12}        # assumed, generated in-house
for k, w in mix.items():
    tokens = w * budget
    print(f"{k:18s} {tokens/1e12:5.2f}T  epochs = {tokens/pool[k]:4.2f}")
```

Output:

```text
web_en              9.00T  epochs = 1.43
web_multilingual    1.50T  epochs = 0.50
code                2.25T  epochs = 2.81
math                1.05T  epochs = 7.00
books_papers_wiki   0.75T  epochs = 1.88
synthetic           0.45T  epochs = 0.90
```

Read it like a data engineer:

- Web and books are fine (under 2 epochs).
- Code at 2.8 epochs is acceptable (under ~4).
- **Math at 7 epochs is a problem.** Either cut math to about 4% (0.6T tokens, 4 epochs), generate more math data (synthetic problems and rephrased math pages), or move most of the math into a later stage with fewer total tokens. Real labs do all three: SmolLM3 kept math at 3% for the first 8T tokens and raised it to 10%, then 13%, only in the last ~3T tokens.

This is the core habit: **every mix weight implies an epoch count, and the epoch count must be sane.**

## The standard pretraining data pipeline

### The pipeline in one diagram

Every open pretraining corpus since 2023 (RefinedWeb, Dolma, FineWeb, DCLM, Nemotron-CC) uses roughly the same pipeline. The lessons D03-D07 and D14 each cover one or two boxes.

```mermaid
flowchart TD
    A[Raw sources<br/>Common Crawl WARC, code repos,<br/>PDFs, books, papers] --> B[URL filtering<br/>blocklists, adult, spam domains]
    B --> C[Text extraction<br/>HTML to text: trafilatura, resiliparse<br/>PDF to text: OCR / VLM]
    C --> D[Language ID<br/>fastText / GlotLID]
    D --> E[Heuristic filters<br/>Gopher, C4, repetition rules]
    E --> F[Deduplication<br/>exact, MinHash near-dup, substring]
    F --> G[Model-based quality filtering<br/>fastText / LLM-labelled classifiers,<br/>AI-generated text detector]
    G --> H[Safety and PII<br/>toxicity, PII redaction]
    H --> I[Decontamination<br/>remove eval overlaps]
    I --> J[Mixing and scheduling<br/>weights, upsampling, stages]
    J --> K[Tokenize, shuffle, shard<br/>packed sequences]
    K --> L[Training]
    L -. ablation results .-> B
    L -. ablation results .-> G
    L -. ablation results .-> J
```

What each box is for, in one line:

- **URL filtering** — cheap removal of known bad domains before you pay for extraction (D03).
- **Text extraction** — turning HTML or PDF into clean text; extraction quality is a large and underrated effect (D03).
- **Language ID** — route each document to the right language pipeline (D03, D06).
- **Heuristic filters** — rules like "too few words", "too many symbols", "too many repeated lines" (D03).
- **Deduplication** — remove copies and near-copies to avoid wasted compute and memorization (D04).
- **Model-based quality filtering** — classifiers that score "educational" or "high quality", and, newer, a detector for AI-generated web text (D05).
- **Safety and PII** — remove toxic content, redact emails, phone numbers, IDs (D05).
- **Decontamination** — remove text overlapping with your benchmarks (D13).
- **Mixing** — choose weights and stages (D07).
- **Tokenize and shard** — produce the files the data loader reads (D14).

### Yield: how much survives

The pipeline is a funnel, and the numbers are sobering. A single Common Crawl snapshot holds 2-3 billion pages (D02). FineWeb (in its 2024 paper version) processed 96 snapshots into 15T tokens of English text. Model-based filters then keep roughly 10%. The order of the boxes matters for cost: cheap filters (URL, language, heuristics) run first so the expensive ones (MinHash, classifiers, LLM rephrasing) see less data.

A subtle FineWeb finding shows why you cannot reason about each box alone. Deduplicating *globally* across all 96 snapshots left about 4T tokens and gave little improvement over not deduplicating at all; deduplicating *each snapshot separately* kept about 20T tokens and matched RefinedWeb. Global dedup had removed many good documents that legitimately recur across years and kept a residue of lower-quality unique pages. Every box interacts with every other box, which is why the dashed "ablation results" arrows in the diagram are the most important arrows.

## The post-training data flywheel

Pretraining data is built once (per model generation) by a pipeline. Post-training data is built in **loops**: the current model generates candidate data, a filter (humans, a reward model, a verifier, an LLM judge) selects the good parts, the next model is trained on them, and it then generates better candidates.

```mermaid
flowchart LR
    A[Prompts<br/>curated, synthetic, user logs with consent] --> B[Current model<br/>samples K responses]
    B --> C[Select<br/>humans, reward model,<br/>verifier, LLM judge]
    C --> D[New data<br/>SFT demos, preference pairs,<br/>RL prompts by difficulty]
    D --> E[Train next model<br/>SFT, DPO, RL]
    E --> F[Evaluate<br/>find weak skills]
    F -->|targeted prompts| A
    E -->|better sampler| B
```

Three published versions of the loop:

- **Llama 3 (2024).** Six rounds. In each round Meta collected new human preference annotations on outputs of the latest models, trained a reward model, used it for **rejection sampling** (generate several responses, keep the highest-scored one as SFT data), ran SFT, then DPO. Each round's model generated the next round's candidates.
- **DeepSeek-R1 (2025).** A few thousand "cold-start" long chain-of-thought examples → RL → rejection sampling from the RL checkpoint to build about 600K reasoning samples (plus about 200K non-reasoning samples) → SFT → RL again. The RL model became the data generator for the next SFT.
- **Tülu 3 (2024).** An open version: SFT on a curated mix, on-policy preference data generated by comparing outputs of the SFT model against other models and judging with an LLM, then RL with verifiable rewards on prompts selected for being checkable.
- **DeepSeek-V4 (2026): specialists, then distillation.** For each domain (math, code, agents, instruction following) a separate expert is trained from the base model with SFT and then GRPO RL. One unified student is then trained by **on-policy distillation**: the student generates its own answers and learns to match the token distributions of the expert teachers on them (a reverse-KL loss), with more than ten teachers. This replaced V3.2's single mixed-RL stage ([DeepSeek-V4](https://arxiv.org/abs/2606.19348)). NVIDIA's Nemotron 3 Ultra (June 2026) also uses multi-teacher on-policy distillation ([report](https://arxiv.org/abs/2606.15007)), and MiniMax-M4 (Dec 2026) takes it furthest: 28 domain-specialist RL experts trained in parallel on several clusters, then merged into one model this way.

The 2026 shape changes what the data team builds: a separate SFT set, RL prompt set and reward model *per domain*, plus a pool of prompts on which the student samples during distillation. Many human-preference rounds (Llama 3 style) are still used for chat style and safety, but the heavy lifting has moved to verifiable rewards, environments and distillation.

Why loops instead of one big dataset? Two reasons. **On-policy data** (from your own model) teaches the model about its *own* mistakes; preferences between two outputs of another model teach less (D11). And **skills compound**: a model that can reason better produces better reasoning traces to train on. The evaluation box drives the loop: whichever skill is weakest gets new targeted prompts in the next round.

## What a data team does day to day

### Ablations with small-model proxies

The core activity is the **data ablation**: train two small models that differ only in the data, evaluate both, and keep the better data. Everything else (model size, tokens, hyperparameters, seeds, eval suite) is fixed.

The cost math decides how many ablations you can afford. FineWeb's ablation models had 1.71B parameters and trained on ~28B tokens:

$$C_{\text{ablation}} = 6 \times 1.71 \times 10^{9} \times 2.8 \times 10^{10} = 2.87 \times 10^{20}\ \text{FLOPs}.$$

At 40% MFU on an H100 (989 TFLOP/s dense BF16 peak), that is

$$\frac{2.87 \times 10^{20}}{989 \times 10^{12} \times 0.40 \times 3600} \approx 202\ \text{H100-hours},$$

about one 8-GPU node for one day. The full 32B, 15T run is $2.88 \times 10^{24}$ FLOPs, about **10,000x** one ablation. So a data team can run hundreds of ablations for a few percent of the main run's compute. That is the budget logic behind "planning > training".

```python
def ablation_h100_hours(n_params: float, tokens: float, mfu: float = 0.40) -> float:
    """GPU-hours for one data ablation, from C = 6ND on H100 (989 TFLOP/s BF16 dense)."""
    return 6 * n_params * tokens / (989e12 * mfu * 3600)

print(ablation_h100_hours(1.71e9, 28e9))    # ~202: a FineWeb filter ablation
print(ablation_h100_hours(1.71e9, 350e9))   # ~2,521: a long confirmation run
print(ablation_h100_hours(150e6, 15e9))     # ~9.5: a tiny 150M screening run
```

A good ablation discipline:

1. **One change at a time.** Same tokenizer, same token count, same seed set, same eval suite.
2. **Same number of tokens, not same number of documents.** A filter that removes 50% of documents changes epochs; compare at equal training tokens.
3. **Multiple seeds** for close calls. Two runs that differ only in seed can differ by a point or more on small, noisy benchmarks.
4. **Confirm at a larger scale** before betting the big run: screen many options at small scale, confirm the top 2-3 at a larger scale.

### Which signals to trust at small scale

Small models score near chance on many benchmarks (MMLU at 25% is chance for 4 options), so differences are noise. The data team picks evals that *move* at small scale:

- Benchmarks with early signal: HellaSwag, ARC, PIQA, and MMLU in "cloze" form (score the likelihood of each answer text instead of asking for a letter; M21).
- **Continuous metrics** beat accuracy. Ai2's DataDecide study trained models on 25 corpora up to 1B parameters and 100B tokens with 3 seeds. Ranking the corpora by a single 150M-parameter run got about 80% of pairwise comparisons between corpora right at 1B, and continuous likelihood metrics made benchmarks like MMLU, ARC, HellaSwag, MBPP and HumanEval more than 80% predictable using 0.01% of the compute ([DataDecide, 2025](https://arxiv.org/abs/2504.11393)).
- Validation loss on held-out *clean* text (for example a slice of high-quality books or code) as a sanity check, but never as the only metric: a filter that keeps only Wikipedia-like text lowers Wikipedia loss and can hurt everything else.

Two 2025 practices make ablations cheaper:

- **Label once, filter later.** Qwen3 labelled over 30T tokens with educational value, field, domain and safety, then tuned the mix at the level of single documents with small proxy models. OLMo 3 sorted web text into 24 topics x 20 quality buckets (480 subsets) and searched mixes over those buckets with many small proxy runs ("swarms"). With labels stored, a new filter or mix is a query, not a re-crawl.
- **Microanneals for mid-training data.** OLMo 3 tests each candidate mid-training source with a short anneal from a pretraining checkpoint: 5B tokens of the candidate plus 5B web tokens, learning rate decayed to zero. It compares the result with a baseline anneal on 10B web-only tokens. This measures what the source does in the final phase, at a small cost.

The known pitfall: **some effects only appear at scale.** Llama 3 found that annealing on high-quality math and code data improved the 8B model's GSM8K by 24.0% and MATH by 6.4% but had negligible effect at 405B. Small-model proxies rank *data quality* well; they are worse at predicting how much a capability-specific dataset helps a much larger model (D07).

### Data cards and documentation

Every dataset the team produces gets a card: what sources, what filters with what thresholds, what was removed and why, token counts per source, licenses, known risks (PII, toxicity, contamination), and version. The two standard templates are Datasheets for Datasets ([Gebru et al., 2018](https://arxiv.org/abs/1803.09010)) and Data Cards ([Pushkarna et al., 2022](https://arxiv.org/abs/2204.01075)). D02 covers what goes in them and why provenance matters legally; D14 covers lineage tracking at scale.

The practical reason is selfish: six months later, when the 32B model is strangely bad at some task, you need to know exactly what went into it. Without a card and a version id per shard, you cannot answer "which filter removed all the chess notation?"

### A week in the life

A realistic week for a small data team building a 32B model's corpus:

- **Monday:** read the latest ablation results; one quality-classifier threshold raised ARC by 1.5 points but cut code-adjacent web pages. Open a ticket.
- **Tuesday:** look at 200 random documents from the bucket the classifier rejected. (Reading raw data is the highest-value activity a data person does, and the most skipped.)
- **Wednesday:** write a new heuristic rule; launch 4 ablations (2 thresholds x 2 seeds) at 1.7B / 28B tokens.
- **Thursday:** run decontamination against the updated eval suite; update the data card and the per-source token counts.
- **Friday:** post-training side: sample 8 responses per prompt from the latest SFT checkpoint, run the verifier, drop prompts that are all-correct or all-wrong, and ship the filtered set to the RL team.

## How frontier labs do it

- **Llama 3 (Meta, 2024):** 15.6T tokens; final mix roughly 50% general knowledge, 25% math and reasoning, 17% code, 8% multilingual; mix chosen with scaling-law experiments on small models, then confirmed on a larger model; a knowledge classifier to downsample over-represented web categories; annealing on high-quality data at the end; six post-training rounds of human preference collection, rejection sampling, SFT and DPO.
- **Qwen3 (Alibaba, 2025):** 36T tokens in 119 languages and dialects; text recognized from PDF-like documents with Qwen2.5-VL and refined with Qwen2.5; trillions of synthetic tokens (textbooks, QA, instructions, code) from Qwen2.5, Qwen2.5-Math and Qwen2.5-Coder; three pretraining stages (general, reasoning, long context).
- **DeepSeek-V3 / R1 (2024-2025):** 14.8T tokens with a higher share of math and code than V2 and more languages beyond English and Chinese; V3 SFT on 1.5M instances, with reasoning data generated by an internal R1 model and non-reasoning data from DeepSeek-V2.5 checked by humans; R1 built its SFT data by rejection sampling from its own RL checkpoint.
- **DeepSeek-V4 (Apr 2026):** 32T tokens (Flash) and 33T (Pro), built on top of V3's data; new filters for batched auto-generated and templated web pages; more multilingual data; emphasis on long documents (scientific papers, technical reports); agentic coding data added during mid-training. Post-training: per-domain experts (SFT then GRPO), merged by on-policy distillation from more than ten teachers. Mix proportions and SFT sizes are not disclosed ([DeepSeek-V4](https://arxiv.org/abs/2606.19348)).
- **DeepSeek-V3.2 (Dec 2025):** about 85K agentic RL tasks, including 4,417 tasks in 1,827 synthesized environments (kept only if pass@100 > 0, so every task is solvable); RL compute above 10% of pretraining.
- **Nemotron 3 family (NVIDIA, Dec 2025-2026):** Nano and Super about 25T tokens, Ultra about 20T; Nano used more than 3T new unique tokens in 15 data categories and over 18M SFT samples, with RL across many environments trained jointly. In Dec 2026 NVIDIA listed the 72 public Hugging Face datasets behind seven Nemotron 3/3.5 models: Nemotron-CC supplies 9.1T tokens of Ultra's mix, and seven RL blends hold about 338,000 prompts. NVIDIA says the released data is "a subset" of what it trained on, and for images it releases annotations and pointers, not the images ([catalog](https://huggingface.co/blog/nvidia/open-data-behind-nemotron-models)). This is the most complete open source list for a 2026 data plan.
- **K2-Horizon (MBZUAI Institute of Foundation Models; model card Sep 2026, report Nov 2026):** six fully open models from 0.9B to 375B-A23B, with pretraining data, intermediate checkpoints, training logs and code. The 32B dense model is the closest open match to this course's target, and its card gives every stage: pretraining 22.9T tokens at 8K context; mid-training 1.1T (32K), 498B (128K), 110B (512K), 199B (512K); SFT 219B then 50B at 512K ([card](https://huggingface.co/IFM/K2-Horizon-32B)). A 36B-A4B MoE trained on the same data trails the dense 32B by 1.2-3.7 points at the end of pretraining (MMLU, GSM8K, HellaSwag, HumanEval) with about one-seventh the active parameters ([report](https://arxiv.org/abs/2611.21003)), which gives you a same-data dense-vs-MoE pair.
- **Reflection AI Beam (Oct 2026; report Nov 2026):** 501.3B total / 23.4B active MoE; 23.8T training tokens from 13.7T unique (1.73 epochs on average); mix 35% English web, 5% multilingual, 35.5% code, 23.9% STEM. A rare exact mix from a 2026 frontier-class run.
- **Muse Glimmer 30B (Meta, Aug 2026; report Oct 2026):** web, code, STEM, multilingual text and images, filtered by rules, classifier scores and "aggressive deduplication" and decontaminated; synthetic reasoning traces and agentic data enter in mid-training. No token count or mix. One usable number: its tokenizer was trained on 35% code, 35% multilingual, 15% math and 15% English text.
- **Kimi K2 (Moonshot, 2025):** 15.5T tokens over web text, code, mathematics and knowledge; large-scale rephrasing of knowledge data (at most twice per corpus) and math rewritten into "learning-note" style, to get more value out of scarce high-quality tokens.
- **OLMo 3 (Ai2, 2025):** fully open model flow: Dolma 3 pool (~9.3T) → Dolma 3 Mix (5.9T) for pretraining → Dolmino (100B from ~2.2T) for mid-training → Longmino (~50B from 639B) for long context → Dolci SFT, DPO and RL sets for post-training.
- **SmolLM3 (Hugging Face, 2025):** 11.2T tokens in three stages; web share falls from 85% to 75% to 63%, code rises from 12% to 15% to 24%, math from 3% to 10% to 13%; the recipe, data mixtures and many ablations published, which makes it the best small-scale template for your own mix.
- **Nemotron-CC (NVIDIA, 2024):** an ensemble of three quality classifiers sorts 99 Common Crawl snapshots into 20 quality buckets; low-quality buckets are rephrased by an LLM rather than discarded; result 6.3T tokens tuned for long (15T) horizons.
- **Closed labs (2025-2026 model cards):** they confirm the building blocks and give no numbers. The Gemini 3 Pro card lists public web data, licensed data, user data, and synthetic data, processed with "deduplication, honoring robots.txt, safety filtering" and quality filtering ([card](https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-3-Pro-Model-Card.pdf)). The GPT-5 system card lists public internet data, partner data and data from users and human trainers, with filtering "to reduce personal information" ([card](https://deploymentsafety.openai.com/gpt-5)). Do not invent mixes for closed models.

## Common mistakes and misconceptions

- "More data is always better" → At fixed compute, more *junk* means fewer good tokens. Filter by quality, then check you still have enough unique tokens for your horizon.
- "The strictest filter wins" → Only at short horizons. A filter keeping 10% of the web forces many epochs in a 15T-token run; at long horizons a larger, ranked, partly rephrased set wins (Nemotron-CC).
- "Synthetic data is a free extra source" → Model-generated text is already in the crawl (about 30% of FineWeb-filtered web tokens by mid-2026), and too much of it hurts long-horizon runs. Filter wild AI text, keep a floor of real data, and track the synthetic data you add on purpose.
- "Post-training data needs to be big" → It needs to be *right*. SFT is about 0.02% of pretraining tokens; preference and RL sets are smaller still. Quality, diversity and on-policy-ness matter far more than count.
- "Pick mix weights first, check availability later" → Every weight implies an epoch count. A 7% math weight on a 150B-token math pool in a 15T run means 7 epochs, past the ~4-epoch limit.
- "Ablate by comparing filtered vs unfiltered data for the same number of documents" → Compare at equal training tokens, with the same seeds and evals; otherwise you measure dataset size, not quality.
- "Small-model results always transfer" → Data-quality rankings transfer reasonably (about 80% from 150M to 1B in DataDecide); the *size* of capability-specific gains often does not (Llama 3 annealing helped 8B much more than 405B).
- "Evaluation data is separate from training data" → If you do not actively decontaminate, benchmark items leak into web crawls and synthetic data, and your evals stop measuring anything.

## Read more

- [FineWeb: decanting the web for the finest text data at scale (2024)](https://arxiv.org/abs/2406.17557) — the clearest public account of a pipeline built entirely from ablations.
- [DataComp-LM (2024)](https://arxiv.org/abs/2406.11794) — data as a controlled benchmark; strong evidence that filtering beats scaling raw data.
- [Nemotron-CC (2024)](https://arxiv.org/abs/2412.02595) — the quality vs quantity trade-off at a 15T-token horizon.
- [DataDecide (2025)](https://arxiv.org/abs/2504.11393) — how well small-scale data experiments predict larger ones, and which metrics to use.
- [The Llama 3 Herd of Models (2024)](https://arxiv.org/abs/2407.21783) — data mix, annealing and six rounds of the post-training flywheel.
- [Tülu 3 (2024)](https://arxiv.org/abs/2411.15124) — an open, fully documented SFT, preference and RLVR data recipe.
- [Scaling Data-Constrained Language Models (2023)](https://arxiv.org/abs/2305.16264) — the ~4-epoch rule for repeating data.
- [How Much Is an AI Token Worth? (2026)](https://arxiv.org/abs/2609.40295) — how much of the 2026 web is AI-written, and when that text helps or hurts pretraining.
- [K2-Horizon (2026)](https://arxiv.org/abs/2611.21003) — a fully open 32B dense and 36B-A4B MoE on one 22T-token corpus, with data, checkpoints and logs: the closest open reference run for this course.
- [The Smol Training Playbook (Hugging Face, 2025)](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) — a practical walk through data decisions, ablations and failures for SmolLM3.
- [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348) — section 4.1 (data) and section 5 (specialists, then on-policy distillation): the current shape of a frontier data flow.
- [OLMo 3 (2025)](https://arxiv.org/abs/2512.13961) — the most complete open account of a 32B model's data, from pool to mid-training microanneals to post-training sets.

## Key terms

- **Token budget** — the total number of training tokens $D$ for a run; with $N$ fixed it sets compute through $C \approx 6ND$.
- **Tokens per parameter** — $D/N$; about 20 is Chinchilla-optimal, 2025-2026 models use 100-4,000.
- **Wild AI-generated text** — model-written text that is already on the web and enters a crawl unintentionally, as opposed to synthetic data you generate on purpose.
- **Unique tokens** — distinct tokens available after filtering and dedup; the budget divided by unique tokens gives epochs.
- **Epoch (of a source)** — one full pass over that source; up to ~4 is nearly as good as fresh data.
- **Mid-training** — a late phase of pretraining on a smaller, higher-quality, often long-context mix while the LR decays.
- **SFT data** — (prompt, response) conversations; loss on the assistant tokens only.
- **Preference data** — (prompt, chosen, rejected) triples or rankings used for reward models and DPO.
- **RLVR prompt set** — prompts with a programmatic checker (answer match, unit tests, constraints).
- **On-policy data** — data sampled from the model being trained, as opposed to from other models.
- **Rejection sampling** — generate several responses, keep the best by a reward model or verifier, train on it.
- **Data flywheel** — the loop where each model generates and filters the data that trains the next one.
- **Data ablation** — two training runs that differ only in data, used to decide a data choice.
- **Small-model proxy** — a cheap model (150M-2B) used in ablations to predict which data works best at scale.
- **Data card** — a structured document describing a dataset's sources, processing, statistics, licenses and risks.
- **On-policy distillation** — the student samples its own answers and is trained to match one or more teacher models' token distributions on them.
- **Microanneal** — a short anneal (LR decayed to zero) on one candidate data source, used to measure that source's effect on the final phase cheaply.
