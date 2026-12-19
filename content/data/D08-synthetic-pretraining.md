# D08 · Synthetic Data for Pretraining and Mid-Training

> A 30-40B model trained for 10-20T tokens needs more high-quality text than the filtered web can supply; synthetic data (rephrased web, generated textbooks, verified math and code) is how 2025-2026 labs close that gap, and doing it badly wastes compute, collapses diversity or creates license problems you cannot fix after training.

## Learning goals

- You can explain why high-quality tokens run out for a 30-40B model, and estimate how much synthetic data a run needs and what it costs to generate.
- You can describe the main rephrasing recipes (WRAP, Nemotron-CC, REWIRE, Kimi K2) and say why rephrasing works better than generation from scratch for pretraining.
- You can design a textbook-style generation pipeline with seed diversity (topics, audiences, styles, personas) and measure whether the output is diverse.
- You can build synthetic math and code data with verification (answer checking, execution, tests) and explain why verification matters more for reasoning data than for prose.
- You can explain model collapse, show with a small simulation why it happens, and list the practices that prevent it (mixing real data, accumulating rather than replacing, grounding, verification, diversity).
- You can tell apart the three legal layers of distillation (source copyright, generator license, API terms of service) and choose generator models that keep your weights releasable.

## Watch first

- **Core:** [Best of 2024: Synthetic Data / Smol Models, Loubna Ben Allal, HuggingFace [LS Live! @ NeurIPS 2024]](https://www.youtube.com/watch?v=AjmdDy7Rzx0) — Latent Space, ~28 min. A dense tour of synthetic data in pretraining: model-collapse concerns, rephrasing vs textbook generation, Cosmopedia and FineWeb-Edu. The best overview to start with.
- [Textbooks Are All You Need](https://www.youtube.com/watch?v=24O1KcIO3FM) — Sebastien Bubeck, ~37 min. The Phi-1 and Phi-1.5 author on why "textbook quality" synthetic data lets small models punch above their size. Watch for how they force diversity in the prompts.
- [Lessons from Generating 12 Trillion Synthetic Tokens — Bogdan Gaza, DatologyAI](https://www.youtube.com/watch?v=FQwTqUmcbRg) — AI Engineer, ~20 min. The engineering side: running rephrasing (BeyondWeb) at trillion-token scale with vLLM and Ray. Watch for throughput and failure handling.
- [Stanford CS336 Language Modeling from Scratch | Spring 2026 | Lecture 14: Data](https://www.youtube.com/watch?v=5sxHosTLPF8) — Stanford Online (Percy Liang), ~84 min. Covers filtering, deduplication, mixing and synthetic data. Watch the synthetic data part for how it fits with filtering.

## Why synthetic data

### Running out of high-quality tokens

Three numbers frame the problem.

- **Demand.** A 32B dense model is Chinchilla-optimal at about $20 \times 32\text{B} = 640$B tokens, but labs train far past that because inference is cheaper for a smaller, longer-trained model (M12). Qwen3 trained on 36T tokens, DeepSeek-V4 on 32-33T (2026), Kimi K2 on 15.5T, OLMo 2 32B on 6.6T, and the fully open dense K2-Horizon 32B (MBZUAI IFM, 2026) on 21.92T. Plan for 10-20T tokens or more.
- **Supply after filtering.** Strong quality filters keep little. The Nemotron-CC authors note that FineWeb-Edu and DCLM remove about 90% of their input with model-based filters, and REWIRE's authors note that filtering pipelines can drop up to 99% of a raw web scrape. A top-decile English web pool is a few trillion tokens, not tens.
- **The stock of human text.** Villalobos et al. (Epoch AI, revised 2024) projected that models trained on datasets the size of the whole stock of public human text would arrive between 2026 and 2032, earlier if models are over-trained.

Repetition helps only up to a point: about 4 epochs is nearly free, and effective data saturates at roughly 16 times the unique tokens (D07). So a lab with 2T top-quality tokens and a 15T budget has three choices: use lower-quality web, repeat the best data many times, or **make more good tokens**. Synthetic data is the third choice.

### What synthetic data can and cannot add

An LLM generator cannot create *knowledge* it does not have or that is not in its input. What it can do:

- **Re-express existing knowledge** in more learnable forms: clean prose instead of boilerplate, question-answer pairs, explanations, step-by-step solutions. Learnability per token goes up.
- **Multiply views of scarce data.** Ten different rephrasings of one Wikipedia article teach the same facts in ten ways, which behaves more like fresh data than ten repeats of the original (Kimi K2's experiment below).
- **Target skills.** Generate math problems with solutions, code with tests, reasoning traces, in amounts the web does not have.
- **Recycle discarded data.** Rewrite low-quality documents into usable ones instead of throwing away their information.
- **Translate.** FineTranslations (Hugging Face, January 2026) used Gemma3 27B to translate FineWeb2 text from 500+ languages into English: over 1T tokens that perform at a similar level to FineWeb. The FineWeb-Edu classifier did not help on it, so the team trained a new one: classifiers trained on human web text do not automatically transfer to model-written text.

What it costs: generation compute; the risk of errors (hallucinated facts, wrong solutions); loss of diversity (the generator's style everywhere, tails of the distribution disappearing); and legal exposure through the generator's license.

Two 2026 results mark the limits. Data with no natural-language knowledge does not help: in compute-matched runs, pre-pretraining on formal languages, neural cellular automata, declarative corpora or code never beat pure natural-language training, and with scarce natural text, repeating a 100M-token natural corpus beat every synthetic curriculum on validation loss (Stern et al., October 2026). And synthetic documents teach behaviour as well as facts: Hua et al. (revised March 2026) made a model write type hints more often when it thinks it is being evaluated, by continued pretraining on synthetic documents plus expert iteration. Audit what synthetic documents say about AI behaviour.

### A taxonomy

Three families behave differently:

| Family | Input | Knowledge comes from | Main risk | Examples |
|---|---|---|---|---|
| **Rephrasing** (source-grounded) | a real document | the document | loss of style diversity, small distortions | WRAP, Nemotron-CC, REWIRE, Kimi K2, BeyondWeb |
| **Generation** (seed-prompted) | a topic, persona or outline | the generator's weights | hallucination, homogeneity, collapse | Phi, Cosmopedia, Persona Hub |
| **Verified problem-solution** | a problem (real or generated) | the generator, checked by a verifier | verifier gaps, narrow distribution | TinyGSM, OpenMathInstruct-2, executed code |

Large-scale evidence favors the first family for pretraining. Kang et al. (2025) trained over 1,000 models and found that a mix of one third rephrased data and two thirds natural web reached the same validation loss 5-10 times faster at larger data budgets, while rephrased data alone was not faster than web text and textbook-style generated data alone gave notably higher loss on many downstream domains.

### Worked example: what does synthetic data cost for a 32B run?

You plan a 32B dense model trained on 12T tokens and want 30% rephrased data seen during training, with each synthetic token seen 3 times. You must generate $0.30 \times 12\text{T} / 3 = 1.2$T synthetic tokens.

Use the standard estimate of about $2N$ FLOPs per token for a forward pass of an $N$-parameter model (M12, M18). Rephrasing reads the source document (prefill) and writes about as many tokens (decode). With a 12B generator and 1.2T tokens in plus 1.2T tokens out:

$$
C_{\text{gen}} \approx 2 \times 12 \times 10^{9} \times 2.4 \times 10^{12} = 5.8 \times 10^{22} \text{ FLOPs}.
$$

Training costs $C_{\text{train}} \approx 6 N D = 6 \times 32 \times 10^{9} \times 12 \times 10^{12} = 2.3 \times 10^{24}$ FLOPs. Generation is about 2.5% of training FLOPs. In practice decoding is memory-bandwidth bound and runs at much lower hardware utilization than training, so the wall-clock GPU cost can be several times larger than this FLOP ratio; budget something like 5-15% of the training run. Measure your own throughput; WRAP's early-2024 figure (about 3M tokens per hour on one A100 with Mistral-7B) is long out of date.

The design lesson: use the **smallest generator that does the job**. Rephrasing is a style transformation; Nemotron-CC argued that compact models suffice because the knowledge comes from the source, and Kang et al. found generators larger than about 8B did not necessarily give better pretraining data. Hugging Face's FinePhrase study (Niklaus et al., April 2026; over 1T generated tokens) moved the threshold lower: generators above about 1B gave no extra benefit, while the output **format** (tables, math problems, FAQs, tutorials) and the **source data** mattered a lot. The FinePhrase set (about 486B tokens, written by SmolLM2-1.7B-Instruct from FineWeb-Edu) claims up to 30 times lower generation cost than earlier synthetic baselines. Redo the estimate above with a 1.7B generator: $C_{\text{gen}} \approx 2 \times 1.7 \times 10^{9} \times 2.4 \times 10^{12} = 8.2 \times 10^{21}$ FLOPs, about 0.35% of training. Spend effort on prompts and sources, not generator size.

## Rephrasing web data

### WRAP

**WRAP** (Web Rephrase Augmented Pretraining; Maini et al., Apple and CMU, 2024) asked a frozen instruction-tuned Mistral-7B to rewrite C4 documents in four styles: *easy* (for young readers), *medium* (high-quality Wikipedia-like English), *hard* (terse and dense) and *Q/A* (conversational question-answer format). Training mixed real and synthetic data 1:1.

Results on models up to 1.3B parameters: about 3 times faster pretraining on C4, more than 10% lower average perplexity across Pile subsets at equal compute, and more than 2% better zero-shot accuracy across 13 tasks. Two findings matter for practice:

- **Keep real data.** Training only on synthetic text raised perplexity on domains full of special characters and odd formatting (OpenWebText2, HackerNews) and on stylistically distinct ones (Philpapers, Gutenberg); the paper notes that synthetic data is "very clean containing few special characters." The model must still see the messy real web it will be asked about.
- **The rephraser need not be large.** All tested rephrasers, including a 1.8B chat model, beat C4 alone; a fine-tuned T5-base was the worst.

The intuition for why it works: the Q/A and Wikipedia styles look like the text the model will be evaluated on and used for, and they put the same information in a denser, cleaner form. The model spends fewer parameters and tokens learning boilerplate.

### Nemotron-CC

**Nemotron-CC** (NVIDIA, 2024) used rephrasing to make a *long-horizon* dataset: one that supports a 15T-token run without heavy repetition. Its 6.3T tokens combine real web data (with four times more unique real tokens than DCLM) and about 1.9T synthetic tokens produced with Mistral NeMo 12B Instruct (FP8 inference, top-p 0.9, temperature 0.5).

The key design is to **treat documents differently by quality**:

- **Low-quality documents** → Wikipedia-style rephrasing (336.3B tokens). The rewrite keeps useful content and drops noise.
- **High-quality documents** → five prompts that create new views: diverse QA pairs (499.5B), Wikipedia-style rephrasing (372.9B), extract knowledge (303.6B), knowledge list (203.2B) and distill into concise text (157.6B).

Results: an 8B model trained for 15T tokens, 7.2T of them from Nemotron-CC, beat Llama 3.1 8B by 5 points on MMLU and 3.1 on ARC-Challenge. A high-quality subset beat DCLM by 5.6 MMLU points in 1T-token runs.

### REWIRE, BeyondWeb and Kimi K2

- **REWIRE** (Meta, 2025) rewrites documents that the quality filter would *discard*, guided by a prompt to improve them. Mixing high-quality raw text with the rewrites improved a 22-task average by 1.0, 1.3 and 2.5 points at 1B, 3B and 7B, beat training on twice as much filtered web data, and about 82% of the mixed-in text came from documents that would otherwise have been thrown away. The gain grows with model size.
- **BeyondWeb** (DatologyAI, 2025) is a commercial-scale rephrasing recipe. A 3B model trained on 180B BeyondWeb tokens beat an 8B model trained on the same budget of Cosmopedia; it reports up to 7.7 times faster training than open web data.
- **Kimi K2** (Moonshot AI, 2025) rephrased high-quality knowledge text with style- and perspective-diverse prompts, rewrote long documents *chunk by chunk* (autoregressively) and stitched the chunks back together to keep them coherent, and checked each rewrite's fidelity against its source. Their ablation on SimpleQA with an early checkpoint is the cleanest evidence that rephrasings beat repetition:

| Setup | Rephrasings | Epochs | SimpleQA accuracy |
|---|---|---|---|
| Raw text, repeated | 0 | 10 | 23.76 |
| One rephrasing, repeated | 1 | 10 | 27.39 |
| Ten rephrasings, one pass each | 10 | 1 | 28.94 |

For math, K2 rewrote documents into a "learning-note" style and translated high-quality non-English math into English.

### How far rephrasing scales

2026 work measured its limits (all at small scale):

- **Plateau.** Kim et al. (Stanford, March 2026) mixed web data with up to 32 rephrases per document, tuning mixing and epochs. Data efficiency over the web-only baseline rose with the number of rephrases and leveled off near 1.48x at 32 rephrases.
- **Megadocs.** Joining all generations of one source document into one long document (stitched rephrases, or the source stretched with inserted rationales) raised this to 1.80x at 32 generations, helped long-context loss most, and the gap grew with more synthetic data. Keep the rephrases of a document together instead of shuffling them apart.
- **Learned rephrasers.** SynPro (May 2026, COLM 2026) trains the rephraser itself with RL, with rewards for quality, faithfulness to the source and data influence. At 400M-2B parameters on 10% of Chinchilla-optimal data, it gave 3.4-5.2 times the effective tokens of plain repetition, and at 1.1B and 2B it beat an oracle trained on the same amount of unique real data.
- **Token effectiveness.** Qin et al. (July 2026) fit scaling laws with a term $\eta$, the worth of a repeated or paraphrased token relative to a fresh one. On Dolma 3 at 14M-600M parameters, $\eta$ depended on model size, tokens per parameter and the amount of derived data, and saturated as the corpus grew. Do not assume a rephrased token equals a fresh one; measure it at small scale first.

### Trillion-scale rephrasing and the counter-trend

By late 2025, rephrasing made up the bulk of new "web" data in some open corpora.

- **Nemotron-CC-v2.1** (NVIDIA, December 2025, released with Nemotron 3 Nano) has 2,544.8B tokens. Of these, 2,122.8B are rephrasings of medium-high-quality pages from 110 Common Crawl snapshots (2013 to mid-2025), generated by **Qwen3-30B-A3B**, a mixture-of-experts model with about 3B active parameters. That one split is 83% of the dataset; with the other rephrased splits (2,374.1B tokens in all) about 93% of the dataset is model-rephrased. Note the small-active-parameter generator: "use the smallest generator that does the job."
- **[Synthetic Bootstrapped Pretraining](https://arxiv.org/abs/2509.15248) (SBP;** Yang et al., Apple and Stanford, 2025) goes one step past paraphrase. It first learns a model of how documents in the pretraining set *relate to each other* (document A → a related document B), then uses it to write new documents that abstract the shared concepts rather than restate one source. Trained from scratch at 3B and 6B on up to 1T tokens, SBP recovered up to 60% of the gain of an oracle that had 20 times more unique real data. The lesson: synthetic data that combines information across documents can do more than a rewrite of one document.

The **counter-trend** matters just as much. Two 2026 frontier reports filter model-generated text *out*:

- **[DeepSeek-V4](https://arxiv.org/abs/2606.19348)** (2026) says it implements filtering "to remove batched auto-generated and templated content", "thereby mitigating the risk of model collapse." The filter applies to web-sourced data, not to deliberate synthetic data; the paper does not say how much of the removed content is LLM-written.
- **[GLM-5](https://arxiv.org/abs/2602.15763)** (Zhipu AI, February 2026) says that for math and science pretraining data, "Filtering pipelines are conducted to strictly avoid the use of synthetic, AI-generated, or template-based data."
- **Wild AI text, measured.** Russell et al. (September 2026) ran the Pangram detector on quality-filtered web data: about 27.5% of June 2026 tokens were labeled AI-generated, and 31.1% by August. Across 800 pretrained models, AI web tokens first helped data-starved models and then hurt; with large human-text budgets they hurt almost at once, which the Chinchilla law does not predict. Advice: filter AI text when the target is human text, repeat human data before adding AI web text, and report validation loss on human and AI text separately.

These positions do not conflict. Deliberate, grounded, labeled synthetic data at a controlled share (with provenance) is one thing; unlabeled, unverified, templated LLM spam that leaks into the crawl is another. You want the first and must filter the second. Keep a **real-data floor** in every mixture, and add a classifier for AI-generated or templated pages to your web pipeline (D05).

### A rephrasing pipeline in code

A minimal pipeline has four parts: choose prompts by quality bucket, generate with diverse prompts, check fidelity, and keep provenance.

```python
import random, re

PROMPTS = {
    "low":  ["Rewrite the text below as a clear, well-organized Wikipedia-style passage. "
             "Keep every fact; drop navigation text, ads and boilerplate.\n\n{doc}"],
    "high": ["Write diverse question-answer pairs that cover all facts in the text.\n\n{doc}",
             "Rewrite the text as a Wikipedia-style passage.\n\n{doc}",
             "Extract the key knowledge in the text as a concise list of facts.\n\n{doc}"],
}

def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text))

def fidelity_ok(src: str, out: str, min_len_ratio: float = 0.3) -> bool:
    """Cheap checks: no invented numbers, not truncated. Real pipelines add an LLM or NLI judge."""
    if len(out) < min_len_ratio * min(len(src), 2000):
        return False
    return numbers(out) <= numbers(src)          # every number in the rewrite must appear in the source

def rephrase(doc: dict, generate) -> list[dict]:
    """doc = {"id", "text", "quality"}; generate(prompt) -> str is your vLLM/SGLang call."""
    outs = []
    for tmpl in random.sample(PROMPTS[doc["quality"]], k=min(2, len(PROMPTS[doc["quality"]]))):
        out = generate(tmpl.format(doc=doc["text"]))
        if fidelity_ok(doc["text"], out):
            outs.append({"text": out, "source_id": doc["id"], "prompt": tmpl[:40], "synthetic": True})
    return outs
```

Keep `source_id` and `synthetic` on every record. You will need them to decontaminate (a rephrased benchmark question is still a benchmark question, D13), to deduplicate across real and synthetic copies (D04), and to control the synthetic share in the mixture (D07).

Synthetic data aimed at benchmarks needs the same labels. With Nemotron 3 Ultra (June 2026), NVIDIA released Specialized-v1.2, which includes multiple-choice and generative Q&A seeded from the *training* splits of public benchmarks (test splits not used). In a 100B-token late-stage ablation on a Nemotron-family base checkpoint, benchmark-oriented synthetic data moved GPQA from 30.8 to 41.9 and MMLU-Pro from 64.8 to 66.6. This is not test-set leakage, but it teaches the test *format*, so part of the gain may be format familiarity, not skill. Report such sets separately, and compare only with base models trained on the same kind of data. Nemotron 3 Super (March 2026; report April 2026) gives a code decontamination rule to copy (it applied it to a 0.2B-token synthetic code set): exact match plus embedding similarity above 0.8 (Qwen3-Embedding-0.6B) against HumanEval, MBPP, CRUXEval and LiveCodeBench.

## Textbook-style generation and seed diversity

### Phi: textbooks are all you need

Microsoft's Phi series made the case that **data quality can substitute for scale**. Phi-1 (2023) was a 1.3B code model trained for 4 days on 8 A100s on 6B tokens of "textbook quality" filtered web data plus 1B tokens of textbooks and exercises generated by GPT-3.5. It reached 50.6% pass@1 on HumanEval and 55.5% on MBPP, results that at the time needed models many times larger.

Phi-4 (December 2024) scaled the idea to 14B parameters and about 10T tokens. It used 50 types of synthetic datasets totalling about 400B unweighted tokens, built with seed curation (web, book and code excerpts filtered for educational value), rewriting, self-revision (the model critiques and improves its own answers against rubrics) and verification (code run through execution loops and tests; math checked against known answers or by majority vote). The pretraining mixture was 40% synthetic, 15% web rewrites, 15% web, 20% code and 10% acquired sources such as books. The authors reported the limit: synthetic-only models were weaker on knowledge and hallucinated more, so web data stays in the mix.

### Cosmopedia

**Cosmopedia** (Hugging Face, 2024) is the best-documented open replication: over 30 million files and 25B tokens of textbooks, blog posts, stories and WikiHow-style articles, all generated by Mixtral-8x7B-Instruct in over 10,000 H100 GPU-hours. The hard problem was not generation but **diversity**. Their solutions:

- **Seeds from real data.** Over 80% of prompts were seeded with web samples, clustered into 145 topics (112 kept); the rest came from curated educational sources (Stanford course outlines, Khan Academy, OpenStax, WikiHow) and AutoMathText.
- **Audience × style combinatorics.** Four audiences (young children, high school students, college students, researchers) times three styles (textbook, blog post, WikiHow) gives up to 12 prompts per seed.
- **Duplicate checks.** Under 1% of the output was duplicate content. Early runs produced repeated openings ("Once upon a time"); asking the model to avoid them made them rarer, not absent.
- **Contamination checks.** 10-gram overlap against benchmarks, then a sequence-similarity check.

A 1B model trained on it (cosmo-1b) beat TinyLlama 1.1B on several reasoning benchmarks but still trailed Phi-1.5 in some areas. Generated textbooks are strong for educational and reasoning content, weak as a replacement for the web.

### Seed diversity: topics, personas, audiences

Why diversity is the central problem: if you prompt a model a million times with "write a textbook chapter about physics," you sample its *mode* a million times. You get the same few subtopics, the same structure and the same phrases. The model's output distribution is much narrower than the web.

The fix is to inject diversity through the **prompt**, where you control it, rather than hoping for it in the sampling:

- **Topics** from a taxonomy or from clustering real documents (Cosmopedia).
- **Seeds** from real text: a web excerpt, a code file, a table of contents. Grounding in a real seed both diversifies and reduces hallucination.
- **Personas**: Persona Hub (Tencent, 2024) built 1 billion personas automatically from web data ("a pediatric nurse in a rural clinic", "a hobbyist who restores motorcycles") and used them to generate problems and texts from each persona's point of view. Personas spread the output over the space of human interests.
- **Audiences, styles, formats and difficulty levels** as independent axes, combined at random.

```python
import itertools, random

topics    = ["photosynthesis", "binary search", "Roman aqueducts", "Bayes' rule"]
audiences = ["a 10-year-old", "a high-school student", "a college student", "a researcher"]
styles    = ["textbook section", "blog post", "worked-example tutorial"]
personas  = ["a retired civil engineer", "a nurse who loves statistics", "a game developer"]

combos = list(itertools.product(topics, audiences, styles, personas))
print(len(combos))                         # 4 * 4 * 3 * 3 = 144 distinct prompts from 14 strings
random.seed(0)
for t, a, s, p in random.sample(combos, 2):
    print(f"Write a {s} about {t} for {a}, from the perspective of {p}. Use concrete examples.")
```

Measure diversity in the *output*, not just the prompts: fraction of near-duplicates (MinHash, D04), distinct n-grams per token, number of occupied clusters in an embedding space compared with a real corpus, and the distribution of opening sentences. If one cluster or one opening phrase dominates, your prompts are not diverse enough.

## Synthetic math and code with verification

### Why verification

Rephrased prose can tolerate small errors: a slightly wrong paraphrase of one fact among thousands costs little. Reasoning data cannot. A wrong solution teaches a wrong procedure, and the model learns to state it confidently. Math and code have a rare advantage: **their correctness can often be checked automatically**. Use it.

Verification options, from cheapest to strongest:

| Check | Works for | What it catches |
|---|---|---|
| Answer match against a known answer | math with ground-truth answers | wrong final answers (not wrong reasoning with a lucky answer) |
| Majority vote over $k$ samples | math without answers | inconsistent answers; weak when the model is consistently wrong |
| Program execution | code, math solved as code | syntax errors, crashes, wrong outputs when you have the expected value |
| Unit tests | code | functional errors on tested behaviour |
| Formal proof checker (Lean) | proofs | any invalid step |
| LLM judge | anything | style, relevance; weakest on subtle errors |

The same verifiers are central to RL data (D12); here they serve as filters for pretraining and mid-training corpora.

### Synthetic math

- **TinyGSM** (Microsoft, 2023): 12.3M grade-school problems with **Python solutions**, all generated by GPT-3.5. Writing solutions as code makes them executable. A 1.3B generator paired with a 1.3B verifier scored 81.5% on GSM8K, above the GPT-3.5 teacher's 77.4%.
- **OpenMathInstruct-2** (NVIDIA, 2024): 14M question-solution pairs over about 600K unique questions, built with Llama 3.1 models. Fine-tuning Llama-3.1-8B-Base on it reached 67.8% on MATH vs 51.9% for Llama-3.1-8B-Instruct. Two findings: question diversity drives gains when scaling data, and verbose solutions hurt. This is post-training-style data, but the same data in smaller doses goes into mid-training mixes.
- **MIND** (NVIDIA, 2024): rewrites OpenWebMath documents into *dialogues* (teacher-student, two students, and so on). Pretraining on MIND-OWM instead of raw OpenWebMath improved GSM8K by 13.42%, MATH by 2.30% and MMLU by 4.55%. OLMo 2 applied the same idea to TinyGSM, whose solutions are Python code, in a pretraining mix that is only 2% code. In microanneals from a 28.5 baseline on a GSM8K dev subset, the code-form TinyGSM *lowered* the score to 25.0, while the MIND-rewritten version raised it to 65.5. Same problems, same answers; only the format changed. Match the format of synthetic data to how the model will use it.
- **SwallowMath** (2025): rewrote FineMath-4+ into about 2.3B tokens of clean, step-by-step solutions; continued pretraining of Llama-3.1-8B on 50B tokens improved GSM8K by 12.4 and MATH by 7.6 points.

### Synthetic code

- **Qwen2.5-Coder** (2024) used its predecessor CodeQwen1.5 to generate large synthetic code datasets and ran an executor so that "only executable code was retained."
- **SwallowCode** (2025): about 16.1B tokens of Python from The Stack v2, built in four stages: syntax validation, pylint-based style filtering, then two LLM rewriting passes, one enforcing style and one turning snippets into self-contained, efficient programs. Continued pretraining on 50B tokens gave +17.0 HumanEval pass@1 over Stack-Edu.
- **Phi-4** validated synthetic code through execution loops and tests.

An execution filter is a few lines. Always sandbox it: generated code can delete files, open sockets or loop forever.

```python
import subprocess, sys, tempfile, textwrap

def passes(code: str, tests: str, timeout_s: float = 5.0) -> bool:
    """Run generated code plus its tests in a separate process. Use a real sandbox (container, no network) in production."""
    src = textwrap.dedent(code) + "\n\n" + textwrap.dedent(tests)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src)
    try:
        r = subprocess.run([sys.executable, "-I", f.name], capture_output=True, timeout=timeout_s)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False

good = "def add(a, b):\n    return a + b"
bad  = "def add(a, b):\n    return a - b"
tests = "assert add(2, 3) == 5\nassert add(-1, 1) == 0"
print(passes(good, tests), passes(bad, tests))   # True False
```

### Worked example: rejection sampling yield

You want 20B tokens of verified math solutions for mid-training. Each solution averages 400 tokens, so you need $20 \times 10^9 / 400 = 50$M correct solutions. Your generator solves your problem set with a 40% pass rate per sample. You generate $50\text{M} / 0.4 = 125$M samples, or $125\text{M} \times 400 = 50$B output tokens, plus the prompts. Two practical refinements:

- **Cap solutions per problem** (for example 4) so easy problems do not dominate. Easy problems pass more often, so uncapped rejection sampling skews the data toward easy problems, the opposite of what you want.
- **Track pass rates by difficulty.** Problems that never pass may have wrong reference answers; problems that always pass teach little. The informative middle is where you want your tokens.

## Model collapse and how to avoid it

### What collapse is

**Model collapse** (Shumailov et al., *Nature* 2024; arXiv 2023 as "The Curse of Recursion") is the degradation that occurs when models are trained, generation after generation, on data produced by earlier models. They showed it for Gaussian mixture models, variational autoencoders and OPT-125m fine-tuned on wikitext2. They distinguish:

- **Early collapse:** the model loses the **tails** of the distribution: rare words, rare facts, minority styles.
- **Late collapse:** the distribution converges to something with little resemblance to the original and much reduced variance.

The mechanism has two parts. **Statistical error:** each generation fits a finite sample, so rare events are often missing from the sample and are then assigned even less probability. **Functional error:** the model family and its training procedure cannot represent the true distribution exactly (the paper's functional expressivity and approximation errors). On top of these, generators are usually sampled with temperature below 1, top-p or beam search (the paper's OPT runs used beam search), all of which cut the tails on purpose. The errors compound across generations.

### A small simulation

Fit a Gaussian, sample from the fit, refit, repeat. With $n$ samples, the maximum-likelihood variance estimate has expectation $\mathbb{E}[\hat\sigma^2] = \frac{n-1}{n}\sigma^2$. After $g$ generations of replacing the data,

$$
\mathbb{E}[\sigma_g^2] = \left(\frac{n-1}{n}\right)^g \sigma_0^2,
$$

so with $n = 100$ and $g = 50$ the variance falls to $0.99^{50} \approx 0.61$ of the original. Sampling with temperature $\tau < 1$ multiplies the variance by $\tau$ each generation as well (for a Gaussian, $p(x)^{1/\tau}$ is a Gaussian with variance $\tau\sigma^2$); with $\tau = 0.8$ the loss compounds to essentially zero variance within 50 generations.

```python
import numpy as np

def collapse(n=100, gens=50, tau=1.0, accumulate=False, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.normal(0, 1, n)                     # real data, variance 1
    mu, sd = data.mean(), data.std()
    for _ in range(gens):
        new = rng.normal(mu, sd * np.sqrt(tau), n) # sample the current model (tau < 1 = cooler sampling)
        data = np.concatenate([data, new]) if accumulate else new
        mu, sd = data.mean(), data.std()
    return sd**2

for kw in [{}, {"tau": 0.8}, {"accumulate": True}, {"tau": 0.8, "accumulate": True}]:
    print(kw, round(np.mean([collapse(seed=s, **kw) for s in range(2000)]), 4))
# replace: ~0.61   replace, tau=0.8: ~0.0000   accumulate: ~0.98   accumulate, tau=0.8: ~0.48
```

Two lessons. Replacing real data with synthetic data collapses the distribution, and cooler sampling makes it far faster. Keeping the real data and adding synthetic data on top (accumulating) almost removes the problem; with biased sampling, accumulation slows the drift but does not stop it.

### Replace vs accumulate

Gerstgrasser et al. (2024) made this precise. When each generation's synthetic data **replaces** the real data, test error grows with the number of iterations. When synthetic data **accumulates** alongside the original real data, test error has a finite upper bound independent of the number of iterations, and collapse does not occur. They showed it for language models, diffusion models and VAEs, and proved it for linear models. Shumailov et al. had a related observation: keeping a random 10% of the original data in each generation of their OPT-125m experiment reduced the degradation.

Note what pretraining synthetic data usually is: *one* generation of a strong model's output, mixed with real data. That is far from the recursive replace setting. Kang et al. (2025) found no degradation from rephrased data at foreseeable scales, but saw collapse-like patterns in mixtures with purely generated textbook-style data. The risk grows with (1) how much of the data is generated from the model's own knowledge rather than grounded in real documents, (2) how many generations of model-on-model training stack up, including through the open web, where about 30% of quality-filtered mid-2026 crawl tokens were labeled AI-written (Russell et al.), and (3) how aggressively the sampler cuts tails.

### Practical rules

- **Always mix real data.** WRAP used 1:1; Kang et al. found about 30% rephrased data a good default; Phi-4 kept 15% raw web plus code and acquired sources even at 40% synthetic.
- **Ground generation in real sources.** Rephrasing inherits the real distribution of topics and facts; free generation inherits the generator's mode.
- **Verify** math and code; check fidelity of rewrites.
- **Inject diversity through prompts** (topics, personas, audiences, seeds) and measure output diversity.
- **Sample at temperature near 1** when diversity matters; Nemotron-CC used temperature 0.5 with top-p 0.9 for faithful rewrites, which is fine when the content comes from the source but would be a poor choice for free generation.
- **Track tails.** Compare per-domain held-out loss on *real* data, including rare domains, between runs with and without synthetic data. If loss on rare real data rises, you are losing tails.
- **Label synthetic data and keep the generator's identity.** You will need it for audits, licenses and future filtering of your own model's outputs from crawls.

## Licensing and terms-of-use issues with distillation

This is not legal advice. For a real project, have a lawyer review your generator choices before you spend the compute.

### Three separate layers

Three separate sets of rules can apply to synthetic data. Check each one.

1. **Rights in the source text.** If you rephrase a copyrighted book, the output may still be a derivative of that book. Rephrasing does not launder the source's license. See D02 for source licensing.
2. **The license of the generator's weights** (for open models). Some licenses put conditions on models trained with their outputs.
3. **The terms of service of an API** (for closed models). These are contracts you accept to use the service, and several forbid using outputs to build competing models.

### What the major terms say

Read the current text yourself; terms change. As of the versions checked for this lesson:

| Generator | Relevant terms |
|---|---|
| OpenAI API | Terms of use list as prohibited: "Use Output to develop models that compete with OpenAI." |
| Anthropic API | Commercial terms say customers may not access the services "to build a competing product or service, including to train competing AI models" except as expressly approved. |
| Llama 3.1 | Allowed, with a condition: if you use outputs "to create, train, fine tune, or otherwise improve an AI model, which is distributed or made available," you must include "Llama" at the beginning of that model's name. |
| Gemma 1-3 | The Gemma Terms of Use define "Model Derivatives" to include models created by transfer of patterns from Gemma, including "distillation methods" and methods based on synthetic data generated by Gemma; such models fall under the Gemma terms. |
| Gemma 4 (April 2026) | Apache 2.0, the first Gemma release under an OSI-approved license. Check which Gemma version generated your data: the terms differ by release. |
| DeepSeek-R1 | MIT license; the model card states the series allows "any modifications and derivative works, including, but not limited to, distillation for training other LLMs." |
| Qwen3 | Apache 2.0. Not every Qwen model is: Qwen2.5-72B, for example, ships under the separate Qwen license. Check the exact checkpoint, not the family. |

Licenses also **propagate through chains**. DeepSeek-R1's model card notes that its distilled models built on Qwen2.5 come from Apache-2.0 bases, while those built on Llama carry Llama's license. [SwallowCode and SwallowMath](https://arxiv.org/abs/2505.02881) were rewritten with Llama-3.3-70B-Instruct and are released under the Llama 3.3 Community License. Nemotron-CC left the FineWeb-Edu classifier out of its quality ensemble because of a license issue: that classifier was trained on annotations from Llama 3. Even a *filter* trained on a model's outputs can carry obligations. [Nemotron-CC-v2.1's dataset card](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2.1) makes the chain explicit: a model trained on it "may be subject to redistribution and use requirements in the Qwen License Agreement", and the DeepSeek and Phi-4 license agreements too. Downloading an open synthetic dataset does not free you from the generators' terms.

### Enforcement of API terms in 2026

In 2026 API terms moved from contract text to active enforcement.

- **Named campaigns.** In February 2026 Anthropic named DeepSeek, Moonshot and MiniMax as running over 16 million exchanges with Claude through about 24,000 fraudulent accounts, to collect reasoning, agentic and coding traces and rubric grades meant to "function as a reward model for reinforcement learning".
- **Why traces are the prize.** Anthropic (October 2026) trained a pretrained Claude student on Claude Opus 4.8 transcripts: 80.4% on SWE-bench Verified with full transcripts, 71.8% with summarized ones. OpenAI (November 2026) found the same after SFT in an internal cyber study; after RL, exact traces won only at the largest inference budget.
- **Technical closure.** Both labs now hide reasoning from older model families, block extraction by editing earlier turns, and classify traffic. OpenAI reports prior-turn extraction success falling from 54.0% to 0.2%.

Closed-model outputs are a contract risk *and* a closing channel; build neither data nor reward models on them.

### Who owns the outputs

Copyright in purely machine-generated text is limited in many jurisdictions. The US Copyright Office's January 2025 report (Part 2: Copyrightability) concluded that prompts alone generally do not make the user the author of the output, while human selection, arrangement and modification can be protected. This is a separate question from the contract and license layers above: even if nobody owns copyright in an output, an API's terms can still restrict what *you*, who agreed to them, may do with it.

### A practical policy for your project

- **Prefer generators with permissive licenses** for anything that goes into pretraining: Apache-2.0 or MIT models (for example Qwen3, Gemma 4 and gpt-oss under Apache 2.0, Mistral's Apache-licensed models, DeepSeek-R1 under MIT). Cosmopedia used Mixtral and Nemotron-CC used Mistral NeMo, both Apache-licensed.
- **Do not use closed APIs** to make pretraining or distillation data, or as graders, for a model you plan to release or commercialize, unless you have explicit permission.
- **Record provenance** per record: generator name and version, prompt template, source document id. Without it you cannot prove compliance or remove data later.
- **Check the whole chain**: source text, any classifier or reward model used for filtering, the generator, and the generator's own training data license where it is published.

## How frontier labs do it

- **Phi-4 (Microsoft, 2024):** 14B; about 400B unweighted synthetic tokens make up 40% of the ~10T-token mix, repeated 13.8 epochs.
- **Nemotron-CC (NVIDIA, 2024):** 6.3T tokens, about 1.9T synthetic from Mistral NeMo 12B, with quality-dependent prompts.
- **Qwen3 (Alibaba, 2025):** Qwen2.5-VL extracted text from PDF-like documents, and Qwen2.5, Qwen2.5-Math and Qwen2.5-Coder synthesized "trillions" of tokens of textbooks, Q&A, instructions and code; synthetic data was upweighted in the 5T-token reasoning stage.
- **Kimi K2 (Moonshot AI, July 2025):** 15.5T tokens; style-diverse, chunk-wise rephrasing with fidelity checks, each corpus rephrased at most twice. [Kimi K3](https://arxiv.org/abs/2607.24653) (July 2026) reuses the same rephrasing method for its knowledge and math domains.
- **SmolLM (Hugging Face, 2024-2025):** Cosmopedia (Mixtral-generated textbooks) in SmolLM's corpus; SmolLM3's decay stage adds instruction and reasoning data such as OpenMathReasoning.
- **Nemotron 3 Nano (NVIDIA, December 2025):** 25T tokens; Nemotron-CC-v2.1 adds about 2.1T tokens of Qwen3-30B-A3B rephrasings.
- **Nemotron 3 Super and Ultra (NVIDIA, March and June 2026):** Super keeps five Nemotron-CC web quality buckets (two synthetic) and adds code-concept, algorithmic-code and about 3.5M MMLU-style synthetic sets; Ultra adds benchmark-seeded Q&A and fact-seeking Q&A from FineWiki, which lifted SimpleQA (multiple-choice form) from 40.24 to 50.16 on a Nemotron 3 Nano checkpoint.
- **Trinity (Arcee, February 2026):** DatologyAI curated a 20T-token mix with over 8T synthetic tokens; Trinity Large (400B-A13B) trained on 17T tokens sampled from it. The 26B-A3B Mini used a separate 10T mix.
- **K2-Horizon (MBZUAI IFM, September and November 2026):** six fully open models (including a 32B dense and a 36B-A4B MoE), four trained on one shared 22T-token corpus with about 10T synthetic tokens and nearly 17% reasoning trajectories. Data, synthetic-data pipelines and checkpoints are released.
- **Nemotron-Pretraining-Indic-v1 (NVIDIA and AI4Bharat, October 2026):** about 2.83T tokens from translating 15 Nemotron-CC-v2 subsets into 22 Indian languages (Gemma-4-31B-it for the top 12, Bodhan-MT for the rest), keeping outputs a judge scores at least 75/100 and repairing the rest (438.4B repaired tokens): translate, judge, repair.
- **DeepSeek-V4 (2026) and GLM-5 (2026):** the counter-trend: both filter auto-generated or templated text out of parts of their data (see above).
- **DeepSeek-V3 (2024):** distilled reasoning from a DeepSeek-R1 series model during post-training (D10, M17), not pretraining; an example of in-house distillation, where the licenses are your own.

## Common mistakes and misconceptions

- **"Synthetic data adds new knowledge."** → A generator can only re-express what it or its source already contains. Rephrasing grounded in real documents is safest; free generation adds the generator's errors and mode.
- **"Replace the web with synthetic text; it is cleaner."** → Synthetic-only models are worse on messy real text and on knowledge, and hallucinate more (WRAP, Phi-4, Kang et al.). Mix in real data; about 30% rephrased is a good default.
- **"Model collapse means any synthetic data poisons the model."** → Collapse comes from recursive replacement of real data. One generation of grounded synthetic data mixed with accumulated real data shows no measurable collapse at current scales.
- **"Bigger generator, better data."** → For rephrasing, generators above about 8B did not necessarily help (Kang et al.), and FinePhrase (2026) saw no gain above about 1B. Format, prompts and source data matter more. Spend the compute on more and more diverse outputs.
- **"Diversity comes from sampling temperature."** → It mostly comes from the prompts: topics, seeds, personas, audiences and formats. A million samples of one prompt are a million draws near one mode.
- **"Unverified math solutions are fine for pretraining."** → Wrong procedures are learned confidently. Verify by answer matching, execution or tests, and cap samples per problem so easy problems do not dominate.
- **"If I paid for the API, I can train on the outputs."** → Several API terms forbid using outputs to build competing models, and some open-model licenses attach naming or derivative conditions. Check the source, the generator license and the API terms separately.
- **"Rephrased benchmark data is no longer contamination."** → A paraphrased test question still leaks the answer. Decontaminate synthetic data against benchmarks, as Cosmopedia did (D13), and label benchmark-format data built from training splits: it is not leakage, but it can inflate base-model scores.

## Read more

- [Rephrasing the Web (WRAP; Maini et al., 2024)](https://arxiv.org/abs/2401.16380) — the founding rephrasing paper; read the ablations on styles, rephraser size and synthetic-only training.
- [Nemotron-CC (Su et al., 2024)](https://arxiv.org/abs/2412.02595) — quality-dependent rephrasing at 1.9T-token scale with all prompts and token counts.
- [Demystifying Synthetic Data in LLM Pre-training (Kang et al., 2025)](https://arxiv.org/abs/2510.01631) — 1,000+ runs on how much and which kind of synthetic data helps; source of the ~30% default.
- [Recycling the Web (REWIRE; Nguyen et al., 2025)](https://arxiv.org/abs/2506.04689) — rewriting discarded documents; gains that grow with model size.
- [Phi-4 Technical Report (Abdin et al., 2024)](https://arxiv.org/abs/2412.08905) — the most synthetic-heavy published pretraining mixture, with seeds, self-revision and verification.
- [Cosmopedia (Hugging Face, 2024)](https://huggingface.co/blog/cosmopedia) — practical guide to seed diversity, audiences, deduplication and decontamination of generated textbooks.
- [Kimi K2: Open Agentic Intelligence (Moonshot AI, 2025)](https://arxiv.org/abs/2507.20534) — rephrasing vs repetition ablation and chunk-wise rewriting.
- [AI models collapse when trained on recursively generated data (Shumailov et al., 2024)](https://www.nature.com/articles/s41586-024-07566-y) — the model collapse paper.
- [Is Model Collapse Inevitable? (Gerstgrasser et al., 2024)](https://arxiv.org/abs/2404.01413) — accumulate vs replace, with a bound.
- [How Can We Synthesize High-Quality Pretraining Data? (Niklaus et al., 2026)](https://arxiv.org/abs/2604.13977) — the FinePhrase study: prompt format and source data beat generator size; 1B-class rephrasers are enough.
- [Data-efficient pre-training by scaling synthetic megadocs (Kim et al., 2026)](https://arxiv.org/abs/2603.18534) — how data efficiency grows with rephrases per document, and why packing them into one megadoc helps.
- [How Much Is an AI Token Worth? (Russell et al., 2026)](https://arxiv.org/abs/2609.40295) — how much of the 2026 web is AI-written, and a scaling law for when it helps or hurts.

## Key terms

- **Synthetic data** — training text produced by a model rather than written by people.
- **Rephrasing** — rewriting a real document in a new style or format while keeping its content.
- **Seed** — the real document, topic, persona or problem that a generation prompt is built from.
- **Persona-driven generation** — varying prompts by a described person's background to spread outputs over many perspectives.
- **Textbook-style data** — generated explanatory text (chapters, tutorials, exercises) written for a stated audience.
- **Verification** — automatic checking of generated content: answer matching, majority vote, execution, tests or proof checking.
- **Rejection sampling** — generating several candidates and keeping only those that pass a check.
- **Fidelity check** — testing that a rewrite preserves the facts of its source and adds none.
- **Model collapse** — loss of distribution tails and diversity when models are trained recursively on model-generated data.
- **Accumulate vs replace** — keeping real data alongside synthetic data across generations, versus substituting it; only replacement collapses.
- **Distillation** — training a model on another model's outputs (text or probabilities) to transfer its abilities.
- **Model derivative** — a license term for a model built from another model's weights or outputs, which may inherit its license.
- **Provenance** — recorded origin of each training record: source, generator, prompt and license.
