# M14 · Mid-Training and Continual Pretraining (CPT)

> Every open frontier recipe since 2024 (Llama 3, OLMo 2/3, Qwen3, DeepSeek-V3/V4, GLM-5, SmolLM3) ends pretraining with special stages: an anneal on the best data, a long-context extension, often a reasoning- or agent-heavy phase, and in 2026 sometimes an architecture change. They cost only a few percent of the compute but move key benchmarks a lot. The same tools let you adapt a 30-40B model to a new domain or language without paying for a new pretraining run.

## Learning goals

- You can explain what mid-training is, why labs run it at the end of the learning-rate schedule, and what goes into a mid-training mix.
- You can use micro-anneals to measure the value of a candidate dataset cheaply.
- You can design a long-context extension stage: when it runs, how RoPE is changed, what data and how many tokens it needs, and how to check it worked.
- You can plan a continual-pretraining (CPT) run for a new domain or language: data mix, replay fraction, LR re-warming and re-decay, and the token and GPU-hour budget.
- You can explain catastrophic forgetting and the stability gap, and how to detect and limit them.
- You can extend a tokenizer's vocabulary and initialize the new embeddings sensibly.
- You can explain how 2026 labs change a model's architecture during mid-training (sparse-attention conversion, attention surgery) and what that costs in tokens.
- You can choose between CPT, SFT and RAG for a given need, using evidence from Code Llama, DeepSeek-Coder-V2, DeepSeekMath, Llama 3 and OLMo 2/3.

## Watch first

- [Stanford CS336 Language Modeling from Scratch | Spring 2026 | Lecture 15: Mid/Post-Training](https://www.youtube.com/watch?v=2oH6PWPrYFo) — Percy Liang and Tatsunori Hashimoto, Stanford Online, ~80 min. The course lecture on what happens after the main pretraining run. Watch the first part on mid-training; the SFT/RLHF part previews M15-M16.
- [How We Built a Leading Reasoning Model (Olmo 3)](https://www.youtube.com/watch?v=uaZ3yRdYg8A) — Nathan Lambert (Ai2), Interconnects AI, ~62 min. A full open model's pipeline from the inside. For this lesson, watch "Midtraining Data" (9:25) and "Long-context Necessity" (11:08).
- [Long-Context LLM Extension](https://www.youtube.com/watch?v=dc4chADushM) — Sasha Rush, ~26 min. A tutorial on how context extension methods (position interpolation, NTK/ABF, YaRN and others) compare in a controlled study. Good companion to the long-context section.
- [Continual Learning For Foundation Models | Ameya Prabhu, Tübingen AI Center | BLISS e.V.](https://www.youtube.com/watch?v=2Bfvmi4ySBs) — BLISS e.V. Berlin, ~52 min (Dec 2025). A research overview of continual learning for large models: forgetting, replay and what changes at foundation-model scale.

## Where mid-training sits in the pipeline

A modern base model is not trained with one data mix and one LR schedule. It is trained in **stages**, each with its own data and settings:

```mermaid
flowchart LR
  PT["Pretraining<br/>10-36T tokens, mostly web<br/>4K-8K context, high LR"] --> MT["Mid-training / anneal<br/>50B-5T tokens, high-quality + STEM/code/reasoning<br/>LR decays to ~0"]
  MT --> LC["Long-context extension<br/>~50B-1.5T tokens<br/>32K-1M context, RoPE changes"]
  LC --> BASE["Base model"]
  BASE --> POST["Post-training: SFT, preference, RL (M15-M17)"]
  BASE -.-> CPT["Continual pretraining<br/>new domain / language<br/>10B-6T tokens"]
  CPT -.-> POST
```

Terms used in this lesson:

- **Mid-training**: a short stage after the main pretraining run, with the same next-token objective (M12) but a higher-quality, more targeted data mix, usually while the learning rate decays to near zero. OLMo 2 defines it as the second stage, "5–10% of training FLOPs", in which they "linearly decay the learning rate to zero". OLMo 2 took the term from Phi-3 (Abdin et al., 2024) and OpenAI; Llama 3 calls the same idea **annealing**.
- **Long-context extension**: a stage that trains on long sequences after RoPE is adjusted, so the model works at 32K-128K tokens.
- **Continual pretraining (CPT)**: more next-token training on a finished (or nearly finished) base model, on a new distribution: a domain (code, math, medicine, law) or a language. Mid-training is a planned, in-house form of CPT; "CPT" usually means adapting someone else's base model or your own after the fact.

All three use the same loss and the same training code as pretraining. What changes is the data, the LR schedule and sometimes the sequence length or tokenizer. That is why they are cheap to add once you have a pretraining stack (M12, M13).

## Mid-training: annealing on high-quality data

### Why the end of the LR schedule is special

During most of pretraining the learning rate is high. The weights move fast, and the loss is dominated by noise from the stochastic gradient: the optimizer bounces around a valley. When the LR decays, the bouncing stops and the loss drops sharply. With a **warmup-stable-decay (WSD)** schedule (MiniCPM, 2024; studied by Hägele et al., 2024; see M12) you can see this directly: a long flat loss curve during the stable phase, then a fast drop during the short "cooldown".

Two facts follow:

1. **The data seen during the decay has an outsized effect.** At low LR, each update is small and is not later overwritten by large noisy steps. What the model learns last is what it keeps, so you want the best data there.
2. **The decay is short.** OLMo 2 used about the last 5-10% of training FLOPs, and other reports use similar small fractions, so you can afford data that would be too scarce or expensive for the whole run: curated math, textbooks, synthetic reasoning data, high-quality code, instruction-style data.

A useful mental model: pretraining builds broad knowledge and representations; the anneal "polishes" the model toward the distribution you care about at the end, without the forgetting risk of a large-LR phase.

### What goes into a mid-training mix

Mid-training mixes are small, curated and heavy on skills that web data teaches poorly:

- **High-quality web** filtered much harder than in pretraining (OLMo 2 uses the DCLM-Baseline top 7% by fastText score, also requiring FineWeb-Edu score ≥ 2).
- **STEM and reference text**: papers, encyclopedia, textbooks, Q&A sites.
- **Math**, much of it synthetic (rewritten web math, generated problems with worked solutions).
- **Code**, often with fill-in-the-middle formatting.
- **Instruction and QA data**, and since 2025 **reasoning traces** (long chain-of-thought), which blur the line with SFT.
- A large share of **general data** so the shift from the pretraining mix is not abrupt.

Concrete examples:

| Model | Mid-training stage | Size | Contents |
|---|---|---|---|
| Llama 3 405B (2024) | Annealing at the end of pretraining | the paper says "the final 40M tokens", at 128K context | upsampled very-high-quality sources; checkpoint averaging |
| OLMo 2 7B/13B/32B (2024-25) | Dolmino Mix 1124, LR linearly to 0 | 50B (7B), 100B and 300B (13B, 32B) tokens per run | 752B-token high-quality web pool, FLAN, peS2o papers, Wikipedia, Stack Exchange, 10.7B tokens of (mostly synthetic) math |
| Olmo 3 7B/32B (2025) | Dolma 3 Dolmino Mix | 100B tokens, sampled from a 2.19T-token pool | 22.5% high-quality Common Crawl, ~20% synthetic math, 20% code, QA, instruction data, ~8% synthetic thinking data (mostly reasoning traces), science PDFs |
| Qwen3 (2025) | "Reasoning Stage (S2)" | about 5T tokens at 4,096 context | higher share of STEM, code, reasoning and synthetic data; "we also accelerate the learning rate decay during this stage" |
| SmolLM3 3B (2025) | reasoning mid-training after long context | 35B tokens × 4 epochs ≈ 140B | OpenThoughts3 and Llama-Nemotron post-training reasoning data |

Note the range: from tens of billions of tokens (OLMo) to trillions (Qwen3's S2 is about 14% of its 36T tokens). The common pattern is a shift toward quality and reasoning while the LR goes down.

**Contamination warning.** Mid-training data is the stage most likely to contain benchmark items, because it is full of QA, math problems and instruction data. OLMo 2's math mix includes the GSM8K train split, and the team used 200 of the 1,319 GSM8K test examples as a development set while building it, so they report GSM8K as only partially held out. Decontaminate mid-training data against your evals (D13).

### Measuring data value with micro-anneals

Because the anneal has a large effect for little compute, it doubles as a cheap **data-quality test**. Instead of training a model from scratch for each candidate dataset, take a partly trained checkpoint, anneal it on a mix that includes the candidate, and compare against an anneal without it.

- **Llama 3**: "We measure the value of such datasets by annealing the learning rate of a 50% trained Llama 3 8B model linearly to 0 on 40B tokens", with 30% weight on the new dataset and 70% on the default mix. They found this "more efficient than performing scaling law experiments for every small dataset".
- **OLMo 2** introduced **micro-annealing**; **Olmo 3** standardizes it: pick a target dataset, sample 5B tokens, match with 5B web tokens, anneal on the resulting 10B mix, and compare with a 10B web-only anneal. For example, Olmo 3's reproduction of the SwallowMath rewrite recipe ("CraneMath") was selected this way, alongside other math sets that moved GSM8K by double-digit points in micro-anneals.

The general loop:

```mermaid
flowchart LR
  C["Candidate dataset"] --> M["Micro-anneal: 5B candidate + 5B web<br/>from a mid-run checkpoint"]
  B["Baseline: 10B web only"] --> E["Compare on target evals"]
  M --> E
  E -->|helps| I["Integration test in full mid-training mix"]
  E -->|no gain| X["Drop"]
```

Llama 3 also saw that the annealing gain shrinks with scale. In an experiment that annealed on the GSM8K and MATH training sets (benchmark training sets were kept out of the final annealing data), annealing "improved the performance of a pre-trained Llama 3 8B model on the GSM8k and MATH validation sets by 24.0% and 6.4%, respectively", but "the improvements on the 405B model are negligible". For a 30-40B model expect gains between those extremes, so measure them at your scale.

### Checkpoint averaging and souping

The end of an anneal is also where labs **average weights**:

- **Llama 3** computes "the average of model checkpoints (Polyak (1991) averaging) during annealing to produce the final pre-trained model".
- **OLMo 2** anneals several times with different random data orders and averages the results ("souping"): for 7B, three runs of 50B tokens; for 13B and 32B, three runs of 100B plus one of 300B, then the average of all four.
- **Olmo 3 32B** ran two mid-training runs in parallel on 512 GPUs each and merged them (the 7B did not gain from merging and used a single run).

Averaging works because the anneal runs start from the same checkpoint and end in the same low-loss basin; their average sits closer to the centre of that basin. It costs only extra anneal runs, not extra pretraining. Model merging in post-training is covered in M15.

### Mid-training in 2026: agentic data and model surgery

Two things changed in 2025-2026.

**Mid-training is now planned for post-training.** OctoThinker (Wang et al., Jun 2025) showed that the mid-training mix decides how far RL can later push a base model: some math corpora raised RL results, others did not. So labs now put agent data into mid-training. DeepSeek-V4 (Apr 2026) adds agentic coding data there; GLM-5 (Feb 2026) mined about 10M GitHub issue-PR pairs, about 160B unique tokens, for its mid-training. Mistral Large 4 (autumn 2026) tuned the mid-training LR and the replay rate together and found the best trade-off at 1/5 of the peak pretraining LR and a pretraining "rehearsal" (replay) rate of 1/10.

**Mid-training is where architecture changes happen.** A few hundred billion tokens of continued training are far cheaper than a new pretraining run, so labs now change a trained model's attention here. The rule in every case: make the change preserve the model's function at step 0, train the new part alone first, then train everything together.

- **Dense → sparse attention** (DSA, M09). DeepSeek-V3.2 (Sep-Dec 2025) added a small "lightning indexer" that picks the top 2,048 keys per query. Step 1: freeze the model, keep dense attention, and train only the indexer to match the main attention distribution with a KL loss: $1{,}000 \text{ steps} \times 16 \times 131{,}072 \approx 2.1$B tokens. Step 2: switch to sparse attention and train everything: $15{,}000 \times 480 \times 131{,}072 \approx 943.7$B tokens. GLM-5 needed only 20B tokens of sparse adaptation; Mistral Large 4 used 15.1B (indexer warm-up) + 198B (joint). Qwen3.8-Flash-Next (Aug 2026, the design behind Qwen4) replaces its full-attention layers with Qwen Sparse Attention the same way at continued-pretraining time: about 2B tokens of indexer distillation, then about 200B tokens of joint training at 256K.
- **Attention surgery.** Mistral Large 4 was designed with 512-token sliding windows in 3 of 4 layers plus two kinds of cross-layer KV sharing, which cut the KV cache 16× with negligible perplexity cost. But after mid-training and SFT, checkpoints were clearly worse on agentic tasks such as SWE-bench (an "agentic penalty" that perplexity did not show). Before the second pretraining phase they removed the windows and one of the sharing schemes (cross-layer attention, CLA), and gave each layer that had borrowed K/V through it its own KV weights, copied from the preceding full-attention layer that had them. The converted layers learned to attend far: about 55% of their attention mass went to tokens more than 512 back, against 67% for native full-attention layers.

## Long-context extension

### Why extend late

Pretraining at 4K-8K tokens and extending at the end is the standard recipe, for three reasons:

1. **Cost.** Attention FLOPs per token grow linearly with sequence length $s$ (the whole layer grows quadratically per sequence). For a Qwen3-32B-shaped model, attention is about 7% of the $6N$ matmul FLOPs at 4K tokens (causal), about 52% at 32K, and about 2× at 128K (M13). Training all 15T tokens at 128K would roughly triple the compute.
2. **Data.** Most documents are short. Long sequences in early training would mostly be packed unrelated documents, which teach little about long-range use.
3. **It works.** A model trained short can be adapted to long contexts with a few percent of the tokens, once RoPE is adjusted.

### RoPE base changes and interpolation

RoPE (M08) rotates each query/key pair of dimensions $(2i, 2i+1)$ by angle $m\,\theta_i$ at position $m$, with $\theta_i = b^{-2i/d}$, base $b$ and head dimension $d$. The slowest-rotating pair has wavelength $2\pi\, b^{(d-2)/d}$. With $b = 10{,}000$ and $d = 128$ that is about 54,000 tokens; with $b = 10^6$ it is about 5 million. A model trained at 4K never saw the slowest dimensions rotate through more than a small arc, so at position 100K they take values it has never seen, and attention breaks.

The extension methods change the angles so that long positions look familiar (details in M08):

- **Position interpolation** (Chen et al., 2023): divide positions by the extension factor $L_{new}/L_{old}$, squeezing 32K positions into the trained 4K range.
- **ABF, adjusted base frequency** (Xiong et al., 2023): raise $b$ (e.g. 10,000 → 1,000,000), which slows every rotation. Code Llama, Qwen2.5/Qwen3 and many others do this.
- **YaRN** (Peng et al., 2023): interpolate only the low-frequency dimensions, leave high-frequency ones alone, and rescale attention temperature. Used in training by DeepSeek-V3 and Olmo 3, and by Qwen3 at inference time.

All of them need some training at the new length to work well. The question is how much and on what.

### Data and recipe

What the open reports agree on:

- **Mix long and short data.** Long documents (books, code repositories, long PDFs) alone hurt short-context skills. ProLong (Gao et al., 2024) found that code repositories and books are excellent long data but "it is crucial to combine them with high-quality short-context data"; their best mix was 60% long, 40% short. Olmo 3 uses 34% long-context data and 66% high-quality short data from its mid-training mix. Nemotron 3 Nano (Dec 2025) trained on a mix of 512K and 4K sequences, which kept short-benchmark scores while extending context.
- **Balance domains when upsampling length.** Fu et al. (2024) showed that naively upsampling long documents from one domain (e.g. books) hurts; keep the domain mix and upsample long documents within each domain. They found 1-5B tokens of such data enough to extend a 7B model to 128K.
- **Mask across documents.** When packing several documents into one long sequence, use document (intra-document) attention masks so tokens do not attend across document boundaries (Llama 3, Olmo 3). DeepSeek-V3 did not mask; DeepSeek-V4 (2026) switched to sample-level masking.
- **Grow length in steps and check both directions.** Llama 3 grew context "in six stages, starting from the original 8K context window and ending in the final 128K", using about 800B tokens; it advanced a stage when "(1) model performance on short-context evaluations has recovered completely and (2) the model perfectly solves 'needle in a haystack' tasks up to that length".
- **Evaluate with more than needles.** Use RULER and HELMET-style suites (retrieval, aggregation, multi-hop, summarization), not only needle-in-a-haystack, plus your standard short-context suite.
- **Systems.** Long sequences need context parallelism and more recomputation (M13).

Token budgets range from under 20B tokens (Arcee's AFM-4.5B and Nemotron Nano 2, per the Olmo 3 survey) to more than a trillion:

| Model | Lengths | Tokens | Notes |
|---|---|---|---|
| Llama 3 405B (2024) | 8K → 128K in six stages | ~800B | RoPE base 500,000 from the start |
| DeepSeek-V3 (Dec 2024) | 4K → 32K → 128K | 1,000 steps each: 1,920 × 32K, then 480 × 128K (~126B) | YaRN, LR $7.3 \times 10^{-6}$ |
| Qwen3 (May 2025) | 4K → 32K, ×4 more at inference | "hundreds of billions"; 75% of texts 16K-32K, 25% 4K-16K | base 10,000 → 1,000,000 (ABF); YaRN + Dual Chunk Attention at inference |
| SmolLM3 (Jul 2025) | 4K → 32K → 64K | 50B + 50B | base 1.5M then 5M; YaRN to 128K at inference |
| DeepSeek-V3.1 (Aug 2025) | 32K, then 128K | 630B + 209B (10× and 3.3× V3's phases) | same YaRN recipe, far more tokens |
| Olmo 3 (Nov 2025) | 8K → 65K | 50B (7B), 100B (32B) | YaRN on full-attention layers only (3 of 4 layers use 4K sliding windows) |
| Nemotron 3 Nano (Dec 2025) | → 512K | 121B, mixing 512K and 4K sequences | 1M context at release |
| GLM-5 (Feb 2026) | 32K → 128K → 200K | 1T + 500B + 50B | run as part of mid-training |
| DeepSeek-V4 (Apr 2026) | 4K → 16K → 64K → 1M | inside the 32-33T-token pretraining run | sparse attention switched on at 64K |
| Kimi K3 (Jul 2026) | 8K → 64K in pretraining, 256K → 1M in the cooldown | not stated | long data upsampled in the cooldown |

**The 2026 shift.** Budgets grew several-fold in two years (DeepSeek: 126B in V3, 839B in V3.1; GLM-5: 1.55T), and at the frontier the separate "extension stage" has merged into the pretraining schedule: sequence length grows in steps through pretraining and the cooldown, up to 1M (DeepSeek-V4, Kimi K3; Qwen4 ships 1,048,576 tokens native). The reasons in "Why extend late" still hold, since most tokens are still trained short. For a 32B model aiming at 128K, the Olmo 3 and SmolLM3 budgets (about 100B tokens) are the documented reference at your size.

**Ordering differs.** The Olmo 3 report notes that "Llama 3.1 models apply long-context extension prior to midtraining, Qwen 2.5 and 3 perform it afterwards, and GLM 4.5 applies extension only after supervised finetuning." Llama 3 finished its 128K stage and then annealed at 128K. There is no settled answer; extending after the quality anneal is the common default for open models.

## Continual pretraining for new domains or languages

### The setting

You have a strong base model and a large corpus it underrepresents: 50B tokens of Hindi, 500B tokens of code, 100B tokens of medical text. Training from scratch is wasteful: at the end of training, a 7B model trained from scratch on Code Llama's mix only matched the loss Code Llama 7B (initialized from Llama 2) had reached halfway through, "with 240B less training tokens", and the gap was still growing. Fine-tuning on a few million examples (SFT) teaches format, not a language or a domain's knowledge. CPT sits between them: billions to trillions of tokens, next-token loss, full parameters.

Three knobs decide whether CPT works: the **learning-rate schedule**, the **replay** of old data, and the **mix** of new data.

### LR re-warming and re-decaying

A released base model usually ended pretraining with its LR decayed to near zero (cosine or WSD cooldown). If you continue at that tiny LR, the model barely moves: safe, but it learns the new distribution slowly. If you jump back to a large LR, it adapts fast but forgets more.

Gupta et al. (2023) and Ibrahim et al. (2024) studied this systematically (Pythia-410M on Pile → SlimPajama, and up to 10B models, Pile → SlimPajama and English → German). Their findings:

- **Re-warming then re-decaying the LR** (linear warmup back to $\eta_{\max}$, then cosine or linear decay to $\eta_{\min}$) adapts much better per unit of compute than continuing at $\eta_{\min}$.
- Re-warming **first increases the loss** on both old and new data, then wins in the longer run (Gupta et al.).
- **Lowering the re-warmed peak** reduces forgetting; raising it improves adaptation. It is a dial, not a fixed setting.
- **Infinite (WSD-style) schedules** avoid the problem: if you keep the non-decayed checkpoint from the stable phase, you can continue from a high constant LR with no re-warming, and decay only at the end. DeepSeek-Coder-V2 did essentially this: Ibrahim et al. note that DeepSeek "select a non-decayed checkpoint from the initial pre-training phase to ensure a smooth LR transition".

**Practical recipe for your own 32B model:** save the pre-decay checkpoint of your main run (WSD makes this free). For CPT, branch from it at the stable LR, train on the new mix, then decay. If you only have a decayed checkpoint, re-warm over ~0.5-1% of the CPT steps to somewhere between 30% and 100% of the original peak (lower for small shifts and strong forgetting concerns), then decay to ~0. Then optionally run a short high-quality anneal of the new domain, exactly like mid-training.

```python
import math

def cpt_lr(step: int, total: int, peak: float, warmup: int, decay_frac: float = 0.2,
           floor: float = 0.0) -> float:
    """Re-warm -> constant -> linear decay (WSD-style) schedule for continual pretraining."""
    decay_start = int(total * (1 - decay_frac))
    if step < warmup:                       # re-warming from ~0 back to the CPT peak
        return peak * (step + 1) / warmup
    if step < decay_start:                  # stable phase: most of the new data
        return peak
    t = (step - decay_start) / max(1, total - decay_start)
    return floor + (peak - floor) * (1 - t)  # re-decay: anneal on the best data here

# 53B tokens at 8M tokens/step ~ 6,360 steps; re-warm 1%, peak = 50% of the original 3e-4
sched = [cpt_lr(s, 6360, 1.5e-4, 64) for s in range(6360)]
assert math.isclose(max(sched), 1.5e-4) and sched[-1] < 1e-6
```

### Replay

**Replay** means mixing a fraction of the original pretraining distribution into the CPT data. It is the single most effective defence against forgetting at LLM scale. Ibrahim et al. found that "even small amounts of replay are good at mitigating forgetting", with as little as 1% helping, and used 5% replay for the weak Pile → SlimPajama shift and 25% for the strong English → German shift. The bigger the distribution shift, the more replay you need.

Production examples:

- **Code Llama**: 85% code, 8% natural language about code, 7% general natural language ("to help the model retain natural language understanding skills").
- **DeepSeek-Coder-V2**: 60% source code, 10% math, 30% natural language, for 6T tokens.
- **DeepSeekMath**: 56% DeepSeekMath Corpus, 4% AlgebraicStack, 10% arXiv, 20% GitHub code, 10% general Common Crawl text.
- **Llama 3 expert branches**: a code expert on "a 1T token mix of mostly (>85%) code data", and a multilingual expert on "a data mix that consists of 90% multilingual tokens".

Replay data should look like the original pretraining mix (Guo et al., 2024 found that using "a data mixture similar to the pre-training data" reduces the distribution gap). If you do not have the original data (adapting someone else's model), use a high-quality open mix (FineWeb-Edu, DCLM, code, math) as a proxy.

Implementation is a weighted sampler over sources:

```python
import random
from collections.abc import Iterator

def mixed_stream(sources: dict[str, Iterator[list[int]]], weights: dict[str, float],
                 seed: int = 0) -> Iterator[tuple[str, list[int]]]:
    """Yield (source, packed_sequence) with the given sampling weights, e.g. 75% new / 25% replay."""
    rng = random.Random(seed)
    names = list(sources)
    w = [weights[n] for n in names]
    while True:
        name = rng.choices(names, weights=w)[0]
        yield name, next(sources[name])

new = iter(lambda: [1] * 4096, None)       # stand-ins for tokenized, packed shards
old = iter(lambda: [2] * 4096, None)
stream = mixed_stream({"hindi": new, "replay": old}, {"hindi": 0.75, "replay": 0.25})
counts = {"hindi": 0, "replay": 0}
for _ in range(10_000):
    counts[next(stream)[0]] += 1
assert 0.73 < counts["hindi"] / 10_000 < 0.77
```

### Data mix design

Beyond replay:

- **Quality over quantity in the new domain.** Guo et al. (2024) found that continually pretraining on a high-quality subset, even for several epochs, recovers faster and ends better than one epoch over a large noisy corpus.
- **Bridge data.** Text that links the old and new distributions (code discussions for code; parallel text for a new language) eases the shift. Swallow found that adding parallel corpora improved translation ability, and Code Llama's 8% "natural language related to code" plays this role.
- **Keep the capabilities you need.** If the model must still do math or tool use in the new language, include that data. CPT can only preserve what the mix touches.
- **End with an anneal.** After the stable phase, decay on the best new-domain data plus replay; it is the same mid-training logic.

## Catastrophic forgetting and the stability gap

**Catastrophic forgetting** (McCloskey and Cohen, 1989; Kirkpatrick et al., 2017): when a network is trained on a new distribution, gradient descent changes weights that encoded the old skills, and performance on the old distribution drops, sometimes sharply. Nothing in the loss asks the model to keep old abilities unless old data is in the batch.

At LLM scale it shows up as: higher perplexity on held-out general web text, lower scores on general benchmarks (MMLU, HellaSwag, GSM8K) and, for language CPT, worse English. How much depends on the **size of the shift** (English → German forgets more than Pile → SlimPajama), the **LR** (higher forgets more) and the **number of tokens**.

**The stability gap.** De Lange et al. (2022) noticed in vision continual learning that when training switches to a new task, accuracy on old tasks drops sharply at the start and then partly recovers. They called this the **stability gap**. Guo et al. (2024) observed the same in LLM CPT on medical text: "a temporary performance drop at the beginning, followed by a recovery phase". The likely mechanism: at the switch, gradients on the new distribution are large and point away from the old optimum; together with a re-warmed LR, the first few hundred steps push the model out of its basin before it settles into a region good for both.

```mermaid
flowchart LR
  A["Start CPT<br/>general score = base"] --> B["First ~1-5% of steps<br/>sharp drop on general AND target evals"]
  B --> C["Recovery phase<br/>target rises above base, general partly recovers"]
  C --> D["End (after decay)<br/>target up, general slightly below base if replay is right"]
```

Two practical consequences:

1. **Do not judge a CPT run from its first checkpoints.** An early dip is expected. Judge after the recovery and the final decay.
2. **Shrink the gap** with a gentler re-warm (lower peak or longer warmup) and replay from the start (not added later). Guo et al.'s three strategies also help: train several epochs on a properly sized subset instead of one pass over a large corpus, use a high-quality subset of the new data, and keep the mix close to the pretraining distribution.

Other mitigations:

- **Replay** (above): cheap, reliable.
- **Lower LR / fewer tokens**: trades adaptation for retention.
- **Weight averaging with the base**: interpolate between the base and CPT weights ($\theta = \alpha\,\theta_{CPT} + (1-\alpha)\,\theta_{base}$) and pick $\alpha$ on a validation set; often recovers general skills with a small loss of new ones. SmolLM3 (Jul 2025) found that reasoning mid-training and post-training hurt long-context (RULER) scores, and recovered them with a linear merge: 0.9 × the preference-tuned model soup + 0.1 × a mid-training checkpoint. (M15 covers merging.)
- **On-policy distillation from the model before CPT** (M15). Thinking Machines (Oct 2025) continued training Qwen3-8B on internal documents. With 100% documents, internal-QA accuracy went 18% → 43% but IFEval fell 85% → 45%. A 70/30 document/chat mix gave 36% and 79%. Then on-policy distillation with the original Qwen3-8B as teacher brought IFEval back to 83% while internal QA rose to 41%. This is the tool when you continue training an already post-trained model.
- **Parameter-efficient training**: "LoRA Learns Less and Forgets Less" (Biderman et al., 2024) found exactly what the title says for code and math CPT. Useful when retention matters more than adaptation, but full-parameter CPT learns new domains better.
- **Regularizers** such as EWC (penalize moving weights important for old tasks): important in the continual-learning literature, rarely used at LLM pretraining scale because replay is simpler and works.

**Measure forgetting explicitly.** Before CPT, evaluate the base on a fixed suite: held-out perplexity on the original mix, general benchmarks, and the target-domain evals. Track all of them at every checkpoint. Forgetting you do not measure is forgetting you will ship.

## Tokenizer and vocabulary extension

### When to extend

A tokenizer trained mostly on English splits other scripts into many small pieces. The original LLaMA vocabulary covered "less than a thousand Chinese characters", so each unknown Chinese character fell back to 3-4 byte tokens. That causes three problems: sequences are 2-4× longer (more compute per document, less text per context window), byte tokens are shared across many languages and carry little meaning, and generation is slower.

Measure **fertility** (tokens per word, or tokens per character for unsegmented scripts) on target-language text with the current tokenizer, and compare to English. If it is much higher (say 2× or more), extending the vocabulary pays off. Modern multilingual tokenizers with 150K-262K entries (Qwen3 151,936; Gemma 3 262K; Qwen3.5 moved to about 250K, 248,320 in its model card) often do not need extension for major languages; check before you extend.

### How to extend

The standard recipe (Chinese LLaMA; Cui et al., 2023):

1. **Train a target-language tokenizer** (BPE/SentencePiece, M05) on target text. Chinese LLaMA trained a 20,000-token Chinese vocabulary.
2. **Merge** it into the original tokenizer as a union, keeping all original token IDs unchanged. LLaMA's 32,000 tokens became 49,953.
3. **Resize** the input embedding and the LM head from $V \times d$ to $V' \times d$, appending rows. Original rows stay untouched.
4. **Initialize** the new rows (below).
5. **Train**: optionally first only the embeddings and LM head with the body frozen (Chinese LLaMA's "stage 1", to adapt new vectors "while minimizing the disturbance to the original model"), then full CPT with replay.

With the extended tokenizer, Chinese LLaMA produced about half as many tokens for the same Chinese text. Swallow (Llama 2 → Japanese) found that the efficiency gained "had no negative impact on performance, except for the summarization task", and Csaki et al. (2023) used the same idea for Hungarian and Thai with a data-mixing recipe to limit English regression.

**Initializing new embeddings.** Random initialization makes new tokens' logits arbitrary, so early in training the model may assign them odd probabilities and push large gradients into the body. Better options:

- **Mean of the old pieces**: encode each new token's string with the *old* tokenizer and set its embedding (and LM-head row) to the mean of those pieces' vectors. The new token starts with a representation close to what the model already computes for that text.
- **Mean of all embeddings** (Hewitt, 2021): a safe default that keeps new tokens' initial probabilities at a typical level.
- **Similarity-based methods** such as WECHSEL (Minixhofer et al., 2021) and FOCUS (Dobler and de Melo, 2023), which build each new embedding from similar existing tokens using auxiliary embeddings.

```python
import torch

def extend_embeddings(emb: torch.Tensor, lm_head: torch.Tensor, new_tokens: list[str],
                      old_encode) -> tuple[torch.Tensor, torch.Tensor]:
    """Append rows for new_tokens, each initialized to the mean of its old-tokenizer pieces.

    emb, lm_head: [V, d] (untied); old_encode: str -> list[int] using the ORIGINAL tokenizer.
    """
    new_e, new_h = [], []
    for tok in new_tokens:
        ids = torch.tensor(old_encode(tok))
        new_e.append(emb[ids].mean(0))
        new_h.append(lm_head[ids].mean(0))
    return torch.cat([emb, torch.stack(new_e)]), torch.cat([lm_head, torch.stack(new_h)])

V, d = 1000, 64
emb, head = torch.randn(V, d), torch.randn(V, d)
fake_encode = lambda s: [ord(c) % V for c in s.encode("utf-8").decode("latin-1")]  # byte-ish pieces
e2, h2 = extend_embeddings(emb, head, ["नमस्ते", "भारत"], fake_encode)
assert e2.shape == (V + 2, d) and torch.equal(e2[:V], emb)   # old rows untouched
```

**Costs to remember.** Each new token adds $d$ parameters to the embedding and $d$ to an untied LM head. Adding 20,000 tokens to a $d = 5120$ model adds $2 \times 20{,}000 \times 5{,}120 = 204.8$M parameters (0.6% of 32B) and makes the output softmax 13% wider for a 152K vocabulary. New tokens appear only in CPT data, so they are trained on far fewer tokens than old ones; budget enough target-language tokens (tens of billions) for them to settle.

## CPT vs SFT vs RAG

Three ways to make a model better at something. They solve different problems.

| | Continual pretraining | SFT (M15) | RAG |
|---|---|---|---|
| What it changes | knowledge, language, domain distribution, long context | behaviour, format, style, task skills | the context given at inference |
| Data | billions-trillions of raw tokens | thousands-millions of (prompt, response) pairs | a document index |
| Cost for 32B | thousands to millions of GPU-hours | tens to thousands of GPU-hours | indexing + longer prompts at every request |
| Knowledge freshness | frozen at training time | frozen | update the index any time |
| Risks | forgetting, stability gap, big compute | overfitting; teaching facts via SFT raises hallucination | retrieval misses, context limits, latency |

Evidence to anchor the choice:

- **Facts via fine-tuning are learned slowly and cause hallucination.** Gekhman et al. (2024) found that "large language models struggle to acquire new factual knowledge through fine-tuning": examples with new facts are learned much more slowly than ones consistent with what the model knows, and as they are learned, they "linearly increase the model's tendency to hallucinate". Their conclusion: models mostly acquire factual knowledge in pretraining, and fine-tuning teaches them to use it.
- **RAG beats unsupervised fine-tuning for knowledge injection.** Ovadia et al. (2023) found that "RAG consistently outperforms" unsupervised fine-tuning on both previously seen and new knowledge, and that models need many paraphrases of a fact to learn it through training.
- **CPT wins for whole distributions.** New languages, programming languages and scientific domains (Code Llama, DeepSeekMath, Swallow) need billions of tokens of exposure that neither SFT nor retrieval can provide.

Rules of thumb:

1. **Need the model to behave differently** (follow a format, use tools, adopt a persona) → SFT, then preference/RL.
2. **Need specific, changing, or citable facts** (your company's docs, this week's prices) → RAG. Add SFT on "answer from retrieved context" if the model uses context poorly.
3. **Need fluency in a whole language or domain**, and you have $\gtrsim 10^{10}$ tokens of it → CPT (+ replay), then SFT on top.
4. **Building your own base model** → plan mid-training and long-context stages from the start, and keep the pre-decay checkpoint so later CPT branches are cheap.

They combine: a domain model often gets CPT (language of the domain), then SFT (tasks), then RAG at serving time (fresh facts).

## Case studies

### Code Llama (Meta, 2023)

- Initialized from Llama 2 (2T tokens, of which only 80B were code) and trained on **500B tokens** (1T for the 70B model): 85% code, 8% natural language about code, 7% general natural language.
- Starting from Llama 2 beat training from scratch: after 500B tokens, the from-scratch 7B's loss equalled Code Llama 7B's loss at about half of its training, and the gap kept growing.
- Specializations: Code Llama - Python on another **100B** Python-heavy tokens; fill-in-the-middle training for most sizes.
- **Long context fine-tuning (LCFT)**: sequences of 16,384 tokens (up from 4,096), RoPE base reset from 10,000 to $10^6$, LR $2 \times 10^{-5}$, about 10,000 steps; the models then handle inputs up to ~100,000 tokens.

### DeepSeek-Coder-V2 and DeepSeekMath (DeepSeek, 2024)

- **DeepSeek-Coder-V2**: "further pre-trained from an intermediate checkpoint of DeepSeek-V2 with additional 6 trillion tokens". The checkpoint had seen 4.2T tokens, so the model saw 10.2T total. Mix: 60% source code, 10% math, 30% natural language. Programming languages went from 86 to 338 and context from 16K to 128K. Starting from a non-decayed intermediate checkpoint avoided a hard LR re-warm.
- **DeepSeekMath 7B**: initialized from DeepSeek-Coder-Base-v1.5 7B (code models turned out to be a better starting point for math) and trained on **500B tokens**: 56% the new DeepSeekMath Corpus (120B math tokens mined from Common Crawl with an iterative fastText classifier), 4% AlgebraicStack, 10% arXiv, 20% GitHub code, 10% general text. The 7B base reached 64.2% on GSM8K and 36.2% on MATH, ahead of Minerva 540B.

### Llama 3 annealing and expert branches (Meta, 2024)

- Three stages: pretraining, long context (8K → 128K in six stages, ~800B tokens), then an anneal (LR linearly to 0 over the final 40M tokens at 128K, very-high-quality sources upsampled, Polyak averaging). Annealing also served as the data-quality test above.
- **Branching as CPT**: a code expert continued on 1T tokens (>85% code), ending with long-context fine-tuning to 16K, and a multilingual expert on a 90% multilingual mix. Both produced better post-training data; neither was shipped.

### OLMo 2 and Olmo 3 mid-training (Ai2, 2024-2025)

- **OLMo 2**: stage 2 (5-10% of FLOPs) on Dolmino Mix 1124 with linear decay to zero, micro-annealing to pick math sources, and souping of 3-4 anneal runs.
- **Olmo 3**: pretraining on Dolma 3 Mix (5.9T tokens) → Dolmino mid-training (100B tokens from a 2.19T pool) → Longmino long-context extension (50B for 7B, 100B for 32B; 34% long documents, filtered by gzip compressibility, plus 66% mid-training data; 8K → 65K with YaRN). Data, code and checkpoints are all released, so it is the best public reference for this lesson.

## Worked example: a CPT plan for a 32B model

You have your own Qwen3-32B-shaped base ($N = 32.76$B, $d = 5120$, 64 layers, untied embeddings), pretrained on 15T mostly-English tokens with a WSD schedule. You want strong Hindi.

**1. Check the tokenizer.** Suppose you measure 4.0 tokens per Hindi word with the current tokenizer, vs about 1.3 for English. Fertility is 3× English, so extend. Train a 20,000-token Hindi BPE and merge it; suppose fertility drops to 1.6 tokens/word.

- New parameters: $2 \times 20{,}000 \times 5{,}120 = 204.8$M (embedding + LM head), so $N' = 32.96$B.
- Your 25B-word Hindi corpus is now $25 \times 1.6 = 40$B tokens instead of $25 \times 4.0 = 100$B: **2.5× less compute per epoch** and 2.5× more Hindi per context window.

**2. Data mix.** 40B Hindi tokens at 75%, replay at 25% (English web, code and math resembling the original mix; a large language shift, so closer to Ibrahim et al.'s 25% than their 5%). Total tokens:

$$D = \frac{40\text{B}}{0.75} = 53.3\text{B tokens} \quad (13.3\text{B replay}).$$

Include some English-Hindi parallel text as bridge data.

**3. Compute.**

$$C = 6\,N'\,D = 6 \times 32.96 \times 10^9 \times 53.3 \times 10^9 \approx 1.05 \times 10^{22} \text{ FLOPs},$$

about 0.36% of the $2.95 \times 10^{24}$ FLOPs of the original pretraining. At 40% MFU on H100s ($3.96 \times 10^{14}$ FLOP/s effective): $1.05 \times 10^{22} / 3.96 \times 10^{14} / 3600 \approx 7{,}400$ GPU-hours, about **29 hours on 256 GPUs**, about $15K at $2/GPU-hour.

**4. Schedule.**

- Stage A (~1-2B tokens): train only the new embedding and LM-head rows (body frozen), so new tokens get sensible vectors before they push gradients into the body.
- Stage B: full-parameter CPT from the **pre-decay** checkpoint at its stable LR (no re-warm needed). If you only had the final decayed checkpoint, re-warm over ~1% of steps to ~50% of the original peak.
- Stage C (last ~15-20%): decay to ~0 on the best Hindi data (curated news, Wikipedia, textbooks, Hindi math and QA) plus replay. Optionally run 2-3 such anneals with different data orders and average them.

**5. Evaluate at every checkpoint.** Hindi perplexity and benchmarks (target), English held-out perplexity and general benchmarks (forgetting), and a small instruction probe. Expect a stability-gap dip in the first few percent of stage B; judge the run after the decay. If English drops more than you accept, raise replay, lower the peak LR, or average the result with the base.

**6. Then post-train** (M15-M17) with Hindi plus English SFT data. RAG stays the right tool for fresh facts.

## How frontier labs do it

- **Staged pretraining is universal.** Llama 3 (2024): pretrain → long context (~800B tokens, 8K → 128K) → anneal with Polyak averaging. Qwen3 (May 2025): 30T+ general → ~5T reasoning-heavy with faster decay → long context at 32K. OLMo 2 and Olmo 3 (2024-2025): pretrain → mid-train (50-300B tokens, souped) → long context (Olmo 3: 100B tokens for 32B). These remain the best fully documented recipes at 7-32B.
- **Mid-training mixes moved to synthetic, reasoning and agent data.** 2025: Olmo 3's Dolmino Mix is mostly synthetic math, code, QA and reasoning traces; SmolLM3 adds ~140B tokens of reasoning traces; Qwen3's S2 raises STEM, code and synthetic data. 2026: DeepSeek-V4 ([arXiv 2606.19348](https://arxiv.org/abs/2606.19348)) adds agentic coding data in mid-training; GLM-5 ([arXiv 2602.15763](https://arxiv.org/abs/2602.15763)) adds ~160B tokens from ~10M issue-PR pairs and runs its 32K → 128K → 200K extension (1.55T tokens) inside mid-training.
- **Long context moved into pretraining and grew to 1M.** DeepSeek-V4 (Apr 2026) grows length 4K → 16K → 64K → 1M inside its 32-33T-token run; Kimi K3 ([arXiv 2607.24653](https://arxiv.org/abs/2607.24653), Jul 2026) reaches 1M in its cooldown (table above). The "extend at the end" recipe is still the right default for a 32B model at 128K, but flagships no longer use it.
- **Architecture changes ride on continued pretraining.** DSA conversion in DeepSeek-V3.2 (~946B tokens), GLM-5 (20B) and Mistral Large 4 (~213B), and Mistral's attention surgery after its agentic penalty ([technical report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/assets/technical_report.pdf), autumn 2026); details in "Mid-training in 2026".
- **Domain models are CPT models.** Code Llama (500B-1T tokens from Llama 2), DeepSeek-Coder-V2 (6T tokens from a DeepSeek-V2 intermediate checkpoint), DeepSeekMath (500B tokens from a code model), and Llama 3's internal code and multilingual experts. Language adaptation with vocabulary extension is standard for languages the base tokenizer serves poorly: Chinese LLaMA (2023), Swallow for Japanese (2024), Hungarian/Thai (Csaki et al., 2023).

## Common mistakes and misconceptions

- "Mid-training is just more pretraining" → It is more next-token training, but at the decaying end of the LR schedule on a much more curated mix. Its effect per token is much larger than an average pretraining token, which is why labs measure datasets with anneals.
- "Continue CPT at the final tiny LR to be safe" → At $\eta_{\min}$ the model barely adapts. Re-warm (or start from a pre-decay checkpoint) and decay again; control forgetting with replay and the peak LR instead.
- "Replay is optional if the new data is high quality" → Quality does not protect old skills; only gradients on old-distribution data do. Even 1-5% replay helps a lot, and large shifts need ~25%.
- "The first CPT checkpoints show the model got worse, so the recipe failed" → That is the stability gap: an early drop then recovery is expected. Judge after the recovery and the final decay.
- "Teach the model our company's facts with SFT" → Fine-tuning learns new facts slowly and raises hallucination. Use RAG for facts, SFT for behaviour, CPT for whole domains or languages.
- "Always extend the vocabulary for a new language" → Only if fertility is much worse than for English. Large modern vocabularies often cover major languages; extension adds parameters, undertrained tokens and engineering work.
- "Train long context from the start for best results" → It multiplies attention cost and wastes compute on packed short documents. Train short first and grow the length in steps: at the end with ~1-2% of tokens for a 32B model, or through pretraining and the cooldown as the 1M-context flagships of 2026 do.
- "If the loss is unchanged, an architecture change during mid-training is free" → Mistral Large 4's KV-saving layout matched full attention on perplexity but lost on agentic tasks after mid-training and SFT. Judge surgery by post-mid-training task evals, not loss.

## Read more

- [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656) — OLMo Team, 2024. The clearest public description of a mid-training stage, micro-annealing and souping.
- [Olmo 3](https://arxiv.org/abs/2512.13961) — Olmo Team, 2025. Fully open: Dolmino mid-training mix, microanneal methodology, Longmino long-context recipe and a survey of others' extension budgets.
- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) — Llama Team, 2024. Sections 3.1.3 and 3.4: annealing data, annealing as a data-quality test, long-context stages, expert branches.
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) — Qwen Team, 2025. Section 3.2: the three-stage (general, reasoning, long-context) pretraining.
- [Simple and Scalable Strategies to Continually Pre-train Large Language Models](https://arxiv.org/abs/2403.08763) — Ibrahim et al., 2024. LR re-warming/re-decaying, replay percentages, infinite schedules; builds on [Gupta et al., 2023](https://arxiv.org/abs/2308.04014) on how re-warming first raises the loss.
- [Mistral Large 4 technical report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/assets/technical_report.pdf) — Mistral, 2026. The agentic penalty, attention surgery mid-pretraining, DSA conversion budgets, and how mid-training LR and rehearsal were tuned.
- [Efficient Continual Pre-training by Mitigating the Stability Gap](https://arxiv.org/abs/2406.14833) — Guo et al., 2024. The stability gap in LLM CPT and three strategies to shrink it.
- [Code Llama: Open Foundation Models for Code](https://arxiv.org/abs/2308.12950) — Rozière et al., 2023. A complete domain-CPT recipe including long-context fine-tuning.
- [DeepSeek-Coder-V2](https://arxiv.org/abs/2406.11931) and [DeepSeekMath](https://arxiv.org/abs/2402.03300) — DeepSeek-AI, 2024. Large-scale code and math CPT with explicit mixes.
- [Efficient and Effective Text Encoding for Chinese LLaMA and Alpaca](https://arxiv.org/abs/2304.08177) — Cui et al., 2023. The standard vocabulary-extension recipe.
- [How to Train Long-Context Language Models (Effectively)](https://arxiv.org/abs/2410.02660) — Gao et al., 2024 (ProLong). Long/short data mixing, length scaling, evaluation beyond needles.
- [Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?](https://arxiv.org/abs/2405.05904) — Gekhman et al., 2024. Why SFT is the wrong tool for injecting facts.

## Key terms

- **Mid-training** — A short stage after main pretraining on a curated high-quality mix, usually while the LR decays to near zero.
- **Annealing** — Decaying the learning rate to (near) zero at the end of training; also Llama 3's name for mid-training.
- **WSD schedule** — Warmup-stable-decay: constant LR for most of training, then a short decay, which leaves reusable pre-decay checkpoints.
- **Micro-anneal** — A small anneal (e.g. 5B candidate + 5B web tokens) from a mid-run checkpoint to measure one dataset's value.
- **Souping / checkpoint averaging** — Averaging the weights of several runs or checkpoints from the same starting point.
- **Long-context extension** — Training at longer sequence lengths after adjusting RoPE so the model works at 32K-128K tokens.
- **ABF (adjusted base frequency)** — Raising RoPE's base (e.g. 10,000 → 1,000,000) so rotations are slower at long range.
- **YaRN** — A RoPE extension method that interpolates low-frequency dimensions and rescales attention temperature.
- **Continual pretraining (CPT)** — More next-token training of an existing base model on a new distribution (domain or language).
- **LR re-warming / re-decaying** — Raising the LR again at the start of CPT, then decaying it again at the end.
- **Replay (rehearsal)** — Mixing a fraction of the original pretraining distribution into CPT data to limit forgetting.
- **Model surgery** — Changing a trained model's architecture (e.g. dense → sparse attention, removing sliding windows) and continuing training so it recovers, instead of pretraining anew.
- **Catastrophic forgetting** — Loss of old abilities when a network is trained on a new distribution.
- **Stability gap** — The sharp early drop and later recovery of performance after switching training distributions.
- **Fertility** — Average number of tokens a tokenizer produces per word (or character) of a language.
- **Vocabulary extension** — Adding new tokens to a tokenizer and new rows to the embedding and LM head of a trained model.
- **RAG** — Retrieval-augmented generation: putting retrieved documents into the prompt at inference instead of training facts into weights.
