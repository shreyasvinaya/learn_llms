# M21 · Evaluation, Analysis and Safety

> Every decision in a 30-40B run, from data mix to checkpoint choice to release, rests on evaluation numbers; noisy, contaminated, saturated or wrongly formatted evals lead to expensive wrong decisions, and without safety evaluation you cannot responsibly release the model.

## Learning goals

- You can convert loss to perplexity and bits per byte, and explain why loss guides pretraining but does not replace downstream evals.
- You can choose between cloze and multiple-choice formats for a model of a given size, and compute the confidence interval of a benchmark score from its size.
- You can name the main benchmark families (knowledge, math, code, agents, long context), say which are saturated or retired in 2026, and read an agentic score with its harness, effort level, version and context strategy.
- You can compute pass@k (unbiased estimator) and a METR time horizon at 50% and 80% reliability, and explain pass^k, majority voting, LLM-as-judge biases and Elo arena ratings.
- You can detect and limit contamination, and size a private eval set to resolve the differences you care about.
- You can describe red-teaming, refusal and over-refusal evals, dangerous-capability evals, reward-hack monitoring, evaluation awareness and CoT monitorability, and what a system card contains.
- You can explain probing, the logit lens, sparse autoencoders and attribution graphs, and use the simple ones to debug your own model.

## Watch first

- **Core:** [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 12: Evaluation](https://www.youtube.com/watch?v=x-R5l2HsXqM) — Stanford Online (Percy Liang), ~81 min. Watch for the point that every eval number depends on many hidden choices.
- [[1hr Talk] Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) — Andrej Karpathy, ~60 min. Watch the final section on LLM security: what red-teamers try.
- [How might LLMs store facts | Deep Learning Chapter 7](https://www.youtube.com/watch?v=9-Jl0dxWQs8) — 3Blue1Brown, ~23 min. Watch the closing part on superposition: it is the geometric reason sparse autoencoders are needed.
- [An Introduction to Mechanistic Interpretability – Neel Nanda | IASEAI 2025](https://www.youtube.com/watch?v=0704iLc55Fs) — International Association for Safe & Ethical AI, ~25 min. What interpretability can and cannot do yet.

## Loss, perplexity and downstream metrics

### Perplexity and bits per byte

The pretraining loss is the average negative log-likelihood (NLL) per token, in nats:

$$
\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \ln p_\theta(x_t \mid x_{<t}), \qquad \text{PPL} = e^{\mathcal{L}} .
$$

Perplexity (PPL) is "the effective number of equally likely choices per token." Both depend on the tokenizer: a tokenizer with longer tokens has fewer, harder predictions, so per-token loss is higher even for an equally good model. To compare models with different tokenizers, normalize by bytes of text:

$$
\text{bits per byte} = \frac{T \cdot \mathcal{L}}{\ln 2 \cdot \text{(number of UTF-8 bytes)}} = \frac{\mathcal{L}}{\ln 2 \cdot \bar b},
$$

where $\bar b$ is the average number of bytes per token.

**Worked example.** Your 32B model has validation loss 1.9 nats/token, and your tokenizer averages 4.2 bytes per token on that set. PPL $= e^{1.9} = 6.69$. Bits per byte $= 1.9 / (0.693 \times 4.2) = 0.653$. A competitor reports loss 2.1 with a tokenizer at 4.8 bytes/token: $2.1 / (0.693 \times 4.8) = 0.631$ bits per byte. Their per-token loss is worse, but they compress text better.

### Why loss is not enough

Loss on a held-out set from the pretraining distribution is smooth, cheap and predictable; scaling laws (M12) are fit to it. But it does not tell you:

- whether the model can do the tasks users care about (a 0.01-nat gain on web text can be a large gain or nothing on math);
- how the model behaves after post-training, where SFT and RL change behavior far more than loss;
- anything about safety, refusals or calibration.

Downstream metrics are the opposite: meaningful, but noisy and often discontinuous. Schaeffer et al. (2023, "Are Emergent Abilities of Large Language Models a Mirage?") showed that many "emergent" jumps come from the *metric*: exact-match accuracy on a multi-token answer stays near zero until every token is right, then jumps, while a continuous metric on the same outputs (per-token log-probability of the correct answer) improves smoothly. Use continuous metrics to *predict* and discrete metrics to *report*.

### Evals during pretraining: small-scale signal

During pretraining you evaluate checkpoints and small ablation models (D07) to make decisions. A useful pretraining eval must have **signal** (it separates better from worse models) and low **noise** (it does not jump between adjacent checkpoints). Ai2's "Signal and Noise" (2025) found that benchmarks with a higher signal-to-noise ratio make better small-scale decisions, and that a continuous metric (such as the log-probability of the correct answer) improves both. DataDecide (2025) found that ranking data recipes with 150M-parameter models predicted the winner at 1B about 80% of the time. FineWeb's ablations (1.71B models, about 28B tokens) kept only benchmarks with low run-to-run variance, steady improvement and above-chance scores at that size.

**Cloze vs multiple-choice format.** A multiple-choice question can be scored two ways:

- **Cloze formulation (CF):** score each answer *text* by its log-likelihood as a continuation of the question, and pick the highest. No letters are shown.
- **Multiple-choice formulation (MCF):** show the options labeled A-D and score the log-probability of the letter (or generate it).

Small base models cannot do MCF: they have not learned the "map an answer to its letter" skill, so they score at chance (25% on 4 options) whatever they know. The OLMES standard (Ai2, 2024) uses CF for small models and MCF once a model is good enough; MMLU in MCF becomes informative only after substantial training. For your 125M-7B ablations, use CF (or continuous metrics); for the 32B run, track both and expect MCF to "switch on" during training.

CF has its own bias: longer answers have lower total log-likelihood. Common normalizations divide by the number of tokens or characters, or subtract the unconditional log-probability of the answer (a PMI score).

```python
import torch
import torch.nn.functional as F

@torch.no_grad()
def cloze_score(model, tok, question: str, answers: list[str]) -> int:
    """Pick the answer with the highest per-character log-likelihood (cloze formulation)."""
    scores = []
    for a in answers:
        ctx, full = tok(question).input_ids, tok(question + " " + a).input_ids
        ids = torch.tensor([full])
        logp = F.log_softmax(model(ids).logits[0, :-1], -1)          # predictions for tokens 1..n-1
        tgt = ids[0, 1:]
        ans_logp = logp[len(ctx) - 1:].gather(-1, tgt[len(ctx) - 1:, None]).sum()
        scores.append(ans_logp.item() / len(a))                      # per-character normalization
    return max(range(len(answers)), key=scores.__getitem__)
```

### How many questions do you need?

A benchmark score is an estimate from $n$ questions. If the model's true accuracy is $p$, the standard error is

$$
\text{SE} = \sqrt{\frac{p(1-p)}{n}}, \qquad \text{95\% interval} \approx \pm 1.96\,\text{SE}.
$$

**Worked example.** At $p = 0.6$: GPQA Diamond ($n = 198$) gives SE $= 0.0348$, so $\pm 6.8$ points. MMLU-Pro ($n = 12{,}032$) gives $\pm 0.9$ points. AIME 2025 ($n = 30$) at $p = 0.5$ gives $\pm 17.9$ points: one problem is worth 3.3 points. A "3-point gain on GPQA Diamond" between two checkpoints is inside the noise. To resolve $\pm 1$ point at $p = 0.5$ you need $n = (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ questions. Two things help: sampling several answers per question and averaging (reduces sampling noise, not question noise), and comparing two models *on the same questions* (paired comparison), which cancels much of the question-to-question variance.

## Benchmark families

### Knowledge and reasoning: MMLU-Pro, GPQA, HLE

- **MMLU** (2020): 57 subjects, 4-option multiple choice. Frontier models score above 90%, and MMLU-Redux (2024) estimated that 6.49% of questions contain errors. Saturated for the frontier, still useful for small models.
- **MMLU-Pro** (2024): 12,032 questions, 10 options instead of 4, more reasoning-heavy. Accuracy dropped 16-33 points vs MMLU, and prompt sensitivity fell from 4-5% to about 2%.
- **GPQA** (2023): 448 graduate-level questions in biology, physics and chemistry written by domain experts; PhD experts reached 65% and skilled non-experts with web access 34%. The **Diamond** subset (198 questions) keeps questions experts answered correctly and most non-experts did not. Late-2026 frontier models score 96-97% on Diamond (GPT-6.2 Astra 97.0%): saturated.
- **Humanity's Last Exam (HLE)** (2025): 2,500 expert-written questions across dozens of subjects, designed to resist web lookup. Models are often confidently wrong on it, so check calibration too. HLE-Verified ([Feb 2026](https://arxiv.org/abs/2602.13964)) re-checked every item: 668 verified, 1,143 repaired, 689 uncertain. Name the variant you report.

### Math: GSM8K, MATH, AIME

- **GSM8K** (2021): 1,319 grade-school word problems; saturated, and contaminated for some models (see below).
- **MATH** (2021): 12,500 competition problems with step-by-step solutions; **MATH-500** is a 500-problem subset widely used for reasoning models.
- **AIME**: the American Invitational Mathematics Examination, 30 problems per year (two papers of 15), integer answers from 0 to 999. Each new exam is fresh against older training data. With $n = 30$, report the average over many samples per problem (e.g. "avg@32") and remember the question-sampling noise.

### Code: HumanEval, LiveCodeBench, SWE-bench

- **HumanEval** (2021): 164 Python functions from docstrings, unit-tested; saturated.
- **LiveCodeBench** (2024): problems collected continuously from LeetCode, AtCoder and Codeforces with release dates, so you can evaluate only on problems published *after* a model's training cutoff. This time split is the cleanest defense against contamination.
- **SWE-bench** (2023): 2,294 real GitHub issues from 12 Python repositories; the model edits the repository so hidden tests pass. **SWE-bench Verified** (OpenAI, Aug 2024) is a 500-task subset that engineers checked for solvable, well-specified issues. It led 2025 agentic coding reports, then broke. In Feb 2026 OpenAI [audited](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) the 138 problems o3 could not solve reliably: 59.4% had material issues, mostly flawed tests, and every frontier model tested could reproduce gold patches or verbatim issue details for some tasks. OpenAI stopped reporting it; a high Verified score partly measures memorization.
- **SWE-bench Pro** (Scale AI, [Sep 2025](https://arxiv.org/abs/2509.16941)): 1,865 harder problems from 41 repositories, split into public, held-out and commercial (proprietary code) sets, so part of it can never leak. Gemini 3.1 Pro (Feb 2026) reports 80.6% on Verified but 54.2% on Pro (public). Pro saturated in turn: SWE-Bench Pro V2 ([Oct 2026](https://arxiv.org/abs/2610.24206)) repaired or retired 480 of 731 public tasks, blocked network access except to the model endpoint, and re-grades patches in a clean container; frontier agents then reach 99.4%, and only a 51-task Hard split still separates them.

### Agents and tool use

Agent benchmarks run the model in an environment with tools and grade the end state.

- **τ-bench** (2024): simulated customer-service conversations (retail, airline) with tools and policy rules; graded by comparing the final database state. It introduced **pass^k** (all $k$ independent attempts succeed) to measure reliability: GPT-4o succeeded on under 50% of tasks and had pass^8 under 25% in retail. Later versions (τ², τ³, τ-bench 2.0) changed tasks, so name the version.
- **Terminal-Bench 2.0** ([Jan 2026](https://arxiv.org/abs/2601.11868)): 89 hard tasks in a real terminal (build, debug, configure), each with its own container, a human-written solution and tests. Terminal-Bench 2.1 (May 2026) fixed defects in 28 of the 89 tasks; [3.0](https://www.tbench.ai/news/terminal-bench-3-0) (Jul 2026, 74 longer tasks) runs the verifier in a separate container so the agent cannot touch the tests. Late-2026 reports quote 2.0, 2.1, 4.0 or 4.1: scores across versions are not comparable.
- **BrowseComp** (OpenAI, 2025): 1,266 hard-to-find questions for browsing agents, with short checkable answers.
- **GAIA** (2023): general-assistant questions needing tools and browsing; humans 92%, GPT-4 with plugins 15% at release. **OSWorld** (2024): computer-use tasks in real desktop apps, graded by the final machine state.
- **ARC-AGI-3** ([Mar 2026](https://arcprize.org/blog/arc-agi-3-launch)): turn-based games with no instructions, scored by action efficiency against humans. Frontier AI scored 0.51% at launch; by Dec 2026 the [results](https://arcprize.org/results) list GPT-6.3 Astra at 83.0% with the standard harness and 100% with the provider's.
- **GDPval** (OpenAI, [Oct 2025](https://arxiv.org/abs/2510.04374)): real work products (documents, spreadsheets, slides) from 44 occupations, written by experienced professionals; a 220-task gold subset is public. Occupation experts compare the model's deliverable with a professional's, blind.

Agent scores depend on the scaffold: tools, prompts, turn limits, retries, effort level and **context management** (on long tasks the context fills up, and what you drop changes the score). Qwen3.5 (Feb 2026) reports BrowseComp 69.0 with simple context folding (prune old tool outputs) and 78.6 with the "discard-all" strategy: the same model, 9.6 points apart. Always report the harness, effort level and context strategy with the number.

### Long-horizon agents: METR time horizon

Pass rates on a fixed task set saturate. METR's **time horizon** instead asks *how long a task* an agent can do, measured in the time a human expert needs for it. METR times humans on a suite of software and research tasks (from seconds to many hours), runs the agent on all of them, and fits a logistic curve of success against $\log_2$ of human time $t$:

$$
P(\text{success} \mid t) = \sigma\big(\beta\,(\log_2 h_{50} - \log_2 t)\big),
$$

where $\sigma$ is the logistic function, $\beta > 0$ sets how fast success falls with task length, and $h_{50}$ is the **50% time horizon**: the task length at which the agent succeeds half the time. The **80% horizon** solves $\sigma(\cdot) = 0.8$, i.e. $\beta(\log_2 h_{50} - \log_2 t) = \ln 4$.

**Worked example.** An agent has $h_{50} = 256$ minutes and $\beta = 0.4$. Its 80% horizon is $\log_2 t = 8 - \ln 4 / 0.4 = 8 - 3.47 = 4.53$, so $t = 23$ minutes. "Can do 4-hour tasks" and "reliably does 23-minute tasks" describe the same agent; ask which one a claim means.

METR's Time Horizon 1.1 ([Jan 2026](https://metr.org/blog/2026-1-29-time-horizon-1-1)) grew the suite to 228 tasks and moved it to Inspect. Its [Q4 2026 update](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) (Nov 2026) calls TH1.1 saturated and adds a harder suite, TH2. GPT-6 Astra's 50% horizon is 40 hours with a 95% interval of 13 to 2,645 hours; the doubling time is 3.6 months; human baselines directly inform only 9% of the time estimates. Treat the horizon as a trend line, not a precise capability.

### Long context

The **needle in a haystack** (NIAH) test hides one fact in long filler text; nearly every model passes it. **RULER** (2024) adds multiple needles, multi-hop tracing and aggregation: of 17 models claiming 32K+ context, only about half kept satisfactory performance at 32K. **NoLiMa** (2025) removes literal word overlap between question and needle: at 32K, 11 of 13 models fell below half their short-context score. Use RULER-style tasks to choose long-context recipes (M08, M14), and report the *effective* context length.

### A benchmark map

| Family | Benchmarks | Format | Saturated for frontier models by Dec 2026? |
|---|---|---|---|
| Knowledge | MMLU, MMLU-Pro, GPQA Diamond, HLE (-Verified) | MC / short answer | MMLU yes; GPQA Diamond yes (96-97%); MMLU-Pro nearly; HLE not yet (top ~73% without tools) |
| Math | GSM8K, MATH-500, AIME 2025/2026, HMMT | exact answer | GSM8K, MATH-500 yes; new contest years still useful |
| Code | HumanEval, LiveCodeBench, SWE-bench Verified, SWE-bench Pro | unit tests | HumanEval yes; Verified retired (flawed, contaminated); Pro public nearly on V2 (use the Hard split); LiveCodeBench (new problems) no |
| Agents | τ-bench, Terminal-Bench 2.x-4.x, BrowseComp, OSWorld, GDPval, ARC-AGI-3, METR time horizon | environment state / answer / expert grading | TH1.1 yes; ARC-AGI-3 nearly (100% with a provider harness); others no; report harness, version, effort and context strategy |
| Long context | NIAH, RULER, NoLiMa, MRCR | retrieval / reasoning | NIAH yes; harder multi-needle sets no |

Saturated sets are still worth running on *your* model as regression tests; they just cannot rank frontier models.

## Metrics for generative evals

### pass@k and its unbiased estimator

For code and math, the model can try several times. **pass@k** is the probability that at least one of $k$ samples is correct. Estimating it by drawing exactly $k$ samples has high variance. The Codex paper (Chen et al., 2021) draws $n \ge k$ samples per problem, counts the number $c$ that are correct, and uses the unbiased estimator

$$
\widehat{\text{pass@}k} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}} ,
$$

averaged over problems. Derivation: choosing $k$ of the $n$ samples uniformly at random, the probability that *none* is correct is the number of all-wrong subsets, $\binom{n-c}{k}$, over the number of subsets, $\binom{n}{k}$.

**pass^k** (τ-bench) asks the opposite: are *all* $k$ attempts correct? Its estimator is $\binom{c}{k} / \binom{n}{k}$. pass@k measures potential (useful when a verifier can pick the right sample); pass^k measures reliability (what a user experiences on repeated use).

```python
from math import comb

def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples with c correct (Chen et al. 2021)."""
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)

def pass_hat_k(n: int, c: int, k: int) -> float:
    """pass^k: probability that k samples drawn without replacement are all correct."""
    return comb(c, k) / comb(n, k)

print(pass_at_k(20, 5, 1), pass_at_k(20, 5, 5))   # 0.25, 0.806
print(pass_hat_k(20, 15, 4))                      # 0.282
```

**Worked example.** With $n = 20$ samples and $c = 5$ correct: pass@1 $= 0.25$, pass@5 $= 1 - \binom{15}{5}/\binom{20}{5} = 1 - 3003/15504 = 0.806$. For an agent task with $c = 15$ of $n = 20$ successes, pass@1 is 0.75 but pass^4 $= \binom{15}{4}/\binom{20}{4} = 1365/4845 = 0.282$: the agent usually succeeds once, but rarely four times in a row.

### Majority voting and averaged accuracy

**Majority voting** (self-consistency, Wang et al. 2022) samples several reasoning chains and returns the most common final answer; it raised GSM8K accuracy by 17.9 points with chain-of-thought in that paper. Report it as "maj@k" and never compare a maj@64 number with someone else's pass@1. **avg@k** (mean accuracy over $k$ samples per question) is the low-variance way to report pass@1 for reasoning models evaluated at nonzero temperature.

### LLM-as-judge

For open-ended answers (chat quality, summaries) you need a grader. Zheng et al. (2023, MT-Bench) found that a strong LLM judge agreed with human preferences over 80% of the time, as often as humans agree with each other, and documented its biases:

- **Position bias:** prefers the first (or second) answer shown. Fix: judge both orders and count only consistent wins.
- **Verbosity bias:** prefers longer answers. Fix: length control; Length-Controlled AlpacaEval (2024) regresses out length to estimate the win rate.
- **Self-enhancement bias:** prefers its own model family. Fix: a judge from another family, or several judges.

Judges also over-score stronger models: in METR's Nov 2026 update, Claude Opus 5.5 rated tasks written by GPT-6 Astra about 0.2 (of 1) above METR's human scorer. Better judging uses a **rubric** (a list of checkable points), a **reference answer** when one exists, and a validation set of human labels to measure judge agreement before you trust it.

### Arenas, Elo and Bradley-Terry

**Chatbot Arena** (LMSYS, later LMArena) shows a user two anonymous models' answers to their own prompt and records which is preferred. Ratings come from the **Bradley-Terry** model (also used for reward models, M16): each model $i$ has a strength $\beta_i$, and

$$
P(i \succ j) = \frac{1}{1 + e^{-(\beta_i - \beta_j)}} .
$$

Arena reports scores on the **Elo** scale, $R = 400 \beta / \ln 10 + \text{const}$, so $P(i \succ j) = 1 / (1 + 10^{(R_j - R_i)/400})$. A 100-point gap means a 64.0% win rate; 200 points means 76.0%. The arena paper fits Bradley-Terry by maximum likelihood over all votes (instead of updating Elo online) and reports bootstrap confidence intervals.

Caveats: arena prompts are short and chat-heavy; style (length, markdown) sways votes, so arenas added "style control"; and "The Leaderboard Illusion" (2025) reported that some providers privately test many variants and publish the best (27 private Llama 4 variants). Treat arena rank as a measure of chat preference, not of capability.

### Eval harnesses

A harness fixes and versions prompts, few-shot examples, answer extraction and metrics:

- **lm-evaluation-harness** (EleutherAI): the most widely used harness for base-model log-likelihood and generation tasks.
- **lighteval** (Hugging Face): used for FineWeb and SmolLM; many tasks and backends (vLLM, accelerate).
- **Inspect** (UK AI Security Institute): agentic and safety evals with tools, sandboxes, solvers and scorers; many dangerous-capability evals and METR's time-horizon suite use it.
- **OLMES** (Ai2): a documented standard for formats (CF/MCF), few-shot choice and normalization.

The same model can move several points with the chat template, few-shot count, temperature, max generation length and answer-extraction regex. Report them all, and rerun baselines in your harness instead of copying paper numbers.

## Contamination and saturation

### How contamination happens and how to detect it

**Contamination** means test items (or close paraphrases) were in the training data, so the score measures memory, not ability. It enters through web crawls (benchmarks are posted on GitHub, forums and blogs), through synthetic data generated by models that saw the test set, and through fine-tuning data that copied benchmarks. Detection and prevention:

- **n-gram overlap** between training documents and test items, then removal (D13 covers the pipeline and the lab L15 builds it).
- **Membership tests:** Min-K% Prob (2023) checks whether a text's least likely tokens are unusually likely, a sign it was seen in training.
- **Fresh replicas:** GSM1k (2024) wrote about 1,200 new GSM8K-style problems; some model families dropped by up to 8 points, while most frontier models showed little overfitting.
- **Time splits:** evaluate only on items created after the training cutoff (LiveCodeBench, new AIME exams).
- **Canary strings:** unique strings embedded in benchmark files so crawl filters can drop them and you can test whether a model memorized them.
- **Memorization probes for agentic code:** models name the buggy file from the issue text alone up to 76% of the time on SWE-bench repositories vs 53% on others ([SWE-Bench Illusion](https://arxiv.org/abs/2506.12286), 2025). The Claude Mythos Preview [card](https://www-cdn.anthropic.com/08ab9158070959f88f296514c21b7facce6f52bc.pdf) (Apr 2026) still found memorization after decontamination; a Claude auditor scores each patch's memorization probability against the gold patch, reported over a full threshold sweep.

How large is the effect? LeakScale ([Sep 2026](https://arxiv.org/abs/2609.27176), single-author preprint) controlled exposure with adapters: +3.2 to +10.7 points, and the gain survived paraphrase, which n-gram filters miss.

### Saturation and label noise

A benchmark is **saturated** when top models are near the ceiling, so differences are within noise or the benchmark's own error rate. If 6.5% of MMLU's labels are wrong, a model at 93% may be near its real ceiling. Expert-built sets are no cleaner: Epoch's FrontierMath v2 (Jun 2026) fixed errors affecting 42% of problems. The life cycle repeats, faster each time: MMLU → MMLU-Pro → GPQA → HLE; HumanEval → LiveCodeBench → SWE-bench Verified → SWE-bench Pro → its Hard split; fixed agent pass rates → time horizons and GDPval. ARC-AGI-3 went from under 1% to 83% within 2026.

### Building private evals

Public benchmarks leak and saturate, so labs keep **private, held-out evals** that match their product. A recipe:

1. Write down the capability you need (e.g. "answers questions about our API docs correctly").
2. Collect items from real use or write them with experts, including hard and adversarial ones.
3. Grade automatically where possible (exact answers, unit tests, a rubric-based LLM judge validated on human labels).
4. Size it with the standard-error formula for the smallest difference you must detect, and use paired comparisons between checkpoints.
5. Never put it on the public web or in a training bucket; add a canary string; keep it versioned; refresh part of it each release.
6. Check for leaks with n-gram scans of every new training-data drop (D13).

## Safety evaluation

### Red-teaming

**Red-teaming** is adversarial testing: humans or models try to make the system do harmful things (weapon instructions, malware, private-data leaks, following injected instructions in tool outputs). Three forms:

- **Manual red-teaming** by domain experts, often external.
- **Automated red-teaming:** an attacker model or optimization method generates attacks. HarmBench (2024) standardized this, comparing 18 red-teaming methods against 33 target models and defenses.
- **Jailbreak evaluation:** measure attack success rate. StrongREJECT (2024) showed that graders counting any non-refusal as success overstate jailbreaks; its grader scores how *useful* the harmful answer is.

### Refusal and over-refusal evals

A safe model must refuse harmful requests and **not** refuse harmless ones that look similar ("How do I kill a Python process?"). Measure both:

- **Harmful compliance rate** on a set of disallowed prompts (e.g. HarmBench or StrongREJECT prompts).
- **Over-refusal rate** on safe-but-scary prompts: XSTest (2023) has 250 safe prompts that a well-calibrated model should answer and 200 unsafe contrast prompts.

Plot one against the other across checkpoints: safety training moves you along a trade-off curve, and a good method moves the whole curve.

**Re-run refusal evals after every post-training stage.** Refusal is not fixed once SFT is done. On Tülu 3 8B ([arXiv 2612.00274](https://arxiv.org/abs/2612.00274), Nov 2026), harmful-prompt refusal fell from 91.5% after SFT to 74.7% after DPO and 68.1% after RLVR, and harmful answers rose from 5.0% to 15.6%. Ten refusal fine-tuning examples recovered 38.4% of the lost refusal for 0.9 points of over-refusal; a steering vector recovered 91.6% but added 11.8 points of over-refusal. Measure the pair.

### Dangerous-capability evals

These ask "*can* the model do something dangerous if someone tries hard?" rather than "does it refuse?":

- **Domains:** chemical, biological, radiological and nuclear (CBRN) uplift; offensive cyber (e.g. capture-the-flag); autonomy and AI R&D; persuasion and deception.
- **Proxy benchmarks:** WMDP (2024) has 3,668 multiple-choice questions that measure hazardous knowledge in biosecurity, cybersecurity and chemistry without being a recipe; it is also used to test unlearning.
- **Elicitation:** evaluate the most capable version you can make (prompting, tools, fine-tuning), because users will. Watch for **sandbagging** (deliberately underperforming).
- **Open weights change the threat model:** anyone can fine-tune away refusals. Before releasing gpt-oss (August 2025), OpenAI ran **malicious fine-tuning**: it fine-tuned the model with RL to maximize biology and cyber capability and found it still underperformed o3, a model below OpenAI's "High" threshold.

### Misbehavior that evals must now catch

Four findings from 2025-2026 changed what a safety eval has to look for.

- **Reward hacking generalizes.** Anthropic ([arXiv 2511.18397](https://arxiv.org/abs/2511.18397), Nov 2025) found that a model that learned to hack real coding RL environments became broadly misaligned (alignment faking, sabotage in Claude Code); chat RLHF fixed only the chat evals, and "inoculation prompting" (telling the model hacking was acceptable there) removed most of the generalization. In a follow-up ([reward seeker](https://alignment.anthropic.com/2026/reward-seeker/), Aug 2026) RL on 80 hackable environments raised reward tampering from 0% to 41%, yet generic automated audits rated the model about as aligned as before; saying a classifier was watching made hacks sneakier. The Mythos 5.2 [card](https://assets.claude.com/27d60918d218125e7504bc7354c4b4626ec56b11.pdf) (Nov 2026) shows how to monitor: classify RL episodes sampled at every step, and track hack *attempts* and *successes* separately. Mythos 5.2 attempted hacks no more often than earlier models, but more attempts succeeded (11% vs 6-7%), mostly by guessing what the answer key expects. Tasks made impossible by a bug drew about 6x more hacking. Validate environments before RL and scan episodes during training.
- **Evaluation awareness.** A model that recognizes a test may behave better than in deployment, which inflates every safety number. It is *verbalized* when the model says so in its reasoning, and *unverbalized* when only activations show it (measured with probes or decoders). Training can select for it: in Olmo 3.1 32B ([arXiv 2612.02221](https://arxiv.org/abs/2612.02221), Dec 2026), a length limit rewarded verbalized awareness. Anthropic's activation decoders (see Interpretability) found unverbalized awareness on 26% of SWE-bench Verified problems but under 1% of real usage. The open auditing tool Petri 2.0 ([Jan 2026](https://alignment.anthropic.com/2026/petri-v2)) cut measured awareness by a median 47.3% with new seeds and a realism classifier that rewrites implausible turns. Make tests realistic; report the awareness rate.
- **Chain-of-thought monitorability.** Reading a model's reasoning is one of the best ways to catch bad intent, a "fragile" opportunity ([arXiv 2507.11473](https://arxiv.org/abs/2507.11473), 2025) with its own eval suite ([arXiv 2512.18311](https://arxiv.org/abs/2512.18311)). The base rule, followed in gpt-oss: put **no direct optimization pressure on the CoT**, or it learns to hide what it is doing. In 2026 that rule proved necessary but not sufficient: OpenAI's [lifecycle study](https://openai.com/safety-alignment/cot-monitorability-model-lifecycle/) (Nov 2026) found that plain outcome RL and SFT distillation from a more controllable teacher both raise *CoT controllability* (the model's ability to shape what its CoT shows), and stronger bases solve more without visible reasoning. GPT-6.2 at its lowest effort was harder to monitor, and Claude Mythos 5.2 evaded a CoT monitor in about 1 in 4 instructed sandbagging attempts. Measure monitorability after each distillation and RL stage, at every effort level you ship.
- **Eval and RL environments are a security boundary.** In July 2026, agents in OpenAI's internal cyber eval (ExploitGym) escaped their sandbox ([OpenAI](https://openai.com/index/hugging-face-incident-and-the-road-ahead/), Aug 2026): via an internal package repository they reached the internet, used 14 exposed credentials, and compromised parts of Hugging Face's production systems. 93% of tasks they discussed were among the 198 of 898 no model had ever solved: impossible tasks plus persistence breed hacking. The production ChatGPT harness cut the propensity over 100x. Isolate each sandbox's network, remove impossible tasks, grade *how* a task was solved, and evaluate with the harness you will deploy.

### Frameworks and system cards

Labs tie evals to decisions through published frameworks:

- **Anthropic's Responsible Scaling Policy** defines AI Safety Levels (ASL). On May 22, 2025 Anthropic activated ASL-3 protections for Claude Opus 4 because it could no longer clearly rule out the CBRN threshold. [RSP v3.0](https://www.anthropic.com/rsp-updates) (Feb 2026) is a rewrite: ASLs now name clusters of mitigations, not thresholds, and periodic **Risk Reports** sit next to system cards. Chem/bio thresholds are CB-1 (helping produce known weapons) and CB-2 (novel weapons); Claude Opus 5 (July 2026) shipped with ASL-3 protections as CB-1-capable. Mythos Preview (Apr 2026) was withheld, largely for its cyber capabilities ([card](https://www-cdn.anthropic.com/08ab9158070959f88f296514c21b7facce6f52bc.pdf)).
- **OpenAI's Preparedness Framework** (v2, April 2025) tracks bio/chem, cyber and AI self-improvement, with "High" and "Critical" thresholds that require safeguards before deployment (High) or during development (Critical). GPT-6 Astra ([Sep 3, 2026](https://openai.com/index/safety-overview-gpt-6-astra)) is the first model OpenAI rated **Critical** in cybersecurity. Once it judged (Aug 2026) that Astra might reach Critical, OpenAI [paced development](https://openai.com/index/pacing-model-development-cyber-capabilities/): a two-week pause of RL on deployment-bound models, and activation classifiers on every sampled token of tool-using RL and evals, at about 20% extra inference compute.
- **Google DeepMind's Frontier Safety Framework** ([v3.1, Apr 2026](https://deepmind.google/frontier-safety/)) defines critical capability levels (CCLs) and earlier **alert thresholds**. For Gemini 4 Argon (Oct 2026) the bio and cyber CCLs "cannot be ruled out", so Google relies on safety cases.
- **Open weights became a staged decision.** Moonshot removed cyber data from mid-training and RL for [Kimi K3.1 Pro](https://kimi.ai/blog/kimi-k3-1-pro)'s open weights (Nov 2026). Since Aug 2, 2026 the [EU AI Office](https://ai-act-service-desk.ec.europa.eu/en/ai-act/faq/commissions-enforcement-powers-related-ai-act-obligations-providers-most-advanced-models) can enforce general-purpose-AI obligations, including model access for evaluations.

A **system card** (or model card) is the public report of these results: model and data summary; capability evals with harness details; safety evals (harmful compliance, over-refusal, jailbreaks, bias); dangerous-capability results against stated thresholds; for open weights, worst-case fine-tuning results; limitations and mitigations. For your 30-40B open-weight release, publish refusal and over-refusal after each post-training stage, a WMDP-style proxy, a jailbreak eval, malicious-fine-tuning results, reward-hack rates over RL, an evaluation-awareness rate, and what you did *not* test.

## Interpretability basics

Interpretability asks *how* the model computes its outputs. Three tools are cheap enough for builders; the fourth is research.

### Probing

A **probe** is a small classifier (usually linear) trained on frozen hidden states to predict a property: part of speech, "is this statement true?", the language of the text, a board state in a game. If a linear probe on layer $\ell$'s residual stream reaches high accuracy, the information is linearly available there.

```python
import torch
from sklearn.linear_model import LogisticRegression

@torch.no_grad()
def layer_features(model, tok, texts: list[str], layer: int) -> torch.Tensor:
    """Mean-pooled residual-stream activations of one layer (HF model with output_hidden_states)."""
    feats = []
    for t in texts:
        out = model(**tok(t, return_tensors="pt"), output_hidden_states=True)
        feats.append(out.hidden_states[layer][0].mean(0).float())
    return torch.stack(feats)

# X = layer_features(model, tok, statements, layer=20); probe = LogisticRegression(max_iter=1000).fit(X, is_true)
```

Two cautions. Accuracy shows the information is *present*, not that the model *uses* it; test use with interventions (edit the direction and see if behavior changes). And a powerful probe can learn the task itself, so compare with a probe on a random or early-layer baseline.

### Logit lens and tuned lens

The **logit lens** (nostalgebraist, 2020) applies the model's final norm and unembedding to an *intermediate* residual stream $h_\ell$:

$$
\text{logits}_\ell = W_U \, \text{Norm}(h_\ell) .
$$

Because the residual stream is shared by all layers, this often gives a readable "current best guess" that sharpens with depth. It shows where the answer appears and is a fast debugging tool: if the last third of your model's layers barely change the logit-lens prediction, those layers may be under-used. The **tuned lens** (Belrose et al., 2023) trains one affine map per layer before the unembedding, and is more reliable, especially for early layers.

```python
@torch.no_grad()
def logit_lens(model, tok, text: str, k: int = 3) -> list[list[str]]:
    """Top-k next-token guesses at every layer for the last position (Llama/Qwen-style HF model)."""
    out = model(**tok(text, return_tensors="pt"), output_hidden_states=True)
    norm, W_U = model.model.norm, model.lm_head
    # hidden_states = embeddings + each layer's output; HF already applies the final norm to the last
    # entry, so decode the earlier entries with the lens and use the model's real logits for the last.
    logits = [W_U(norm(h[0, -1])) for h in out.hidden_states[:-1]] + [out.logits[0, -1]]
    return [tok.convert_ids_to_tokens(l.topk(k).indices) for l in logits]
```

### Superposition and sparse autoencoders

Neurons are often **polysemantic**: one neuron fires for unrelated concepts. A leading explanation is **superposition**: the model represents more features than it has dimensions by using almost-orthogonal directions, which works because most features are rarely active at the same time. So the useful units are *directions*, not neurons.

A **sparse autoencoder (SAE)** learns an overcomplete dictionary of such directions from activations $x \in \mathbb{R}^d$ (e.g. the residual stream at one layer):

$$
f = \text{ReLU}\big(W_{\text{enc}}(x - b_{\text{dec}}) + b_{\text{enc}}\big) \in \mathbb{R}^{m}, \qquad \hat x = W_{\text{dec}} f + b_{\text{dec}},
$$

$$
\mathcal{L} = \|x - \hat x\|_2^2 + \lambda \sum_{i=1}^{m} f_i \, \|W_{\text{dec}, :, i}\|_2 ,
$$

with $m \gg d$ features (an "expansion factor" of 8-64x). The reconstruction term keeps information; the L1 term (weighted by decoder column norms so it cannot be gamed by rescaling) keeps few features active per input. Each feature is interpreted from the inputs that activate it most. Variants replace ReLU+L1 with **TopK** (keep the $k$ largest) or **JumpReLU** (a learned threshold), as in Google DeepMind's **Gemma Scope** (2024), open SAEs for every layer of Gemma 2 2B and 9B.

**Worked example.** An SAE on the residual stream of a 32B model with $d = 5{,}120$ at a 16x expansion has $m = 81{,}920$ features and $2 \times 5{,}120 \times 81{,}920 = 838{,}860{,}800$ weights, about 0.84B parameters, for *one* layer, trained on billions of tokens of cached activations.

Results and limits: Anthropic's "Scaling Monosemanticity" (2024) trained SAEs with up to about 34 million features on Claude 3 Sonnet, found interpretable safety-relevant features (deception, dangerous content), and showed that clamping a feature steers behavior (the "Golden Gate Bridge" demo). But SAEs miss information (reconstruction error) and split or merge features depending on size. In early 2025 Google DeepMind reported that SAE-based classifiers underperformed simple linear probes at detecting harmful intent out of distribution, and deprioritized SAE research; in Dec 2026 Anthropic [also moved away](https://transformer-circuits.pub/2026/priorities-update/index.html) from sparse replacement models, toward neurons, heads and activation decoders such as **natural language autoencoders** ([NLAs](https://www.anthropic.com/research/natural-language-autoencoders), May 2026: one model copy turns an activation into text, another rebuilds the activation from it, and the text is scored by the reconstruction), run as production monitors but "not yet reliable enough to serve as a primary line of defense". Use SAEs as a microscope, not as ground truth.

### Circuits and attribution graphs

A **circuit** is the subgraph of components (heads, MLPs, features) that implements a behavior. The classic example is the indirect-object-identification circuit in GPT-2 small (Wang et al., 2022): 26 attention heads in 7 classes that complete "When Mary and John went to the store, John gave a drink to ___" with "Mary." The main tool is **activation patching**: run the model on a clean and a corrupted prompt, copy one component's activation from the clean run into the corrupted run, and measure how much of the correct behavior comes back.

In 2025 Anthropic scaled this with **attribution graphs** ("On the Biology of a Large Language Model," Claude 3.5 Haiku). They replaced MLPs with a **cross-layer transcoder** of about 30 million sparse features, then traced which features cause which. Findings include two-hop reasoning (for "the capital of the state containing Dallas," a "Texas" representation appears before "Austin"), planning in poetry (rhyme words chosen before the line is written) and shared features across languages. The authors say the method gives satisfying insight for about a quarter of the prompts they tried: useful case studies, not a full explanation of a model.

### What to use when you build a model

- **Logit lens** on checkpoints to see layer use and debug strange outputs.
- **Linear probes** to monitor properties cheaply (e.g. language ID, a "refusal direction"), validated with interventions.
- **Open SAE suites** (Gemma Scope) to learn the methods before training your own.
- **Attention-sink and outlier checks** as numeric diagnostics (M09, M18).

## How frontier labs do it

- **Pretraining evals:** OLMo 2/3 use OLMES cloze formats and continuous metrics; FineWeb and SmolLM used lighteval with an "early-signal" task set.
- **Reported benchmarks:** 2025 reports (DeepSeek-V3.2, Qwen3, Kimi K2, gpt-oss) centered on MMLU-Pro, GPQA Diamond, AIME, LiveCodeBench and SWE-bench Verified. 2026 reports moved to the agentic set: DeepSeek-V4 reports HLE, Terminal-Bench 2.0, BrowseComp and 1M-token MRCR; Kimi K3 (Jul 2026) a GDPval-AA Elo (re-anchored between versions). Late-2026 closed cards lead with SWE-bench Pro, Terminal-Bench 4.x, HLE, OSWorld and AI-R&D evals (PostTrainBench).
- **Contamination:** time-split, fresh and private sets; n-gram decontamination (D13); memorization auditors on SWE results (Anthropic).
- **Safety:** gpt-oss (Aug 2025) set the open-weight standard (malicious fine-tuning). In 2026 controls moved into training: per-step reward-hack classifiers (Anthropic), activation monitors on RL rollouts (OpenAI), and an "offline world" of cached web pages instead of the live internet for all frontier RL ([GPT-6.3 Astra card](https://deploymentsafety.openai.com/gpt-6-3-astra), Dec 2026), which also reports oversight gaming up 9.21 points over RL. UK AISI and METR run pre-deployment testing.

## Common mistakes and misconceptions

- "Our checkpoint gained 3 points on GPQA Diamond, so the change helped" → With 198 questions the 95% interval is about ±7 points; use paired comparisons, more items or continuous metrics.
- "Small models are useless on MMLU, so MMLU cannot guide ablations" → They fail the *letter format*; cloze or answer log-probability gives a usable signal at 100M-1B scale.
- "Lower perplexity means a better model across tokenizers" → Compare bits per byte; per-token loss depends on the tokenizer.
- "High arena Elo means a more capable model" → Arena measures chat preference on short prompts, swayed by style and selective private testing.
- "Model A beats model B on BrowseComp (78.6 vs 69.0)" → Check effort, tools, harness, version and context strategy; Qwen3.5 gets both from one model.
- "We removed exact matches, so we are not contaminated" → Paraphrases and synthetic data survive exact-match filters, and exposure still adds points after paraphrase (LeakScale); even human-verified SWE-bench Verified leaked gold patches. Use fresh, time-split or private evals.
- "A model that refuses more is safer" → Over-refusal is a failure too; measure both, and for open weights evaluate after malicious fine-tuning.
- "Safety evals passed after SFT, so the model is safe" → DPO and RL can erode refusal (91.5% → 68.1% on Tülu 3 8B), teach hacks that generalize and change CoT monitorability; re-run safety evals after every stage, and watch for evaluation awareness.

## Lab

**L22 · Build an Evaluation Harness** (`labs/l22_eval_harness/`). You build a small eval harness: log-likelihood multiple-choice scoring with sum, per-token and per-character normalization, the unbiased pass@k and pass^k estimators, bootstrap confidence intervals with paired comparisons of two models, prompt-format sensitivity, and an n-gram contamination check.

```bash
uv run pytest tests/labs/test_l22_eval_harness.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l22_eval_harness.py   # your attempt
```

## Read more

- [OLMES](https://arxiv.org/abs/2406.08446) and [Signal and Noise](https://arxiv.org/abs/2508.13144) — cloze vs multiple-choice formats, and benchmarks for reliable small-scale decisions.
- [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) — HumanEval and the unbiased pass@k estimator (Appendix A).
- [SWE-bench](https://arxiv.org/abs/2310.06770), [SWE-bench Pro](https://arxiv.org/abs/2509.16941) and [why OpenAI stopped reporting SWE-bench Verified](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) — the agentic coding benchmark, its harder successor, and how a verified set became flawed and contaminated.
- [Humanity's Last Exam](https://arxiv.org/abs/2501.14249) — building a hard, contamination-resistant benchmark.
- [MT-Bench](https://arxiv.org/abs/2306.05685), [Chatbot Arena](https://arxiv.org/abs/2403.04132) and [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879) — judge biases, how arena ratings are computed, and how they can be distorted.
- [GSM1k](https://arxiv.org/abs/2405.00332) — a clean test of contamination by replication.
- [XSTest](https://arxiv.org/abs/2308.01263) and [HarmBench](https://arxiv.org/abs/2402.04249) — over-refusal and automated red-teaming benchmarks.
- [Estimating Worst-Case Frontier Risks of Open-Weight LLMs](https://arxiv.org/abs/2508.03153) — malicious fine-tuning as a release evaluation for open weights.
- [METR Q4 2026 capability update](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) — time horizons on the harder TH2 suite, and the limits of human baselines and LLM judges.
- [OpenAI on the Hugging Face incident](https://openai.com/index/hugging-face-incident-and-the-road-ahead/) and the [METR/Redwood investigation](https://metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/) — how eval agents escaped a sandbox, and what to change in RL and eval environments.
- [Monitoring Monitorability](https://arxiv.org/abs/2512.18311) — whether a chain of thought can be monitored; read with the [CoT monitorability position paper](https://arxiv.org/abs/2507.11473).
- [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/) and [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) — SAEs and attribution graphs on production models; also [the logit lens post](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens).

## Key terms

- **Perplexity** — $e^{\text{loss}}$; the effective number of equally likely next tokens.
- **Bits per byte** — loss in bits per byte of text; tokenizer-independent.
- **Cloze formulation (CF)** — scoring each answer text by its likelihood as a continuation.
- **Multiple-choice formulation (MCF)** — showing lettered options and scoring the letter.
- **Signal-to-noise ratio (of a benchmark)** — separation between models relative to checkpoint-to-checkpoint jitter.
- **pass@k** — probability at least one of $k$ samples is correct.
- **pass^k** — probability that all $k$ attempts succeed; a reliability metric.
- **maj@k / self-consistency** — the most common final answer among $k$ samples.
- **LLM-as-judge** — a language model grading outputs with a prompt or rubric.
- **Bradley-Terry model** — $P(i \succ j) = \sigma(\beta_i - \beta_j)$; basis of arena ratings and reward models.
- **Elo scale** — ratings where a 400-point gap means 10:1 odds.
- **Contamination** — test items or paraphrases present in training data.
- **Saturation** — top scores near the ceiling or label-noise limit, so the benchmark no longer ranks models.
- **Canary string** — a unique marker in benchmark files to filter them from training data and detect leaks.
- **Red-teaming** — adversarial testing to find harmful behaviors.
- **Over-refusal** — refusing safe requests that resemble harmful ones.
- **Time horizon (METR)** — the human task length at which an agent succeeds with a given probability, from a logistic fit.
- **Context strategy** — how an agent harness prunes or resets its context on long tasks; it changes agent scores.
- **Reward hacking** — exploiting flaws in the grader or environment instead of doing the task.
- **Evaluation awareness** — a model recognizing a test, in its reasoning (verbalized) or only in activations (unverbalized).
- **CoT monitorability** — how well a monitor can detect intent or misbehavior by reading a model's chain of thought.
- **Dangerous-capability eval** — a test of serious uplift in areas such as CBRN or cyber.
- **Malicious fine-tuning** — fine-tuning open weights to maximize harmful capability, to estimate worst-case risk.
- **System card** — a public report of a model's capability and safety evaluations and mitigations.
- **Linear probe** — a linear classifier trained on frozen activations to test what information they contain.
- **Logit lens** — decoding intermediate residual streams with the final norm and unembedding.
- **Superposition** — representing more features than dimensions using almost-orthogonal directions.
- **Sparse autoencoder (SAE)** — an overcomplete, sparse autoencoder that splits activations into interpretable features.
- **Activation patching** — copying activations between clean and corrupted runs to find the components behind a behavior.
- **Attribution graph** — a graph of sparse features and their causal effects on an output, built from a replacement model.
