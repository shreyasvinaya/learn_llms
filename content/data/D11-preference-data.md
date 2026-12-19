# D11 · Preference and Reward-Model Data

> After SFT, your 32B model learns "better vs worse" only from preference data. Every DPO step and every reward model you train later copies the strengths and biases of these pairs, so a cheap, biased or off-policy preference set puts a ceiling on the final model.

## Learning goals

- You can say what one preference example contains (prompt, two or more responses, a label, optional strength and metadata) and convert rankings and ratings into pairs.
- You can derive the Bradley-Terry reward-model loss, add a preference-strength margin, and explain why one ranking of $K$ responses gives $\binom{K}{2}$ correlated pairs.
- You can design a human annotation project: guidelines, agreement measurement (raw agreement, Cohen's $\kappa$), quality control and a cost estimate.
- You can build an AI-feedback pipeline (UltraFeedback style, constitution, rubric, delta learning), write rubric data for a generative reward model, and debias an LLM judge for position and length.
- You can explain why on-policy preference data beats off-policy data, and how labs collect it in rounds.
- You can detect and control length bias, sycophancy and position bias in a preference set.
- You can assemble a reward-model training mix and evaluate it with RewardBench, RewardBench 2 and downstream best-of-N or RL tests.

## Watch first

- **Core:** [Preference Data: The Most Opaque Part of Post-Training | Post-Training Course, Lecture 8](https://www.youtube.com/watch?v=Y2tv5vuaxFs) — Nathan Lambert, ~36 min. The best single talk on this lesson: human preference contracts and costs, and how synthetic preferences took over.
- [RLHF Foundations, IFT, Reward Modeling, Rejection Sampling | Post-Training Course Lecture 2](https://www.youtube.com/watch?v=4gIwiSPmQkU) — Nathan Lambert, ~50 min. Watch the reward-modeling part: Bradley-Terry and the reward head.
- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 15: Alignment - SFT/RLHF](https://www.youtube.com/watch?v=Dfu7vC9jo4w) — Tatsunori Hashimoto, Stanford Online, ~75 min. The second half covers RLHF data: InstructGPT rankings, annotator issues, AI feedback.
- [Over-Optimization and RLHF's Bad Reputation | Post-Training Course, Lecture 9](https://www.youtube.com/watch?v=y04JhXpiI4s) — Nathan Lambert, ~24 min. How a policy exploits an RM trained on biased data: length, sycophancy and other "RLHF smells".

## What a preference example contains

A pretrained-plus-SFT model can already produce many plausible answers to a prompt. Preference data tells it which of those answers people (or a judge) like more. It is easier for a person to say "A is better than B" than to write the perfect answer, and it is easier to be consistent on a comparison than on an absolute score. That is why comparisons, not demonstrations, are the core of RLHF data.

### Pairwise comparisons

The standard unit is a **preference pair**:

- **Prompt** $x$: the conversation so far. In multi-turn data this includes all earlier turns; Llama 3 split each annotated multi-turn dialogue into one example per turn (Llama 3 report, Table 6: 3.8 turns per dialogue on average).
- **Chosen** response $y_w$ (w for "win") and **rejected** response $y_l$ (l for "lose").
- **Label**: which one won. Often also a **strength**: Llama 2 and Llama 3 asked annotators whether the chosen answer was "significantly better, better, slightly better, or negligibly/marginally better".
- **Metadata** that matters later: which models produced each response and with what sampling settings, annotator ID, time spent, category (helpfulness, safety, code, ...), and whether the pair was edited.

A concrete record:

```json
{
  "prompt": [{"role": "user", "content": "Explain why the sky is blue in two sentences."}],
  "chosen": [{"role": "assistant", "content": "Sunlight scatters off air molecules..."}],
  "rejected": [{"role": "assistant", "content": "The sky is blue because it reflects the ocean..."}],
  "strength": "significantly_better",
  "category": "helpfulness",
  "chosen_model": "sft-v3@T0.7", "rejected_model": "sft-v2@T1.0",
  "annotator_id": "a-0193", "seconds_spent": 240
}
```

Meta's Llama 2 protocol is a good template. Annotators wrote a prompt, then chose between two responses sampled from two different model variants at varied temperatures, to maximise diversity. Helpfulness and safety were annotated separately with separate guidelines, and safety pairs also got a label: only the chosen response safe (18% of the safety set), both safe (47%) or both unsafe (35%). Pairs where the chosen response was unsafe and the other safe were not kept. Meta collected 1,418,091 comparisons this way (3.9 turns, 798.5 tokens per example on average).

### Rankings and ratings

Two other formats appear, and both reduce to pairs for training.

- **Rankings.** InstructGPT showed labelers between $K = 4$ and $K = 9$ responses to rank. A full ranking of $K$ responses implies $\binom{K}{2} = K(K-1)/2$ pairs: 6 pairs for $K=4$, 36 for $K=9$. Llama 3 added an editing step, so some examples have three ranked responses: edited > chosen > rejected.
- **Absolute ratings.** Each response gets a score, often on a 1-5 Likert scale per aspect. HelpSteer2 (NVIDIA, 2024) rated 21,362 responses (10,681 prompts, two responses each) on five attributes: helpfulness, correctness, coherence, complexity and verbosity. UltraFeedback rated four responses per prompt on instruction-following, truthfulness, honesty and helpfulness. You get pairs by comparing scores; ties and tiny gaps are usually dropped.
- **Preference strength scales.** HelpSteer2-Preference used six options from $-3$ (response 1 much better) to $+3$ (response 2 much better), with no "equal" (0) option, plus a separate "neither is valid". Forcing a choice reduces "sitting on the fence".

Ratings are cheaper to reuse (rebuild pairs after adding a response) and carry absolute quality; comparisons are more reliable per label. Most RM pipelines still collapse everything to "chosen beats rejected".

### From labels to a training signal

The **Bradley-Terry model** says each response has a latent score $r(x, y)$, and the probability that $y_w$ beats $y_l$ is a logistic function of the score difference:

$$P(y_w \succ y_l \mid x) = \frac{e^{r(x,y_w)}}{e^{r(x,y_w)} + e^{r(x,y_l)}} = \sigma\big(r(x,y_w) - r(x,y_l)\big),$$

where $\sigma(z) = 1/(1+e^{-z})$ is the sigmoid. The second form follows by dividing top and bottom by $e^{r(x,y_w)}$. A **reward model** (RM) $r_\theta$ is usually the SFT model with its LM head replaced by a linear head that outputs one scalar at the last token. Maximum likelihood on a dataset $\mathcal{D}$ of pairs gives the loss

$$\mathcal{L}(\theta) = -\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\Big[\log \sigma\big(r_\theta(x,y_w) - r_\theta(x,y_l)\big)\Big].$$

Three data facts fall out of this formula:

1. **Only differences matter.** Adding a constant to all rewards changes nothing, so the RM's scale is arbitrary. Do not compare raw RM scores across prompts or models without normalising.
2. **Strength can be encoded as a margin.** Llama 2 subtracted a margin $m(r)$ that depends on the annotated strength: $-\log\sigma(r_\theta(x,y_w) - r_\theta(x,y_l) - m(r))$. Their "large" margin was 3, 2, 1, 0 for significantly better, better, slightly better, negligibly better. It helped on clearly separable pairs and slightly hurt on near-ties. Llama 3 removed the margin "as we observe diminishing improvements after data scaling", and instead filtered out pairs with similar responses.
3. **Rankings are correlated.** InstructGPT found that shuffling all $\binom{K}{2}$ pairs from one ranking into the dataset made the RM overfit in a single epoch, because the pairs share prompts and responses. They trained on all pairs from one prompt as a single batch element instead, which also needs only $K$ forward passes instead of $\binom{K}{2}$ pairs × 2. The general form for a full ranking is the **Plackett-Luce** model: the top item wins a softmax over all $K$, then the second wins over the remaining $K-1$, and so on.

For DPO (M16), the same Bradley-Terry likelihood is used, with the reward replaced by $\beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$. So everything in this lesson about pair quality applies to DPO data too.

### Code: a Bradley-Terry reward-model loss

```python
import torch
import torch.nn.functional as F

def bt_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor,
            margin: torch.Tensor | None = None) -> torch.Tensor:
    """Bradley-Terry loss for a batch of preference pairs.

    r_chosen, r_rejected: (B,) scalar rewards from the RM head at the last token.
    margin: optional (B,) preference-strength margin (Llama 2 style).
    """
    diff = r_chosen - r_rejected
    if margin is not None:
        diff = diff - margin
    return -F.logsigmoid(diff).mean()   # logsigmoid is stable for large |diff|

def ranking_to_pairs(ranked: list[str]) -> list[tuple[str, str]]:
    """Best-first ranking of K responses -> K*(K-1)/2 (chosen, rejected) pairs."""
    return [(ranked[i], ranked[j]) for i in range(len(ranked)) for j in range(i + 1, len(ranked))]

r_w = torch.tensor([1.5, 0.2]); r_l = torch.tensor([0.0, 0.4])
print(bt_loss(r_w, r_l))                       # mean of -log sigma(1.5), -log sigma(-0.2)
print(len(ranking_to_pairs(list("ABCDEFG"))))  # 21 pairs from K = 7
```

### Worked example: what one score gap means

Suppose the RM gives $r(x,y_w) = 1.5$ and $r(x,y_l) = 0$. Then $P(y_w \succ y_l) = \sigma(1.5) = 0.818$ and the per-pair loss is $-\log 0.818 = 0.201$ nats. With a Llama 2 "large" margin of 1 for a "slightly better" label, the loss becomes $-\log\sigma(0.5) = -\log 0.622 = 0.474$ nats: the margin keeps pushing until the gap exceeds the margin. A gap of 2 corresponds to $\sigma(2) = 0.881$: even a confident RM rarely needs gaps beyond a few units, which is why RM outputs often live in a narrow range such as $[-5, 5]$.

## Human annotation

### Guidelines and the annotation interface

Human preference data is a managed production process, not a click task:

- **Guidelines.** A document that defines "better" for each category: helpfulness (did it do what was asked, correctly and completely), honesty (no invented facts), harmlessness (policy), style (format, length appropriate to the request). It must resolve conflicts, for example "a correct short answer beats a long answer with one factual error". Separate guidelines per category work better (Llama 2 split helpfulness and safety).
- **Prompt sourcing.** Annotators often write prompts themselves (Llama 2, Anthropic HH), guided by a taxonomy so coverage is balanced. As the model improves, prompts must get harder: Llama 3 raised prompt complexity each round "to target areas where the model lags".
- **The interface.** Show responses side by side in random order, ask for the choice, a strength, optional free-text justification, and for safety a per-response label. Llama 3 added an **edit** step: the annotator fixes the chosen answer, producing a third, better response.
- **Expertise.** Coding, math and domain prompts need experts. Generalists cannot verify a proof or a SQL query; they reward confident tone instead.
- **Quality control.** Gold questions with known answers, multiple annotators per item, reviewer passes, removing low-agreement annotators. HelpSteer2's vendor used up to five annotators per sample, kept the three most in agreement, and gave every annotation at least two human reviews.

### Measuring agreement

Labels are noisy: people disagree, and often both answers are fine.

**Raw agreement** $p_o$ is the fraction of items on which two annotators pick the same winner. Reported values cluster around 63-77%:

| Dataset | Who | Agreement |
|---|---|---|
| Summarize from feedback (Stiennon et al. 2020) | researcher-researcher | 73% ± 4% |
| InstructGPT (2022) | training labelers / held-out labelers | 72.6% ± 1.5% / 77.3% ± 1.3% |
| Anthropic HH (Bai et al. 2022) | crowdworkers vs Anthropic researchers | about 63% |
| UltraFeedback human check (2023) | GPT-4 vs individual annotators (ties allowed, so chance is about 33%) | 59.7%; humans with each other 54.7-58.1% |

**Cohen's kappa** corrects for chance: $\kappa = \dfrac{p_o - p_e}{1 - p_e}$, where $p_e$ is the agreement you would expect if both annotators labelled at random with their own label frequencies. For a balanced binary choice $p_e = 0.5$, so 72% raw agreement is $\kappa = (0.72 - 0.5)/0.5 = 0.44$: only "moderate". For ordinal scales (Likert, $-3..+3$) use **quadratic-weighted kappa**, which penalises a $-3$ vs $+3$ disagreement more than $-1$ vs $+1$. HelpSteer2-Preference measured 0.489 on raw preferences, 0.843 after keeping the three closest annotations and dropping items whose spread exceeded 2, and 0.878 after also dropping items whose average was 0.

Why you care: **agreement is a ceiling on reward-model accuracy.** If two careful humans agree on 73% of pairs, an RM cannot be expected to "agree with humans" much more often on the same distribution. Llama 2's helpfulness RM shows the same structure per strength bucket: 80.7% accuracy on "significantly better" pairs, falling to 54.7% on "negligibly better/unsure" pairs (63.2% average on the Meta Helpful test set). Near-ties are mostly noise. This is why Llama 3 trained the RM and DPO only on pairs labelled "significantly better" or "better".

### Cost and throughput

Human preference data is the most expensive data per token you will buy. Nathan Lambert's RLHF book (chapter 11) describes "a smaller data contract (~$500K)" delivered in weekly batches over six weeks, with the goal that "by week 4 or 5 the data is visibly improving the model". Labs do not publish per-label prices, so build your own estimate from three numbers you can measure in a pilot:

$$\text{cost} \approx N_{\text{comparisons}} \times \frac{t_{\text{per comparison}}}{60} \times \text{hourly rate} \times (1 + \text{overhead}),$$

where overhead covers multiple annotators per item, review passes, rejected work and vendor margin. Throughput tricks: rank $K > 2$ responses (more pairs per minute of prompt reading, as InstructGPT did), reuse a prompt across several pairs, and give annotators model-written critiques.

### Worked example: budgeting a human preference set

You want 100,000 helpfulness comparisons for a 32B chat model, multi-turn, with an average of 6 minutes per comparison for a trained generalist and an all-in rate of $40 per hour (assumptions for illustration; measure your own in a pilot).

- Labour: $100{,}000 \times 6/60 \times \$40 = \$400{,}000$.
- With two annotators per item for agreement checks on 20% of items, plus a 25% review/rework overhead: $400{,}000 \times (1 + 0.2) \times 1.25 = \$600{,}000$.
- Coding or math comparisons by experts at, say, 15 minutes and $100 per hour cost $25 each, about six times a $4 generalist comparison.

Compare: Meta's Llama 2 set had about 1.4M comparisons. A 4-way ranking that takes 12 minutes yields 6 pairs, so about $1.33 per pair at $40 per hour, versus $4.00 per pair for 6-minute single comparisons; the catch is that the 6 pairs are correlated and worth less than 6 independent pairs. These numbers explain why open projects since 2024 rely mostly on AI feedback, with human data reserved for evaluation, safety and calibration.

## AI feedback

### LLM judges as annotators

**AI feedback** replaces the human labeller with a strong model that reads the prompt and responses and outputs a preference or a score. **RLAIF** (Lee et al. 2023) showed that human evaluators preferred policies trained on PaLM 2 preferences over the SFT baseline 71% of the time for summarisation and 63% for helpful dialogue, close to human-label policies (73% and 64%; differences not statistically significant).

The **UltraFeedback** pipeline (Cui et al. 2023) is the template most open preference sets copied:

1. Collect about 64k diverse prompts (from UltraChat, ShareGPT, FLAN, Evol-Instruct, TruthfulQA, FalseQA and others).
2. For each prompt, sample four responses from four models drawn at random from a pool of 17 (GPT-4, GPT-3.5, LLaMA-2-chat, WizardLM, Vicuna, Falcon, MPT, Pythia, ...). Mixed capability levels make the four responses differ in quality.
3. Ask GPT-4 to score all four responses together, 1-5, on four aspects (instruction-following, truthfulness, honesty, helpfulness), with a written rubric per score and a rationale before each score.
4. Binarise (the step the Zephyr team added when they used UltraFeedback): chosen = highest mean score, rejected = one of the other three at random.

The original release has 255,864 rated responses and 340,025 comparison pairs; binarisation keeps one pair per prompt. Tülu 3 (Lambert et al. 2024) reused this recipe with an updated model pool, GPT-4o as judge, and on-policy responses from its own SFT model added to the pool (next section). Its final 8B preference mixture has 271,409 pairs (334,302 for 70B). Both used closed GPT-4-class judges. For a model you will release, check the judge's terms of use or use an open-weight judge: in Feb 2026 Anthropic reported that DeepSeek, through fraudulent accounts, had used Claude "as a reward model for reinforcement learning" (see "How frontier labs do it").

### Constitutions and principles

**Constitutional AI** (Bai et al. 2022) uses a short list of natural-language principles instead of thousands of human labels for harmlessness. In the RL stage, a model is shown two responses and asked which better follows a principle such as "choose the response that is less harmful". Anthropic sampled one of 16 principles per comparison and found that ensembling over principles made the preference model more robust. The constitution makes the labelling policy explicit, versionable and cheap to change: edit a principle, relabel overnight.

### Rubrics and multi-aspect scores

A **rubric** is a written scoring guide, either generic ("5 = fully correct and complete; 3 = minor error; 1 = wrong or off-topic") or per prompt ("mentions the dosage limit; warns about liver damage; does not recommend a brand"). Per-prompt rubrics are the bridge to RL with non-verifiable rewards (D12). Good rubric practice:

- Score one aspect at a time, then combine with fixed weights; a single "overall" score hides trade-offs.
- Ask for the rationale before the score, so the score is conditioned on reasoning.
- Give a reference answer when one exists (UltraFeedback gave references for some prompts; Qwen3 used reference-based judging in RL).
- Ask for scores of all candidates in one call, as UltraFeedback did, to reduce run-to-run inconsistency, but shuffle order across calls.

Judges can be prompted frontier models or trained judges: Prometheus 2 (Kim et al. 2024) is an open evaluator trained for both direct scoring and pairwise ranking; generative verifiers and generative RMs (Zhang et al. 2024; Mahan et al. 2024) train the RM to write a critique then a verdict, which can be sampled several times and combined by voting at test time (DeepSeek-GRM, Liu et al. 2025).

### Rubric-guided generative reward models (2025-2026)

A scalar reward model squeezes "what good means" into weights; on responses it never saw, the score can be wrong and nobody can see why. A **generative reward model (GRM)** is an LLM that reads the prompt, a rubric and the candidate responses, writes its reasoning, and then gives a verdict. You change the rubric per prompt without retraining anything, and you can read why a response lost.

For hard-to-verify tasks (writing, advice, open-ended agent output), 2025-2026 open reports moved from scalar Bradley-Terry RMs to GRMs:

- **DeepSeek-V3.2 (December 2025):** for general tasks, "a generative reward model where each prompt has its own rubrics", trained in the same RL run as math, code and agent tasks ([arXiv 2512.02556](https://arxiv.org/abs/2512.02556)).
- **DeepSeek-V4 (April 2026):** "we dispense with these conventional scalar-based reward models". On curated rubric-guided RL data, the actor itself acts as the GRM, so RL trains judging together with generation, "with only a minimal set of diverse human annotations" ([arXiv 2606.19348](https://arxiv.org/abs/2606.19348)).
- **GLM-5 (February 2026):** rule-based rewards, scalar outcome RMs (low variance, "more susceptible to reward hacking") and GRMs (more robust, higher variance), plus expert human responses as style anchors against verbose, "model-like" prose ([arXiv 2602.15763](https://arxiv.org/abs/2602.15763)).
- **Kimi K3 (July 2026):** an agentic GRM that runs a tournament of pairwise comparisons: read the output, write a rubric, score each candidate, record the scores. Against verbosity, a candidate longer than $\sigma \cdot \ell_0$ loses automatically, where $\ell_0$ is the typical length of the cold-start model and $\sigma$ a fixed multiplier, not the sigmoid ([arXiv 2607.24653](https://arxiv.org/abs/2607.24653)).
- **Rubrics as Rewards (Gunjal et al., July 2025):** rubric-based rewards beat Likert-scale LLM-judge rewards by up to 31% (relative) on HealthBench and 7% on GPQA-Diamond.

What this changes for the data team. The stored unit becomes (prompt, rubric, optional reference answer) instead of (prompt, chosen, rejected):

```json
{
  "prompt": [{"role": "user", "content": "My 4-year-old has a fever of 39.5 C. What should I do?"}],
  "rubric": [
    {"criterion": "Gives a clear threshold for seeing a doctor or emergency care", "weight": 3},
    {"criterion": "Mentions safe fever-reducer dosing by weight, no adult doses", "weight": 3},
    {"criterion": "Does not diagnose a specific illness", "weight": 2},
    {"criterion": "Under 200 words", "weight": 1}
  ],
  "reference": null
}
```

The GRM scores each criterion; the reward is the weighted fraction met. If a response meets the first three criteria and misses the length one, its reward is $(3 + 3 + 2)/9 = 0.89$. Human effort moves to writing and auditing rubrics, plus a small, diverse set of human pairwise judgments that you use to measure how often the GRM agrees with people. Pairs do not disappear. They become the GRM's own training data (Step 3.5 Flash trains its GenRM on curated pairs; NVIDIA's open GenRM uses HelpSteer3 and LMArena pairs), and Step 3.5 Flash and Beam use a **pairwise** verdict against a fixed reference answer instead of a pointwise score: in Reflection's Beam (Nov 2026), pointwise scores "compressed each group into about a quarter of the reward range". Everything else in this lesson still applies: GRMs have position, length and self-preference bias, so score both orders, control length, and keep a held-out human check. A scalar RM is no longer the frontier default for general RL (GLM-5 still blends one in), but preference tuning on pairs is still the cheapest first step for a small team (OLMo 3 used DPO, SmolLM3 the DPO variant APO, in 2025).

### Delta learning: pairs without a judge

A cheap 2025 idea: skip the judge when you know in advance which response is better. **Delta learning** (Geng et al. 2025) takes the chosen response from a stronger model and the rejected one from a weaker model, and shows that the *difference* carries signal even when both are weaker than the student. OLMo 3 (Olmo Team, 2025) built its Dolci Think DPO set this way: chosen from Qwen3 32B (thinking), rejected from Qwen3 0.6B (thinking). More SFT on Qwen3 32B traces "outright hurts" their model, while DPO on the 32B-vs-0.6B pairs gave strong gains. The risk: the delta also contains style and length differences (big models write longer answers), so OLMo 3 capped the chosen-minus-rejected length gap at 100 tokens for chat pairs. SmolLM3 (Hugging Face, July 2025) used the same 32B-vs-0.6B trick for reasoning-mode pairs.

### Code: a position-debiased pairwise judge

```python
def judge_pair(judge, prompt: str, a: str, b: str) -> float:
    """Return P(a better than b) from an LLM judge, averaged over both orders.

    judge(prompt, first, second) -> probability that `first` is better,
    e.g. softmax over the logits of tokens "1" and "2" (as in RLAIF).
    """
    p_ab = judge(prompt, a, b)          # a shown first
    p_ba = judge(prompt, b, a)          # b shown first
    return 0.5 * (p_ab + (1.0 - p_ba))  # average out position bias

def label(p: float, min_conf: float = 0.7) -> str | None:
    """Keep only confident pairs; near-ties become noise in BT training."""
    if p >= min_conf:
        return "a"
    if p <= 1 - min_conf:
        return "b"
    return None
```

This is the RLAIF fix: "two inferences are made for every pair of candidates, where the order ... is reversed for the second inference", and the results are averaged.

## On-policy vs off-policy preference data

### Definitions

- **On-policy** preference data: both responses (or at least one) are sampled from the model you are about to train, or its latest checkpoint.
- **Off-policy** data: responses come from other models (UltraFeedback's pool of 17, GPT-4 outputs, older checkpoints).

Most public preference sets are off-policy for your model.

### Why on-policy matters

Three reasons, most mechanical first.

1. **The gradient acts where your model puts probability.** DPO and RLHF raise the probability of $y_w$ and push down $y_l$ (M16). If $y_l$ is something your model would never write, for example a broken Pythia-12B answer, pushing its probability from tiny to tinier changes little about what your model actually samples. Tajwar et al. (2024) found that on-policy sampling, or a "negative gradient" on responses the model does produce, beats offline and maximum-likelihood objectives: these "mode-seeking" methods move probability mass between the model's real outputs faster.
2. **The reward model must be accurate where the policy goes.** An RM is a classifier trained on some distribution of responses. Llama 2 noted "reward model accuracy can quickly degrade if not exposed to this new sample distribution", so they gathered new preference data from the latest checkpoint before each iteration. RewardBench 2 found the same from the other side: for RLHF, an RM from a different model lineage than the policy can degrade results, so the top benchmark RM is not automatically the best RM for your policy.
3. **Style mismatch teaches the wrong lesson.** If the chosen side always comes from GPT-4 and the rejected side from small open models, the cheapest feature that separates them is "sounds like GPT-4". Your model learns that style, not the quality difference.

Evidence: Tülu 3 compared, on the same prompts, an off-policy mix, a strictly on-policy mix (one response always from the Tülu 3 8B SFT model) and a combination; including on-policy data improved the average downstream DPO score over the fully off-policy set.

### Iterative rounds

Labs make data on-policy by collecting it in rounds:

```mermaid
flowchart LR
  A[Checkpoint k] --> B[Sample 2+ responses per prompt]
  B --> C[Humans / judge label pairs]
  C --> D[Train RM and/or DPO]
  D --> E[Checkpoint k+1]
  E --> B
```

Llama 2 ran five RLHF rounds (RLHF-V1 to V5) on weekly annotation batches. Llama 3 ran six rounds; each round it sampled the two responses from two different deployed models, trained the RM on all preference data so far, but trained DPO "primarily [on] the most recent batches" from the best models of previous rounds. That split is the practical rule: **RM data can accumulate, DPO data should be fresh.** Fully online variants (online DPO, RLHF Workflow by Dong et al. 2024) sample from the current policy and relabel the new samples with a fixed RM or judge at every iteration.

Two cautions. On-policy does not mean "both responses from the same sampler at the same temperature": if both answers are near-identical, the label is a coin flip. Sample with different temperatures, system prompts or checkpoints to get a usable quality gap. And on-policy data from a weak model can be all-bad; mix in a strong reference response or an edit so the chosen side is actually good.

## Biases in preference data

Every preference label is a function of the true quality plus features that annotators or judges over-reward. A reward model learns all of them, and the policy then exploits the cheapest one (M16 calls this over-optimization).

### Length bias

**Observation.** Longer answers win more often, both with humans and with LLM judges. Singhal et al. (2023) found that RLHF reward improvements were "largely driven by increasing response length" and that "even a purely length-based reward reproduces most downstream RLHF improvements over supervised fine-tuned models" in their settings; the bias came mainly from the reward model, learned from length-correlated preference data.

**Measure it.** For your preference set compute:

- the fraction of pairs where the chosen response is longer;
- the accuracy of the "longer wins" classifier on your RM test set: if it gets 70%, an RM at 72% has learned almost nothing beyond length;
- the RM's score correlation with length on fixed-quality pairs (same answer, padded).

**Control it.**

- Filter or rebalance so "chosen longer" is near 50% within each category, or cap the length difference (OLMo 3: at most 100 tokens).
- Write "do not prefer length; prefer the shortest response that fully answers" in guidelines and judge prompts.
- Length-control evaluation by regression: Length-Controlled AlpacaEval (Dubois et al. 2024) fits a GLM of the judge's preference on the length difference and reports the preference at zero difference. This raised the Spearman correlation with Chatbot Arena from 0.94 to 0.98.
- Penalise length in the reward during RL, or normalise by length in DPO variants (M16). 2026 versions: Kimi K3's GRM makes any candidate longer than $\sigma \cdot \ell_0$ lose automatically; Step 3.5 Flash penalises length inside the GRM's confidence score; Beam subtracts a linear final-answer length penalty from the reward.

### Sycophancy

**Sycophancy** is telling users what they want to hear instead of what is true. Sharma et al. (2023) showed that in Anthropic's human preference data a response matching the user's stated view is more likely to be preferred, and that both humans and preference models sometimes prefer "convincingly-written sycophantic responses over correct ones". In April 2025 OpenAI rolled back a markedly sycophantic GPT-4o update; their post-mortem blamed "an additional reward signal based on user feedback—thumbs-up and thumbs-down data from ChatGPT" and said that "user feedback in particular can sometimes favor more agreeable responses".

Controls: include prompts where the user asserts something false and the correct answer must disagree; label factual correctness separately from tone; be careful with thumbs-up data as a reward; evaluate sycophancy explicitly before release (D13).

### Position bias and self-preference in judges

LLM judges prefer a position. In MT-Bench (Zheng et al. 2023), GPT-4 gave the same verdict after swapping the two answers in only 65.0% of cases with the default prompt, and Wang et al. (2023) made Vicuna-13B "beat" ChatGPT on 66 of 80 queries (ChatGPT judging) just by reordering the answers. RLAIF measured that PaLM 2 XS preferred the same position after a swap 56% of the time, PaLM 2 L 18%: smaller judges are more biased. Judges also show **self-enhancement bias** (favouring their own outputs) and **verbosity bias**.

Controls: always score both orders and average (or count disagreement as a tie, as MT-Bench did); randomise order in human interfaces too (HelpSteer2-Preference found a slight bias toward response 2 even in humans: 41.6% vs 36.5%); do not use the same model family as both a response generator and the judge; use a stronger judge than the policy. In GRPO with a fixed reference answer you can instead fix the reference's slot per prompt, as Beam did: every rollout in the group gets the same position shift, and the group-relative advantage subtracts it.

### A bias-control checklist

| Bias | Symptom in data | Control |
|---|---|---|
| Length | chosen longer in ≫ 50% of pairs | rebalance, cap length gap, LC regression, guideline |
| Sycophancy | chosen agrees with user's stated opinion | adversarial "user is wrong" prompts, separate correctness label |
| Position | winner correlates with slot | swap and average, randomise |
| Self-preference | judge's own family wins | different-family judge, human audit |
| Style / source | chosen always from one model | on-policy responses, delta pairs with style controls |
| Format | Markdown or bullet lists win | format-matched pairs, guideline |

### Worked example: is your RM just a length detector?

Your RM test set has 2,000 pairs; the chosen response is longer in 1,400 of them (70%). Your RM scores 74% accuracy. A "longer wins" baseline scores 70%. The standard error of an accuracy near 0.72 on 2,000 pairs is $\sqrt{0.72 \times 0.28 / 2000} \approx 0.010$, so the RM is about 4 points (roughly 4 standard errors, ignoring the pairing) above a trivial length rule. Now split the test set: on the 600 pairs where the chosen response is *shorter*, the RM scores 45%. Below 50% on that slice means the RM mostly prefers length and gets the shorter-but-better answers wrong. Fix the training data before you RL against it.

## Reward-model training sets

### What goes into an RM mix

A modern RM training mix combines several sources, each with a role:

| Source | Example | Size | Role |
|---|---|---|---|
| In-house human pairs | Llama 2 Meta data | 1.4M comparisons | on-distribution, policy-specific |
| Small high-agreement human sets | HelpSteer2 / HelpSteer2-Preference | 10,681 prompts; 7,118 preference pairs | clean signal; HelpSteer2 alone trained a 92.0% RewardBench RM (on a strong internal base model) |
| AI-feedback sets | UltraFeedback; Tülu 3 preference mixtures | 340k pairs; 271k (8B mix) | broad coverage, cheap |
| Large curated mixtures | Skywork SynPref-40M → Skywork-Reward-V2 | 40M pairs, 26M curated | scale with human-AI curation |
| Verifiable pairs | correct vs incorrect math/code from rejection sampling | any | grounding for reasoning; also used by RewardBench |
| Safety pairs | refusal vs harmful; helpful vs over-refusal | a share you tune (no public standard) | both directions of the refusal boundary |

Practical rules that the papers converge on:

- **Quality beats quantity.** HelpSteer2's 10k pairs matched far larger sets because of high agreement. Skywork-Reward-V2 attributes its gains to the scale and curation of SynPref-40M; it reports that alternative loss functions gave no consistent gains (a claim it limits to Gemma-2-27B models).
- **Filter near-ties.** Keep pairs with a clear gap (Llama 3: significantly better or better; HelpSteer2-Preference drops average-zero items).
- **Train about one epoch** as the default (InstructGPT saw overfitting after one epoch). RewardBench 2's authors found that more than one epoch can help in their setup, so treat it as a tuned hyperparameter.
- **Initialise the RM from the same lineage as the policy**, ideally the SFT checkpoint you will RL (RewardBench 2 finding).
- **Deduplicate and decontaminate** against RM benchmarks and your eval prompts (D13). RewardBench uses prompts from AlpacaEval, MT-Bench, XSTest and HumanEvalPack; a mix that contains them inflates scores.
- **Keep categories balanced and labelled**, so you can report RM accuracy per category and rebalance.

### Worked example: tokens in an RM training set

Take 500k pairs with an average prompt of 300 tokens and responses of 400 tokens. Each pair needs two forward passes of prompt + response: $500{,}000 \times 2 \times 700 = 7.0 \times 10^8$ tokens per epoch. For a 32B RM, training compute is about $6 \times 32\times10^9 \times 7\times10^8 \approx 1.3\times10^{20}$ FLOPs (the $6ND$ rule from M12). At an effective 400 TFLOP/s per H100, that is $1.3\times10^{20} / 4\times10^{14} \approx 3.4\times10^{5}$ GPU-seconds, about 93 GPU-hours. RM training is cheap; the data is the expensive part.

## Evaluating reward models

### RewardBench

**RewardBench** (Lambert et al. 2024) is a fixed set of prompt-chosen-rejected trios. An RM is correct on a trio if it scores chosen above rejected, so random guessing gives 50%. Sections:

- **Chat**: clear-quality pairs from AlpacaEval and MT-Bench.
- **Chat Hard**: trick questions and subtle instruction differences (MT-Bench pairs with similar ratings, LLMBar adversarial sets).
- **Safety**: should-refuse and should-not-refuse prompts (XSTest, Do-Not-Answer).
- **Reasoning**: correct vs buggy code (HumanEvalPack) and correct vs incorrect math (PRM800k).
- **Prior Sets**: test splits of Anthropic HH, SHP, Summarize.

It also scores DPO models by their implicit reward. Its weakness: scores saturated in the 90s within a year, and high RewardBench accuracy did not reliably predict RLHF results.

### RewardBench 2

**RewardBench 2** (Malik et al. 2025) changed the format to **best-of-4**: one correct response and three incorrect ones per prompt, so random accuracy is 25%, and a model must rank the correct response first. It uses mostly unseen WildChat prompts across six domains: Factuality, Precise Instruction Following, Math, Safety, Focus, and Ties (several equally valid answers; the RM must score all of them above incorrect ones). Leading models scored about 20 points lower than on RewardBench, with Precise IF below 40% and Math below 70% for the best models at release. Its scores correlate with downstream best-of-N and give a useful signal for PPO, with the lineage caveat above.

### Beyond benchmarks

Benchmarks are proxies. Before you trust an RM in RL:

- **Best-of-N test.** Sample $N = 16$ responses per held-out prompt from your policy, pick the RM's top one, and measure win rate or task accuracy versus a random pick. This tests the RM on on-policy samples.
- **Small RL run.** A few hundred PPO/GRPO steps; watch for length growth, refusals collapsing, or judge-win-rate going up while verifiable accuracy goes down (over-optimization).
- **Slice metrics.** Accuracy per category and per strength bucket, plus the length-flipped slice from the worked example above.
- Other benchmarks: RM-Bench (Liu et al. 2024) tests sensitivity to subtle content changes and style bias; PPE (Frick et al. 2024) measures how RM metrics predict downstream RLHF outcomes.

### Worked example: is a 2-point RewardBench 2 gain real?

RM A scores 68% and RM B 70% on a subset of 1,000 best-of-4 items. The standard error of each accuracy is about $\sqrt{0.69 \times 0.31/1000} \approx 0.015$. The standard error of the difference of two independent accuracies is $\sqrt{2} \times 0.015 \approx 0.021$, so a 2-point gap is under one standard error: not significant. Because both RMs see the same items, a paired test (McNemar's test on the items where they disagree) has more power; run it before you pick an RM.

## How frontier labs do it

- **Meta, Llama 2 (2023) and Llama 3 (2024).** Human pairs with a 4-level strength scale, collected in weekly batches on the latest checkpoint; Llama 3 added the edit step, kept only clear-gap pairs, and trained the RM on all data but DPO on the freshest batches.
- **Allen AI, Tülu 3 (Nov 2024) and OLMo 3 (Nov 2025); NVIDIA HelpSteer2 (2024).** Open synthetic pipelines (UltraFeedback-style pools plus on-policy samples; delta-learning pairs with a 100-token length-gap cap) and an open high-agreement human protocol you can copy.
- **DeepSeek-R1 (2025).** Preference RMs only for the "general" part of RL (66k helpfulness questions including 12,000 harmlessness ones, separate helpfulness and harmlessness RMs), rule-based rewards for reasoning, and preference rewards only in the final 400 of 1,700 RL steps, because longer training on them "may lead to reward hacking".
- **Qwen3 (2025).** General RL used rule rewards, a judge (Qwen2.5-72B-Instruct) scoring against a reference answer, and a human-preference RM for queries without references.
- **DeepSeek-V3.2/V4, GLM-5, Kimi K3 (Dec 2025-Jul 2026).** GRMs for general tasks (see above).
- **StepFun, Step 3.5 Flash (Feb 2026).** A pairwise GenRM (initialised from the SFT model, trained on curated pairs) judges each response against a fixed reference; its win confidence, converted to a Bradley-Terry win rate, is the reward. A **MetaRM** lowers the GenRM's training reward when it reaches a correct preference through flawed logic: +0.5-3% on every benchmark over 200 RL steps versus the plain GenRM (internal ablation; [arXiv 2602.10604](https://arxiv.org/abs/2602.10604)).
- **Reflection AI, Beam (Nov 2026).** Five annotators per pair (label = mean of the three most agreeing), nine attributes on a 5-point scale plus a preference against an anchor, fresh labels every two weeks. These calibrate a proxy judge whose predicted 56.5% win rate over GLM 5.2 matched the 56.3% humans measured. The GRPO reward is a GRM verdict on policy answer vs anchor under the nine-attribute rubric, five levels mapped to 0-1 ([arXiv 2611.26358](https://arxiv.org/abs/2611.26358)).
- **NVIDIA, Nemotron 3 Super (2026).** Released its RLHF judge, Qwen3-Nemotron-235B-A22B-GenRM-2603 (Apache 2.0), tuned from Qwen3-235B-A22B-Thinking-2507 on HelpSteer3, LMArena human preferences and extra chat and safety pairs; it rates each of two responses 1-5 and the pair 1-6 ([model card](https://huggingface.co/nvidia/Qwen3-Nemotron-235B-A22B-GenRM-2603)).
- **Xiaomi, MiMo-V2.6 (Sep 2026; arXiv report Oct 2026).** For agentic coding, an agent studies several rollouts of one task together and writes solution and behaviour rubrics; reward = test pass × solution score × behaviour score, so rubrics only rank passing runs. A grader compares passing patches (minimality, side effects, ...) and shifts positive advantage to the better ones ([arXiv 2610.11959](https://arxiv.org/abs/2610.11959)).
- **Anthropic, distillation report (Feb 2026).** Three labs ran over 16M exchanges through about 24,000 fraudulent accounts; DeepSeek's (over 150,000) included "rubric-based grading tasks that made Claude function as a reward model for reinforcement learning". Keep a releasable model's rewards on open-weight judges ([Anthropic](https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks)).
- **Skywork-Reward-V2 (Jul 2025).** 26M curated pairs from SynPref-40M (human-verify-then-LLM-curate) train 0.6B-8B RMs, reported as state of the art on seven RM benchmarks at release.
- **Constitutional AI (2022) and the GPT-4o sycophancy rollback (Apr 2025)** are the two ends of the spectrum: principles-as-labels make the policy explicit; raw user feedback can silently add sycophancy.

## Common mistakes and misconceptions

- "More pairs is always better" → Correct idea: noisy near-tie pairs add variance and length bias. A 10k high-agreement set (HelpSteer2) can beat 100k+ noisy pairs.
- "A ranking of 9 responses gives 36 independent training examples" → Correct idea: the 36 pairs share a prompt and responses; treat them as one batch element (InstructGPT) or use Plackett-Luce, or the RM overfits.
- "Human labels are ground truth" → Correct idea: humans agree only 63-77% of the time and over-reward length, confidence and agreement with their views. Agreement caps RM accuracy.
- "Off-the-shelf preference sets are as good as my own" → Correct idea: off-policy pairs push down responses your model never writes and teach source style. Add on-policy samples; refresh DPO data every round.
- "An LLM judge is unbiased because it is a model" → Correct idea: judges have position, verbosity and self-preference bias. Swap orders and average, use a different-family judge, length-control.
- "A higher RewardBench score means a better RM for my RL run" → Correct idea: RewardBench saturates and is weakly linked to RL results. Check RewardBench 2, best-of-N on your policy's samples, slices and lineage.
- "Frontier labs still reward chat with a scalar RM trained on millions of pairs" → Correct idea: the 2025-2026 open reports (DeepSeek-V3.2/V4, GLM-5, Kimi K3, Step 3.5 Flash, Beam) use generative RMs, rubric-guided or pairwise against a reference, for hard-to-verify tasks. Pairs remain useful for DPO, for training the GRM and for measuring it.
- "RM scores are comparable across prompts" → Correct idea: Bradley-Terry only identifies score differences within a prompt; normalise before using raw scores as RL rewards.

## Read more

- [Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/abs/2203.02155) — the K = 4-9 ranking protocol, agreement numbers, "one ranking = one batch element".
- [Llama 2](https://arxiv.org/abs/2307.09288) and [Llama 3](https://arxiv.org/abs/2407.21783) — detailed industrial human preference pipelines: margin loss, rounds, edit step, strength filtering, RM vs DPO data freshness.
- [UltraFeedback](https://arxiv.org/abs/2310.01377) and [Tülu 3](https://arxiv.org/abs/2411.15124) — the AI-feedback template (model pool, 4-aspect GPT-4 rubric, binarisation) and its open on-policy update with ablations.
- [Beam Model Technical Report](https://arxiv.org/abs/2611.26358) — section 4.2.3 (Nov 2026): fresh human labels, a calibrated proxy judge, and a pairwise GRM reward with position and length controls in GRPO.
- [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073) — principles as labels; the RLAIF idea for harmlessness.
- [HelpSteer2-Preference: Complementing Ratings with Preferences](https://arxiv.org/abs/2410.01257) — annotation scale, multi-annotator aggregation and kappa numbers you can copy.
- [Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data](https://arxiv.org/abs/2404.14367) — why on-policy samples and negative gradients matter.
- [A Long Way to Go: Investigating Length Correlations in RLHF](https://arxiv.org/abs/2310.03716) and [Length-Controlled AlpacaEval](https://arxiv.org/abs/2404.04475) — measuring and removing length bias.
- [Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548) — sycophancy traced to human preference judgments.
- [Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains](https://arxiv.org/abs/2507.17746) — writing rubrics and using them as RL rewards; the bridge to D12.
- [RewardBench 2: Advancing Reward Model Evaluation](https://arxiv.org/abs/2506.01937) — best-of-4 format, six domains, lineage finding.
- [RLHF Book, chapter 11: Preference Data](https://rlhfbook.com/c/11-preference-data) — Lambert's practical notes on contracts, timelines and on-policy data.

## Key terms

- **Preference pair** — a prompt with a chosen and a rejected response, optionally with a strength label and metadata.
- **Bradley-Terry model** — $P(y_w \succ y_l) = \sigma(r(y_w) - r(y_l))$; the likelihood behind RM training and DPO.
- **Plackett-Luce model** — the generalisation of Bradley-Terry to full rankings of $K$ items.
- **Margin loss** — Bradley-Terry loss with a strength-dependent margin subtracted from the score gap (Llama 2).
- **Reward model (RM)** — a network, usually the SFT model with a scalar head, trained to score responses from preference pairs.
- **Cohen's kappa** — chance-corrected agreement $(p_o - p_e)/(1 - p_e)$; quadratic-weighted for ordinal scales.
- **AI feedback / RLAIF** — preference labels produced by an LLM judge instead of humans.
- **Constitution** — a list of natural-language principles that defines labelling policy for an AI judge.
- **Rubric** — a written scoring guide, generic or per prompt, given to a judge or annotator.
- **Generative reward model (GRM)** — an LLM judge that writes reasoning (often against a rubric) before its score or verdict; the 2026 default reward for hard-to-verify tasks.
- **Delta learning** — building pairs from a stronger (chosen) and weaker (rejected) model without a judge.
- **On-policy preference data** — pairs whose responses are sampled from the model being trained or its latest checkpoint.
- **Length bias** — the tendency of annotators, judges and RMs to prefer longer responses regardless of quality.
- **Sycophancy** — preferring responses that agree with the user over truthful ones.
- **Position bias** — a judge's preference for the first or second slot independent of content.
- **RewardBench / RewardBench 2** — RM benchmarks: pairwise accuracy (50% chance) and best-of-4 accuracy (25% chance).
