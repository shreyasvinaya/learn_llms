# D07 · Data Mixing, Curriculum and Repetition

> For a 30-40B model you will have a dozen good data sources, a fixed token budget of 10-20T tokens, and not enough top-quality text to fill it; how you weight, repeat and order those sources moves benchmarks by as much as a 2x change in compute, so the mixture is one of the highest-leverage decisions you make.

## Learning goals

- You can write down a mixture as weights over domains and compute, for each source, the tokens it contributes and how many epochs it is repeated.
- You can explain why mixture weights matter (transfer between domains, capacity, repetition) and why "proportional to size" is a poor default.
- You can describe and compare DoReMi, RegMix and data mixing laws: the inputs, the objective and the cost of each.
- You can design a small-scale proxy ablation, and you can name the ways it misleads (rank flips with scale, noisy benchmarks, missing repetition, LR-schedule effects).
- You can use the data-constrained scaling law to estimate how much a repeated source is worth, and you can set a repetition cap for each source.
- You can design a stage-wise schedule (stable phase, then an annealing or mid-training phase with upsampled high-quality data) and cite how Llama 3, OLMo 2, SmolLM3 and Qwen3 did it.
- You can say which kinds of curriculum help LLM pretraining and which do not, and explain the interaction with learning-rate decay.

## Watch first

- [Stanford CS336 Language Modeling from Scratch | Spring 2026 | Lecture 14: Data](https://www.youtube.com/watch?v=5sxHosTLPF8) — Stanford Online (Percy Liang), ~84 min. Covers filtering, deduplication, mixing and synthetic data. Watch the mixing segment for how domain weights are chosen and why it is still mostly empirical.
- [Scaling Data-Constrained Language Models](https://www.youtube.com/watch?v=FQk2YSgYLmU) — Sasha Rush, ~25 min. A compact walk through the repetition experiments (~400 runs) behind the "about 4 epochs is nearly free" result. Watch for the effective-data curve and the half-life idea.
- [Lecture 92: Smol Training Playbook](https://www.youtube.com/watch?v=PQZt5L5Mwtg) — GPU MODE (Loubna Ben Allal), ~86 min. How Hugging Face runs ablations and builds the multi-stage SmolLM3 mixture. Watch for the ablation setup (model size, token count, which evals are reliable at small scale).
- [Michael Y. Hu | Simple and Efficient Data Mixing All the Time](https://www.youtube.com/watch?v=PtOOnt7n0r8) — DatologyAI, ~53 min. A 2026 talk on OP-Mix, which simulates candidate mixtures by interpolating low-rank adapters trained on the current model instead of training separate proxy models. Watch the first part for a clear statement of the mixing problem and why proxy-based methods are brittle.

## Why mixture weights matter

### What a mixture is

Split your corpus into $K$ **domains** (sources or categories): for example high-quality web, top-decile web, code, math, multilingual, papers and books. Domain $k$ has $U_k$ unique tokens available after cleaning and deduplication (D03-D05). A **mixture** is a weight vector $w \in \Delta^K$, meaning $w_k \ge 0$ and $\sum_k w_k = 1$. If you train on $D$ tokens in total, domain $k$ contributes $w_k D$ tokens, and it is seen

$$
e_k = \frac{w_k D}{U_k}
$$

times. $e_k$ is the number of **epochs** of domain $k$. If $e_k > 1$ you are repeating data; if $e_k < 1$ you are leaving data unused. Every choice of $w$ is also a choice of $e_k$ for each source.

In practice the sampler draws each sequence from domain $k$ with probability $w_k$. The model never sees the labels; the weights only change the distribution it models.

### Why the weights change the model

The loss you minimize is the expected next-token loss under the mixture,

$$
\mathcal{L}_{\text{train}}(\theta; w) = \sum_{k=1}^{K} w_k \, \mathbb{E}_{x \sim P_k}\big[\ell(\theta; x)\big],
$$

where $P_k$ is the distribution of documents in domain $k$ and $\ell$ is the per-token cross-entropy. What you care about is a different weighted sum: performance on your target tasks, which weight domains in their own way. Three effects make the choice of $w$ non-trivial.

1. **Finite capacity.** A 32B model cannot memorize 15T tokens. Tokens spent on one domain are not spent on another, so the weights decide what the model gets good at.
2. **Transfer between domains.** Training on domain $j$ lowers the loss on domain $i$ by an amount that depends on the pair. Code and math transfer to reasoning; general web text transfers to almost everything. Muennighoff et al. (2023) found that up to 50% code did not hurt natural-language tasks in their data-constrained setting. The data mixing law below makes transfer explicit with a matrix $t_{ij}$.
3. **Repetition.** If $U_k$ is small and $w_k$ large, $e_k$ explodes and the domain's tokens lose value (see "Repetition and upsampling"). This is the usual binding constraint for the best data.

Mental model: the mixture sets *what* the model learns, filtering (D05) sets *what is in each domain*, and the schedule sets *when*.

### The size-proportional default and why it fails

The naive mixture is $w_k \propto U_k$: sample uniformly over all tokens. This reproduces the web's own skewed distribution. Llama 3 (Meta, 2024) trained a classifier to categorize web content and used it "to downsample data categories that are over-represented on the web, for example, arts and entertainment." Small but valuable domains (math, textbooks, Wikipedia) get tiny weights and are seen too rarely.

Uniform weights $w_k = 1/K$ repeat small domains dozens of times. Real mixtures sit in between, set by search or judgment. Temperature sampling, $w_k \propto U_k^{1/T}$ with $T > 1$, interpolates between the two and is the usual tool for many languages; see D06 for its use in multilingual data.

### Worked example: what a mixture means for a 32B model

Take a 32B dense model trained for $D = 12$T tokens (about 19 times the Chinchilla-optimal $20 \times 32\text{B} = 640$B tokens; see M12 for why labs over-train). Suppose after cleaning you have:

| Domain | Unique tokens $U_k$ | Weight $w_k$ | Tokens $w_k D$ | Epochs $e_k$ |
|---|---|---|---|---|
| High-quality web | 2.5T | 0.50 | 6.0T | 2.4 |
| Top-decile web (edu-classifier) | 0.4T | 0.15 | 1.8T | 4.5 |
| Code | 1.0T | 0.18 | 2.16T | 2.2 |
| Math | 0.15T | 0.07 | 0.84T | 5.6 |
| Multilingual | 1.2T | 0.07 | 0.84T | 0.7 |
| Papers and books | 0.12T | 0.03 | 0.36T | 3.0 |

Two lines break the rules of thumb below: top-decile web at 4.5 epochs and math at 5.6. Your options: lower their weights, find or make more such data (D06, D08), or move part of their weight into a late annealing stage. Real teams do all three. Script this table for every candidate mixture; uncomputed epochs are the most common silent bug.

## Mixture search methods

There is no closed-form best mixture. The methods below differ in objective, inputs and cost. All run at small scale and transfer the result, which is why proxy pitfalls matter.

### Heuristics and one-at-a-time ablations

Most production mixtures start from heuristics:

- **Start near the natural distribution** of a filtered web corpus, then upweight sources known to help (code, math, textbooks) and downweight over-represented categories.
- **Ablate one source at a time.** Train a small model with source $j$ added or upweighted, compare against the baseline on a fixed eval suite, keep changes that help.
- **Anneal tests for small sources.** A 10B-token dataset cannot move a 1T-token run, but it can move the last 40B tokens of one. Llama 3 annealed a 50%-trained 8B model to learning rate 0 over 40B tokens with the new data at 30% weight. OLMo 2 calls this a *microanneal*; OLMo 3 standardized it as 5B candidate tokens plus 5B of web, compared against a 10B web-only anneal from the same checkpoint, which isolates the gain over "just more web".
- **Cap epochs** per source (see "Repetition and upsampling").

Heuristics are cheap but ignore interactions between sources; the automated methods add them.

### DoReMi: minimax reweighting with a proxy

**DoReMi** (Domain Reweighting with Minimax Optimization; Xie et al., 2023) finds weights that make a small proxy model good on every domain at once, relative to a reference model.

1. Train a small **reference model** $\theta_{\text{ref}}$ on a baseline mixture (for example the natural weights).
2. Train a **proxy model** $\theta$ of the same size with Group Distributionally Robust Optimization (Group DRO). At each step, measure the per-domain **excess loss**: how much worse the proxy is than the reference on domain $k$,
$$
\lambda_k = \frac{1}{\sum_{x \in B_k} |x|} \sum_{x \in B_k} \sum_{j=1}^{|x|} \max\big(\ell_{\theta,j}(x) - \ell_{\text{ref},j}(x),\, 0\big),
$$
where $B_k$ is the batch of examples from domain $k$, $|x|$ the sequence length and $\ell_{\cdot,j}$ the loss on token $j$. The clip at 0 keeps the loss non-negative, which Group DRO requires.
3. Update weights by exponentiated gradient ascent, then smooth toward uniform $u$:
$$
\alpha' = \alpha_{t-1} \odot \exp(\eta\, \lambda), \qquad \alpha_t = (1-c)\frac{\alpha'}{\sum_k \alpha'_k} + c\, u,
$$
with step size $\eta = 1$ and smoothing $c = 10^{-3}$ in the paper. The proxy's own training loss is weighted by $\alpha_t$.
4. The output is the average $\bar\alpha = \frac{1}{T}\sum_t \alpha_t$, used to train the large model.

Intuition: the minimax objective $\min_\theta \max_\alpha \sum_k \alpha_k [\mathcal{L}_k(\theta) - \mathcal{L}_k(\theta_{\text{ref}})]$ pushes weight to domains with learnable headroom. Subtracting the reference loss is the key trick: a high-entropy domain (random strings, noisy forums) has high loss for both models, so its excess loss is small and it is not upweighted.

```python
import torch

def doremi_step(alpha: torch.Tensor, proxy_tok_loss: list[torch.Tensor],
                ref_tok_loss: list[torch.Tensor], eta: float = 1.0, c: float = 1e-3) -> torch.Tensor:
    """One DoReMi weight update. proxy/ref_tok_loss[k] holds per-token losses on domain k's batch."""
    lam = torch.stack([(p - r).clamp(min=0).mean() for p, r in zip(proxy_tok_loss, ref_tok_loss)])
    a = alpha * torch.exp(eta * lam)
    a = a / a.sum()
    return (1 - c) * a + c / len(a)

alpha = torch.full((3,), 1 / 3)            # web, code, math
proxy = [torch.tensor([3.1, 2.9]), torch.tensor([1.6, 1.4]), torch.tensor([2.2, 2.6])]
ref   = [torch.tensor([3.0, 3.0]), torch.tensor([1.5, 1.5]), torch.tensor([1.9, 2.1])]
print(doremi_step(alpha, proxy, ref))      # math, the domain with the most excess loss, gains weight
```

Results: with a 280M proxy and reference, DoReMi weights on The Pile let an 8B model reach the baseline's downstream accuracy in 2.6 times fewer steps and improved average few-shot accuracy by 6.5 points. Most of the weight moved to Pile-CC (filtered Common Crawl): from 0.112 to 0.606.

Limits. The weights depend on the proxy: a 1B proxy put its largest weight on OpenWebText2 (0.33) instead of Pile-CC and gave a weaker 8B model than the 280M proxy. The objective is relative perplexity, not your downstream tasks. And it needs two training runs per search.

### RegMix: mixture as regression

**RegMix** (Liu et al., 2024; ICLR 2025) treats mixture search as supervised learning:

1. Sample many mixtures $w^{(1)}, \dots, w^{(n)}$ from a Dirichlet distribution centered on the token distribution (scaled by factors from 0.1 to 5.0 so both sparse and near-uniform mixtures appear).
2. Train one tiny model per mixture. The paper used $n = 512$ models of 1M parameters, each on 1B tokens.
3. Fit a regressor $\hat{L}(w)$ from mixture to a target validation loss. LightGBM (gradient-boosted trees) beat ridge regression: rank correlation 97.12% vs 88.01% when predicting 1B-model rankings.
4. Score about a million random mixtures with $\hat L$ and average the top 100 to get the final $w$.

The selected mixture beat the best of 64 candidate 1B models trained on 25B tokens, and RegMix matched or beat DoReMi with about 10% of its compute. A finding worth remembering: the validation loss on Pile-CC (web text), not Wikipedia, correlated best with downstream performance. Optimize for the loss on broad, diverse text, not on "clean-looking" text.

```python
import numpy as np

rng = np.random.default_rng(0)
K, n = 4, 64
W = rng.dirichlet(np.ones(K), size=n)                    # sampled mixtures (rows sum to 1)
true_t = np.array([-0.6, -0.9, -0.3, -0.2])              # hidden "transfer" of each domain to the target
loss = 2.0 + 1.5 * np.exp(W @ true_t) + rng.normal(0, 0.01, n)   # what the tiny proxies would report

X = np.c_[W, np.ones(n)]                                 # linear model on log(loss - c); c known here for brevity
coef, *_ = np.linalg.lstsq(X, np.log(loss - 2.0), rcond=None)
cand = rng.dirichlet(np.ones(K), size=100_000)
pred = 2.0 + np.exp(np.c_[cand, np.ones(len(cand))] @ coef)
best = cand[np.argsort(pred)[:100]].mean(0)              # RegMix-style: average the top-100
print(best.round(3))                                     # mass moves to domain 1, the strongest transfer
```

The trap: unconstrained search puts almost all weight on the most useful domain, ignoring how few unique tokens it has. Real use adds repetition constraints (OLMo 3 below).

### Data mixing laws

Ye et al. (2024) asked whether loss is a *predictable function* of the mixture, the way scaling laws make it a function of size. They found that the validation loss on domain $i$, as a function of training proportions $r_1, \dots, r_M$, fits

$$
L_i(r_{1 \ldots M}) = c_i + k_i \exp\Big(\sum_{j=1}^{M} t_{ij}\, r_j\Big),
$$

where $c_i$ is an irreducible loss, $k_i$ a scale, and $t_{ij}$ the transfer from training domain $j$ to validation domain $i$ (negative means $j$ helps $i$). The overall objective is a weighted sum of $L_i$ over the validation domains you care about.

Intuition: with one domain, $L = c + k e^{t r}$, so adding a helpful domain lowers loss toward $c$ with diminishing returns. The cross terms $t_{ij}$ let code reduce math loss.

To predict a large model, they nest three fits: (1) a power law in training steps, $L(S) = E_1 + B/S^{\beta}$, per small model and mixture, to extrapolate to the target number of steps $S$; (2) a power law in model size, $L(N) = E_2 + A/N^{\alpha}$, across 70M-410M models, to extrapolate to the target size $N$; (3) the mixing law over the extrapolated losses. Here $E_1, E_2$ are irreducible losses and $A, B, \alpha, \beta$ are fitted constants. On RedPajama this picked a mixture for a 1B model on 100B tokens that matched the default mixture trained 48% longer.

### Scale-aware and constrained mixing

Recent work refines these methods.

- **The optimum moves with scale.** AutoScale (Kang et al., 2024) found that small-budget winners often lose their advantage at larger budgets, and not in the obvious direction: as the budget grew, "high-quality" standardized sources (Wikipedia, arXiv) gave diminishing returns, while diverse web text (CommonCrawl, C4) kept lowering loss and took a larger share. Shukor et al. (2025, Apple) fit scaling laws with the domain weights $h$ as an input, $L(N, D, h)$, so the optimal $h$ can be solved for any $(N, D)$. Do not guess which way the weights move; fit it.
- **Data constraints must be in the optimization.** OLMo 3 (Ai2, 2025) ran a "swarm" of 30M-parameter proxies on 3B tokens each, with Dirichlet-sampled mixtures, about 5 runs per domain. It fit one regression per task from weights to bits-per-byte, then minimized predicted bits-per-byte under a 6T-token budget *and* repetition caps of about 4-7 per domain.
- **Domains change during the project, so reuse old mixes.** [Olmix](https://arxiv.org/abs/2602.12237) (Chen et al., Ai2, ICML 2026), the method behind OLMo 3, uses *conditional mixing*: freeze the already optimized mix as one virtual domain and run a much smaller swarm over it plus only the new or changed domains. Over five domain-set updates this matched full recomputation with 74% less compute. OLMo 3 built its mix in three such rounds (web topics, then programming languages inside a fixed 25% code share, then late-arriving PDF topics).
- **Label once, mix by labels.** Tag every document once with topic and quality labels and define domains as label buckets. OLMo 3 crossed 24 WebOrganizer topics with 20 quality buckets (480 subsets); Qwen3 labeled over 30T tokens and tuned the mixture at the instance level with small proxies. Re-mixing then means changing a metadata filter.
- **2026: search that scales to hundreds of buckets, or no search.** [LinMix](https://arxiv.org/abs/2610.37390) (Oct 2026) samples proxy mixtures at the vertices of the capped simplex: each domain is at its cap or absent. This decorrelates domains, so a linear fit's coefficients become per-domain attributions; keep the domains with positive attribution. With 288 fine-grained domains it beat the best nonlinear baseline by 11% average accuracy (1B and 4B runs). RegMix-D (Jun 2026) fits whole proxy loss *trajectories* to output a mixture schedule, beating RegMix with a quarter of its proxies. LARE (Oct 2026) keeps the sampled mix fixed and reweights each domain's *loss* by a normalized inverse-square-root rule on running losses: +7.84 points average over a matched plain mixture for a 1.5B model on 240B tokens. All three are tested only at 1-4B; try them in Level 0-1 ablations.

Default for a 30-40B project: labeled topic x quality buckets, a small-scale swarm (vertex sampling if you have hundreds of buckets), an optimizer constrained by $U_k$, conditional re-mixing when sources change, and a larger confirmation run.

## Small-scale proxy ablations and their pitfalls

### What a proxy can and cannot tell you

Every mixture method above trusts that "better at small scale" means "better at large scale." That is usually, but not always, true. DataDecide (Magnusson et al., 2025) trained models up to 1B parameters on 25 corpora (up to 100B tokens, 3 seeds) and asked how well small runs predict the winner at 1B. A single 150M-parameter run got about 80% of pairwise comparisons right, and none of 8 scaling-law extrapolation methods beat it at equal compute. Continuous likelihood metrics (probability of the correct answer, bits-per-byte) instead of accuracy made MMLU, ARC, HellaSwag, MBPP and HumanEval more than 80% predictable with 0.01% of the compute.

So proxies work, with about one wrong call in five. Make a wrong call cheap to detect.

### The pitfalls

1. **Rank flips with scale.** The best mixture at 30M parameters is not always the best at 32B (AutoScale; DoReMi's 280M vs 1B proxies). A tiny model may under-value a hard domain it cannot yet learn, while "clean" sources such as Wikipedia lose value as the budget grows.
2. **Noisy, saturated or flat benchmarks.** A 150M model scores near chance on MMLU (25% for 4 options). Differences of 0.5 points are noise. Use bits-per-byte or answer log-likelihood on held-out sets, and check seed variance by running 2-3 seeds of the baseline.
3. **Wrong token horizon.** A proxy trained on 3B tokens sees each source once; your 12T run repeats some of them 4-6 times. A proxy cannot feel repetition damage, so it will always say "more of the best data." Model repetition explicitly (caps, or the effective-data formula).
4. **Learning-rate schedule confounds.** Data seen during learning-rate decay has an outsized effect on the final model (next sections). Two proxies with different schedules, or a proxy evaluated mid-decay, can rank mixtures differently from the final run.
5. **Overfitting the eval suite.** A narrow target set invites tuning to it (RegMix found broad web loss predicts downstream performance best). Keep a held-out eval suite that no search ever optimized.
6. **Contamination.** A source that contains benchmark questions will win every ablation. Decontaminate before you ablate (D13); Nemotron 3 Super (2026) dropped synthetic code by exact match or embedding similarity above 0.8 to code benchmarks.
7. **Tokenizer and architecture mismatch.** Proxies should use the final tokenizer and architecture family; bits-per-byte (not per token) makes losses comparable across tokenizers.

### A protocol that holds up

For a 32B target, a sound procedure is:

- **Level 0, swarm:** 30M-150M models, 3-20B tokens each, 50-500 runs, continuous metrics. Fit a regression and optimize under per-source epoch caps.
- **Level 1, confirm:** 1-3B models on 50-100B tokens for the top 2-3 mixtures plus the baseline, 2 seeds. SmolLM3's team ran their mixture ablations on 3B models trained on 50-100B tokens.
- **Level 2, anneal tests:** for small high-quality sources, microanneals on a partially trained mid-size checkpoint (Llama 3: 8B model, 40B tokens, 30% new data).
- **Level 3, monitor:** in the real run, track per-domain validation losses, and branch anneals (WSD, M12) or checkpoint merges from intermediate checkpoints to check the mixture.

Budget a few percent of total compute for this: the cheapest insurance in the project.

## Repetition and upsampling

### Data-constrained scaling laws

Chinchilla-style laws (M12) assume every token is fresh. How much is a repeated token worth? Muennighoff et al. (2023) trained more than 400 models from 10M to 9B parameters on up to 900B tokens, repeating data for up to 1,500 epochs. Their headline: with up to **about 4 epochs**, loss is nearly the same as with unique data at the same compute; beyond that, extra epochs are worth less and less, and eventually nothing.

They model this with **effective data** $D'$. Let $U_D$ be the unique tokens and $R_D$ the number of *repetitions* (epochs minus 1). Assume each additional repetition is worth a fraction $(1 - \delta)$ of the previous one. Summing the geometric series gives

$$
D' = U_D + U_D R_D^* \left(1 - e^{-R_D / R_D^*}\right),
$$

where $R_D^*$ is a fitted constant, about 15.4. Derivation sketch (the paper's appendix): the first pass is worth $U_D$ and the $r$-th repetition $U_D (1-\delta)^r$, so $D' = U_D + U_D \sum_{r=1}^{R_D} (1-\delta)^r = U_D + U_D \frac{1-\delta}{\delta}\big(1 - (1-\delta)^{R_D}\big)$ by the geometric series. Define $R_D^* = (1-\delta)/\delta$; for small $\delta$, $1/R_D^* \approx \delta$ and $(1-\delta)^{R_D} \approx e^{-\delta R_D} \approx e^{-R_D/R_D^*}$, which gives the formula above. The fit $R_D^* \approx 15.4$ means $\delta \approx 0.06$: each repetition is worth about 6% less than the one before.

Two readings:

- For small $R_D$, $1 - e^{-x} \approx x$, so $D' \approx U_D(1 + R_D) = $ total tokens seen. Repetition is nearly free.
- As $R_D \to \infty$, $D' \to U_D(1 + R_D^*) \approx 16.4\, U_D$. No amount of repetition gives you more than about 16 times the unique data. $R_D^*$ works like a decay constant: the $R_D^*$-th repetition is worth $e^{-1} \approx 37\%$ of a fresh token. The paper reports meaningful gains up to about 16 epochs.

### Worked example: how much is repetition worth

Plug in $R_D^* = 15.39$ with $U_D = 1$ (so $D'$ is in units of unique data):

| Epochs ($R_D + 1$) | Tokens seen | Effective $D'$ | Value per token seen |
|---|---|---|---|
| 1 | 1 | 1.00 | 100% |
| 2 | 2 | 1.97 | 98% |
| 4 | 4 | 3.73 | 93% |
| 8 | 8 | 6.62 | 83% |
| 16 | 16 | 10.58 | 66% |
| 40 | 40 | 15.17 | 38% |

For 32B: you have 2T tokens of excellent data and a 12T budget. Repeating the excellent data 6 times ($R_D = 5$) gives $D' = 2 \times (1 + 15.39(1 - e^{-5/15.39})) = 2 \times 5.27 = 10.5$T effective tokens, 88% of fresh-data value. Whether lower-quality fresh tokens would do better is the quality vs. quantity trade-off.

Caveats. The fit is from models of at most 9B parameters on C4-like web text, repeating *the whole dataset*. In a mixture each domain repeats at its own rate $e_k$, and applying the law per domain is an approximation. Practitioners treat "about 4 epochs" as a safe default and go higher only with evidence.

Two 2026 refinements. Qin et al. ([Jul 2026](https://arxiv.org/abs/2607.25271)) fit a *token-effectiveness* term for repeated or paraphrased tokens (14M-600M models on Dolma 3) and found it is not constant: it depends on model size, tokens per parameter and the amount of derived data. And fresh web tokens are no longer all human: after FineWeb filtering, 31.1% of August 2026 web tokens were labeled AI-generated, and across 800 pretraining runs such tokens soon *raised* human-text loss for models with plenty of human data ([Russell et al., Sep 2026](https://arxiv.org/abs/2609.40295)). Their advice: repeat human text before adding unfiltered AI web text, and report human and AI validation loss separately.

### Upsampling high-quality data

**Upsampling** means giving a source more weight than its share of tokens, so $e_k > 1$ on purpose. The question is how far to push it. Published data points span the range.

- **OLMo 3 quality-aware upsampling (2025).** Instead of a keep/drop cut, Ai2 defined an *upsampling curve* per topic: repeats as a function of quality percentile. In their example the bottom 40% is dropped and the top 5% is repeated 7 times, the empirically determined maximum. The final Dolma 3 Mix was 5.93T tokens drawn from a 9.31T pool.
- **Phi-4 (Microsoft, 2024).** A 14B model trained on about 10T tokens used 40% synthetic data with only 290B unique tokens: 13.8 epochs. Web rewrites ran 5.2 epochs and raw web 1.2 epochs. More synthetic epochs beat adding fresh web tokens; clean, diverse synthetic data appears to tolerate repetition better (D08).
- **Beam (Reflection, Nov 2026).** 23.8T tokens from 13.726T unique, 1.73 epochs on average: English web 1.51, STEM 2.11, code 2.32. Even a frontier-scale run keeps its big domains well inside the ~4-epoch zone.
- **Muennighoff et al. (2023).** About 4 epochs is nearly free; around 16 epochs gains become small.

Why repetition hurts eventually: repeated tokens carry less new information, and large models start memorizing them, which shows up as a gap between training and held-out loss on repeated domains. Watch that gap per domain.

```python
import math

def effective_tokens(unique: float, epochs: float, r_star: float = 15.39) -> float:
    """Muennighoff et al. (2023) effective data for `unique` tokens seen `epochs` times."""
    r = max(epochs - 1.0, 0.0)
    return unique + unique * r_star * (1 - math.exp(-r / r_star))

def mixture_report(weights: dict[str, float], unique: dict[str, float], total: float, cap: float = 4.0) -> None:
    for k, w in weights.items():
        e = w * total / unique[k]
        flag = "  <-- over cap" if e > cap else ""
        print(f"{k:10s} w={w:.2f} epochs={e:5.2f} effective={effective_tokens(unique[k], e)/1e12:6.2f}T{flag}")

mixture_report({"web": 0.65, "code": 0.18, "math": 0.07, "multi": 0.10},
               {"web": 4e12, "code": 1e12, "math": 0.15e12, "multi": 1.2e12}, total=12e12)
```

## Stage-wise mixtures and annealing

### Why the end of training is special

Modern runs use a warmup-stable-decay (WSD) or cosine learning-rate schedule (M12). With a large learning rate, the weights bounce around a valley of the loss at a height set by the gradient noise; lowering the LR lets them descend, and *the valley they descend into is the one shaped by the data in the decay phase*. So data seen during decay has an outsized effect on the final model.

This is why every 2024-2026 recipe in this lesson has at least two data stages:

1. **Stable phase (most tokens):** a broad, diverse mixture that teaches language and world knowledge.
2. **Annealing or mid-training phase:** the LR decays to near zero while the mixture shifts to the best data: top-quality web, math, code, instruction-like and reasoning data. Its length varies widely, from 5-10% of FLOPs (OLMo 2) and the last 6% of tokens (Nemotron 3 Nano) to 20% (Nemotron 3 Super) and 32% (MiniMax-M2). Blakeney et al. found 10-20% best in their 7B study.

MiniCPM (2024) popularized WSD partly because a stable phase lets you branch off several decays with different data. Blakeney et al. (Databricks, 2024) measured the effect cleanly: on a 7B model trained for 1T tokens, upsampling domain data during the last 10-20% of training improved MMLU by up to 6.90 points, GSM8K by up to 8.26 and HumanEval by up to 6.17 over the base mixture. Mid-training as a whole is the topic of M14 and D09; here we focus on the mixture.

### Llama 3

Llama 3 (Meta, 2024) set its stable mixture with knowledge classification and scaling-law experiments, ending at roughly 50% general knowledge, 25% math and reasoning, 17% code and 8% multilingual tokens. Two annealing uses stand out:

- **As an evaluation tool:** anneal a 50%-trained 8B model linearly to LR 0 over 40B tokens, with the candidate dataset at 30% weight, to measure its value.
- **As the final stage:** upsample very high-quality sources at the end, and anneal to LR 0 over the last 40M tokens while keeping 128K context; then average checkpoints from the annealing phase (Polyak averaging).

Annealing on GSM8K and MATH training sets raised the 8B model's validation scores by 24.0% and 6.4%, but gave negligible gains at 405B. Annealing gains shrink as the model gets stronger; at 32B expect real but smaller gains than at 8B.

### OLMo 2

OLMo 2 (Ai2, 2024-2025) publishes every number:

- **Stage 1:** OLMo 2 Mix 1124, about 3.9T tokens, more than 95% web-derived. The 32B model trained on 6.06T tokens in this stage.
- **Stage 2 (mid-training):** Dolmino Mix 1124: high-quality web (DCLM-Baseline top 7%, filtered FineWeb-Edu), decontaminated math (including synthetic TinyGSM-MIND rewrites), Q&A and instruction data, with the LR decaying linearly to zero. This stage is 5-10% of training FLOPs.
- **Souping:** 7B averaged three 50B-token anneals with different data orders; 13B and 32B averaged three 100B-token anneals and one 300B-token anneal.
- **Microanneals:** anneals under 10B tokens of the 7B checkpoint on roughly equal parts candidate and web data. About 200M math tokens at 35% of the mix lifted a 200-question GSM8K dev subset from 28.5 to 63.5. All 19 microanneals cost 130B tokens in total.

Stage 2's effect is large: the 7B average rose 10.6 points, and GSM8K went from 24.1 to 67.5 (7B) and 37.3 to 75.1 (13B).

### SmolLM3

SmolLM3 (Hugging Face, 2025) is a 3B model trained on about 11T tokens in three stages, with math and code rising as web falls:

| Stage | Tokens | Web | Code | Math | What changes |
|---|---|---|---|---|---|
| 1 (stable) | 0 → 8T | 85% (12% multilingual) | 12% | 3% | FineWeb-Edu, DCLM, FineWeb2; FineMath3+, InfiWebMath3+ |
| 2 (stable) | 8T → 10T | 75% | 15% | 10% | adds Stack-Edu, FineMath4+, InfiWebMath4+, MegaMath |
| 3 (decay) | 10T → 11.1T | 63% | 24% | 13% | upsampled high-quality code; adds instruction and reasoning data (OpenMathReasoning) |

Then came 100B tokens of long-context training (4K → 32K → 64K) and reasoning mid-training (35B tokens, 4 epochs). Note the pattern: the *highest-quality* math (FineMath4+) is held back for later stages, where it is both upweighted and seen during decay.

### Schedules compared (2025-2026)

Recent reports differ in detail but share one shape. The table lists what each disclosed.

| Model (lab, report date) | Pretraining tokens | Stages and switch points | Mixing control worth copying |
|---|---|---|---|
| [Qwen3](https://arxiv.org/abs/2505.09388) (Alibaba, May 2025) | 36T, 119 languages | S1: over 30T general at 4K; S2: about 5T with more STEM, code, reasoning and synthetic data and faster LR decay; S3: hundreds of billions of tokens at 32K | Over 30T tokens labeled; instance-level mixture tuned with small proxies |
| SmolLM3 (Hugging Face, Jul 2025) | 11.2T | 0-8T, 8-10T, then 10-11.1T decay; code + math rise from 15% to 37% | Best versions of a source (FineMath4+) held back for later stages |
| [OLMo 3](https://arxiv.org/abs/2512.13961) (Ai2, Nov 2025) | Dolma 3 Mix of 5.93T (the 32B run stopped at 5.5T), then 100B mid-training (Dolmino), then 50-100B long-context (Longmino) | Separate pretraining, mid-training and long-context mixes | Swarm + conditional mixing; quality-aware upsampling over 480 topic x quality buckets, capped at 7x; mid-training sources chosen by microanneals |
| [Nemotron 3 Nano](https://arxiv.org/abs/2512.20848) (NVIDIA, Dec 2025) | 25T | Phase 1: 23.5T diverse data; Phase 2: 1.5T high-quality data, switching at 94% of training; WSD with LR decay over the last 20% (5T) | A clean two-phase "broad, then best" schedule; the data switch need not coincide with the start of LR decay |
| [Kimi K2.5](https://arxiv.org/abs/2602.02276) (Moonshot, Feb 2026) | about 15T vision-text tokens on top of Kimi K2 | Constant vision:text ratio through training | Text recipe adds unique tokens, raises code weight and caps the maximum epochs per data source |
| [MiniMax-M2](https://arxiv.org/abs/2605.26494) (MiniMax, May 2026) | 29.2T | 19.9T at constant LR, then a 9.3T decay phase (32% of tokens) that includes long-context data | Code, math and STEM upsampled well above their natural share |
| [DeepSeek-V4](https://arxiv.org/abs/2606.19348) (DeepSeek, Apr 2026, preview) | 32T (Flash), 33T (Pro) | Proportions not disclosed; agentic coding data added in mid-training | Templated and batched auto-generated web pages filtered out; more long documents (papers, reports) |
| [Nemotron 3 Super](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf) (NVIDIA, Apr 2026) | 25T | Phase 1: 20T; Phase 2: 5T quality data from 80%, with the LR decay over the same last 5T | 16 categories, web split into five Nemotron-CC quality buckets (3 real, 2 synthetic); merged stable-phase checkpoints to judge quality without extra decay runs |
| [K2-Horizon-32B](https://huggingface.co/IFM/K2-Horizon-32B) (MBZUAI IFM, Sep 2026) | 22.9T at 8K | Four mid-training stages: 1.1T at 32K, 498B at 128K, 110B at 512K, 199B at 512K shifted to agentic and reasoning data; then 269B of SFT | Fully open dense 32B with data and logs released |
| [Beam](https://arxiv.org/abs/2611.26358) (Reflection, Nov 2026) | 23.8T (13.726T unique) at 16K | Mid-training: 850B at 32K, then 100B at 512K, optimizer reset each stage | Exact share and epochs per domain: English web 35.00% (1.51), multilingual 5.00%, code 35.47% (2.32), STEM 23.87% (2.11) |

The 2026 consensus in one line: **label everything, mix by labels with proxy-model search under per-source epoch caps, then anneal on upsampled high-quality data.** What still varies is the length of the final phase (6% to 32% of tokens above); with WSD you can test several lengths by branching from one stable-phase checkpoint. A second 2026 pattern: mid-training is long (about 1.9T tokens for K2-Horizon-32B, 950B for Beam) and doubles as context extension.

### Worked example: a stage plan for 32B

For a 32B dense model with a 12T-token budget:

- **Stage 1 (0 → 10.8T, 90%):** broad mixture, every source capped at 4 epochs over the whole run. Top-decile web and math partly held back.
- **Stage 2 (10.8T → 11.8T, about 8%):** LR decays to zero; high-quality web 40%, math 20%, code 25%, instruction-like and reasoning data 10%, multilingual 5%. Run 2-3 anneals with different seeds or data orders and average them (OLMo 2 souping).
- **Stage 3 (11.8T → 12T):** long-context extension at low LR (D09, M08).

Check epochs across *all* stages: math at 20% of 1T is 200B tokens; with 150B unique math tokens and 300B already used in stage 1, the total is $500/150 = 3.3$ epochs. Fine. Microanneal each new stage-2 source before committing.

## Curriculum learning: what works and what does not

### Classic curricula: mostly no gain

**Curriculum learning** (Bengio et al., 2009) orders examples from easy to hard. It is intuitive and fails surprisingly often for LLM pretraining. Campos (2021) tried several linguistically motivated curricula and wrote: "we do not find compelling evidence that curriculum learning methods improve language model training." Three reasons:

- **The model is not a human student.** It learns many skills in parallel from shuffled data; "easy first" only delays hard data it could already start learning.
- **"Difficulty" is hard to define.** Perplexity under a small model, length, reading level and classifier quality scores disagree. Low-perplexity text is often boilerplate.
- **Shuffled i.i.d. data is a strong baseline.** Ordered data adds a drifting distribution and the risk of forgetting early data.

### The interaction with learning-rate decay

Luo et al. (2025) explain *why* quality-ordered curricula often disappoint. They trained 1.5B models on 30B tokens with data sorted by ascending quality. Under a constant LR, the curriculum clearly beat random shuffling. Under a standard decay schedule, the advantage mostly vanished. The cause: the best data arrives last, exactly when the LR is smallest, so each high-quality token moves the weights very little. They proposed a milder decay (final LR only moderately below the peak) and replacing decay with averaging of the final checkpoints. Together these gave a 1.64% average benchmark gain over random shuffling.

The practical reading: data order and LR schedule are one design decision, not two. Putting your best data in the decay phase helps because you *also* upweight it and the decay specializes the model to it. Sorting *all* data by quality inside a single cosine run mostly does not.

### What works

- **Coarse stage-wise mixtures** with an annealing stage (above): the curriculum every frontier lab uses.
- **Short-to-long sequence length.** Train most tokens at short context and grow it in steps (M08, D09): DeepSeek-V4 (2026) grows 4K → 16K → 64K → 1M inside pretraining, K2-Horizon-32B goes 8K (pretraining) → 32K → 128K → 512K (mid-training). Li et al. (2022) found sequence-length warmup also stabilizes training.
- **Checkpoint averaging during or instead of decay** (OLMo 2 souping, Llama 3 Polyak averaging, Luo et al.'s curriculum model averaging).
- **Holding back the best version of a source.** FineMath3+ early, FineMath4+ late (SmolLM3), so the best tokens are fresh when they matter most.

What does not reliably work: fine-grained easy-to-hard ordering, perplexity-sorted curricula under cosine decay, and curricula that drop a domain for a long period (forgetting). Compare any curriculum against the same data shuffled *with the same schedule*, and against shuffled data plus an annealing stage.

### 2026: generate the curriculum, do not sort the corpus

Jha et al. ([Dec 2026](https://arxiv.org/abs/2612.04319)) found that methods which reorder a fixed corpus are fragile: one that gains about 6 points on one corpus can lose as much on another, and only uniform sampling was robust. Their fix: define the stages first and *generate* data for each, for example math problems rewritten at grade levels 1 to 7. Grade order then beat uniform sampling of the same data by 3-6 points on GSM8K and MATH-500 (pass@8) at 0.6B and 1.7B. Stern et al. ([Oct 2026](https://arxiv.org/abs/2610.40051)) found that compute-matched synthetic *pre-pretraining* (k-Dyck, cellular automata, code and others) never beat pure natural-language training; with a 100M-token corpus, plain repetition beat every synthetic warm-up. Default: sample uniformly within a stage, order finely only data built to be staged (D08), and skip formal-language warm-ups.

## How frontier labs do it

See also the table in "Schedules compared (2025-2026)". The points to copy, oldest first:

- **Llama 3 (Meta, 2024) and OLMo 2 (Ai2, 2024-2025):** classifier-based downsampling of over-represented web categories; anneal tests and microanneals to choose small sources; final anneals averaged (Polyak averaging, "souping").
- **DeepSeek-V3 (2024) and Qwen3-Next (2025):** V3 raised the math and code share over V2. Qwen3-Next trained on a uniformly sampled 15T subset of Qwen3's 36T corpus: a mixed corpus can be reused by subsampling.
- **Kimi K2 (2025) and K2.5 (2026):** rephrasing instead of raw repetition to stretch scarce tokens (D08); explicit maximum epochs per data source.
- **OLMo 3 (Ai2, Nov 2025):** swarm with per-task bits-per-byte regressions, repetition caps of about 4-7 in the optimizer, conditional mixing (Olmix), 480 topic x quality buckets with quality-aware upsampling, microanneals for the mid-training mix.
- **Nemotron 3 Super (NVIDIA, Mar 2026; report Apr 2026):** reads quality during the stable phase by *merging* checkpoints over a 125B-500B-token window. The merge scores 2-4 points above the raw checkpoint on a 12-benchmark average, so model quality can be tracked without branching decay runs (up to about 4T tokens, ~16% of pretraining FLOPs, saved by the report's estimate). The final base model is a 500B-window merge.
- **Nemotron 3 Ultra (NVIDIA, [Jun 2026](https://arxiv.org/abs/2606.15007)):** 20T tokens, 15T diversity-biased then 5T quality-biased. A strong lever with a catch: on a Nemotron-family base checkpoint, a 100B-token late phase that added synthetic Q&A seeded from public benchmarks' *training* splits raised GPQA from 30.8 to 41.9. The report says no test splits were used, but such a jump may be partly format learning: report these sets separately and do not compare against base models trained without them.
- **K2-Horizon (MBZUAI IFM, Sep 2026):** a fully open dense 32B (this course's target size) with data and training logs: a reference for your own stage arithmetic.
- **Beam (Reflection, Nov 2026):** the most detailed 2026 data table: exact epochs per domain (code and STEM above 2), exact (MD5) dedup from 245B HTML pages to 97B documents, and two mid-training stages with an optimizer reset each.

## Common mistakes and misconceptions

- **"Mix sources in proportion to their size."** → That starves small, valuable domains. Start near the natural distribution, then reweight.
- **"The mixture optimizer found the best mixture, so use it as is."** → Unconstrained optimizers pile weight onto the best domain. Always add per-source epoch caps from $U_k$ and the token budget.
- **"A small-scale win will hold at 32B."** → About one in five pairwise calls flips even from 150M to 1B (DataDecide). Confirm at a larger scale and keep a held-out eval suite.
- **"Never repeat data."** → Up to about 4 epochs is nearly as good as fresh data, and high-quality or synthetic data can go further (OLMo 3 caps at 7). Repeating good human text often beats adding fresh low-quality or AI-generated web text.
- **"Repetition is free, so repeat the best data 30 times."** → Effective data saturates at about $16.4\,U_D$; at 40 epochs the average token seen is worth about 38% of a fresh one (the 40th pass itself only about 8%), and memorization rises.
- **"Sort data from easy to hard and the model learns faster."** → Reordering a fixed corpus is fragile across corpora, and quality-ascending order fights LR decay. What works is coarse stages plus an annealing phase, or stages of data generated to be progressive.
- **"Annealing on benchmark-like data is a free win."** → Gains shrink with scale (negligible at 405B for Llama 3), and synthetic data seeded from benchmark training splits can lift base-model scores a lot without any test items (+11 GPQA points in Nemotron 3 Ultra's ablation). Decontaminate, report such sets separately and measure on held-out tasks.
- **"Evaluate a 10B-token dataset by adding it to a 1T-token run."** → It is invisible at that dilution. Use a microanneal: a partially trained checkpoint, LR to zero, the candidate at about 30% weight.

## Read more

- [DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining (Xie et al., 2023)](https://arxiv.org/abs/2305.10429) — the minimax reweighting algorithm with a small proxy; read Algorithm 1 and the proxy-size ablation.
- [RegMix: Data Mixture as Regression for Language Model Pre-training (Liu et al., 2024)](https://arxiv.org/abs/2407.01492) — 512 tiny proxies plus a regressor; the simplest strong method.
- [Data Mixing Laws (Ye et al., 2024)](https://arxiv.org/abs/2403.16952) — the exponential mixing law and how to nest it with step and size laws.
- [LinMix: Data Mixing as Linear Domain Attribution (Baniecki et al., Oct 2026)](https://arxiv.org/abs/2610.37390) — capped-simplex vertex sampling makes proxy regression work with hundreds of domains.
- [Scaling Data-Constrained Language Models (Muennighoff et al., 2023)](https://arxiv.org/abs/2305.16264) — the effective-data formula and the ~4-epoch result.
- [DataDecide: How to Predict Best Pretraining Data with Small Experiments (Magnusson et al., 2025)](https://arxiv.org/abs/2504.11393) — how often small runs pick the right data, and which metrics to use.
- [2 OLMo 2 Furious (OLMo Team, 2024)](https://arxiv.org/abs/2501.00656) — Dolmino mid-training, microanneals and souping, with all the numbers.
- [Olmo 3 (Team Olmo, 2025)](https://arxiv.org/abs/2512.13961) — swarm-based constrained mixing and quality-aware upsampling.
- [How Learning Rate Decay Wastes Your Best Data in Curriculum-Based LLM Pretraining (Luo et al., 2025)](https://arxiv.org/abs/2511.18903) — why quality curricula fail under LR decay and how to fix it.
- [SmolLM3: smol, multilingual, long-context reasoner (Hugging Face, 2025)](https://huggingface.co/blog/smollm3) — a fully published three-stage mixture.
- [Beam Model Technical Report (Reflection, Nov 2026)](https://arxiv.org/abs/2611.26358) — the most complete 2026 data recipe: per-domain shares and epochs, and two-stage mid-training.
- [Generative Curriculum Learning (Jha et al., Dec 2026)](https://arxiv.org/abs/2612.04319) — why reordering a corpus is fragile, and how generated stages make curricula work.

## Key terms

- **Domain** — a slice of the corpus that gets one mixture weight.
- **Mixture weights** — the probabilities $w_k$ of sampling each domain; they sum to 1.
- **Epochs of a domain** — $e_k = w_k D / U_k$, how many times its unique tokens are seen.
- **Excess loss** — in DoReMi, the proxy's loss minus a reference model's loss on a domain, clipped at 0.
- **Group DRO** — distributionally robust optimization that minimizes the worst-case weighted loss over groups (domains).
- **RegMix** — mixture search by training many tiny models on random mixtures and regressing loss on weights.
- **Data mixing law** — a fitted function, $L_i = c_i + k_i \exp(\sum_j t_{ij} r_j)$, predicting loss from mixture proportions.
- **Proxy model** — a small model used to predict which data choices will work at full scale.
- **Microanneal** — a short annealing run from a partially trained checkpoint used to test a dataset.
- **Conditional mixing** — re-optimizing after a domain change by freezing the old mix as one virtual domain and searching over it plus the new domains (Olmix).
- **Quality-aware upsampling** — repeating documents more the higher their quality score, instead of a flat keep/drop cut.
- **Effective data** — $D'$, the number of fresh tokens that a repeated dataset is worth.
- **Upsampling** — giving a source a weight larger than its share of tokens, so it repeats.
- **Annealing (data sense)** — training during the LR decay on a mixture shifted toward the best data.
- **Mid-training** — an intermediate stage after the main pretraining phase with a specialized mixture (M14, D09).
- **Model souping** — averaging the weights of several runs that share a starting checkpoint.
- **Curriculum learning** — ordering training data by a notion of difficulty or quality instead of shuffling it.
