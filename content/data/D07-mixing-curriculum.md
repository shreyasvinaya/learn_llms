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

times. $e_k$ is the number of **epochs** of domain $k$. If $e_k > 1$ you are repeating data; if $e_k < 1$ you are leaving data unused. Every mixing decision is a choice of $w$, and every choice of $w$ is also, silently, a choice of $e_k$ for each source. Keep both views in mind.

In practice the sampler draws each training sequence from domain $k$ with probability $w_k$ (or interleaves pre-shuffled shards in those ratios). The model never sees the labels; the weights only change the empirical distribution it is trained to model.

### Why the weights change the model

The loss you minimize is the expected next-token loss under the mixture,

$$
\mathcal{L}_{\text{train}}(\theta; w) = \sum_{k=1}^{K} w_k \, \mathbb{E}_{x \sim P_k}\big[\ell(\theta; x)\big],
$$

where $P_k$ is the distribution of documents in domain $k$ and $\ell$ is the per-token cross-entropy. What you care about is a different weighted sum: performance on your target tasks, which weight domains in their own way. Three effects make the choice of $w$ non-trivial.

1. **Finite capacity.** A 32B model cannot memorize 15T tokens. Tokens spent on one domain are tokens not spent on another, so the weights decide what the model gets good at. Upweighting web chat forums buys fluency in that register at the cost of, say, code.
2. **Transfer between domains.** Training on domain $j$ lowers the loss on domain $i$ by an amount that depends on the pair. Code and math transfer to reasoning benchmarks; general web text transfers to almost everything. Muennighoff et al. (2023) found that filling up to 50% of the data with code did not hurt natural-language tasks in their data-constrained setting, and acted like extra data. The data mixing law below makes transfer explicit with a matrix $t_{ij}$.
3. **Repetition.** If $U_k$ is small and $w_k$ large, $e_k$ explodes and the domain's tokens lose value (see "Repetition and upsampling"). This is the usual binding constraint for the best data.

Mental model: the mixture sets *what distribution the model learns*, filtering (D05) sets *what is in each domain*, and the schedule (below) sets *when* the model sees it.

### The size-proportional default and why it fails

The naive mixture is $w_k \propto U_k$: sample uniformly over all tokens. This reproduces the web's own distribution, which is dominated by a few kinds of content. Llama 3 (Meta, 2024) trained a classifier to categorize web content and used it "to downsample data categories that are over-represented on the web, for example, arts and entertainment." Small but valuable domains (math, textbooks, Wikipedia) get tiny weights under the proportional default, so the model sees them too rarely to learn them.

The opposite extreme, uniform weights $w_k = 1/K$, repeats small domains dozens of times. Real mixtures sit in between and are set by search or by experienced judgment. Temperature sampling, $w_k \propto U_k^{1/T}$ with $T > 1$, interpolates between the two and is the usual tool for many languages; see D06 for its use in multilingual data.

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

Two lines already break the rules of thumb you will learn below: top-decile web at 4.5 epochs and math at 5.6 epochs. You have three options: lower their weights (and accept less of what you want), find or make more such data (D06, D08), or move part of their weight into a late annealing stage where fewer total tokens are spent. Real teams do all three. Script this table for every candidate mixture: a mixture whose epochs you never computed is the most common silent bug.

## Mixture search methods

There is no closed-form best mixture. The methods below differ in what they optimize, what they need, and how much compute they spend. All of them run at small scale and transfer the result, which is why the next section on proxy pitfalls matters.

### Heuristics and one-at-a-time ablations

Most production mixtures start from heuristics:

- **Start near the natural distribution** of a strong, filtered web corpus, then upweight sources known to help (code, math, Wikipedia, textbooks) and downweight over-represented categories.
- **Ablate one source at a time.** Train a small model with source $j$ added or upweighted, compare against the baseline on a fixed eval suite, keep changes that help.
- **Anneal tests for small sources.** A small dataset (say 10B tokens) cannot move a 1T-token run, but it can move the last 40B tokens of one. Llama 3 judged small datasets by annealing a 50%-trained 8B model to learning rate 0 over 40B tokens with the new data at 30% weight and the default mix at 70%. OLMo 2 calls the same idea a *microanneal*; OLMo 3 standardized it as 5B tokens of the candidate plus 5B of web, compared against a 10B web-only anneal from the same checkpoint, so the gain over "just more web" is isolated. This is the cheapest reliable test for high-quality data and is covered under stage-wise mixtures.
- **Cap epochs** per source (see "Repetition and upsampling").

Heuristics are cheap and interpretable but do not explore interactions between sources; the automated methods add that.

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

Intuition: the minimax objective $\min_\theta \max_\alpha \sum_k \alpha_k [\mathcal{L}_k(\theta) - \mathcal{L}_k(\theta_{\text{ref}})]$ pushes weight to domains where the model still has learnable headroom. Subtracting the reference loss is the key trick. A domain with high entropy (random strings, noisy forums) has high loss for both models, so its excess loss is small and it is not upweighted. A domain where the model is behind what a model of its size *can* achieve gets more weight.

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

Limits you should know. The weights depend on the proxy: in the same paper, a 1B proxy put its largest weight on OpenWebText2 (0.33) instead of Pile-CC and gave a weaker 8B model than the 280M proxy did (the authors hypothesize that Group DRO optimizes worse at larger proxy scale). The objective is perplexity relative to a reference, not your downstream tasks. And it needs two training runs per mixture search.

### RegMix: mixture as regression

**RegMix** (Liu et al., 2024; ICLR 2025) treats mixture search as supervised learning:

1. Sample many mixtures $w^{(1)}, \dots, w^{(n)}$ from a Dirichlet distribution centered on the token distribution (scaled by factors from 0.1 to 5.0 so both sparse and near-uniform mixtures appear).
2. Train one tiny model per mixture. The paper used $n = 512$ models of 1M parameters, each on 1B tokens.
3. Fit a regressor $\hat{L}(w)$ from mixture to a target validation loss. LightGBM (gradient-boosted trees) beat ridge regression: rank correlation 97.12% vs 88.01% when predicting 1B-model rankings.
4. Score about a million random mixtures with $\hat L$ (under 10 CPU seconds), and average the top 100 predicted mixtures to get the final $w$.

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

The toy shows the real trap: with unconstrained search, the optimizer puts almost all weight on the most useful domain, ignoring that you only have so many unique tokens. Real use adds repetition constraints (OLMo 3 below).

### Data mixing laws

Ye et al. (2024) asked whether loss is a *predictable function* of the mixture, the way scaling laws make it a function of size. They found that the validation loss on domain $i$, as a function of training proportions $r_1, \dots, r_M$, fits

$$
L_i(r_{1 \ldots M}) = c_i + k_i \exp\Big(\sum_{j=1}^{M} t_{ij}\, r_j\Big),
$$

where $c_i$ is an irreducible loss, $k_i$ a scale, and $t_{ij}$ the transfer from training domain $j$ to validation domain $i$ (negative means $j$ helps $i$). The overall objective is a weighted sum of $L_i$ over the validation domains you care about.

The exponential form has a clean intuition. With one domain, $L = c + k e^{t r}$: as you add more of a helpful domain, loss falls toward $c$ with diminishing returns. The cross terms $t_{ij}$ let code reduce math loss, or web reduce everything.

To predict a large model, they nest three fits: (1) a power law in training steps, $L(S) = E_1 + B/S^{\beta}$, per small model and mixture, to extrapolate to the target number of steps $S$; (2) a power law in model size, $L(N) = E_2 + A/N^{\alpha}$, across 70M-410M models, to extrapolate to the target size $N$; (3) the mixing law over the extrapolated losses. Here $E_1, E_2$ are irreducible losses and $A, B, \alpha, \beta$ are fitted constants. On RedPajama this picked a mixture for a 1B model on 100B tokens that matched the default mixture trained 48% longer.

### Scale-aware and constrained mixing

Recent work refines these methods.

- **The optimum moves with scale.** AutoScale (Kang et al., 2024) found that mixtures that win at small budgets often lose their advantage at larger ones ("domain importance shifts with training scale") and extrapolates the optimum across budgets. Its direction is not the obvious one: as the token budget grew, sources with standardized formats that are usually called "high quality" (Wikipedia, arXiv) gave diminishing returns, while diverse web text (CommonCrawl, C4) kept lowering loss and took a larger share. Shukor et al. (2025, Apple) fit scaling laws with the domain weights as an explicit input, $L(N, D, h)$, so the optimal $h$ can be solved for any $(N, D)$. Do not guess which way the weights move with scale; fit it.
- **Data constraints must be in the optimization.** OLMo 3 (Ai2, 2025) ran a "swarm" of 30M-parameter proxies, each trained on 3B tokens, with mixtures sampled from a Dirichlet around the natural distribution, about 5 times as many runs as domains. They fit one regression per task from weights to bits-per-byte, then minimized average predicted bits-per-byte under a 6T-token budget *and* caps on how many times any domain may repeat (about 4-7 times). The 24 web topics from WebOrganizer were mixed this way.
- **Domains change during the project, so reuse old mixes.** Real pipelines add, split and fix sources for months. [Olmix](https://arxiv.org/abs/2602.12237) (Chen et al., Ai2, ICML 2026), the method behind OLMo 3, handles this with *conditional mixing*: freeze the already optimized mix, treat it as one virtual domain, and run a new, much smaller swarm over that virtual domain plus only the new or changed domains. Over five domain-set updates this matched full recomputation with 74% less compute. OLMo 3 built its final mix in three such rounds (web topics, then programming languages inside a fixed 25% code share, then PDF topics that arrived late).
- **Label once, mix by labels.** The 2025-2026 pattern is to tag every document once with topic and quality labels and define domains as label buckets, not as raw sources. OLMo 3 crossed 24 WebOrganizer topics with 20 quality buckets (480 subsets); Qwen3 labeled over 30T tokens for educational value, field, domain and safety and optimized the mixture at the instance level with small proxy models; Essential-Web v1.0 (2025) released 24T tokens with such labels. Re-mixing then means changing a metadata filter, not re-running a pipeline.

Default for a 30-40B project: labeled topic x quality buckets, a small-scale swarm, an optimizer constrained by $U_k$, conditional re-mixing when sources change, and a larger confirmation run.

## Small-scale proxy ablations and their pitfalls

### What a proxy can and cannot tell you

Every mixture method above trusts that "better at small scale" means "better at large scale." That is true more often than not, but not always. DataDecide (Magnusson et al., 2025) trained models up to 1B parameters on 25 corpora, up to 100B tokens each, with 3 seeds, and asked how well small runs predict the winner at 1B. Ranking corpora by a single 150M-parameter run got about 80% of pairwise comparisons right. None of 8 scaling-law extrapolation methods beat that simple baseline at equal compute. Using continuous likelihood metrics (for example the probability of the correct answer, or bits-per-byte) instead of accuracy made benchmarks such as MMLU, ARC, HellaSwag, MBPP and HumanEval more than 80% predictable with 0.01% of the compute.

So proxies work, with about one wrong call in five. Design your process so a wrong call is cheap to detect.

### The pitfalls

1. **Rank flips with scale.** The best mixture at 30M parameters is not always the best at 32B (AutoScale; DoReMi's own 280M vs 1B proxy disagreement). The shift can go either way: a tiny model may under-value a hard domain it cannot yet learn, and AutoScale found that "clean" sources such as Wikipedia lose value as the token budget grows.
2. **Noisy, saturated or flat benchmarks.** A 150M model scores near chance on MMLU (25% for 4 options). Differences of 0.5 points are noise. Use bits-per-byte or answer log-likelihood on held-out sets, and check seed variance by running 2-3 seeds of the baseline.
3. **Wrong token horizon.** A proxy trained on 3B tokens sees each source once; your 12T run repeats some of them 4-6 times. A proxy cannot feel repetition damage, so it will always say "more of the best data." Model repetition explicitly (caps, or the effective-data formula).
4. **Learning-rate schedule confounds.** Data seen during learning-rate decay has an outsized effect on the final model (next sections). Two proxies with different schedules, or a proxy evaluated mid-decay, can rank mixtures differently from the final run.
5. **Overfitting the eval suite.** If the target loss is a narrow validation set, the search will tune to it. RegMix's finding that broad web loss predicts downstream performance best is a warning against narrow targets. Keep a held-out eval suite that no search ever optimized.
6. **Contamination.** A source that contains benchmark questions will win every ablation. Decontaminate before you ablate (D13).
7. **Tokenizer and architecture mismatch.** Proxies should use the final tokenizer and architecture family; bits-per-byte (not per token) makes losses comparable across tokenizers.

### A protocol that holds up

For a 32B target, a sound procedure is:

- **Level 0, swarm:** 30M-150M models, 3-20B tokens each, 50-500 runs, continuous metrics. Fit a regression and optimize under per-source epoch caps.
- **Level 1, confirm:** 1-3B models on 50-100B tokens for the top 2-3 mixtures plus the baseline, 2 seeds. SmolLM3's team ran their mixture ablations on 3B models trained on 50-100B tokens.
- **Level 2, anneal tests:** for small high-quality sources, microanneals on a partially trained mid-size checkpoint (Llama 3: 8B model, 40B tokens, 30% new data).
- **Level 3, monitor:** in the real run, track per-domain validation losses. A WSD schedule (M12) lets you branch and anneal from intermediate checkpoints to check that the mixture is still working.

Budget a few percent of total compute for this. It is the cheapest insurance in the project.

## Repetition and upsampling

### Data-constrained scaling laws

Chinchilla-style laws (M12) assume every token is fresh. When you must repeat, how much is a repeated token worth? Muennighoff et al. (2023) trained more than 400 models from 10M to 9B parameters on up to 900B tokens, repeating data for up to 1,500 epochs. Their headline: with up to **about 4 epochs**, loss is nearly the same as with unique data at the same compute; beyond that, extra epochs are worth less and less, and eventually nothing.

They model this with **effective data** $D'$. Let $U_D$ be the unique tokens and $R_D$ the number of *repetitions* (epochs minus 1). Assume each additional repetition is worth a fraction $(1 - \delta)$ of the previous one. Summing the geometric series gives

$$
D' = U_D + U_D R_D^* \left(1 - e^{-R_D / R_D^*}\right),
$$

where $R_D^*$ is a fitted constant, about 15.4. Derivation sketch (the paper's appendix): the first pass is worth $U_D$ and the $r$-th repetition $U_D (1-\delta)^r$, so $D' = U_D + U_D \sum_{r=1}^{R_D} (1-\delta)^r = U_D + U_D \frac{1-\delta}{\delta}\big(1 - (1-\delta)^{R_D}\big)$ by the geometric series. Define $R_D^* = (1-\delta)/\delta$; for small $\delta$, $1/R_D^* \approx \delta$ and $(1-\delta)^{R_D} \approx e^{-\delta R_D} \approx e^{-R_D/R_D^*}$, which gives the formula above. The fit $R_D^* \approx 15.4$ means $\delta \approx 0.06$: each repetition is worth about 6% less than the one before.

Read the formula two ways:

- For small $R_D$, $1 - e^{-x} \approx x$, so $D' \approx U_D(1 + R_D) = $ total tokens seen. Repetition is nearly free.
- As $R_D \to \infty$, $D' \to U_D(1 + R_D^*) \approx 16.4\, U_D$. No amount of repetition gives you more than about 16 times the unique data. $R_D^*$ works like a decay constant: the $R_D^*$-th repetition is worth $e^{-1} \approx 37\%$ of a fresh token. The paper puts it as "meaningful gains" up to about 16 epochs, after which returns fall off fast.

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

Now the 32B example. Suppose you have 2T tokens of excellent data and want to train on 12T. Repeating the excellent data 6 times ($R_D = 5$) gives $D' = 2 \times (1 + 15.39(1 - e^{-5/15.39})) = 2 \times 5.27 = 10.5$T effective tokens, 88% of fresh-data value. Filling the remaining budget with lower-quality fresh tokens may or may not be better; that is exactly the quality vs. quantity trade-off.

Caveats. The fit is from models of at most 9B parameters on C4-like web text, repeating *the whole dataset*. In a mixture each domain repeats at its own rate $e_k$, and applying the law per domain is an approximation. Practitioners treat "about 4 epochs" as a safe default and go higher only with evidence.

### Upsampling high-quality data

**Upsampling** means giving a source more weight than its share of tokens, so $e_k > 1$ on purpose. The question is how far to push it. Three published data points span the range.

- **OLMo 3 quality-aware upsampling (2025).** Instead of keeping the top quartile of web data once, Ai2 defined an *upsampling curve* per topic: repeats as a function of quality percentile. In their example the bottom 40% is dropped and the top 5% is repeated 7 times, the "empirically determined" maximum. The curve's integral sets each topic's total tokens. The final Dolma 3 Mix was 5.93T tokens drawn from a 9.31T pool.
- **Phi-4 (Microsoft, 2024).** A 14B model trained on about 10T tokens used 40% synthetic data with only 290B unique tokens: 13.8 epochs. Web rewrites ran 5.2 epochs and raw web 1.2 epochs. They found more epochs over synthetic data beat adding fresh web tokens. Synthetic data appears to tolerate repetition better, perhaps because it is clean and diverse by construction (D08).
- **Muennighoff et al. (2023).** About 4 epochs is nearly free; around 16 epochs gains become small.

Why repetition hurts eventually: repeated tokens give diminishing new information, and large models start memorizing them, which shows up as a gap between training loss on repeated domains and held-out loss. Watch that gap per domain in your real run.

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

Modern runs use a warmup-stable-decay (WSD) or cosine learning-rate schedule (M12). During the high-LR stable phase, the model moves fast but noisily; during the decay to a small LR, the noise falls and the model settles into the minimum of the loss for the data it is currently seeing. A simple picture: with a large learning rate, the weights bounce around a valley of the loss at a height set by the gradient noise; lowering the LR lets them descend into the valley, and *the valley you descend into is the one shaped by the data in the decay phase*. So data seen during decay has an outsized effect on the final model.

This is why every 2024-2026 recipe in this lesson has at least two data stages:

1. **Stable phase (most tokens):** a broad, diverse mixture that teaches language and world knowledge.
2. **Annealing or mid-training phase:** the LR decays to near zero while the mixture shifts to the best data: top-quality web, math, code, instruction-like and reasoning data. Its length varies widely: the high-quality data phase is the last 6% of tokens for Nemotron 3 Nano (inside an LR decay over the last 20%), 5-10% of FLOPs for OLMo 2, about 14% for Qwen3's reasoning stage (5T of 36T), and 32% for MiniMax-M2 (table below). Blakeney et al. found 10-20% best in their 7B study.

MiniCPM (2024) popularized the WSD schedule for small models, partly because a stable phase lets you branch off several decays with different data. Blakeney et al. (Databricks, 2024) measured the effect cleanly: on a 7B model trained for 1T tokens, upsampling domain data during the last 10-20% of training improved MMLU by up to 6.90 points, GSM8K by up to 8.26 and HumanEval by up to 6.17 over the base mixture. Mid-training as a whole, including long-context extension, is the topic of M14 and D09; here we focus on the mixture.

### Llama 3

Llama 3 (Meta, 2024) set its stable mixture with knowledge classification and scaling-law experiments, ending at roughly 50% general knowledge, 25% math and reasoning, 17% code and 8% multilingual tokens. Two annealing uses stand out:

- **As an evaluation tool:** anneal a 50%-trained 8B model linearly to LR 0 over 40B tokens, with the candidate dataset at 30% weight, to measure its value.
- **As the final stage:** upsample very high-quality sources at the end, and anneal to LR 0 over the last 40M tokens while keeping 128K context; then average checkpoints from the annealing phase (Polyak averaging).

They also reported that annealing on GSM8K and MATH training sets raised the 8B model's validation scores by 24.0% and 6.4%, but gave negligible gains at 405B. Annealing gains shrink as the model gets stronger. A 32B model is in between: expect real but smaller gains than at 8B.

### OLMo 2

OLMo 2 (Ai2, 2024-2025) publishes every number:

- **Stage 1:** OLMo 2 Mix 1124, about 3.9T tokens, more than 95% web-derived. The 32B model trained on 6.06T tokens in this stage.
- **Stage 2 (mid-training):** Dolmino Mix 1124, with high-quality web (largely DCLM-Baseline top 7% and FineWeb-Edu filtered), plus decontaminated math (including synthetic TinyGSM-MIND rewrites and MathCoder2), Q&A and instruction data. The LR decays linearly to zero. This stage is 5-10% of training FLOPs.
- **Souping:** the 7B model annealed three times on 50B tokens with different data orders and averaged the three; the 13B and 32B models used three 100B-token anneals plus one 300B-token anneal and averaged all four.
- **Microanneals:** short anneals (under 10B tokens) of the pretrained 7B checkpoint on roughly equal parts candidate data and web data, LR to zero. About 200M math tokens at 35% of the mix lifted a 200-question GSM8K dev subset from 28.5 to 63.5. All 19 microanneals cost 130B tokens in total.

The effect of stage 2 is large: the 7B model's average rose by 10.6 points, and GSM8K went from 24.1 to 67.5 (7B) and 37.3 to 75.1 (13B).

### SmolLM3

SmolLM3 (Hugging Face, 2025) is a 3B model trained on about 11T tokens in three stages, with math and code rising as web falls:

| Stage | Tokens | Web | Code | Math | What changes |
|---|---|---|---|---|---|
| 1 (stable) | 0 → 8T | 85% (12% multilingual) | 12% | 3% | FineWeb-Edu, DCLM, FineWeb2; FineMath3+, InfiWebMath3+ |
| 2 (stable) | 8T → 10T | 75% | 15% | 10% | adds Stack-Edu, FineMath4+, InfiWebMath4+, MegaMath |
| 3 (decay) | 10T → 11.1T | 63% | 24% | 13% | upsampled high-quality code; adds instruction and reasoning data (OpenMathReasoning) |

It then ran 100B tokens of long-context training (4K to 32K, then 32K to 64K) and a reasoning mid-training stage on a 35B-token dataset for 4 epochs. Note the pattern: the *highest-quality* versions of math (FineMath4+) are held back for later stages, where they are both upweighted and seen during decay.

### Schedules compared (2025-2026)

Recent reports differ in detail but share one shape. The table lists what each disclosed; "not disclosed" means the report does not give it.

| Model (lab, report date) | Pretraining tokens | Stages and switch points | Mixing control worth copying |
|---|---|---|---|
| [Qwen3](https://arxiv.org/abs/2505.09388) (Alibaba, May 2025) | 36T, 119 languages | S1: over 30T general at 4K context; S2: about 5T with more STEM, code, reasoning and synthetic data and a faster LR decay; S3: hundreds of billions of tokens at 32K | Over 30T tokens labeled (educational value, field, domain, safety); instance-level mixture tuned with small proxy models |
| SmolLM3 (Hugging Face, Jul 2025) | 11.2T | 0-8T, 8-10T, then 10-11.1T decay; code + math rise from 15% to 37% | Best versions of a source (FineMath4+) held back for later stages |
| [OLMo 3](https://arxiv.org/abs/2512.13961) (Ai2, Nov 2025) | Dolma 3 Mix of 5.93T (the 32B run stopped at 5.5T), then 100B mid-training (Dolmino), then 50-100B long-context (Longmino) | Separate pretraining, mid-training and long-context mixes | Swarm + conditional mixing over the 24 web topics (and code, PDFs); quality-aware upsampling over 20 quality tiers per topic (480 buckets), capped at 7x; mid-training sources chosen by microanneals |
| [Nemotron 3 Nano](https://arxiv.org/abs/2512.20848) (NVIDIA, Dec 2025) | 25T | Phase 1: 23.5T diverse data; Phase 2: 1.5T high-quality data, switching at 94% of training; WSD with LR decay over the last 20% (5T) | A clean two-phase "broad, then best" schedule; the data switch need not coincide with the start of LR decay |
| [Kimi K2.5](https://arxiv.org/abs/2602.02276) (Moonshot, Feb 2026) | about 15T vision-text tokens on top of Kimi K2 | Constant vision:text ratio through training | Text recipe adds unique tokens, raises code weight and caps the maximum epochs per data source |
| [MiniMax-M2](https://arxiv.org/abs/2605.26494) (MiniMax, May 2026) | 29.2T | 19.9T at constant LR, then a 9.3T decay phase (32% of tokens) that includes long-context data | Code, math and STEM upsampled well above their natural share |
| [DeepSeek-V4](https://arxiv.org/abs/2606.19348) (DeepSeek, Apr 2026, preview) | 32T (Flash), 33T (Pro) | Proportions not disclosed; agentic coding data added in mid-training | Templated and batched auto-generated web pages filtered out; more long documents (papers, reports) |

The 2026 consensus in one line: **label everything, mix by labels with proxy-model search under per-source epoch caps, then anneal on upsampled high-quality data.** What still varies is the length of the final phase: Nemotron 3 Nano gives its high-quality data the last 6% of tokens (and decays the LR over the last 20%), while MiniMax-M2 decays over 32% of tokens; with WSD you can test several lengths by branching from one stable-phase checkpoint.

### Worked example: a stage plan for 32B

For a 32B dense model with a 12T-token budget:

- **Stage 1 (0 → 10.8T, 90%):** broad mixture, every source capped at 4 epochs over the whole run. Top-decile web and math partly held back.
- **Stage 2 (10.8T → 11.8T, about 8%):** LR decays to zero; high-quality web 40%, math 20%, code 25%, instruction-like and reasoning data 10%, multilingual 5%. Run 2-3 anneals with different seeds or data orders and average them (OLMo 2 souping).
- **Stage 3 (11.8T → 12T):** long-context extension at low LR (D09, M08).

Check the epoch arithmetic across *all* stages: math at 20% of 1T is 200B tokens; if you have 150B unique math tokens and already used 300B in stage 1, the total is $500/150 = 3.3$ epochs. Fine. Then microanneal each new stage-2 source before committing.

## Curriculum learning: what works and what does not

### Classic curricula: mostly no gain

**Curriculum learning** (Bengio et al., 2009) orders examples from easy to hard. It is intuitive (humans learn this way) and it fails surprisingly often for LLM pretraining. Campos (2021) tried several linguistically motivated curricula and wrote: "we do not find compelling evidence that curriculum learning methods improve language model training." Three reasons:

- **The model is not a student with a fixed attention span.** A large model learns many skills in parallel from shuffled data; "easy first" only delays exposure to the hard data the model can already start learning.
- **"Difficulty" is hard to define.** Perplexity under a small model, length, reading level and classifier quality scores disagree. Low-perplexity text is often boilerplate.
- **Shuffled i.i.d. data is a strong baseline.** Stochastic gradient descent assumes it; ordered data adds a slowly drifting distribution and the risk of forgetting early data.

### The interaction with learning-rate decay

The most useful 2025 result explains *why* quality-ordered curricula often disappoint. Luo et al. (2025) trained 1.5B models on 30B tokens with data sorted by ascending quality. Under a constant LR, the curriculum clearly beat random shuffling. Under a standard decay schedule, the advantage mostly vanished. The cause: the best data arrives last, exactly when the LR is smallest, so each high-quality token moves the weights very little. They proposed a milder decay (final LR only moderately below the peak) and replacing decay with averaging of the final checkpoints. Together these gave a 1.64% average benchmark gain over random shuffling.

The practical reading: data order and LR schedule are one design decision, not two. Putting your best data in the decay phase helps (Llama 3, OLMo 2, SmolLM3) because you *also* upweight it and because the decay specializes the model to it. Sorting *all* data by quality inside a single cosine run mostly does not.

### What works

- **Coarse stage-wise mixtures** with an annealing stage (above): the curriculum every frontier lab uses.
- **Short-to-long sequence length.** Train most tokens at short context and grow it in steps: classically 4K-8K with a late extension, while DeepSeek-V4 (2026) grows 4K → 16K → 64K → 1M inside pretraining (M08, D09). Li et al. (2022) found sequence-length warmup also stabilizes training (GPT-2 with an 8 times larger batch and 4 times larger LR).
- **Checkpoint averaging during or instead of decay** (OLMo 2 souping, Llama 3 Polyak averaging, Luo et al.'s curriculum model averaging).
- **Holding back the best version of a source.** Train on FineMath3+ early and FineMath4+ late (SmolLM3), so that the best tokens are fresh when they matter most.

What does not reliably work: fine-grained easy-to-hard ordering, perplexity-sorted curricula under cosine decay, and curricula that drop a domain for a long period (forgetting). Compare any curriculum against the same data shuffled *with the same schedule*, and against shuffled data plus an annealing stage.

## How frontier labs do it

See also the table in "Schedules compared (2025-2026)". The points to copy, oldest first:

- **Llama 3 (Meta, 2024):** classifier-based downsampling of over-represented web categories; 50/25/17/8 general/math-reasoning/code/multilingual; anneal tests for small datasets; final anneal plus checkpoint averaging.
- **DeepSeek-V3 (December 2024):** 14.8T tokens with a higher share of math and code than V2 and wider multilingual coverage. **DeepSeek-V4 (2026)** builds its 32-33T tokens on that corpus, filters templated and auto-generated web pages, adds long documents and moves agentic coding data into mid-training; it does not disclose proportions.
- **OLMo 2 (Ai2, 2024-2025):** Dolmino mid-training at 5-10% of FLOPs with LR to zero; three or four anneals averaged ("souping"); microanneals to choose sources.
- **Kimi K2 (Moonshot, 2025):** rephrased high-quality data instead of raw repetition to stretch scarce tokens (D08). **Kimi K2.5 (2026)** makes "controlling maximum epochs per data source" an explicit recipe item.
- **Qwen3 (2025) and Qwen3-Next (September 2025):** Qwen3 mixes at the instance level from labels on over 30T tokens; Qwen3-Next trained on a uniformly sampled 15T subset of that 36T corpus. A labeled, mixed corpus can be reused for a new architecture by subsampling, which keeps its proportions.
- **OLMo 3 (Ai2, November 2025):** the most complete open recipe: 30M-parameter swarm with per-task bits-per-byte regressions, repetition caps of about 4-7 in the optimizer, conditional mixing (Olmix) as sources changed, 480 topic x quality buckets with quality-aware upsampling, and microanneals for the 100B-token mid-training mix.
- **Nemotron 3 Nano (NVIDIA, December 2025) and MiniMax-M2 (released October 2025, report May 2026):** the two ends of final-phase length: Nemotron switches to high-quality data for the last 6% of 25T tokens (LR decay over the last 20%); MiniMax-M2 spends 9.3T of 29.2T tokens (32%) in its decay phase.

## Common mistakes and misconceptions

- **"Mix sources in proportion to their size."** → The web's natural distribution over-represents some content and starves small, valuable domains. Start near it, then deliberately reweight.
- **"The mixture optimizer found the best mixture, so use it as is."** → Unconstrained optimizers pile weight onto the best domain. Always add per-source epoch caps from $U_k$ and the token budget.
- **"A small-scale win will hold at 32B."** → About one in five pairwise calls flips even from 150M to 1B (DataDecide), and optimal weights shift with scale. Confirm at a larger scale and keep a held-out eval suite.
- **"Never repeat data."** → Up to about 4 epochs is nearly as good as fresh data, and high-quality or synthetic data can be repeated more (OLMo 3 caps at 7, Phi-4 used 13.8 on synthetic). Repeating good data often beats adding bad data.
- **"Repetition is free, so repeat the best data 30 times."** → Effective data saturates at about $16.4\,U_D$; at 40 epochs the average token seen is worth about 38% of a fresh one (the 40th pass itself only about 8%), and memorization rises.
- **"Sort data from easy to hard and the model learns faster."** → Fine-grained curricula rarely help LLMs, and quality-ascending order fights LR decay. What works is coarse stages plus an annealing phase, or a milder decay with checkpoint averaging.
- **"Annealing on benchmark-like data is a free win."** → Gains shrink with scale (negligible at 405B for Llama 3) and annealing on benchmark training sets risks contamination. Decontaminate and measure on held-out tasks.
- **"Evaluate a 10B-token dataset by adding it to a 1T-token run."** → Its effect is invisible at that dilution. Use a microanneal: a partially trained checkpoint, LR decayed to zero, the candidate at about 30% weight.

## Read more

- [DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining (Xie et al., 2023)](https://arxiv.org/abs/2305.10429) — the minimax reweighting algorithm with a small proxy; read Algorithm 1 and the proxy-size ablation.
- [RegMix: Data Mixture as Regression for Language Model Pre-training (Liu et al., 2024)](https://arxiv.org/abs/2407.01492) — 512 tiny proxies plus a regressor; the simplest strong method.
- [Data Mixing Laws (Ye et al., 2024)](https://arxiv.org/abs/2403.16952) — the exponential mixing law and how to nest it with step and size laws.
- [Scaling Laws for Optimal Data Mixtures (Shukor et al., 2025)](https://arxiv.org/abs/2507.09404) — scaling laws with domain weights as an input, for any $(N, D)$.
- [Scaling Data-Constrained Language Models (Muennighoff et al., 2023)](https://arxiv.org/abs/2305.16264) — the effective-data formula and the ~4-epoch result.
- [DataDecide: How to Predict Best Pretraining Data with Small Experiments (Magnusson et al., 2025)](https://arxiv.org/abs/2504.11393) — how often small runs pick the right data, and which metrics to use.
- [Does your data spark joy? Domain upsampling at the end of training (Blakeney et al., 2024)](https://arxiv.org/abs/2406.03476) — clean measurement of end-of-training upsampling.
- [2 OLMo 2 Furious (OLMo Team, 2024)](https://arxiv.org/abs/2501.00656) — Dolmino mid-training, microanneals and souping, with all the numbers.
- [Olmo 3 (Team Olmo, 2025)](https://arxiv.org/abs/2512.13961) — swarm-based constrained mixing and quality-aware upsampling.
- [How Learning Rate Decay Wastes Your Best Data in Curriculum-Based LLM Pretraining (Luo et al., 2025)](https://arxiv.org/abs/2511.18903) — why quality curricula fail under LR decay and how to fix it.
- [SmolLM3: smol, multilingual, long-context reasoner (Hugging Face, 2025)](https://huggingface.co/blog/smollm3) — a fully published three-stage mixture.
- [The Llama 3 Herd of Models (Meta, 2024)](https://arxiv.org/abs/2407.21783) — Section 3.1 on data mix and annealing.

## Key terms

- **Domain** — a slice of the corpus (source or content category) that gets one mixture weight.
- **Mixture weights** — the probabilities $w_k$ of sampling each domain; they sum to 1.
- **Epochs of a domain** — $e_k = w_k D / U_k$, how many times its unique tokens are seen.
- **Excess loss** — in DoReMi, the proxy's loss minus a reference model's loss on a domain, clipped at 0.
- **Group DRO** — distributionally robust optimization that minimizes the worst-case weighted loss over groups (domains).
- **RegMix** — mixture search by training many tiny models on random mixtures and regressing loss on weights.
- **Data mixing law** — a fitted function, $L_i = c_i + k_i \exp(\sum_j t_{ij} r_j)$, predicting loss from mixture proportions.
- **Proxy model** — a small model used to predict which data choices will work at full scale.
- **Microanneal** — a short annealing run from a partially trained checkpoint used to test a dataset.
- **Conditional mixing** — re-optimizing a mixture after a domain change by freezing the old mix as one virtual domain and searching only over it plus the new or changed domains (Olmix, OLMo 3).
- **Quality-aware upsampling** — repeating documents more the higher their quality score (for example top 5% x7, bottom 40% dropped) instead of a flat keep/drop cut.
- **Effective data** — $D'$, the number of fresh tokens that a repeated dataset is worth.
- **Upsampling** — giving a source a weight larger than its share of tokens, so it repeats.
- **Annealing (data sense)** — training during the LR decay on a mixture shifted toward the best data.
- **Mid-training** — an intermediate stage after the main pretraining phase with a specialized mixture (M14, D09).
- **Model souping** — averaging the weights of several runs that share a starting checkpoint.
- **Curriculum learning** — ordering training data by a notion of difficulty or quality instead of shuffling it.
