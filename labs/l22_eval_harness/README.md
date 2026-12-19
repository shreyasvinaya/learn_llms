# L22 · Build an Evaluation Harness

## Goal

Build the core of an eval harness and see, with numbers, how each part can fool you. All on CPU, in about one second.

You build five parts and one report:

1. **Multiple-choice scoring by log-likelihood.** Score each answer option by the log-probability the model gives it. Use three normalizations: the total (`sum`, the `acc` of lm-evaluation-harness), the mean per token (`mean_token`), and the mean per character (`per_char`, the harness's `acc_norm`).
2. **pass@k.** The unbiased estimator from `n` samples with `c` correct (Chen et al. 2021), and pass^k (all `k` tries correct).
3. **Error bars.** The standard error, a percentile bootstrap confidence interval (CI), and a paired bootstrap for the difference between two models on the same items.
4. **Prompt-format sensitivity.** The same items under six prompt templates. Report the mean, min, max and spread of accuracy.
5. **Contamination.** Word 13-gram overlap between eval items and a training corpus.
6. **`report()`** (open-ended): one table that puts all of this together.

The "model" is a small character n-gram language model (`CharNGramLM`, given). It is fit on a tiny corpus. Some eval items were leaked into that corpus on purpose. The model memorizes them, so you can watch contamination inflate a score.

## Read first

- **M21** · Evaluation, Analysis and Safety: cloze vs multiple-choice formats, the standard error of a benchmark score, pass@k.
- **D13** · Evaluation Data and Decontamination: 13-gram decontamination, standard errors and paired comparisons.

Sources: [Multiple Choice Normalization in LM Evaluation](https://blog.eleuther.ai/multiple-choice-normalization/) (EleutherAI), [OLMES](https://arxiv.org/abs/2406.08446), [Codex / HumanEval](https://arxiv.org/abs/2107.03374) (Appendix A), [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640), [prompt-format sensitivity](https://arxiv.org/abs/2310.11324), [GPT-3](https://arxiv.org/abs/2005.14165) (Appendix C).

## Files

- `labs/l22_eval_harness/exercise.py`: your file. Fill in every function that raises `NotImplementedError`.
- `labs/l22_eval_harness/solution.py`: the reference.
- `labs/l22_eval_harness/data.py`: 24 toy items and the toy corpus.
- `tests/labs/test_l22_eval_harness.py`: the tests.

Given in `exercise.py`: `tokenize`, `CharNGramLM`, `MCItem`, `PromptTemplate` (with `render`), `DEFAULT_TEMPLATES`, `normalize_words`, `ngrams`, `format_table`, `mc_accuracy`, and the result dataclasses.

A **scorer** is any function `scorer(context, continuation) -> list[float]`. It returns one log-prob (natural log) per token of the continuation. `CharNGramLM` is a scorer. Its tokens are words with their leading space, so tokens and characters are different units.

## Steps

1. `mc_scores`, `mc_predict`, `mc_correct`. Score each continuation three ways, pick the best, mark each item right or wrong.
2. `pass_at_k`, `pass_hat_k`. Check your inputs (`0 <= c <= n`, `1 <= k <= n`, else `ValueError`).
3. `standard_error`, `bootstrap_ci`, `bootstrap_diff_ci`. Use `np.random.default_rng(seed)` so results repeat.
4. `format_sensitivity`. Template names must be distinct (else `ValueError`).
5. `contamination`. Normalize with `normalize_words`. N-grams never cross a document border.
6. `report`. One row per method in `METHODS`, with at least the keys in `REPORT_FIELDS`. You choose how to turn an item into text for the contamination check, and you may add more columns. The tests check that the numbers agree with each other: for example, `se` matches `accuracy`, the CI contains `accuracy`, and the clean and dirty accuracies average back to `accuracy`.

Then run the demo:

```bash
uv run --frozen python -m labs.l22_eval_harness.solution
```

Look at three things in the table. `sum` is below `per_char`: that is length bias. The `mcf_*` templates score exactly 0.25: the tiny model picks the same letter every time, and the right answers are spread evenly over A-D. It cannot map answers to letters. With `per_char`, `accuracy_dirty` is 1.0 against 0.438 for clean items: that is contamination.

## Run

```bash
uv run --frozen pytest tests/labs/test_l22_eval_harness.py -q                       # reference
LAB_TARGET=exercise uv run --frozen pytest tests/labs/test_l22_eval_harness.py -q   # your attempt
```

## Hints

Open these only when you need them.

<details>
<summary>1. Multiple-choice scores</summary>

For a continuation with token log-probs `l_1..l_T` and `C = len(continuation.lstrip())` characters (the option text without its leading space):

- `sum = l_1 + ... + l_T`
- `mean_token = sum / T`
- `per_char = sum / C`

`int(np.argmax(scores))` returns the lowest index on ties. This is what lm-evaluation-harness does for `acc_norm`: it scores `" " + choice` but divides by `len(choice)`. The space is still scored, as part of the first token.
</details>

<details>
<summary>2. pass@k without overflow</summary>

If `n - c < k`, every set of `k` samples contains a correct one, so return `1.0`. Otherwise use

```
C(n-c, k) / C(n, k) = prod_{i = n-c+1}^{n} (1 - k / i)
```

In numpy: `1 - np.prod(1 - k / np.arange(n - c + 1, n + 1))`. This is the form in Appendix A of the Codex paper.

For pass^k: `C(c, k) / C(n, k) = prod_{i=0}^{k-1} (c - i) / (n - i)`, and `0` when `c < k`.
</details>

<details>
<summary>3. Standard error and bootstrap</summary>

- `SE = sqrt(p * (1 - p) / n)`.
- Bootstrap: `idx = rng.integers(0, n, size=(n_boot, n))`, then `means = x[idx].mean(axis=1)`, then `np.quantile(means, [alpha / 2, 1 - alpha / 2])`.
- Paired difference: resample with ONE index array, `(b - a)[idx].mean(axis=1)`.
- Unpaired difference: draw one index array for `a` and another for `b`, then subtract the means.

Why pairing helps: items that both models get right (or both get wrong) give `b - a = 0` in every resample, so they add no noise.
</details>

<details>
<summary>4. Format sensitivity</summary>

Call `mc_accuracy(scorer, items, method, template)` for each template. Then `spread = max - min`.
</details>

<details>
<summary>5. Contamination</summary>

For each item: `words = normalize_words(text)`, `G = ngrams(words, min(n, len(words)))`. An item with no words has overlap 0. Collect the n-grams of each corpus document (for every n-gram length the items need), and keep the ones that are in some item's `G`. Then

```
overlap(item) = |G ∩ found| / |G|
```

An item is contaminated when `overlap > 0` and `overlap >= min_overlap`.
</details>

<details>
<summary>6. Report</summary>

Compute `correct = mc_correct(scorer, items, method, templates[0])` once per method. Then `accuracy = correct.mean()`, the SE, and `bootstrap_ci(correct)`. For contamination, `question + " " + correct option` is a good item text. Use a boolean mask of dirty items to split `correct`. Use `math.nan` for an empty subset.
</details>

## Stretch goals

- **Remove the leaks.** Fit `CharNGramLM(builtin_corpus()[:5])`, which drops the eight planted documents. Expected: `per_char` cloze accuracy on the eight `leak*` items falls from **1.00 to 0.375** (3 of 8), and on all 24 items from **0.625 to 0.417**.
- **Unconditional normalization (PMI).** Score each option by `log P(option | prompt) - log P(option | "Answer:")`. Expected on the built-in items with the cloze template: **0.25**. Why does it not help this tiny model?
- **Size an eval set.** Use D13's power formula with `omega^2 = 1/9`, `delta = 0.03`, `alpha = 0.05` and 80% power. Expected: about **968** items. Then simulate two models with that many items and check how often your paired bootstrap CI excludes 0.
- **Clustered items.** Group items in clusters of 5 that share difficulty, and resample whole clusters. Compare the CI width with the item-level bootstrap.
