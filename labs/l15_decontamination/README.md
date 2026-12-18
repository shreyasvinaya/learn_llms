# L15 · Benchmark Decontamination

## Goal

Make sure your evaluation numbers measure generalization, not memorization. Build:

- a token normalizer (NFKC, casefold, punctuation-free word tokens);
- an n-gram index over benchmark items (13-grams as in GPT-3), with pruning of template n-grams shared by many items;
- an overlap detector that gives, for each training document, the fraction of each item's n-grams it contains;
- a decontamination pass that drops contaminated documents and writes a removal report (doc to items, item to docs).

Tests plant benchmark items into a synthetic corpus (with changed case and punctuation, and as partial leaks) and check that you find exactly those.

## Read first

- **D13** — benchmark contamination and decontamination.

References: GPT-3 (Brown et al., 2020, arXiv:2005.14165, Appendix C) and Llama 2 (Touvron et al., 2023, arXiv:2307.09288, Appendix A.6).

## Steps

All work is in `labs/l15_decontamination/exercise.py`. `ngrams`, `BenchmarkIndex` and `RemovalReport` are given.

1. `normalize_tokens`: one `re.findall` after NFKC and `casefold`.
2. `build_index`: index the n-grams of every item; items shorter than `n` use one shorter n-gram; prune frequent n-grams before you count `item_sizes`.
3. `find_overlaps`: slide windows of every indexed length over the document; count distinct matches per item.
4. `decontaminate`: apply `min_overlap`, split kept and removed docs, fill the report.

## Run

```bash
uv run pytest tests/labs/test_l15_decontamination.py -q                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l15_decontamination.py -q   # your attempt
```

## Stretch goals

- Choose `n` per benchmark as GPT-3 did: the 5th percentile of item length in tokens, clamped to [8, 13].
- Instead of dropping whole documents, do what GPT-3 did (Appendix C): remove each matched 13-gram together with a 200-character window around it, discard pieces shorter than 200 characters, and drop the document only if it splits into more than 10 pieces.
- Go the other way: label benchmark items "clean" or "dirty" from the report, then compare model accuracy on the two subsets (Llama 2 style).
- Replace the Python `dict` index with a Bloom filter of n-gram hashes and measure memory use for 100k items.
- Think about paraphrased and translated leaks: n-gram overlap misses them. What would catch them, and at what cost?
