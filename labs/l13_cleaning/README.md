# L13 · Heuristic Text Cleaning and PII Scrubbing

## Goal

Build the rule-based filters that every pretraining pipeline runs on raw web text before any model-based scoring:

- Unicode normalization (NFKC, invisible characters, whitespace).
- Gopher quality rules: word count, mean word length, symbol ratio, bullet and ellipsis lines, alphabetic words, stop words.
- Gopher repetition rules: duplicate lines and paragraphs, top 2-4-gram coverage, duplicate 5-10-gram coverage.
- C4 line and page rules: terminal punctuation, 5-word lines, JavaScript and cookie-policy lines, `lorem ipsum`, `{`, the 3-sentence minimum.
- Regex redaction of e-mail addresses, IPv4 addresses and phone numbers.

At 15-20T tokens for a 30-40B model, these cheap rules remove a large part of raw Common Crawl before the expensive classifiers run.

## Read first

- **D03** — web data extraction and heuristic filtering.
- **D05** — PII, safety and toxicity filtering.

Papers: Gopher (Rae et al., 2021, arXiv:2112.11446, Appendix A.1.1) and C4 (Raffel et al., 2020, arXiv:1910.10683, Section 2.2).

## Steps

All work is in `labs/l13_cleaning/exercise.py`. The constants and the `split_*` / `_covered_chars` helpers are given.

1. `normalize_text`: CRLF to LF, NFKC, delete `Cf` and `Cc` characters (keep `\n`, `\t`), collapse spaces.
2. `gopher_quality_reasons`: compute the 7 statistics and return the names of the rules that fail.
3. `repetition_stats`: duplicate line and paragraph fractions, then the n-gram coverage numbers. Check the hand example in the docstring first.
4. `gopher_repetition_reasons`: compare each statistic with its threshold.
5. `c4_clean`: page rules, line rules, then the 3-sentence rule.
6. `redact_pii`: write three regexes. Make the negative cases in the tests pass too (`999.1.1.1`, a 14-digit card number).
7. `clean_document`: chain the pieces.

## Run

```bash
uv run pytest tests/labs/test_l13_cleaning.py -q                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l13_cleaning.py -q   # your attempt
```

## Stretch goals

- Run the pipeline on 1,000 documents from a public Common Crawl WET file and print the fraction removed by each rule. Which rule removes the most?
- Add the FineWeb extra rules (Penedo et al., 2024, arXiv:2406.17557): fraction of lines ending in punctuation, fraction of characters in duplicated lines, fraction of short lines.
- Make the Gopher rules language-aware: the stop-word rule fails on every non-English page. What would you use instead?
- Redact credit-card numbers, but only those that pass the Luhn checksum.
- Measure throughput (MB/s) and profile it. Which function is the bottleneck at 100 TB of text?
