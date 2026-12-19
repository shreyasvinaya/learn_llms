# D06 · Code, Math and Multilingual Data

> A 30-40B model that can code, do math and work outside English needs data that the generic web pipeline (D02-D05) mangles or ignores: code has licenses and repositories, math lives in LaTeX that HTML extractors destroy, and most languages are a rounding error in Common Crawl; this lesson shows how frontier teams build each source and how much of each to put in the mix.

## Learning goals

- You can describe how The Stack v2 was built (Software Heritage source, license classification, opt-outs, near-dedup, code-specific quality filters, issues, PRs, notebooks) and what The Stack v3 (2026) changed.
- You can explain repository-level ordering (random concatenation vs dependency-sorted) and why it matters for long-context code ability.
- You can explain why math disappears in standard web extraction and how OpenWebMath, FineMath, MegaMath and Nemotron-CC-Math recover it, including math classifiers and DeepSeekMath's recall loop.
- You can compute language sampling weights with temperature sampling $q_i \propto p_i^{\alpha}$, compute the resulting epochs per language, and explain how UniMax caps them.
- You can explain the curse of multilinguality and how FineWeb2 adapts filtering per language.
- You can choose code and math shares for a 30-40B model from published mixes (Llama 3, SmolLM3, OLMo 3) and the evidence that code helps reasoning.

## Watch first

- **Core:** [Smol Training Playbook](https://www.youtube.com/watch?v=y9zOZHXo0eE) — Loubna Ben Allal at GPU MODE, ~86 min. Watch for how SmolLM3's web / code / math / multilingual shares were chosen with ablations and changed across training stages.
- [Stanford CS25: V4 I Behind the Scenes of LLM Pre-training: StarCoder Use Case](https://www.youtube.com/watch?v=jm2hyJLFfN8) — Loubna Ben Allal (Hugging Face), Stanford Online, ~62 min. Watch the StarCoder part: how The Stack was sourced, license and opt-out handling, PII redaction and how a code model's data differs from a general model's.
- [[GRPO Explained] DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://www.youtube.com/watch?v=bAWV_yrqx4w) — Yannic Kilcher, ~69 min. Watch the first part on the iterative fastText recall loop that built the 120B-token DeepSeekMath Corpus from Common Crawl; skip GRPO for now (see M17).
- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 13: Data 1](https://www.youtube.com/watch?v=WePxmeXU1xg) — Stanford Online (Percy Liang), ~79 min. Watch the tour of data sources: GitHub and The Stack, arXiv, Stack Exchange and books, with their licensing issues.

## Why these domains need their own pipelines

The web pipeline from D02-D05 was tuned on English prose. Apply it to the three domains in this lesson and each one breaks in its own way:

- **Code**: HTML extractors and prose heuristics are the wrong tools. Code comes from version control, has licenses attached, is organized in repositories (files depend on each other), and has quality signals that prose does not (auto-generated files, minified code, data blobs).
- **Math**: the useful part of a math page is its notation, and notation is rendered by MathJax, KaTeX, MathML or images. A text extractor keeps the words and drops or garbles the equations. Prose filters then delete what is left: FineWeb's C4 filter drops pages containing `{`, which removes pages with LaTeX source (the FineMath dataset card points this out).
- **Multilingual**: language ID, stop-word lists, heuristic thresholds and quality classifiers were all calibrated on English. Applied unchanged to Thai or Swahili, they keep junk or delete everything. And the volume is skewed: English dominates Common Crawl, so you must decide how much to upsample the rest.

The payoff is large: code and math improve general reasoning too (see the last section), and a multilingual mix is the difference between a model for 1 language and one for 100+.

## Code data

### Where code comes from: The Stack v2

**The Stack v2** (Lozhkov et al., 2024, BigCode) was the reference open code corpus until 2026 and is the data behind StarCoder2. Its construction is a template for any code pipeline:

1. **Source**: the **Software Heritage** archive (a nonprofit archive of public version-control history), graph version of 2023-09-06. For each repository, take the latest revision of the main branch; deduplicate repositories by directory content hash.
2. **Language detection**: `go-enry` (based on GitHub's `linguist`) found 658 languages; after manual review 619 were kept, and 130 of about 1,000 inspected file extensions were excluded.
3. **Size**: The full Stack v2 is 67.5 TB in over 3B files (658 languages); the deduplicated version is 32.1 TB (dataset card). The training sets are much smaller: `the-stack-v2-train-smol` is 525.5B tokens (for the 3B and 7B models) and `the-stack-v2-train-full` is 775.5B tokens (for the 15B model). With extra sources, StarCoder2-15B saw about 913B unique tokens and trained for over 4T tokens.

### The Stack v3 (2026): the new default

**The Stack v3** ([Hugging Face, July 2026](https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train)) replaces v2. What changed:

- **Source**: a fresh crawl of GitHub default branches (repository list from GH Archive and Software Heritage), finished 7 August 2025, about two years newer than v2, with file contents inline.
- **Scale**: `stack-v3-train` has about **3.6T tokens** from 173M repositories in 713 languages, about 4.6x v2's 775.5B-token `train-full`. Each row is a whole repository, ready for repository-level packing.
- **Dedup**: MinHash (256 permutations, 5-grams, Jaccard ≥ 0.7) runs across all languages at once, and every candidate pair is checked against its Jaccard estimate, so LSH false positives do not merge clusters.

License policy (permissive and unlicensed kept), quality heuristics and StarPII redaction follow v2. Two warnings from the card. Its v3.1 changelog removed exact-duplicate files that a partitioning bug had let in, which cut the train set from 4.9T to 3.6T tokens: recount unique tokens after every pipeline change (D04). And v3 is code and Jupyter notebooks only, with no issues, PRs, Kaggle notebooks or docs, so you must add those yourself.

### License filtering and opt-outs

Code is copyrighted, and its license says what others may do with it. The Stack v2 classified each file:

- Repository-level licenses come from GitHub metadata (GHArchive). About 97% of repositories had none, so **ScanCode** (a license-detection tool) scanned files for license text and propagated detected licenses to files under the same path.
- Each file is labeled **permissive** (MIT, Apache-2.0, BSD and similar), **non-permissive** (copyleft such as GPL, or commercial), or **no license**.
- **Permissive and unlicensed files are kept; non-permissive files are dropped.** Keeping unlicensed code is a judgment call (legally, no license means all rights reserved), which BigCode balanced with an opt-out process.
- **Opt-outs**: developers could ask to be removed ("Am I in The Stack?"). By the November 2023 cutoff, 1,561 repositories from 91 users and organizations were removed.

For your own model, decide the license policy with legal counsel before building the dataset; it is very expensive to change after training. The common open choice in 2024-2026 is permissive-plus-unlicensed with honored opt-outs; The Stack v3 keeps it.

### Near-dedup and quality signals for code

Code is heavily duplicated: forks, vendored libraries, copied snippets, generated boilerplate. The Stack v2 follows the SantaCoder recipe: **MinHash with LSH on 5-grams, Jaccard threshold 0.7** (D04), and among near-duplicates keeps the file from the repository with more stars and forks.

Then code-specific heuristics remove files that are not useful code:

- **Long lines**: average line length above 100 characters or any line above 1,000 (minified JavaScript, embedded data). Markup and data formats get exceptions.
- **Low alphabetic fraction**: fewer than 25% alphabetic characters (binary-like data, number tables).
- **Encoded blobs**: long base64, hex or Unicode-escape sequences.
- **Auto-generated files**: detected by markers such as "auto-generated" and "do not edit" in headers.
- **Huge files**: more than 100k lines.
- **Data-file caps**: JSON, YAML and plain text kept only up to 512 lines; HTML kept only if visible text is at least 100 characters and 20% of the file.

DeepSeek-Coder (2024) used almost the same rules and reported that rule-based filtering alone cut its raw data to 32.8% of the original size. These rules do not measure *quality*. For that, the 2024-2025 move is the same as for web text (D05): an LLM grades a sample and a small classifier scores everything. **Stack-Edu** (SmolLM2, 2025) trained per-language StarEncoder classifiers on Llama-3-70B-Instruct grades of educational value (0-5), applied them to the 15 largest languages of StarCoder2's data (about 450B tokens) with threshold 3, and kept about **125B tokens**. SmolLM3 and OLMo 3 both train on Stack-Edu.

**2026 update (GLM-5, February 2026).** GLM-5 reports code growth as *unique tokens after fuzzy dedup*: refreshed code-host snapshots and more code-containing web pages gave 28% more than GLM-4.5's corpus. It also trains dedicated classifiers for low-resource programming languages (for example Scala, Swift, Lua) to improve their sampling quality, the same per-language problem as natural languages below.

Finally, **PII and secrets**: code contains API keys, passwords and emails. StarCoder2 used **StarPII**, an NER model trained to find names, emails, keys, passwords, IPs and usernames in code, issues and PRs. See D05 for PII in general.

### Repo-level ordering

A model trained on isolated files learns to write a function. A model trained on whole repositories learns to use the function defined in `utils.py` while writing `main.py`, which is what real code completion and agentic coding need. Two recipes:

- **Random concatenation (StarCoder2)**: each training example is a whole repository with files in random order; the repository name and file paths are prepended with 50% probability.
- **Dependency order (DeepSeek-Coder)**: parse imports (`import` in Python, `#include` in C, `using` in C#) with regular expressions, build a file dependency graph, and topologically sort it so that each file comes after the files it depends on. Cycles are handled by repeatedly picking the node with the fewest remaining incoming edges. Each file's path is added as a comment and the sorted files are concatenated. Near-dedup then runs at the *repository* level, so repository structure is not broken by removing single files.

Dependency order matches how a model will see context at inference (definitions before uses). Random order is simpler and still teaches cross-file reference, because causal attention lets later files see earlier ones. Both need long training sequences or a long-context stage (M08) to fit real repositories. **Fill-in-the-middle** (FIM; DeepSeek-Coder applies it to 50% of samples, StarCoder2 to half the chunks of half the repositories) is a separate data transformation for editor-style completion.

```python
import re
from graphlib import CycleError, TopologicalSorter

def repo_order(files: dict[str, str]) -> list[str]:
    """Order Python files so imported modules come before importers (cycles fall back to path order)."""
    mods = {p.removesuffix(".py").replace("/", "."): p for p in files}
    deps = {p: set() for p in files}
    for p, src in files.items():
        for m in re.findall(r"^\s*(?:from|import)\s+([\w.]+)", src, re.M):
            if m in mods and mods[m] != p:
                deps[p].add(mods[m])
    try:
        return list(TopologicalSorter(deps).static_order())
    except CycleError:  # DeepSeek-Coder breaks cycles by fewest in-edges; path order is the simple fallback
        return sorted(files)

files = {"pkg/utils.py": "def f(): ...", "pkg/main.py": "from pkg.utils import f\nf()"}
sample = "".join(f"# {p}\n{files[p]}\n" for p in repo_order(files))  # utils.py first
```

### Notebooks, PRs, issues and other code-adjacent text

Code alone teaches syntax. Code-adjacent text teaches *why*: what a bug is, how a change is reviewed, how data is explored. The Stack v2 / StarCoder2 data adds:

- **GitHub issues**: GHArchive threads, mostly with at least two users, usernames replaced by participant IDs.
- **Pull requests**: from about 300M PRs, a filtered 3.3M PRs (67.3 GB) with the base code, the diff, title, description and review comments: a direct signal for "edit this code to do X".
- **Jupyter notebooks**: 4M as plain scripts (markdown cells as comments) and 4.6M in a structured format with cell order and outputs; 580k Kaggle notebooks after cleaning.
- **Documentation and Q&A**: library docs, 3,541 free programming textbooks, StackOverflow (over 10B tokens), and about 4M LLVM IR units.

SmolLM3 (2025) added StarCoder2 PRs, notebooks, issues and StackExchange to its Stack v2 code.

In 2026, issue-PR data moved from "a bit of extra text" to a core **mid-training** source for agentic coding (M14). GLM-5 relaxed its repository filters to collect about 10 million issue-PR pairs, which after quality filtering gave about **160B unique tokens** of software-engineering data. DeepSeek-V4 (April 2026) also adds "agentic data during the mid-training phase" to strengthen coding. The same pairs, with runnable tests, become RL environments later (D12).

### Worked example: a code token budget

You train a 32B model on 15T tokens with 15% code: $0.15 \times 15\text{T} = 2.25\text{T}$ code tokens.

- Against `the-stack-v2-train-full` (775.5B tokens): $2.25\text{T} / 0.7755\text{T} \approx 2.9$ epochs.
- Against Stack v3's train set (about 3.6T tokens): $2.25 / 3.6 \approx 0.63$ epochs.
- If you insisted on Stack-Edu only (125B tokens): $2.25\text{T} / 0.125\text{T} = 18$ epochs. Too many.

So a realistic plan uses a large filtered set early (under 1 epoch of Stack v3, or about 3 epochs of Stack v2; see D07 on repetition), and shifts weight toward Stack-Edu and other high-quality code in the final, shorter annealing stage, where 1T tokens at 20% code is 200B tokens, only 1.6 epochs of Stack-Edu.

## Math data

### Why math is hard to extract from HTML

On a math web page, the equations are rendered client-side or by plugins. The raw HTML may contain:

- MathJax delimiters in the page text (dollar signs, or a backslash followed by a parenthesis or bracket),
- `<script type="math/tex">` blocks,
- `<math>` MathML trees, sometimes with a LaTeX `<annotation>`,
- KaTeX-rendered spans with the source in an attribute,
- equations as images, with LaTeX in the `alt` text or in the image URL (codecogs).

A generic extractor such as Trafilatura drops scripts and images and flattens MathML to a jumble of symbols. Then prose filters delete what survives: lines with many symbols, curly braces or few dictionary words look like junk. The result is that standard web corpora contain far less usable math than Common Crawl does. Every math dataset below starts by **re-extracting** pages with a math-aware extractor.

### OpenWebMath: the reference pipeline

**OpenWebMath** (Paster et al., 2023) set the template. From Common Crawl it built **14.7B tokens** (6.3M documents):

1. **Prefilter** for math markers: MathJax, `<math>` tags or "mathjax" text; else the top 100 LaTeX symbols; else a math classifier score above 0.8.
2. **Extract** with a modified Resiliparse extractor that converts every format above (MathJax, alttext, codecogs URLs, WordPress plugins, MathML annotations, MathML to LaTeX) into inline LaTeX.
3. **Filter**: English only (fastText language ID); **MathScore** (a fastText classifier trained to predict whether a page contains LaTeX, with the LaTeX removed from its input) above 0.17 if LaTeX was found and above 0.8 otherwise; and a **KenLM model trained on ProofPile** (math papers and proofs) that removes pages with perplexity above 15,000.
4. **Dedup** with SimHash (threshold 0.7), plus manual review of top domains.

A 1.4B model trained on 14.7B OpenWebMath tokens beat the same model trained on 14.7B tokens of The Pile on math perplexity and on MATH Algebra-Easy (5.6% vs 2.8%).

### FineMath, MegaMath and Nemotron-CC-Math

The 2025 datasets scale the same idea with better recall and LLM-graded quality:

| Dataset | Year | Size | Key idea |
|---|---|---|---|
| OpenWebMath | 2023 | 14.7B tokens | Math-aware extraction + MathScore + ProofPile KenLM |
| DeepSeekMath Corpus | 2024 | 120B tokens (35.5M pages) | Iterative fastText recall loop over all of Common Crawl (not released) |
| FineMath (SmolLM2) | 2025 | 34B (FineMath-3+), 9.6B (FineMath-4+) | LLM-graded classifiers, domain recall, re-extraction with the OWM pipeline |
| MegaMath | 2025 | 371.6B tokens | Web (279B) + math code from Stack v2 (28.1B) + synthetic (64.5B) |
| Nemotron-CC-Math | 2025 | 133B (3+), 52B (4+) | Layout-aware rendering with `lynx` + LLM cleanup into LaTeX |

**FineMath** (Allal et al., SmolLM2 paper, 2025) trained a FineWeb-Edu-style classifier on Llama-3.1-70B-Instruct grades on a 3-point math scale to find math *domains*, kept domains with enough pages scoring 2 or higher, re-extracted those domains' pages (7.1B pages, 6.5T tokens) with the OpenWebMath pipeline to keep LaTeX, then selected pages with a second classifier on a 5-point scale aimed at reasoning and middle- to high-school math. In annealing ablations, FineMath-4+ roughly doubled GSM8K and gave about 6x MATH scores relative to InfiMM-WebMath.

**MegaMath** (Zhou et al., 2025) used a two-stage extraction: fast Resiliparse with MathML/KaTeX-to-LaTeX conversion on all candidates, then the slower Trafilatura on survivors; a fastText math classifier seeded from OpenWebMath and refined with Llama-3.1-70B annotations; MinHash LSH dedup ($r = 11$, $b = 10$, Jaccard 0.75). It adds math-related code and synthetic Q&A and interleaved text-code data.

**Nemotron-CC-Math** (NVIDIA, 2025) renders each page to text with the `lynx` text browser (so equations appear as they would on screen) and then uses an LLM to clean the output and rewrite notation into LaTeX. Its 4+ subset (52B tokens) is 5.5x larger than FineMath-4+ and beat MegaMath, FineMath and OpenWebMath in 8B-model pretraining.

**Which math set is "best" depends on what comes next.** OctoThinker (Wang et al., June 2025) mid-trained Llama models for about 200B tokens and then ran RL. MegaMath-Web-Pro (an LLM-refined MegaMath subset) improved both the base model and the RL result; FineMath-4+ did not give the same gain. Adding QA-style long chain-of-thought data helped RL further but could make outputs verbose and destabilize RL. They released **MegaMath-Web-Pro-Max** (70B+ tokens). The lesson: if your 30-40B model will get reasoning RL (M17), choose late-stage math data by its effect *after* RL, not only by base-model GSM8K.

**2026 update (GLM-5).** GLM-5 scores math and science documents with an LLM and keeps only the most educational ones, using a **chunk-and-aggregate** score for long documents (score each chunk, then combine), because one score for a 50-page document is unreliable. It also filters out synthetic, AI-generated and templated math text (compare DeepSeek-V4's web filter, D05).

### Math classifiers and recall loops (DeepSeekMath)

Math pages are a tiny fraction of the web, so **recall** (finding them at all) is as hard as precision. DeepSeekMath (Shao et al., 2024) used an iterative loop:

1. **Seed**: 500k OpenWebMath pages as positives, 500k random Common Crawl pages as negatives; train a fastText classifier (dimension 256, word n-grams up to 3, 3 epochs).
2. **Score** all of Common Crawl (40B HTML pages after URL dedup and near-dedup) and keep the top-ranked pages (first iteration: top 40B tokens).
3. **Discover domains**: group pages by domain; a domain where more than 10% of pages were collected (e.g. mathoverflow.net) is math-related. Humans annotate which URL paths in those domains are math (e.g. `mathoverflow.net/questions`).
4. **Expand the seed** with uncollected pages from those URLs, retrain, rescore.

After 4 iterations (98% of the fourth round's data had already been found in the third), the corpus was **35.5M pages, 120B tokens**. A DeepSeekMath-Base 7B trained on it was the strongest open math base model of early 2024. The general lesson: a classifier trained only on one existing dataset finds pages that look like that dataset; the domain-expansion step finds the rest.

Two more details matter for any math set:

- **Decontamination**: math benchmarks (GSM8K, MATH) are posted all over the web. DeepSeekMath removed any text with a 10-gram exact match to benchmark questions or answers (see D13).
- **arXiv alone is not enough**: DeepSeekMath found that training on arXiv-only corpora gave no notable gains on GSM8K, MATH and MMLU-STEM at their scale. Web math (worked problems, Q&A, lecture notes) teaches problem solving; papers teach research prose.

### Worked example: is there enough math?

In SmolLM3's final decay stage (10T to 11.1T tokens), 13% of tokens were math. For a 32B model with a 1T-token annealing stage at 13% math, you need $0.13 \times 1\text{T} = 130\text{B}$ math tokens.

- FineMath-4+ alone (9.6B tokens): $130 / 9.6 \approx 13.5$ epochs. Far too many.
- FineMath-3+ (34B): $\approx 3.8$ epochs. At the edge.
- MegaMath (371.6B): $\approx 0.35$ epochs. Comfortable, but its average quality is lower.

The usual answer is a blend: the best sets (FineMath-4+, Nemotron-CC-Math-4+) at 2-4 epochs, larger sets for the rest, and synthetic math (rephrased into "learning-note" style, as Kimi K2 did; see D08) to stretch the top tier.

## Multilingual data

### FineWeb2: one pipeline adapted per language

**FineWeb2** (Penedo et al., 2025) reprocessed 96 Common Crawl snapshots (2013 to April 2024) into about **20 TB of text, 5B documents, 1,868 language-script pairs** (a language written in two scripts, like Serbian in Latin and Cyrillic, counts twice). The main lesson is that every English-tuned step needs per-language adaptation:

- **Language ID**: **GlotLID** (1,880 language labels, separate labels per script, plus labels for noise) instead of fastText's 176-language model. The confidence threshold is set per language from that language's score distribution: $\max\{0.3, \min\{0.9, \text{median} - \sigma\}\}$, where $\sigma$ is the standard deviation of the scores.
- **Heuristic thresholds** (from FineWeb and Gopher filters) set per language from reference statistics computed on that language's Wikipedia (or a GlotLID corpus when no Wikipedia exists), instead of English constants.
- **Stop words**: each kept document needs at least 2 stop words from its language's list, which catches mislabeled text.
- **Dedup**: MinHash globally *per language* (not per snapshot, unlike English FineWeb; see D04).
- **Rehydration**: after global dedup, upsample documents by how many duplicates they had, weighting cluster sizes whose members were rarely removed by the filters (a proxy for quality) up to 10x. The authors report a clear gain at low cost.

Pipeline choices were made on 9 "canary" languages (Arabic, Chinese, French, Hindi, Russian, Swahili, Telugu, Thai, Turkish) and validated on 5 unseen ones; FineWeb2 beat prior multilingual datasets on 11 of 14 languages.

Model-based quality filtering also needs adaptation. Llama 3 used a multilingual Llama 2-based classifier for non-English documents; Qwen3's annotation system labels data across its 119 languages. A practical recipe is to train an LLM-graded classifier on a multilingual embedding model and set thresholds as per-language percentiles, never as one global score, for the same reason CCNet set perplexity terciles per language (D05).

Two related points belong elsewhere: tokenizer fertility (tokens per word, much higher for under-served scripts with an English-centric vocabulary) is covered in M05 (Qwen3.5 grew its vocabulary from about 150K to 250K tokens partly for this; Cohere's Command A+ tokenizer, May 2026, improved tokenization efficiency over its predecessor by 20% for Arabic, 16% for Korean and 18% for Japanese), and how much parallel data to mix in is a mixing choice (D07).

### Machine-translated pretraining data

When a language has too little native web text, a 2026 option is to **translate** high-quality text. Three open 2026 releases show the range:

- **MultiSynt/MT** (July 2026) translated 100B high-quality Nemotron-CC tokens into 36 languages (about 4.8T target-language tokens). Models trained on it matched a native-data baseline (HPLT 2.0) in five high- and medium-resource languages with about 72% fewer pretraining tokens, and beat it by about 15% relative at a matched 100B-token budget. But idiomatic and culture-specific tasks (their Norwegian tests) still favored native data, and multiple-choice benchmarks missed translation-quality differences that an LLM judge caught.
- **Nemotron-Pretraining-Indic-v1** (NVIDIA and AI4Bharat, October 2026) is about 2.83T tokens: 15 Nemotron-CC v2 subsets translated into India's 22 constitutional languages, 12 also romanized. A Gemma-4-31B-it judge scores each translation out of 100 and keeps 75 or above; for the 12 larger languages, lower outputs are **repaired** with the judge's feedback and rescored instead of dropped, which recovered 438.4B tokens. NVIDIA's blog reports that 10B synthetic-plus-natural Indic tokens inside a 100B-token continued-pretraining stage raised Nemotron 3.5 Super VL by 4.98 to 9.82 points on five Indic benchmarks.
- **FineTranslations** (Hugging Face, January 2026) goes the other way: Gemma3 27B translated FineWeb2 into English, over 1T tokens of parallel text from 500+ languages, which performs at a similar level to FineWeb for English pretraining. The FineWeb-Edu classifier did not help on the translated text, possibly because model-generated text differs from human web text, so the team trained a new one.

Use translation to raise a language's floor, judge and repair it, retrain quality classifiers on it, and keep native text for culture and idiom.

### Sampling temperature

Let language $i$ have $n_i$ tokens and natural share $p_i = n_i / \sum_j n_j$. Sampling in proportion to $p_i$ means low-resource languages are almost never seen. Sampling uniformly means a 5B-token language is repeated dozens of times while English is barely touched. **Temperature sampling** interpolates:

$$q_i = \frac{p_i^{\alpha}}{\sum_j p_j^{\alpha}}, \qquad 0 < \alpha \le 1,$$

where $q_i$ is the share of training tokens drawn from language $i$. $\alpha = 1$ is proportional sampling; $\alpha \to 0$ approaches uniform. It is called "temperature" because $\alpha = 1/T$. Published values: $\alpha = 0.7$ (mBERT), $\alpha = 0.3$ (XLM-R and mT5).

The quantity that matters for overfitting is **epochs per language**: $e_i = q_i B / n_i$ for a budget of $B$ tokens.

Worked example, a toy five-language corpus and $B = 1\text{T}$ tokens:

| Language | $n_i$ | $p_i$ | $q_i$ at $\alpha = 1$ | $q_i$ at $\alpha = 0.7$ | $q_i$ at $\alpha = 0.3$ | epochs at $\alpha = 0.3$ |
|---|---|---|---|---|---|---|
| English | 10T | 79.7% | 79.7% | 67.7% | 42.9% | 0.04 |
| Chinese | 2T | 15.9% | 15.9% | 22.0% | 26.5% | 0.13 |
| French | 500B | 4.0% | 4.0% | 8.3% | 17.5% | 0.35 |
| Hindi | 50B | 0.40% | 0.40% | 1.66% | 8.8% | 1.75 |
| Swahili | 5B | 0.040% | 0.040% | 0.33% | 4.4% | 8.8 |

At $\alpha = 0.3$, Swahili gets $0.044 \times 1\text{T} = 44\text{B}$ tokens from a 5B-token corpus: about 8.8 epochs. With a bigger budget it gets worse. Temperature sampling has no notion of "how much data actually exists".

```python
def temperature_weights(tokens: dict[str, float], alpha: float) -> dict[str, float]:
    p = {k: v / sum(tokens.values()) for k, v in tokens.items()}
    z = sum(x ** alpha for x in p.values())
    return {k: x ** alpha / z for k, x in p.items()}

def epochs(tokens: dict[str, float], q: dict[str, float], budget: float) -> dict[str, float]:
    return {k: q[k] * budget / tokens[k] for k in tokens}
```

### UniMax: cap the epochs

**UniMax** (Chung et al., 2023) fixes this directly. Given a budget $B$ and a maximum number of epochs $N$ per language:

1. Sort languages from smallest to largest.
2. For each language in turn, offer it an equal share of the remaining budget. If that share exceeds $N$ epochs of its data, give it exactly $N n_i$ tokens instead.
3. Pass the unused budget on to the remaining (larger) languages.

With the table's corpus, $B = 1\text{T}$ and $N = 4$: Swahili gets $4 \times 5\text{B} = 20\text{B}$ (4 epochs), Hindi gets $4 \times 50\text{B} = 200\text{B}$ (4 epochs), and French, Chinese and English share the remaining 780B equally, 260B each. Every language is as close to uniform as the repetition cap allows. UniMax beat temperature sampling in its umT5 experiments, with the gap holding as models grew. Gemma 3 (2025) reports handling language imbalance "using a strategy inspired by" UniMax.

### The curse of multilinguality

A model of fixed size has fixed capacity. Adding languages helps some and hurts others:

- **Conneau et al. (XLM-R, 2019)** named the **curse of multilinguality**: for a fixed-size model, adding more languages first improves low-resource languages through transfer, then degrades performance across languages as capacity is spread thinner.
- **Chang et al. (2023)** trained over 10,000 small models (up to 45M parameters) on over 250 languages. Moderate multilingual data helped low-resource languages, about as much as adding up to 33% more data in that language, mostly from *syntactically similar* languages. High-resource languages always got slightly worse. At larger data sizes, adding multilingual data hurt both.

For a 30-40B model, capacity is much larger than in those studies, so the curse is milder: Llama 4 (2025) pretrained on 200 languages with 10x more multilingual tokens than Llama 3; Qwen3 covers 119 languages and Qwen3.5 201; DeepSeek-V4 (2026) built "a larger corpus" of multilingual data. Typical budgets stay small: Llama 3's final mix had **8% multilingual** tokens, SmolLM3 kept **12% of the web share** multilingual (five European languages), and the open models reviewed by the Lara Mini authors use at most about 12% non-English data.

**Lara Mini Base** (Translated, November 2026) tests the other extreme: a 7.2B-total, 0.6B-active MoE trained on 6T tokens of English plus 44 languages, where non-English data comes to outweigh English. The authors use MoE to reduce capacity competition between languages, and the model has the highest average over English, multilingual, math and code benchmarks among open base models with up to 2B active parameters. One small model and an average score, but a mix where non-English outweighs English need not sink general quality. Still, every multilingual token is a token not spent on English, code or math. Choose the language list from your product needs, then give each language enough tokens (UniMax-style) without exceeding about 4 epochs.

## Scientific papers and structured data

### arXiv and LaTeX sources

arXiv offers LaTeX source for most papers, which is cleaner than any PDF. The standard cleaning (LLaMA 1, 2023, following Minerva) is: remove everything before the first section and the bibliography, remove comments, and inline-expand user-defined macros (`\newcommand`, `\def`) so the model sees standard LaTeX rather than one author's shorthand. LLaMA 1 used arXiv as 2.5% of its mix. RedPajama and Proof-Pile-2 ship processed arXiv, and OLMo 3 draws on a 21.4B-token arXiv LaTeX pool.

Papers are dense in knowledge and notation but narrow in register. DeepSeekMath found arXiv-only training did not help math benchmarks at small scale. They are best treated as one ingredient among many, with a modest weight.

### PDFs and OCR

Most scientific and technical text, textbooks and reports exist only as PDFs, which store glyph positions, not reading order. Three generations of tools:

- **Text-layer extraction** (`pdftotext`, PyMuPDF): fast, but breaks on columns, tables, equations and scanned pages.
- **Layout models** (Docling): detect blocks, reading order and tables, then extract text; CPU-friendly.
- **VLM-based OCR**: a vision-language model reads the page image and writes linearized text with Markdown tables and LaTeX equations. **olmOCR** ([Ai2, 2025](https://arxiv.org/abs/2502.18443)) is a fine-tuned 7B VLM that converts a million pages for about 176 USD; **olmOCR 2** ([October 2025](https://arxiv.org/abs/2510.19817)) trains it with RL on binary unit-test rewards, with the biggest gains on formulas, tables and multi-column layouts; Qwen3 used Qwen2.5-VL on "PDF-like documents", adding trillions of tokens.

Two large PDF corpora (details in D03): **olmOCR science PDFs** (OLMo 3, 2025), **805B tokens (13.6%)** of the 5.9T-token Dolma 3 Mix, replacing peS2o; and **FinePDFs** (Hugging Face, 2025), about **3T tokens in 1,733 language-script pairs**, which routes born-digital PDFs to CPU extraction (Docling) and scanned ones to VLM OCR (RolmOCR) and advises keeping PDFs **below 25% of the mix**. PDFs are also the main source of long documents (D09); DeepSeek-V4 (2026) prioritizes "scientific papers, technical reports" in its long-document curation.

VLM OCR has a specific failure: on near-empty pages it can **hallucinate** plausible text, which FinePDFs detected and discarded. Treat OCR output as a source with its own quality and repetition filters (headers, footers, page numbers).

### Structured and semi-structured data

"Structured data" in pretraining means text with an explicit format: tables, JSON/YAML/CSV, knowledge-base entries, chemical formulas, protein sequences. Practice:

- **Cap raw data dumps.** Large data files teach little per token. The Stack v2 keeps JSON, YAML and plain-text data files only up to 512 lines.
- **Keep structure in a learnable format.** Tables are best kept as Markdown or HTML tables (what OCR tools emit) rather than flattened text.
- **Mark special modalities.** Galactica (Meta, 2022) trained about 4 epochs on a 106B-token scientific corpus and wrapped special content in tokens: `[START_REF]...[END_REF]` for citations, `[START_SMILES]...[END_SMILES]` for molecule strings (character-level) and `<work>` for step-by-step reasoning. The lesson that survives: give the model unambiguous boundaries for non-prose content.
- **Q&A sites** (StackExchange, StackOverflow) are semi-structured and very valuable: question, answers, votes. Keep the accepted or highest-voted answers attached to their question.

## How much code and math in the mix

### Evidence that code and math help reasoning

- **"To Code, or Not To Code" (Aryabumi et al., Cohere, 2024)**: ablations at 470M-2.8B parameters. Compared with text-only pretraining, adding code gave relative gains of up to **8.2% in natural-language reasoning, 4.2% in world knowledge, 6.6% in generative win-rate**, and 12x in code performance. Code quality and keeping code in the cooldown both mattered.
- **DeepSeekMath (2024)**: at 1.3B, training on 400B code tokens and then 150B math tokens beat 150B math tokens alone: MATH went from 13.1% to 15.3% without tools, and GSM8K with Python from 11.4% to 17.4%.
- **Annealing results**: FineMath and Nemotron-CC-Math gains were measured by adding math in a late stage, where small high-quality sets have outsized effect (D07).

The intuition: code is text with exact semantics. Every token must be consistent with definitions far away, variables have scope, and a program is a chain of steps where one mistake breaks the result. That is the structure of multi-step reasoning, and code provides it at a scale no human-written reasoning text does. Math web text adds worked solutions in a format very close to what reasoning RL later rewards (M17).

### Real mixes

| Model | Code share | Math share | Notes |
|---|---|---|---|
| Llama 3 (2024), final pretraining mix | 17% | 25% "math and reasoning" | 50% general knowledge, 8% multilingual |
| SmolLM2 (2025) | 10% → 24% | 0% → 14% | 4 stages over 11T tokens; math added from stage 2 |
| SmolLM3 (2025) | 12% → 15% → 24% | 3% → 10% → 13% | 3 stages over 11.1T tokens; 12% of web is multilingual throughout |
| OLMo 3 Dolma 3 Mix (2025) | 6.9% (Stack-Edu) | 2.6% (FineMath-3+) + 0.9% arXiv | plus 13.6% science PDFs; more code/math in midtraining |
| Qwen3 (2025) | not given | not given | stage 2 (about 5T tokens) "increasing the proportion of STEM, coding, reasoning, and synthetic data" |
| DeepSeek-V3 (2024) | not given | not given | 14.8T tokens; "enhancing the ratio of mathematical and programming samples" vs V2 |
| DeepSeek-V4 (2026) | not given | not given | 32-33T tokens; math and code "still remain core components"; agentic data in mid-training |
| DeepSeek-Coder (2024), a code model | 87% | — | plus 10% code-related English, 3% Chinese |

Most open 2026 reports (DeepSeek-V4, GLM-5, Kimi K2.5) give sources and methods but not exact code and math shares, so the open small-model mixes above remain the best numeric guide. The pattern: general models in 2024-2025 put roughly **10-20% code and 3-10% math** in the main phase and **raise both to 20-25% code and 10-15% math** in the final annealing stage, where the highest-quality sets (Stack-Edu, FineMath-4+) are spent.

### Worked example: a 32B model on 15T tokens

A defensible starting point, to be tuned with proxy ablations (D07):

- **Main phase, 13.5T tokens**: 15% code, 6% math, 10% multilingual, rest English web, PDFs and reference text. Code: $0.15 \times 13.5\text{T} \approx 2.0\text{T}$ tokens, about 0.56 epochs of Stack v3's train set (2.6 of v2's `train-full`), plus the PRs, issues and notebooks v3 lacks. Math: $0.06 \times 13.5\text{T} = 810\text{B}$; drawn from MegaMath-scale web math (371.6B) plus math code and synthetic math, about 2 epochs.
- **Annealing, 1.5T tokens**: 25% code (375B, mostly Stack-Edu at about 3 epochs, plus PRs and notebooks), 15% math (225B, top-tier math at 2-4 epochs plus synthetic), the rest highest-quality web.
- **Checks**: no source above about 4 epochs; decontaminate code and math against HumanEval, MBPP, GSM8K and MATH (D13); keep enough English prose that knowledge benchmarks do not drop.

## How frontier labs do it

- **StarCoder2 / The Stack v2 (BigCode, 2024)**: Software Heritage source, permissive + unlicensed kept, opt-outs, MinHash near-dedup, StarPII, repository-level packing, PRs, issues and notebooks; 913B unique tokens for the 15B model.
- **DeepSeek-Coder (2024)**: dependency-sorted repository samples, repository-level dedup, 2T tokens of which 87% code. **DeepSeekMath (2024)**: 4-iteration recall loop → 120B math tokens; code-then-math helps.
- **SmolLM2/SmolLM3 (Hugging Face, 2025)**: Stack-Edu, FineMath, InfiWebMath and MegaMath; shares rising to 24% code and 13-14% math in the decay stage; 12% multilingual web in SmolLM3.
- **OLMo 3 (Ai2, 2025)**: Stack-Edu, FineMath-3+, arXiv LaTeX and 805B tokens of olmOCR science PDFs in a 5.9T-token mix.
- **Qwen3 (2025) and Llama 3 (2024)**: Qwen3 used 36T tokens, VLM OCR and synthetic math and code; Llama 3 used dedicated code and math classifiers and a 17% code / 25% math-and-reasoning final mix.
- **Gemma 3 (2025)** balanced monolingual and parallel data with a UniMax-inspired strategy; **Kimi K2 (2025)** rewrote math into "learning notes" and translated non-English math into English; **Nemotron-CC-Math (2025)** used `lynx` rendering plus LLM cleanup.
- **GLM-5 (Zhipu, February 2026)**: 28% more unique code tokens after fuzzy dedup, classifiers for low-resource programming languages, chunk-and-aggregate math scoring, 160B tokens of issue-PR data in mid-training ([report](https://arxiv.org/abs/2602.15763)).
- **Qwen3.5 (February 2026)**: 201 languages and dialects, 250K-token vocabulary ([release](https://www.alibabagroup.com/en-US/document-1960233590314762240)). **DeepSeek-V4 (April 2026)**: math and code core, more multilingual data, agentic data in mid-training ([report](https://arxiv.org/abs/2606.19348)).
- **Sarvam 30B and 105B (India, March 2026)**: MoE models trained from scratch on 16T and 12T tokens, with a tokenizer for 22 Indian languages in 12 scripts and "a substantial portion" of the budget on the 10 most-spoken ones ([blog](https://www.sarvam.ai/blogs/sarvam-30b-105b)).
- **NVIDIA (2026)**: Nemotron-Pretraining-Code-v3 (May) adds 146M new GitHub files (173B tokens, cutoff 30 September 2025) on top of Code-v1 and v2 ([card](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Code-v3)); Nemotron-Pretraining-Indic-v1 (October) adds 2.83T judge-filtered Indic tokens ([paper](https://arxiv.org/abs/2610.26006)).
- **Hugging Face (2026)**: The Stack v3 (July), 3.6T tokens of code; FineTranslations (January), 1T+ tokens of X→English parallel text ([card](https://huggingface.co/datasets/HuggingFaceFW/finetranslations)).
- **MultiSynt/MT (July 2026)**: 4.8T machine-translated tokens in 36 languages ([paper](https://arxiv.org/abs/2607.00890)). **Lara Mini Base (Translated, November 2026)**: a 7.2B-A0.6B MoE whose 6T-token mix shifts to more non-English than English ([paper](https://arxiv.org/abs/2611.16956)).

## Common mistakes and misconceptions

- "Run code through the same web pipeline as prose." → Code needs its own source (repositories), license handling, code-specific heuristics (line length, alphabetic fraction, generated files), secrets redaction and repository-level packing.
- "Unlicensed code on GitHub is free to use." → No license means all rights reserved. Datasets that include it rely on a policy decision plus opt-outs; decide yours with legal advice before training.
- "Math is rare on the web, so there is little to gain." → Most of it is destroyed by extraction and prose filters; math-aware re-extraction (OpenWebMath, FineMath, Nemotron-CC-Math) recovers tens to hundreds of billions of tokens.
- "arXiv is the best math data." → Worked problems and Q&A teach problem solving; arXiv-only training did not improve math benchmarks in DeepSeekMath's tests. Use papers as one ingredient.
- "Temperature sampling with a small $\alpha$ is fair to low-resource languages." → It ignores how much data exists and can repeat a small language 10+ times. Compute epochs per language and cap them (UniMax).
- "More languages are free for a big model." → Capacity and tokens are shared; high-resource languages lose a little and the budget for code and math shrinks. Pick languages deliberately.
- "Code data only matters for coding." → Code improves natural-language reasoning and knowledge benchmarks too (up to 8.2% and 4.2% relative in Cohere's ablations); keep it in every stage.
- "Use the same English quality threshold for every language." → Scores and heuristics must be calibrated per language (per-language percentiles, FineWeb2-style thresholds).
- "Translated text is as good as native text, so translate everything." → Translation raises the floor for mid- and low-resource languages (MultiSynt/MT), but culture-specific and idiomatic tasks still need native data.

## Read more

- [StarCoder 2 and The Stack v2: The Next Generation (Lozhkov et al., 2024)](https://arxiv.org/abs/2402.19173) — the full code pipeline: licenses, filters, PRs, notebooks, repository packing.
- [The Stack v3 dataset card (Hugging Face, 2026)](https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train) — the 2026 open code default: GitHub crawl, cross-language dedup with Jaccard verification, the v3.1 duplicate-leak fix.
- [OpenWebMath (Paster et al., 2023)](https://arxiv.org/abs/2310.06786) — the reference math-aware extraction and filtering pipeline.
- [DeepSeekMath (Shao et al., 2024)](https://arxiv.org/abs/2402.03300) — the iterative recall loop, code-helps-math and arXiv findings (Sections 2 and 5).
- [SmolLM2: When Smol Goes Big (Allal et al., 2025)](https://arxiv.org/abs/2502.02737) — FineMath and Stack-Edu construction and stage-wise mixes.
- [OctoThinker (Wang et al., 2025)](https://arxiv.org/abs/2506.20512) — which math mid-training data makes a base model better at RL.
- [FineWeb2: One Pipeline to Scale Them All (Penedo et al., 2025)](https://arxiv.org/abs/2506.20920) — per-language adaptation of every filtering step and rehydration.
- [UniMax (Chung et al., 2023)](https://arxiv.org/abs/2304.09151) — epoch-capped language sampling; compare with temperature sampling.
- [When Is Multilinguality a Curse? (Chang et al., 2023)](https://arxiv.org/abs/2311.09205) — 10,000-model study of when other languages help or hurt.
- [To Code, or Not To Code? (Aryabumi et al., 2024)](https://arxiv.org/abs/2408.10914) — controlled evidence that code helps non-code tasks.
- [Scaling Synthetic Pre-training Data and Evaluation for Indic LLMs (NVIDIA and AI4Bharat, 2026)](https://arxiv.org/abs/2610.26006) — translate, judge and repair at 2.83T tokens for 22 languages.
- [Lara Mini Base (Translated, 2026)](https://arxiv.org/abs/2611.16956) — a from-scratch MoE whose non-English data comes to outweigh English, and why MoE helps.

## Key terms

- **The Stack v2** — BigCode's open code corpus built from Software Heritage; training data for StarCoder2.
- **Software Heritage** — nonprofit archive of public source code and version-control history.
- **Permissive license** — license allowing reuse with few conditions (MIT, Apache-2.0, BSD).
- **Opt-out** — process for authors to have their code removed from a dataset.
- **Repository-level packing** — concatenating all files of a repository into one training sample.
- **Topological sort** — ordering files so each comes after the files it depends on.
- **Fill-in-the-middle (FIM)** — training transformation that moves a middle span to the end so the model learns infilling.
- **Stack-Edu** — 125B-token subset of StarCoder2 data selected by LLM-graded educational-value classifiers.
- **Math-aware extraction** — HTML-to-text conversion that turns MathJax, MathML, KaTeX and image alt text into LaTeX.
- **MathScore** — OpenWebMath's fastText classifier predicting whether a page contains math.
- **Recall loop** — iterating classifier training, scoring, domain discovery and seed expansion to find a rare domain on the web.
- **GlotLID** — language identifier covering about 1,880 language labels, used by FineWeb2.
- **Language-script pair** — a language in one writing system, e.g. Serbian in Cyrillic.
- **Temperature sampling** — sampling language $i$ with probability proportional to $p_i^{\alpha}$.
- **UniMax** — language sampling that allocates the budget as uniformly as possible with at most $N$ epochs per language.
- **Curse of multilinguality** — for a fixed model size, adding languages eventually lowers per-language performance.
- **Rehydration** — FineWeb2's upsampling of deduplicated documents based on their original duplicate counts.
- **VLM OCR** — converting page images to text with a vision-language model.
- **Machine-translated pretraining data** — high-quality text from one language translated into others to add tokens for under-resourced languages.
- **Judge and repair** — scoring each machine translation with an LLM judge and fixing low-scoring outputs with its feedback instead of dropping them.
- **The Stack v3** — Hugging Face's 2026 GitHub code corpus (about 3.6T training tokens); code and notebooks only.
- **Chunk-and-aggregate scoring** — scoring a long document in chunks and combining the chunk scores into one document score.
