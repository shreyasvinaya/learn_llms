# D03 · Web Text Extraction and Heuristic Cleaning

> A 30-40B model needs 15-36T training tokens, and most of them come from Common Crawl, where most raw documents are menus, spam, non-target languages or boilerplate. Extraction and cheap rules decide which trillions of tokens reach the expensive classifiers and the GPUs.

## Learning goals

- You can explain why modern pipelines re-extract text from WARC files with trafilatura, resiliparse or jusText instead of using Common Crawl's WET text, and quote the measured effect.
- You can design URL filtering with domain blocklists and URL word scores, and name the false-positive risks.
- You can run fastText `lid.176` language identification, choose a confidence threshold, and explain why FineWeb2 uses GlotLID with per-language thresholds.
- You can state the Gopher quality and repetition rules, the C4 rules and the FineWeb custom filters with their thresholds, and say which work at line level and which at document level.
- You can normalize Unicode and whitespace safely (NFC vs NFKC, invisible characters, mojibake) and remove boilerplate lines.
- You can design a small-model ablation that measures whether a filter helps, and estimate its compute cost.
- You can explain the 2025-2026 additions: PDF routing to text extraction or VLM OCR, filters for templated and AI-generated pages, and LLM-based curation.

## Watch first

- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 13: Data 1](https://www.youtube.com/watch?v=WePxmeXU1xg) — Percy Liang, Stanford Online, ~79 min. Watch the history from C4 to RefinedWeb, FineWeb and DCLM, and the comments on HTML-to-text conversion and Common Crawl formats.
- [Creating a large dataset for pretraining LLMs by Guilherme Penedo](https://www.youtube.com/watch?v=dRT5Vf9_OYw) — Guilherme Penedo (Hugging Face), Data Makers Fest, ~24 min. FineWeb's lead author on WARC vs WET, the filter ablations and how they picked thresholds.
- [Ludwig Schmidt: DataComp-LM: In Search of the Next Generation of Language Model Training Sets](https://www.youtube.com/watch?v=IsNqSmTPiWQ) — Ludwig Schmidt, IFML, ~49 min. The benchmark view of data work: fixed model and training recipe, only the data changes, and how extraction and heuristics compare to model-based filtering.
- [FineWeb2: One Pipeline to Scale Them All — Adapting Pre-Training Data Processing to Every Language](https://www.youtube.com/watch?v=eboy9NyLed8) — FineWeb2 authors, Conference on Language Modeling (COLM 2025), ~14 min. Language identification with GlotLID and how they set thresholds per language.

## The cleaning funnel

Intuition: Common Crawl is a raw scrape of billions of pages per crawl, and most of it is not useful prose: menus, product grids, cookie banners, keyword lists, machine-generated pages, unwanted languages. Cleaning is a funnel. Each stage removes part of what is left, and stages run from cheapest per document to most expensive, so the expensive stages see fewer documents.

```mermaid
flowchart LR
    A[WARC: raw HTML] --> B[URL filter]
    B --> C[HTML-to-text extraction]
    C --> D[Language ID]
    D --> E[Heuristic quality rules]
    E --> F[Repetition rules]
    F --> G[Dedup - D04]
    G --> H[Model-based filters - D05]
    H --> I[Tokenize and mix - D07]
```

Typical order and why:

1. **URL filter** first, because it needs only the URL string, not the page body.
2. **Extraction** next. It is the most CPU-hungry step per document, but you cannot look at text before you have it.
3. **Language ID** early, because about half of all documents are not English, and every later rule (stop words, word length) assumes a language.
4. **Heuristic rules** (Gopher, C4, FineWeb): a few string statistics per document, microseconds each.
5. **Deduplication** (D04) and **model-based classifiers** (D05) last, because they are the most expensive or need global state.

Independent per-document filters commute (the same documents survive in any order), so the order only changes cost. OLMo 3, for example, runs LID after its rules because LID was its slowest step.

How much survives? Measured funnels from three open pipelines:

| Pipeline | Start | After extraction, URL, language and heuristic rules |
|---|---|---|
| RefinedWeb (2023) | all of Common Crawl | about 23% of documents (about 50% of documents are not English) |
| DCLM (2024) | DCLM-Pool, 240T tokens | the English filter alone removes 50.8% of the original documents |
| OLMo 3 (2025) | 104 dumps, 252.6B documents | about 38.7B documents (about 85% removed) |

Deduplication then removes a large part of what is left (D04). Heuristic cleaning does not make the data good; it removes the obviously bad bulk so that the classifiers in D05 can make finer choices.

## HTML-to-text extraction

### WARC, WET and why re-extract

Common Crawl publishes each crawl in three formats (D02 covers them in detail):

- **WARC** (Web ARChive): the full HTTP response, including the raw HTML.
- **WAT**: metadata extracted from the WARC (headers, links).
- **WET** (WARC Encapsulated Text): plain text produced by Common Crawl's own HTML-to-text conversion.

WET is convenient: text is ready, files are small. The problem is that WET conversion keeps all visible text on the page. Menus, footers, "Related articles", cookie notices and share buttons all become text lines, interleaved with the article. You can try to remove those lines later with rules, but it is easier to never extract them.

The measured effect is large. FineWeb (Penedo et al., 2024) trained 1.71B-parameter models on 28B tokens of the same crawl, once from WET and once from trafilatura run on the WARC HTML, with only English filtering and no dedup. The trafilatura model was clearly better across the run. DCLM (Li et al., 2024) measured the same at 1B scale on their 22-task CORE score:

| Extractor | CORE | EXTENDED |
|---|---|---|
| resiliparse | 24.1 | 13.4 |
| trafilatura | 24.5 | 12.5 |
| Common Crawl WET | 20.7 | 12.2 |

Both main-content extractors beat WET, by 3.4 and 3.8 CORE points. (DCLM processed all three with the same RefinedWeb heuristic filters, so only the extractor differs.) DCLM chose resiliparse because it is about 8× faster than trafilatura with similar quality. OLMo 3 reused DCLM's resiliparse extraction.

### How main-content extractors work

A main-content extractor parses the HTML into a DOM tree (Document Object Model, the tree of tags) and decides which subtrees are the "main content". The signals are simple:

- **Tags and attributes**: `<nav>`, `<footer>`, `<aside>`, and class names like `menu`, `sidebar`, `cookie`, `share` mark boilerplate; `<article>`, `<main>`, `<p>` mark content.
- **Text density**: content blocks have long runs of text with few links; menus have short texts that are mostly links. A common feature is link density = characters inside `<a>` / all characters in the block.
- **Position and grouping**: a block of sibling `<p>` tags with long text is likely the article. Gopher's own MassiveWeb extractor used exactly this idea: coherent blocks of salient text occur in groups of semantic tags at the same tree level.

The three extractors you will meet:

- **trafilatura** (Barbaresi, 2021): Python, rule-based with fallbacks to readability-style algorithms. Used by RefinedWeb, FineWeb and FineWeb2.
- **resiliparse** (ChatNoir project, Bevendorff et al.): C++ core with Python bindings, `extract_plain_text(html, main_content=True)`. Used by DCLM and OLMo 3.
- **jusText** (Pomikálek, 2011): classifies paragraphs as good or boilerplate with length, link density and stop-word density. Used by Nemotron-CC.

A small test you can run (`uv run --with trafilatura --with resiliparse python extract.py`):

```python
import trafilatura
from resiliparse.extract.html2text import extract_plain_text

html = """<html><body><nav><a href='/'>Home</a> | <a href='/about'>About</a> | <a href='/shop'>Shop</a></nav>
<article><h1>How MinHash works</h1><p>MinHash estimates the Jaccard similarity of two sets. It keeps the minimum
hash value of each set under many random hash functions, and the fraction of matching minima is an unbiased estimate.</p>
<p>It is used to find near-duplicate web pages at the scale of billions of documents.</p></article>
<footer>Copyright 2024. Privacy policy. Cookie settings.</footer></body></html>"""

print(trafilatura.extract(html))                      # article only
print(extract_plain_text(html, main_content=True))    # article only
print(extract_plain_text(html))                       # everything, like WET
```

The first two calls return only the heading and the two paragraphs. The third returns `Home | About | Shop` at the top and `Copyright 2024. Privacy policy. Cookie settings.` at the bottom. That third output is what WET-style "all visible text" gives you, on every page of the crawl.

### Precision vs recall in extraction

Extraction has the classifier trade-off: high precision (remove all boilerplate) also removes real content such as captions, short paragraphs, tables and code; high recall keeps boilerplate too. Nemotron-CC (Su et al., 2024) compared jusText and trafilatura on 13 Common Crawl snapshots and counted the "high-quality" tokens (FineWeb-Edu classifier score 3 or more) after extraction and dedup:

| Extraction | Tokens | High-quality tokens |
|---|---|---|
| trafilatura + heuristic filters | 994B | 80B |
| jusText + heuristic filters | 1,380B | 104B |
| jusText, no heuristic filters | 1,804B | 127B |

jusText without heuristic filters gave 57.4% more high-quality tokens than trafilatura with filters. When your goal is a 15T+ token budget for a large model, the absolute count of good tokens matters more than the fraction, so Nemotron-CC chose the higher-recall extractor and then sorted documents into quality buckets with classifiers (D05).

### Keep structure that matters: math, code, lists

Generic extractors were built for news articles. They can damage content that matters a lot for an LLM:

- **Math**: formulas rendered as MathJax or as images. Llama 3 (2024) built a custom HTML parser, kept the image `alt` text because math is often there, and processed math and code pages to preserve structure.
- **Code**: `<pre>` and `<code>` blocks lose indentation if whitespace is collapsed. A Python block with no indentation is not Python.
- **Formatting**: Llama 3 also reported that Markdown markers in web text hurt a model trained mostly on web data, so they removed them. That is one lab's measured result, not a law; test it in your own ablations.

Practical rule: keep newlines, keep indentation inside code blocks, keep list bullets, and keep `alt` text. Specialized math and code extraction is covered in D06.

### PDFs: route to text extraction or VLM OCR

Common Crawl also holds PDFs: papers, reports, manuals. Since 2025 they are a standard pretraining source. HTML extractors do not work on them, and a PDF is one of two kinds:

- **Born-digital** (exported from Word or LaTeX): the text is stored in the file. A parser such as Docling reads it cheaply on CPUs. Weak points: tables, formulas, reading order in multi-column layouts.
- **Scanned** (or text inside images): there is no stored text, so you need OCR. In 2025-2026 that means a small vision-language model (VLM, a model that reads page images and writes text) of about 1-7B parameters on GPUs, far more expensive per page.

So the 2025 design is a **router**. FinePDFs (Hugging Face, 2025) labelled 1,350 PDFs by hand, trained an XGBoost classifier on document and page features, and sent born-digital PDFs to Docling and scanned (or truncated) ones to the RolmOCR VLM. Result: about 3T tokens, 475M documents, 1,733 language-script pairs. Two findings to reuse. First, it applied none of the heuristic rules in this lesson; it removed repeated page headers and footers, dropped near-empty pages where the OCR model hallucinated text, and ran one model-based spam filter. Rules tuned on HTML should not be assumed to transfer. Second, PDF-only data trained models nearly as good as SmolLM3's web mix and mixing the two helped clearly, but the authors advise keeping PDFs below 25% of the mix. PDF documents are about twice as long as web pages on average, a long-context source (D09).

Other labs: Qwen3 (May 2025) used Qwen2.5-VL to recognize text in "PDF-like documents" and Qwen2.5 to refine it, which gave "trillions" of tokens. OLMo 3 (Nov 2025) put 805B tokens of science PDFs, converted with its olmOCR, into its 5.9T-token mix (13.6%). [olmOCR 2](https://arxiv.org/abs/2510.19817) (Oct 2025) trains its 7B OCR model with RL whose rewards are binary unit tests on synthetic pages with known content (for example "this table cell holds 3.2"); the largest gains were on formulas, tables and multi-column layouts.

### LLMs as extractors (2026)

Generative Curation (GC-LLM; Ryan et al., Dec 2026) gives an LLM the raw HTML and a written specification of good training data; the LLM writes the training text or discards the page. On a fixed Common Crawl pool it kept 13.5× the tokens of DCLM and 1.3× those of Nemotron-CC, with up to 12.9% lower bits per byte at 157M-2.9B parameters. To make it affordable they distilled it into a cascade (fastText, a 26M transformer, a 68M BERT) that agrees with the LLM on 94.6% of decisions. The cascade extracts text with a fork of resiliparse instead of letting a model rewrite the page, because LLM rewriting can hallucinate. It is one recent result; rule-based extractors remain the default.

## URL filtering and blocklists

### Domain blocklists and URL scores

URL filtering is the cheapest filter: it reads only the URL. It targets adult content, malware, fraud and spam sites. Two tools:

1. **Domain blocklists.** FineWeb used the UT1 blocklist from the Université Toulouse Capitole, a public list of domains by category. RefinedWeb aggregated a blocklist of 4.6M domains.
2. **URL word scores.** A curated list of words, each with a severity weight. Sum the weights of words in the URL; drop the URL above a threshold. A soft score is better than "drop if any bad word appears".

Both have false positives. RefinedWeb reported that common blocklists include popular blogging platforms and pop-culture sites, and that word-based rules such as C4's bad-word list block medical and legal pages. Gopher's authors avoided word lists for the same reason: such lists have been found to remove inoffensive text from and about minority groups (Dodge et al., 2021). Whole-domain blocks on user-content platforms (a blog host, a forum) remove millions of good pages because of a few bad ones. Block at the subdomain or URL level for those.

### URL rules for other purposes

URL rules are also how you control overlap with your other sources:

- **Remove sources you ingest separately.** RefinedWeb removed Wikipedia, arXiv and other curated domains, which enter the mixture through their own pipelines (D02); otherwise Wikipedia is seen twice.
- **Remove benchmark hosts.** Pages that host test sets are a contamination risk (D13).
- **Upweight or route domains.** URL patterns also send pages to specialized pipelines (math, code, forum, D06).

URL filtering is a coarse, fast prior: it never replaces content filters, but it removes the worst parts of the web before you spend CPU on extraction.

## Language identification

### How fastText LID works

Language identification (LID) answers "which language is this document in, and how sure are you?". The standard tool is fastText `lid.176` (Joulin et al., 2016): a linear classifier over bag-of-character-n-gram embeddings with a softmax over 176 language labels. It was trained on Wikipedia, Tatoeba and SETimes. `lid.176.bin` is 126 MB; the compressed `lid.176.ftz` is 917 kB.

The model computes, for document $x$ with character n-grams $g \in G(x)$,

$$h = \frac{1}{|G(x)|}\sum_{g \in G(x)} e_g, \qquad p(\ell \mid x) = \operatorname{softmax}(W h)_\ell,$$

where $e_g$ is the learned embedding of n-gram $g$, $W$ is the output matrix and $\ell$ is a language label. The "confidence" you threshold is $\max_\ell p(\ell \mid x)$. (The released model uses character n-grams of length 2-4, 16-dimensional embeddings and a hierarchical softmax, a tree-shaped and faster approximation of the plain softmax; the idea is the same.)

```python
import fasttext  # uv run --with fasttext-numpy2 ...
model = fasttext.load_model("lid.176.ftz")

def lid(text: str) -> tuple[str, float]:
    labels, probs = model.predict(text.replace("\n", " "), k=1)  # predict() rejects newlines
    return labels[0].removeprefix("__label__"), float(probs[0])
```

Real outputs of `lid.176.ftz`:

| Input | Top label | Confidence |
|---|---|---|
| "The cat sat on the mat and looked out of the window." | en | 0.921 |
| "Le chat est assis sur le tapis." | fr | 0.942 |
| "Watoto wanapenda kucheza mpira kila jioni baada ya shule." (Swahili) | sw | 0.227 |
| "Home \| About \| Shop \| Login" | de | 0.213 |
| "def f(x): return x + 1" | es | 0.266 |

Three lessons from this table. Clean prose in a high-resource language gets high confidence. A menu or a code line gets a random low-confidence label, so the threshold also works as a cheap "is this prose?" filter. A correct Swahili sentence also gets low confidence, because lid.176 saw little Swahili. A single threshold of 0.65 would throw away the Swahili along with the menu.

### Choosing thresholds

Thresholds used in practice:

| Dataset | Tool | Rule |
|---|---|---|
| C4 (2019) | langdetect | English with probability ≥ 0.99 |
| CCNet (2019) | fastText lid.176 | top language score > 0.5 |
| RefinedWeb (2023), FineWeb (2024) | fastText lid.176 | English score ≥ 0.65 |
| Nemotron-CC (2024) | pycld2 and fastText lid.176 | English score ≥ 0.3 |
| FineWeb2 (2025) | GlotLID | per-language threshold, see below |

A higher threshold gives purer but fewer documents, and it removes mixed-language pages, short pages and pages with code or tables. C4's 0.99 is very strict; Nemotron-CC's 0.3 fits its "keep more tokens" goal and lets later quality classifiers decide.

LID gives one label per document, but documents can be mixed: a Hindi news page with an English navigation bar gets one label. Good extraction (which removes the navigation bar) makes LID more accurate; CCNet likewise found that paragraph dedup before LID removed English boilerplate from non-English pages.

### GlotLID and the long tail of languages

lid.176 covers 176 languages, but there are thousands of written languages on the web. GlotLID (Kargaran et al., 2023) is a fastText model trained on curated data for 1,665 languages in its first paper, labelled by ISO 639-3 code plus script (`arb_Arab` and `arb_Latn` are separate labels); FineWeb2 used a later version with 1,880 languages. GlotLID also has labels for unsupported scripts and common "noise" formats, so junk is less often forced into a real language. FineWeb2 (Penedo et al., 2025) compared the two tools by training models: GlotLID was better on higher-resource canary languages and slightly behind lid.176 on lower-resource ones, and they chose it for its coverage of more than 1,000 languages.

FineWeb2 trained small models per language at different thresholds and found that the best threshold differs: Arabic and Russian preferred high thresholds (above 0.8), Swahili about 0.3. They set the threshold for language $L$ from the distribution $X_L$ of GlotLID confidence scores of documents labelled $L$:

$$\tau_L = \max\{0.3,\ \min\{0.9,\ \operatorname{Med}(X_L) - \sigma(X_L)\}\}.$$

Intuition: if typical documents of a language get confidence 0.95 with a small spread, a document at 0.6 is suspicious. If typical documents get 0.4, a fixed 0.65 cut would delete the language. For a 30-40B multilingual model this matters: without per-language thresholds, low-resource languages lose most of their data. Multilingual data mixing is covered in D06.

## Heuristic quality filters

### Line-level vs document-level

Two kinds of rule:

- **Line-level** rules edit a document: they delete lines that look like boilerplate and keep the rest. C4's "keep only lines ending in terminal punctuation" is line-level. RefinedWeb's line-wise corrections remove lines such as social-media counters ("3 likes") and navigation buttons.
- **Document-level** rules compute statistics over the whole document and keep or drop it. All Gopher rules and the FineWeb custom filters are document-level.

Line-level rules keep more tokens but can leave holes (a recipe without its ingredient list). RefinedWeb's safeguard: if line corrections remove more than 5% of a document, drop the whole document. Document-level rules are easier to ablate: each is one binary decision with a threshold.

### Gopher quality rules

The Gopher paper (Rae et al., 2021) defined MassiveWeb's quality rules. They are simple, transparent and still used by FineWeb, DCLM (through RefinedWeb) and OLMo 3. Remove a document if:

| Rule | Remove when |
|---|---|
| Word count | fewer than 50 or more than 100,000 words |
| Mean word length | outside 3 to 10 characters |
| Symbol-to-word ratio | more than 0.1 for `#` or for ellipsis (`...`, `…`) |
| Bullet lines | more than 90% of lines start with a bullet |
| Ellipsis lines | more than 30% of lines end with an ellipsis |
| Alphabetic words | fewer than 80% of words contain an alphabetic character |
| Stop words | fewer than 2 of: the, be, to, of, and, that, have, with |

What they catch: empty pages and giant dumps (word count); URLs, base64 and `a b c 1 2` token soup (word length); hashtag spam and "Read more..." listing pages (symbols, ellipsis lines); link and keyword lists (bullets); number tables (alphabetic words); and keyword lists that pass LID as English but have no grammar (stop words). The stop-word rule breaks first in other languages; FineWeb2 replaced the fixed list with per-language lists chosen from word frequencies.

### C4 rules

C4 (Raffel et al., 2020) cleaned one month of WET text with these rules:

- Keep only lines that end in terminal punctuation (period, exclamation mark, question mark, end quotation mark). Line-level.
- Keep only lines with at least 5 words. Drop pages with fewer than 3 sentences.
- Drop pages that contain any word from the "List of Dirty, Naughty, Obscene or Otherwise Bad Words".
- Remove lines with the word "Javascript" (warnings to enable JavaScript).
- Drop pages with "lorem ipsum" (placeholder text).
- Drop pages with a curly bracket `{` (code).
- Remove citation markers like `[1]`, `[citation needed]`.
- Remove lines with "terms of use", "privacy policy", "cookie policy", "uses cookies", "use of cookies", "use cookies".
- Deduplicate: keep only one of any three-sentence span that occurs more than once.

FineWeb tested the C4 rules one by one on a base-filtered crawl. The terminal punctuation rule gave the largest single gain on HellaSwag, but it removed about 30% of all tokens. The curly bracket rule removed 2.8% of tokens and the word-length rule 4.3%; the `lorem ipsum`, `javascript` and policy rules each removed less than 0.5%. "All C4 rules except terminal punctuation" performed better than terminal punctuation alone while removing only about 7% of tokens, so FineWeb applied all C4 rules except that one.

Two warnings. The bad-word rule removes medical, legal and LGBTQ+ content along with porn; modern pipelines use URL lists and classifiers instead (D05). The curly-bracket rule deletes every page with code or LaTeX; it is fine for C4's purpose, but a 2026 model needs code and math, which come from dedicated pipelines (D06).

### FineWeb custom filters and how to find a threshold

FineWeb's method for inventing new rules is the reusable part. They:

1. Took two versions of one crawl: a known "better" one and a known "worse" one (individually vs globally deduplicated 2013-48, see D04).
2. Computed more than 50 document statistics on both (line counts, line and word lengths, repetition metrics).
3. Kept the statistics whose histograms differed between the two, and chose thresholds in regions where the worse dataset had more mass.
4. Trained 28B-token ablation models for 16 candidate rules and kept the three with clear gains.

The three rules (remove the document when):

| Rule | Threshold | Tokens removed |
|---|---|---|
| Fraction of lines ending with punctuation | ≤ 0.12 | 10.14% |
| Fraction of characters in duplicated lines | ≥ 0.1 | 12.47% |
| Fraction of lines shorter than 30 characters | ≥ 0.67 | 3.73% |

Together they removed about 22% of tokens (less than the 26.3% sum, because the rules overlap) and improved the aggregate score by "about 1%" at 28B tokens. The first rule is a soft version of C4's terminal punctuation rule: instead of deleting every line without a period, drop only documents where almost no line ends like a sentence. It removes 10% of tokens instead of 30%.

### Worked example: two pages through the rules

```python
import string
STOP = {"the", "be", "to", "of", "and", "that", "have", "with"}

def doc_stats(text: str) -> dict[str, float]:
    words = text.split()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    seen, dup_chars = set(), 0
    for l in lines:
        dup_chars += len(l) if l in seen else 0
        seen.add(l)
    return {
        "n_words": len(words),
        "stop_words": len({w.lower().strip(string.punctuation) for w in words} & STOP),
        "frac_lines_end_punct": sum(l.endswith((".", "!", "?", '"')) for l in lines) / len(lines),
        "frac_short_lines": sum(len(l) < 30 for l in lines) / len(lines),
        "dup_line_char_frac": dup_chars / sum(map(len, lines)),
    }
```

A shop page (9 lines: `Home`, `Shop`, `Cart (0)`, `Cheap watches cheap watches best price`, `Buy now`, the same watch line again, `Free shipping on all orders`, `Home`, `Login`) gives 25 words, 0 stop words, 0.0 of lines ending with punctuation, 0.778 short lines and 0.311 of characters in duplicated lines. It fails Gopher word count (25 < 50), Gopher stop words (0 < 2), FineWeb punctuation (0.0 ≤ 0.12), FineWeb short lines (0.778 ≥ 0.67) and FineWeb duplicated lines (0.311 ≥ 0.1). A normal 4-line technical paragraph (more than 50 words, several stop words, every line a sentence ending in a period, no repeated lines) passes all of them.

Real pages are less clear-cut. That is why each threshold should come from an ablation, not from intuition.

## Repetition filters, boilerplate removal and normalization

### Gopher repetition rules

Repetitive documents are usually low value (spam, auto-generated pages, error logs), and repeated text is a known cause of degenerate repetitive generation. Gopher measures repetition inside one document in several ways and removes the document if any measure is above its limit:

| Statistic | Max |
|---|---|
| Fraction of lines that are duplicates of an earlier line | 0.30 |
| Fraction of paragraphs that are duplicates | 0.30 |
| Fraction of characters in duplicate lines | 0.20 |
| Fraction of characters in duplicate paragraphs | 0.20 |
| Fraction of characters in the most frequent 2-gram / 3-gram / 4-gram | 0.20 / 0.18 / 0.16 |
| Fraction of characters in duplicated 5- to 10-grams | 0.15, 0.14, 0.13, 0.12, 0.11, 0.10 |

The n-gram statistics, precisely. Let the document be a word sequence $w_1, \dots, w_N$ and let $c(w)$ be the character length of word $w$. Total characters $C = \sum_i c(w_i)$.

- **Top n-gram fraction** for $n \in \{2,3,4\}$: find the most frequent word n-gram $g^*$. Mark every word covered by any occurrence of $g^*$. The statistic is $\sum_{i \text{ marked}} c(w_i) / C$.
- **Duplicated n-gram fraction** for $n \in \{5,\dots,10\}$: mark every word covered by an n-gram that occurs more than once in the document. The statistic is $\sum_{i \text{ marked}} c(w_i) / C$.

Each word counts once even if several overlapping n-grams cover it. Without that rule, overlapping n-grams would count characters many times and the fraction could exceed 1. (Implementations differ in a detail: Gopher's text is ambiguous about whether the first occurrence counts; lab L13 counts only the repeated occurrences, scanning left to right.)

Why short n-grams use the top n-gram and long ones use all duplicates: a frequent 2-gram such as "of the" is normal, so only an extreme concentration on one 2-gram is suspicious. Any repeated 10-gram is already unusual in natural prose, so all of them count. The limits fall as $n$ grows for the same reason.

### Boilerplate removal across documents

Some boilerplate passes every in-document rule: a 40-word copyright notice with proper sentences appears once per page, but on a million pages of the same site. Rules that look at one document cannot see it. Three cross-document tools handle it:

- **Line or paragraph frequency.** Count how many documents contain each (normalized) line; delete lines that occur too often. CCNet found that duplicated paragraphs are 70% of the text in a snapshot. Llama 3 removed lines that occurred more than 6 times in each bucket of 30M documents and reported that it also removed some frequent high-quality text but still gave strong gains.
- **Site-level templates.** Lines that appear on most pages of one domain are template text.
- **Substring dedup** with suffix arrays.

These are deduplication methods; the math and costs are in D04.

### Templated and AI-generated pages (2025-2026)

A newer kind of junk passes every rule above. Programs fill one template with different slot values ("Best hotels in {city}") millions of times, and a growing share of new web text is LLM output. Such pages are fluent, end lines with periods and contain stop words, so Gopher, C4 and FineWeb rules keep them. Training on them over-weights a few templates and, for model output, risks model collapse: models trained on model output lose the rare, long-tail parts of the real distribution.

- **[DeepSeek-R1](https://arxiv.org/abs/2501.12948)** (arXiv v2, Jan 2026): DeepSeek-V3-Base saw only web pages and e-books, but "some web pages contain a significant number of OpenAI-model-generated answers".
- **DeepSeek-V4** (Apr 2026): "filtering strategies to remove batched auto-generated and templated content, thereby mitigating the risk of model collapse." Method not disclosed.
- **GLM-5** (Feb 2026): math and science pipelines "strictly avoid the use of synthetic, AI-generated, or template-based data."

The labs do not publish their filters. A starting point to ablate: find many pages of one site that share a skeleton and differ only in a few words (near-duplicate detection with the varying words masked, D04), and add a classifier for model-written text (D05). This does not contradict D08: labs add synthetic data on purpose and under control, and remove uncontrolled model output.

### Unicode and whitespace normalization

The same visible text can have many byte encodings. Normalization makes equal-looking text equal in bytes. This helps hashing (dedup), rule statistics and the tokenizer. Unicode defines four normal forms; two matter here:

- **NFC** (canonical composition): combines a base letter and a combining mark into one code point where one exists: `i` followed by a combining diaeresis (2 code points) becomes `ï` (1 code point). It never changes meaning. Safe for all training text.
- **NFKC** (compatibility composition): NFC plus compatibility mappings that drop formatting distinctions. Real outputs:

| Input | NFC | NFKC |
|---|---|---|
| `ﬁnance` (ligature) | `ﬁnance` | `finance` |
| `Ｈｅｌｌｏ` (full-width) | `Ｈｅｌｌｏ` | `Hello` |
| `E = mc²` | `E = mc²` | `E = mc2` |
| `x₁ + x₂` | `x₁ + x₂` | `x1 + x2` |
| `½ cup` | `½ cup` | `1⁄2 cup` |
| `a`+NBSP+`b` | unchanged | `a b` |

NFKC fixes ligatures and full-width characters, but it changes math: $mc^2$ becomes $mc2$. A safe policy is NFC on the stored training text, and NFKC (plus lowercasing, digit masking, punctuation removal) only on the keys used for matching, such as dedup hashes and rule statistics. CCNet did exactly this for paragraph hashes: lowercase, replace digits with 0, remove Unicode punctuation and accents.

Other normalization steps:

- **Invisible characters**: zero-width space U+200B, soft hyphen U+00AD and other format characters (Unicode category `Cf`) survive NFKC. They split words invisibly and break dedup. Delete them (but keep the zero-width joiner in scripts and emoji that need it, if you care about those).
- **Control characters** (category `Cc`): delete everything except `\n` and `\t`.
- **Mojibake**: UTF-8 bytes decoded as Windows-1252, for example `cafÃ©`. The `ftfy` library repairs it: `ftfy.fix_text("cafÃ© â€” naÃ¯ve")` returns `café — naïve`.
- **Whitespace**: convert `\r\n` to `\n`, collapse runs of spaces, cap runs of blank lines at one. Do not collapse leading spaces inside code blocks.

```python
import unicodedata, re

def normalize_for_training(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    keep = "\n\t\u200d"  # newline, tab, zero-width joiner (emoji, Indic scripts)
    text = "".join(c for c in text if c in keep or unicodedata.category(c) not in ("Cc", "Cf"))
    text = re.sub(r"[ \u00a0]+\n", "\n", text)      # trailing spaces
    return re.sub(r"\n{3,}", "\n\n", text).strip()  # at most one blank line

def key_for_matching(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"\d", "0", text)
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())
```

Lab L13 uses NFKC on the training text for simplicity; in your own pipeline decide based on how much math and code you keep.

## Measuring filter impact with small-model ablations

### Why you cannot judge a filter by reading samples

Looking at what a filter removes catches bugs, but human judgments of "quality" do not predict model gains well: C4's terminal-punctuation rule looks harsh yet gave the biggest single HellaSwag gain. The reliable test is a data ablation: train models on the filtered and unfiltered data and compare downstream scores.

### The ablation recipe

FineWeb's recipe, typical of 2024-2026 practice:

- **Fixed model and training recipe.** 1.71B parameters (Llama architecture), sequence length 2,048, batch about 2M tokens, GPT-2 tokenizer. Only the data changes.
- **Fixed token budget.** About 28B tokens per filter ablation, roughly Chinchilla-optimal for 1.71B parameters; 350B tokens for a few dedup ablations and final confirmations.
- **Same number of tokens, randomly sampled** from each data version. A filter that removes 30% of data is compared at equal training tokens, not equal raw data.
- **Two seeds per variant**, each with a different random data subset and initialization, then averaged.
- **Benchmarks chosen for signal at small scale**: low seed variance, near-monotonic improvement, scores above random (FineWeb: HellaSwag, ARC, PIQA, MMLU and four more).

DCLM fixes everything except the data at five scales (400M-1x to 7B-2x) and reports CORE, the average over 22 tasks with each task rescaled so 0 is random and 1 is perfect. DataDecide (Magnusson et al., 2025) trained models up to 1B on 25 corpora with 3 seeds and found that ranking datasets with a single small model (about 150M parameters) predicts the better dataset at 1B in about 80% of pairwise comparisons.

### Compute cost: a worked example

Training compute is about $6ND$ FLOPs for $N$ parameters and $D$ tokens (M12). One FineWeb filter ablation:

$$6 \times 1.71\times10^{9} \times 28\times10^{9} \approx 2.87\times10^{20}\ \text{FLOPs}.$$

An H100 has about 989 TFLOP/s of dense bf16 peak. At 40% model FLOPs utilization (MFU), that is about $4\times10^{14}$ FLOP/s, so one run takes $2.87\times10^{20} / 4\times10^{14} \approx 7.2\times10^5$ s ≈ 200 GPU-hours. Two seeds per variant and 16 candidate rules is $16 \times 2 \times 200 \approx 6{,}400$ GPU-hours. FineWeb's whole project (more than 70 models, some at 350B tokens) took about 80,000 H100 hours. DCLM's own table gives 240 H100-hours for one 1B-1x run (1.4B parameters, 28.8B tokens).

Compare with the target: a 32B model on 20T tokens is $6 \times 32\times10^9 \times 20\times10^{12} = 3.84\times10^{24}$ FLOPs, about 13,000 times one ablation. Spending a few percent of the final budget on data ablations is cheap insurance.

### Reading the results

- **Noise floor first.** Train two seeds of the same data. If seed-to-seed differences are 0.5 points, a 0.3-point gain means nothing.
- **Look at the whole curve**, not one checkpoint. FineWeb plotted aggregate accuracy over training tokens.
- **Track token yield.** A filter that gains 1 point but removes 50% of tokens may cost you more later, when you must repeat data to reach 20T tokens (D07). Report "score at equal tokens" and "tokens left" together.
- **Small-scale results do not always transfer.** Some effects (for example, gains on hard benchmarks such as MMLU) appear only at larger scale. Confirm the final recipe at a larger scale, as FineWeb did at 350B tokens and DCLM at 7B.

## Worked example: the funnel for a 32B model

You want about 20T tokens for a 32B dense model (well past Chinchilla's 20 tokens per parameter = 640B; see M12 for why). How much English web text do heuristics leave you? Use FineWeb's published numbers for 96 Common Crawl snapshots:

| Stage | Tokens (GPT-2 tokenizer) |
|---|---|
| Trafilatura + URL filter + English LID ≥ 0.65 + Gopher rules ("base filtering") | about 36T |
| + MinHash dedup per snapshot (D04) | about 20T |
| + C4 rules (no terminal punct) + 3 custom rules → FineWeb | about 15T |

So English heuristic-cleaned web is about 15T tokens. Model-based filters (D05) then keep much less: DCLM keeps the top 10% by classifier score, and FineWeb-Edu is 1.3T tokens. A 20T budget cannot be "top 10% of English web" without heavy repetition. So 2025-2026 recipes combine higher-recall extraction and looser rules on top buckets (Nemotron-CC), multilingual data (FineWeb2), PDFs, code and math (D06), synthetic rephrasing (D08), and controlled repetition of the best data (D07). The heuristic stage should not throw away good tokens it cannot judge.

## How frontier labs do it

The 2023-2024 open recipes, still the baseline:

- **FineWeb (Hugging Face, 2024).** Trafilatura on WARC; UT1 blocklist; lid.176 English ≥ 0.65; Gopher rules; C4 rules except terminal punctuation; the three custom rules; per-snapshot MinHash; e-mail and IP anonymization. About 15T tokens from 96 snapshots, built with the open `datatrove` library.
- **DCLM (2024).** Resiliparse on all pre-2023 Common Crawl (240T tokens); RefinedWeb heuristics; Bloom-filter dedup; then a fastText quality classifier keeping the top 10% (D05).
- **Llama 3 (Meta, 2024).** Custom HTML parser that keeps math `alt` text and removes Markdown; Gopher n-gram repetition rules; "dirty word" counts for adult sites missed by blocklists; a token-distribution KL-divergence filter for documents with many outlier tokens; line-level dedup.
- **Nemotron-CC (NVIDIA, 2024).** jusText for recall; LID threshold 0.3; heuristic filters only on the low-quality classifier buckets, because the filters removed 18.1% of the high-quality tokens (127B to 104B with jusText).

2025-2026 changes:

- **FineWeb2 (2025).** GlotLID with per-language thresholds; per-language stop words and filter thresholds tuned on nine canary languages. Supersedes "one English-tuned rule set for all languages".
- **OLMo 3 (Ai2, Nov 2025).** 104 dumps; resiliparse (reusing DCLM-Pool); DCLM's heuristics plus two MADLAD-400 sentence rules (chosen by ablation from a larger set); lid.176 English ≥ 0.65. 252.6B documents became about 38.7B before dedup.
- **[FinePDFs](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) (2025).** PDF routing (Docling vs RolmOCR), no heuristic rules, keep PDFs below 25% of the mix.
- **[Qwen3](https://arxiv.org/abs/2505.09388) (Alibaba, May 2025).** 36T tokens in 119 languages; Qwen2.5-VL reads PDF-like documents and Qwen2.5 refines the text; more than 30T tokens labelled for educational value, field, domain and safety, then mixed per document. Rule-level details are not published.
- **[DeepSeek-V4](https://arxiv.org/abs/2606.19348) (preview report, Apr 2026).** On top of DeepSeek-V3's data: a filter for "batched auto-generated and templated content", more multilingual data, emphasis on long documents; 32-33T tokens. Methods and thresholds are not disclosed.
- **[GLM-5](https://arxiv.org/abs/2602.15763) (Zhipu, Feb 2026).** Excludes synthetic, AI-generated and template-based data from its math and science corpora.
- **[Generative Curation](https://arxiv.org/abs/2612.02061) (Stanford, Dec 2026).** LLM extraction and filtering under a written spec, distilled to a cheap cascade; 17.1T-token Atlantic-CC. Not yet used in a published frontier model.
- **Closed labs.** Model cards (Gemini 3, GPT-5, Claude) name only generic steps (deduplication, quality and safety filtering, personal-data reduction), with no rules or thresholds.

## Common mistakes and misconceptions

- "WET text is good enough, the filters will clean it" → Re-extracting from WARC with a main-content extractor was worth 3.4-3.8 CORE points at 1B scale in DCLM. Rules applied after the fact cannot fully separate menus from content once they are merged into one text.
- "A stricter filter is a better filter" → Each rule must be judged at equal training tokens and by tokens left. C4's terminal-punctuation rule removes 30% of tokens; FineWeb's softer version removes 10% and works better combined with other rules.
- "One LID threshold for all languages" → Confidence distributions differ by language. A 0.65 cut that is fine for English deletes most Swahili; use per-language thresholds (FineWeb2) or at least check yield per language.
- "Bad-word lists are a safe way to remove adult content" → They also remove medical, legal and minority-group content (Dodge et al., 2021). Use URL lists, weighted scores and classifiers (D05).
- "NFKC everything" → NFKC turns `mc²` into `mc2` and `x₁` into `x1`. Use NFC for training text and NFKC only for matching keys.
- "Heuristic rules are language-neutral" → Stop words, mean word length and punctuation rules are English-tuned. Chinese has no spaces between words; Thai has no sentence-ending period. Retune per language.
- "If the samples look clean, the filter works" → Visual inspection finds bugs, not gains. Only small-model ablations with seeds and a noise floor tell you whether a filter helps.
- "Fluent text that passes the rules is human text" → Templated pages and LLM output pass Gopher, C4 and FineWeb rules. DeepSeek-V4 and GLM-5 (2026) add explicit filters for templated and AI-generated content.
- "Clean first, decide the token budget later" → For a 15-36T token target, aggressive early filtering can leave too few unique tokens. Plan the budget (D01, D07) before choosing how hard to filter.

## Lab

Lab L13 builds the rule-based cleaning stage in `labs/l13_cleaning/`: Unicode normalization (NFKC, invisible characters, whitespace), the seven Gopher quality rules, the Gopher repetition statistics and thresholds (duplicate lines and paragraphs, top 2-4-gram and duplicated 5-10-gram character fractions), the C4 page and line rules, regex redaction of e-mail addresses, IPv4 addresses and phone numbers (PII is covered in D05), and a `clean_document` function that chains normalization, the Gopher quality and repetition rules and redaction (the C4 rules stay a separate function, `c4_clean`). Read `labs/l13_cleaning/README.md` first.

```bash
uv run pytest tests/labs/test_l13_cleaning.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l13_cleaning.py   # your attempt
```

Stretch: add the three FineWeb custom filters and print the fraction of documents each rule removes on 1,000 documents from a real WET file.

## Read more

- [The FineWeb Datasets (Penedo et al., 2024)](https://arxiv.org/abs/2406.17557) — the best documented ablation study of extraction, filters and dedup; read Sections 3.2-3.6.
- [DataComp-LM / DCLM (Li et al., 2024)](https://arxiv.org/abs/2406.11794) — extraction comparison, RefinedWeb reproduction, and the multi-scale data benchmark.
- [The RefinedWeb Dataset for Falcon LLM (Penedo et al., 2023)](https://arxiv.org/abs/2306.01116) — URL filtering, line-wise corrections and the "web only" argument.
- [Scaling Language Models: Gopher (Rae et al., 2021)](https://arxiv.org/abs/2112.11446) — Appendix A.1.1 defines the quality and repetition rules used everywhere since.
- [Exploring the Limits of Transfer Learning: T5 and C4 (Raffel et al., 2020)](https://arxiv.org/abs/1910.10683) — Section 2.2 lists the original C4 rules.
- [FinePDFs dataset card (Hugging Face, 2025)](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) — the PDF pipeline: XGBoost routing, Docling vs RolmOCR, dedup, and the <25% mixing advice.
- [GlotLID (Kargaran et al., 2023)](https://arxiv.org/abs/2310.16248) — language ID for 1,665 languages and the problems of the long tail.
- [FineWeb2 (Penedo et al., 2025)](https://arxiv.org/abs/2506.20920) — adapting every stage to more than 1,000 languages with per-language thresholds.
- [Nemotron-CC (Su et al., 2024)](https://arxiv.org/abs/2412.02595) — why extractor recall and selective heuristic filtering matter for long token horizons.
- [Resiliparse HTML2Text documentation](https://resiliparse.chatnoir.eu/en/stable/man/extract/html2text.html) — the fast extractor used by DCLM and OLMo 3, with its `main_content` options.
- [Generative Curation Yields Bigger and Better Data (Ryan et al., 2026)](https://arxiv.org/abs/2612.02061) — LLM-based extraction and filtering, and how it was distilled into a cheap cascade.
- [DataDecide (Magnusson et al., 2025)](https://arxiv.org/abs/2504.11393) — how well small-model ablations predict which dataset wins at larger scale.

## Key terms

- **WARC** — Web ARChive file: raw HTTP responses including HTML, the input for custom extraction.
- **WET** — Common Crawl's plain-text extraction of WARC pages; keeps all visible text including boilerplate.
- **Main-content extraction** — selecting the article-like part of an HTML page and dropping navigation, footers and ads.
- **URL blocklist** — list of domains or URLs removed before any processing, usually for adult content, malware or spam.
- **Language identification (LID)** — predicting a document's language and a confidence score, e.g. with fastText lid.176 or GlotLID.
- **Gopher rules** — MassiveWeb's document-level quality and repetition heuristics (Rae et al., 2021).
- **Line-level filter** — a rule that deletes individual lines and keeps the rest of the document.
- **Document-level filter** — a rule that keeps or drops a whole document based on document statistics.
- **Duplicated n-gram character fraction** — share of a document's word characters covered by word n-grams that occur more than once in it.
- **NFC / NFKC** — Unicode normal forms; NFC composes characters without changing meaning, NFKC also folds compatibility variants such as ligatures and superscripts.
- **Mojibake** — garbled text from decoding bytes with the wrong encoding, e.g. `cafÃ©`.
- **Data ablation** — training identical small models on data variants to measure the effect of one processing choice.
- **Token yield** — number of tokens left after a filter; must be reported with the quality gain.
- **Born-digital vs scanned PDF** — a PDF with stored text (parse it on CPU) vs one that is only page images (needs OCR).
- **VLM OCR** — reading page images with a small vision-language model to produce text; used for scanned PDFs.
- **Templated content** — pages generated by filling one template with different slot values; fluent but repetitive across a site.
- **Model collapse** — loss of rare, long-tail content when models are trained on uncontrolled model-generated text.
