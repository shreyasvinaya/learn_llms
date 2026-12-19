# D02 · Pretraining Data Sources and Licensing

> A 30-40B model needs 10-20T tokens, and every one of them comes from somewhere with an owner, a license and possibly personal data in it. You need to know where trillions of good tokens actually come from, which open corpora give you a head start, and which sources can get your model pulled from a market.

## Learning goals

- You can explain what Common Crawl is, how its crawls are named and released, and what WARC, WAT and WET files contain, and estimate the size of one crawl.
- You can list the main non-web sources (code, books, papers, Wikipedia, math, forums, patents, government data, transcripts) with their typical license and risk.
- You can compare the major open corpora (C4, The Pile, RedPajama-v2, Dolma, FineWeb, FineWeb-Edu, FineWeb2, DCLM, Nemotron-CC, The Stack v2, Common Pile, Common Corpus) by size, source, filtering and license.
- You can describe the 2025-2026 legal picture: US fair use rulings, the EU text-and-data-mining opt-out and AI Act duties, robots.txt and AI crawler opt-outs, terms of service, and GDPR for personal data.
- You can write a data card and track per-document provenance so you can answer "where did this come from and may we use it?".
- You can build a source inventory for your own 30-40B model with token counts, licenses, risk tiers and epoch checks.

## Watch first

- **Core:** [Stanford CS336 Language Modeling from Scratch, Spring 2026, Lecture 13: Data (Sources, Datasets)](https://www.youtube.com/watch?v=-qm0ln33G24) — Stanford Online, ~82 min. The best single tour of pretraining data sources, with the legal questions. (Embedding is off; open it on YouTube.)
- [Exploring Common Crawl: The Web's Open Archive | Extract Data Live](https://www.youtube.com/watch?v=f2df6Gxd-Rs) — Extract Summit, ~35 min. Watch for the crawl layout, the index, and fetching only the records you need.
- [Consent in Crisis: The Rapid Decline of the AI Data Commons](https://www.youtube.com/watch?v=F0iGBl-zoAs) — Shayne Longpre, Plamadiso (Platforms, Markets & Digital Society) channel, ~37 min. Watch for the robots.txt and ToS audit, and why a corpus usable in 2023 may not be in 2026.
- [FineWeb2: One Pipeline to Scale Them All — Adapting Pre-Training Data Processing to Every Language](https://www.youtube.com/watch?v=eboy9NyLed8) — Conference on Language Modeling (COLM 2025), ~14 min. Watch for how one pipeline is adapted to 1,000+ languages.
- [Large Language Models Meet Copyright Law](https://www.youtube.com/watch?v=MFKV48ikV5E) — Pamela Samuelson, Simons Institute, ~70 min. The fair use factors applied to training; from 2023, so use it for the framework, not the rulings.

## Common Crawl

### What Common Crawl is

Common Crawl is a non-profit that has crawled the public web regularly since 2008 and gives the data away free on AWS ([overview](https://commoncrawl.org/overview)). GPT-3, C4, RefinedWeb, Dolma, FineWeb, DCLM and Nemotron-CC all use it as their main web source.

Three things to know before you rely on it:

1. **It is a sample, not the web.** Each crawl visits a few billion pages chosen by a prioritized frontier (links from previous crawls, sitemaps). Popular sites are over-represented; deep, logged-in and JavaScript-only pages are missing.
2. **It respects robots.txt at crawl time.** Its crawler, CCBot (user agent `CCBot/2.0 (https://commoncrawl.org/faq/)`), skips sites that disallow it ([CCBot page](https://commoncrawl.org/ccbot)). A site that blocks CCBot today is still in older crawls.
3. **Free to download does not mean free of copyright.** Each page keeps its copyright, and Common Crawl's terms make lawful use your responsibility.

### Crawls, dumps and how to access them

A **crawl** (also called a dump or snapshot) is one crawl cycle released as a unit. Recent crawls appear roughly monthly and are named `CC-MAIN-YYYY-WW`, the year and ISO week, for example `CC-MAIN-2025-51` (crawled 4-17 December 2025). Recent crawls hold about 2-3 billion pages and several hundred TiB of uncompressed content each (CC-MAIN-2026-51, 1-14 December 2026: 2.36 billion pages, 434.23 TiB). Since December 2026 every crawl back to 2013 has a **Croissant** descriptor (`crawl-data/<CRAWL-ID>/croissant.json`): JSON-LD with dates, file lists, checksums and license, ready for a pipeline manifest ([announcement](https://commoncrawl.org/blog/december-2026-crawl-archive-now-available)).

Access ([get started](https://commoncrawl.org/get-started)):

- **S3:** bucket `s3://commoncrawl/` in `us-east-1`. Process inside that AWS region to avoid paying egress.
- **HTTPS:** prefix `https://data.commoncrawl.org/` from outside AWS.
- **Layout:** `crawl-data/<CRAWL-ID>/segments/<segment>/{warc,wat,wet}/...`, with a gzipped list of all file paths per crawl and type (for example `wet.paths.gz`).
- **Indexes:** a CDXJ URL index and a columnar (Parquet) index let you fetch only the byte ranges for given URLs or domains.

Crawl counts matter for token budgets. FineWeb (2024) used 96 crawls; Nemotron-CC used 99 (CC-MAIN-2013-20 to CC-MAIN-2024-30); RedPajama-v2 used 84. Crawls overlap heavily (popular pages are re-crawled), so dedup across and within crawls is a major design decision (D04).

### WARC, WAT and WET

Each crawl comes in three formats:

| Format | Contains | Use it for | Size in CC-MAIN-2025-51 (compressed) |
|---|---|---|---|
| **WARC** (Web ARChive) | the raw HTTP request and response records, headers and full HTML bytes | high-quality text extraction, keeping links, tables, code blocks, math | 79.09 TiB in 100,000 files |
| **WAT** (metadata) | JSON metadata per record: HTTP headers, HTML meta tags, outgoing links | link graphs, URL and domain analysis, language hints | 15.62 TiB in 100,000 files |
| **WET** (extracted text) | plain text that Common Crawl extracted from each HTML page | quick experiments, cheap baselines | 6.48 TiB in 100,000 files |

Numbers from the [CC-MAIN-2025-51 announcement](https://commoncrawl.org/blog/december-2025-crawl-archive-now-available).

The tempting shortcut is WET: 8% of the size of WARC and already text. Do not use it for your main corpus. WET keeps menus and boilerplate, and drops structure. The FineWeb team found that re-extracting text from WARC with trafilatura gave a measurably better model than using WET ([FineWeb](https://arxiv.org/abs/2406.17557)), and every serious 2024-2026 corpus re-extracts from WARC. D03 covers extraction tools.

A WARC file is a concatenation of gzipped records. Each record has a type (`warcinfo`, `request`, `response`, `metadata`; WET files use `conversion` records for the extracted text) and headers such as `WARC-Target-URI` and `WARC-Record-ID`. The `warcio` library reads them as a stream:

```python
# uv add warcio
from warcio.archiveiterator import ArchiveIterator

def iter_html(path: str):
    """Yield (url, record_id, html_bytes) for HTML responses in one WARC file."""
    with open(path, "rb") as stream:
        for record in ArchiveIterator(stream):
            if record.rec_type != "response":
                continue
            ctype = record.http_headers.get_header("Content-Type") or ""
            if "text/html" not in ctype:
                continue
            yield (record.rec_headers.get_header("WARC-Target-URI"),
                   record.rec_headers.get_header("WARC-Record-ID"),
                   record.content_stream().read())
```

Keep the URL and `WARC-Record-ID` with every document; they are your provenance (see "Provenance tracking").

### Worked example: sizing one crawl

Take CC-MAIN-2025-51: 2.16 billion pages, 364 TiB uncompressed.

**Bytes per page.** $364 \text{ TiB} = 364 \times 2^{40} \text{ B} = 4.00 \times 10^{14}$ B. Divided by $2.16 \times 10^9$ pages: about **185 KB per page** uncompressed (HTML, headers, scripts), of which visible text is a small fraction.

**Per WARC file.** $79.09 \text{ TiB} / 100{,}000$ files $= 0.81$ GiB per file (0.87 GB). That is the natural unit of parallel work.

**Download time.** At a sustained 10 Gbit/s:

$$\frac{79.09 \times 2^{40} \times 8 \text{ bit}}{10^{10} \text{ bit/s}} = 6.96 \times 10^4 \text{ s} \approx 19.3 \text{ h}.$$

If you wrongly treat TiB as $10^{12}$ bytes you get 17.6 h (a 10% error); if you forget the factor 8 for bits you get 2.4 h (an 8x error). For WET alone it is about 1.6 h. Better: process in `us-east-1`, next to the data.

**Tokens.** How many useful tokens does one crawl give? FineWeb turned 96 crawls into 15T tokens of English text after filtering and per-crawl dedup, about $15 \times 10^{12} / 96 \approx 156$B tokens per crawl. After strict model-based quality filtering (which removes about 90%) and dedup across crawls, the unique high-quality yield per crawl is far lower. This is why a 15T-token budget needs essentially all of Common Crawl's history plus other sources.

```python
TiB = 2**40
pages, uncompressed = 2.16e9, 364 * TiB
warc = 79.09 * TiB
print(f"{uncompressed / pages / 1e3:.0f} KB/page")             # ~185 KB/page
print(f"{warc / 1e5 / 2**30:.2f} GiB per WARC file")            # 0.81 GiB
print(f"{warc * 8 / 10e9 / 3600:.1f} h at 10 Gbit/s")           # 19.3 h
print(f"{15e12 / 96 / 1e9:.0f}B FineWeb tokens per crawl")      # 156B
```

## Other sources

Web text is weak on long-form reasoning, code, formal math and rare knowledge, so every 2025-2026 recipe adds curated non-web sources, usually upsampled.

| Source | Typical license / status | Risk | Notes |
|---|---|---|---|
| Code (GitHub, Software Heritage) | per-repo: MIT, Apache-2.0, BSD, GPL, none | low-medium | filter to permissive; honour opt-outs |
| Public-domain books | public domain | low | old language, OCR errors |
| In-copyright books | copyrighted | high if pirated | licensing or purchase + scanning only |
| Academic papers | arXiv: mixed; PMC OA: CC licenses | medium | PDF extraction quality is the bottleneck |
| Wikipedia | CC BY-SA 4.0 | low | small; attribution and share-alike terms |
| Math (web, papers, Q&A) | mixed | medium | needs LaTeX-preserving extraction |
| Forums / Q&A | Stack Exchange: CC BY-SA; Reddit: API terms and licensing deals | medium | high value for dialog and reasoning |
| Patents | US patent text generally not copyright-restricted | low | formulaic style; small mix weight |
| Government data | US federal works: public domain | low | state and foreign works differ |
| Transcripts (video, podcasts) | platform terms usually forbid scraping | high | ASR errors; ToS risk |

### Code

Code is the largest curated source and helps reasoning beyond coding (D06). Two open sources:

- **The Stack v2** (BigCode, 2024): built from the Software Heritage archive, over 3B files in 600+ languages, 67.5 TB (about 32.1 TB deduplicated), permissively licensed or unlicensed files only ([dataset card](https://huggingface.co/datasets/bigcode/the-stack-v2), [StarCoder2 paper](https://arxiv.org/abs/2402.19173)). It contains file IDs (SWHIDs), not contents; bulk download goes through Software Heritage with an agreement.
- **The Stack v3** (Hugging Face, July 2026): a direct GitHub crawl (cutoff 2025-08-07) with contents inline; about 3.6T train tokens in 713 languages, about 6.5x the v2 train split (~550B tokens, per the v3 card). Non-permissive files are excluded, PII is replaced with placeholders, and the compilation is ODC-By 1.0 ([dataset card](https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train/blob/main/README.md)). It has no issues, PRs or docs; add those yourself.

Both remove opted-out repositories before each release; do the same in your own code crawl.

License detection is per file and per repository (ScanCode, GitHub license metadata). Copyleft (GPL) code is commonly excluded because obligations on outputs are uncertain; "no license" code is legally "all rights reserved", so some sets include it and others do not. Decide explicitly and write it in the data card.

### Books

Books give long, coherent, edited text for long-context ability (D09) and writing quality. Sources split by legal status:

- **Public domain.** Project Gutenberg; **Institutional Books 1.0** (Harvard Library, 2025), 983,004 public-domain volumes digitized through Google Books, about 242B tokens in over 250 languages ([Cargnelutti et al., 2025](https://arxiv.org/abs/2506.08300)). Expect old spelling and OCR noise.
- **In-copyright books.** Only through licensing or by buying and scanning copies. **Shadow libraries** (LibGen, Books3, Z-Library) are the largest legal risk in pretraining data: pirated acquisition, not training, cost Anthropic $1.5B (*Bartz v. Anthropic*, see "United States: fair use").

### Academic papers

arXiv, PubMed Central and open-access journals are dense in technical knowledge and math. Licensing is mixed: arXiv's default license lets arXiv distribute but grants no reuse; some papers are CC-BY. PMC Open Access is split into commercial-use and non-commercial licenses. Bulk sources: arXiv's S3 bulk dumps, PMC OA, Semantic Scholar's peS2o (used in Dolma).

The hard part is **extraction**: PDFs lose structure and math. LaTeX source (where arXiv provides it) is better; for PDFs, 2025 practice moved to OCR and vision-language models. OLMo 3 got 805B tokens (13.6% of its mix) from science PDFs with its olmOCR model ([OLMo 3](https://arxiv.org/abs/2512.13961)). Hugging Face's **FinePDFs** (2025) released about 3T tokens of text from PDFs found in Common Crawl, under ODC-By ([dataset card](https://huggingface.co/datasets/HuggingFaceFW/finepdfs)). PDFs are now a first-class source.

### Wikipedia and encyclopedic text

Small (a few billion tokens per large edition) but very high quality; the backbone of factual QA. Licensed CC BY-SA 4.0 (attribution, share-alike for adaptations); whether a trained model is an "adaptation" is unsettled, so document it. Wikipedia is usually upsampled (several epochs) and often used as a positive class for quality classifiers.

### Math

Web math pages (found with classifiers), arXiv, Q&A, textbooks and proofs, plus synthetic problems. Volumes are small (tens to low hundreds of billions of tokens), which is why math usually hits the epoch limit first (D01) and why synthetic math is common (D08). D06 covers OpenWebMath, FineMath and MegaMath.

### Forums and Q&A

Q&A threads teach dialogue and explanation. **Stack Exchange** publishes dumps under CC BY-SA. **Reddit** changed its API terms in 2023 and now licenses its data commercially (Google, a reported $60M per year from February 2024; OpenAI later that year). Reddit data from old dumps carries ToS and licensing risk.

### Patents and government data

- **Patents.** US patent text is generally free of copyright restrictions; the USPTO offers bulk downloads. The Pile included USPTO backgrounds, and C4 holds much patent text ([Dodge et al., 2021](https://arxiv.org/abs/2104.08758)). Formulaic style: keep the weight small.
- **Government.** Works of the US federal government are not protected by copyright (17 U.S.C. §105). Legislation and court opinions in many countries are similar. Common Pile includes such sources.

### Transcripts

Transcripts add spoken-style text, but most platforms' terms forbid scraping (YouTube's do) and the audio is usually copyrighted. Openly licensed transcripts (Common Pile has some) are safe; scraped ones are a ToS and copyright risk.

## Open corpora

### The lineage

Open corpora are where you start, not where you finish: they save years of pipeline work, and their papers document what works.

| Corpus | Year | Size | Source | Key idea | Data license |
|---|---|---|---|---|---|
| **C4** | 2019-20 | 365M docs, 305 GB (en) | 1 CC crawl | rule filters, bad-word blocklist | ODC-BY |
| **The Pile** | 2020 | 825 GiB, 22 subsets | web + curated | diversity of domains | mixed per subset |
| **RedPajama-v2** | 2023 | 113B docs, ~124T tokens; 30.4T in the deduplicated head+middle partition | WET text of 84 CC crawls, 5 languages | raw text + 46 quality signals; you filter | Common Crawl terms |
| **Dolma** | 2024 | 3T tokens | web, papers, code, books, social, encyclopedia | fully documented open pipeline (OLMo) | ODC-BY |
| **FineWeb** | 2024 | 15T tokens | 96 CC crawls | every filter chosen by ablation | ODC-BY |
| **FineWeb-Edu** | 2024 | 1.3T tokens | FineWeb | LLM-labelled educational classifier | ODC-BY |
| **DCLM** | 2024 | pool 240T; Baseline 4T tokens, 3B docs | CC | data as a benchmark; fastText classifier | CC-BY-4.0 (Baseline) |
| **Nemotron-CC** | 2024 | 6.3T tokens (4.4T real + 1.9T synthetic) | 99 CC crawls | classifier ensemble, 20 quality buckets, rephrasing | dataset terms |
| **The Stack v2** | 2024 | 67.5 TB, 3B+ files, 600+ languages | Software Heritage | permissive code, opt-outs | per-file licenses |
| **FineWeb2** | 2025 | 20 TB, 5B docs, 1,000+ languages | ~100 CC crawls | per-language adapted pipeline | ODC-BY |
| **Common Pile v0.1** | 2025 | 8 TB, 30 sources | openly licensed text only | train without unlicensed data | open licenses |
| **Common Corpus** (Pleias) | 2025 | ~2T tokens | public-domain and permissively licensed text, many languages | license metadata for most documents | open licenses |
| **The Stack v3** | 2026 | ~3.6T tokens (train), 713 languages | direct GitHub crawl | contents inline, cross-language dedup | ODC-By 1.0; permissive files only |
| **Atlantic-CC** | Dec 2026 | 17.1T tokens | CC | LLM curation to a written spec, distilled to a cascade | not stated on the paper page |

Sources: [C4 card](https://huggingface.co/datasets/allenai/c4), [The Pile](https://arxiv.org/abs/2101.00027), [RedPajama](https://arxiv.org/abs/2411.12372), [Dolma](https://arxiv.org/abs/2402.00159), [FineWeb](https://arxiv.org/abs/2406.17557), [DCLM](https://arxiv.org/abs/2406.11794), [Nemotron-CC](https://arxiv.org/abs/2412.02595), [FineWeb2](https://arxiv.org/abs/2506.20920), [Common Pile](https://arxiv.org/abs/2506.05209), [Common Corpus](https://arxiv.org/abs/2506.01732), [Atlantic-CC / GC-LLM](https://arxiv.org/abs/2612.02061).

What each taught the field:

- **C4** showed rule-based cleaning works, and its audit showed the risks: its bad-word blocklist disproportionately removed text from and about minority groups, and it contained machine-generated text and benchmark examples ([Dodge et al., 2021](https://arxiv.org/abs/2104.08758)).
- **The Pile** showed that a mix of curated domains beats web-only data at the same size, and the legal danger: its Books3 subset (pirated books) was taken down after a rights-holder complaint and became evidence in lawsuits.
- **RedPajama-v2** inverted the design: release minimally filtered text plus quality signals and let users choose filters.
- **Dolma** made the whole pipeline open and reproducible (the base of OLMo).
- **FineWeb / FineWeb-Edu** made "every decision is an ablation" the norm and showed that an LLM-labelled educational-value classifier is a large win on knowledge benchmarks.
- **DCLM** turned data curation into a benchmark with fixed training code; its fastText classifier (trained on instruction-like positives) became a standard tool.
- **Nemotron-CC** showed how to keep more tokens for long horizons: rank instead of discard, and rephrase lower-quality text.
- **FineWeb2** extended high-quality filtering to 1,000+ languages with language-specific thresholds.
- **Common Pile** showed that a 7B model (Comma v0.1, 1T and 2T tokens) trained only on openly licensed text performs comparably to Llama 1 and 2 7B at similar compute ([Kandpal et al., 2025](https://arxiv.org/abs/2506.05209)): the legally safest baseline, though behind the best web-filtered corpora.
- **Common Corpus** reached about 2T tokens of uncopyrighted or permissively licensed text, with source and license metadata for "the vast majority of the corpus" ([Langlais et al., 2025](https://arxiv.org/abs/2506.01732)). With Common Pile (8 TB of raw text, roughly 2T tokens at about 4 bytes per token; our estimate, the paper gives bytes) it marks the ceiling of fully open-licensed text: about 2T tokens each before filtering and overlap, an order of magnitude below the 10-20T a 30-40B model needs. Open-licence-only training works only at a smaller budget or with heavy repetition.

### What "open" means for a corpus

An ODC-BY or CC-BY-4.0 license on FineWeb or DCLM covers the **compilation** (the selection and the metadata). It does not license the **content**: each web page keeps its own copyright, and the dataset cards say you are also bound by Common Crawl's terms. Only Common Pile-style corpora (every document under an open license or in the public domain) give you rights in the content itself. Check the *tools'* licenses too: Nemotron-CC left the FineWeb-Edu classifier out of its ensemble "for license issue, since it is trained with annotations from Llama3".

The same applies to **synthetic data**. Nemotron-CC-v2.1 (NVIDIA, 2025) has about 2.5T tokens, most of them LLM rephrasings; its card warns that a model trained on it may be subject to the Qwen, DeepSeek and Phi-4 license terms, because those models generated parts of the data ([dataset card](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2.1)). Record the generator model and its license for every synthetic source, and read its output clauses, not its name. Meta's Muse Model License (Muse Spark Open, Oct 2026) explicitly allows distillation but requires a "Built with Muse Spark Open" notice and a separate agreement for model-as-a-service above $20M revenue ([model card](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)); Mistral 5's modified-MIT licence (Dec 2026) is "free to use unless you are making a lot of money from them" ([Mistral](https://mistral.ai/news/mistral-5/)).

## Licensing, copyright and privacy

This is the legal landscape as of December 2026, for engineering decisions and better questions to your lawyers. It is not legal advice; law differs by country and changes fast.

### Where copyright bites

Copyright gives the owner exclusive rights to copy and adapt a work. Training touches it in three places:

1. **Collecting and storing** copies of works (crawling, downloading, keeping a corpus).
2. **Training**: making transient copies and computing weights from them.
3. **Outputs and memorization**: if the model can reproduce a work verbatim, the weights may contain a copy, and outputs may infringe.

Courts treat these separately, and most adverse rulings landed on acquisition (how you got the copy) and memorization. So engineer lawful sources, dedup (which reduces memorization; D04) and output filters.

### United States: fair use

US law has no specific text-and-data-mining exception; the question is **fair use**, judged on four factors: purpose and character (including how *transformative* the use is), nature of the work, amount used, and effect on the market for the work. Key decisions:

- **Bartz v. Anthropic (N.D. Cal., June 2025).** Training on lawfully purchased and scanned books was fair use ("exceedingly transformative"). Downloading and keeping millions of pirated books in a central library was not. The case settled for $1.5B for about 480,000 works downloaded from pirate libraries (about $3,000 per work), plus destruction of the pirated files; the court gave final approval on 20 July 2026 ([Bloomberg Law](https://news.bloomberglaw.com/ip-law/anthropic-authors-1-5-billion-deal-receives-final-approval)). Lesson: **how you acquire data matters as much as what you do with it.**
- **Kadrey v. Meta (N.D. Cal., June 2025).** Summary judgment for Meta on training fair use, on a narrow record: the plaintiffs failed to show market harm, and the judge said the ruling did not make training on copyrighted works generally lawful. Torrenting claims continued.
- **Thomson Reuters v. Ross (3rd Cir., No. 25-2153, 29 September 2026).** Copying Westlaw headnotes to train a *non-generative* legal search tool was not fair use. On market effect the court held that "the market for licensing headnotes as text to train AI is rapidly developing" and unlicensed copying usurped it ([opinion](https://www2.ca3.uscourts.gov/opinarch/252153p.pdf)). The court explicitly did not decide the generative-AI question.
- **In re OpenAI (S.D.N.Y., No. 1:25-md-3143).** Consolidated copyright cases, including The New York Times' suit against OpenAI and Microsoft over articles and outputs that reproduce them. On 1 September 2026 the US Department of Justice filed a statement of interest relying on Bartz: LLM training is transformative and did not cause "substitutive competition" (Ross opinion, footnote 7).

Engineering reading: lawfully acquired web text and purchased content used transformatively is safer in the US; pirated sources, paywall circumvention and regurgitating models are risky. A **market for licensing training data** now exists (Reddit, news publishers, stock media), and since Ross an appeals court treats it as a market that unlicensed copying harms: the more a content type is licensed to AI labs, the weaker fair use is for scraping it. The DOJ leans the other way for generative models; until an appeals court rules on one, treat both as signals.

### European Union: TDM exceptions, opt-outs and the AI Act

The EU's 2019 Copyright in the Digital Single Market (DSM) Directive created two text-and-data-mining (TDM) exceptions:

- **Article 3:** TDM for scientific research by research organizations, without opt-out.
- **Article 4:** TDM by anyone, including commercial developers, **unless the rights holder has expressly reserved the right**, "in an appropriate manner, such as machine-readable means" for online content. That reservation is the legal basis of AI opt-outs in Europe.

The **EU AI Act** turned this into obligations for providers of general-purpose AI (GPAI) models, which apply from **2 August 2025** (models already on the market before then have until 2 August 2027) ([European Commission](https://digital-strategy.ec.europa.eu/en/factpages/general-purpose-ai-obligations-under-ai-act), [2027 deadline](https://digital-strategy.ec.europa.eu/en/news/eu-rules-general-purpose-ai-models-start-apply-bringing-more-transparency-safety-and-accountability), [enforcement FAQ](https://ai-act-service-desk.ec.europa.eu/en/ai-act/faq/commissions-enforcement-powers-related-ai-act-obligations-providers-most-advanced-models)):

- Put in place a **copyright policy**, including identifying and respecting Article 4 reservations.
- Publish a **public summary of training content** using the Commission's template (published 24 July 2025). It asks for the main datasets, the crawlers and collection period, and the top 10% of scraped domain names by content size (top 5% or 1,000 domains, whichever is lower, for small companies) ([template](https://digital-strategy.ec.europa.eu/en/news/commission-presents-template-general-purpose-ai-model-providers-summarise-data-used-train-their)). You can only fill this in if you kept per-document URLs.
- Keep technical documentation for the AI Office and downstream providers.

Since 2 August 2026 the AI Office can enforce: request information or model access for evaluations, require mitigations, restrict or recall a model, and fine up to 3% of global annual turnover.

The obligations apply to any model placed on the EU market, wherever it was trained. The voluntary **GPAI Code of Practice** (July 2025) spells out the copyright commitments: crawl only lawfully accessible content without circumventing paywalls or other protection; follow robots.txt and other machine-readable reservations; exclude websites that EU courts or authorities found persistently infringing on a commercial scale ([Code of Practice](https://digital-strategy.ec.europa.eu/en/policies/ai-code-practice)).

European courts are also testing memorization. In **GEMA v. OpenAI** (Munich Regional Court, 11 November 2025), the court held that song lyrics memorized in the weights were reproductions not covered by the TDM exception; the ruling is not final ([analysis](https://www.nortonrosefulbright.com/en/knowledge/publications/656613b2/germany-delivers-landmark-copyright-ruling-against-openai-what-it-means-for-ai-and-ip)).

The first generative-AI case at the EU Court of Justice, **Like Company v. Google** (C-250/25), separates training from retrieval. On 3 November 2026 Advocate General Szpunar called its training questions hypothetical, adding that training on protected works is "as a rule, freely permitted" under the TDM exception. The live risk is retrieval-augmented generation (RAG). Whether a chatbot that fetches a press article live infringes the publisher's right depends on two factors: did it get the article unlawfully (by circumventing a paywall or anti-scraping measure), and does its answer reuse the article's form of expression so recognisably that the user no longer needs the original? Facts are not protected ([press release](https://curia.europa.eu/site/upload/docs/application/pdf/2026-11/cp260155en.pdf)). The opinion is not binding. Give your retrieval crawler its own opt-out checks (AIPREF's `ai-use`), and make grounded answers report facts, not copy wording.

In the UK, Getty lost its main copyright claims against **Stability AI** at trial (November 2025) and on appeal (10 December 2026). Getty had dropped the training claim (no evidence of training in the UK) and accepted that the model holds no copy of a substantial part of its photos. The appeal court held that downloaded weights are not an "article" (a tangible object), and that an article is an infringing copy only if it contains a copy of a substantial part of a work ([judgment](https://caselaw.nationalarchives.gov.uk/ewca/civ/2026/1599)). Training *in* the UK, and models that memorize, remain open questions. The UK government's report of 18 March 2026 dropped its proposed commercial TDM exception ("a broad copyright exception with opt-out is no longer the government's preferred way forward") with no law change planned ([report](https://www.gov.uk/government/publications/report-and-impact-assessment-on-copyright-and-artificial-intelligence/report-on-copyright-and-artificial-intelligence)). With only a non-commercial research exception, the safe default is to train outside the UK.

In India, the Delhi High Court refused ANI an interim injunction against OpenAI on 24 July 2026: storing ANI's articles for training was prima facie fair dealing (Copyright Act s. 52(1)(a)), RAG outputs were not substantially similar, and ANI had not used its crawler opt-out ([order](https://www.scobserver.in/wp-content/uploads/2026/08/DHC-OpenAI-v-ANI-Judgement.pdf)). The suit continues.

### robots.txt and AI opt-outs

**robots.txt** is a file at a site's root that tells crawlers which paths they may fetch, standardized as the Robots Exclusion Protocol in [RFC 9309](https://www.rfc-editor.org/rfc/rfc9309) (2022). Rules are per user agent:

```text
User-agent: CCBot
Disallow: /

User-agent: GPTBot
Disallow: /

User-agent: Google-Extended
Disallow: /
```

`CCBot` is Common Crawl, `GPTBot` is OpenAI's training crawler, and `Google-Extended` tells Google not to use content for training Gemini while still allowing search indexing. Most large labs have similar tokens.

robots.txt has three weaknesses as a consent mechanism:

1. **It is voluntary.** Nothing technical stops a crawler that ignores it (though in the EU it is now a recognized way to reserve TDM rights).
2. **It is time-stamped.** It controls future crawls only; data already crawled stays in archives.
3. **It is coarse.** It is per crawler, not per use: a site cannot easily say "search yes, training no" to a crawler that does both.

The opt-outs grew fast. The Data Provenance Initiative's audit of 14,000 web domains found that in 2023-2024 alone about 5%+ of all tokens in C4 and 28%+ of tokens from the most actively maintained, critical C4 sources became fully restricted, and 45% of C4 was restricted by terms of service ([Longpre et al., 2024](https://arxiv.org/abs/2407.14933)). On 1 July 2025 Cloudflare began blocking AI crawlers by default for new customers and launched a pay-per-crawl beta ([MIT Technology Review](https://www.technologyreview.com/2025/07/01/1119498/cloudflare-will-now-by-default-block-ai-bots-from-crawling-its-clients-websites/)).

Two newer efforts attack the third weakness, coarseness:

- **IETF AIPREF.** A draft vocabulary for AI usage preferences in robots.txt or HTTP headers: `train-ai` (changing a generative model's parameters), `ai-use` (input to a generative model) and `search`, for example `train-ai=n, search=y`. Revision 09 (14 December 2026) is still an Internet-Draft without working-group consensus on its core sections ([draft](https://datatracker.ietf.org/doc/draft-ietf-aipref-vocab/)).
- **RSL 1.0 (Really Simple Licensing).** A robots.txt `License:` line points to an XML licence with usage values (`ai-train`, `ai-input`, `all`) and commercial or non-commercial terms; supporters include Cloudflare, Fastly, Akamai and Reddit ([RSL](https://rslstandard.org/)).

Neither replaces `Disallow`. Parse all three and store what each said at crawl time.

Applying current opt-outs to old crawls is a policy decision. The strictest published practice is **Apertus** (Swiss AI), which applied January 2025 robots.txt opt-outs *retroactively* to all earlier Common Crawl data ([Apertus](https://arxiv.org/abs/2509.14233)). Apertus 1.5 (October 2026) kept it at 70B and 17T tokens ([Apertus 1.5](https://arxiv.org/abs/2610.15542)), so it works at scale. For a model aimed at the EU market, honouring current machine-readable opt-outs on all web data is the defensible default; it costs a few percent of tokens.

### Terms of service

A site's **terms of service** may forbid scraping or AI training. ToS are contracts; enforceability against a crawler that never clicked "I agree" varies by jurisdiction, but they matter in three cases:

- **APIs and data dumps** you agreed to (Reddit's API, X's API, Stack Exchange dumps): you are bound by their terms.
- **Platforms** with explicit anti-scraping terms (YouTube, many social networks): scraping them adds contract risk on top of copyright.
- **Model outputs**: most commercial model providers' terms restrict using outputs to build competing models (D08 covers distillation).

In 2026 the model-output clause became enforced. In February Anthropic named DeepSeek, Moonshot and MiniMax for over 16 million exchanges through about 24,000 fraudulent accounts, harvesting reasoning traces, agentic trajectories and rubric grading to use "as a reward model for reinforcement learning" ([Anthropic](https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks)). In September OpenAI tied a reasoning-extraction campaign to individuals associated with Moonshot AI ([OpenAI](https://openai.com/index/disrupting-a-coordinated-model-distillation-campaign/)). Both labs now protect reasoning technically ([Anthropic, Oct 2026](https://www.anthropic.com/news/distillation-defenses); [OpenAI, Nov 2026](https://openai.com/index/combatting-adversarial-distillation/)). For a model you plan to release: **no closed-model outputs as training data and no closed models as graders or reward models**. Use open-weight models whose licences allow it.

Record the ToS status of each source in the inventory.

### Personal data and GDPR

Web text contains personal data: names, emails, phone numbers. Under the EU's **General Data Protection Regulation (GDPR)**, "processing" personal data (collecting it, training on it) needs a **lawful basis**, must be **transparent**, and must respect data subjects' rights (access, objection, erasure). It covers EU residents' data, wherever the processor is.

Key 2024-2025 guidance and enforcement:

- **EDPB Opinion 28/2024** (17 December 2024): **legitimate interest** can be a lawful basis for developing AI models, if the developer passes a three-step test (a legitimate interest, necessity, and a balancing against people's rights and reasonable expectations). A model trained on personal data is **not automatically anonymous**; the bar for anonymity is high and assessed case by case. Unlawful processing during development can affect later use ([EDPB opinion](https://edpb.europa.eu/system/files/2024-12/edpb_opinion_202428_ai-models_en.pdf)).
- **Italy's Garante fined OpenAI €15M** (20 December 2024), for training ChatGPT on personal data without an adequate legal basis or enough transparency; OpenAI said it would appeal ([Euronews](https://www.euronews.com/2024/12/20/italys-privacy-watchdog-fines-openai-15-million-after-probe-into-chatgpt-data-collection)).

What to do:

- **Minimize**: exclude sites dominated by personal data (people-search sites, leaked databases, social profiles) at the URL-filter stage (D03).
- **Redact**: detect and mask emails, phone numbers, IP addresses and ID numbers (D05).
- **Special categories** (health, religion, sexual orientation, political views) need extra care; avoid sources that concentrate them.
- **Erasure is hard after training.** You can remove a document from the corpus and the next model, not from current weights. Keep the provenance needed to find a person's data.
- **Document** the lawful basis and the balancing test in your data card.

### A practical risk tiering

Give every source one of three tiers:

| Tier | Examples | Default action |
|---|---|---|
| **Green** | public domain; permissive or CC-BY licenses; US government works; your own data; licensed data | use, with attribution where required |
| **Yellow** | general web text under fair use / TDM with current opt-outs honoured; CC BY-SA; mixed-license papers; data with personal data after redaction | use with documented policy, opt-out filtering, PII redaction, memorization checks |
| **Red** | pirated books and shadow libraries; paywalled content obtained by circumvention; opted-out content; ToS-forbidden scrapes; closed-model outputs or grades; leaked data; heavy sensitive personal data | do not use |

## Documentation and provenance

### Datasheets and data cards

An undocumented dataset cannot be audited, reproduced or defended. Two standard templates:

- **Datasheets for Datasets** ([Gebru et al., 2018](https://arxiv.org/abs/1803.09010)): questions on motivation, composition, collection, preprocessing, uses, distribution and maintenance.
- **Data Cards** ([Pushkarna et al., 2022](https://arxiv.org/abs/2204.01075)): structured summaries of essential facts, from over 20 deployed at Google.

For a pretraining corpus, a good card answers at least:

1. **Sources**: each source, crawl IDs or dump dates, and how it was acquired.
2. **Licenses and terms**: per source; ToS status; opt-out policy and the date of the robots.txt snapshot used.
3. **Processing**: every filter, its threshold and the fraction it removed; dedup method; PII redaction; decontamination list.
4. **Statistics**: documents and tokens per source, language and quality bucket.
5. **Known risks and gaps**: toxicity, PII residue, domain and language skew, contamination.
6. **Version and lineage**: dataset version, the code commit that produced it, and which models were trained on it.

A good internal data card makes the EU **public summary of training content** a copy-paste job. A January 2026 audit (before enforcement) found no summary from Anthropic, Google, OpenAI, Meta, Mistral or xAI; of the five it scored, Apertus's was rated best (copy it) and a Phi-4 data card the weakest ([Blankvoort et al., 2026](https://arxiv.org/abs/2603.13270)).

### Provenance tracking

Dataset-level documentation is not enough. You need **per-document provenance** so you can answer "is this document licensed?", "remove everything from domain X", or "find this person's data". The Data Provenance Initiative's audit of 1,800+ text datasets found license information missing for 70%+ of datasets on popular hosting sites and wrong for 50%+ ([Longpre et al., 2023](https://arxiv.org/abs/2310.16787)), so do not trust upstream labels without checking.

A minimal per-document record that travels with the text through every pipeline stage:

```python
from dataclasses import dataclass, field

@dataclass
class Provenance:
    doc_id: str                 # stable hash of normalized text
    source: str                 # "common_crawl", "stack_v2", "inst_books", ...
    url: str | None             # original URL, if any
    crawl_id: str | None        # e.g. "CC-MAIN-2025-51"
    warc_record_id: str | None  # from the WARC header
    license: str                # SPDX id or "unknown"; "web-fair-use/tdm" for general web
    retrieved: str              # ISO date of acquisition
    robots_ok_as_of: str | None # date of the robots.txt snapshot checked
    usage_prefs: str | None     # AIPREF / RSL terms seen then, e.g. "train-ai=n"
    filters: list[str] = field(default_factory=list)  # e.g. ["lang:en:0.93", "fineweb_edu:3.2"]
```

Store it as columns next to the text in Parquet (D14). It costs a few hundred bytes per document and saves weeks when a takedown or legal question arrives.

## Building a source inventory for your own 30-40B model

### The inventory table

The **source inventory** is the one spreadsheet that connects the data plan to the legal plan, one row per source:

| Column | Why |
|---|---|
| Source and version | what exactly (crawl IDs, dump date, dataset revision) |
| Unique tokens (after your pipeline) | the supply side of the epoch check |
| Planned mix weight and stage | the demand side |
| Implied epochs | weight $\times$ budget / unique tokens; flag above ~4 |
| License / ToS | per source, with the evidence (link, date checked) |
| Opt-out handling | robots.txt snapshot date, dataset opt-out lists |
| PII handling | redaction applied, sensitive-site exclusions |
| Risk tier | green / yellow / red |
| Owner | the person who answers questions about this row |

### Worked example: a 15T-token inventory

A first-pass inventory for a 32B model trained on 15T tokens. Token counts for Nemotron-CC and Institutional Books are published numbers; the others are **planning estimates** you must replace with counts from your own pipeline.

```python
budget = 15e12
inventory = [
    # (source, unique tokens, mix weight, license tier)
    ("web_en (Nemotron-CC)",        6.30e12, 0.55, "yellow"),
    ("web_multilingual (FineWeb2)", 3.00e12, 0.12, "yellow"),
    ("code (Stack v2, permissive)", 0.80e12, 0.15, "green/yellow"),
    ("math (web + papers)",         0.15e12, 0.05, "yellow"),
    ("papers (arXiv, PMC OA)",      0.10e12, 0.03, "green/yellow"),
    ("books (public domain)",       0.242e12, 0.02, "green"),
    ("wiki + Q&A forums",           0.05e12, 0.01, "green (BY-SA)"),
    ("synthetic rephrasing",        1.00e12, 0.07, "depends on generator"),
]
assert abs(sum(w for _, _, w, _ in inventory) - 1) < 1e-9
for name, uniq, w, tier in inventory:
    used = w * budget
    ep = used / uniq
    flag = "  <-- over 4 epochs" if ep > 4 else ""
    print(f"{name:30s} {used/1e12:5.2f}T / {uniq/1e12:5.3f}T = {ep:4.2f} ep  [{tier}]{flag}")
print(f"unique tokens available: {sum(u for _, u, _, _ in inventory)/1e12:.2f}T")
```

Output:

```text
web_en (Nemotron-CC)            8.25T / 6.300T = 1.31 ep  [yellow]
web_multilingual (FineWeb2)     1.80T / 3.000T = 0.60 ep  [yellow]
code (Stack v2, permissive)     2.25T / 0.800T = 2.81 ep  [green/yellow]
math (web + papers)             0.75T / 0.150T = 5.00 ep  [yellow]  <-- over 4 epochs
papers (arXiv, PMC OA)          0.45T / 0.100T = 4.50 ep  [green/yellow]  <-- over 4 epochs
books (public domain)           0.30T / 0.242T = 1.24 ep  [green]
wiki + Q&A forums               0.15T / 0.050T = 3.00 ep  [green (BY-SA)]
synthetic rephrasing            1.05T / 1.000T = 1.05 ep  [depends on generator]
unique tokens available: 11.64T
```

Reading and fixing it:

1. **Supply.** 11.6T unique tokens for a 15T budget is 1.3 epochs on average, but the average hides the problem rows.
2. **Math and papers exceed 4 epochs.** Lower their stage-1 weights and raise them only in the final stage (D07), or grow the pools with better PDF extraction and synthetic math (D08).
3. **Risk.** 67% of the budget (web) is "yellow". That is normal, but it makes opt-out filtering, PII redaction and memorization checks mandatory, and the EU summary must describe them.
4. **Overlap.** Nemotron-CC, FineWeb and DCLM all come from Common Crawl. Never add their token counts; dedup across them first (D04).
5. **Red rows** do not appear. If someone proposes adding a shadow-library book dump "for long context", the inventory is where you say no and record why.

## How frontier labs do it

- **Qwen3 (Alibaba, 2025):** 36T tokens in 119 languages and dialects; text recognized from PDF-like documents with Qwen2.5-VL ([Qwen3](https://arxiv.org/abs/2505.09388)); much synthetic data from Qwen2.5 models.
- **OLMo 3 (Ai2, Nov 2025):** Dolma 3 Mix of 5.9T tokens: Common Crawl 76.1%, olmOCR science PDFs 13.6% (805B tokens), Stack-Edu code 6.9%, FineMath 2.6%, arXiv 0.9%, Wikipedia 0.04%. The best public 32B source mix, with every source and filter published.
- **DeepSeek-V4 (Apr 2026):** over 32T tokens, priority on long documents such as papers and technical reports ([DeepSeek-V4](https://arxiv.org/abs/2606.19348)); sources and licences per category are not disclosed.
- **Apertus 1.5 (Swiss AI, Oct 2026):** compliance-first at 70B and 17T tokens (retroactive opt-outs); data recipes under permissive licences, weights Apache 2.0 behind an acceptable-use gate.
- **NVIDIA Nemotron 3 and 3.5 (Dec 2026 catalog):** 72 public Hugging Face datasets behind seven models (3 Ultra about 20T tokens, 9.1T of it Nemotron-CC), though NVIDIA says the released data is "a subset" of the real mix ([NVIDIA](https://huggingface.co/blog/nvidia/open-data-behind-nemotron-models)). The most complete 2026 starting inventory.
- **Closed labs:** the Gemini 3 Pro model card lists crawled web data, licensed data, user data under Google's terms, and synthetic data, with "deduplication, honoring robots.txt, safety filtering"; the GPT-5 system card lists public internet data, partner data and data from users and trainers, filtered to reduce personal information. The Claude Fable 5.2 card (Nov 2026) lists web data from ClaudeBot (which respects robots.txt), datasets, opted-in user data and synthetic data ([system card](https://assets.claude.com/27d60918d218125e7504bc7354c4b4626ec56b11.pdf)). None gives sizes or mixes.
- **Removing data before an open release (2026):** Moonshot removed cyber-related data from mid-training and RL for the open-weight Kimi K3.1 Pro so it would not "extend the absolute frontier of cyber capability" ([Kimi](https://kimi.ai/blog/kimi-k3-1-pro)). Tag sources by capability too, not only by legal risk.
- **Industry licensing:** data deals, the Bartz settlement and the Ross ruling mean frontier labs now budget for licensed data and audit acquisition paths.

## Common mistakes and misconceptions

- "If it is on the public web, it is free to use" → Public access is not a license; use depends on fair use or TDM exceptions, opt-outs, ToS and privacy law.
- "An ODC-BY or CC-BY dataset license covers the text inside" → It covers the compilation and metadata; each document keeps its own rights. Synthetic text can also inherit terms from the model that generated it (Nemotron-CC-v2.1 names the Qwen, DeepSeek and Phi-4 licenses).
- "WET files are good enough" → WET keeps boilerplate and loses structure; re-extract from WARC (FineWeb measured the gain).
- "robots.txt at crawl time settles consent" → Opt-outs grew quickly in 2023-2025 and old crawls do not reflect them. Decide whether to apply current opt-outs to old data, and record the snapshot date.
- "Fair use rulings mean training is legal" → US rulings protect training on *lawfully acquired* data in specific cases; pirated acquisition, memorization and harm to a licensing market (Ross, 2026) remain liabilities, and EU law works differently.
- "Using a closed API only as a grader copies no text, so it is fine" → Grades are model outputs too. In 2026 Anthropic named labs that used Claude's rubric grading as an RL reward model; keep closed models out of data and reward pipelines.
- "Personal data is fine once it is inside the weights" → The EDPB says models are not automatically anonymous; you need a lawful basis, minimization and redaction.
- "Add up the open corpora to reach 15T" → FineWeb, DCLM and Nemotron-CC all come from Common Crawl and overlap; dedup before counting.
- "Documentation is for the paper" → Per-document provenance lets you answer takedowns, remove a domain, and write the EU training summary.

## Read more

- [FineWeb: decanting the web for the finest text data at scale (2024)](https://arxiv.org/abs/2406.17557) — WARC vs WET extraction, per-crawl dedup, and FineWeb-Edu.
- [Documenting Large Webtext Corpora: A Case Study on C4 (2021)](https://arxiv.org/abs/2104.08758) — what is actually inside a web corpus, and the side effects of blocklists.
- [Thomson Reuters v. Ross, 3rd Cir. opinion (Sep 2026)](https://www2.ca3.uscourts.gov/opinarch/252153p.pdf) — read the licensing-market reasoning and footnote 7.
- [Anthropic: Detecting and preventing distillation attacks (Feb 2026)](https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks) — what closed-model outputs were harvested for and how it was detected.
- [Nemotron-CC (2024)](https://arxiv.org/abs/2412.02595) — getting more unique tokens from Common Crawl for long horizons.
- [StarCoder 2 and The Stack v2 (2024)](https://arxiv.org/abs/2402.19173) — building a permissive code corpus from Software Heritage.
- [The Common Pile v0.1 (2025)](https://arxiv.org/abs/2506.05209) — what you can do with openly licensed text only.
- [Consent in Crisis (2024)](https://arxiv.org/abs/2407.14933) — the robots.txt and ToS audit of the AI data commons.
- [The Data Provenance Initiative (2023)](https://arxiv.org/abs/2310.16787) — why upstream license labels are unreliable.
- [Apertus (2025)](https://arxiv.org/abs/2509.14233) and [Apertus 1.5 (Oct 2026)](https://arxiv.org/abs/2610.15542) — retroactive opt-outs, carried to 70B and 17T tokens.
- [EU AI Act GPAI obligations (European Commission)](https://digital-strategy.ec.europa.eu/en/factpages/general-purpose-ai-obligations-under-ai-act) — the copyright policy and training-content summary duties.

## Key terms

- **Common Crawl** — a free non-profit archive of the public web since 2008; the base of most LLM web data.
- **Crawl / dump / snapshot** — one crawl cycle released as a unit, named `CC-MAIN-YYYY-WW`.
- **WARC** — the raw archive format: HTTP requests and responses with full HTML.
- **WAT** — JSON metadata extracted from WARC records: headers, meta tags, links.
- **WET** — Common Crawl's extracted plain text; convenient but low quality.
- **CCBot** — Common Crawl's crawler; it obeys robots.txt rules addressed to it.
- **robots.txt** — a file telling crawlers what they may fetch, per user agent (RFC 9309).
- **AIPREF / RSL** — per-use signals next to robots.txt: an IETF draft vocabulary (`train-ai`, `ai-use`, `search`) and a machine-readable licence standard.
- **Fair use** — the US doctrine that allows some unlicensed uses, judged on four factors.
- **TDM exception** — EU rule allowing text and data mining, with an opt-out for rights holders (DSM Directive Article 4).
- **GPAI obligations** — EU AI Act duties for general-purpose model providers: copyright policy, training-content summary, documentation.
- **Lawful basis (GDPR)** — the legal ground for processing personal data, such as legitimate interest.
- **Permissive license** — a license (MIT, Apache-2.0, BSD, CC-BY) that allows reuse with few conditions, usually attribution.
- **Share-alike (BY-SA)** — a license condition that adaptations must carry the same license.
- **Shadow library** — a pirate collection of copyrighted books or papers (LibGen, Books3); a red-tier source.
- **Provenance** — per-document record of origin, license, acquisition date and processing.
- **Source inventory** — the table of sources with tokens, mix weights, epochs, licenses and risk tiers.
