# D05 · Model-Based Quality and Safety Filtering

> After extraction, heuristics and deduplication (D02-D04), the single biggest lever on what a 30-40B model learns per token is which documents a *model* decides to keep; it is also where you decide how many unique tokens you have left, what your model will never see (toxic text, PII, hazardous knowledge) and whose writing counts as "quality".

## Learning goals

- You can explain how CCNet uses a KenLM 5-gram model's perplexity to rank web pages, compute a perplexity from log-probabilities, and name what perplexity filtering gets wrong.
- You can describe how a fastText quality classifier works, why DCLM picked OpenHermes-2.5 + ELI5 as positives, and implement an equivalent classifier in PyTorch.
- You can describe the FineWeb-Edu recipe (LLM annotations, distilled regression head, threshold 3) and estimate its compute cost.
- You can explain why a 15T-token training run cannot live on a top-10% filtered set, and how Nemotron-CC ensembles and OLMo 3 quality-aware upsampling keep more tokens.
- You can design the safety layer of a pipeline: URL blocklists, toxicity/NSFW classifiers, PII regexes and masking, and hazardous-knowledge filters, with their costs.
- You can explain how quality filters encode bias and how cheap data poisoning is (250 documents), and list practical defenses.
- You can explain why 2026 pipelines filter AI-generated web text (about 30% of filtered 2026 web tokens), and where LLM curators (Generative Curation) and metadata labels fit.

## Watch first

- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 13: Data 1](https://www.youtube.com/watch?v=WePxmeXU1xg) — Stanford Online (Percy Liang), ~79 min. Watch for how each dataset's filtering (C4, CCNet, RefinedWeb, Dolma, DCLM, Nemotron-CC) shaped the next.
- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 14: Data 2](https://www.youtube.com/watch?v=9Cd0THLS1t0) — Stanford Online (Percy Liang), ~79 min. Watch the filtering section: KenLM, fastText, "target vs raw" selection and toxicity.
- [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) — Andrej Karpathy, ~3 h 31 min. Watch the first ~15 minutes: the FineWeb pipeline (URL filtering, extraction, language ID, PII removal) on real documents.
- [Stanford CS25: V4 I Behind the Scenes of LLM Pre-training: StarCoder Use Case](https://www.youtube.com/watch?v=jm2hyJLFfN8) — Stanford Online (speaker Loubna Ben Allal, Hugging Face), ~62 min. Watch for filtering ablations, PII redaction and opt-outs.

## Why model-based filtering

### What heuristics miss

Heuristic filters (D03) are rules on surface statistics (punctuation, word length, repeated n-grams, symbol ratios). They remove obvious junk cheaply and with high precision. They cannot answer the question you really care about: *will training on this page make the model better at the things I want?* A well-formatted page of celebrity gossip and a well-formatted explanation of the Krebs cycle look the same to a heuristic.

A model-based filter learns a score $s(x)$ for a document $x$ from examples of what "good" looks like. Four families exist, in increasing cost and increasing power:

1. **Reference-domain likelihood**: train a language model on a trusted corpus (Wikipedia) and score pages by how likely that model finds them (CCNet, 2019).
2. **Binary classifiers**: train a cheap classifier to separate a curated positive set from random web text (GPT-3's filter, DCLM's fastText, 2024).
3. **LLM judgments distilled into a classifier**: ask a strong LLM to grade a sample of pages on a rubric, then train a small model to predict those grades on all pages (FineWeb-Edu, Nemotron-CC, Llama 3, Qwen3, 2024-2025).
4. **An LLM as the curator**: give an LLM a plain-language description of the data you want and let it extract and filter pages directly, then distill its decisions into a cheap cascade (Generative Curation, December 2026; see below).

The same machinery, with different labels, gives you the safety filters: toxicity, NSFW, PII, hazardous knowledge.

### Selection as math

Write the raw pool as a set of documents $\{x_i\}$ with token counts $n_i$. A filter is a score $s(x)$ plus a decision rule. The simplest rule is a threshold $\tau$: keep $x_i$ if $s(x_i) > \tau$. The kept fraction is $f(\tau) = \sum_i n_i \mathbb{1}[s(x_i) > \tau] / \sum_i n_i$, where $\mathbb{1}[\cdot]$ is 1 when the condition holds and 0 otherwise.

A more general rule assigns each document a **sampling weight** $w(s)$: the expected number of times it appears in training. A hard threshold is $w(s) = \mathbb{1}[s > \tau]$. A soft rule can drop the bottom, keep the middle once and repeat the top several times. The best 2025-2026 pipelines use weights.

Two quantities fall out of any rule and must be checked against your training budget $D$ (tokens):

- **Unique tokens kept** $U = \sum_i n_i \mathbb{1}[w(s_i) > 0]$.
- **Effective epochs** $D / U$ on the kept data (or per bucket, $w$ itself).

For a 32B model, the compute-optimal Chinchilla budget is about $20 \times 32 \times 10^9 = 640\text{B}$ tokens (see O01), but 2025-2026 models of this size are trained far past that, on 15-36T tokens (Qwen3 used 36T for all sizes). A filter that leaves 1T unique tokens is fine for a 640B-token run and a problem for a 15T-token run, because repetition beyond about 4 epochs stops paying (see D07).

One useful mental model: a quality classifier estimates how much a document looks like the **target distribution** (the positives) instead of the **raw distribution** (the web). Importance resampling methods such as DSIR make this explicit by sampling with weight $p_{\text{target}}(x) / p_{\text{raw}}(x)$. A binary classifier trained on balanced positives and negatives outputs $P(\text{pos} \mid x)$, and, if the classifier is well calibrated, the odds $P(\text{pos} \mid x) / P(\text{neg} \mid x)$ equal that density ratio. So "keep the top 10% by classifier score" means "keep the 10% of the web that most over-represents the target relative to the web". Choose the target and you choose what the model learns.

Do not take "target" too literally. Apple's "Removing Noise, not Finding Gold" (Nait Saada et al., revised June 2026) found that classifier filtering improves downstream tasks but need not lower loss on the reference set, and that training on the filtered web can beat training on the reference set, because the classifier implicitly filters it too. A quality classifier is a **noise remover**, not a gold finder: the reference set gives a direction, not a mix to copy.

## Perplexity filtering with KenLM (CCNet)

### n-gram language models and perplexity

An $n$-gram language model predicts each token from only the previous $n-1$ tokens: $p(t_j \mid t_{j-n+1}, \dots, t_{j-1})$. It is trained by counting: how often each $n$-gram appears in the training corpus, divided by how often its $(n-1)$-token prefix appears. Most long $n$-grams never appear in training, so the raw counts are smoothed. **Kneser-Ney smoothing** backs off to shorter contexts and gives the backed-off estimate a weight based on how many *different* contexts a word appears in (so "Francisco" gets low unigram weight because it nearly always follows "San").

**KenLM** (Heafield, 2011) is the standard C++ library for building and querying such models. It stores them in compressed tries and scores millions of words per second on one CPU core, which is why it is still used on trillion-token corpora.

**Perplexity** of a model on a sequence of $N$ tokens $t_1, \dots, t_N$ is the exponential of the average negative log-likelihood:

$$\text{PPL} = \exp\left(-\frac{1}{N} \sum_{j=1}^{N} \ln p(t_j \mid t_{<j})\right).$$

Intuition: a perplexity of 300 means the model is, on average, as uncertain as if it chose uniformly among 300 tokens at each step. Low perplexity under a Wikipedia-trained model means "this text looks like Wikipedia".

One practical trap: KenLM returns **base-10** log probabilities. If $L_{10} = \sum_j \log_{10} p(t_j)$ is the total score, then

$$\text{PPL} = 10^{-L_{10}/N}.$$

Using $\exp$ on a base-10 score gives a number that is wildly too small.

### The CCNet recipe

CCNet (Wenzek et al., 2019, Facebook AI) was the first widely used Common Crawl pipeline that added a model-based quality step. Per language it:

1. Deduplicates paragraphs by hashing (the first 64 bits of the SHA-1 of each normalized paragraph).
2. Identifies the language with the fastText language-ID model (176 languages) and keeps pages whose top-language score is above 0.5.
3. Trains a SentencePiece tokenizer and a **5-gram Kneser-Ney KenLM model on Wikipedia** in that language (48 languages released).
4. Scores every paragraph's perplexity and splits each language into three equal-size parts, **head, middle and tail**, by perplexity terciles. Thresholds are set per language because, for example, the English model was trained on 534M of Wikipedia text and the Gujarati model on only 12M (the paper gives no unit), so their perplexity scales differ.

CCNet labeled the tail; it did not delete it. Head data trained better fastText embeddings than middle or tail data, and better BERT-base models than Wikipedia did. Later datasets used the labels as filters: LLaMA 1 (2023) used CCNet with a linear classifier on top, RedPajama-V2 ships CCNet perplexity as a quality signal, and Nemotron-CC (2024) still applies a KenLM perplexity filter to its low-quality buckets.

A minimal scoring loop, with the `kenlm` Python bindings:

```python
import math
import kenlm  # pip install kenlm; model trained with KenLM's lmplz on tokenized Wikipedia

lm = kenlm.Model("wiki.en.5gram.arpa.bin")

def perplexity(tokens: list[str]) -> float:
    text = " ".join(tokens)              # KenLM expects space-separated tokens
    log10_total = lm.score(text, bos=True, eos=True)
    n = len(tokens) + 1                  # +1 for the end-of-sentence token
    return 10 ** (-log10_total / n)      # base 10, not e
```

### Worked example: perplexity numbers

A 199-token paragraph (200 scored tokens with the end-of-sentence token) gets a KenLM score of $-560$.

- Average $\log_{10}$ probability per token: $-560 / 200 = -2.8$.
- $\text{PPL} = 10^{2.8} \approx 631$.
- If you mistakenly compute $e^{2.8}$ you get $\approx 16.4$ and decide the page is cleaner than nearly all of Wikipedia.

Suppose the English head/middle tercile cut points on your snapshot are 300 and 600. The paragraph at 631 is in the tail. Whether that is right depends on what it is: CCNet's authors report that keyword-list spam lands in the tail (good), but so do valid blog comments with conversational language and specialist forums with jargon (bad, if you want those).

### What perplexity filtering gets wrong

- **It measures similarity to the reference, not usefulness.** A Wikipedia model rewards encyclopedic register. Dialogue, code, math, recipes, fiction and informal but correct explanations score as "low quality".
- **It rewards boring, repetitive text.** Very low perplexity often means boilerplate, templated pages or text that is literally in Wikipedia. Some pipelines filter both tails.
- **It is not robust across languages or domains.** Scales depend on the reference corpus size, so thresholds must be set per language (CCNet) and cannot transfer across domains.
- **It loses to classifiers in head-to-head tests.** In DCLM's 1B-parameter ablations (Table 4), perplexity filtering scored 29.0 on the CORE benchmark average versus 30.2 for the fastText OH-2.5 + ELI5 classifier and 27.5 for no model-based filter.

Perplexity remains useful as a cheap *signal* (a feature among several), especially for low-resource languages where you have Wikipedia but no labeled data.

## fastText quality classifiers (DCLM)

### How fastText works

fastText (Joulin et al., 2016) is a linear text classifier built for speed. For a document it:

1. Splits text into words and, optionally, word $n$-grams (DCLM uses **bigrams**).
2. Hashes each word and $n$-gram into one of $B$ buckets (default about 2 million) and looks up a $d$-dimensional embedding $e_b$ for each bucket.
3. Averages the embeddings: $h = \frac{1}{|x|} \sum_{b \in x} e_b$.
4. Applies a linear layer and a softmax: $P(y \mid x) = \text{softmax}(W h)_y$.

That is it: no attention, no depth. It trains in minutes on a CPU and classifies on the order of thousands of documents per second per core, so a trillion-token corpus costs CPU-hours, not GPU-days. Because it is a bag of $n$-grams, it learns *vocabulary and phrasing* that distinguish positives from negatives rather than deep semantics.

### Choosing positives: OH-2.5 + ELI5

The classifier is only as good as its positive set. The DCLM team (Li et al., 2024) fixed everything but the data and tested many reference sets. The winner used about 400k documents, half positive and half negative:

- **Positives**: instruction-formatted text from **OpenHermes-2.5** (OH-2.5, a large instruction-tuning dataset of GPT-4-generated answers) plus high-scoring posts from the Reddit community **r/ExplainLikeImFive** (ELI5).
- **Negatives**: random documents from their RefinedWeb reproduction (heuristically filtered Common Crawl).
- **Rule**: keep the **top 10%** of documents by classifier score.

Why would chat data be a good target for *pretraining*? Both sources are dense, direct explanations written to answer a question. They look like the text a model must produce later, and they carry a lot of knowledge per token. At 7B (Table 5), OH-2.5 + ELI5 at 10% scored 41.0 CORE, versus 35.7 with Wikipedia as the positive set, 34.7 with OpenWebText2 and 37.5 with a GPT-3-style reference mix. Keeping 15% or 20% instead of 10% scored 39.8 and 38.7.

The resulting dataset, **DCLM-Baseline** (about 3.8T tokens), trained a 7B model to 64% 5-shot MMLU on 2.6T tokens, 6.6 points above the previous best open-data model (MAP-Neo) with 40% less compute. DCLM also found that human judgments of "quality" were a poor predictor of which filter gave the best model. Measure with training runs, not by reading samples.

OLMo 3 (Ai2, 2025) kept this recipe: its fastText quality classifier uses OH-2.5 and ELI5 positives, adds UltraChat-200k and WildChat-1M, and uses 30 GB sampled from DCLM-RefinedWeb as negatives.

### A fastText-style classifier in PyTorch

In production you would call the `fasttext` library (`fasttext.train_supervised(input=..., wordNgrams=2)`). The PyTorch version below shows there is nothing hidden.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class FastTextLike(nn.Module):
    """Hashed unigram+bigram bag-of-embeddings followed by a linear layer."""

    def __init__(self, buckets: int = 2_000_000, dim: int = 64, classes: int = 2) -> None:
        super().__init__()
        self.buckets = buckets
        self.emb = nn.EmbeddingBag(buckets, dim, mode="mean")
        self.out = nn.Linear(dim, classes)

    def ids(self, text: str) -> torch.Tensor:
        w = text.lower().split()
        grams = w + [a + " " + b for a, b in zip(w, w[1:])]
        return torch.tensor([hash(g) % self.buckets for g in grams] or [0])

    def forward(self, texts: list[str]) -> torch.Tensor:
        ids = [self.ids(t) for t in texts]
        offsets = torch.tensor([0] + [len(i) for i in ids[:-1]]).cumsum(0)
        return self.out(self.emb(torch.cat(ids), offsets))

model = FastTextLike()
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
texts = ["photosynthesis converts light energy into chemical energy stored in glucose",
         "click here best price buy now free shipping limited offer"]
labels = torch.tensor([1, 0])  # 1 = positive (OH-2.5/ELI5-like), 0 = random web
for _ in range(50):
    loss = F.cross_entropy(model(texts), labels)
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    score = model(["photosynthesis stores energy in glucose"]).softmax(-1)[0, 1].item()
```

(Python's `hash` is randomized per process; a real pipeline uses a stable hash such as FNV or MurmurHash so scores are reproducible across workers.)

### Thresholds are a budget decision

The threshold sets the kept fraction $f$, and $f$ times your raw pool sets your unique tokens. Plot a curve, not a number: for each candidate $f \in \{5\%, 10\%, 20\%, 40\%\}$, train a small proxy model on the same token budget and evaluate. DCLM found 10% best for a 7B model at roughly Chinchilla-scale budgets. That answer moves when the budget grows, as the next sections show.

## LLM-annotated scores and distilled classifiers (FineWeb-Edu)

### The annotation prompt

A fastText classifier learns "looks like the positives". An LLM can apply a *rubric*. FineWeb-Edu (Penedo et al., 2024, Hugging Face) asked **Llama-3-70B-Instruct** to grade 460k pages sampled from one FineWeb snapshot on an **additive 0-5 educational-value scale**: one point for some basic educational information, more points for closer fit to educational standards, up to 5 for content outstanding for teaching at primary or grade-school level. Additive rubrics give more consistent grades than "rate from 0 to 5", because the model checks one criterion at a time. The prompt targets grade-school to middle-school knowledge, so it does not just favor technical pages like arXiv papers.

### Distilling into a small classifier

Running a 70B model over 15T tokens is out of the question (see the worked example), so the annotations train a small, fast model:

- **Model**: the **Snowflake-arctic-embed-m** embedding model (BERT-base sized, about 110M parameters), frozen, with a **linear regression head** on top predicting the 0-5 score.
- **Training**: 410k annotations, 20 epochs, learning rate $3 \times 10^{-4}$; 50k held out.
- **Decision**: round the prediction, keep pages scoring **3 or higher**. As a binary classifier at threshold 3 it reaches **F1 = 82%** on the held-out set.
- **Result**: **FineWeb-Edu, 1.3T tokens** out of FineWeb's 15T (about 8.7%). A 5.4T-token variant with threshold 2 was released too. In their 1.71B-parameter, 350B-token ablations, MMLU went from 33% to 37% and ARC from 46% to 57%.

This "LLM labels a sample, small model labels everything" pattern is now standard. Llama 3 (2024) used a fastText "would Wikipedia reference this?" classifier, DistilRoBERTa classifiers trained on Llama 2 labels, and separate code and math classifiers. Qwen3 (2025) labeled over 30T tokens this way and mixed at the *instance* level with proxy models. SmolLM2's FineMath and Stack-Edu (D06) are the same recipe for math and code.

Two design choices matter more than the architecture:

- **The rubric is the target.** An "educational value" rubric favors textbook-like pages and boosts MMLU and ARC (knowledge and science QA). It does less for HellaSwag-style commonsense or for conversational ability. Pick rubrics for the capabilities you want.
- **License and provenance of labels.** Nemotron-CC did not use the FineWeb-Edu classifier because its labels came from Llama 3, whose license restricts using outputs to improve other models. Check the terms of any model you use as an annotator.

### Worked example: the cost of annotation versus classification

Assume about 1,000 tokens per page and count forward-pass FLOPs as $2 \times \text{params} \times \text{tokens}$ (see O01).

- **Annotating the sample** with a 70B model: $2 \times 70 \times 10^9 \times 460{,}000 \times 1{,}000 \approx 6.4 \times 10^{19}$ FLOPs, before counting the generated output. That is a few hours on one 8-GPU node.
- **Classifying all of FineWeb** (15T tokens) with a 110M-parameter encoder: $2 \times 110 \times 10^6 \times 15 \times 10^{12} = 3.3 \times 10^{21}$ FLOPs. FineWeb-Edu reports **6,000 H100 GPU-hours** for this step, which implies about $3.3 \times 10^{21} / (6{,}000 \times 3{,}600\ \text{s}) \approx 150$ TFLOP/s sustained per GPU: plausible for BF16 encoder inference.
- **Annotating all 15T tokens with the 70B model instead**: $2 \times 70 \times 10^9 \times 15 \times 10^{12} = 2.1 \times 10^{24}$ FLOPs, about **640x** the classifier cost.
- For scale, **training** a 32B dense model on 15T tokens costs $6 \times 32 \times 10^9 \times 15 \times 10^{12} \approx 2.9 \times 10^{24}$ FLOPs. Labeling every page with the big LLM would cost almost as much as training the model. Distillation brings the filter down to about 0.1% of training compute.

## Ensembles and keeping more tokens (Nemotron-CC)

### Why the top 10% is not enough for a 15T-token run

DCLM and FineWeb-Edu both throw away about 90% of their input: fine for a 7B model on 1-3T tokens, not for long runs. The Nemotron-CC paper (Su et al., NVIDIA, 2024) counted unique real tokens: DCLM-Baseline has 3.8T tokens but only about **1.0T unique**; FineWeb-Edu-2 has 5.4T total and about **1.1T unique**. If you train a 32B model on 15T tokens and half the budget comes from such a set, you need $7.5\text{T} / 1.0\text{T} = 7.5$ epochs of it, well past the point where repetition helps (see D07).

The fix is to *keep more tokens without lowering average quality much*. Nemotron-CC did four things:

1. **Better extraction**: jusText instead of Trafilatura gave 28.6% more high-quality tokens, 57.4% with heuristic filters also skipped (D03).
2. **An ensemble of classifiers** instead of one.
3. **Fewer heuristic filters on high-quality data**: heuristics had removed 18% of the tokens the classifiers rated highest.
4. **Synthetic rephrasing** of low-quality pages (to clean them) and high-quality pages (to get new variants), see D08.

The result: **6.3T tokens, 4.4T unique real plus 1.9T synthetic**, matching DCLM on MMLU for an 8B model at 1T tokens, with four times more unique real tokens. An 8B model trained for 15T tokens (7.2T from Nemotron-CC) beat Llama 3.1 8B by 5 MMLU points.

### Ensembling by max over bucketed scores

Nemotron-CC used three classifiers: two FineWeb-Edu-style regression heads on Snowflake-arctic-embed-m embeddings, trained on labels from **Mistral 8x22B-Instruct** and **Nemotron-340B-Instruct**, plus the **DCLM fastText** classifier. Their raw scores live on different scales, so each classifier's scores are converted to **ranks** and cut into 20 buckets (0-19) of about 5% of the data each. The ensemble score of a document is the **maximum** bucket across the three.

Why max and not mean? Each classifier has a different idea of quality (educational value vs. "looks like a good answer"). The max keeps a page if *any* classifier strongly likes it, which raises recall and diversity. The cost is more mass in the top buckets. If the three classifiers were independent, the chance that a document lands in bucket 19 of at least one would be

$$1 - (1 - 0.05)^3 \approx 14.3\%,$$

versus 5% for one classifier. Because they agree a lot, the real "High" bucket held **12.6%** of tokens (553B). The 20 buckets were then grouped into five labels (High, Medium-High, Medium, Medium-Low, Low) using short annealing runs that measured each bucket's effect on an 8B model.

### Quality-aware upsampling instead of hard thresholds (OLMo 3)

Once documents carry quality buckets, a threshold is a crude rule: weight 1 above it, 0 below. OLMo 3 (Ai2, 2025) sorted its deduplicated web pool into **24 topics × 20 quality tiers = 480 subsets** (topics from a WebOrganizer classifier distilled into fastText) and then applied a **quality-aware upsampling curve**: a monotonically increasing weight $w(q)$ of quality percentile $q$. In the report's example, the bottom 40% is discarded and the top 5% is repeated 7 times, with smooth growth in between. The report says this beats flat filtering in data-constrained settings, for example when building a 250B-token mix from a 1T-token pool. OLMo 3's 5.9T-token pretraining mix (Dolma 3 Mix) was drawn this way from a 9T-token pool.

This connects filtering to mixing: the "filter" is now a sampling weight per bucket, and choosing it is a mixture-search problem (see D07).

### The quality versus diversity trade-off

Every quality score has a *mode*: the kind of page it likes most. Pushing the threshold up concentrates the data around that mode.

- **What you gain**: higher knowledge density per token; fast early gains on MMLU/ARC-style benchmarks.
- **What you lose**: topics, registers and styles the classifier does not like (fiction, conversation, niche hobbies, non-Western sources), and unique tokens. FineWeb-Edu's own ablations show it helps knowledge and reasoning benchmarks a lot more than HellaSwag.
- **What happens over a long run**: once the top slice has been repeated several times, the marginal value of seeing it again drops below the value of fresh, slightly lower-quality tokens. The optimum threshold therefore *falls* as the token budget rises. This is the core argument of Nemotron-CC ("long-horizon pretraining") and the reason OLMo 3 repeats the top and keeps the middle.

CuraWeb (Meituan, June 2026) makes diversity an explicit objective: rule-based plus model-driven cleaning, n-gram plus semantic dedup, then a multi-objective sampler over quality, redundancy and diversity. It argues that single-score filters (FineWeb-Edu, DCLM) lose long-tail knowledge; at 3B parameters and 200B tokens, its 2T-token English corpus beat the best baseline (DCLM) by 1.8 points on average, most on knowledge and reasoning.

Practical rule for a 30-40B model on 15T+ tokens: score everything with 2-3 different classifiers, bucket by rank, keep roughly the top 50-70% of the web pool with weights that rise with quality, and spend the top buckets in the final annealing stage (D07). Then *measure* with proxy runs at your actual repetition levels.

### 2025-2026: label once, and LLMs as curators

**Label once, filter later.** Attach several labels to every document and choose subsets later by query. **Essential-Web v1.0** (June 2025) labeled 24T tokens with a 12-category taxonomy using a 0.5B-parameter annotator distilled from Qwen2.5-32B-Instruct. Simple label queries then gave STEM, web-code and medical sets that beat specialized ones, though not for math. Qwen3's 30T labeled tokens and OLMo 3's 24 topics × 20 quality tiers follow the same pattern. GLM-5 (February 2026) adds a different axis: next to a DCLM-style classifier on sentence embeddings, a **"World Knowledge" classifier**, tuned on Wikipedia entries and LLM labels, recovers factual content from medium-low-quality pages that a style-based classifier would drop.

**Generative Curation (GC-LLM).** Ryan et al. (December 2026) replace both the HTML extractor and the filter with an LLM prompted by a natural-language specification of useful training data. On a fixed Common Crawl pool it kept **13.5x the tokens of DCLM and 1.3x those of Nemotron-CC**, and 157M-2.9B models trained on it reached up to 12.9% lower bits per byte than both. To cut cost they distill it into a cascade: fastText, then a 26M-parameter transformer, then a 68M-parameter BERT. The cascade agrees with the LLM on 94.6% of decisions. The released **Atlantic-CC** has 17.1T tokens. It is the FineWeb-Edu pattern applied to extraction plus filtering. Evidence is at small scale (up to 2.9B); treat it as a strong candidate, not a settled default.

## Toxicity, NSFW and PII

### URL blocklists and toxicity classifiers

Safety filtering happens at three granularities, from cheapest to most expensive:

- **Domain and URL**: drop pages from known adult, malware or hate domains. FineWeb uses the **UT1 blocklist** (a French university-maintained list of adult and other categories) plus a check for adult words in the URL. Llama 3 removes harmful and adult domains.
- **Word lists**: C4 dropped any page containing a single word from a public list of "bad words". Llama 3 uses "dirty word" counts to catch adult sites missing from blocklists. Word lists are high-recall and low-precision (see bias below).
- **Classifiers**: Dolma (Ai2, 2024) trained fastText classifiers on the **Jigsaw Toxic Comments** dataset for "hate" and "NSFW", ran them on every sentence and removed sentences above a threshold. Its "High" threshold ($\tau = 0.4$) removed 5.5-7.3% of content; its "Low" threshold ($\tau = 0.0004$) removed 29-35%. The aggressive setting generally gave better downstream scores, but Dolma used the High threshold to keep enough tokens.

Toxicity filtering has a known trade-off. Longpre et al. (2023, 28 models of 1.5B parameters) found that removing toxic text reduces toxic generations but also hurts the model's ability to *recognize* toxicity, and costs some general performance. Li et al. (ICML 2025, "When Bad Data Leads to Good Models") pretrained OLMo-1B models with more or less toxic data: more toxic data made toxicity more linearly separable inside the model, so post-training or steering removed it *more* cleanly. The common position: remove the worst (CSAM, explicit sexual content, extreme hate) and keep enough of the rest for the model to understand it; handle behavior in post-training (M15-M16).

### PII detection and redaction

**Personally identifiable information (PII)** is data that identifies a person: email addresses, phone numbers, IP addresses, government IDs, physical addresses, names in context. Models memorize rare strings that repeat (D04), so PII in training data can leak at inference.

At trillion-token scale published pipelines use **regular expressions** for high-precision types, because classic model-based detectors (Microsoft Presidio, NER models) are far slower:

- Dolma detects emails, IP addresses and phone numbers with regexes. Documents with 5 or fewer PII spans get each span replaced by a placeholder token (`|||EMAIL_ADDRESS|||`, and so on; 0.02% of documents); documents with more are removed (0.001%). Ablations found no measurable effect on model quality from either choice, because so little text is affected.
- FineWeb anonymizes email addresses and public IP addresses with regexes in its release.
- For code, StarCoder (2023) trained a dedicated NER model, **StarPII**, to find names, emails, keys, passwords, IPs and usernames; StarCoder2 (2024) reused it on source code, issues, pull requests and StackOverflow. Dolma used the `detect-secrets` library for API keys.
- **OpenAI Privacy Filter** (April 2026, Apache 2.0) is an open model-based option for names, addresses and secrets that regexes cannot catch. It is a small gpt-oss-like MoE (1.5B total, 50M active parameters per token), pretrained autoregressively, then converted into a bidirectional token classifier with banded attention and a 128,000-token context. It tags 8 categories as BIOES spans (begin, inside, outside, end, single); a constrained Viterbi decoder with tunable transition biases trades precision against recall at run time. Its card calls it a redaction aid, not an anonymization guarantee, and warns of weaker results outside English. Try this causal-LM-to-tagger conversion for your own classifiers too.

```python
import re

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")

def redact(doc: str, max_spans: int = 5) -> str | None:
    """Mask PII spans, or drop the document when it is PII-dense (Dolma-style)."""
    spans = EMAIL.findall(doc) + IPV4.findall(doc)
    if len(spans) > max_spans:
        return None
    doc = EMAIL.sub("|||EMAIL_ADDRESS|||", doc)
    return IPV4.sub("|||IP_ADDRESS|||", doc)
```

Design notes: replace with a consistent typed placeholder rather than deleting, so sentences stay grammatical and the model learns one pattern; exempt private and documentation IP ranges so the model still knows `127.0.0.1` and `192.168.0.1`; and do not regex-redact code blindly (masking a string literal in a test can break the program).

### Hazardous knowledge filtering

A newer category is filtering text that gives serious uplift for weapons of mass harm, especially **CBRN** (chemical, biological, radiological, nuclear). The gpt-oss model card (OpenAI, 2025) states that pretraining data was filtered for harmful content, reusing the CBRN pretraining filters from GPT-4o. "Deep Ignorance" (O'Brien et al., 2025) pretrained 6.9B models with a multi-stage biothreat-proxy filter and found the filtered models resisted up to 10,000 steps and 300M tokens of adversarial fine-tuning on biothreat text, over an order of magnitude better than post-training safeguards, with no loss on unrelated capabilities. DETER (Glarou and Jaggi, November 2026) adds a cheap step on top: interleave gradient ascent on unwanted-domain text with normal pretraining on the filtered corpus. In their medical-knowledge test at 1B parameters, an attacker needed over 20x as many PubMed fine-tuning tokens to reach the unfiltered model's PubMed loss as after filtering alone, and suppression beat post-hoc unlearning. For open weights, where fine-tuning is the threat, test filtering plus suppression. The limit: a filtered model can still use dangerous information if it is given in context (for example via search), so filtering is one layer of defense.

## Bias, data poisoning and adversarial content

### Every quality filter encodes a notion of whose text is "good"

Filters are trained on someone's idea of quality, and that idea is not neutral.

- **Word lists**: Dodge et al. (2021) found that C4's bad-word blocklist removed documents in African American English and Hispanic-aligned English at much higher rates (42% and 32%) than White-aligned English (6.2%), and disproportionately removed text about LGBTQ+ identities.
- **Classifiers**: Gururangan et al. (2022) ran GPT-3's quality filter (positives: Wikipedia, books, WebText) on U.S. high-school newspaper articles. Articles from larger schools and from wealthier, more educated, urban ZIP codes were more likely to be rated "high quality"; the score did not track factuality or literary acclaim.
- **Perplexity**: a Wikipedia reference model penalizes dialects and registers under-represented in Wikipedia, and its thresholds differ across languages.

What to do about it: audit what each filter removes (sample *rejected* documents by topic, dialect, language and domain); use several reference sets and ensembles; prefer soft weights; and evaluate on the populations and tasks you care about, not only MMLU.

### Data poisoning is cheap

**Data poisoning** means an attacker places documents in your training data to change the model's behavior: insert a **backdoor** (a trigger phrase that causes a chosen behavior), plant false beliefs, or degrade quality. Pretraining data comes from the open web, so anyone can write to it.

- **Getting poison into the crawl is easy.** Carlini et al. (2023) showed **split-view poisoning**: datasets distributed as URL lists can be poisoned by buying expired domains the URLs point to. They could have poisoned 0.01% of LAION-400M or COYO-700M for about $60. **Frontrunning poisoning** times malicious Wikipedia edits to land just before a snapshot is taken.
- **Poison survives post-training.** Zhang et al. (2024) pretrained 600M-7B models; poisoning 0.1% of the data was enough for 3 of 4 attack goals to persist through SFT and DPO, and a denial-of-service backdoor worked at 0.001%.
- **The number of poison documents needed is roughly constant, not a fraction.** Souly et al. (Anthropic, UK AISI and others, 2025) pretrained 600M-13B models on Chinchilla-optimal data (6B-260B tokens) and found that about **250 poisoned documents** implanted a backdoor at every size, even though the largest model saw over 20 times more clean data.

Worked example. The paper's poisoned documents average about 1,680 tokens, so 250 of them are about 420,000 tokens. In a 260B-token run, that is $420{,}000 / 2.6 \times 10^{11} \approx 1.6 \times 10^{-6}$, about 0.00016% of training tokens. In a 32B model's 15T-token run, the same 250 documents are about $2.8 \times 10^{-8}$ of the data. If the constant-count result holds at this scale, no fraction-based filter tuned to "catch the noisy 1%" will notice them.

### Defenses

None of these is complete; use several.

- **Content hashes for URL-list datasets**: store a hash of each document at collection time and reject downloads that do not match (Carlini et al.'s main fix for split-view poisoning).
- **Provenance and snapshot hygiene**: prefer Common Crawl WARC contents you fetch and freeze yourself; randomize or delay snapshots of editable sources like Wikipedia.
- **Deduplication and repetition caps** (D04): near-dedup and per-domain caps reduce repeated triggers, but the 250-document result shows this is not enough alone.
- **Anomaly detection on rare strings**: rare token sequences that recur across unrelated domains, bursts of similar new domains, odd triggers paired with gibberish or fixed responses.
- **Behavioral testing after training**: red-team for triggers, and keep held-out "canary" checks. Hubinger et al. ("Sleeper Agents", 2024) showed backdoors can survive safety training.

### AI-generated and templated web text

Adversarial content also includes **SEO spam and LLM-generated filler** written to rank well. These pages are fluent, so they can score well on quality classifiers trained on fluent positives. Labs now report it:

- **DeepSeek-R1** (2025) reports that some web pages in its base model's crawl "contain a significant number of OpenAI-model-generated answers".
- **DeepSeek-V4** (April 2026) filters web data "to remove batched auto-generated and templated content", citing the risk of **model collapse** (quality loss when models train on recursively generated data).
- **GLM-5** (February 2026) filters its math and science data to "strictly avoid the use of synthetic, AI-generated, or template-based data".

The scale is now measured. Russell et al. (September 2026) ran the Pangram AI-text detector on 2026 web data *after* FineWeb filtering: **27.5%** of tokens from June 2026 were labeled AI-generated, **31.1%** by August. They pretrained 800 models (20M-973M parameters) at different AI:human ratios. For data-starved models, AI web text first helps, then hurts; for models with plenty of human text it raises loss almost at once, which Chinchilla-style laws do not predict. Their advice: filter AI text when your target is human text, repeat human text before adding AI web text (D07), and report human and AI validation loss separately. They released **WildAI**, an 83B-token labeled corpus.

Quality classifiers may not transfer to generated text: Hugging Face's FineTranslations (January 2026, FineWeb2 translated into English by Gemma3 27B) found FineWeb-Edu classifier filtering did not help on the translations, so they trained a new one. And deliberate, verified synthetic data (D08) is a separate, controlled source; the filter targets uncontrolled AI web text. Useful signals: AI-text classifiers, template fingerprints (pages on a domain that differ only in slots), bursts of new domains with similar content and recrawl signals (domain age, link structure). Re-check detectors on every new crawl.

## Putting it together: a 2026 filter stack

After extraction, heuristics and dedup (D03-D04), a 2026 pipeline for a 30-40B model runs these model-based steps, cheapest first:

1. **URL and domain blocklists** (adult, malware, hate); drop or down-weight domains that serve batched templated pages.
2. **PII**: regexes with typed placeholders; drop PII-dense pages; secrets scanners on code; a small tagger (OpenAI Privacy Filter) for names and addresses in high-risk sources.
3. **Toxicity / NSFW** classifiers at a permissive threshold: remove the worst, keep enough for the model to recognize toxicity.
4. **Hazard (CBRN) filter**, often reused from your previous model (gpt-oss reused GPT-4o's); for open weights, test adding suppression during pretraining (DETER).
5. **AI-generated / templated-content filter** (DeepSeek-V4, GLM-5): about 30% of FineWeb-filtered 2026 web tokens are AI-written.
6. **Quality scores** from 2-3 classifiers (fastText DCLM-style plus LLM-distilled rubric heads, possibly a knowledge classifier), and **topic labels**; store all of them as metadata.
7. **Selection as sampling weights** per topic × quality bucket, chosen with proxy runs; top buckets saved for annealing (D07).
8. **Benchmark decontamination** before anything is frozen (D13).

What is superseded: a single top-10% classifier cut (DCLM-Baseline, 2024) is still a good recipe for a 7B model at 1-3T tokens, but for 15T+ token runs labs moved to ensembles, soft weights, rephrasing (D08) and, newest, LLM curation.

## How frontier labs do it

- **DCLM (2024)**: fastText OH-2.5 + ELI5, top 10% → 3.8T tokens (about 1.0T unique). Still the reference single classifier.
- **FineWeb-Edu (Hugging Face, 2024)**: Llama-3-70B grades distilled into an embedding regression head; threshold 3 → 1.3T tokens.
- **Llama 3 (Meta, 2024)**: domain safety and PII filters, dirty-word counts, fastText and DistilRoBERTa quality classifiers, code and math classifiers.
- **Nemotron-CC (NVIDIA, 2024)**: 3-classifier max-of-buckets ensemble plus rephrasing; 6.3T tokens, 4.4T unique real.
- **Qwen3 (Alibaba, May 2025)**: 30T+ tokens labeled by educational value, field, domain and safety; instance-level mixing.
- **OLMo 3 (Ai2, November 2025)**: fastText quality and topic classifiers; 24 × 20 buckets; upsampling up to 7x → 5.9T-token Dolma 3 Mix.
- **gpt-oss (OpenAI, August 2025)**: reused GPT-4o's CBRN pretraining filters ([model card](https://arxiv.org/abs/2508.10925)).
- **GLM-5 (Zhipu, February 2026)**: DCLM-style sentence-embedding classifier plus a "World Knowledge" classifier; AI-generated and templated math/science text excluded ([report](https://arxiv.org/abs/2602.15763)).
- **DeepSeek-V4 (April 2026)**: 32T (Flash) and 33T (Pro) tokens; web filtering removes batched auto-generated and templated content to reduce model-collapse risk ([report](https://arxiv.org/abs/2606.19348)).
- **OpenAI Privacy Filter (April 2026)**: open PII tagger, 50M active parameters, tunable precision/recall ([model card](https://huggingface.co/openai/privacy-filter)).
- **CuraWeb (Meituan, June 2026)**: joint quality-redundancy-diversity curation; 2T English tokens ([paper](https://arxiv.org/abs/2607.22662)).
- **AI text in the wild (Russell et al., September 2026)**: 31.1% of filtered August 2026 web tokens AI-written; filter it for human-text targets ([paper](https://arxiv.org/abs/2609.40295)).
- **Generative Curation (December 2026)**: LLM curator distilled into a fastText → 26M → 68M cascade; 13.5x DCLM's tokens from the same pool; Atlantic-CC, 17.1T tokens ([paper](https://arxiv.org/abs/2612.02061)).
- **Closed labs** publish no numbers: Gemini 3 Pro's model card lists dedup, safety and quality filtering; GPT-5's system card adds safety classifiers and personal-information filtering; Claude model cards mention dedup and classification.

## Common mistakes and misconceptions

- "Higher classifier score always means better training data, so use the strictest threshold." → The best threshold falls as the token budget grows: at 15T+ tokens strict filtering forces heavy repetition; use quality-weighted sampling.
- "Perplexity under a good LM measures quality." → It measures similarity to the reference corpus. It penalizes code, dialogue, dialects and jargon and rewards boilerplate.
- "The quality classifier needs deep semantic understanding, so use a large model on every document." → Distill: a 70B annotator on about 0.5M pages plus a 110M-parameter classifier on everything costs about 0.1% of training compute.
- "Removing all toxic text makes the model safer." → It reduces toxic generations but can hurt toxicity detection and steerability; remove the worst content and handle behavior in post-training.
- "PII filtering needs an expensive NER model on every page." → At pretraining scale, regexes for emails, IPs and phone numbers plus masking are standard; reserve model-based detectors (StarPII, OpenAI Privacy Filter) for code secrets, names and smaller high-risk sources.
- "Poisoning needs a fixed fraction of the data, so bigger datasets dilute it." → About 250 documents sufficed from 600M to 13B parameters; the absolute count matters, not the fraction.
- "A filter is neutral; it just removes junk." → Word lists and quality classifiers remove dialects, minority-identity text and lower-income sources at higher rates. Audit what you remove.
- "A fluent page is a good page, so LLM-generated web text passes for free." → About 30% of FineWeb-filtered 2026 web tokens are AI-written, and for long runs they hurt; fluency is exactly why style-based classifiers let them through. Add a dedicated AI-text and template filter (DeepSeek-V4, GLM-5).

## Lab

**L13 · Heuristic Cleaning and PII Redaction** (`labs/l13_cleaning/`). The lab is shared with D03. It builds the cheap rule-based stage that runs before the model-based filters in this lesson. From this lesson it uses the PII part: step 6 writes regexes that redact e-mail addresses, IPv4 addresses and phone numbers, and the tests also check cases that must not be redacted.

```bash
uv run pytest tests/labs/test_l13_cleaning.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l13_cleaning.py   # your attempt
```


## Read more

- [CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data (Wenzek et al., 2019)](https://arxiv.org/abs/1911.00359) — the KenLM-on-Wikipedia perplexity recipe and per-language head/middle/tail split.
- [DataComp-LM: In search of the next generation of training sets for language models (Li et al., 2024)](https://arxiv.org/abs/2406.11794) — controlled comparison of filters; the OH-2.5 + ELI5 fastText classifier.
- [The FineWeb Datasets (Penedo et al., 2024)](https://arxiv.org/abs/2406.17557) — FineWeb-Edu annotation prompt, classifier and ablations; read Section 4.
- [Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset (Su et al., 2024)](https://arxiv.org/abs/2412.02595) — why top-10% filtering fails long runs; ensembles and bucket labels.
- [Olmo 3 (Ai2, 2025)](https://arxiv.org/abs/2512.13961) — topic × quality buckets and quality-aware upsampling; Section 3.4.
- [Dolma: an Open Corpus of Three Trillion Tokens (Soldaini et al., 2024)](https://arxiv.org/abs/2402.00159) — toxicity thresholds and PII masking ablations.
- [Generative Curation Yields Bigger and Better Data for Pretraining LLMs (Ryan et al., 2026)](https://arxiv.org/abs/2612.02061) — an LLM curator distilled into a cascade; the newest point on the "keep more tokens" axis.
- [Removing Noise, not Finding Gold: Quality Filtering for Large-Scale Pretraining (Nait Saada et al., Apple, rev. 2026)](https://arxiv.org/abs/2510.00866) — quality classifiers as noise removers.
- [How Much Is an AI Token Worth? Scaling Laws for Wild AI-Generated Web Text (Russell et al., 2026)](https://arxiv.org/abs/2609.40295) — how much 2026 web text is AI-written, and when it hurts.
- [Poisoning Web-Scale Training Datasets is Practical (Carlini et al., 2023)](https://arxiv.org/abs/2302.10149) — split-view and frontrunning attacks, with defenses.
- [Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples (Souly et al., 2025)](https://arxiv.org/abs/2510.07192) — the 250-document result.
- [Deep Ignorance: Filtering Pretraining Data Builds Tamper-Resistant Safeguards (O'Brien et al., 2025)](https://arxiv.org/abs/2508.06601) — hazardous-knowledge filtering at pretraining time.

## Key terms

- **KenLM** — fast C++ library for training and querying smoothed $n$-gram language models.
- **Kneser-Ney smoothing** — $n$-gram smoothing that backs off to shorter contexts weighted by how many contexts a word follows.
- **Perplexity** — $\exp$ of the mean negative log-likelihood per token; lower means the text looks more like the model's training data.
- **CCNet** — 2019 Common Crawl pipeline that splits each language into head/middle/tail by Wikipedia-KenLM perplexity.
- **fastText** — linear classifier over averaged hashed word and $n$-gram embeddings; CPU-fast.
- **OH-2.5 + ELI5** — DCLM's positive set: OpenHermes-2.5 instruction data plus r/ExplainLikeImFive posts.
- **DCLM-Baseline** — 3.8T-token dataset from keeping the top 10% of filtered Common Crawl by the OH-2.5 + ELI5 classifier.
- **FineWeb-Edu** — 1.3T-token FineWeb subset selected by a classifier distilled from Llama-3-70B educational-value grades.
- **Distilled classifier** — a small model trained on a large model's labels, then run on the whole corpus.
- **Classifier ensemble (max-of-buckets)** — combining several quality scores by ranking each into buckets and taking the highest bucket.
- **Quality-aware upsampling** — sampling weight that rises smoothly with quality percentile instead of a hard keep/drop threshold.
- **Unique tokens** — tokens in the kept data counted once; training budget divided by unique tokens gives epochs.
- **PII** — personally identifiable information: emails, phone numbers, IPs, IDs and similar.
- **CBRN filtering** — removing pretraining text that gives uplift for chemical, biological, radiological or nuclear weapons.
- **Data poisoning** — inserting crafted documents into training data to cause a chosen behavior, such as a backdoor.
- **Split-view poisoning** — poisoning a URL-list dataset by taking control of the content a URL serves after the list was made.
- **Generative curation (GC-LLM)** — using an LLM, prompted with a description of useful data, to extract and filter pages, then distilling it into cheap classifiers.
- **Templated / auto-generated content filter** — removes batches of machine-generated or slot-filled pages.
- **Model collapse** — loss of quality and diversity when models are trained on recursively generated data.
