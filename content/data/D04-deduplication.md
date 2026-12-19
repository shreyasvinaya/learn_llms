# D04 · Deduplication

> Common Crawl repeats itself: the same page, template and boilerplate appear millions of times. For a 30-40B model, deduplication decides how many unique tokens you really have, how much compute goes to copies, how much the model memorizes, and whether your benchmark scores are honest.

## Learning goals

- You can explain the three reasons to deduplicate (memorization, wasted compute, evaluation contamination) with measured numbers.
- You can implement exact dedup with hashes and Bloom filters, and size them: collision probability, bits per item, memory for $10^{12}$ items.
- You can derive the MinHash estimator of Jaccard similarity and the LSH banding probability $1-(1-s^r)^b$, and choose $b$ and $r$ for a target threshold.
- You can explain substring dedup with suffix arrays (Lee et al., 2022), its cost, and what it removes.
- You can explain semantic dedup with embeddings (SemDeDup), when it helps, and why semantic duplicates cost large models more than small ones.
- You can explain FineWeb's global-vs-per-dump finding, reconcile it with DeepSeek's and OLMo 3's choices, and plan dedup for a 15-20T token corpus.

## Watch first

- **Core:** [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 14: Data 2](https://www.youtube.com/watch?v=9Cd0THLS1t0) — Percy Liang, Stanford Online, ~79 min. The second half is deduplication: exact hashing, Bloom filter math, MinHash and LSH, with the same notation as this lesson.
- [Lecture 13 — Minhashing | Mining of Massive Datasets | Stanford University](https://www.youtube.com/watch?v=ZjdQD79Psi0) — Stanford MMDS course (Leskovec, Rajaraman, Ullman), uploaded by Artificial Intelligence - All in One, ~25 min. Shingles, Jaccard similarity, and the proof that the probability of equal min-hashes equals the Jaccard similarity.
- [Lecture 14 — Locality Sensitive Hashing | Stanford University](https://www.youtube.com/watch?v=e8dA0tscrCM) — same course and channel, ~19 min. Banding, the S-curve, and how to pick bands and rows.
- [Locality Sensitive Hashing (LSH) for Search with Shingling + MinHashing (Python)](https://www.youtube.com/watch?v=e_SBq3s20M8) — James Briggs, ~27 min. Builds shingling, MinHash and LSH from scratch in Python; good preparation for lab L14.

## Why deduplicate

Intuition: a training corpus is a sample of text the model should learn from. Duplicates distort the sample. A page copied a million times gets a million times more weight than a unique page, though it carries no more information. The model spends compute on it, learns it by heart, and if it is a test question, your evaluation measures recall instead of skill.

### Memorization and privacy

Measured effects:

- **Lee et al. (2022)** found that over 1% of tokens emitted unprompted by a 1.5B model trained on C4 were part of a memorized training sequence. Training on deduplicated data reduced the rate of emitting memorized text by about 10×.
- **Kandpal et al. (2022)**: a sequence present 10 times in the training data is on average generated about 1,000× more often than a sequence present once. The relation is superlinear.
- **[Carlini et al. (2022)](https://arxiv.org/abs/2202.07646)** found memorization grows log-linearly with model size, with the number of times an example is duplicated, and with the length of the prompt used to extract it.

So duplicates are the main driver of verbatim regurgitation, including of personal data and copyrighted text that appears in many copies. Larger models memorize more, so this matters more at 32B than at 1B.

### Wasted compute and worse models

Repeated tokens give less new information per FLOP. Hernandez et al. (2022) showed that skewed repetition is worse than that: repeating 0.1% of the data 100 times, with the other 90% of tokens unique, degraded an 800M-parameter model to the performance of a 400M model.

Do not confuse this with uniform repetition. Muennighoff et al. (2023) showed that repeating a whole dataset for up to about 4 epochs is almost as good as fresh data. The difference: uncontrolled duplicates make a few documents appear hundreds or thousands of times; planned epochs repeat everything a few times. Dedup removes the first so you can choose the second deliberately (D07).

### Evaluation contamination

Benchmarks are on the web, and web data is in your training set. Lee et al. found a 61-word sequence repeated 61,036 times in C4's training set and 61 times in its validation set. Near-duplicates of training examples made up 4.60% of C4's validation set, and 14.35% of RealNews's. Dedup across train and test splits (and against benchmark sets) is the first defence; dedicated decontamination with n-gram matching against benchmarks is covered in D13.

### What counts as a duplicate

Four levels, each with its own tool:

| Level | Example | Tool |
|---|---|---|
| Exact document | the same page at two URLs | hash of normalized text |
| Near-duplicate document | same article with a different header, date or city name | MinHash + LSH |
| Repeated substring | a 200-word license or footer on a million pages | suffix arrays, line/paragraph hashing |
| Semantic duplicate | the same product ad rewritten 50 ways | embeddings + clustering (SemDeDup) |

Real pipelines combine several: OLMo 3 runs exact, then fuzzy (MinHash), then substring dedup.

## Exact deduplication with hashing

### Hashing documents

Exact dedup: normalize each document (Unicode NFKC, lowercase, collapse whitespace; D03), compute a fixed-size hash, keep the first document for each hash. One pass, $O(N)$ time.

Which hash size? Hash collisions merge two different documents. For $n$ items and a $B$-bit hash, the expected number of colliding pairs is the birthday bound

$$E[\text{collisions}] = \binom{n}{2} \frac{1}{2^B} \approx \frac{n^2}{2^{B+1}}.$$

For $n = 10^{10}$ documents and $B = 64$: $10^{20}/2^{65} \approx 2.7$ colliding pairs. Two or three wrongly deleted documents out of ten billion is harmless. For $B = 32$ it would be about $1.2\times10^{10}$ collisions, so 32-bit hashes are not enough. For exact dedup at web scale, 64 bits is the minimum; 128 bits (for example truncated SHA-1 or xxHash128) makes collisions negligible. CCNet used the first 64 bits of SHA-1 of normalized paragraphs.

At scale, the "set of seen hashes" does not fit on one machine. The standard trick is to shard by hash: send each (hash, document id) pair to worker `hash mod W`, so all copies of a document meet on the same worker, which keeps one.

### URL deduplication

The cheapest dedup works on URLs. Common Crawl revisits the same URL in many crawls, so URL duplicates are common:

- **Dolma (2024)**: exact URL dedup removed 53.2% of documents, before any content step.
- **Llama 3 (2024)**: URL dedup across the whole dataset, keeping the most recent version of each URL.
- **RefinedWeb (2023)**: removed URLs revisited across Common Crawl dumps.

Keeping the most recent version is a good default: pages get updated, and recent text matches your knowledge cutoff. Normalize URLs first (lowercase host, remove tracking parameters, trailing slashes, `http` vs `https`), or the same page escapes as several URLs.

### Line and paragraph deduplication

Boilerplate sits inside otherwise unique documents. Line or paragraph dedup removes it:

- **CCNet (2019)**: normalize each paragraph (lowercase, digits to 0, remove punctuation and accents), hash it, and remove paragraphs seen elsewhere in the snapshot. Duplicated paragraphs were 70% of the text.
- **Dolma**: exact paragraph dedup removed 18.7% of paragraphs (after URL dedup).
- **Llama 3**: removed lines that appeared more than 6 times in each bucket of 30M documents. This also removed some frequent high-quality text, but Meta reported strong gains.

Line dedup is cheap and effective, but it edits documents and can leave holes. Run it after document-level dedup, so you do not count copies of the same document as "repeated lines".

### Bloom filters at scale

A Bloom filter is a set with no false negatives and a tunable false-positive rate, in about 10 bits per item instead of 64-128. It is a bit array of $m$ bits and $k$ hash functions. Insert: set the $k$ bits $h_1(x), \dots, h_k(x)$. Query: answer "seen" if all $k$ bits are set.

After inserting $n$ items, the probability that a given bit is still 0 is $(1 - 1/m)^{kn} \approx e^{-kn/m}$. A new item is a false positive if all its $k$ bits are 1:

$$\varepsilon \approx \left(1 - e^{-kn/m}\right)^k .$$

Minimizing over $k$ gives $k^* = \frac{m}{n}\ln 2$, and then $\varepsilon = 2^{-k^*}$, so

$$\frac{m}{n} = \frac{-\ln \varepsilon}{(\ln 2)^2} \approx 1.44 \log_2 \frac{1}{\varepsilon}\ \text{bits per item}.$$

Numbers: $\varepsilon = 0.01$ needs 9.6 bits per item and $k \approx 7$. $\varepsilon = 10^{-12}$ needs 57.5 bits per item and $k \approx 40$. For $n = 10^{12}$ n-grams at $\varepsilon = 10^{-12}$: $5.75\times10^{13}$ bits $= 7.19$ TB $= 6.5$ TiB of RAM. That matches the 6.5 "TB" DCLM reports for 1T tokens. At $\varepsilon = 0.01$ the same filter is 1.2 TB.

A false positive means a new item is wrongly called "seen" and removed. DCLM argued that 0.01 is enough for its BFF ("Big Friendly Filter") tool, because BFF removes a paragraph only when more than a threshold fraction of its n-grams are already in the filter; one false-positive n-gram rarely changes that decision. DCLM-baseline used BFF for combined paragraph- and document-level dedup and found it within 0.2 CORE points of a MinHash + suffix-array pipeline at 7B scale, while scaling much more easily to datasets beyond 10 TB. Note one difference: MinHash compares documents with documents; BFF compares a document with everything seen before it.

## Near-duplicate detection with MinHash

### Shingles and Jaccard similarity

Most web duplicates are not exact. The same flight-booking template appears with "Canada" vs "USA" and "6 a week" vs "7 a week" (a real C4 example from Lee et al.). We need a similarity measure and a way to find similar pairs among billions of documents without comparing all pairs: $10^{10}$ documents have $5\times10^{19}$ pairs.

Represent a document by its set of **shingles**: all contiguous word n-grams (5-grams are standard: Lee et al., FineWeb, DCLM). Similarity of two documents is the **Jaccard similarity** of their shingle sets:

$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}.$$

$J$ is 1 for identical sets and 0 for disjoint ones. One changed word removes up to $n$ shingles from the intersection and adds up to $n$ to the union, so 5-gram Jaccard falls fast with small edits. In the flight example below, three one-word edits in a 46-word text give $J = 0.56$.

### MinHash: the estimator and its proof

Pick a random hash function $h$ that maps shingles to distinct numbers, effectively a random permutation of all shingles. Define $\text{min}_h(A) = \min_{x \in A} h(x)$.

**Claim:** $\Pr[\text{min}_h(A) = \text{min}_h(B)] = J(A, B)$.

**Proof:** consider the element $x^*$ of $A \cup B$ with the smallest hash. Because $h$ is a random permutation, $x^*$ is equally likely to be any element of $A \cup B$. The two minima are equal exactly when $x^* \in A \cap B$ (then it is the minimum of both sets). If $x^*$ is in only one set, that set's minimum is $h(x^*)$ and the other set's minimum is larger. So the probability is $|A \cap B| / |A \cup B| = J$. ∎

Use $k$ independent hash functions. The **MinHash signature** of a document is the vector of $k$ minima. The estimator $\hat{J} = \frac{1}{k}\sum_{i=1}^{k} \mathbb{1}[\text{min}_{h_i}(A) = \text{min}_{h_i}(B)]$ is a mean of $k$ Bernoulli($J$) variables, so it is unbiased with

$$\operatorname{SD}(\hat{J}) = \sqrt{\frac{J(1-J)}{k}} .$$

With FineWeb's $k = 112$ and $J = 0.8$: $\sqrt{0.16/112} = 0.038$. With Lee et al.'s $k = 9{,}000$: $0.0042$. The signature compresses a document of any length to $k$ numbers, and similarity is estimated from signatures alone.

In practice, "random permutations" are hash functions $h_i(x) = (a_i x + b_i) \bmod p$ for a large prime $p$, applied to a base hash of each shingle.

### LSH banding: probability of collision

Signatures make each comparison cheap, but there are still too many pairs. Locality-sensitive hashing (LSH) finds candidate pairs without comparing all pairs.

Split the $k = b \cdot r$ signature values into $b$ **bands** of $r$ rows each. For each band, hash its $r$ values to a bucket. Two documents become a **candidate pair** if they land in the same bucket in at least one band.

Derivation, for two documents with Jaccard $s$:

- One row matches with probability $s$ (MinHash property).
- All $r$ rows of one band match with probability $s^r$ (independent hash functions).
- A band fails to match with probability $1 - s^r$.
- All $b$ bands fail with probability $(1 - s^r)^b$.
- So the pair becomes a candidate with probability

$$P(s) = 1 - (1 - s^r)^b .$$

This is an S-curve: near 0 for small $s$, near 1 for large $s$, steepest near the threshold

$$t \approx \left(\frac{1}{b}\right)^{1/r}.$$

More rows $r$ per band make the curve steeper and push it right (each band is harder to match). More bands $b$ push it left (more chances).

| $s$ | FineWeb: $b=14, r=8$ | $b=20, r=5$ | Lee et al.: $b=450, r=20$ | DCLM: $b=93, r=15$ |
|---|---|---|---|---|
| 0.5 | 0.053 | 0.470 | 0.0004 | 0.003 |
| 0.6 | 0.211 | 0.802 | 0.016 | 0.043 |
| 0.7 | 0.565 | 0.975 | 0.302 | 0.358 |
| 0.75 | 0.772 | 0.996 | 0.761 | 0.714 |
| 0.8 | 0.924 | 1.000 | 0.995 | 0.964 |
| 0.9 | 1.000 | 1.000 | 1.000 | 1.000 |
| threshold $(1/b)^{1/r}$ | 0.719 | 0.549 | 0.737 | 0.739 |

Notation warning: Lee et al. write the formula as $1-(1-s^b)^r$ with $b = 20$ hashes per bucket and $r = 450$ buckets. Same math, swapped letters. Always check which letter is the band size.

### Choosing b and r

Two kinds of error:

- **False negatives**: true duplicates (high $s$) that never become candidates. Area above the S-curve to the right of your threshold. With FineWeb's (14, 8), a pair at $s = 0.8$ is missed with probability $(1 - 0.8^8)^{14} = 0.076$.
- **False positives**: dissimilar pairs that become candidates. Area under the curve to the left of the threshold. They cost compute (you verify them) and, if you skip verification, they delete good documents.

Design rule: pick the target similarity, then choose $b, r$ with $(1/b)^{1/r}$ a bit below it (to limit false negatives), and with $k = br$ as small as your compute allows. Each extra hash function costs one hash per shingle per document. Lee et al. used $k = 9{,}000$ for very high recall; DCLM found that $k = 1{,}395$ ($b = 93, r = 15$) reproduced the same S-curve much more cheaply; FineWeb used only $k = 112$ ($b = 14, r = 8$, targeting about 75% similarity).

### From candidate pairs to clusters

Candidates are not yet duplicates:

1. **Verify** (optional but recommended): compute the true Jaccard of the shingle sets, or an edit similarity. Lee et al. kept a pair if Jaccard > 0.8 and edit similarity $1 - \text{EditDistance}(x_i, x_j)/\max(|x_i|, |x_j|) > 0.8$. OLMo 3 checked pairwise Jaccard inside each cluster: exhaustively for clusters under 500 documents, and with a stricter MinHash pass (200 bands × 31 rows) for larger ones.
2. **Cluster**: treat verified pairs as edges of a graph and find connected components with union-find. This is transitive: if A≈B and B≈C, A, B, C form one cluster even if A and C differ more. Long chains of small edits can join quite different documents; verification limits this.
3. **Keep one per cluster**: FineWeb keeps a random document; OLMo 3 keeps the most recent by crawl date. Record the cluster size as metadata; it is useful later for upsampling (see "Rehydration").

Cluster sizes are extremely skewed. In C4, Lee et al. found most near-duplicate clusters had 2 documents (about 1.86M clusters), but 280 clusters had more than 5,000, and the largest had 250,933 documents.

### A small MinHash in code

```python
import hashlib
import numpy as np

P = (1 << 61) - 1                       # Mersenne prime for the hash family
rng = np.random.default_rng(0)
K = 112                                 # hash functions (FineWeb: 112 = 14 bands x 8 rows)
A = rng.integers(1, P, K, dtype=np.uint64)
B = rng.integers(0, P, K, dtype=np.uint64)

def shingles(text: str, n: int = 5) -> set[str]:
    w = text.lower().split()
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}

def minhash(sh: set[str]) -> np.ndarray:
    x = np.array([int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest()) % P
                  for s in sh], dtype=object)
    h = (np.outer(A.astype(object), x) + B.astype(object)[:, None]) % P   # (K, |shingles|)
    return h.min(axis=1).astype(np.uint64)                                 # one minimum per hash

def band_keys(sig: np.ndarray, b: int = 14, r: int = 8) -> list[int]:
    return [int.from_bytes(hashlib.blake2b(sig[i * r:(i + 1) * r].tobytes(), digest_size=8).digest(), "little")
            for i in range(b)]
```

Use a fixed hash such as BLAKE2b for band keys, not Python's built-in `hash()`: `hash()` of bytes is salted per process (`PYTHONHASHSEED`), so when band keys are grouped across worker processes, two copies of one band can get different keys and the pair is missed.

Worked example. Take the C4 flight-booking excerpt from Lee et al.'s Table 1 ("Affordable and convenient holiday flights take off from your departure country, "Canada". From May 2019 ... roughly 6 a week! ...") and change three words: Canada→USA, May→April, 6→7. Each document has 42 shingles; they share 30, so the union is 54 and the true $J = 30/54 = 0.556$. The 112-hash estimate from the code above is 0.554, well within one standard deviation ($\sqrt{0.556 \cdot 0.444/112} = 0.047$). No band matched, so the pair did not become a candidate, which is the likely outcome: at $s = 0.556$, $P = 1 - (1-0.556^8)^{14} \approx 0.12$. The real C4 pair also differs in airports and destination, and its excerpt has $J = 0.29$. FineWeb's setting does not catch template pages like these; finding them needs a lower threshold or a template-aware method. (Object-dtype arithmetic avoids 64-bit overflow; production code uses 32- or 64-bit hash arithmetic in vectorized or compiled code.)

## Substring deduplication with suffix arrays

### Suffix arrays in one picture

Document-level methods miss repeated content inside unique documents: a 300-word disclaimer on otherwise different pages. Lee et al. (2022) introduced ExactSubstr: find every substring of at least $L$ tokens that occurs more than once in the whole corpus.

Concatenate the corpus into one sequence $S$ (of BPE-token bytes in their case). The **suffix array** $A$ is the list of starting positions of all suffixes of $S$, sorted lexicographically. Example for "banana": suffixes are banana, anana, nana, ana, na, a; sorted: a (6), ana (4), anana (2), banana (1), na (5), nana (3), so $A = (6, 4, 2, 1, 5, 3)$.

Key property: if substring $s$ occurs at positions $i$ and $j$, the suffixes starting at $i$ and $j$ both begin with $s$, so they are adjacent (or close) in sorted order. One linear scan over $A$, comparing each suffix with the next, finds all repeated substrings with a common prefix of length $\ge L$. The scan is embarrassingly parallel.

### Finding repeated spans and the cost

Lee et al. chose $L = 50$ BPE tokens. Construction uses SA-IS, a linear-time algorithm, parallelized by splitting the data and merging the partial arrays. Measured costs:

- Wiki-40B (4 GB of text): 2.3 minutes wall-clock on a 96-core, 768 GB machine.
- C4 (350 GB): under 12 hours wall-clock (about 1,000 CPU-hours) to build; under an hour to dedup once built.
- The suffix array for 350 GB of C4 is 1.5 TB, more than 4× the text, because each position needs a multi-byte pointer.

The dataset itself must fit in memory, so trillion-token corpora are processed in shards (Nemotron-CC ran exact-substring dedup over eighths of its snapshots; OLMo 3 used 57 shards). Sharding misses repeats across shards, a known trade-off, and the result depends on how you cut the shards.

A 2026 alternative separates finding repeats from deciding what to keep. Wang et al. (Aug 2026) split documents at natural boundaries, hash each normalized segment exactly, and count every hash over the whole corpus with a distributed aggregation, so the counts are global and independent of sharding. Only then does a retention rule act: an adaptive copy budget keeps more copies of rare or short repeats and removes more of frequent or long ones, instead of one fixed rule for every repeat (OLMo 3's substring pass, for example, keeps one copy of each repeat, whatever its count or length). On FineWeb-Edu and a web+code corpus it gave the best results among the settings they tested (the abstract reports no scores). It is the line/paragraph-hash family (CCNet, Llama 3) made global and graded, so it matches whole segments only; a repeat that starts mid-sentence still needs a suffix array.

### What it removes

ExactSubstr removed 7.18% of C4's tokens, more than near-duplicate document removal, although it removes no whole documents. Of the C4 documents that NearDup removed, 77% also had a verbatim 50-token match found by ExactSubstr, so the methods overlap but are not identical.

Side effects: cutting spans leaves documents with holes, and a span repeated across one site may also be a legitimate quotation. OLMo 3 (2025) used a fuzzy suffix-array method that marks substrings of 500 or more bytes occurring more than once, keeps at least one occurrence of each, and merges nearby marked intervals so short fragments between repeats also go. It removed 14% of text bytes.

## Semantic deduplication with embeddings

### SemDeDup

Some redundancy has no shared n-grams: 50 rewritten versions of the same product ad, or the same news event in many outlets' words. SemDeDup (Abbas et al., 2023) finds such semantic duplicates:

1. Embed each document with a pretrained model (for text they used the last-layer embedding of the last token from OPT-125M).
2. Cluster all embeddings with k-means ($k = 11{,}000$ clusters for C4).
3. Within each cluster, compute pairwise cosine similarities. Pairs with similarity $\ge 1 - \epsilon$ are semantic duplicates; $\epsilon$ is the dedup threshold.
4. From each group of duplicates keep one item (they keep the one with the lowest cosine similarity to the cluster centroid) and remove the rest.

Why clustering: all-pairs comparison is $O(n^2)$. With $k$ roughly equal clusters it is $O(n^2/k)$. For LAION-440M (clustered into $k = 50{,}000$ clusters) the paper reports about $4.6\times10^{12}$ comparisons instead of $1.9\times10^{17}$, five orders of magnitude fewer.

### When it helps and the risks

- On LAION image-text data, SemDeDup removed 50% of the data with minimal performance loss, halving training time.
- On C4 language models (125M and 1.3B OPT), SemDeDup beat random pruning in perplexity; training multiple epochs on the pruned data reached the full-data baseline with 10-15% less compute.
- D4 (Tirumala et al., 2023) combined SemDeDup with diversification and reported about 20% training-efficiency gains at 6.7B scale and up to 2% better average accuracy over 16 tasks.
- MiniMax-M1 (Jun 2025) applied semantic dedup to the QA data in its continued pretraining "to maintain its diversity and uniqueness".
- Llama 3 used semantic dedup in post-training: it clustered SFT dialogs with RoBERTa embeddings, sorted by quality × difficulty, and kept an example only if its cosine similarity to examples already kept was below a threshold.
- CuraWeb (Meituan, Jun 2026) runs n-gram plus semantic dedup inside a pipeline that optimizes quality, redundancy and diversity together; its 2T-token English corpus beat state-of-the-art baselines by 1.8% on average at 3B scale.

**Duplication depends on model scale.** Kazdan et al. (Feb 2026, "Scale Dependent Data Duplication") argue that what counts as a duplicate depends on the model. As models get more capable, their gradients on semantically equivalent documents (for example a page and its translation) align, so these act like exact copies; small models' gradients track surface wording instead. Embedding all 192M FineWeb-Edu-Dedup documents with EmbeddingGemma-300m, they found that nearest-neighbour similarity follows a power law at moderate corpus sizes but departs sharply at hundreds of billions of tokens: semantic collisions accelerate. In controlled pretraining, sampling with replacement from a finite pool cost small models little and large models much more. Note the scale: those runs used 34M-344M-parameter models, with exact repeats standing in for semantic ones, and the authors say behaviour may differ for large models. So the size of the effect at 32B is not measured, but the direction is a warning: a corpus that is clean under MinHash can still hold semantic repeats that a 32B model feels more than the 1B proxy you ran ablations on.

Risks: embedding similarity also merges documents that share a topic but carry different facts (two articles about the same earthquake with different casualty numbers). The threshold must be chosen with ablations, and the method needs an embedding pass over the corpus, which is much more expensive than MinHash. MinHash plus exact/substring dedup is still the backbone of every 2026 pipeline in this lesson. But plan a semantic pass for a 30-40B run, measure semantic redundancy at the corpus level, and do not carry repetition tolerances from small proxies to the large model unchecked.

## Global vs per-dump deduplication

### The FineWeb finding

The obvious plan is to dedup the whole corpus at once. FineWeb tried it on 96 Common Crawl snapshots with MinHash:

- **Global dedup** across all snapshots removed up to 90% of the base-filtered data in the oldest snapshots and left about 4T tokens. Models trained on it (350B tokens) were barely better than on non-deduplicated data and far below RefinedWeb.
- In the 2013-48 snapshot, global dedup kept about 31B tokens (about 10%) and removed about 460B. A model trained on the **kept** 31B was worse than one trained on the **removed** data. The kept data had more ads, keyword lists and badly formatted text.
- **Per-snapshot dedup** (each snapshot independently) left about 20T tokens and matched RefinedWeb.

Why? Good pages get re-crawled: a popular article appears in many snapshots, so global dedup removes it from all but one. Junk is often unique: random spam pages, keyword lists and auto-generated pages are new every crawl and survive dedup. Global dedup therefore shifts the old snapshots toward unique junk. Per-snapshot dedup removes the large in-crawl clusters (the real problem) and keeps up to about one copy per crawl of popular pages, which implicitly upsamples them, by at most about 100× (the number of crawls).

### DeepSeek's opposite choice and how to reconcile it

DeepSeek LLM (2024) deduplicated aggressively across Common Crawl dumps:

| Dumps used | 1 | 2 | 6 | 12 | 16 | 22 | 41 | 91 |
|---|---|---|---|---|---|---|---|---|
| Dedup rate (%) | 22.2 | 46.7 | 55.7 | 69.9 | 75.7 | 76.3 | 81.6 | 89.8 |

Deduplicating across 91 dumps removed about 4× more documents than within one dump. OLMo 3 also deduplicated globally and aggressively (exact, fuzzy and substring): 38.7B documents became 9.7B, a 75% reduction.

These are not contradictions. Global dedup removes the "duplicates are high quality" signal along with the copies. That is a problem only if nothing else measures quality. DeepSeek followed dedup with filtering and remixing; OLMo 3 followed it with topic and quality classifiers and quality-based upsampling. FineWeb's experiment used only heuristic filters after dedup, so the lost signal showed up directly in the models.

### Rehydration

The 2025 synthesis: dedup globally for a clean base, keep the duplicate counts, then add repetition back where it helps.

- **FineWeb2 (2025)** deduplicated globally per language with FineWeb's MinHash settings, saved each kept document's cluster size, and then upsampled ("rehydrated") documents with weights derived from how the filtering removal rate varied with cluster size. Even languages that gained little from dedup gained from rehydration.
- **OLMo 3 (2025)** motivated its design with three observations: dedup makes training more token-efficient; duplicate count is a weak signal of quality; repeating a document more than a few times has rapidly diminishing returns. It dedups aggressively, then reintroduces repetition only for high-quality documents.

For your 32B model: dedup globally, store cluster sizes, and decide repetition with quality signals and data-mixing experiments (D07), not by accident.

## Dedup at trillion-token scale

### Cost model and a worked example

Suppose one slice of your heuristic-filtered web pool has 5 billion documents of about 1,000 tokens each (5T tokens; a full 15-20T token corpus is a few such slices, and costs scale linearly), and you run FineWeb-style MinHash with $k = 112$ ($b = 14$, $r = 8$).

- **Signatures**: $5\times10^9 \times 112$ values. At 8 bytes each: $5\times10^9 \times 112 \times 8 = 4.48$ TB. At 4 bytes: 2.24 TB. They are written to disk, not held in RAM.
- **Band keys**: 14 keys of 8 bytes per document: $5\times10^9 \times 14 \times 8 = 0.56$ TB, plus document ids.
- **Shuffle**: for each band, sort or group (band key, doc id) so equal keys land on one worker. This is a distributed sort of $7\times10^{10}$ records; it dominates wall-clock time on clusters.
- **Hashing**: a document of about 1,000 tokens (roughly 750 words) has about 750 word shingles; round up to 1,000 for a bound and hash each 112 times: at most about $5\times10^{9} \times 1{,}000 \times 112 \approx 5.6\times10^{14}$ cheap integer operations. Embarrassingly parallel over CPUs or GPUs.
- **Exact dedup** as the first step makes all of this cheaper: OLMo 3's exact pass removed 67% of its pool before MinHash.

Rough rule (an estimate from the numbers above, not a figure a lab reports): MinHash dedup of a multi-trillion-token corpus is thousands to tens of thousands of CPU-hours plus a large shuffle. That is small compared with the GPU cost of training on the duplicates you would otherwise keep.

### Pipeline order and tools

A good order for a 2026 pipeline:

1. URL dedup (keep most recent), before extraction where possible.
2. Exact document dedup on normalized text hashes.
3. MinHash + LSH near-dup dedup, with verification and cluster sizes saved as metadata.
4. Substring or line/paragraph dedup for boilerplate inside documents.
5. Quality filtering and classifiers (D05), then rehydration/upsampling and mixing (D07).
6. Decontamination against benchmarks (D13).

Tools that run this at trillion-token scale:

- **datatrove** (Hugging Face): FineWeb's MinHash in four stages: signatures, bucketing per band, clustering, filtering.
- **NeMo Curator** (NVIDIA): GPU-accelerated exact, fuzzy and semantic dedup, used for Nemotron-CC's global fuzzy dedup. Since v1.2 (May 2026) its text semantic-dedup workflow embeds with EmbeddingGemma-300m served by vLLM by default.
- **BFF** (Ai2): Bloom-filter paragraph and document dedup, used by Dolma and, in modified form, DCLM.
- **Duplodocus** (Ai2, 2025): Rust toolkit for distributed exact and MinHash dedup at trillion-token scale, built for OLMo 3.
- **deduplicate-text-datasets** (Google Research): Lee et al.'s suffix-array ExactSubstr code, also used by Nemotron-CC.

Infrastructure details (sharding, object storage, shuffles) are covered in D14.

### Worked example: the OLMo 3 funnel

OLMo 3 (Ai2, Nov 2025) is the best documented 2025 run of this pipeline on a corpus the size you need. It starts from 38.7B heuristic-filtered web documents (D03):

| Stage | Removes | Documents left |
|---|---|---|
| Exact, global, on text hashes | 67% of documents | 12.8B |
| MinHash in 32 shards, Jaccard check inside each cluster, keep the most recent | 23% of what is left | 9.8B |
| Fuzzy suffix-array substring dedup in 57 shards (spans ≥ 500 bytes, one copy kept) | 14% of text bytes, few whole documents | 9.7B (36.5T bytes) |

These are the main-text figures; the paper's appendix gives slightly different ones for the same stages (66%, 12.7B documents, 24%, 56 shards), so treat them as approximate.

Two lessons from the arithmetic. First, the removal rates multiply, they do not add: $0.33 \times 0.77 = 0.254$, so 25% of documents survive (38.7B × 0.254 ≈ 9.8B), not $1 - 0.67 - 0.23 = 10\%$. Second, the cheap exact pass does most of the work, so the costly MinHash shuffle runs on a third of the data. The result was 8.14T tokens of unique web text, of which the final 5.93T-token pretraining mix used 4.51T after quality selection and upsampling.

The number to plan with is **unique tokens after fuzzy dedup**, not raw crawl tokens. That is the size that limits how many epochs you will need (D07), and it is how labs now report corpus growth (GLM-5: "a 28% increase in fuzzily deduplicated unique tokens" of code). Reflection's Beam report (Nov 2026) gives both sides for a 23.8T-token run: 13.73T unique tokens, 1.73 epochs on average. Recount after every pipeline change: The Stack v3.1 changelog (2026) removed exact-duplicate files that a partitioning bug had let through, which cut the train set from 4.9T to 3.6T tokens. The buggy count was 36% too high.

## How frontier labs do it

- **FineWeb (2024).** MinHash on word 5-grams, 112 hashes as 14 bands × 8, targeting about 75% similarity; transitive clusters, random document kept; per-snapshot dedup over 96 snapshots (about 20T tokens before the last filters, about 15T final). Global dedup was tested and rejected; FineWeb2 later replaced per-snapshot dedup with global dedup plus rehydration.
- **FineWeb2 (2025).** Same MinHash settings, but global per language, with cluster sizes saved for rehydration; dedup run before filtering so filter ablations are not confounded.
- **DCLM (2024).** BFF paragraph + document dedup for DCLM-baseline; MinHash with 1,395 permutations (93 bands × 15) for ablations; both within 0.2 CORE points at 7B-2x.
- **Llama 3 (2024).** URL dedup keeping the most recent version, global MinHash document dedup, and line-level dedup (lines appearing more than 6 times per 30M-document bucket); per-language document and line dedup for multilingual data; semantic dedup for SFT data.
- **[DeepSeek LLM](https://arxiv.org/abs/2401.02954) (2024).** Dedup across 91 Common Crawl dumps, removing 89.8% of documents vs 22.2% for one dump. DeepSeek-V3 (2024) says only that its data pipeline was refined to minimize redundancy while keeping corpus diversity, with no numbers. The [Qwen3](https://arxiv.org/abs/2505.09388) (May 2025) and [DeepSeek-V4](https://arxiv.org/abs/2606.19348) (Apr 2026) reports give no dedup method or numbers either; for a recipe you can copy, use OLMo 3 and FineWeb2.
- **Nemotron-CC (2024).** Global fuzzy dedup with NeMo Curator plus exact substring dedup over eighths of snapshots; 6.3T tokens total (4.4T globally deduplicated real tokens plus 1.9T synthetic).
- **[Dolma](https://arxiv.org/abs/2402.00159) (2024).** URL dedup (53.2% of documents), exact document dedup (14.9% of the rest), exact paragraph dedup (18.7% of paragraphs), all with a Bloom filter.
- **OLMo 3 (2025).** Exact global dedup (38.7B → 12.8B documents), MinHash in 32 shards (5-grams of p50k tokens, 26 bands × 11 rows, targeting Jaccard 0.80) with pairwise Jaccard checks inside clusters, keeping the most recent document (→ 9.8B), then fuzzy suffix-array substring dedup of spans ≥ 500 bytes in 57 shards (14% of bytes, → 9.7B documents, 36.5T bytes). Repetition is reintroduced only for high-quality data.
- **[FinePDFs](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) (Hugging Face, 2025).** Exact dedup first, then MinHash across all 105 snapshots, per language, as in FineWeb2, but with more hash functions because PDF documents are longer. For English, a spam classifier runs before MinHash, because SEO keyword pages could otherwise join clusters with valid documents.
- **[GLM-5](https://arxiv.org/abs/2602.15763) (Feb 2026).** Reports its code corpus growth as "a 28% increase in fuzzily deduplicated unique tokens". Unique tokens after fuzzy dedup, not raw tokens, is the size measure to report and to plan with.
- **[The Stack v3](https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train) (Hugging Face, 2026; dataset created Jul 2026).** A fresh GitHub crawl (cutoff Aug 2025), the successor to The Stack v2. Near-dedup: MinHash with 256 permutations on 5-grams (5-token minimum), LSH, candidate pairs with estimated Jaccard ≥ 0.7, connected components, then a Jaccard check that removes false positives. Unlike v2, it runs across all languages at once. One file per cluster is kept, chosen by stars, then forks, then permissive license, then earliest repository creation: a quality rank, not a random pick. Train subset: about 3.6T tokens in 713 languages, after the v3.1 fix of the exact-duplicate leak described above.
- **[Beam](https://arxiv.org/abs/2611.26358) (Reflection, Nov 2026).** Exact dedup with an MD5 hash of parsed text took 245B raw HTML pages to 97B documents (60% removed). Each domain partition was then fuzzy-deduplicated against itself: a MinHash/LSH prefilter proposes pairs, a normalized token-level edit distance confirms them, and the lower-ranked document (by source priority and quality) is removed. The final mix trained 23.8T tokens on 13.73T unique tokens (1.73 epochs on average).
- **[CuraWeb](https://arxiv.org/abs/2607.22662) (Meituan, Jun 2026).** Treats redundancy as one of three objectives with quality and diversity: n-gram plus semantic dedup, then a multi-objective sampler. Its argument: single-classifier filters such as FineWeb-Edu and DCLM narrow diversity, so dedup and filtering should be tuned together (D05).

## Common mistakes and misconceptions

- "Dedup is just a hash set" → Exact hashing catches only identical text. Most web duplication is near-duplicate templates and repeated boilerplate inside unique pages; you need MinHash and substring or line dedup too.
- "More dedup is always better" → FineWeb's global dedup of old snapshots kept mostly unique junk and trained worse models. Dedup removes the duplicate-count quality signal; replace it with classifiers and deliberate upsampling.
- "Repetition is always harmful" → Uniform repetition of up to about 4 epochs is nearly as good as fresh data (Muennighoff et al., 2023). The harm comes from skewed, uncontrolled repetition: 0.1% of data repeated 100 times halved effective model size in Hernandez et al. (2022).
- "MinHash computes Jaccard" → MinHash estimates it with standard deviation $\sqrt{J(1-J)/k}$, and LSH then finds candidates probabilistically. Pairs above the threshold are missed with probability $(1-s^r)^b$; check the S-curve, not just the threshold.
- "Swapping b and r doesn't matter" → $(b, r) = (20, 5)$ has threshold 0.55; $(5, 20)$ has 0.92. Papers use different letters for bands and rows; read the formula.
- "64-bit or even 32-bit hashes are fine for exact dedup" → At $10^{10}$ documents, 32-bit hashes give about $10^{10}$ false collisions; 64-bit gives about 3. Use 64 bits at least, 128 to be safe.
- "Semantic dedup is a stronger MinHash, use it everywhere" → It also merges different documents on the same topic, and it needs an embedding pass over the corpus. Use it selectively with ablations, but do not ignore semantic repeats either: evidence so far (Kazdan et al., 2026, models up to 344M) says they hurt larger models more than the small proxies you ablate on.
- "Dedup also takes care of benchmark contamination" → Train-train dedup does not remove benchmark text that appears once. Run explicit decontamination against your eval sets (D13).

## Lab

Lab L14 builds a complete near-duplicate detector in `labs/l14_minhash/`: word shingles and Jaccard similarity, vectorized MinHash signatures with the universal hash family $(ax + b) \bmod (2^{31}-1)$, the Jaccard estimator, the LSH collision probability $1-(1-s^r)^b$ and threshold $(1/b)^{1/r}$, band bucketing to find candidate pairs, exact Jaccard verification, union-find clustering, and `dedup` that keeps one document per cluster. The tests also check the theory: the estimator is unbiased with standard deviation $\sqrt{J(1-J)/k}$. Read `labs/l14_minhash/README.md` first.

```bash
uv run pytest tests/labs/test_l14_minhash.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l14_minhash.py   # your attempt
```

Stretch: plot the S-curves for (14, 8), (20, 5) and (93, 15), and measure how many true duplicates (verified Jaccard ≥ 0.8) each setting misses on a sample of real web pages.

## Read more

- [Deduplicating Training Data Makes Language Models Better (Lee et al., 2022)](https://arxiv.org/abs/2107.06499) — NearDup and ExactSubstr, the C4 duplication numbers, memorization and contamination effects.
- [The FineWeb Datasets (Penedo et al., 2024)](https://arxiv.org/abs/2406.17557) — Section 3.4: MinHash settings and the global vs per-snapshot experiments.
- [FineWeb2 (Penedo et al., 2025)](https://arxiv.org/abs/2506.20920) — global per-language dedup and rehydration by cluster size.
- [Olmo 3 (Ai2, 2025)](https://arxiv.org/abs/2512.13961) — Section 3.4.1: exact, fuzzy and substring dedup at 38.7B documents, and quality-based upsampling.
- [DCLM (Li et al., 2024)](https://arxiv.org/abs/2406.11794) — Appendix on BFF vs MinHash vs suffix arrays, Bloom filter sizing.
- [Deduplicating Training Data Mitigates Privacy Risks in Language Models (Kandpal et al., 2022)](https://arxiv.org/abs/2202.06539) — how duplication count drives regeneration of training sequences.
- [Scaling Laws and Interpretability of Learning from Repeated Data (Hernandez et al., 2022)](https://arxiv.org/abs/2205.10487) — why skewed repetition hurts much more than its share of tokens.
- [SemDeDup (Abbas et al., 2023)](https://arxiv.org/abs/2303.09540) — semantic dedup with embeddings and k-means.
- [Scale Dependent Data Duplication (Kazdan et al., 2026)](https://arxiv.org/abs/2603.06603) — why semantic duplicates act like exact copies for large models, and why small-model repetition tolerances do not transfer.
- [Scalable Frequency- and Length-Aware Subdocument Deduplication (Wang et al., 2026)](https://arxiv.org/abs/2608.03089) — global segment counts with an adaptive copy budget instead of per-shard suffix arrays.
- [The Stack v3 dataset card (Hugging Face, 2026)](https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train) — a complete, current code dedup recipe, including the v3.1 duplicate-leak fix.
- [Mining of Massive Datasets, Chapter 3](http://www.mmds.org/) — the textbook treatment of shingling, MinHash and LSH banding.

## Key terms

- **Exact dedup** — removing documents whose normalized text has the same hash.
- **URL dedup** — keeping one version (usually the most recent) per normalized URL.
- **Birthday bound** — expected hash collisions among $n$ items with $B$-bit hashes, about $n^2/2^{B+1}$.
- **Bloom filter** — bit-array set with no false negatives and false-positive rate $\varepsilon$, using about $1.44\log_2(1/\varepsilon)$ bits per item.
- **Shingle** — a contiguous word n-gram used to represent a document as a set.
- **Jaccard similarity** — size of intersection over size of union of two sets.
- **MinHash** — signature of minimum hash values under $k$ random hash functions; the fraction of equal entries estimates Jaccard similarity.
- **LSH banding** — splitting a signature into $b$ bands of $r$ rows; a pair is a candidate if any band matches, with probability $1-(1-s^r)^b$.
- **S-curve threshold** — similarity $(1/b)^{1/r}$ near which the candidate probability rises steeply.
- **Union-find** — data structure that merges candidate pairs into connected components (duplicate clusters).
- **Suffix array** — sorted list of all suffix start positions of a sequence; repeated substrings appear as neighbours.
- **ExactSubstr** — removing every substring of at least 50 tokens that occurs more than once (Lee et al., 2022).
- **SemDeDup** — removing near-identical items in embedding space after k-means clustering.
- **Per-snapshot dedup** — deduplicating each Common Crawl crawl separately, as in FineWeb.
- **Rehydration** — upsampling deduplicated documents based on their original duplicate-cluster size and quality.
