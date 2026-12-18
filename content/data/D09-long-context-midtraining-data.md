# D09 · Long-Context and Mid-Training Data

> The last 1-10% of your 30-40B model's training tokens decide much of what it can do: whether it really uses 128K tokens of context, whether it can do math and code well, and whether it is a good starting point for SFT and RL. This lesson is about which data goes into that phase and how to check that it worked.

## Learning goals

- You can name the sources of naturally long documents (books, code repositories, scientific papers, long web pages), say how much of each exists, and explain the domain skew they bring.
- You can choose between per-source length upsampling and synthetic long-context tasks, and estimate the token budget and FLOPs of a long-context stage for a 32B model.
- You can explain concatenate-and-chunk packing, best-fit packing and document masking, derive the share of attention pairs that cross documents, and write the block-causal mask.
- You can design a mid-training mix (high-quality web, math, code, instruction-like and reasoning data) and test a new source with a microanneal.
- You can evaluate long-context ability with NIAH, RULER and HELMET, and explain why perplexity and vanilla NIAH mislead.
- You can describe the published mid-training and long-context recipes of Llama 3, OLMo 2, OLMo 3, SmolLM3, Qwen3 and ProLong with their real numbers.

## Watch first

- [Stanford CS336 Language Modeling from Scratch | Spring 2026 | Lecture 15: Mid/Post-Training](https://www.youtube.com/watch?v=2oH6PWPrYFo) — Stanford Online (Percy Liang, Tatsunori Hashimoto), ~80 min. The course lecture on what changes between pretraining, mid-training and post-training. Watch for how the data mix shifts toward high-quality and task-shaped data as training ends.
- [How We Built a Leading Reasoning Model (Olmo 3)](https://www.youtube.com/watch?v=uaZ3yRdYg8A) — Nathan Lambert (Interconnects AI), ~62 min. The chapters "Midtraining Data" (9:25) and "Long-context Necessity" (11:08) explain why Ai2 added thinking traces and instruction data before post-training, and why a reasoning model needs long context.
- [How to train a Million Context LLM — with Mark Huang of Gradient.ai](https://www.youtube.com/watch?v=NjTlzhvhdqA) — Latent Space podcast, ~72 min. A practitioner's account of extending Llama 3 to 1M tokens. Watch "How to refine datasets for context extension" (28:01) and "Multi-stage training data" (33:34).
- [Needle In A Haystack (GPT-4 128K)](https://www.youtube.com/watch?v=KwRRuiCCdmc) — Greg Kamradt, ~8 min. The original needle-in-a-haystack test, explained by its author. Watch it so you know exactly what this test measures, and later in this lesson why it is not enough.

## What mid-training is and why it is a data problem

Pretraining (M12) runs for trillions of tokens on a broad mix at a short context, usually 4K-8K tokens. Before post-training starts, almost every 2024-2026 model has one or more extra phases:

1. A **mid-training** (also called **annealing** or **decay**) phase: the learning rate decays to zero while the data mix moves to the highest-quality sources, plus math, code, instruction-like and reasoning data.
2. A **long-context extension** phase: the sequence length grows (for example 4K → 32K → 128K), the RoPE base is raised (M08), and the data must now contain documents long enough to use that length.

The optimizer mechanics (learning-rate schedules, RoPE scaling, how many steps) belong to M14 and M08. This lesson is about the **data**. The reason it gets its own lesson: mid-training tokens have a much larger effect per token than pretraining tokens. When the learning rate anneals, the model settles into a minimum shaped by what it sees last. Llama 3 measured this directly: annealing a half-trained 8B model on 40B tokens with 30% of a new dataset improved GSM8K by 24.0% and MATH by 6.4% ([Llama 3, 2024](https://arxiv.org/abs/2407.21783)). That is why labs use the anneal both to boost the final model and, at small scale, as a cheap test of data quality.

Mid-training is also small. OLMo 2 7B saw about 4T pretraining tokens and then 50B mid-training tokens, which is $50 / 4000 = 1.25\%$. SmolLM3 used about 100B tokens for long-context extension after 11.2T tokens of pretraining, which is $0.9\%$. For a 32B model pretrained on 15T tokens, a 100-300B mid-training budget is a reasonable plan.

## Where long documents come from

### The length distribution of the web

Most text is short. The typical web page after extraction (D03) is hundreds to a few thousand tokens. A model trained on 4K-token sequences of such pages learns that information more than a few thousand tokens back is never useful. It cannot learn a 100K-token dependency if no training example contains one.

So the first data question is: **which documents are naturally long, and how many tokens do they hold?** A useful number from OLMo 3: Ai2 converted scientific PDFs with olmOCR and found over 22.3M documents longer than 8K tokens (640B tokens in total) and 4.5M documents longer than 32K tokens (380B tokens) ([OLMo 3, 2025](https://arxiv.org/abs/2512.13961)). The average document above 32K is therefore

$$
\frac{380 \times 10^{9}}{4.5 \times 10^{6}} \approx 84{,}000 \text{ tokens}.
$$

This is one of the largest open pools of long text, and it is a few hundred billion tokens. Compare that with the 10-36T tokens in a modern pretraining mix: long text is a scarce resource, like high-quality math.

### Books, code repositories, papers and other long sources

| Source | Why it is long | What it teaches | Main problems |
|---|---|---|---|
| Books (fiction and non-fiction) | 50K-200K tokens per book | Narrative tracking, coreference over long spans, global structure | Licensing (D02); old public-domain books have old-fashioned language; fiction dominates |
| Code repositories | Concatenate all files of a repo, ordered by dependency | Cross-file references: a function defined in one file and used in another | Must order files sensibly; repo-level dedup; license filtering |
| Scientific papers and PDFs (arXiv, peS2o, olmOCR) | 8K-50K tokens per paper, longer for theses | Long technical argument, references back to equations and sections | PDF extraction errors; LaTeX noise; domain is narrow |
| Long web pages, legal and government text, transcripts | Sometimes 10K+ tokens | Diverse styles | Rare; often boilerplate |
| Concatenated related documents | Built, not found | Retrieval across documents | Needs retrieval to group them; see "In-Context Pretraining" below |

For code, the standard trick is to build one long document per repository: put each file in with its path as a header, and order files so that a file comes after the files it imports. Llama 3's post-training used the same structure in reverse: it removed a key file from a repo and asked the model to identify the files that depend on it and write the missing code (see "Synthetic long-context tasks").

### Domain skew: why "long" is not a neutral filter

If you select documents by length, you also select by domain. In SlimPajama, the corpus used by [Fu et al. (2024)](https://arxiv.org/abs/2402.10171), books are only 4.5% of tokens and GitHub is 4.5%, but these sources hold most of the documents longer than 32K. A filter "keep documents of 64K+ tokens" therefore returns mostly fiction and code.

Fu et al. showed this skew hurts: naive upsampling of a domain with long documents (books, or arXiv, or GitHub) improved long-context retrieval but degraded loss on other domains. For example, upsampling books can hurt code. The fix is to keep the domain mix fixed and change only the length distribution inside each domain. The next section makes this precise.

## Upsampling long documents vs synthetic long-context tasks

There are two ways to get long-context training signal: **reweight natural long documents** or **build synthetic long-context tasks**. Most 2025 recipes use both: mostly natural data in the extension stage, plus synthetic tasks in mid-training or SFT.

### Per-source length upsampling

Let $p(d)$ be the share of tokens from domain $d$ in your mix, and let $p(\ell \mid d)$ be the length distribution of documents inside domain $d$. A long-context mix should change $p(\ell \mid d)$ and keep $p(d)$:

$$
p_{\text{new}}(d, \ell) = p(d) \cdot \frac{p(\ell \mid d)\, w(\ell)}{\sum_{\ell'} p(\ell' \mid d)\, w(\ell')},
$$

where $w(\ell)$ is an upsampling weight that is larger for long documents (for example $w = 1$ below 4K tokens and $w = 3$ above). Fu et al. call this **per-source length upsampling**. In their SlimPajama experiments it raised the share of tokens in sequences longer than 4K from about 30% to about 70% within each domain, while each domain kept its original share. The alternatives they compared, **global upsampling** (upsample all long documents regardless of domain) and **domain upsampling** (upsample books or arXiv), both changed the domain mix and did worse.

```python
import random

def per_source_length_upsample(docs_by_domain: dict[str, list[list[int]]],
                               domain_share: dict[str, float],
                               n_tokens: int, long_len: int = 4096, w_long: float = 3.0,
                               seed: int = 0) -> list[list[int]]:
    """Sample docs so each domain keeps its token share but long docs are w_long x likelier."""
    rng = random.Random(seed)
    out = []
    for dom, docs in docs_by_domain.items():
        weights = [len(d) * (w_long if len(d) >= long_len else 1.0) for d in docs]  # token-weighted
        budget = domain_share[dom] * n_tokens
        while budget > 0:
            d = rng.choices(docs, weights=weights)[0]
            out.append(d)
            budget -= len(d)
    rng.shuffle(out)
    return out
```

### How many tokens does context extension need?

Less than you might think. Fu et al. continued pretraining LLaMA-2 7B at 80K tokens with per-source upsampled data and found about 500M tokens unlocked most of the needle-retrieval accuracy at 128K, with saturation around 5B tokens. Their hypothesis: the ability to use information at any position is mostly learned in pretraining at short length, and extension mainly adapts it to longer positions.

That number is for retrieval. Real long-context *use* (reasoning over a long document, many-shot learning, summarization) needs more. Published budgets:

- ProLong-8B: 40B tokens (20B at 64K, 20B at 512K) ([Gao et al., 2024](https://arxiv.org/abs/2410.02660)).
- SmolLM3 (3B): about 100B tokens (50B at 32K, 50B at 64K).
- OLMo 3: 50B tokens for 7B, 100B for 32B, up to 65K context.
- Llama 3 405B: about 800B tokens in six stages from 8K to 128K.
- Qwen3: "hundreds of billions" of tokens at 32,768 context ([Qwen3, 2025](https://arxiv.org/abs/2505.09388)).

The ProLong authors note their model beat Llama-3.1-8B-Instruct on most long-context tasks with about 5% of Llama 3.1's long-context training tokens. Data quality and mix matter more than raw volume here.

### Synthetic long-context tasks

Natural long documents give a weak signal: most tokens in a book can be predicted from the last few pages. The few tokens that need 50K tokens of context are rare, so the gradient toward long-range use is small. Synthetic tasks make long-range dependencies dense and explicit.

- **Information-intensive QA (IN2).** [An et al. (2024)](https://arxiv.org/abs/2404.16811) built a dataset where the answer needs a fine-grained detail from a ~128-token segment placed anywhere in a 4K-32K context, or needs to combine two or more such segments. Training Mistral-7B on it (FILM-7B) reduced the "lost in the middle" effect, where models ignore information in the middle of the context.
- **Chunk QA and hierarchical summarization.** Llama 3's post-training split long documents into 8K chunks, generated QA pairs from random chunks with an earlier Llama 3, and trained on the whole document as context. It also summarized each chunk, then summarized the summaries, and asked questions that need the global picture.
- **Repository-level code tasks.** Llama 3 found Python files imported by at least five other files, removed one, and asked the model to name its dependents and regenerate it.
- **Aggregation tasks.** OLMo 3's Longmino mix added synthetic aggregation tasks: CWE (common word extraction: list the most frequent words in a long list) and REX (rewriting expressions, with 12 formats). These train counting and aggregation over the whole context, which retrieval does not.

Llama 3 bucketed its synthetic long-context SFT samples at 16K, 32K, 64K and 128K and found that mixing in only about 0.1% of such data, by example count, was enough to keep long-context skill through SFT without hurting short tasks. The lesson: synthetic long-context data is high-leverage, and a little goes a long way.

Two warnings. First, synthetic tasks generated from a template are easy to overfit. A model that has seen 1M passkey examples aces the passkey test and learns nothing else. Keep task formats diverse and evaluate on held-out task types. Second, the generator usually works on chunks shorter than the target context, so synthetic questions tend to be local. Build questions that need two or more far-apart chunks.

### Worked example: a long-context stage for a 32B model

Take a dense 32B model with the shape of Qwen3-32B: $L = 64$ layers, $n_h = 64$ query heads, head size $d_h = 128$, so $n_h d_h = 8192$, and $N = 32.8 \times 10^9$ parameters. Plan 100B tokens at sequence length $s = 32{,}768$.

**Weight FLOPs.** Training costs about $6N$ FLOPs per token for the matrix multiplies (M12):

$$
6N = 6 \times 32.8 \times 10^9 = 1.97 \times 10^{11} \text{ FLOPs/token}.
$$

**Attention FLOPs.** For one token at position $t$, one layer computes $QK^\top$ and $PV$ against $t$ keys: $2 \cdot 2 \cdot t \cdot n_h d_h$ FLOPs (two matmuls, 2 FLOPs per multiply-add). With a full causal mask, the average $t$ is $s/2$. Forward plus backward is about 3 times the forward cost:

$$
\text{attn FLOPs/token} \approx 3 \cdot 4 \cdot \frac{s}{2} \cdot n_h d_h \cdot L = 6\, s\, n_h d_h L .
$$

At $s = 32{,}768$: $6 \times 32768 \times 8192 \times 64 = 1.03 \times 10^{11}$ FLOPs/token, which is **52%** of the weight FLOPs. At 4K it is only 6.5%; at 128K it is 2.1 times the weight FLOPs.

**Total.** $100 \times 10^9 \times (1.97 + 1.03) \times 10^{11} \approx 3.0 \times 10^{22}$ FLOPs. On H100s at 989 TFLOP/s dense BF16 and 40% MFU (model FLOPs utilization), that is $3.0 \times 10^{22} / (0.4 \times 989 \times 10^{12}) / 3600 \approx 21{,}000$ GPU-hours. Pretraining the same model on 15T tokens at 4K costs about $6 \times 32 \times 10^9 \times 15 \times 10^{12} = 2.9 \times 10^{24}$ FLOPs, so the extension is about 1% of pretraining compute.

**Data.** For 100B tokens with 60% long data (ProLong's ratio, see below), you need 60B tokens from documents of 32K+ tokens. With the olmOCR pool (380B tokens above 32K), plus code repositories and books, that is less than one epoch of each source. You do not have to repeat long documents many times, but you also do not have much room. This is why a 32B long-context stage beyond 100-200B tokens usually adds synthetic tasks rather than more natural long text.

## Sequence packing, document masking and cross-document attention

### Concatenate-and-chunk vs best-fit packing

Training uses fixed-length rows (for example 8,192 tokens). Documents have random lengths. Three ways to fill rows:

1. **Padding**: one document per row, pad the rest. Wastes compute when documents are short; nobody pretrains this way.
2. **Concatenate-and-chunk**: join all documents with an end-of-document token and cut every $s$ tokens. No padding, but documents are cut at row boundaries. A document that starts near the end of a row loses its beginning in the next row, so the model is trained to predict text without its context.
3. **Best-fit packing**: [Ding et al. (2024)](https://arxiv.org/abs/2404.10830) split only documents longer than $s$, then pack the pieces into rows with a best-fit-decreasing bin-packing heuristic (sort by length, put each piece into the row with the least room that still fits it). Padding stays near zero and almost no document is truncated. They report relative gains of +4.7% on reading comprehension, +16.8% on context following and +9.2% on program synthesis, and up to 58.3% less closed-domain hallucination.

Truncation matters more for long-context training. If your target is 64K and you cut a 90K-token book into 64K + 26K, the second piece starts with no context. With best-fit you still cut the book (it is longer than the row), but you never cut short documents that would have fit.

### Document masking and the math of cross-document attention

With a plain causal mask on a packed row, token $i$ attends to every earlier token in the row, including tokens of unrelated documents. This is **cross-document attention**. **Document masking** (also called intra-document masking) adds a second condition: token $i$ may attend to token $j$ only if $j \le i$ and both are in the same document. The mask is block-diagonal with causal blocks:

$$
M_{ij} =
\begin{cases}
0 & \text{if } j \le i \text{ and } \operatorname{doc}(i) = \operatorname{doc}(j),\\
-\infty & \text{otherwise.}
\end{cases}
$$

How much attention crosses documents without the mask? Suppose a row of $s$ tokens holds $k$ documents of equal length $\ell = s/k$. A causal mask allows $s(s+1)/2$ query-key pairs. Document masking allows $k \cdot \ell(\ell+1)/2$. The share of pairs that cross documents is

$$
1 - \frac{k\,\ell(\ell+1)}{s(s+1)} \approx 1 - \frac{1}{k}.
$$

For a 32,768-token row of 1,024-token web documents, $k = 32$ and **96.9%** of the attention pairs connect unrelated documents. Without document masking, the model spends most of its attention capacity learning to ignore noise.

Three consequences:

1. **Quality.** [Zhao et al. (2024)](https://arxiv.org/abs/2402.13991) found that intra-document causal masking significantly improves pretraining, because unrelated earlier documents distract the model. ProLong found that disabling cross-document attention helped both short- and long-context results. Llama 3 used document masking throughout and reported its effect was "limited" in standard pretraining but "important" in continued pretraining on very long sequences.
2. **Compute.** With a variable-length attention kernel (FlashAttention's `varlen` functions with cumulative sequence lengths, or PyTorch FlexAttention with a block mask), the masked-out blocks are skipped. A 32K row of 1K documents then costs about as much attention compute as 32 separate 1K rows. That is a 32-fold saving on attention FLOPs for short documents.
3. **Long-context signal.** Here is the subtle part. With document masking, a 32K row full of 1K documents teaches **nothing** about long-range attention: no query ever sees a key more than 1K tokens back. Long-context capability then comes only from documents that are actually long. Document masking makes the data question in the previous sections unavoidable: without long documents, a long training context is wasted.

Some teams argue for the opposite: make cross-document attention useful by packing **related** documents together. In-Context Pretraining ([Shi et al., 2023](https://arxiv.org/abs/2310.10638)) orders documents by retrieval similarity, and Zhao et al.'s BM25Chunk does the same. These turn packing into a source of synthetic long context. It costs a retrieval pass over the corpus and is less common in published 2025 recipes than plain document masking.

### Implementing it: position ids and varlen attention

You need three things per packed row: the document id of each token, position ids that restart at 0 for each document, and the cumulative document lengths (`cu_seqlens`) that varlen kernels take.

```python
import torch
import torch.nn.functional as F


def packed_doc_mask(lengths: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Block-causal mask, restarting position ids and cu_seqlens for one packed row."""
    n = torch.tensor(lengths)
    doc_ids = torch.repeat_interleave(torch.arange(len(lengths)), n)    # [0,0,0,0,0,1,1,1,2,...]
    pos_ids = torch.cat([torch.arange(k) for k in lengths])             # restart at 0 per doc
    causal = torch.ones(n.sum(), n.sum(), dtype=torch.bool).tril()      # key j <= query i
    same_doc = doc_ids[:, None] == doc_ids[None, :]
    cu_seqlens = torch.cat([torch.zeros(1, dtype=torch.long), n.cumsum(0)]).int()  # [0,5,8,16]
    return causal & same_doc, pos_ids, cu_seqlens


lengths = [5, 3, 8]
mask, pos_ids, cu = packed_doc_mask(lengths)
q, k, v = torch.randn(3, 1, 2, sum(lengths), 8).unbind(0)              # (batch, heads, seq, d_h)
packed = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

s, e = cu[2].item(), cu[3].item()                                       # third document alone
alone = F.scaled_dot_product_attention(q[..., s:e, :], k[..., s:e, :], v[..., s:e, :], is_causal=True)
assert torch.allclose(packed[..., s:e, :], alone, atol=1e-6)            # identical: no leakage
full = torch.ones_like(mask).tril()
print(f"cross-document share of causal pairs: {1 - mask.sum() / full.sum():.3f}")  # 0.581
```

A dense $(s, s)$ boolean mask is fine for a test but costs $s^2$ bytes: 1 GiB at $s = 32{,}768$. In real training, pass `cu_seqlens` to a varlen kernel and never build the dense mask.

Notes on position ids. With RoPE (M08), attention scores depend only on the distance $i - j$, so inside a masked document it does not matter whether positions restart at 0. Restarting still matters in practice: varlen kernels and some RoPE-scaling methods expect it, and without document masking, continuing positions make every short document look as if it lives at a large position. Also set the label of the first token of each document to "ignore": it would otherwise be predicted from the end of the previous document (lab L09 does exactly this for SFT data).

### Worked example: how much attention crosses documents

A 64K-token row (65,536 tokens) at the long-context stage holds a mix: one 40,000-token code repository and 25 web documents averaging 1,021 tokens (25,536 tokens in all).

- Causal pairs in the row: $65536 \times 65537 / 2 \approx 2.15 \times 10^9$.
- Pairs inside the repository: $40000 \times 40001 / 2 \approx 8.0 \times 10^8$.
- Pairs inside the 25 web documents: $25 \times 1021 \times 1022 / 2 \approx 1.3 \times 10^7$.
- Allowed pairs with document masking: $\approx 8.13 \times 10^8$, which is 37.8% of the causal pairs.

So 62% of the attention compute in this row would go to cross-document pairs without the mask. With a varlen kernel you skip them: the row's attention cost falls to 38%. And almost all of the long-range signal comes from the one repository. If you want more long-range signal per row, raise the share of long documents, not the row length.

## Mid-training mixes

### What goes into a mid-training mix

A mid-training mix is a pretraining mix moved toward the abilities you want after post-training. The usual components, with their purpose:

| Component | Examples | Why |
|---|---|---|
| High-quality web | DCLM-filtered or FineWeb-Edu top classifier scores (D05) | Keeps general language and knowledge; prevents forgetting |
| Math | OpenWebMath-filtered, synthetic math (TinyGSM-MIND, MathCoder2), rewritten learning notes (D08) | Largest measured anneal gains |
| Code | StackEdu, fill-in-the-middle code | Code skill; also helps reasoning |
| Academic and reference | peS2o, Wikipedia, StackExchange, olmOCR PDFs | Dense knowledge |
| Instruction-like | FLAN, Tulu 3 SFT prompts, synthetic QA | Format familiarity; a better start for SFT and RL |
| Reasoning traces | OpenThoughts3, Llama-Nemotron R1 traces | Long chain-of-thought patterns before SFT and RL |
| Long documents | Books, repos, papers (previous sections) | Long context, if the extension happens in this phase |

The OLMo 3 Dolmino mix (100B tokens) is a good template. By category: about 27.5% web pages (22.5% high-quality Common Crawl, 5% STEM-heavy crawl), 19.2% math, 20% code (10% StackEdu with fill-in-the-middle, 10% CraneCode), 13.9% synthetic QA, 8.3% thinking traces, 6.1% instruction data (5% FLAN, 1.1% Tulu 3 SFT) and 5% olmOCR science PDFs. Less than a third is plain web text, compared with most of the pretraining mix.

### Microanneals: testing a data source cheaply

How do you know a new math source helps? Training a full model per candidate is too expensive. The anneal itself is the cheap test:

- **Llama 3 annealing test.** Take a 50%-trained 8B checkpoint, anneal the learning rate linearly to zero over 40B tokens with 30% of the candidate dataset and 70% of the default mix. Compare against the same anneal without the candidate.
- **OLMo 3 microanneal.** Take 5B tokens of the candidate, mix with 5B web tokens, anneal on the 10B mix, and compare against a 10B web-only microanneal. Ai2 ran many such microanneals in parallel, one per source, and then ran "integration tests" of the full mix.

Why it works: during the anneal the model moves into the basin shaped by the last data, so the effect of a dataset shows up within a few billion tokens. What it misses: interactions between sources and effects that only appear at full scale. Llama 3 reported that the GSM8K and MATH gains from annealing an 8B model were negligible for the 405B flagship. A large model has already learned much of what the anneal data teaches. Expect smaller gains at 32B than at 1-7B, and test at a scale close to your target when you can.

### Instruction-like and reasoning data in mid-training

Putting instruction data and reasoning traces into the base model's training is now standard:

- OLMo 2's Dolmino mix gave FLAN 16.6% of the 50B tokens.
- OLMo 3's Dolmino included Tulu 3 SFT data and 8.3% thinking traces.
- SmolLM3 ran a separate **reasoning mid-training** stage: 35B tokens from OpenThoughts3-1.2M and a subset of NVIDIA's Llama-Nemotron post-training data (R1 traces), trained for 4 epochs (about 140B tokens), in the ChatML chat format, before SFT ([SmolLM3 blog, 2025](https://huggingface.co/blog/smollm3)).
- Qwen3's second pretraining stage (about 5T tokens) raised the share of STEM, code, reasoning and synthetic data.

Why do this? Three reasons. (1) The model learns the formats and the "shape" of good answers from many more tokens than SFT can afford, so SFT has less to teach (D10). (2) A base model that already writes long chains of thought is a better starting point for RL (M17). (3) Synthetic reasoning data at the end of pretraining improves base-model benchmarks.

The costs. (1) The base model is no longer a "pure" language model. It may answer in chat style when you expected plain continuation, and its base-model scores are not comparable with models that did not do this. (2) Instruction data often contains benchmark training splits or near-copies of test items. Dolmino deliberately includes GSM8K's training split, for example, so you must be strict about decontamination of test sets. (3) You need a chat format for the instruction data. If it differs from your post-training format, the model has two conventions to unlearn.

### Decontamination and keeping evals honest

Mid-training mixes are dense in exactly the domains benchmarks measure, so contamination risk is highest here. OLMo 3's decontamination tool sampled n-grams at a stride from each training document, matched them against n-grams of every split of every benchmark in its evaluation suite, then expanded each match to count adjacent contaminated n-grams, and removed documents above a tuned threshold. It found complete leakage of GSM8K in one source, and removing DROP contamination alone dropped more than 60,000 training examples. Do this before you run any microanneal, or your microanneals will select for contamination. The methods are covered in D13 and lab L15.

## Evaluating long-context data

You changed the data. How do you know the model uses long context better? This is harder than it looks, because the easiest tests are saturated.

### Needle in a haystack

**Needle in a haystack (NIAH)** ([Kamradt, 2023](https://github.com/gkamradt/LLMTest_NeedleInAHaystack)) puts one fact (the "needle") into filler text (Paul Graham essays), at a chosen depth (0% = start, 100% = end), for a grid of context lengths, then asks for the fact. The result is a heat map of accuracy by depth and length.

NIAH is a good **smoke test**. Llama 3 used "solves NIAH at this length" plus "short-context performance has recovered" as the criterion to move to the next stage of its six-stage extension. But NIAH is easy: the needle has words in common with the question, so the model only has to find a lexical match. HELMET found NIAH saturated for almost all models, and [NoLiMa (2025)](https://arxiv.org/abs/2502.05167) showed that when the needle and question share minimal words, 11 of 13 models that claim 128K context fell below 50% of their short-context score at 32K. GPT-4o dropped from 99.3% to 69.7%.

### RULER

**RULER** ([Hsieh et al., 2024](https://arxiv.org/abs/2404.06654)) is a synthetic benchmark with 13 tasks in 4 categories, at configurable length:

- **Retrieval**: 8 NIAH variants (passkey, UUID values, multiple keys with distractors, multiple values per key, multiple queries).
- **Multi-hop tracing**: variable tracking, follow a chain of assignments `X1 = 12345, X2 = X1, ...`.
- **Aggregation**: common words extraction (CWE) and frequent words extraction (FWE), which need the whole context.
- **Question answering**: SQuAD and HotpotQA with distractor paragraphs.

RULER defines **effective context length** as the longest length at which the average score stays above a threshold: Llama-2-7B's score at 4K, 85.6%. Of 17 models that claimed 32K or more, only about half stayed above the threshold at 32K. GPT-4 claimed 128K and was effective to 64K. RULER is cheap, controllable and good for development, which is why OLMo 3 used it as its development suite (Olmo 3 32B: 96.1 at 4K falling to 79.7 at 65K).

### HELMET and downstream tasks

**HELMET** ([Yen et al., 2024](https://arxiv.org/abs/2410.02694)) tests seven application categories at 8K, 16K, 32K, 64K and 128K: synthetic recall, retrieval-augmented generation (RAG), generation with citations, passage re-ranking, many-shot in-context learning, long-document QA and summarization. It uses model-based grading (GPT-4o) for QA and summarization instead of ROUGE, and two-shot demonstrations so that base models can be scored. Over 59 models, the categories had low correlation with each other, and synthetic recall did not predict downstream results reliably. The authors recommend RAG tasks for fast development because they correlate best with the other categories.

OLMo 3 kept HELMET **held out**: they developed on RULER and only checked HELMET at the end (Olmo 3 32B: 52.1 at 8K falling to 43.2 at 65K). That is the right discipline: if you select data on a benchmark, that benchmark no longer measures generalization.

### Perplexity is a poor guide

The most tempting metric is perplexity on long documents (for example PG-19 books). ProLong showed why it misleads: PG-19 perplexity kept improving as the share of long data rose toward 100%, but downstream long-context performance got worse at 100% long data, and short-context performance fell steadily. Perplexity on books rewards a model that is good at books. Use perplexity only as a sanity check that nothing is broken.

ProLong also argued for evaluating **after SFT**. Some long-context abilities (following an instruction about a document) are only visible once the model can follow instructions. Short instruction data was enough for SFT: ProLong used about 1B tokens of UltraChat and still got strong long-context results.

A practical eval plan for a 32B model: NIAH heat map as a smoke test at every stage; RULER at 4K-128K as the development metric; HELMET (or LongBench-style downstream tasks) after a light SFT as the held-out check; and the standard short-context suite every time, because the most common failure of a long-context stage is a short-context regression.

## Case studies of published mid-training mixes

### Llama 3 (2024)

- **Annealing**: over the last 40M tokens of pretraining, the learning rate went linearly to zero at 128K context, with very high-quality sources upsampled. The final model averaged checkpoints from the anneal (Polyak averaging).
- **Annealing as a data test**: 40B tokens, 30% candidate data, on a 50%-trained 8B model (see "Microanneals").
- **Long context**: six stages from 8K to 128K, about 800B tokens, moving on only when short-context performance had recovered and NIAH was solved.
- **Document masking**: on throughout; limited effect at standard length, important for very long sequences.

### OLMo 2 Dolmino (2024)

From the [Dolmino-mix-1124 dataset card](https://huggingface.co/datasets/allenai/dolmino-mix-1124). The 7B model annealed on a 50B-token sample:

| Source | Total tokens | Share of source used | Share of 50B mix |
|---|---|---|---|
| DCLM baseline (quality-filtered web) | 752B | 3.23% | 47.2% |
| FLAN | 17.0B | 50% | 16.6% |
| peS2o (papers) | 58.6B | 5.15% | 5.85% |
| Wikipedia | 3.7B | 100% | 7.11% |
| StackExchange | 1.26B | 100% | 2.45% |
| Math (TinyGSM-MIND, MathCoder2, TuluMath, MetaMath, GSM8K train, ...) | ~10.7B | 100% | 20.8% |

About 20.8% of 50B, or 10.4B tokens, is math. The 7B model ran this anneal three times with different data orders and averaged ("souped") the three checkpoints. The 13B model souped three 100B-token runs and one 300B-token run. Model souping (M14) is a cheap way to reduce the variance of the final anneal.

### OLMo 3 Dolmino and Longmino (2025)

- **Dolmino** mid-training: 100B tokens, composition above. Every source passed a microanneal before inclusion.
- **Longmino** long-context extension: 50B tokens for 7B and 100B for 32B, to 65K context. The mix was 34% long and 66% short data (the short part reused from mid-training). Long data came largely from olmOCR science PDFs, plus synthetic CWE and REX aggregation tasks. Best-fit packing and intra-document masking were used. YaRN was applied only to the full-attention layers, not the sliding-window layers.

### SmolLM3 (2025)

- Pretraining: 11.2T tokens in three stages. The last stage (10T → 11.1T) had 63% web, 24% code, 13% math and added instruction and reasoning data such as OpenMathReasoning.
- Long-context: about 100B tokens. 50B tokens at 32K (RoPE base 1.5M), then 50B at 64K (RoPE base 5M), upsampling math, code and reasoning data. Then YaRN at inference to reach 128K. A useful negative result: **extra upsampling of long documents (code repos, books, long web pages) did not improve RULER or HELMET** beyond what the stage already gave. Long data matters, but more of it is not always better.
- Reasoning mid-training: 35B tokens, 4 epochs (about 140B tokens).

### Qwen3 (2025)

- S1: over 30T tokens at 4,096 context, 119 languages.
- S2: about 5T tokens of higher-quality data with more STEM, code, reasoning and synthetic data, with faster learning-rate decay.
- S3 (long-context): hundreds of billions of tokens at 32,768 context. 75% of the text was 16,384-32,768 tokens long and 25% was 4,096-16,384. RoPE base raised from 10,000 to 1,000,000. YaRN and Dual Chunk Attention give a four-fold longer context at inference.

### ProLong (2024)

Continued pretraining of Llama-3-8B, then SFT. Final mix: 63% long and 37% short. Long data: 30% code repositories, 30% books, 3% textbooks, all documents of at least 64K tokens. Short data ("ShortMix"): FineWeb-Edu 27%, FineWeb 27%, Wikipedia 11%, StackExchange 11%, Tulu-v2 8%, OpenWebMath 8%, arXiv 8%. Stage 1: 20B tokens at 64K; stage 2: 20B tokens at 512K. Cross-document attention disabled. The ablations found 60% long and 40% short data best: 100% long data hurt both short-context and downstream long-context performance.

The common pattern: **keep 30-70% short, high-quality data in every long-context stage**, use the longest natural sources available (repos, books, papers), mask across documents, and evaluate on RULER plus downstream tasks rather than perplexity.

## How frontier labs do it

- **Two late phases, not one.** Llama 3 (2024), Qwen3 (2025), OLMo 3 (2025) and SmolLM3 (2025) all separate a quality-focused anneal (math, code, high-quality web, instruction-like data) from a long-context extension, though the order and overlap differ. Qwen3 puts reasoning data in its second pretraining stage (about 5T tokens); SmolLM3 adds a separate reasoning mid-training stage after long-context extension.
- **Staged length growth.** Llama 3 405B: six stages 8K → 128K over about 800B tokens. DeepSeek-V3 (2024): two YaRN stages, 32K then 128K, reported at 119K H800 GPU-hours for context extension ([DeepSeek-V3, 2024](https://arxiv.org/abs/2412.19437)). SmolLM3: 4K → 32K → 64K, then YaRN to 128K at inference. OLMo 3: to 65K.
- **Short data stays in.** ProLong 37% short, OLMo 3 Longmino 66% short, SmolLM3 trains on the decay mixture with longer sequences. Nobody published a recipe that trains on long data alone.
- **Document masking is the default** for long-context stages: Llama 3, ProLong, OLMo 3 and SmolLM3 (in pretraining) all use it, together with best-fit packing in OLMo 3.
- **Reasoning traces move earlier.** OLMo 3 (thinking traces in Dolmino), SmolLM3 (140B-token reasoning mid-training) and Qwen3 (S2) put long chain-of-thought data into pretraining-style phases before SFT.
- **Microanneals as the data unit test.** Llama 3 (40B-token anneals at 8B) and OLMo 3 (10B-token microanneals) choose mid-training sources by annealing on them.
- **Evaluation**: RULER for development and HELMET held out (OLMo 3); NIAH as a stage gate (Llama 3); NoLiMa-style tests to catch lexical shortcuts.
- **Reported, not verified here**: many closed labs claim 1M-token context; public evidence of effective use at that length (RULER or HELMET at 1M) is rare. Treat "context length" in a model card as the maximum position, not the effective length.

## Common mistakes and misconceptions

- "Filter for long documents and train on them" → Length filters select mostly books and code. Keep each domain's share fixed and upsample length inside each domain (per-source upsampling), and keep 30-70% high-quality short data.
- "A 128K training context teaches 128K-range dependencies" → With document masking and short documents, no token attends more than one document back. Range comes from long documents (or synthetic long tasks), not from row length.
- "Cross-document attention is harmless noise" → In a 32K row of 1K documents, about 97% of causal attention pairs cross documents. Mask them: it improves quality and, with a varlen kernel, saves most attention compute.
- "The model passes NIAH at 128K, so it handles 128K" → NIAH is saturated and solvable by lexical matching. Check RULER's effective length and downstream tasks (HELMET); NoLiMa-style tests drop most models below half their short-context score at 32K.
- "Lower long-document perplexity means better long-context ability" → ProLong found PG-19 perplexity kept improving at 100% long data while downstream long-context and short-context scores fell.
- "Mid-training gains measured at 7B will transfer to 32B" → Llama 3's anneal gains on GSM8K and MATH at 8B were negligible at 405B. Test at a scale near your target and expect smaller gains.
- "Instruction data in mid-training is free" → It improves the starting point for SFT and RL, but it changes base-model behavior, makes base-model scores incomparable, and often brings benchmark contamination. Decontaminate first.
- "Synthetic long-context tasks are enough" → Template tasks are easy to overfit; the model aces the task format and nothing else. Use them as a small, diverse addition (Llama 3: about 0.1% of SFT examples) next to natural long data.

## Read more

- [Data Engineering for Scaling Language Models to 128K Context (Fu et al., 2024)](https://arxiv.org/abs/2402.10171) — per-source length upsampling and the 500M-5B token budget for retrieval.
- [How to Train Long-Context Language Models (Effectively) (Gao et al., 2024)](https://arxiv.org/abs/2410.02660) — ProLong: the most careful public ablation of long-context data mixes, packing and evaluation.
- [The Llama 3 Herd of Models (2024)](https://arxiv.org/abs/2407.21783) — Sections 3.1.3, 3.4 and 4.3.4: annealing experiments, six-stage extension and synthetic long-context SFT data.
- [2 OLMo 2 Furious (OLMo 2, 2024)](https://arxiv.org/abs/2501.00656) — the Dolmino mid-training mix, late-stage curriculum and model souping.
- [Olmo 3 (2025)](https://arxiv.org/abs/2512.13961) — Dolmino 100B, microanneals, decontamination and the Longmino long-context mix.
- [SmolLM3: smol, multilingual, long-context reasoner (2025)](https://huggingface.co/blog/smollm3) — a complete small-model recipe with long-context and reasoning mid-training stages and negative results.
- [Fewer Truncations Improve Language Modeling (Ding et al., 2024)](https://arxiv.org/abs/2404.10830) — best-fit packing.
- [Analysing The Impact of Sequence Composition on Language Model Pre-Training (Zhao et al., 2024)](https://arxiv.org/abs/2402.13991) — evidence for intra-document masking and related-document packing.
- [Make Your LLM Fully Utilize the Context (An et al., 2024)](https://arxiv.org/abs/2404.16811) — IN2 synthetic long-context training against "lost in the middle".
- [RULER: What's the Real Context Size of Your Long-Context Language Models? (Hsieh et al., 2024)](https://arxiv.org/abs/2404.06654) — synthetic tasks and the definition of effective context length.
- [HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly (Yen et al., 2024)](https://arxiv.org/abs/2410.02694) — application-centric long-context evaluation.
- [NoLiMa: Long-Context Evaluation Beyond Literal Matching (2025)](https://arxiv.org/abs/2502.05167) — why lexical-overlap needles overstate long-context ability.

## Key terms

- **Mid-training (annealing, decay phase)** — the final pretraining phase where the learning rate decays and the mix shifts to high-quality, math, code, instruction-like and reasoning data.
- **Long-context extension** — continued pretraining at a longer sequence length, with a larger RoPE base and long documents in the mix.
- **Per-source length upsampling** — raising the weight of long documents inside each domain while keeping each domain's share of tokens fixed.
- **Domain skew** — the effect that selecting by length also selects by domain (mostly books and code).
- **Concatenate-and-chunk** — packing by joining all documents and cutting every $s$ tokens; truncates documents at row boundaries.
- **Best-fit packing** — packing document pieces into rows with a bin-packing heuristic so that documents shorter than a row are never cut.
- **Document masking (intra-document masking)** — an attention mask that lets a token attend only to earlier tokens of the same document in a packed row.
- **Cross-document attention** — attention from a token to tokens of a different, usually unrelated, document in the same packed row.
- **`cu_seqlens`** — cumulative document lengths in a packed row; varlen attention kernels use them to skip cross-document blocks.
- **Microanneal** — a short anneal (for example 10B tokens) of a checkpoint on a candidate data source mixed with web data, used to measure the source's value.
- **Model souping** — averaging the weights of several runs (for example the same anneal with different data orders).
- **NIAH (needle in a haystack)** — a test that hides one fact in filler text at a set depth and length and asks the model to retrieve it.
- **RULER** — a synthetic long-context benchmark of 13 tasks (retrieval, multi-hop tracing, aggregation, QA) that defines effective context length.
- **Effective context length** — the longest length at which a model's RULER score stays above a fixed threshold (85.6%).
- **HELMET** — a long-context benchmark of seven application categories (RAG, citations, re-ranking, ICL, long QA, summarization, recall) from 8K to 128K.
- **Lost in the middle** — the tendency of models to use information at the start and end of a long context better than information in the middle.
