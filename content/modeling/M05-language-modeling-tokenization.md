# M05 · Language Modeling and Tokenization

> A 30-40B model is a machine that predicts the next token: the objective defines what it learns, and the tokenizer fixes its vocabulary, its sequence lengths, part of its parameter count and many of its strange failures — and you cannot change it after pretraining starts.

## Learning goals

- You can write the autoregressive factorization of a sequence probability and explain how next-token cross-entropy and teacher forcing turn it into a parallel training objective.
- You can build a count-based bigram model, compute its loss, and explain why n-gram models break down as $n$ grows.
- You can convert between loss in nats per token, perplexity and bits-per-byte, and explain why only bits-per-byte compares models with different tokenizers.
- You can describe BPE, byte-level BPE, WordPiece and Unigram (SentencePiece), and say which one modern open models use.
- You can train a byte-level BPE tokenizer: pre-tokenization regex, merges, special tokens, and a reasoned vocabulary size for a 32B model.
- You can diagnose tokenizer pitfalls: digit splitting, whitespace, multilingual fertility, glitch tokens and token-boundary effects.
- You can explain how byte-level models such as the Byte Latent Transformer and H-Net remove the fixed tokenizer, and why most labs still use one.

## Watch first

- [The spelled-out intro to language modeling: building makemore](https://www.youtube.com/watch?v=PaCmpygFfXo) — Andrej Karpathy, ~1 h 58 min. Watch for the bigram count table, the conversion to a one-layer neural net, and how the average negative log-likelihood is the loss.
- [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) — Andrej Karpathy, ~2 h 14 min. Watch for byte-level BPE from scratch, the GPT-2/GPT-4 split regex, special tokens, and the long list of tokenizer-caused bugs (SolidGoldMagikarp, trailing spaces, arithmetic).
- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 1: Overview and Tokenization](https://www.youtube.com/watch?v=SQ3fZ1sAqXI) — Stanford Online (Percy Liang), ~1 h 19 min. Watch the second half: compression ratio, why characters, bytes and words each fail, and BPE as the compromise.
- [Byte Latent Transformer: Patches Scale Better Than Tokens (Paper Explained)](https://www.youtube.com/watch?v=loaTGpqfctI) — Yannic Kilcher, ~36 min. Watch for entropy-based patching and the local encoder / global transformer / local decoder split.

## The language modeling objective

### Autoregressive factorization

A language model assigns a probability to a sequence of symbols $x_1, x_2, \dots, x_T$ (each $x_t$ is a token id from a vocabulary of size $V$). The chain rule of probability holds for any distribution, with no assumption:

$$
p(x_1, \dots, x_T) = \prod_{t=1}^{T} p(x_t \mid x_{<t}),
$$

where $x_{<t} = (x_1, \dots, x_{t-1})$ is the prefix (the "context"). An **autoregressive** model parameterizes each factor $p_\theta(x_t \mid x_{<t})$ directly: a network with parameters $\theta$ reads the prefix and outputs a vector of $V$ logits $z_t$, and a softmax turns them into a distribution, $p_\theta(x_t = v \mid x_{<t}) = \exp(z_{t,v}) / \sum_{u} \exp(z_{t,u})$.

Intuition: instead of modeling a huge joint distribution over all possible documents, you only ever answer one small question — "given what came before, what comes next?" — and the chain rule stitches the answers together. Generation is the same thing run forwards: sample $x_t$, append it, repeat.

Two properties make this the dominant choice for LLMs. First, it is exact: no approximation to the likelihood, unlike masked or diffusion objectives. Second, every position in every document is a training example, so a 15-trillion-token corpus gives about 15 trillion supervised predictions.

### Next-token prediction as cross-entropy

Maximum likelihood training maximizes $\log p_\theta(x_{1:T})$, which by the factorization is a sum of per-token log-probabilities. Dividing by $T$ and negating gives the loss every LLM reports:

$$
\mathcal{L}(\theta) = -\frac{1}{T}\sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t}).
$$

This is the cross-entropy between the one-hot "true next token" and the model's distribution (see M01 for cross-entropy and KL). It is measured in **nats** when you use the natural log (PyTorch's `F.cross_entropy` does) and in **bits** with $\log_2$. Two reference points you should know by heart:

- A model that outputs the uniform distribution over $V$ tokens has loss $\ln V$. For Llama 3's $V = 128{,}256$ that is $\ln 128{,}256 \approx 11.76$ nats. A freshly initialized LLM starts near this number; if yours starts at 30, the initialization or the output scale is wrong.
- A perfect model has loss equal to the entropy of the data, which is not zero, because language is not deterministic.

In code, with logits of shape `(B, T, V)` and the token ids `x` of shape `(B, T+1)`:

```python
import torch.nn.functional as F

logits = model(x[:, :-1])                     # predict from positions 0..T-1
loss = F.cross_entropy(                       # targets are the same tokens shifted by one
    logits.reshape(-1, logits.size(-1)),
    x[:, 1:].reshape(-1),
)
```

The shift by one is the whole trick: input position $t$ is trained to predict the token at position $t+1$.

### Teacher forcing

During training, the model sees the **true** prefix $x_{<t}$ at every position, never its own samples. This is **teacher forcing**. It has two consequences.

1. **Parallelism.** Because every prefix is known in advance, all $T$ predictions in a sequence are computed in one forward pass. A causal mask (M06) makes sure position $t$ cannot look at positions $> t$, so the $T$ predictions are independent problems that share computation. This is why training on a 4,096- or 8,192-token sequence costs one pass, while generating 8,192 tokens costs 8,192 sequential steps.
2. **Exposure bias.** At inference time the model conditions on its own earlier outputs, which it never saw during training. Errors can compound. In practice this matters less than early sequence-to-sequence papers feared, and RL post-training (M17) trains on the model's own outputs.

Teacher forcing does not mean the model "cheats": the target at position $t$ is never part of its own input.

## Baselines: bigram and n-gram models

### Counting a bigram model

The simplest autoregressive model ignores everything except the previous symbol: $p(x_t \mid x_{<t}) \approx p(x_t \mid x_{t-1})$. The maximum-likelihood estimate is a table of counts:

$$
\hat p(b \mid a) = \frac{c(a, b)}{\sum_{b'} c(a, b')},
$$

where $c(a,b)$ is how often symbol $b$ follows symbol $a$ in the training data. That is the entire model: $V^2$ numbers.

A count of zero gives probability zero, and one unseen pair in the validation set makes the loss infinite. **Smoothing** fixes this. The simplest is add-one (Laplace) smoothing, $\hat p(b \mid a) = (c(a,b)+1)/(\sum_{b'} c(a,b') + V)$. Better methods (Kneser-Ney) reserve probability mass for unseen events in a smarter way.

A character bigram model in PyTorch, as in Karpathy's makemore:

```python
import math, torch
text = "the cat sat on the mat. the dog sat on the log. " * 200
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}; V = len(chars)
x = torch.tensor([stoi[c] for c in text])
split = int(0.9 * len(x)); train, val = x[:split], x[split:]

counts = torch.zeros(V, V)
counts.index_put_((train[:-1], train[1:]), torch.ones(len(train) - 1), accumulate=True)
P = (counts + 1) / (counts + 1).sum(dim=1, keepdim=True)   # add-one (Laplace) smoothing

nll = -torch.log(P[val[:-1], val[1:]]).mean().item()        # nats per character
print(f"val loss {nll:.3f} nats/char, perplexity {math.exp(nll):.2f}, "
      f"bits/byte {nll / math.log(2):.3f} (ASCII: 1 char = 1 byte), uniform would be {math.log(V):.3f}")
```

On this toy text it prints a validation loss of about 0.72 nats per character against 2.64 for the uniform baseline over its 14 characters. Replace the count table with a learned $V \times V$ matrix trained by gradient descent and you get exactly the same model; that is the first step from n-grams to neural LMs.

### n-grams, sparsity and smoothing

An $n$-gram model conditions on the previous $n-1$ symbols. Its table has $V^n$ entries. The problem is combinatorial:

- With a subword vocabulary of $V = 128{,}256$, even a bigram table has $128{,}256^2 \approx 1.6 \times 10^{10}$ cells, and a trigram table about $2 \times 10^{15}$. Almost all are never observed.
- The context is capped at $n-1$ symbols, so long-range dependencies (a variable defined 500 tokens earlier) are invisible.
- There is no sharing between similar contexts: "the cat sat" and "the kitten sat" are unrelated rows.

Neural LMs solve the last two problems by mapping contexts to dense vectors (Bengio et al., 2003) and, with attention, by reading the whole context (M06). n-grams are not dead, though. They are a useful sanity baseline for a new data pipeline or tokenizer, KenLM 5-gram perplexity is still used as a data-quality filter (see D05), and **infini-gram** (Liu et al., 2024) uses suffix arrays to serve unbounded-$n$ counts over trillions of tokens — useful for contamination checks and for analyzing what a corpus contains. In 2026 n-grams also came back *inside* the network: DeepSeek's **Engram** (January 2026) adds hashed n-gram embedding tables looked up in $O(1)$, and Qwen4-35B-A3B (December 2026) ships one at layer 2, so attention and MLPs spend less capacity on local statistics (M11).

## Measuring a language model: perplexity and bits-per-byte

### Perplexity

**Perplexity** is the exponential of the average per-token loss:

$$
\mathrm{PPL} = \exp\Big(-\frac{1}{T}\sum_{t} \ln p_\theta(x_t \mid x_{<t})\Big) = e^{\mathcal{L}}.
$$

Intuition: a perplexity of $k$ means the model is, on average, as uncertain as if it were choosing uniformly among $k$ tokens. The uniform model over $V$ tokens has $\mathrm{PPL} = V$. A loss of 2.0 nats per token is a perplexity of $e^{2} \approx 7.39$.

Perplexity has one serious problem: it is **per token**, and a token means different things for different tokenizers. A tokenizer with long tokens has fewer, harder predictions per document; one with short tokens has many easy ones (predicting the second half of a word is easy). Two models with different vocabularies can have very different perplexities on the same text while assigning it exactly the same total probability.

### Bits-per-byte and why it compares across tokenizers

The total negative log-likelihood of a document does not depend on how you cut it into tokens — it is the information the model needs to encode that document. So normalize by something tokenizer-independent: the number of UTF-8 bytes $N_{\text{bytes}}$. **Bits-per-byte** (BPB) is

$$
\mathrm{BPB} = \frac{\sum_t -\ln p_\theta(x_t \mid x_{<t})}{N_{\text{bytes}} \cdot \ln 2}
= \frac{\mathcal{L}_{\text{token}} \cdot N_{\text{tokens}}}{N_{\text{bytes}} \cdot \ln 2}
= \frac{\mathcal{L}_{\text{token}}}{(\text{bytes per token}) \cdot \ln 2}.
$$

The $\ln 2$ converts nats to bits. A BPB of 1.0 means the model compresses text to 1 bit per byte, an 8x compression; this is the language-modeling-is-compression view (an LM plus arithmetic coding is a lossless compressor that achieves exactly this rate). BPB is what you should report when comparing tokenizers, when comparing a byte-level model with a token-level model (the Byte Latent Transformer paper plots BPB for exactly this reason), and when evaluating on data with an unusual byte-to-token ratio (code, other languages).

Bits-per-character (BPC) is the same idea normalized by characters; for ASCII English one character is one byte, but for Chinese or Hindi one character is 3 bytes in UTF-8, so the two differ.

### Worked example: converting loss to bits-per-byte

Suppose your 32B model reaches a validation loss of $\mathcal{L} = 2.0$ nats per token, and on that validation set your tokenizer averages 4.0 bytes per token.

- Perplexity: $e^{2.0} \approx 7.39$.
- Bits per token: $2.0 / \ln 2 \approx 2.885$ bits.
- Bits per byte: $2.885 / 4.0 \approx 0.721$.

Now a colleague's model reports 2.3 nats per token with a tokenizer that averages 4.2 bytes per token. Its BPB is $2.3/(4.2 \times 0.693) \approx 0.790$. Their per-token loss looks only 15% worse, but the honest comparison is 0.721 vs 0.790 BPB. If their tokenizer had produced longer tokens, their per-token loss could even have looked worse while their BPB was better. Always convert before you compare.

## Why tokenize at all

### Characters, words, subwords

A tokenizer maps text to a sequence of integer ids and back. The design space:

- **Characters or bytes.** Tiny vocabulary (256 for bytes), no unknown symbols, perfectly robust to typos. But sequences are long: English is about 4 bytes per BPE token, so a byte-level model needs about 4x more positions for the same text. Attention cost grows quadratically with length, and — more important at scale — every position runs every MLP layer, so compute per document grows linearly with sequence length.
- **Words.** Short sequences, but the vocabulary is unbounded: rare words, names, typos, code identifiers and new words all map to an `<UNK>` token, and morphology ("run", "running", "runner") is not shared. Languages without spaces (Chinese, Japanese, Thai) do not even have obvious word boundaries.
- **Subwords.** The compromise: frequent strings become single tokens ("the", " because"), rare strings are spelled out from smaller pieces. With a byte fallback nothing is ever unknown. Every frontier LLM in 2024-2026 uses a subword tokenizer.

The quantity that matters most is **compression**: bytes (or characters) per token on your target data. Higher compression means fewer positions per document, so more text per unit of training compute and a longer effective context window. Llama 3's tokenizer moved English compression from 3.17 to 3.94 characters per token relative to Llama 2's; for the same text that is about 20% fewer tokens (1 trillion characters becomes about 254 billion tokens instead of 315 billion).

## Subword algorithms

### BPE

**Byte-Pair Encoding** (BPE) was a compression algorithm before Sennrich et al. (2016) applied it to neural machine translation. Training is greedy and bottom-up:

1. Start with a base vocabulary of single symbols (characters or bytes). Split the corpus into these symbols.
2. Count every adjacent pair of symbols in the corpus.
3. Merge the most frequent pair into one new symbol, add it to the vocabulary, record the merge rule, and replace every occurrence.
4. Repeat until the vocabulary has the target size.

The output is an ordered list of merges. Encoding new text replays the merges in the order they were learned. Example: in a corpus full of "low", "lower", "newest", "widest", early merges might be `e s` → `es`, then `es t` → `est`, then `l o` → `lo`, `lo w` → `low`. "lowest" then encodes as `low` + `est`.

Properties to remember:

- BPE is **deterministic** at encode time: one string, one tokenization.
- It is **frequency driven**: merges reflect the training corpus. A tokenizer trained on English web text spends its vocabulary on English and compresses Hindi or Python poorly.
- Training cost is dominated by pair counting; production trainers (Hugging Face `tokenizers`, SentencePiece, OpenAI's `tiktoken` for encoding) are written in Rust or C++ and update counts incrementally.

### Byte-level BPE

Running BPE on Unicode characters has a problem: there are about 160,000 characters (159,801 graphic and format characters in Unicode 17.0), so either the base vocabulary is huge or rare characters become `<UNK>`. GPT-2 (2019) instead ran BPE on **UTF-8 bytes**: the base vocabulary is exactly 256 byte values, every string is representable, and there is no unknown token. Merges then build up multi-byte characters, then common words. GPT-2 had 50,257 tokens: 256 bytes, 50,000 merges and one end-of-text token.

Here is a minimal byte-level BPE trainer and encoder (you build the full version in lab L02):

```python
import re
from collections import Counter

# Simplified GPT-2-style pre-tokenizer (ASCII only; real ones use the `regex` module and \p{L}, \p{N}).
PAT = re.compile(r"'(?:[sdmt]|ll|ve|re)| ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")

def train_bpe(text: str, vocab_size: int) -> dict[tuple[int, int], int]:
    """Learn merges; ids 0-255 are raw bytes, 256+ are merged tokens."""
    words = Counter(tuple(w.encode("utf-8")) for w in PAT.findall(text))
    merges: dict[tuple[int, int], int] = {}
    for new_id in range(256, vocab_size):
        pairs = Counter()
        for w, f in words.items():
            for a, b in zip(w, w[1:]):
                pairs[a, b] += f
        if not pairs:
            break
        best = max(pairs, key=pairs.get)          # most frequent adjacent pair
        merges[best] = new_id
        new_words = Counter()
        for w, f in words.items():                # replace best pair everywhere
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and (w[i], w[i + 1]) == best:
                    out.append(new_id); i += 2
                else:
                    out.append(w[i]); i += 1
            new_words[tuple(out)] += f
        words = new_words
    return merges

def encode(text: str, merges: dict[tuple[int, int], int]) -> list[int]:
    ids = []
    for w in PAT.findall(text):
        t = list(w.encode("utf-8"))
        while len(t) > 1:                         # apply the earliest-learned merge first
            pair = min(zip(t, t[1:]), key=lambda p: merges.get(p, 1 << 30))
            if pair not in merges:
                break
            i, out = 0, []
            while i < len(t):
                if i + 1 < len(t) and (t[i], t[i + 1]) == pair:
                    out.append(merges[pair]); i += 2
                else:
                    out.append(t[i]); i += 1
            t = out
        ids += t
    return ids

def decode(ids: list[int], merges: dict[tuple[int, int], int]) -> str:
    vocab = {i: bytes([i]) for i in range(256)}
    for (a, b), i in merges.items():              # dicts keep insertion (= merge) order
        vocab[i] = vocab[a] + vocab[b]
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")

text = "the cat sat on the mat. the cat ate the rat. " * 50
merges = train_bpe(text, 270)
print(encode("the cat sat", merges))   # 11 bytes -> 3 tokens
```

Two details matter. Words are counted once with a frequency (`Counter`), not looped over per occurrence. And `decode` may produce bytes that are not valid UTF-8 (for example if a model emits half of a multi-byte character), which is why `errors="replace"` is there.

### WordPiece

**WordPiece** (Schuster and Nakajima, 2012; used by BERT) also grows a vocabulary by merging, but picks the merge that most increases the likelihood of the training data under a unigram model, which amounts to scoring a pair $(a,b)$ by $\frac{c(ab)}{c(a)\,c(b)}$ rather than by $c(ab)$. It prefers pairs whose parts rarely appear apart. At encode time BERT's WordPiece does greedy longest-match-first within each word and marks word-internal pieces with `##` ("playing" → `play`, `##ing`). It is mainly of historical interest for decoder LLMs.

### Unigram and SentencePiece

The **Unigram** language model tokenizer (Kudo, 2018) works top-down. Start with a large candidate vocabulary (for example all frequent substrings). Model a string's probability as the product of independent token probabilities, $p(\mathbf{s}) = \prod_i p(s_i)$, fit the $p(s_i)$ with EM over all possible segmentations, then repeatedly delete the tokens whose removal hurts the corpus likelihood least, until the target size is reached. Encoding picks the most probable segmentation with the Viterbi algorithm. Because it defines a distribution over segmentations, you can also *sample* segmentations during training (**subword regularization**), which makes models more robust to segmentation noise.

**SentencePiece** (Kudo and Richardson, 2018) is a library, not an algorithm: it implements both BPE and Unigram, treats the input as a raw stream (whitespace becomes the visible symbol `▁`, so no language-specific pre-splitting is needed), and supports **byte fallback** (characters outside the vocabulary are encoded as their UTF-8 bytes). Llama 1 and 2 used SentencePiece BPE with 32k tokens, split all numbers into single digits and used byte fallback; Gemma 3 (2025) and Gemma 4 (April 2026) use the Gemini SentencePiece tokenizer with split digits, preserved whitespace and byte-level encodings, with a 262k vocabulary.

| Algorithm | Direction | Merge/selection criterion | Encode | Used by (examples) |
|---|---|---|---|---|
| BPE (char) | bottom-up | most frequent pair | replay merges | original NMT, Llama 2 (via SentencePiece) |
| Byte-level BPE | bottom-up | most frequent pair over bytes | replay merges | GPT-2/4, Llama 3, Qwen3/3.5, DeepSeek-V3/V4, gpt-oss, OLMo 2 |
| WordPiece | bottom-up | likelihood gain $c(ab)/(c(a)c(b))$ | greedy longest match | BERT |
| Unigram | top-down | prune least-useful tokens (EM) | Viterbi, or sampled | T5, many SentencePiece models |

## Training a tokenizer in practice

### Pre-tokenization regex

Raw BPE over a byte stream would happily merge across word and category boundaries: `dog.`, `dog!` and `dog?` would each become separate tokens, wasting vocabulary on punctuation combinations. GPT-2 introduced a **pre-tokenization** step: a regex first splits text into chunks, and merges are never allowed to cross chunk boundaries. GPT-2's pattern (from GPT-2's `encoder.py`) is

```text
's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
```

Read it left to right: English contractions; an optional space followed by letters; an optional space followed by digits; an optional space followed by punctuation; whitespace runs. The leading optional space means " hello" (with space) is one token — the space attaches to the *following* word. `\s+(?!\S)` grabs a run of whitespace but leaves the last space to attach to the next word, so indentation in code tokenizes sensibly.

GPT-4's `cl100k_base` pattern, which OLMo 2 adopted along with the vocabulary, refines this:

```text
'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s
```

The important changes: contractions are case-insensitive; **numbers are split into chunks of at most 3 digits** (`\p{N}{1,3}`) so there are at most 1,110 number tokens (0-9, 00-99, 000-999); and newlines are handled separately from other whitespace. Choices in this regex have large downstream effects on arithmetic, code and multilingual text, and you cannot change them after pretraining.

### Special tokens

**Special tokens** are ids that never come from encoding ordinary text. They are added to the vocabulary directly and are inserted by code:

- Document boundaries: `<|endoftext|>` or `<|begin_of_text|>`. Packed pretraining sequences put one between documents.
- Chat roles and turns for post-training (M15): e.g. `<|im_start|>`/`<|im_end|>` in Qwen, `<|start_header_id|>` in Llama 3, the harmony-format tokens in gpt-oss's `o200k_harmony` (201,088 tokens in total).
- Fill-in-the-middle markers for code (`<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`), tool-call and "thinking" delimiters, and reserved unused ids for later.

Two rules. First, reserve generously before pretraining: adding ids later means resizing the embedding and output matrices, and new rows start untrained. Llama 3 reserved 256 special ids, which is why its vocabulary is 128,256 rather than 128,000. Second, user text must never be able to produce a special token: if the string "<|im_end|>" typed by a user encodes to the real control token, that is a prompt-injection hole. Libraries differ here. `tiktoken` raises an error unless you pass `allowed_special`. Hugging Face `transformers` parses special-token strings in the input by default (`split_special_tokens=False`), so you must escape user text or set `split_special_tokens=True`. Qwen4 (December 2026) takes this to its conclusion: it ships its chat format as Python code (`encoding_qwen4.py`) on top of the unchanged Qwen3.5 vocabulary, and keeps a Jinja template only for backward compatibility, warning that the template gives the same text but can give different token ids, because the Python implementation separates control tokens from regular tokens at the id level.

### Vocabulary size trade-offs

Vocabulary size $V$ trades off three things.

**1. Compression (favors larger $V$).** More merges means longer average tokens and fewer positions per document. Gains have diminishing returns for English (the 50,000th merge is rare), but large for multilingual and code data, which a small vocabulary barely covers.

**2. Parameters and compute in the embedding and output layers (favors smaller $V$).** The input embedding is a $V \times d$ matrix and the output head (unembedding) is another $d \times V$ matrix unless they are tied (M04). The output head also costs $2dV$ FLOPs per token in the forward pass, and the softmax over $V$ logits needs $V$-sized activations at every position.

**3. Undertrained rare tokens (favors smaller $V$).** Each embedding row only learns from the tokens where it appears. With a very large vocabulary trained on a corpus that does not match, many rows see few updates; this is where glitch tokens come from (below).

Tao et al. (2024) fit scaling laws that include vocabulary size, training models from 33M to 3B parameters, and found that the compute-optimal vocabulary grows with compute: they predicted Llama 2 70B's optimal vocabulary should have been at least 216k, about 7x its actual 32k. The industry moved the same way: GPT-2 (2019) 50k, Llama 2 (2023) 32k, Llama 3 (2024) 128k, Qwen3 (2025) 151,669, Kimi K2 (2025) 163,840 rows, gpt-oss (2025) 201,088, Qwen3.5 (February 2026) 248,320 rows, Gemma 3/4 (2025-2026) 262k. Bigger is not mandatory, though: DeepSeek-V4 (April 2026, up to 1.6T parameters) kept DeepSeek-V3's 128K vocabulary and only added a few special tokens.

A practical guide for a 30-40B model:

| Vocabulary | When it fits |
|---|---|
| ~32k | Small models (< 1B), English-only, or tight memory. Leaves compression on the table at 32B scale. |
| ~100k-160k | The common 2024-2026 choice for multilingual + code models (Llama 3, Qwen3, DeepSeek-V3/V4, OLMo 2, Kimi K2). Embedding cost is a few percent of a 32B model. |
| ~200k-262k | Strong multilingual coverage (gpt-oss, Qwen3.5/3.6/Qwen4, Gemma 3/4). Costs more embedding parameters; pays off if many languages matter. |

### Worked example: what vocabulary size costs a 32B model

Take Qwen3-32B: hidden size $d = 5{,}120$, embedding table with $V = 151{,}936$ rows (151,669 real tokens padded to a multiple of 128 for efficient matmuls), untied input and output matrices, 32.8B parameters total.

- One embedding matrix: $151{,}936 \times 5{,}120 \approx 777.9$M parameters.
- Input + output (untied): $\approx 1.556$B parameters, about 4.7% of the model.
- Output-head forward FLOPs per token: $2 \times 5{,}120 \times 151{,}936 \approx 1.56$ GFLOP, against $2N \approx 65.6$ GFLOP for the whole forward pass — about 2.4%.

Now the token budget. A Chinchilla-optimal run uses about 20 training tokens per parameter (M12): $20 \times 32.8\text{B} \approx 656$B tokens. At about 4 bytes per token that is about 2.6 TB of text. If a weaker tokenizer compressed only 3.2 bytes per token, the same 2.6 TB of text would be about 820B tokens, about 25% more compute for the same data. Conversely, under a fixed token budget, better compression means the model sees more text. For a 30-40B model, a 128k-160k byte-level BPE vocabulary costs about 2-5% of parameters and buys back much more than that in compression — which is why it is the default.

### Training the tokenizer: data and checks

The tokenizer is trained on a sample (typically a few to tens of GB of text) of the *pretraining mixture*, not on arbitrary text, because its merges should match the data the model will see. Upweight languages and code you care about in this sample; compression on a domain depends on how much of it the tokenizer saw. Then check:

- Round trip: `decode(encode(s)) == s` for arbitrary Unicode, including emoji, control characters and invalid surrogate-adjacent text.
- Compression (bytes per token) on held-out data per language and per domain (web, code, math).
- Fertility (tokens per word) per language, against a reference tokenizer.
- Token frequency in the actual pretraining data: tokens that never or almost never occur are glitch-token candidates; remove them or retrain.
- The same tokenizer files everywhere: pretraining, post-training and serving. OLMo 2 had to retrain its first instruct models because the base model's custom pre-tokenization logic (behind a stock `GPT2Tokenizer` class) was lost during their post-training. Diff the files; do not trust the class name.

## Tokenizer pitfalls

### Numbers and arithmetic

How digits are split shapes how a model does arithmetic. Three common schemes:

- **Unconstrained BPE** (GPT-2): "1234567" may become `123`, `45`, `67` in one context and `12`, `345`, `67` in another, so the same digit position lands in different tokens.
- **Single digits** (Llama 1/2, Gemma 3/4, and Qwen3/3.5, whose regex uses a lone `\p{N}`): every digit is its own token. Consistent, but numbers become long.
- **Groups of up to 3 digits, left to right** (GPT-4's `cl100k_base`, Llama 3, OLMo 2, DeepSeek-V3/V4): consistent and short, but the grouping starts from the left, so "1234" is `123` `4` while place value is aligned from the right.

Concretely, `12345678 + 987654 = 13333332` is 26 tokens for the Qwen3.5 tokenizer and 12 for DeepSeek-V4's (`123 456 78 + 987 654 = 133 333 32`). Singh and Strouse (2024) showed that alignment matters: GPT-3.5 (`gpt-3.5-turbo-0301`, 8-shot) added numbers correctly 75.6% of the time with the default left-to-right groups and 97.8% when commas forced right-to-left groups, because the digits of the addends and the answer then line up in tokens. The effect was weaker, but still present, in GPT-4.

### Whitespace and code

Because the space usually attaches to the *next* word, "Hello" and " Hello" are different tokens with unrelated embeddings. A prompt that ends with a trailing space leaves the model in an odd state: in training data the space nearly always belonged to the next token, so the model must now predict a token *without* its leading space, which it has rarely seen. This is the **token boundary** (or "partial token") problem. DeepSeek-V3 reports a version of it: its pretokenizer added tokens that combine punctuation and line breaks, which created a boundary bias for few-shot prompts without a final newline, and they mitigated it by randomly splitting a proportion of those combined tokens during training.

Code is whitespace-heavy. Tokenizers that do not merge runs of spaces (GPT-2's was weak here) spend many tokens on indentation; modern tokenizers trained on code-heavy samples learn tokens for 4, 8, 12 spaces and for tabs. Check bytes-per-token on Python and on your other target languages before you freeze the tokenizer.

### Multilingual fertility

**Fertility** is the average number of tokens per word (or per character, or per sentence in parallel text). A tokenizer trained mostly on English has low fertility in English and high fertility elsewhere. Petrov et al. (2023) measured the tokenization length of the same parallel sentences (FLORES-200) across languages and found differences of up to 15x for some languages with some tokenizers. A higher fertility for language $X$ means:

- users of $X$ pay more per sentence (APIs bill per token),
- the effective context window in $X$ is shorter,
- the model does more sequential steps per word in $X$, and gets less training signal per token of budget.

The fix is in tokenizer training: put enough non-English data in the tokenizer's training sample and give it enough vocabulary. Llama 3 added 28k tokens for non-English languages to a 100k `tiktoken` base and reported better compression and downstream results with no impact on English tokenization.

The pre-tokenization regex matters as much as the vocabulary. In Unicode, the vowel signs and the virama of Devanagari, Tamil and other Indic scripts are *combining marks* (category `\p{M}`), not letters (`\p{L}`). Qwen3's letter rule `[^\r\n\p{L}\p{N}]?\p{L}+` therefore cuts "विशाल" into three pre-tokens at its marks, and no merge can ever join them. Qwen3.5 (February 2026) changed the rule to `[\p{L}\p{M}]+` and grew the vocabulary from 151,669 to about 248k entries (248,320 embedding rows). Measured with the released tokenizer files on one sentence each: the Hindi "भारत एक विशाल देश है जिसमें कई भाषाएँ बोली जाती हैं।" (136 bytes) went from 52 to 21 tokens, a Tamil sentence with the same meaning (150 bytes) from 63 to 26, and an English one stayed at 12. The larger vocabulary helps, but without the regex change no vocabulary size could have merged across the marks.

### Glitch tokens and under-trained tokens

A **glitch token** is a token that exists in the vocabulary but almost never appears in the model's training data. Its embedding row barely moves from initialization, so the model behaves erratically when it sees it. The famous example is ` SolidGoldMagikarp` in the GPT-2/GPT-3 vocabulary: a Reddit username that was frequent in the tokenizer's training data but rare in the model's. Asked to repeat it, GPT-3 produced unrelated words.

The root cause is a **mismatch** between the data the tokenizer was trained on and the data the model was trained on. Land and Bartolo (2024) built automatic detectors: under-trained tokens have unusual embedding norms and unembedding rows, so you can find them with weight statistics and then confirm with prompts; they found such tokens in many open models. Prevention: train the tokenizer on the same mixture as the model, and after tokenizing the corpus, count each token id and investigate the ones with near-zero counts.

## Tokenizer-free and byte-level models

Tokenizers are a fixed, hand-designed compression stage in front of an otherwise end-to-end model. They cause the problems above, and they spend the same compute on every token whether it is easy (`ing` after `runn`) or hard (the first token of an answer). Byte-level models try to remove them. The obstacle is sequence length: at about 4 bytes per token, a naive byte-level transformer needs about 4x more positions and about 4x more MLP compute for the same text. The modern answer is to keep bytes as the input but group them into larger units *inside* the model.

### Byte Latent Transformer

The **Byte Latent Transformer** (BLT; Pagnoni et al., Meta, December 2024) has three parts:

1. A small byte-level **entropy model**: a little autoregressive LM over bytes. For each position it computes the entropy of the next-byte distribution, $H(x_i) = -\sum_{v} p_e(x_i = v \mid x_{<i}) \log p_e(x_i = v \mid x_{<i})$.
2. **Entropy patching**: a new patch starts wherever the next byte is hard to predict — where $H(x_i)$ exceeds a global threshold, or jumps relative to the previous byte. The first bytes of a word are high-entropy; the rest of the word is predictable and joins the same patch.
3. A lightweight **local encoder** (byte transformer plus cross-attention, with hashed byte n-gram embeddings) pools the bytes of each patch into one vector; a large **latent (global) transformer** runs over the patch vectors; a lightweight **local decoder** turns patch vectors back into next-byte predictions.

The big transformer runs once per patch, not once per byte, so its cost depends on the average patch size, which you can tune. Predictable text gets long patches (little compute), surprising text gets short ones. In FLOP-controlled scaling experiments up to 8B parameters and 4T training bytes, BLT matched Llama 3-style BPE models in BPB and reported that it can trade minor losses in evaluation metrics for up to 50% fewer inference FLOPs, with better robustness to noisy input and character-level tasks.

### Dynamic chunking (H-Net)

BLT's patch boundaries come from a separately trained entropy model with a hand-set threshold. **H-Net** (Hwang, Wang and Gu, 2025) learns the boundaries end to end with **dynamic chunking**:

- An encoder processes bytes. A **routing module** projects each position to a query $q_t$ and key $k_t$ and predicts a boundary probability from the cosine similarity of adjacent positions, $p_t = \tfrac12\big(1 - \frac{q_t^\top k_{t-1}}{\lVert q_t\rVert\,\lVert k_{t-1}\rVert}\big)$. When consecutive bytes look different, a boundary is likely. Positions with $p_t \ge 0.5$ start a chunk.
- The selected positions go to the main network (the expensive part). A **smoothing module** (an exponential moving average weighted by $p_t$) and a straight-through estimator make the discrete choice trainable by gradient descent.
- A **ratio loss** pushes the fraction of selected positions toward a target compression ratio, so you control how many bytes, on average, form a chunk.
- A decoder upsamples chunk outputs back to byte positions for next-byte prediction. The whole thing can be stacked into multiple stages (bytes → chunks → larger chunks).

Trained on 100B tokens of FineWeb-Edu at compute matched to GPT-3-Large/XL-sized BPE transformers, a 1-stage byte-level H-Net beat the BPE transformer, and the 870M-parameter 2-stage H-Net matched the 1.3B transformer on downstream averages. The gains were larger on Chinese, code and DNA, where BPE heuristics are weaker.

### Where byte-level models stand, December 2026

- **Scale.** From-scratch comparisons against tokenizer baselines stop at about 8B parameters (BLT, FLOP-controlled; Aleph Alpha's hierarchical autoregressive transformer, HAT, at 7B). The largest public tokenizer-free model is a *conversion*: in July 2025 Aleph Alpha released a 70B HAT whose 80-layer backbone was initialized from Llama 3.1 70B, with new byte encoder and decoder layers trained on about 118B words. Its chunks are words found by a fixed Unicode word-splitting rule, not learned boundaries.
- **Decoding speed** is the practical blocker: the local decoder still emits one byte per step. Fast BLT (Meta, Stanford and the University of Washington, May 2026) adds a block-wise diffusion objective so that BLT can emit several bytes per step, and reports an estimated memory-bandwidth cost more than 50% below BLT.
- **No frontier adoption.** Every open frontier-class model you would compare against (Llama, Qwen3.5/Qwen4, DeepSeek-V4, Kimi, Gemma 4, gpt-oss, OLMo) still uses a byte-level BPE or SentencePiece tokenizer with 100k-262k entries.

For your first 30-40B model, use a well-tested BPE tokenizer and report BPB so you can compare to anything later.

## How frontier labs do it

| Model (year) | Tokenizer | Vocabulary | Notes |
|---|---|---|---|
| Llama 2 (2023) | SentencePiece BPE | 32k | digits split, byte fallback |
| Llama 3 / 3.1 (2024) | `tiktoken` byte-level BPE | 128k (+256 special = 128,256) | 100k from `tiktoken` + 28k non-English; 3.17 → 3.94 chars/token in English vs Llama 2 |
| OLMo 2 (2024-25) | byte-level BPE | `cl100k`-based, ~100k (embedding padded to 100,352 rows) | adopted GPT-4's pre-tokenizer and vocabulary, citing Tao et al.; gains on a 1B ablation |
| DeepSeek-V3 (Dec 2024) | byte-level BPE | 128K (embedding 129,280 rows) | pretokenizer tuned for multilingual compression; combined punctuation+newline tokens, randomly split during training to fight token-boundary bias |
| DeepSeek-V4 (Apr 2026) | V3 tokenizer | 128K (129,280 rows) | a few new special tokens for context construction; V3's token splitting and fill-in-the-middle kept; 3-digit number groups |
| Qwen3 (2025) | byte-level BPE | 151,669 (embedding 151,936 rows) | same tokenizer family since Qwen 1; single digits; 119 languages |
| Qwen3.5 / 3.6 / Qwen4 (Feb-Dec 2026) | byte-level BPE | ~248k (248,320 rows) | combining marks joined to letters in the regex; 201 languages and dialects; Qwen4 adds a separate 10M-entry n-gram embedding table (M11) |
| Gemma 3 (2025), Gemma 4 (Apr 2026) | SentencePiece | 262k | split digits, preserved whitespace, byte-level encodings; shared with Gemini |
| gpt-oss (Aug 2025) | `o200k_harmony` byte-level BPE | 201,088 | `o200k` (GPT-4o) plus harmony chat-format tokens |
| Kimi K2 (2025) | not described in the report | 163,840 embedding rows in the released config | an example of a ~160k vocabulary at 1T total parameters |

Patterns worth copying:

- **Byte-level BPE with a GPT-4-style regex** is the default. SentencePiece remains common at Google.
- **Vocabulary 128k-262k** for models in the 7B-1.6T range; 32k vocabularies (Llama 2 era) are superseded for any new 30B+ model.
- **Keep the tokenizer across generations.** DeepSeek used one tokenizer from V3 to V4; Qwen kept one tokenizer family from Qwen 1 to Qwen3, then one tokenizer from Qwen3.5 to Qwen4. A new tokenizer means re-tokenizing all data and new ablations, so labs change it rarely and on purpose (Qwen3.5's change came with the move to 201 languages).
- **Train the tokenizer on the pretraining mixture**, with extra weight on languages and code you care about, and measure compression per language. Check that the regex does not split words inside a script (combining marks).
- **Pad the embedding** to a multiple of 64 or 128 for matmul efficiency (Qwen3 151,669 → 151,936 rows).
- **Reserve special tokens** up front for chat, tools, thinking and FIM.
- **Report bits-per-byte** when comparing models with different tokenizers; the BLT and H-Net papers both do.
- **Research direction:** SuperBPE (Liu et al., 2025) lets late merges cross whitespace, giving "superword" tokens; at a fixed 200k vocabulary it encoded text with up to 33% fewer tokens and an 8B model trained with it improved downstream averages. Byte-level models (BLT, H-Net, HAT) remove the tokenizer completely. Neither is standard in released frontier models as of December 2026.

## Common mistakes and misconceptions

- "Lower perplexity always means a better model" → Only for the same tokenizer and the same evaluation text. Across tokenizers, compare bits-per-byte.
- "Teacher forcing means the model sees the answer" → The target at position $t$ is never in the input at position $t$; the causal mask and the one-position shift guarantee it. Teacher forcing only means the *prefix* is the true text, not the model's samples.
- "A bigger vocabulary is free compression" → Each row costs $d$ parameters twice (input and output if untied), the output head costs $2dV$ FLOPs per token, and rare tokens are under-trained. The optimum grows with compute; 128k-160k is typical at 30B.
- "The tokenizer is a preprocessing detail you can fix later" → The vocabulary, regex and special tokens are baked into the embedding matrix and into every token the model has seen. Changing them means retraining or an expensive vocabulary-transfer procedure.
- "Splitting numbers into digits is obviously best" → It is consistent but makes numbers long; 3-digit groups are shorter but should align with place value. Measure arithmetic on small ablations before choosing.
- "Glitch tokens are a model bug" → They are a data mismatch: tokens frequent in the tokenizer's training data but rare in the model's. Train both on the same mixture and audit token counts.
- "Tokenizer-free models have already replaced BPE" → As of December 2026, from-scratch comparisons reach about 8B parameters and the largest public model (70B HAT) is a conversion of Llama 3.1; released frontier models still use BPE or SentencePiece.
- "Vocabulary size is the only knob for multilingual fertility" → The pre-tokenization regex sets hard limits: if it splits words at combining marks, no merge can repair it (Qwen3 → Qwen3.5 Hindi: 52 → 21 tokens per sentence).

## Lab

**L02 · Train a Byte-Level BPE Tokenizer** (`labs/l02_bpe/`). You implement byte-level BPE training, encoding and decoding with a GPT-style pre-tokenization regex and special tokens, check that `decode(encode(s)) == s` on arbitrary Unicode, and compare compression ratios (bytes per token) at different vocabulary sizes. Read the "Byte-level BPE", "Pre-tokenization regex" and "Special tokens" sections first.

```bash
uv run pytest tests/labs/test_l02_bpe.py                          # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l02_bpe.py      # your attempt
```

## Read more

- [Neural Machine Translation of Rare Words with Subword Units (Sennrich et al., 2016)](https://arxiv.org/abs/1508.07909) — the paper that brought BPE to neural models; short and clear.
- [Subword Regularization (Kudo, 2018)](https://arxiv.org/abs/1804.10959) — the Unigram LM tokenizer and sampled segmentations.
- [SentencePiece (Kudo and Richardson, 2018)](https://arxiv.org/abs/1808.06226) — language-independent tokenization from raw text; used by Llama 2 and Gemma.
- [The Llama 3 Herd of Models (2024)](https://arxiv.org/abs/2407.21783) — Section 3.2: the 128k tokenizer and its compression gain.
- [Scaling Laws with Vocabulary (Tao et al., 2024)](https://arxiv.org/abs/2407.13623) — why larger models deserve larger vocabularies.
- [Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs (Singh and Strouse, 2024)](https://arxiv.org/abs/2402.14903) — digit grouping direction changes arithmetic accuracy.
- [Language Model Tokenizers Introduce Unfairness Between Languages (Petrov et al., 2023)](https://arxiv.org/abs/2305.15425) — fertility and tokenization premiums across 200 languages.
- [Fishing for Magikarp (Land and Bartolo, 2024)](https://arxiv.org/abs/2405.05417) — detecting under-trained (glitch) tokens from model weights.
- [Byte Latent Transformer: Patches Scale Better Than Tokens (Pagnoni et al., 2024)](https://arxiv.org/abs/2412.09871) — entropy patching and FLOP-controlled byte-level scaling to 8B.
- [Dynamic Chunking for End-to-End Hierarchical Sequence Modeling (Hwang et al., 2025)](https://arxiv.org/abs/2507.07955) — H-Net: learned chunk boundaries.
- [SuperBPE: Space Travel for Language Models (Liu et al., 2025)](https://arxiv.org/abs/2503.13423) — superword tokens that cross whitespace.
- [Fast Byte Latent Transformer (Kallini et al., 2026)](https://arxiv.org/abs/2605.08044) — block-wise diffusion and self-speculation to fix slow byte-by-byte decoding.

## Key terms

- **Autoregressive model** — a model that factorizes $p(x_{1:T})$ as $\prod_t p(x_t \mid x_{<t})$ and predicts one token at a time.
- **Teacher forcing** — training with the true prefix as input at every position, which lets all positions train in parallel.
- **Cross-entropy loss** — the average negative log-probability of the true next token, in nats (natural log) or bits (log base 2).
- **Perplexity** — $e^{\text{loss}}$; the effective number of equally likely choices per token.
- **Bits-per-byte (BPB)** — total negative log-likelihood in bits divided by the number of UTF-8 bytes; comparable across tokenizers.
- **n-gram model** — a model that conditions only on the previous $n-1$ symbols, usually estimated from counts with smoothing.
- **Smoothing** — moving probability mass to unseen events so no observed sequence gets probability zero (add-one, Kneser-Ney).
- **Compression ratio** — average bytes (or characters) per token on a given dataset.
- **BPE** — Byte-Pair Encoding; grows a vocabulary by repeatedly merging the most frequent adjacent pair.
- **Byte-level BPE** — BPE whose base vocabulary is the 256 byte values, so any string is encodable without an unknown token.
- **WordPiece** — merge-based tokenizer that picks merges by likelihood gain; used by BERT.
- **Unigram tokenizer** — top-down tokenizer that prunes a large candidate vocabulary using a unigram LM and encodes with Viterbi.
- **SentencePiece** — library that implements BPE and Unigram on raw text, with whitespace as a symbol and byte fallback.
- **Pre-tokenization** — splitting text into chunks (usually with a regex) before BPE so that merges cannot cross chunk boundaries.
- **Special token** — a reserved id for control purposes (document end, chat roles, FIM, tools) that ordinary text must never produce.
- **Fertility** — average number of tokens per word (or per unit of text) in a language.
- **Glitch token** — a vocabulary entry that is rare in the model's training data, so its embedding is under-trained and triggers odd behaviour.
- **Token boundary bias** — distortion when a prompt ends mid-way through what would normally be one token (e.g. a trailing space).
- **Entropy patching** — BLT's method of starting a new byte patch where a small byte LM finds the next byte hard to predict.
- **Dynamic chunking** — H-Net's learned, differentiable method of choosing chunk boundaries inside the model.
- **Combining mark** — a Unicode character (category `\p{M}`, e.g. a Devanagari vowel sign) that attaches to the preceding letter; a regex that treats it as a non-letter splits words.
- **HAT** — hierarchical autoregressive transformer: a byte encoder pools each word into one vector for a large backbone, and a byte decoder predicts the next word's bytes.
