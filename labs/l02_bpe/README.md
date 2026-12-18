# L02 · Train a Byte-Level BPE Tokenizer

**Goal:** build the tokenizer type that GPT-2, GPT-4, Llama 3 and Qwen use: byte-level BPE with a regex pre-split and special tokens. Train it, encode and decode text without loss, and measure how much it compresses.

**Read first:** M05 (Language Modeling and Tokenization).

## Files

- `labs/l02_bpe/exercise.py` — your file. Fill in every function that raises `NotImplementedError`.
- `labs/l02_bpe/solution.py` — the reference.
- `tests/labs/test_l02_bpe.py` — the tests.

## Steps

1. **`pretokenize`.** Split text with the given GPT-2 regex (`GPT2_SPLIT_PATTERN`, already translated for Python's `re`). Merges never cross these chunk borders, so `" dog"` and `"dog."` share the token `" dog"`/`"dog"` instead of growing many variants.
2. **`get_pair_counts`.** Count adjacent id pairs, each chunk weighted by how often it occurs.
3. **`merge`.** Replace non-overlapping occurrences of a pair, left to right.
4. **`ByteBPETokenizer.train`.** Split the text on special tokens and drop them (they mark document borders). Start from 256 byte ids. Each round: count pairs, take the most frequent (ties: the smallest pair), give it the next id, apply it to every chunk. Then call `_build_vocab()`.
5. **`_encode_chunk`.** Apply merges in the order they were learned (lowest id first). This is the subtle part: left-to-right greedy merging gives different, wrong tokens.
6. **`encode` / `decode`.** Split out special tokens first (longest first) when `allowed_special=True`. The default is `False`: special-token strings in the text are encoded as plain text, so a user who types `<|endoftext|>` cannot inject a control token. Decode by joining bytes and decoding UTF-8 once.
7. **`compression_ratio`.** UTF-8 bytes per token.

## Run

```bash
uv run pytest tests/labs/test_l02_bpe.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l02_bpe.py   # your attempt
uv run python -m labs.l02_bpe.exercise                         # compression vs vocab size
```

The script trains on its own source file. Expect about 1.0, 1.5, 2.0 and 2.5 bytes/token for vocab sizes 256, 300, 400 and 512.

## Stretch goals

- Swap in the GPT-4 (`cl100k_base`) pattern: case-insensitive contractions, numbers split into groups of 1-3 digits, newlines handled apart. You need the third-party `regex` module for `\p{L}`, or translate it as in this lab. Compare compression on code and on numbers.
- Make training fast: update pair counts in place after each merge (only pairs next to the merged pair change) instead of recounting. Train on 10 MB of text.
- Compare your tokenizer with `tiktoken`'s `gpt2` encoding on the same text (install it in a scratch env, not in this project).
- Measure compression ratio for English, Chinese, Python code and Hindi. What does a low ratio mean for the cost of a token and for the context length?
