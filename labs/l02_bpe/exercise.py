"""
L02 exercise: train a byte-level BPE tokenizer.

Byte-pair encoding for subwords comes from Sennrich et al., 2016, "Neural
Machine Translation of Rare Words with Subword Units"
(https://arxiv.org/abs/1508.07909). Running it on UTF-8 bytes (a 256-symbol
base vocabulary, so no input is ever out of vocabulary) and splitting text
with a regex before merging comes from GPT-2 (Radford et al., 2019,
"Language Models are Unsupervised Multitask Learners"). The code layout
follows Karpathy's minbpe (https://github.com/karpathy/minbpe).

Fill in every function that raises ``NotImplementedError``. Run the tests with
``LAB_TARGET=exercise uv run pytest tests/labs/test_l02_bpe.py``.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

# GPT-2's split pattern, written for the stdlib ``re`` module, which has no
# ``\p{L}`` / ``\p{N}``. ``[^\W\d_]`` is "a Unicode letter", ``\d`` is "a Unicode
# digit", and ``(?:[^\s\w]|_)`` is "neither space, letter nor digit". One known
# gap: non-decimal numerals such as "²", "½" or "Ⅻ" are ``\p{N}`` but count as
# letters here. Use the third-party ``regex`` module for an exact copy.
# Original: 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
_SPLIT_RE = re.compile(GPT2_SPLIT_PATTERN)

Pair = tuple[int, int]


def pretokenize(text: str) -> list[str]:
    """
    Split text into chunks with the GPT-2 regex; merges never cross chunks.

    The split is lossless: ``"".join(pretokenize(t)) == t``.

    Parameters
    ----------
    text : str
        Input text.

    Returns
    -------
    list of str
        Chunks such as words with their leading space, numbers, punctuation runs.

    Examples
    --------
    >>> pretokenize("Hello world's 42!!")
    ['Hello', ' world', "'s", ' 42', '!!']
    """
    raise NotImplementedError("TODO: one call on the compiled _SPLIT_RE that returns all matches")


def get_pair_counts(seqs: Iterable[tuple[list[int], int]]) -> Counter[Pair]:
    """
    Count adjacent id pairs, weighting each sequence by its frequency.

    Parameters
    ----------
    seqs : iterable of (list of int, int)
        ``(ids, count)``: a chunk's current ids and how often the chunk occurs.

    Returns
    -------
    collections.Counter
        ``{(a, b): total count}``.

    Examples
    --------
    >>> dict(get_pair_counts([([1, 2, 1, 2], 1), ([1, 2], 3)]))
    {(1, 2): 5, (2, 1): 1}
    """
    raise NotImplementedError("TODO: for each (ids, n): counts[(ids[i], ids[i+1])] += n")


def merge(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """
    Replace every non-overlapping occurrence of ``pair`` with ``new_id``.

    Scans left to right, so ``[a, a, a]`` with pair ``(a, a)`` gives ``[new, a]``.

    Parameters
    ----------
    ids : list of int
        Token ids.
    pair : tuple of int
        The pair to replace.
    new_id : int
        The id of the merged token.

    Returns
    -------
    list of int
        A new list; ``ids`` is not modified.

    Examples
    --------
    >>> merge([1, 1, 1, 2], (1, 1), 9)
    [9, 1, 2]
    """
    raise NotImplementedError(
        "TODO: walk with index i; if ids[i:i+2] == pair emit new_id and skip 2, else emit ids[i]"
    )


class ByteBPETokenizer:
    """
    Byte-level BPE tokenizer with GPT-2 pre-tokenization and special tokens.

    Ids 0-255 are the raw bytes, ids ``256 .. vocab_size - 1`` are learned
    merges (in the order they were learned, which is also their priority),
    and special tokens come after that.

    Parameters
    ----------
    special_tokens : list of str, optional
        Strings such as ``"<|endoftext|>"`` that get one reserved id each and
        are never split or merged.

    Attributes
    ----------
    merges : dict
        ``{(a, b): new_id}`` in training order.
    vocab : dict
        ``{id: bytes}`` for every id, special tokens included.
    special_tokens : dict
        ``{str: id}``.

    Examples
    --------
    >>> tok = ByteBPETokenizer(special_tokens=["<|eot|>"])
    >>> tok.train("low lower lowest", vocab_size=260)
    >>> tok.encode("<|eot|>", allowed_special=True)
    [260]
    >>> tok.decode(tok.encode("lowest<|eot|>"))
    'lowest<|eot|>'
    """

    def __init__(self, special_tokens: list[str] | None = None) -> None:
        self.merges: dict[Pair, int] = {}
        self._special_names = list(special_tokens or [])
        self.special_tokens: dict[str, int] = {}
        self.vocab: dict[int, bytes] = {}
        self._build_vocab()

    def _build_vocab(self) -> None:
        """Rebuild ``vocab`` and special ids from ``merges``."""
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), new_id in self.merges.items():
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
        start = 256 + len(self.merges)
        self.special_tokens = {s: start + i for i, s in enumerate(self._special_names)}
        for s, i in self.special_tokens.items():
            self.vocab[i] = s.encode("utf-8")

    def train(self, text: str, vocab_size: int) -> None:
        """
        Learn ``vocab_size - 256`` merges from ``text``.

        Each step counts adjacent pairs inside pre-tokenized chunks, merges the
        most frequent pair into a new id, and repeats. Ties go to the
        smallest pair ``(a, b)``, so training is deterministic. Identical
        chunks are counted once and weighted by frequency, which makes this
        fast enough for a few MB of text. Special-token strings in ``text``
        are document borders: the text is split on them and they are dropped,
        so no merge spans two documents.

        Parameters
        ----------
        text : str
            Training corpus.
        vocab_size : int
            Size of the byte + merge vocabulary (special tokens not included).
            Must be at least 256.

        Notes
        -----
        1. Raise ``ValueError`` if ``vocab_size < 256``.
        2. Split ``text`` on the special-token strings and drop them:
           ``re.split("|".join(map(re.escape, names)), text)``. Do not
           replace them with a space; that invents a " word" chunk.
        3. A ``Counter`` over ``pretokenize(part)`` for every part gives each
           unique chunk and its count; turn each chunk into
           ``(list(chunk.encode("utf-8")), count)``.
        4. For ``new_id`` in ``256 .. vocab_size - 1``: count pairs with
           :func:`get_pair_counts`; stop early if there are none; pick the best
           pair (``min`` with key ``(-count, pair)`` gives "most frequent,
           then smallest pair"); store it in ``self.merges``; apply
           :func:`merge` to every chunk.
        5. Call ``self._build_vocab()`` at the end.
        """
        raise NotImplementedError(
            "TODO: count chunks, then loop: pair counts -> best pair -> store merge -> merge chunks"
        )

    def _encode_chunk(self, chunk: bytes) -> list[int]:
        """
        Apply learned merges to one chunk, lowest merge id first.

        Parameters
        ----------
        chunk : bytes
            UTF-8 bytes of one pre-tokenized chunk.

        Returns
        -------
        list of int
            Token ids.

        Notes
        -----
        Merges must be applied in the order they were learned, NOT left to
        right and NOT by how often they occur here. Loop: among the adjacent
        pairs in ``ids``, find the one with the smallest ``self.merges`` id
        (pairs not in ``self.merges`` count as infinity); if none is in
        ``self.merges`` stop; otherwise :func:`merge` it.
        """
        raise NotImplementedError(
            "TODO: repeatedly merge the adjacent pair with the LOWEST merge id; stop when none"
        )

    def encode(self, text: str, allowed_special: bool = False) -> list[int]:
        """
        Turn text into token ids.

        Parameters
        ----------
        text : str
            Input text.
        allowed_special : bool, optional
            If True, special-token strings in ``text`` become their single
            reserved id. If False (the default), they are encoded as ordinary
            text, so untrusted user input can never produce a control token.
            Pass True only for text your own code built, such as a chat
            template.

        Returns
        -------
        list of int
            Token ids.

        Notes
        -----
        If specials are allowed, split ``text`` with ``re.split`` on a
        capturing group of the escaped special strings (``re.escape``), longest
        first, so the specials stay in the result list. A part that is a special
        token becomes its id; every other part is pre-tokenized, and each
        chunk's UTF-8 bytes go through :meth:`_encode_chunk`.
        """
        raise NotImplementedError(
            "TODO: split on specials (if allowed), pretokenize the rest, _encode_chunk each chunk"
        )

    def decode(self, ids: Iterable[int]) -> str:
        """
        Turn token ids back into text.

        Bytes are joined first and decoded once, because one character can span
        several tokens. Invalid UTF-8 becomes U+FFFD.

        Parameters
        ----------
        ids : iterable of int
            Token ids.

        Returns
        -------
        str
            Decoded text.
        """
        raise NotImplementedError(
            "TODO: join self.vocab[i] bytes, then decode('utf-8', errors='replace') once"
        )


def compression_ratio(text: str, tokenizer: ByteBPETokenizer) -> float:
    """
    UTF-8 bytes per token: higher means the tokenizer compresses better.

    Parameters
    ----------
    text : str
        Evaluation text (ideally not the training text).
    tokenizer : ByteBPETokenizer
        Tokenizer to measure.

    Returns
    -------
    float
        ``len(text.encode()) / len(tokenizer.encode(text))``. Exactly 1.0
        for an untrained tokenizer.

    Examples
    --------
    >>> compression_ratio("héllo", ByteBPETokenizer())
    1.0
    """
    raise NotImplementedError("TODO: number of UTF-8 bytes divided by number of tokens")


if __name__ == "__main__":
    from pathlib import Path

    corpus = Path(__file__).read_text()
    for size in (256, 300, 400, 512):
        tok = ByteBPETokenizer()
        tok.train(corpus, vocab_size=size)
        print(f"vocab {size}: {compression_ratio(corpus, tok):.2f} bytes/token")
