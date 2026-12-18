"""L09 reference solution: SFT data with chat templates, loss masking and packing.

The pipeline turns a list of chat messages into training tensors:

1. :func:`render_chat` writes the conversation in a ChatML-style template
   (the format used by Qwen 2/2.5/3 and many open SFT mixes).
2. :func:`tokenize_with_labels` tokenizes it and sets ``labels = -100`` on every
   token the model should not learn to produce (system, user, role headers).
3. :func:`pack_sequences` concatenates examples into fixed-length rows with
   per-document position ids, and :func:`block_causal_mask` builds the
   document-aware attention mask, so packed examples cannot see each other.
4. :func:`sft_loss` is the next-token cross-entropy over the unmasked labels.

Labels here are aligned with ``input_ids`` (not shifted), the Hugging Face
convention: the loss shifts them by one position.
"""

from __future__ import annotations

import re

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
PAD = "<|pad|>"


class ByteTokenizer:
    """A byte-level tokenizer with a few special tokens (provided helper).

    Ids ``0..255`` are raw UTF-8 bytes. Special tokens get ids from 256 up.
    Special-token strings found in the text are encoded as one id each, the
    way real chat tokenizers treat ``<|im_start|>``.

    Examples
    --------
    >>> tok = ByteTokenizer()
    >>> tok.encode("<|im_start|>hi")
    [256, 104, 105]
    >>> tok.decode([256, 104, 105])
    '<|im_start|>hi'
    """

    def __init__(self) -> None:
        self.special = {IM_START: 256, IM_END: 257, PAD: 258}
        self.id_to_special = {v: k for k, v in self.special.items()}
        self.vocab_size = 256 + len(self.special)
        self.pad_id = self.special[PAD]
        self._split = re.compile("(" + "|".join(re.escape(s) for s in self.special) + ")")

    def encode(self, text: str) -> list[int]:
        """Encode text to ids, mapping special-token strings to single ids."""
        ids: list[int] = []
        for piece in self._split.split(text):
            if piece in self.special:
                ids.append(self.special[piece])
            else:
                ids.extend(piece.encode("utf-8"))
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode ids back to text."""
        out: list[str] = []
        buf = bytearray()
        for i in ids:
            if i in self.id_to_special:
                out.append(buf.decode("utf-8", errors="replace"))
                buf.clear()
                out.append(self.id_to_special[i])
            else:
                buf.append(i)
        out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)


def render_chat(messages: list[dict[str, str]], add_generation_prompt: bool = False) -> str:
    r"""Render messages with the ChatML template.

    Each message becomes ``<|im_start|>{role}\n{content}<|im_end|>\n``. With
    ``add_generation_prompt=True`` the string ends with ``<|im_start|>assistant\n``
    so a model continues as the assistant (used at inference, not in SFT).

    Parameters
    ----------
    messages : list[dict[str, str]]
        Each dict has ``"role"`` (``system``, ``user`` or ``assistant``) and ``"content"``.
    add_generation_prompt : bool
        Append the assistant header at the end.

    Returns
    -------
    str
        The rendered conversation.

    Examples
    --------
    >>> render_chat([{"role": "user", "content": "Hi"}], add_generation_prompt=True)
    '<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n'
    """
    text = "".join(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n" for m in messages)
    if add_generation_prompt:
        text += f"{IM_START}assistant\n"
    return text


def tokenize_with_labels(
    messages: list[dict[str, str]], tok: ByteTokenizer
) -> tuple[list[int], list[int]]:
    r"""Tokenize a conversation and build SFT labels that train on assistant tokens only.

    The assistant's content and its closing ``<|im_end|>`` are trained (so the
    model learns what to say and when to stop). Everything else gets
    ``IGNORE_INDEX``: system and user turns, every ``<|im_start|>role\n`` header,
    and the ``\n`` after ``<|im_end|>``. This is the "assistant-only loss"
    of Tulu 3 and TRL's ``assistant_only_loss``.

    Tokenizing message by message keeps the label boundaries exact; the
    concatenated ids equal ``tok.encode(render_chat(messages))``.

    Parameters
    ----------
    messages : list[dict[str, str]]
        The conversation.
    tok : ByteTokenizer
        Tokenizer.

    Returns
    -------
    tuple[list[int], list[int]]
        ``(input_ids, labels)``, same length; ``labels[i]`` is ``input_ids[i]`` or ``-100``.

    Examples
    --------
    >>> ids, labels = tokenize_with_labels(
    ...     [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
    ...     ByteTokenizer(),
    ... )
    >>> [x for x in labels if x != IGNORE_INDEX]  # "b" then <|im_end|>
    [98, 257]
    """
    input_ids: list[int] = []
    labels: list[int] = []
    for m in messages:
        header = tok.encode(f"{IM_START}{m['role']}\n")
        body = tok.encode(f"{m['content']}{IM_END}")
        tail = tok.encode("\n")
        trained = m["role"] == "assistant"
        input_ids += header + body + tail
        labels += [IGNORE_INDEX] * len(header)
        labels += body if trained else [IGNORE_INDEX] * len(body)
        labels += [IGNORE_INDEX] * len(tail)
    return input_ids, labels


def pack_sequences(
    examples: list[tuple[list[int], list[int]]], max_len: int, pad_id: int
) -> dict[str, torch.Tensor]:
    """Greedily pack examples into rows of length ``max_len``.

    Examples are placed in order; a new row starts when the next example does
    not fit. Examples longer than ``max_len`` are truncated. Per row:

    - ``position_ids`` restart at 0 at every document start, so each document
      sees the same positions as if it were alone (needed for RoPE).
    - ``doc_ids`` number the documents ``0, 1, ...``; padding gets ``-1``.
    - ``labels`` at each document's first token are set to ``-100``: with the
      one-step shift, that label would be predicted from the previous
      document's last token, a cross-document prediction.
    - padding has ``input_ids = pad_id``, ``labels = -100``, ``position_ids = 0``.

    Parameters
    ----------
    examples : list[tuple[list[int], list[int]]]
        ``(input_ids, labels)`` pairs, for example from :func:`tokenize_with_labels`.
    max_len : int
        Row length.
    pad_id : int
        Padding token id.

    Returns
    -------
    dict[str, torch.Tensor]
        ``input_ids``, ``labels``, ``position_ids``, ``doc_ids``; each ``(n_rows, max_len)``, int64.

    Examples
    --------
    >>> out = pack_sequences([([1, 2, 3], [1, 2, 3]), ([4, 5], [4, 5])], max_len=6, pad_id=0)
    >>> out["input_ids"].tolist(), out["position_ids"].tolist()
    ([[1, 2, 3, 4, 5, 0]], [[0, 1, 2, 0, 1, 0]])
    >>> out["labels"].tolist(), out["doc_ids"].tolist()
    ([[-100, 2, 3, -100, 5, -100]], [[0, 0, 0, 1, 1, -1]])
    """
    rows: list[list[tuple[list[int], list[int]]]] = []
    used = max_len  # forces a new row for the first example
    for ids, labels in examples:
        ids, labels = ids[:max_len], labels[:max_len]
        if used + len(ids) > max_len:
            rows.append([])
            used = 0
        rows[-1].append((ids, labels))
        used += len(ids)

    shape = (len(rows), max_len)
    out = {
        "input_ids": torch.full(shape, pad_id, dtype=torch.long),
        "labels": torch.full(shape, IGNORE_INDEX, dtype=torch.long),
        "position_ids": torch.zeros(shape, dtype=torch.long),
        "doc_ids": torch.full(shape, -1, dtype=torch.long),
    }
    for r, row in enumerate(rows):
        start = 0
        for d, (ids, labels) in enumerate(row):
            end = start + len(ids)
            out["input_ids"][r, start:end] = torch.tensor(ids)
            out["labels"][r, start:end] = torch.tensor(labels)
            out["labels"][r, start] = IGNORE_INDEX
            out["position_ids"][r, start:end] = torch.arange(len(ids))
            out["doc_ids"][r, start:end] = d
            start = end
    return out


def block_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Build a document-aware causal attention mask.

    Query ``i`` may attend key ``j`` when ``j <= i`` and both are in the same
    document. Padding (``doc_id = -1``) is treated as one more document, so
    every query attends at least itself and softmax never sees an empty row.

    Parameters
    ----------
    doc_ids : torch.Tensor
        Shape ``(batch, seq)``, from :func:`pack_sequences`.

    Returns
    -------
    torch.Tensor
        Bool, shape ``(batch, seq, seq)``, ``True`` = may attend.

    Examples
    --------
    >>> block_causal_mask(torch.tensor([[0, 0, 1]])).int().tolist()
    [[[1, 0, 0], [1, 1, 0], [0, 0, 1]]]
    """
    seq = doc_ids.shape[-1]
    causal = torch.ones(seq, seq, dtype=torch.bool, device=doc_ids.device).tril()
    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
    return same_doc & causal


def sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Next-token cross-entropy averaged over the tokens whose label is not ``-100``.

    Position ``t`` predicts ``labels[t + 1]``, so logits drop the last step and
    labels drop the first.

    Parameters
    ----------
    logits : torch.Tensor
        Shape ``(batch, seq, vocab)``.
    labels : torch.Tensor
        Shape ``(batch, seq)``, aligned with ``input_ids``.

    Returns
    -------
    torch.Tensor
        Scalar loss, mean over all trained tokens in the batch.
    """
    shift_logits = logits[:, :-1].flatten(0, 1)
    shift_labels = labels[:, 1:].flatten()
    return F.cross_entropy(shift_logits, shift_labels, ignore_index=IGNORE_INDEX)
