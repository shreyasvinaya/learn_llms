r"""L18 reference: a small pretraining run, end to end, offline by default.

The pipeline has the same parts as a frontier run, at toy size:

1. **Tokenizer.** Train the byte-level BPE from lab L02 on the corpus (or plug in your own).
2. **Shards.** Encode documents to ``uint16`` token ids, write ``.bin`` shards plus a JSON
   manifest, read them back with ``np.memmap``, and feed them through a deterministic,
   resumable batch loader.
3. **Model and loop.** The Llama-style GPT from lab L04, AdamW, warmup + cosine or WSD,
   gradient clipping, optional bf16 autocast on CUDA.
4. **Checkpoints.** Save model, optimizer, step, all RNG states and the loader state
   atomically. Resuming gives bit-identical losses and weights on CPU.
5. **Metrics.** Validation loss on a fixed set, tokens/s, and MFU against a measured peak.
6. **CLI.** ``uv run python -m labs.l18_pretrain_run.solution --steps 300 --device auto``.

References
----------
- Sennrich et al. 2016, "Neural Machine Translation of Rare Words with Subword Units",
  arXiv:1508.07909 (BPE; the byte-level variant is from GPT-2, see lab L02).
- Loshchilov & Hutter 2019, "Decoupled Weight Decay Regularization", arXiv:1711.05101.
- Loshchilov & Hutter 2017, "SGDR", arXiv:1608.03983 (cosine schedule).
- Hu et al. 2024, "MiniCPM", arXiv:2404.06395 (warmup-stable-decay schedule).
- Pascanu et al. 2013, "On the difficulty of training RNNs", arXiv:1211.5063 (clipping).
- Kaplan et al. 2020, "Scaling Laws for Neural Language Models", arXiv:2001.08361
  (``C ~ 6N`` training FLOPs per token).
- Chowdhery et al. 2022, "PaLM", arXiv:2204.02311, Appendix B (MFU, ``6N + 12LHQT``).
- Eldan & Li 2023, "TinyStories", arXiv:2305.07759 (the optional GPU dataset).
- ``np.memmap``: https://numpy.org/doc/stable/reference/generated/numpy.memmap.html
- ``os.replace`` (atomic rename): https://docs.python.org/3/library/os.html
- PyTorch reproducibility notes: https://docs.pytorch.org/docs/stable/notes/randomness.html
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch import Tensor, nn

from labs.l02_bpe.solution import ByteBPETokenizer
from labs.l04_tiny_gpt.solution import GPT, GPTConfig, cosine_lr, param_groups, wsd_lr

ROOT = Path(__file__).resolve().parents[2]
"""Repository root (the course Markdown lives in ``ROOT / "content"``)."""

EOT = "<|endoftext|>"
"""End-of-text special token placed after every document."""

TINYSTORIES_URLS = {
    "valid": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
    "TinyStoriesV2-GPT4-valid.txt",
    "train": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
    "TinyStoriesV2-GPT4-train.txt",
}
"""TinyStories V2 (GPT-4 stories) text files: ``valid`` is 22.5 MB, ``train`` is 2.2 GB."""

_PROBE = "The quick brown fox: 6ND = 1.2e24 FLOPs. über 日本語 def f(x): return x**2\n"


# =====================================================================================
# Given helpers: corpus, tokenizer plumbing, device
# =====================================================================================


class Tokenizer(Protocol):
    """What a tokenizer must provide to be used in this lab.

    ``encode`` and ``decode`` are required. The vocabulary size is read from a ``vocab``
    dict (``{id: bytes}``) or a ``vocab_size`` attribute. The end-of-text id is read from
    ``special_tokens[EOT]`` or an ``eot_id`` attribute. The L02 ``ByteBPETokenizer``
    satisfies all of this.
    """

    def encode(self, text: str) -> list[int]:
        """Turn text into token ids."""
        ...

    def decode(self, ids: Iterable[int]) -> str:
        """Turn token ids back into text."""
        ...


def load_course_corpus(root: Path = ROOT, max_bytes: int | None = None) -> list[str]:
    """Read the course lessons and split them into documents at ``## `` headings.

    Each lesson file has about 15 ``##`` sections, so the 1.8 MB corpus gives several
    hundred documents. That is enough to split train and validation *by document*.

    Parameters
    ----------
    root : Path
        Repository root; files are ``root/content/**/*.md`` in sorted order.
    max_bytes : int or None
        Stop after about this many UTF-8 bytes (whole documents only). ``None`` reads all.

    Returns
    -------
    list of str
        Non-empty documents in a fixed order.

    Examples
    --------
    >>> docs = load_course_corpus(max_bytes=20_000)
    >>> len(docs) > 5 and all(d.strip() for d in docs)
    True
    """
    docs: list[str] = []
    total = 0
    for path in sorted((root / "content").rglob("*.md")):
        current: list[str] = []
        sections: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
            if line.startswith("## ") and current:
                sections.append("".join(current))
                current = []
            current.append(line)
        sections.append("".join(current))
        for section in sections:
            section = section.strip()
            if not section:
                continue
            docs.append(section)
            total += len(section.encode("utf-8"))
            if max_bytes is not None and total >= max_bytes:
                return docs
    return docs


def download_tinystories(split: str, cache_dir: Path) -> Path:
    """Download a TinyStories V2 text file once (with ``urllib``) and return its path.

    The download goes to a temporary name first and is renamed when complete, so an
    interrupted download never leaves a truncated file behind.

    Parameters
    ----------
    split : str
        ``"valid"`` (22.5 MB) or ``"train"`` (2.2 GB).
    cache_dir : Path
        Directory to keep the file in.

    Returns
    -------
    Path
        Local path of the text file.
    """
    url = TINYSTORIES_URLS[split]
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / url.rsplit("/", 1)[-1]
    if not path.exists():
        tmp = path.with_name(path.name + ".part")
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    return path


def load_tinystories(path: Path, max_bytes: int | None = None) -> list[str]:
    """Split a TinyStories text file into stories at the ``<|endoftext|>`` marker.

    Parameters
    ----------
    path : Path
        File from :func:`download_tinystories`.
    max_bytes : int or None
        Read only the first ``max_bytes`` bytes (the last, cut story is dropped).

    Returns
    -------
    list of str
        Non-empty stories.
    """
    with open(path, "rb") as f:
        raw = f.read() if max_bytes is None else f.read(max_bytes)
    stories = raw.decode("utf-8", errors="replace").split(EOT)
    if max_bytes is not None and len(stories) > 1:
        stories = stories[:-1]
    return [s.strip() for s in stories if s.strip()]


def train_tokenizer(docs: Sequence[str], vocab_size: int, max_bytes: int) -> ByteBPETokenizer:
    """Train the L02 byte-level BPE on the first ``max_bytes`` characters of the corpus.

    Documents are joined with :data:`EOT`; L02 splits on special tokens, so no merge
    spans two documents. The pure-Python trainer takes about 1 s for 512 tokens on
    100 KB and about 7 s for 1024 tokens on 300 KB.

    Parameters
    ----------
    docs : sequence of str
        Training documents (use the train split only).
    vocab_size : int
        Byte + merge vocabulary size; the EOT token gets one more id.
    max_bytes : int
        Characters of joined text to train on.

    Returns
    -------
    ByteBPETokenizer
        Trained tokenizer with ``EOT`` as its only special token.
    """
    tok = ByteBPETokenizer(special_tokens=[EOT])
    tok.train(EOT.join(docs)[:max_bytes], vocab_size)
    return tok


def save_bpe(tok: ByteBPETokenizer, path: Path) -> None:
    """Save a trained L02 tokenizer as JSON (its merges in training order).

    Parameters
    ----------
    tok : ByteBPETokenizer
        Trained tokenizer.
    path : Path
        Output JSON file.
    """
    merges = [[a, b, i] for (a, b), i in tok.merges.items()]
    specials = sorted(tok.special_tokens, key=tok.special_tokens.__getitem__)
    path.write_text(json.dumps({"merges": merges, "special_tokens": specials}))


def load_bpe(path: Path) -> ByteBPETokenizer:
    """Load a tokenizer written by :func:`save_bpe`.

    Parameters
    ----------
    path : Path
        JSON file.

    Returns
    -------
    ByteBPETokenizer
        The same id mapping as the saved tokenizer.
    """
    data = json.loads(path.read_text())
    tok = ByteBPETokenizer(special_tokens=data["special_tokens"])
    tok.merges = {(a, b): i for a, b, i in data["merges"]}
    tok._build_vocab()
    return tok


def vocab_size_of(tok: Any) -> int:
    """Return the number of embedding rows a model needs for ``tok`` (largest id + 1).

    Parameters
    ----------
    tok : Tokenizer
        Has a ``vocab`` dict or a ``vocab_size`` attribute.

    Returns
    -------
    int
        Vocabulary size.

    Examples
    --------
    >>> tok = ByteBPETokenizer(special_tokens=[EOT])
    >>> vocab_size_of(tok)
    257
    """
    if hasattr(tok, "vocab"):
        return max(tok.vocab) + 1
    return int(tok.vocab_size)


def eot_id_of(tok: Any) -> int:
    """End-of-text id of ``tok``: ``special_tokens[EOT]`` or an ``eot_id`` attribute.

    Parameters
    ----------
    tok : Tokenizer
        The tokenizer.

    Returns
    -------
    int
        The id placed after every document.

    Examples
    --------
    >>> eot_id_of(ByteBPETokenizer(special_tokens=[EOT]))
    256
    """
    specials = getattr(tok, "special_tokens", None)
    if isinstance(specials, dict) and EOT in specials:
        return int(specials[EOT])
    if hasattr(tok, "eot_id"):
        return int(tok.eot_id)
    raise ValueError(f"tokenizer needs special_tokens[{EOT!r}] or an eot_id attribute")


def tokenizer_fingerprint(tok: Any) -> str:
    """Short hash that changes whenever the tokenizer's id mapping changes.

    Shards store it in their manifest, so a run never trains on ids from a different
    tokenizer by mistake. With a ``vocab`` dict the whole mapping is hashed; otherwise
    the encoding of a fixed probe string is.

    Parameters
    ----------
    tok : Tokenizer
        The tokenizer.

    Returns
    -------
    str
        16 hex characters of a SHA-256 digest.

    Examples
    --------
    >>> len(tokenizer_fingerprint(ByteBPETokenizer()))
    16
    """
    h = hashlib.sha256()
    if hasattr(tok, "vocab"):
        for i in sorted(tok.vocab):
            h.update(f"{i}:{tok.vocab[i].hex()};".encode())
    else:
        h.update(json.dumps([vocab_size_of(tok), tok.encode(_PROBE)]).encode())
    return h.hexdigest()[:16]


def pick_device(name: str = "auto") -> torch.device:
    """Return ``cuda`` if available, else ``mps``, else ``cpu`` (for ``"auto"``).

    Parameters
    ----------
    name : str
        ``"auto"`` or an explicit torch device string.

    Returns
    -------
    torch.device
        The device.

    Examples
    --------
    >>> pick_device("cpu")
    device(type='cpu')
    """
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync(device: torch.device) -> None:
    """Wait for queued kernels on ``device`` (needed for honest timing)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def measure_peak_flops(device: torch.device, n: int | None = None, iters: int = 10) -> float:
    """Measure achievable matmul FLOP/s with a timed ``n x n`` matmul (a GEMM burn-in).

    One ``n x n`` by ``n x n`` matmul costs ``2 n^3`` FLOPs (one multiply and one add per
    term). The dtype is bf16 on CUDA (what training uses) and fp32 elsewhere. This is an
    *achieved* peak, usually 60-90% of the spec sheet on a GPU, so MFU against it reads
    higher than MFU against the datasheet number. Node bring-up (lesson M22) runs the same
    test to find slow GPUs.

    Parameters
    ----------
    device : torch.device
        Device to measure.
    n : int or None
        Matrix size; default 4096 on GPU, 1024 on CPU.
    iters : int
        Timed repetitions (after 2 warmup runs).

    Returns
    -------
    float
        FLOP/s.

    Examples
    --------
    >>> measure_peak_flops(torch.device("cpu"), n=128, iters=2) > 0
    True
    """
    if n is None:
        n = 4096 if device.type in ("cuda", "mps") else 1024
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    gen = torch.Generator().manual_seed(0)
    a = torch.randn(n, n, generator=gen).to(device=device, dtype=dtype)
    b = torch.randn(n, n, generator=gen).to(device=device, dtype=dtype)
    for _ in range(2):
        a @ b
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    _sync(device)
    return 2 * n**3 * iters / (time.perf_counter() - t0)


# =====================================================================================
# Part 1-2: split, encode, shards, loader
# =====================================================================================


def split_documents(
    docs: Sequence[str], val_fraction: float, seed: int = 0
) -> tuple[list[str], list[str]]:
    """Split documents into train and validation sets, whole documents only.

    Each document goes to validation when a hash of ``(seed, text)`` falls below
    ``val_fraction``. A content hash has two good properties: exact duplicates always
    land on the same side (no train/val leakage through copies), and adding or
    reordering documents never moves the others.

    Parameters
    ----------
    docs : sequence of str
        Documents.
    val_fraction : float
        Expected fraction of documents in validation, in ``[0, 1)``.
    seed : int
        Changes which documents are picked.

    Returns
    -------
    tuple of list of str
        ``(train_docs, val_docs)``, each in the input order.

    Examples
    --------
    >>> train, val = split_documents([f"doc {i}" for i in range(1000)], 0.1)
    >>> len(train) + len(val), 50 < len(val) < 150
    (1000, True)
    """
    train: list[str] = []
    val: list[str] = []
    for doc in docs:
        digest = hashlib.sha256(f"{seed}\x00{doc}".encode()).digest()
        u = int.from_bytes(digest[:8], "big") / 2**64
        (val if u < val_fraction else train).append(doc)
    return train, val


def encode_documents(docs: Sequence[str], tok: Any, eot_id: int) -> np.ndarray:
    """Encode documents into one ``uint16`` array, with ``eot_id`` after each document.

    ``uint16`` halves the disk and memory cost of ``int32`` and holds ids up to 65,535
    (GPT-2's 50,257 fits; Llama 3's 128,256 does not and would need ``uint32``).

    Parameters
    ----------
    docs : sequence of str
        Documents.
    tok : Tokenizer
        Anything with ``encode(text) -> list[int]``.
    eot_id : int
        Separator id.

    Returns
    -------
    np.ndarray
        1-D ``uint16`` array of length ``sum(len(encode(d)) + 1)``.

    Raises
    ------
    ValueError
        If any id is outside ``[0, 65535]`` (a cast would silently wrap it).

    Examples
    --------
    >>> class Bytes:
    ...     def encode(self, text): return list(text.encode())
    >>> encode_documents(["hi", "a"], Bytes(), eot_id=256).tolist()
    [104, 105, 256, 97, 256]
    """
    ids: list[int] = []
    for doc in docs:
        ids.extend(tok.encode(doc))
        ids.append(eot_id)
    arr = np.asarray(ids, dtype=np.int64)
    if arr.size and (arr.min() < 0 or arr.max() > np.iinfo(np.uint16).max):
        raise ValueError("token id does not fit in uint16; use a smaller vocab or uint32")
    return arr.astype(np.uint16)


def write_shards(
    tokens: np.ndarray, out_dir: Path, shard_size: int, name: str, tokenizer_hash: str
) -> Path:
    """Write ``tokens`` as raw ``uint16`` shards plus a JSON manifest.

    Files: ``out_dir/{name}_00000.bin``, ``{name}_00001.bin``, ... (each at most
    ``shard_size`` tokens, written with ``ndarray.tofile``), and ``out_dir/{name}.json``::

        {"name": ..., "dtype": "uint16", "tokenizer_hash": ..., "total_tokens": ...,
         "shards": [{"file": "train_00000.bin", "tokens": 1000}, ...]}

    Parameters
    ----------
    tokens : np.ndarray
        1-D ``uint16`` ids.
    out_dir : Path
        Output directory (created if missing).
    shard_size : int
        Maximum tokens per shard.
    name : str
        Prefix, such as ``"train"`` or ``"val"``.
    tokenizer_hash : str
        From :func:`tokenizer_fingerprint`.

    Returns
    -------
    Path
        Path of the manifest JSON.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens = np.asarray(tokens, dtype=np.uint16)
    shards = []
    for i, start in enumerate(range(0, len(tokens), shard_size)):
        chunk = tokens[start : start + shard_size]
        fname = f"{name}_{i:05d}.bin"
        chunk.tofile(out_dir / fname)
        shards.append({"file": fname, "tokens": int(len(chunk))})
    manifest = {
        "name": name,
        "dtype": "uint16",
        "tokenizer_hash": tokenizer_hash,
        "total_tokens": int(len(tokens)),
        "shards": shards,
    }
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(manifest, indent=2))
    return path


def read_shards(manifest_path: Path, expected_hash: str | None = None) -> list[np.ndarray]:
    """Open every shard listed in a manifest as a read-only ``np.memmap``.

    A memmap maps the file into memory; pages are read from disk only when touched, so
    a 1 TB token set costs no RAM until you index it.

    Parameters
    ----------
    manifest_path : Path
        Manifest written by :func:`write_shards`.
    expected_hash : str or None
        If given, must equal the manifest's ``tokenizer_hash``.

    Returns
    -------
    list of np.ndarray
        One ``np.memmap`` of ``uint16`` per shard.

    Raises
    ------
    ValueError
        On a tokenizer-hash mismatch, or a shard whose size differs from the manifest.
    """
    manifest = json.loads(Path(manifest_path).read_text())
    if expected_hash is not None and manifest["tokenizer_hash"] != expected_hash:
        raise ValueError(
            f"shards were made with tokenizer {manifest['tokenizer_hash']}, not {expected_hash}"
        )
    out = []
    for shard in manifest["shards"]:
        mm = np.memmap(Path(manifest_path).parent / shard["file"], dtype=np.uint16, mode="r")
        if len(mm) != shard["tokens"]:
            raise ValueError(f"{shard['file']}: {len(mm)} tokens, manifest says {shard['tokens']}")
        out.append(mm)
    return out


class ShardLoader:
    """Deterministic, resumable batches of ``(x, y)`` windows from token shards.

    The data is cut into non-overlapping windows of ``seq_len + 1`` tokens (stride
    ``seq_len``; windows never cross a shard border). Each epoch visits every window
    once in a fresh random order drawn from ``self.rng``. A partial last batch is
    dropped and the next epoch starts.

    :meth:`state_dict` / :meth:`load_state_dict` capture the stream position, so a
    loader restored from a checkpoint yields exactly the batches the original would
    have yielded next. Here the state is ``(epoch, position, rng state at the start of
    the epoch)``: the epoch's order is re-drawn from that RNG state on load, so the
    state stays a few hundred bytes even for billions of windows.

    Parameters
    ----------
    shards : sequence of np.ndarray
        1-D token arrays (memmaps or in-memory).
    batch_size : int
        Windows per batch ``B``.
    seq_len : int
        Tokens per input row ``T``.
    seed : int
        Seed of the shuffling RNG.

    Examples
    --------
    >>> loader = ShardLoader([np.arange(100, dtype=np.uint16)], batch_size=2, seq_len=8)
    >>> x, y = loader.next_batch()
    >>> x.shape, bool((x[:, 1:] == y[:, :-1]).all())
    (torch.Size([2, 8]), True)
    """

    def __init__(
        self, shards: Sequence[np.ndarray], batch_size: int, seq_len: int, seed: int = 0
    ) -> None:
        self.shards = list(shards)
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.seed = seed
        self.windows = np.array(
            [
                (i, s)
                for i, shard in enumerate(self.shards)
                for s in range(0, len(shard) - seq_len, seq_len)
            ],
            dtype=np.int64,
        ).reshape(-1, 2)
        if len(self.windows) < batch_size:
            raise ValueError(f"only {len(self.windows)} windows for batch size {batch_size}")
        self.rng = np.random.default_rng(seed)
        self.epoch = 0
        self.position = 0
        self._order: np.ndarray | None = None
        self._epoch_rng_state: dict[str, Any] | None = None

    def _start_epoch(self) -> None:
        """Remember the RNG state, then draw this epoch's window order from it."""
        self._epoch_rng_state = dict(self.rng.bit_generator.state)
        self._order = self.rng.permutation(len(self.windows))
        self.position = 0

    def next_batch(self) -> tuple[Tensor, Tensor]:
        """Return the next batch.

        Returns
        -------
        tuple of Tensor
            ``(x, y)``, int64, shape ``(B, T)``; ``y`` is ``x`` shifted left by one token.
        """
        if self._order is None:
            self._start_epoch()
        elif self.position + self.batch_size > len(self.windows):
            self.epoch += 1
            self._start_epoch()
        assert self._order is not None
        idx = self._order[self.position : self.position + self.batch_size]
        self.position += self.batch_size
        rows = [self.shards[i][s : s + self.seq_len + 1] for i, s in self.windows[idx]]
        data = torch.from_numpy(np.stack(rows).astype(np.int64))
        return data[:, :-1].contiguous(), data[:, 1:].contiguous()

    def state_dict(self) -> dict[str, Any]:
        """Return everything needed to continue the batch stream exactly.

        Returns
        -------
        dict
            Picklable state.
        """
        return {
            "seed": self.seed,
            "epoch": self.epoch,
            "position": self.position,
            "epoch_rng_state": self._epoch_rng_state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a state from :meth:`state_dict` (on a loader over the same shards).

        Parameters
        ----------
        state : dict
            Output of :meth:`state_dict`.
        """
        self.seed = state["seed"]
        self.rng = np.random.default_rng(self.seed)
        self.epoch = state["epoch"]
        self.position = 0
        self._order = None
        self._epoch_rng_state = None
        if state["epoch_rng_state"] is not None:
            self.rng.bit_generator.state = state["epoch_rng_state"]
            self._start_epoch()
            self.position = state["position"]


def fixed_val_batches(
    tokens: np.ndarray, batch_size: int, seq_len: int, n_batches: int
) -> list[tuple[Tensor, Tensor]]:
    """Build a fixed validation set: evenly spaced windows over the validation tokens.

    The same windows are used at every evaluation, so the curve shows the model
    changing, not the sample changing.

    Parameters
    ----------
    tokens : np.ndarray
        1-D validation ids.
    batch_size : int
        Rows per batch.
    seq_len : int
        Tokens per row.
    n_batches : int
        Number of batches.

    Returns
    -------
    list of tuple of Tensor
        ``[(x, y), ...]`` with int64 tensors of shape ``(batch_size, seq_len)``.

    Examples
    --------
    >>> batches = fixed_val_batches(np.arange(200, dtype=np.uint16), 4, 16, 2)
    >>> len(batches), batches[0][0].shape
    (2, torch.Size([4, 16]))
    """
    if len(tokens) <= seq_len + 1:
        raise ValueError("validation set is shorter than one window")
    starts = np.linspace(0, len(tokens) - seq_len - 1, batch_size * n_batches).astype(np.int64)
    rows = np.stack([np.asarray(tokens[s : s + seq_len + 1]) for s in starts]).astype(np.int64)
    data = torch.from_numpy(rows).view(n_batches, batch_size, seq_len + 1)
    return [(b[:, :-1].contiguous(), b[:, 1:].contiguous()) for b in data]


# =====================================================================================
# Part 3: training
# =====================================================================================


@dataclass
class TrainConfig:
    """Optimization settings.

    Parameters
    ----------
    steps : int
        Total optimizer steps (the schedule ends here).
    max_lr, min_lr : float
        Peak and final learning rate.
    warmup : int
        Linear warmup steps.
    schedule : str
        ``"cosine"`` or ``"wsd"``.
    weight_decay : float
        AdamW decoupled weight decay on matrices.
    max_grad_norm : float
        Global gradient-norm clip.
    eval_every : int
        Evaluate every this many steps (0 = never).
    ckpt_every : int
        Save a checkpoint every this many steps (0 = never).
    bf16 : bool
        Use bf16 autocast (only takes effect on CUDA).
    """

    steps: int = 200
    max_lr: float = 3e-3
    min_lr: float = 3e-4
    warmup: int = 20
    schedule: str = "cosine"
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    eval_every: int = 50
    ckpt_every: int = 0
    bf16: bool = False


@dataclass
class History:
    """What a training run records.

    Parameters
    ----------
    train_losses : list of float
        One training loss per step.
    grad_norms : list of float
        Global gradient norm per step, before clipping.
    val_losses : list of tuple
        ``(step, loss)`` pairs; ``step`` counts optimizer steps done before the eval.
    tokens : int
        Training tokens processed.
    train_seconds : float
        Wall time spent in training steps (evals and checkpoints excluded).
    """

    train_losses: list[float] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    val_losses: list[tuple[int, float]] = field(default_factory=list)
    tokens: int = 0
    train_seconds: float = 0.0

    @property
    def tokens_per_s(self) -> float:
        """Training throughput in tokens per second."""
        return self.tokens / self.train_seconds if self.train_seconds > 0 else 0.0


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Learning rate for ``step`` from the L04 cosine or WSD schedule.

    Parameters
    ----------
    step : int
        Optimizer step, starting at 0.
    cfg : TrainConfig
        Schedule settings.

    Returns
    -------
    float
        Learning rate.

    Examples
    --------
    >>> lr_at(0, TrainConfig(max_lr=1.0, warmup=10))
    0.1
    """
    fn = cosine_lr if cfg.schedule == "cosine" else wsd_lr
    return fn(step, cfg.max_lr, cfg.min_lr, cfg.warmup, cfg.steps)


def make_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.AdamW:
    """AdamW with ``betas=(0.9, 0.95)``, decay on matrices only (L04 ``param_groups``).

    Parameters
    ----------
    model : nn.Module
        The model.
    cfg : TrainConfig
        Uses ``max_lr`` and ``weight_decay``.

    Returns
    -------
    torch.optim.AdamW
        The optimizer.
    """
    return torch.optim.AdamW(
        param_groups(model, cfg.weight_decay), lr=cfg.max_lr, betas=(0.9, 0.95), eps=1e-8
    )


def train_step(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    x: Tensor,
    y: Tensor,
    step: int,
    cfg: TrainConfig,
) -> tuple[float, float]:
    """Run one optimizer step: set the LR, forward, backward, clip, update.

    The forward pass runs under bf16 autocast when ``cfg.bf16`` is set and ``x`` is on
    CUDA (https://docs.pytorch.org/docs/stable/amp.html). bf16 has fp32's exponent
    range, so no loss scaling is needed.

    Parameters
    ----------
    model : nn.Module
        Returns ``(logits, loss)`` from ``model(x, y)``.
    opt : torch.optim.Optimizer
        Optimizer; every param group gets ``lr_at(step, cfg)``.
    x, y : Tensor
        Inputs and next-token targets, shape ``(B, T)``, on the model's device.
    step : int
        0-based optimizer step (sets the LR).
    cfg : TrainConfig
        Settings.

    Returns
    -------
    tuple of float
        ``(loss, grad_norm)``: the loss before the update and the global gradient norm
        before clipping.
    """
    lr = lr_at(step, cfg)
    for group in opt.param_groups:
        group["lr"] = lr
    use_bf16 = cfg.bf16 and x.device.type == "cuda"
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_bf16):
        _, loss = model(x, y)
    assert loss is not None
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
    opt.step()
    return loss.item(), norm.item()


@torch.no_grad()
def evaluate(
    model: nn.Module, batches: Sequence[tuple[Tensor, Tensor]], bf16: bool = False
) -> float:
    """Mean loss over fixed validation batches, without changing the model.

    Parameters
    ----------
    model : nn.Module
        Returns ``(logits, loss)`` from ``model(x, y)``.
    batches : sequence of tuple of Tensor
        Equal-size ``(x, y)`` batches (moved to the model's device here).
    bf16 : bool
        Use bf16 autocast on CUDA.

    Returns
    -------
    float
        Mean per-token cross-entropy in nats.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    use_bf16 = bf16 and device.type == "cuda"
    total = 0.0
    for x, y in batches:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            _, loss = model(x.to(device), y.to(device))
        assert loss is not None
        total += loss.item()
    model.train(was_training)
    return total / len(batches)


def train(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    loader: ShardLoader,
    val_batches: Sequence[tuple[Tensor, Tensor]],
    cfg: TrainConfig,
    start_step: int = 0,
    end_step: int | None = None,
    ckpt_path: Path | None = None,
    history: History | None = None,
    log: Callable[[str], None] | None = None,
) -> History:
    """Train from ``start_step`` up to (not including) ``end_step``.

    Per step: take the next loader batch, move it to the model's device, call
    :func:`train_step`, record loss, gradient norm, tokens and step time. With
    ``cfg.eval_every > 0`` it evaluates before the first step of a fresh run (step 0),
    after every ``eval_every`` steps, and after the last step of the schedule. With
    ``ckpt_path`` and ``cfg.ckpt_every > 0`` it saves a checkpoint (with the history so
    far in ``extra``) after every ``ckpt_every`` steps.

    Parameters
    ----------
    model : nn.Module
        Model (already on its device).
    opt : torch.optim.Optimizer
        Optimizer.
    loader : ShardLoader
        Training batches.
    val_batches : sequence of tuple of Tensor
        Fixed validation set (may be empty when ``eval_every == 0``).
    cfg : TrainConfig
        Settings.
    start_step : int
        First step to run (the step returned by :func:`load_checkpoint` on resume).
    end_step : int or None
        Stop before this step; ``None`` means ``cfg.steps``.
    ckpt_path : Path or None
        Where to save periodic checkpoints.
    history : History or None
        History to append to (from a checkpoint); a new one if ``None``.
    log : callable or None
        Called with one progress line per evaluation.

    Returns
    -------
    History
        The (appended) history.
    """
    history = history if history is not None else History()
    end = cfg.steps if end_step is None else end_step
    device = next(model.parameters()).device
    model.train()

    def do_eval(step: int) -> None:
        loss = evaluate(model, val_batches, cfg.bf16)
        history.val_losses.append((step, loss))
        if log is not None:
            train_loss = f"{history.train_losses[-1]:.3f}" if history.train_losses else "  -  "
            log(
                f"step {step:5d} | train {train_loss} | val {loss:.3f} | "
                f"lr {lr_at(max(step - 1, 0), cfg):.2e} | {history.tokens_per_s:,.0f} tok/s"
            )

    if start_step == 0 and cfg.eval_every > 0 and end > 0:
        do_eval(0)
    for step in range(start_step, end):
        t0 = time.perf_counter()
        x, y = loader.next_batch()
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        loss, norm = train_step(model, opt, x, y, step, cfg)  # .item() syncs the device
        history.train_seconds += time.perf_counter() - t0
        history.train_losses.append(loss)
        history.grad_norms.append(norm)
        history.tokens += x.numel()
        done = step + 1
        if cfg.eval_every > 0 and (done % cfg.eval_every == 0 or done == cfg.steps):
            do_eval(done)
        if ckpt_path is not None and cfg.ckpt_every > 0 and done % cfg.ckpt_every == 0:
            save_checkpoint(ckpt_path, model, opt, done, loader, {"history": asdict(history)})
    return history


# =====================================================================================
# Part 4: checkpoints
# =====================================================================================


def save_checkpoint(
    path: Path,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    step: int,
    loader: ShardLoader,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save everything needed to resume bit-exactly, atomically.

    Saved: model and optimizer state dicts, ``step`` (the LR schedule is a function of
    it), the loader state, and the Python, NumPy, torch CPU (and CUDA) RNG states. The
    file is written to ``path.tmp``, flushed to disk, then renamed over ``path`` with
    ``os.replace``, which is atomic: a crash leaves either the old or the new
    checkpoint, never half a file.

    Parameters
    ----------
    path : Path
        Checkpoint file.
    model : nn.Module
        Model.
    opt : torch.optim.Optimizer
        Optimizer (holds AdamW's moment estimates).
    step : int
        Optimizer steps done.
    loader : ShardLoader
        Training loader.
    extra : dict or None
        Anything else to keep (history, config).
    """
    path = Path(path)
    state = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "step": step,
        "loader": loader.state_dict(),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "extra": extra or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def load_checkpoint(
    path: Path, model: nn.Module, opt: torch.optim.Optimizer, loader: ShardLoader
) -> tuple[int, dict[str, Any]]:
    """Restore a checkpoint from :func:`save_checkpoint` into existing objects.

    ``weights_only=False`` is needed because the file holds RNG and loader states, not
    only tensors; only load checkpoints you wrote yourself
    (https://docs.pytorch.org/docs/stable/notes/serialization.html).

    Parameters
    ----------
    path : Path
        Checkpoint file.
    model : nn.Module
        Model with the same architecture (on any device).
    opt : torch.optim.Optimizer
        Optimizer over ``model``'s parameters.
    loader : ShardLoader
        Loader over the same shards.

    Returns
    -------
    tuple
        ``(step, extra)``: steps already done, and the ``extra`` dict.
    """
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    loader.load_state_dict(state["loader"])
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    return int(state["step"]), state["extra"]


# =====================================================================================
# Part 5: metrics
# =====================================================================================


def matmul_params(model: nn.Module) -> int:
    """Count the parameters that take part in a matmul for every token: ``N`` in ``6N``.

    These are the weights of the ``nn.Linear`` layers, each counted once (a tied LM head
    is the embedding matrix and counts once). The input embedding is a table lookup, not
    a matmul, so an untied embedding does not count. Norm gains are elementwise and do
    not count either.

    Parameters
    ----------
    model : nn.Module
        The model.

    Returns
    -------
    int
        Number of matmul parameters.

    Examples
    --------
    >>> matmul_params(nn.Sequential(nn.Embedding(10, 4), nn.Linear(4, 3)))
    15
    """
    seen: dict[int, int] = {}
    for m in model.modules():
        if isinstance(m, nn.Linear):
            seen[id(m.weight)] = m.weight.numel()
            if m.bias is not None:
                seen[id(m.bias)] = m.bias.numel()
    return sum(seen.values())


def flops_per_token(
    n_params: int,
    n_layers: int,
    n_heads: int,
    head_dim: int,
    seq_len: int,
    include_attention: bool = True,
) -> float:
    """Training FLOPs per token, PaLM convention: ``6N + 12 L H Q T``.

    ``6N``: each matmul parameter costs 2 FLOPs forward (multiply + add) and 4 backward
    (gradient for the input and for the weight). Attention adds two matmuls per layer
    that have no parameters, ``Q K^T`` and ``P V``: ``2 * 2 H Q T`` FLOPs forward per
    token per layer, times 3 for forward + backward, so ``12 L H Q T``. This counts the
    full ``T x T`` score matrix (causal kernels skip about half), as PaLM Appendix B and
    nanoGPT do. Kaplan et al. count only ``Q K^T`` (``6 L T d_attn``), half this term;
    lesson M12 quotes that form. Model FLOPs exclude activation recomputation.

    Parameters
    ----------
    n_params : int
        Matmul parameters ``N`` (see :func:`matmul_params`).
    n_layers : int
        Layers ``L``.
    n_heads : int
        Query heads ``H``.
    head_dim : int
        Head dimension ``Q``.
    seq_len : int
        Training context length ``T``.
    include_attention : bool
        If False, return ``6N`` only.

    Returns
    -------
    float
        FLOPs per training token.

    Examples
    --------
    >>> flops_per_token(1_000_000, 2, 4, 16, 64, include_attention=False)
    6000000.0
    """
    flops = 6.0 * n_params
    if include_attention:
        flops += 12.0 * n_layers * n_heads * head_dim * seq_len
    return flops


def mfu(tokens_per_s: float, flops_per_tok: float, peak_flops: float) -> float:
    """Model FLOPs utilization: achieved model FLOP/s divided by peak FLOP/s.

    Parameters
    ----------
    tokens_per_s : float
        Training throughput.
    flops_per_tok : float
        From :func:`flops_per_token`.
    peak_flops : float
        Peak FLOP/s of the device(s): spec sheet or :func:`measure_peak_flops`.

    Returns
    -------
    float
        A fraction (0.4 means 40%).

    Examples
    --------
    >>> mfu(1000.0, 6e9, 1e14)
    0.06
    """
    return tokens_per_s * flops_per_tok / peak_flops


# =====================================================================================
# Part 6: the run and the CLI
# =====================================================================================


@dataclass
class RunConfig:
    """Everything one run needs. Defaults: a few-minute CPU run on the course text.

    Parameters
    ----------
    dataset : str
        ``"course"`` (offline, the lesson Markdown) or ``"tinystories"`` (downloads).
    tinystories_split : str
        ``"valid"`` (22.5 MB) or ``"train"`` (2.2 GB).
    out_dir : str
        Where tokenizer, shards and checkpoint go.
    max_bytes : int or None
        Corpus size cap in bytes (``None`` = all).
    val_fraction : float
        Fraction of documents held out for validation.
    vocab_size : int
        BPE vocabulary (bytes + merges).
    tokenizer_bytes : int
        Characters of training text used to train the BPE.
    d_model, n_layers, n_heads, n_kv_heads, ffn_hidden : int
        Model shape (L04 ``GPTConfig``).
    seq_len, batch_size : int
        Tokens per row and rows per step.
    steps, warmup : int
        Schedule length and warmup.
    max_lr, min_lr, weight_decay, max_grad_norm : float
        Optimizer settings.
    schedule : str
        ``"cosine"`` or ``"wsd"``.
    eval_every, eval_batches, ckpt_every : int
        Evaluation and checkpoint cadence.
    resume : bool
        Continue from ``out_dir/ckpt.pt`` if it exists.
    stop_after : int or None
        Stop after this step *without* a final checkpoint, to simulate a crash.
    device : str
        ``"auto"``, ``"cpu"``, ``"cuda"`` or ``"mps"``.
    bf16 : bool
        bf16 autocast on CUDA.
    peak_flops : float or None
        Peak FLOP/s for MFU; measured with a timed matmul if ``None``.
    seed : int
        Seed for init, split and loader.
    """

    dataset: str = "course"
    tinystories_split: str = "valid"
    out_dir: str = "runs/l18"
    max_bytes: int | None = None
    val_fraction: float = 0.1
    vocab_size: int = 1024
    tokenizer_bytes: int = 300_000
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    ffn_hidden: int = 344
    seq_len: int = 128
    batch_size: int = 16
    steps: int = 300
    warmup: int = 30
    max_lr: float = 3e-3
    min_lr: float = 3e-4
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    schedule: str = "cosine"
    eval_every: int = 50
    eval_batches: int = 8
    ckpt_every: int = 100
    resume: bool = True
    stop_after: int | None = None
    device: str = "auto"
    bf16: bool = True
    peak_flops: float | None = None
    seed: int = 0


@dataclass
class RunResult:
    """Output of :func:`run`.

    Parameters
    ----------
    model : GPT
        Trained model.
    history : History
        Full history (including steps done before a resume).
    summary : dict
        Headline numbers: parameters, tokens, losses, tokens/s, MFU, and ``goodput``
        (training time / wall time of this process).
    """

    model: GPT
    history: History
    summary: dict[str, Any]


def _prepare_data(
    cfg: RunConfig, out: Path, tokenizer: Any | None
) -> tuple[Any, list[np.ndarray], list[np.ndarray]]:
    """Load the corpus, get a tokenizer and write (or reuse) the shards."""
    data_key = {
        k: getattr(cfg, k)
        for k in ("dataset", "tinystories_split", "max_bytes", "val_fraction", "seed")
    }
    data_key["tokenizer"] = (
        type(tokenizer).__name__ if tokenizer is not None else [cfg.vocab_size, cfg.tokenizer_bytes]
    )
    meta_path, tok_path = out / "data_key.json", out / "tokenizer.json"
    reuse = meta_path.exists() and json.loads(meta_path.read_text()) == data_key
    if tokenizer is None and reuse and tok_path.exists():
        tokenizer = load_bpe(tok_path)
    if tokenizer is not None and reuse and (out / "train.json").exists():
        fp = tokenizer_fingerprint(tokenizer)
        return tokenizer, read_shards(out / "train.json", fp), read_shards(out / "val.json", fp)

    if cfg.dataset == "course":
        docs = load_course_corpus(max_bytes=cfg.max_bytes)
    elif cfg.dataset == "tinystories":
        path = download_tinystories(cfg.tinystories_split, out.parent / "_downloads")
        docs = load_tinystories(path, cfg.max_bytes)
    else:
        raise ValueError(f"unknown dataset {cfg.dataset!r}")
    train_docs, val_docs = split_documents(docs, cfg.val_fraction, cfg.seed)
    if not val_docs:
        raise ValueError("validation split is empty; raise val_fraction or max_bytes")
    if tokenizer is None:
        t0 = time.perf_counter()
        tokenizer = train_tokenizer(train_docs, cfg.vocab_size, cfg.tokenizer_bytes)
        print(f"trained BPE ({cfg.vocab_size}) in {time.perf_counter() - t0:.1f} s")
        save_bpe(tokenizer, tok_path)
    fp = tokenizer_fingerprint(tokenizer)
    eot = eot_id_of(tokenizer)
    shard_size = 1 << 22  # 4M tokens = 8 MB per shard
    t0 = time.perf_counter()
    train_ids = encode_documents(train_docs, tokenizer, eot)
    val_ids = encode_documents(val_docs, tokenizer, eot)
    train_m = write_shards(train_ids, out, shard_size, "train", fp)
    val_m = write_shards(val_ids, out, shard_size, "val", fp)
    print(f"encoded {len(train_docs)} + {len(val_docs)} docs in {time.perf_counter() - t0:.1f} s")
    meta_path.write_text(json.dumps(data_key))
    return tokenizer, read_shards(train_m, fp), read_shards(val_m, fp)


def run(
    cfg: RunConfig, tokenizer: Any | None = None, log: Callable[[str], None] | None = print
) -> RunResult:
    """Run the whole pipeline: data, tokenizer, shards, model, training, metrics.

    With ``cfg.resume`` and an existing ``out_dir/ckpt.pt`` it reuses the tokenizer and
    shards and continues from the checkpoint, the way a cluster job restarts after a
    failure (lesson M22).

    Parameters
    ----------
    cfg : RunConfig
        Run settings.
    tokenizer : Tokenizer or None
        Your own tokenizer; ``None`` trains the L02 BPE.
    log : callable or None
        Progress printer.

    Returns
    -------
    RunResult
        Model, history and summary.
    """
    wall0 = time.perf_counter()
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(cfg.device)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    tokenizer, train_shards, val_shards = _prepare_data(cfg, out, tokenizer)
    val_tokens = np.concatenate([np.asarray(s) for s in val_shards])
    n_val = max(1, min(cfg.eval_batches, (len(val_tokens) - 1) // (cfg.seq_len * cfg.batch_size)))
    val_batches = fixed_val_batches(val_tokens, cfg.batch_size, cfg.seq_len, n_val)
    loader = ShardLoader(train_shards, cfg.batch_size, cfg.seq_len, seed=cfg.seed)

    gcfg = GPTConfig(
        vocab_size=vocab_size_of(tokenizer),
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        ffn_hidden=cfg.ffn_hidden,
        max_seq_len=cfg.seq_len,
    )
    model = GPT(gcfg).to(device)
    tcfg = TrainConfig(
        steps=cfg.steps,
        max_lr=cfg.max_lr,
        min_lr=cfg.min_lr,
        warmup=cfg.warmup,
        schedule=cfg.schedule,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        eval_every=cfg.eval_every,
        ckpt_every=cfg.ckpt_every,
        bf16=cfg.bf16,
    )
    if tcfg.bf16 and device.type == "cuda" and not torch.cuda.is_bf16_supported(False):
        tcfg.bf16 = False  # e.g. a T4: no native bf16, and fp16 would need loss scaling
        if log is not None:
            log("this GPU has no native bf16; training in fp32")
    opt = make_optimizer(model, tcfg)
    ckpt = out / "ckpt.pt"
    start, history = 0, History()
    if cfg.resume and ckpt.exists():
        start, extra = load_checkpoint(ckpt, model, opt, loader)
        history = History(**extra["history"])
        if log is not None:
            log(f"resumed from {ckpt} at step {start}")
    session_train_s0 = history.train_seconds  # history may hold time from before a restart

    n_mm = matmul_params(model)
    fpt = flops_per_token(n_mm, cfg.n_layers, cfg.n_heads, cfg.d_model // cfg.n_heads, cfg.seq_len)
    if log is not None:
        total = sum(p.numel() for p in model.parameters())
        log(
            f"device {device} | {total:,} params ({n_mm:,} in matmuls) | "
            f"{sum(len(s) for s in train_shards):,} train / {len(val_tokens):,} val tokens | "
            f"{loader.windows.shape[0] // cfg.batch_size} steps per epoch"
        )
    end = cfg.steps if cfg.stop_after is None else min(cfg.steps, cfg.stop_after)
    history = train(model, opt, loader, val_batches, tcfg, start, end, ckpt, history, log)
    if end == cfg.steps and start < cfg.steps:
        save_checkpoint(ckpt, model, opt, end, loader, {"history": asdict(history)})

    peak = cfg.peak_flops if cfg.peak_flops is not None else measure_peak_flops(device)
    tps = history.tokens_per_s
    summary = {
        "device": str(device),
        "params": sum(p.numel() for p in model.parameters()),
        "matmul_params": n_mm,
        "train_tokens": int(sum(len(s) for s in train_shards)),
        "val_tokens": int(len(val_tokens)),
        "steps_done": len(history.train_losses),
        "first_val_loss": history.val_losses[0][1] if history.val_losses else math.nan,
        "final_val_loss": history.val_losses[-1][1] if history.val_losses else math.nan,
        "tokens_per_s": tps,
        "flops_per_token": fpt,
        "peak_flops": peak,
        "mfu": mfu(tps, fpt, peak),
        "mfu_6n": mfu(tps, 6.0 * n_mm, peak),
        # This process only: training time / wall time (data prep, evals, checkpoints and
        # the peak measurement are the overhead). A goodput-like ratio, at most 1.
        "goodput": (history.train_seconds - session_train_s0)
        / max(time.perf_counter() - wall0, 1e-9),
    }
    if log is not None:
        log(
            f"done: val {summary['first_val_loss']:.3f} -> {summary['final_val_loss']:.3f} | "
            f"{tps:,.0f} tok/s | MFU {summary['mfu']:.1%} ({summary['mfu_6n']:.1%} on the 6N "
            f"basis) of measured peak "
            f"{peak / 1e12:.2f} TFLOP/s | train time / wall time {summary['goodput']:.0%}"
        )
    return RunResult(model=model, history=history, summary=summary)


def build_parser() -> argparse.ArgumentParser:
    """Command-line flags, one per :class:`RunConfig` field.

    Returns
    -------
    argparse.ArgumentParser
        The parser.

    Examples
    --------
    >>> build_parser().parse_args(["--steps", "5", "--no-resume"]).steps
    5
    """
    p = argparse.ArgumentParser(description="L18: pretrain a small GPT end to end.")
    defaults = RunConfig()
    for name, value in asdict(defaults).items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=value)
        elif name in ("max_bytes", "stop_after"):
            p.add_argument(flag, type=int, default=value)
        elif name == "peak_flops":
            p.add_argument(flag, type=float, default=value)
        else:
            p.add_argument(flag, type=type(value), default=value)
    return p


def main(argv: list[str] | None = None) -> RunResult:
    """CLI entry point: ``uv run python -m labs.l18_pretrain_run.solution --help``.

    Parameters
    ----------
    argv : list of str or None
        Arguments (``None`` reads ``sys.argv``).

    Returns
    -------
    RunResult
        The run result.
    """
    args = build_parser().parse_args(argv)
    return run(RunConfig(**vars(args)))


if __name__ == "__main__":
    main()
