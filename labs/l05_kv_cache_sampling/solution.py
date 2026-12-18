"""Lab L05 reference: a KV cache for a tiny decoder, plus the common sampling rules.

The model is a small pre-norm GPT-style decoder (Radford et al., 2019) with learned
absolute positions. The KV cache stores each layer's keys and values so that a decode
step only computes the new token (Pope et al., 2022, "Efficiently Scaling Transformer
Inference", arXiv:2211.05102). The sampling rules are greedy, temperature, top-k
(Fan et al., 2018, arXiv:1805.04833), top-p / nucleus (Holtzman et al., 2019,
arXiv:1904.09751) and min-p (Nguyen et al., 2024, arXiv:2407.01082).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn

# ---------------------------------------------------------------------------
# Scaffolding: configuration and the parts of the model that do not change.
# ---------------------------------------------------------------------------


@dataclass
class Config:
    """Hyperparameters of the tiny decoder.

    Parameters
    ----------
    vocab_size : int
        Number of token ids.
    d_model : int
        Residual stream width.
    n_heads : int
        Number of attention heads. Must divide ``d_model``.
    n_layers : int
        Number of transformer blocks.
    max_seq_len : int
        Largest sequence length (and KV cache capacity).
    """

    vocab_size: int = 64
    d_model: int = 32
    n_heads: int = 4
    n_layers: int = 2
    max_seq_len: int = 64


class MLP(nn.Module):
    """Two-layer GELU feed-forward block, ``4 * d_model`` hidden units.

    Parameters
    ----------
    d_model : int
        Input and output width.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.fc = nn.Linear(d_model, 4 * d_model, bias=False)
        self.out = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the MLP.

        Parameters
        ----------
        x : Tensor
            Input of shape ``(..., d_model)``.

        Returns
        -------
        Tensor
            Output of the same shape.
        """
        return self.out(nn.functional.gelu(self.fc(x)))


# ---------------------------------------------------------------------------
# Part 1: the causal mask and the KV cache.
# ---------------------------------------------------------------------------


def causal_mask(q_len: int, kv_len: int, device: torch.device | None = None) -> Tensor:
    """Build the boolean causal mask for ``q_len`` new queries over ``kv_len`` keys.

    The queries are the *last* ``q_len`` positions of a sequence of length ``kv_len``:
    query ``i`` sits at absolute position ``kv_len - q_len + i`` and may attend to
    every key at a position ``<=`` its own.

    Parameters
    ----------
    q_len : int
        Number of query positions (new tokens in this forward pass).
    kv_len : int
        Number of key positions (cached tokens plus new tokens).
    device : torch.device or None, optional
        Device of the returned tensor.

    Returns
    -------
    Tensor
        Bool tensor of shape ``(q_len, kv_len)``; ``True`` means "may attend".

    Examples
    --------
    >>> causal_mask(2, 4).int()
    tensor([[1, 1, 1, 0],
            [1, 1, 1, 1]], dtype=torch.int32)
    """
    ones = torch.ones(q_len, kv_len, dtype=torch.bool, device=device)
    return ones.tril(diagonal=kv_len - q_len)


class KVCache:
    """Pre-allocated ("static") key/value cache for all layers.

    Keys and values for layer ``l`` live in ``k[l]`` and ``v[l]`` with shape
    ``(batch, n_heads, max_seq_len, head_dim)``. ``pos`` is the number of tokens that
    are already stored. A forward pass writes its new keys at ``pos:pos + t`` in every
    layer and then calls :meth:`advance` once.

    Parameters
    ----------
    n_layers : int
        Number of transformer blocks.
    batch_size : int
        Batch size.
    n_heads : int
        Number of attention heads.
    max_seq_len : int
        Cache capacity in tokens.
    head_dim : int
        Width of one head.
    dtype : torch.dtype, optional
        Storage dtype.
    device : torch.device or None, optional
        Storage device.
    """

    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        n_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ) -> None:
        shape = (n_layers, batch_size, n_heads, max_seq_len, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.pos = 0

    @property
    def max_seq_len(self) -> int:
        """int: Capacity of the cache in tokens."""
        return self.k.shape[3]

    def update(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Store new keys/values for one layer and return everything cached so far.

        Does not move ``pos``; the model calls :meth:`advance` after the last layer.

        Parameters
        ----------
        layer : int
            Layer index.
        k : Tensor
            New keys, shape ``(batch, n_heads, t, head_dim)``.
        v : Tensor
            New values, same shape as ``k``.

        Returns
        -------
        tuple of Tensor
            Keys and values for positions ``0 .. pos + t - 1``, each of shape
            ``(batch, n_heads, pos + t, head_dim)``.

        Raises
        ------
        ValueError
            If the new tokens do not fit in the cache.
        """
        end = self.pos + k.shape[2]
        if end > self.max_seq_len:
            raise ValueError(f"KV cache overflow: {end} > {self.max_seq_len}")
        self.k[layer, :, :, self.pos : end] = k
        self.v[layer, :, :, self.pos : end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]

    def advance(self, n: int) -> None:
        """Mark ``n`` more tokens as stored.

        Parameters
        ----------
        n : int
            Number of tokens written by the last forward pass.
        """
        self.pos += n


# ---------------------------------------------------------------------------
# Part 2: attention and the decoder, with an optional cache.
# ---------------------------------------------------------------------------


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention that can read from and write to a KV cache.

    Scaled dot-product attention from Vaswani et al. (2017), arXiv:1706.03762:
    ``softmax(Q K^T / sqrt(d_head)) V`` with a causal mask.

    Parameters
    ----------
    cfg : Config
        Model configuration.
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: Tensor, cache: KVCache | None = None, layer: int = 0) -> Tensor:
        """Attend from the ``t`` new positions in ``x`` to all earlier positions.

        Parameters
        ----------
        x : Tensor
            Hidden states of the new tokens, shape ``(batch, t, d_model)``.
        cache : KVCache or None, optional
            If given, the new keys/values are appended to it and the queries attend
            to the cached prefix as well. If ``None``, ``x`` is the whole sequence.
        layer : int, optional
            Which layer of the cache to use.

        Returns
        -------
        Tensor
            Output of shape ``(batch, t, d_model)``.
        """
        b, t, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        q, k, v = (z.view(b, t, self.n_heads, self.head_dim).transpose(1, 2) for z in (q, k, v))
        if cache is not None:
            k, v = cache.update(layer, k, v)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        mask = causal_mask(t, k.shape[2], device=x.device)
        scores = scores.masked_fill(~mask, float("-inf"))
        out = scores.softmax(dim=-1) @ v
        return self.proj(out.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    """Pre-norm transformer block: ``x + attn(norm(x))`` then ``x + mlp(norm(x))``.

    Parameters
    ----------
    cfg : Config
        Model configuration.
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg.d_model)

    def forward(self, x: Tensor, cache: KVCache | None = None, layer: int = 0) -> Tensor:
        """Apply the block.

        Parameters
        ----------
        x : Tensor
            Input of shape ``(batch, t, d_model)``.
        cache : KVCache or None, optional
            KV cache passed through to attention.
        layer : int, optional
            Index of this block in the cache.

        Returns
        -------
        Tensor
            Output of the same shape.
        """
        x = x + self.attn(self.norm1(x), cache, layer)
        return x + self.mlp(self.norm2(x))


class TinyDecoder(nn.Module):
    """A tiny decoder-only language model with learned absolute positions.

    Parameters
    ----------
    cfg : Config
        Model configuration.
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def new_cache(self, batch_size: int) -> KVCache:
        """Create an empty KV cache that fits this model.

        Parameters
        ----------
        batch_size : int
            Batch size of the sequences to decode.

        Returns
        -------
        KVCache
            Cache with ``pos == 0``.
        """
        c = self.cfg
        p = self.head.weight
        return KVCache(
            c.n_layers,
            batch_size,
            c.n_heads,
            c.max_seq_len,
            c.d_model // c.n_heads,
            dtype=p.dtype,
            device=p.device,
        )

    def forward(self, idx: Tensor, cache: KVCache | None = None) -> Tensor:
        """Compute next-token logits for the new tokens ``idx``.

        Without a cache, ``idx`` is the full sequence starting at position 0. With a
        cache, ``idx`` continues the cached sequence: its first token is at position
        ``cache.pos``. After the pass the cache holds ``t`` more tokens.

        Parameters
        ----------
        idx : Tensor
            Token ids, shape ``(batch, t)``.
        cache : KVCache or None, optional
            KV cache to read from and append to.

        Returns
        -------
        Tensor
            Logits of shape ``(batch, t, vocab_size)``.
        """
        t = idx.shape[1]
        start = 0 if cache is None else cache.pos
        pos = torch.arange(start, start + t, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for i, block in enumerate(self.blocks):
            x = block(x, cache, i)
        if cache is not None:
            cache.advance(t)
        return self.head(self.norm(x))


# ---------------------------------------------------------------------------
# Part 3: sampling rules. All take logits of shape (..., vocab) and work per row.
# ---------------------------------------------------------------------------


def greedy(logits: Tensor) -> Tensor:
    """Pick the most likely token.

    Parameters
    ----------
    logits : Tensor
        Shape ``(..., vocab)``.

    Returns
    -------
    Tensor
        Token ids, shape ``(...)``.

    Examples
    --------
    >>> greedy(torch.tensor([[0.1, 2.0, -1.0]]))
    tensor([1])
    """
    return logits.argmax(dim=-1)


def apply_temperature(logits: Tensor, temperature: float) -> Tensor:
    """Scale logits by ``1 / temperature``.

    ``softmax(z / T)`` is sharper for ``T < 1`` and flatter for ``T > 1``.

    Parameters
    ----------
    logits : Tensor
        Shape ``(..., vocab)``.
    temperature : float
        Strictly positive temperature.

    Returns
    -------
    Tensor
        Scaled logits.

    Raises
    ------
    ValueError
        If ``temperature <= 0``.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0; use greedy() for T = 0")
    return logits / temperature


def top_k_filter(logits: Tensor, k: int) -> Tensor:
    """Keep the ``k`` largest logits per row and set the rest to ``-inf``.

    Fan et al. (2018), "Hierarchical Neural Story Generation", arXiv:1805.04833.
    Ties with the k-th value are all kept.

    Parameters
    ----------
    logits : Tensor
        Shape ``(..., vocab)``.
    k : int
        Number of tokens to keep, ``1 <= k <= vocab``.

    Returns
    -------
    Tensor
        Filtered logits, same shape.

    Examples
    --------
    >>> top_k_filter(torch.tensor([1.0, 3.0, 2.0]), 2)
    tensor([-inf, 3., 2.])
    """
    kth = logits.topk(k, dim=-1).values[..., -1:]
    return logits.masked_fill(logits < kth, float("-inf"))


def top_p_filter(logits: Tensor, p: float) -> Tensor:
    """Nucleus filter: keep the smallest set of top tokens whose probability is ``>= p``.

    Holtzman et al. (2019), "The Curious Case of Neural Text Degeneration",
    arXiv:1904.09751. Sort tokens by probability; a token is kept if the mass of the
    tokens ranked *above* it is still ``< p``. The top token is always kept.

    Parameters
    ----------
    logits : Tensor
        Shape ``(..., vocab)``.
    p : float
        Nucleus mass in ``(0, 1]``.

    Returns
    -------
    Tensor
        Filtered logits, same shape, original values where kept.

    Examples
    --------
    >>> probs = torch.tensor([0.1, 0.6, 0.3])
    >>> top_p_filter(probs.log(), 0.8).exp()
    tensor([0.0000, 0.6000, 0.3000])
    """
    sorted_logits, order = logits.sort(dim=-1, descending=True)
    probs = sorted_logits.softmax(dim=-1)
    mass_above = probs.cumsum(dim=-1) - probs
    remove_sorted = mass_above >= p
    remove = torch.zeros_like(remove_sorted).scatter(-1, order, remove_sorted)
    return logits.masked_fill(remove, float("-inf"))


def min_p_filter(logits: Tensor, p: float) -> Tensor:
    """Min-p filter: keep tokens whose probability is at least ``p`` times the top one.

    Nguyen et al. (2024), "Turning Up the Heat: Min-p Sampling for Creative and
    Coherent LLM Outputs", arXiv:2407.01082. The cut-off scales with the model's
    confidence: ``keep if prob >= p * max_prob``.

    Parameters
    ----------
    logits : Tensor
        Shape ``(..., vocab)``.
    p : float
        Relative threshold in ``[0, 1]``.

    Returns
    -------
    Tensor
        Filtered logits, same shape.

    Examples
    --------
    >>> probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    >>> min_p_filter(probs.log(), 0.2).exp()
    tensor([0.5000, 0.3000, 0.1500, 0.0000])
    """
    probs = logits.softmax(dim=-1)
    threshold = p * probs.max(dim=-1, keepdim=True).values
    return logits.masked_fill(probs < threshold, float("-inf"))


def sample(
    logits: Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    min_p: float | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Draw one token per row: temperature, then top-k, then top-p, then min-p.

    ``temperature == 0`` means greedy decoding (the filters are then irrelevant).

    Parameters
    ----------
    logits : Tensor
        Shape ``(..., vocab)``.
    temperature : float, optional
        Softmax temperature, ``>= 0``.
    top_k : int or None, optional
        If set, apply :func:`top_k_filter`.
    top_p : float or None, optional
        If set, apply :func:`top_p_filter`.
    min_p : float or None, optional
        If set, apply :func:`min_p_filter`.
    generator : torch.Generator or None, optional
        Random generator, for reproducible draws.

    Returns
    -------
    Tensor
        Token ids, shape ``(...)``.
    """
    if temperature == 0:
        return greedy(logits)
    logits = apply_temperature(logits, temperature)
    if top_k is not None:
        logits = top_k_filter(logits, top_k)
    if top_p is not None:
        logits = top_p_filter(logits, top_p)
    if min_p is not None:
        logits = min_p_filter(logits, min_p)
    probs = logits.softmax(dim=-1).reshape(-1, logits.shape[-1])
    ids = torch.multinomial(probs, 1, generator=generator)
    return ids.reshape(logits.shape[:-1])


# ---------------------------------------------------------------------------
# Part 4: the decode loop.
# ---------------------------------------------------------------------------


@torch.no_grad()
def generate(
    model: TinyDecoder,
    prompt: Tensor,
    max_new_tokens: int,
    sampler: Callable[[Tensor], Tensor] = greedy,
    use_cache: bool = True,
) -> Tensor:
    """Autoregressively extend ``prompt`` by ``max_new_tokens`` tokens.

    With ``use_cache=True`` the prompt is processed once (prefill) and each later
    step feeds only the newest token (decode). With ``use_cache=False`` every step
    re-runs the model on the whole sequence.

    Parameters
    ----------
    model : TinyDecoder
        The language model.
    prompt : Tensor
        Token ids, shape ``(batch, t0)``.
    max_new_tokens : int
        Number of tokens to add.
    sampler : callable, optional
        Maps last-position logits ``(batch, vocab)`` to token ids ``(batch,)``.
    use_cache : bool, optional
        Whether to use a KV cache.

    Returns
    -------
    Tensor
        Token ids, shape ``(batch, t0 + max_new_tokens)``.
    """
    cache = model.new_cache(prompt.shape[0]) if use_cache else None
    idx, new = prompt, prompt
    for _ in range(max_new_tokens):
        logits = model(new if use_cache else idx, cache)[:, -1]
        new = sampler(logits)[:, None]
        idx = torch.cat([idx, new], dim=1)
    return idx
