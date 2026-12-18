"""L16 exercise: a looped (recurrent-depth) transformer language model.

Layout (Geiping et al. 2025, "Huginn"): a *prelude* P embeds the input once, a
weight-shared *core* R is applied ``r`` times to a latent state ``s``, and a *coda* C
maps the final state to logits::

    e   = P(x)
    s_0 ~ N(0, sigma^2 I)
    s_i = R(A([s_{i-1}; e]))      i = 1..r      (input injection through adapter A)
    p   = C(s_r)

``e`` is re-injected at every iteration so the loop never forgets the input. Training
samples ``r`` per step from a heavy-tailed distribution and backpropagates only through
the last ``k`` iterations, so the same weights work for any loop count at inference.

Fill in every function that raises ``NotImplementedError``. The data helpers, ``Block``,
the model's ``__init__``, ``embed_input``, ``initial_state`` and ``loss_vs_loops`` are given.

References
----------
- Dehghani et al. 2019, "Universal Transformers", arXiv:1807.03819.
- Yang et al. 2024, "Looped Transformers are Better at Learning Learning Algorithms",
  arXiv:2311.12424 (input injection).
- Geiping et al. 2025, "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent
  Depth Approach", arXiv:2502.05171 (prelude/core/coda, concat adapter, log-normal
  Poisson loop sampling, truncated backprop).
- Saunshi et al. 2025, "Reasoning with Latent Thoughts: On the Power of Looped
  Transformers", arXiv:2502.17416.
"""

import math  # noqa: F401  (you will need math.log)
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# ---------------------------------------------------------------- given helpers

TEXT = (
    "the cat sat on the mat. the dog sat on the log. the cat saw the dog.\n"
    "the dog saw the cat. a cat and a dog sat on a mat and a log.\n"
    "one plus one is two. two plus one is three. three plus one is four.\n"
    "four plus one is five. five plus one is six. six plus one is seven.\n"
)
"""Built-in training text (tiny and repetitive so CPU training is fast)."""


def encode(text: str) -> tuple[Tensor, list[str]]:
    """Encode ``text`` at character level.

    Parameters
    ----------
    text : str
        Input text.

    Returns
    -------
    tuple
        ``(ids, vocab)``: a 1-D long tensor and the sorted character list.

    Examples
    --------
    >>> ids, vocab = encode("abba")
    >>> ids.tolist(), vocab
    ([0, 1, 1, 0], ['a', 'b'])
    """
    vocab = sorted(set(text))
    stoi = {c: i for i, c in enumerate(vocab)}
    return torch.tensor([stoi[c] for c in text], dtype=torch.long), vocab


def get_batch(
    data: Tensor, batch_size: int, seq_len: int, generator: torch.Generator
) -> tuple[Tensor, Tensor]:
    """Sample random windows ``x`` and their next-token targets ``y``."""
    starts = torch.randint(len(data) - seq_len - 1, (batch_size,), generator=generator)
    x = torch.stack([data[s : s + seq_len] for s in starts])
    y = torch.stack([data[s + 1 : s + seq_len + 1] for s in starts])
    return x, y


def n_params(module: nn.Module) -> int:
    """Count parameters of ``module``."""
    return sum(p.numel() for p in module.parameters())


@dataclass
class LoopConfig:
    """Hyperparameters of the looped LM.

    Parameters
    ----------
    vocab_size : int
        Vocabulary size.
    d_model : int
        Width of the residual stream and of the latent state ``s``.
    n_heads : int
        Attention heads per block.
    n_prelude : int
        Blocks in the prelude ``P`` (run once).
    n_core : int
        Blocks in the recurrent core ``R`` (run ``r`` times, shared weights).
    n_coda : int
        Blocks in the coda ``C`` (run once).
    mean_loops : int
        Default number of loops ``r`` (and the mean used when sampling ``r``).
    max_seq_len : int
        Maximum sequence length (learned absolute positions).
    init_std : float
        Standard deviation of the random initial state ``s_0``; 0 gives zeros.
    """

    vocab_size: int = 32
    d_model: int = 64
    n_heads: int = 4
    n_prelude: int = 1
    n_core: int = 2
    n_coda: int = 1
    mean_loops: int = 4
    max_seq_len: int = 64
    init_std: float = 1.0


class Block(nn.Module):
    """Pre-norm causal transformer block (attention + GELU MLP).

    Parameters
    ----------
    d_model : int
        Width.
    n_heads : int
        Attention heads.
    """

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model, bias=False),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model, bias=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Map ``(B, T, d)`` to ``(B, T, d)``."""
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.n_heads, -1).unbind(2)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.norm2(x))


# ---------------------------------------------------------------- the looped model


class LoopedLM(nn.Module):
    """Prelude / recurrent core / coda language model with input injection.

    Parameters
    ----------
    cfg : LoopConfig
        Model config.
    """

    def __init__(self, cfg: LoopConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.embed = nn.Embedding(cfg.vocab_size, d)
        self.pos = nn.Embedding(cfg.max_seq_len, d)
        self.prelude = nn.ModuleList(Block(d, cfg.n_heads) for _ in range(cfg.n_prelude))
        self.adapter = nn.Linear(2 * d, d, bias=False)
        self.core = nn.ModuleList(Block(d, cfg.n_heads) for _ in range(cfg.n_core))
        self.coda = nn.ModuleList(Block(d, cfg.n_heads) for _ in range(cfg.n_coda))
        self.norm = nn.RMSNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Linear | nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def embed_input(self, idx: Tensor) -> Tensor:
        """Prelude: token + position embedding, then the prelude blocks. Gives ``e``."""
        x = self.embed(idx) + self.pos(torch.arange(idx.size(1), device=idx.device))
        for block in self.prelude:
            x = block(x)
        return x

    def initial_state(self, e: Tensor) -> Tensor:
        """Random initial latent state ``s_0`` with std ``cfg.init_std`` (shape of ``e``)."""
        return torch.randn_like(e) * self.cfg.init_std

    def core_step(self, s: Tensor, e: Tensor) -> Tensor:
        """One recurrence: ``s_i = R(A([s_{i-1}; e]))``.

        Hints
        -----
        Input injection: concatenate the state and the prelude output on the last dim
        (2*d features), project back to d with self.adapter, then run every block in
        self.core in order. Inject e at EVERY step; that is what keeps long loops on track.

        Parameters
        ----------
        s : Tensor
            Current state, ``(B, T, d)``.
        e : Tensor
            Prelude output (the injected input), ``(B, T, d)``.

        Returns
        -------
        Tensor
            Next state, ``(B, T, d)``.
        """
        raise NotImplementedError("TODO: adapter(cat([s, e], -1)) then each core block")

    def forward(
        self,
        idx: Tensor,
        num_loops: int | None = None,
        backprop_depth: int | None = None,
        targets: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Run prelude, ``num_loops`` core steps, coda; optionally compute the loss.

        Hints
        -----
        1. r defaults to self.cfg.mean_loops; k defaults to r (full backprop).
        2. e = self.embed_input(idx); s = self.initial_state(e).
        3. Run the first r - k core steps inside torch.no_grad(), the last min(k, r) with grad.
           Keep passing the same e to every step.
        4. Coda blocks, then self.norm, then self.lm_head.
        5. Loss: F.cross_entropy on flattened logits and targets.

        Parameters
        ----------
        idx : Tensor
            Token ids, ``(B, T)``.
        num_loops : int or None
            Loop count ``r >= 1``; defaults to ``cfg.mean_loops``. May differ from training.
        backprop_depth : int or None
            Backpropagate only through the last ``k`` core steps (truncated BPTT, Geiping
            et al. 2025). Earlier steps run under ``torch.no_grad()``. ``None`` = all steps.
        targets : Tensor or None
            Next-token ids, ``(B, T)``.

        Returns
        -------
        tuple
            ``(logits, loss)``: logits ``(B, T, V)``; loss is a scalar tensor or ``None``.
        """
        raise NotImplementedError(
            "TODO: prelude -> s0 -> (r-k) no-grad core steps -> k core steps -> coda -> head"
        )


def param_report(model: LoopedLM, num_loops: int) -> dict[str, int]:
    """Compare the looped model with the unrolled model of the same compute.

    The recurrent unit is the adapter plus the core blocks. Unrolling ``r`` loops into
    distinct layers would need ``r`` copies of it.

    Hints
    -----
    Use n_params(...) on model, model.adapter and model.core. Unrolling r loops adds
    r - 1 extra copies of the recurrent unit; nothing else is copied.

    Parameters
    ----------
    model : LoopedLM
        The looped model.
    num_loops : int
        Loop count ``r``.

    Returns
    -------
    dict of str to int
        ``looped``: parameters of ``model``; ``recurrent_unit``: adapter + core;
        ``unrolled``: parameters of the equivalent non-shared model;
        ``effective_depth``: blocks run per token, ``n_prelude + r * n_core + n_coda``.
    """
    raise NotImplementedError(
        "TODO: looped, recurrent_unit, unrolled = looped + (r-1)*unit, effective_depth"
    )


def sample_num_loops(mean_loops: float, generator: torch.Generator, sigma: float = 0.5) -> int:
    r"""Sample a training loop count from a log-normal Poisson (Geiping et al. 2025, Eq. 2).

    :math:`\tau \sim \mathcal{N}(\log \bar r - \sigma^2/2,\ \sigma)`,
    :math:`r \sim \mathrm{Poisson}(e^\tau) + 1`. Then :math:`E[e^\tau] = \bar r`, so
    :math:`E[r] = \bar r + 1`; the tail sometimes gives long loops.

    Hints
    -----
    Draw tau with torch.normal(mean_tensor, std_tensor, generator=generator), then
    torch.poisson(tau.exp(), generator=generator), add 1, return a Python int.
    Pass the generator to BOTH draws so results are reproducible.

    Parameters
    ----------
    mean_loops : float
        :math:`\bar r`.
    generator : torch.Generator
        RNG.
    sigma : float
        Std of the log-rate.

    Returns
    -------
    int
        Loop count ``r >= 1``.
    """
    raise NotImplementedError(
        "TODO: tau ~ N(log(mean) - sigma^2/2, sigma); r = Poisson(exp(tau)) + 1"
    )


def train(
    cfg: LoopConfig,
    text: str = TEXT,
    steps: int = 200,
    batch_size: int = 16,
    seq_len: int = 32,
    lr: float = 3e-3,
    backprop_depth: int = 4,
    seed: int = 0,
) -> tuple[LoopedLM, list[float]]:
    """Train a looped LM with a random loop count per step and truncated backprop.

    ``cfg.vocab_size`` is overwritten with the text's vocabulary size.

    Hints
    -----
    1. Seed torch, make a torch.Generator, encode the text, set cfg.vocab_size, build the model.
    2. AdamW(lr=lr, weight_decay=0.0).
    3. Each step: r = sample_num_loops(cfg.mean_loops, gen); batch from get_batch;
       loss with num_loops=r and backprop_depth; zero_grad, backward,
       clip_grad_norm_(..., 1.0), step; append loss.item().

    Parameters
    ----------
    cfg : LoopConfig
        Model config; ``cfg.mean_loops`` is the mean of the sampled loop count.
    text : str
        Training text.
    steps : int
        Optimizer steps.
    batch_size : int
        Sequences per step.
    seq_len : int
        Tokens per sequence.
    lr : float
        AdamW learning rate (constant; this lab is about the loop, not the schedule).
    backprop_depth : int
        Backpropagate through at most this many core steps.
    seed : int
        Seed for init, loop sampling and batches.

    Returns
    -------
    tuple
        ``(model, losses)`` with one training loss per step.
    """
    raise NotImplementedError(
        "TODO: per step sample r, truncated-backprop forward, AdamW step; return (model, losses)"
    )


def loss_vs_loops(
    model: LoopedLM, loops: list[int], text: str = TEXT, seq_len: int = 32, seed: int = 0
) -> dict[int, float]:
    """Evaluate one fixed batch at several loop counts (test-time compute scaling).

    Parameters
    ----------
    model : LoopedLM
        Trained model.
    loops : list of int
        Loop counts to try.
    text : str
        Text to evaluate on; must use the training vocabulary.
    seq_len : int
        Tokens per sequence.
    seed : int
        Seed for the batch and the initial state.

    Returns
    -------
    dict of int to float
        Loss per loop count.
    """
    data, _ = encode(text)
    x, y = get_batch(data, 32, seq_len, torch.Generator().manual_seed(seed))
    out = {}
    with torch.no_grad():
        for r in loops:
            torch.manual_seed(seed)
            _, loss = model(x, num_loops=r, targets=y)
            assert loss is not None
            out[r] = loss.item()
    return out
