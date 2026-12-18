"""Lab L06 exercise: speculative sampling with a draft model and a target model.

A cheap draft model proposes ``gamma`` tokens; the expensive target model scores all of
them in one forward pass; a rejection rule keeps a prefix of the drafts and fixes the
first rejected one. The output has exactly the target model's distribution.

Papers: Leviathan, Kalman and Matias (2023), "Fast Inference from Transformers via
Speculative Decoding", arXiv:2211.17192; Chen et al. (2023), "Accelerating Large
Language Model Decoding with Speculative Sampling", arXiv:2302.01318.

A "language model" here is any callable that maps a 1-D tensor of token ids of length
``L`` to logits of shape ``(L, vocab)``, where row ``i`` predicts the token after
``seq[: i + 1]``. That is the shape a transformer forward pass returns, so the target
can verify all drafts in one call. The lab uses tiny bigram tables so tests are fast.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

LanguageModel = Callable[[Tensor], Tensor]

# ---------------------------------------------------------------------------
# Scaffolding: toy models, the probability helper and plain decoding.
# ---------------------------------------------------------------------------


class BigramLM:
    """A bigram language model given by a logits table; counts its forward calls.

    Parameters
    ----------
    table : Tensor
        Logits of shape ``(vocab, vocab)``; row ``a`` holds the logits of the token
        after token ``a``. Make all rows equal for a context-free model.
    """

    def __init__(self, table: Tensor) -> None:
        self.table = table
        self.calls = 0

    @property
    def vocab_size(self) -> int:
        """int: Number of token ids."""
        return self.table.shape[-1]

    def __call__(self, seq: Tensor) -> Tensor:
        """Return next-token logits for every position of ``seq``.

        Parameters
        ----------
        seq : Tensor
            Token ids, shape ``(L,)``.

        Returns
        -------
        Tensor
            Logits, shape ``(L, vocab)``.
        """
        self.calls += 1
        return self.table[seq]


def random_bigram(vocab_size: int, seed: int, scale: float = 2.0) -> BigramLM:
    """Make a bigram model with Gaussian logits.

    Parameters
    ----------
    vocab_size : int
        Number of token ids.
    seed : int
        Random seed.
    scale : float, optional
        Standard deviation of the logits; larger means peakier distributions.

    Returns
    -------
    BigramLM
        The model.
    """
    g = torch.Generator().manual_seed(seed)
    return BigramLM(scale * torch.randn(vocab_size, vocab_size, generator=g))


def probs_from_logits(logits: Tensor, temperature: float) -> Tensor:
    """Convert logits to a sampling distribution.

    ``temperature == 0`` gives a one-hot distribution on the argmax (greedy decoding),
    which lets greedy decoding reuse the sampling code path.

    Parameters
    ----------
    logits : Tensor
        Shape ``(..., vocab)``.
    temperature : float
        Softmax temperature, ``>= 0``.

    Returns
    -------
    Tensor
        Probabilities, same shape, rows sum to 1.

    Examples
    --------
    >>> probs_from_logits(torch.tensor([1.0, 3.0, 2.0]), 0.0)
    tensor([0., 1., 0.])
    """
    if temperature == 0:
        return torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).to(logits.dtype)
    return (logits / temperature).softmax(dim=-1)


def autoregressive_generate(
    model: LanguageModel,
    prompt: Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Plain one-token-per-call decoding; the baseline speculative decoding must match.

    Parameters
    ----------
    model : LanguageModel
        The model to sample from.
    prompt : Tensor
        Token ids, shape ``(L,)``.
    max_new_tokens : int
        Number of tokens to add.
    temperature : float, optional
        Sampling temperature; 0 means greedy.
    generator : torch.Generator or None, optional
        Random generator.

    Returns
    -------
    Tensor
        Token ids, shape ``(L + max_new_tokens,)``.
    """
    seq = prompt
    for _ in range(max_new_tokens):
        p = probs_from_logits(model(seq)[-1], temperature)
        seq = torch.cat([seq, torch.multinomial(p, 1, generator=generator)])
    return seq


@dataclass
class SpecStats:
    """Counters collected by :func:`speculative_generate`.

    Attributes
    ----------
    steps : int
        Speculative steps, equal to the number of target forward passes.
    drafted : int
        Draft tokens proposed (``gamma`` per step).
    accepted : int
        Draft tokens accepted.
    rejected : int
        Steps that ended with a rejected draft token (at most one per step).
    generated : int
        Tokens added to the sequence before truncation to ``max_new_tokens``.
    """

    steps: int = 0
    drafted: int = 0
    accepted: int = 0
    rejected: int = 0
    generated: int = 0

    @property
    def acceptance_rate(self) -> float:
        """float: Fraction of *tested* drafts that were accepted, an estimate of alpha.

        Drafts after the first rejection in a step are never tested, so they do not
        count.
        """
        return self.accepted / max(self.accepted + self.rejected, 1)

    @property
    def tokens_per_step(self) -> float:
        """float: Mean tokens produced per target forward pass."""
        return self.generated / max(self.steps, 1)


# ---------------------------------------------------------------------------
# Part 1: the rejection rule.
# ---------------------------------------------------------------------------


def residual_distribution(p: Tensor, q: Tensor) -> Tensor:
    """Distribution to resample from after a rejection: ``norm(max(0, p - q))``.

    Leviathan et al. (2023), Algorithm 1 / Chen et al. (2023), Algorithm 2.

    Parameters
    ----------
    p : Tensor
        Target probabilities, shape ``(vocab,)``.
    q : Tensor
        Draft probabilities, shape ``(vocab,)``.

    Returns
    -------
    Tensor
        Probabilities, shape ``(vocab,)``. If ``p == q`` (so a rejection cannot
        happen) the residual is all zeros and ``p`` is returned instead.

    Notes
    -----
    Hints:

    - ``(p - q).clamp(min=0)`` keeps the mass the target has and the draft under-proposes.
    - The sum can only be 0 when ``p == q``; then a rejection never happens, so returning ``p`` is
      safe.

    Examples
    --------
    >>> residual_distribution(torch.tensor([0.4, 0.4, 0.2]), torch.tensor([0.1, 0.3, 0.6]))
    tensor([0.7500, 0.2500, 0.0000])
    """
    raise NotImplementedError(
        "TODO: clamp p - q at 0, normalise to sum 1; if the sum is 0 return p"
    )


def rejection_sample(
    p: Tensor, q: Tensor, draft_tokens: Tensor, generator: torch.Generator | None = None
) -> tuple[Tensor, int]:
    """Accept a prefix of the draft tokens and append one corrected or bonus token.

    For draft token ``x_i`` sampled from ``q_i``: accept with probability
    ``min(1, p_i(x_i) / q_i(x_i))``. At the first rejection, sample a replacement from
    ``norm(max(0, p_i - q_i))`` and stop. If all ``gamma`` drafts are accepted, sample a
    bonus token from ``p_gamma``. Each output token is then distributed exactly as the
    target would sample it (Leviathan et al., 2023, Theorem 3.5 / Appendix A.1).

    Parameters
    ----------
    p : Tensor
        Target probabilities at the ``gamma + 1`` positions, shape ``(gamma + 1, vocab)``.
    q : Tensor
        Draft probabilities at the ``gamma`` draft positions, shape ``(gamma, vocab)``.
    draft_tokens : Tensor
        The drafts, shape ``(gamma,)``; ``draft_tokens[i]`` was sampled from ``q[i]``.
    generator : torch.Generator or None, optional
        Random generator.

    Returns
    -------
    tokens : Tensor
        New tokens, shape ``(n_accepted + 1,)``: the accepted drafts and one more.
    n_accepted : int
        Number of accepted draft tokens, ``0 .. gamma``.

    Notes
    -----
    Hints:

    - Draw ``u = torch.rand((), generator=generator)`` once per draft token.
    - ``u * q < p`` is the same test as ``u < p / q`` and needs no division (and ``min(1, .)`` is
      automatic).
    - Return the accepted prefix plus exactly one more token, and the number accepted.
    - Use ``torch.multinomial(probs, 1, generator=generator)`` for every draw so tests are
      reproducible.
    """
    raise NotImplementedError(
        "TODO: for each draft x_i: accept if u * q[i, x] < p[i, x]; at the first rejection sample"
        " from residual_distribution(p[i], q[i]) and return; if all accepted, sample a bonus "
        "token from p[-1]"
    )


# ---------------------------------------------------------------------------
# Part 2: one speculative step and the full decode loop.
# ---------------------------------------------------------------------------


def speculative_step(
    target: LanguageModel,
    draft: LanguageModel,
    seq: Tensor,
    gamma: int,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, int]:
    """Run one draft-then-verify step.

    The draft samples ``gamma`` tokens autoregressively. The target runs once on
    ``seq + drafts`` and its last ``gamma + 1`` rows give ``p``. Then
    :func:`rejection_sample` decides.

    Parameters
    ----------
    target : LanguageModel
        The large model whose distribution must be preserved.
    draft : LanguageModel
        The small proposal model.
    seq : Tensor
        Current token ids, shape ``(L,)``.
    gamma : int
        Number of draft tokens.
    temperature : float, optional
        Sampling temperature for both models; 0 means greedy.
    generator : torch.Generator or None, optional
        Random generator.

    Returns
    -------
    seq : Tensor
        Extended sequence, shape ``(L + n_accepted + 1,)``.
    n_accepted : int
        Number of accepted draft tokens.

    Notes
    -----
    Hints:

    - Convert logits with ``probs_from_logits(logits, temperature)``; it handles temperature 0.
    - Row ``len(seq) - 1 + i`` of ``target(x)`` predicts the token after the i-th draft, so
      ``target(x)[-(gamma + 1):]`` is ``p``.
    - Call the target exactly once per step: that one call is where the speed-up comes from.
    """
    raise NotImplementedError(
        "TODO: sample gamma tokens from the draft one at a time (keep each q), run the target "
        "once on seq + drafts, take its last gamma + 1 rows as p, call rejection_sample"
    )


def speculative_generate(
    target: LanguageModel,
    draft: LanguageModel,
    prompt: Tensor,
    max_new_tokens: int,
    gamma: int = 4,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, SpecStats]:
    """Generate ``max_new_tokens`` tokens with speculative sampling.

    Parameters
    ----------
    target : LanguageModel
        The large model.
    draft : LanguageModel
        The small model.
    prompt : Tensor
        Token ids, shape ``(L,)``.
    max_new_tokens : int
        Number of tokens to add.
    gamma : int, optional
        Draft tokens per step.
    temperature : float, optional
        Sampling temperature; 0 means greedy, and the output then equals
        ``autoregressive_generate(target, prompt, max_new_tokens, 0.0)``.
    generator : torch.Generator or None, optional
        Random generator.

    Returns
    -------
    tokens : Tensor
        Shape ``(L + max_new_tokens,)``. The last step may overshoot; the extra tokens
        are cut off.
    stats : SpecStats
        Step, draft and acceptance counters.

    Notes
    -----
    Hints:

    - Per step: ``steps += 1``, ``drafted += gamma``, ``accepted += n_accepted``, ``rejected +=
      n_accepted < gamma``, ``generated += tokens added``.
    - The last step can overshoot; return ``seq[: len(prompt) + max_new_tokens]``.
    """
    raise NotImplementedError(
        "TODO: loop speculative_step until max_new_tokens are generated, update the SpecStats "
        "counters each step, truncate the result"
    )


# ---------------------------------------------------------------------------
# Part 3: the speed-up math.
# ---------------------------------------------------------------------------


def expected_acceptance_rate(p: Tensor, q: Tensor) -> Tensor:
    """Probability that a draft token is accepted: ``alpha = sum_x min(p(x), q(x))``.

    Equals ``1 - TV(p, q)``, one minus the total variation distance (Leviathan et al.,
    2023, Definition 3.1 and Corollary 3.6).

    Parameters
    ----------
    p : Tensor
        Target probabilities, shape ``(..., vocab)``.
    q : Tensor
        Draft probabilities, same shape.

    Returns
    -------
    Tensor
        ``alpha``, shape ``(...)``.

    Notes
    -----
    Hints:

    - ``torch.minimum`` is elementwise; sum over the last dim.

    Examples
    --------
    >>> expected_acceptance_rate(torch.tensor([0.5, 0.3, 0.2]), torch.tensor([0.2, 0.5, 0.3]))
    tensor(0.7000)
    """
    raise NotImplementedError("TODO: return sum over the vocab of min(p, q)")


def expected_tokens_per_step(alpha: float, gamma: int) -> float:
    """Compute the expected tokens per target call: ``(1 - alpha^(gamma+1)) / (1 - alpha)``.

    Leviathan et al. (2023), Equation (1), assuming i.i.d. acceptances with rate
    ``alpha``. The limit for ``alpha = 1`` is ``gamma + 1``.

    Parameters
    ----------
    alpha : float
        Acceptance rate in ``[0, 1]``.
    gamma : int
        Draft tokens per step.

    Returns
    -------
    float
        Expected number of new tokens per step, in ``[1, gamma + 1]``.

    Notes
    -----
    Hints:

    - This is a geometric series: ``1 + alpha + ... + alpha^gamma``.
    - Handle ``alpha >= 1`` separately to avoid dividing by zero.

    Examples
    --------
    >>> round(expected_tokens_per_step(0.8, 4), 4)
    3.3616
    """
    raise NotImplementedError(
        "TODO: return (1 - alpha ** (gamma + 1)) / (1 - alpha), and gamma + 1 when alpha == 1"
    )
