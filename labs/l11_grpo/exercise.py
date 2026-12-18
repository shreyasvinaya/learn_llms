r"""L11 exercise: GRPO on a toy task with a verifiable reward.

GRPO (Group Relative Policy Optimization; Shao et al., 2024, "DeepSeekMath",
arXiv:2402.03300) drops PPO's value model. For each prompt :math:`q` it samples a
group of :math:`G` answers :math:`o_1..o_G`, scores them with a reward
:math:`r_i`, and uses the group-normalized reward as the advantage of every token:

.. math::

    \hat A_{i} = \frac{r_i - \mathrm{mean}(r)}{\mathrm{std}(r)}, \qquad
    J = \frac{1}{G}\sum_i \frac{1}{|o_i|}\sum_t \Big[\min(\rho_{i,t}\hat A_i,
        \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat A_i) - \beta\,
        \mathbb{D}_{KL}\Big],

with :math:`\rho_{i,t} = \pi_\theta(o_{i,t}|\cdot) / \pi_{\theta_{old}}(o_{i,t}|\cdot)`.
Dr. GRPO (Liu et al., 2025, "Understanding R1-Zero-Like Training: A Critical
Perspective", arXiv:2503.20783) removes two biases: it drops the division by
:math:`\mathrm{std}(r)` and replaces :math:`1/|o_i|` by a constant (the generation budget).

Toy task: the prompt is a target ``t`` in ``1..MAX_TARGET``. The policy writes
digits from ``{1, 2, 3}`` and then ``EOS``. The reward is 1 if the digits sum to
``t`` and the answer ends with ``EOS`` within ``MAX_LEN`` tokens, else 0.

Fill in every function under "core" that raises ``NotImplementedError``. The
policy, sampler and log-prob helpers are provided. Run the tests with::

    LAB_TARGET=exercise uv run pytest tests/labs/test_l11_grpo.py -q
"""

from __future__ import annotations

import copy  # noqa: F401  (for the frozen reference policy)
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

EOS = 0
DIGITS = (1, 2, 3)
VOCAB = 4
MAX_TARGET = 6
MAX_LEN = 6
LossType = Literal["grpo", "dr_grpo"]


# ---------------------------------------------------------------- provided helpers


class TinyPolicy(nn.Module):
    """A tiny MLP policy over the next token (provided).

    The state at step ``s`` is one-hot ``(target, remaining sum, s)``, where
    ``remaining = target - sum(digits so far)`` (clipped to ``[-1, MAX_TARGET]``).

    Parameters
    ----------
    hidden : int
        Hidden width.
    """

    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        n_in = (MAX_TARGET + 1) + (MAX_TARGET + 2) + MAX_LEN
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, VOCAB))

    def forward(self, targets: torch.Tensor, prefix_sums: torch.Tensor) -> torch.Tensor:
        """Return next-token logits for every step.

        Parameters
        ----------
        targets : torch.Tensor
            Shape ``(N,)``, int64.
        prefix_sums : torch.Tensor
            Shape ``(N, S)``: digit sum before each of ``S`` steps.

        Returns
        -------
        torch.Tensor
            Shape ``(N, S, VOCAB)``.
        """
        n, s = prefix_sums.shape
        remaining = (targets[:, None] - prefix_sums).clamp(-1, MAX_TARGET) + 1
        feats = torch.cat(
            [
                F.one_hot(targets, MAX_TARGET + 1)[:, None].expand(n, s, -1),
                F.one_hot(remaining, MAX_TARGET + 2),
                F.one_hot(torch.arange(s), MAX_LEN)[None].expand(n, s, -1),
            ],
            dim=-1,
        ).float()
        return self.net(feats)


def completion_mask(tokens: torch.Tensor) -> torch.Tensor:
    """Mask of generated tokens: 1 up to and including the first ``EOS``, then 0 (provided).

    Parameters
    ----------
    tokens : torch.Tensor
        Shape ``(N, MAX_LEN)``.

    Returns
    -------
    torch.Tensor
        Float, shape ``(N, MAX_LEN)``.

    Examples
    --------
    >>> completion_mask(torch.tensor([[2, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]])).tolist()
    [[1.0, 1.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]]
    """
    is_eos = (tokens == EOS).long()
    eos_before = is_eos.cumsum(-1) - is_eos  # EOS tokens strictly before this position
    return (eos_before == 0).float()


def completion_logprobs(
    policy: nn.Module, targets: torch.Tensor, tokens: torch.Tensor
) -> torch.Tensor:
    """Per-token log-probs of ``tokens`` under ``policy`` (teacher forcing, provided).

    Parameters
    ----------
    policy : nn.Module
        A :class:`TinyPolicy`.
    targets : torch.Tensor
        Shape ``(N,)``.
    tokens : torch.Tensor
        Shape ``(N, MAX_LEN)``.

    Returns
    -------
    torch.Tensor
        Shape ``(N, MAX_LEN)``. Positions after ``EOS`` are not meaningful; mask them.
    """
    digits = torch.where(tokens == EOS, 0, tokens)
    prefix = F.pad(digits.cumsum(-1)[:, :-1], (1, 0))
    logp = policy(targets, prefix).log_softmax(-1)
    return logp.gather(-1, tokens[..., None]).squeeze(-1)


@torch.no_grad()
def sample_completions(
    policy: nn.Module, targets: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample one completion per target (provided).

    Parameters
    ----------
    policy : nn.Module
        A :class:`TinyPolicy`.
    targets : torch.Tensor
        Shape ``(N,)``.
    generator : torch.Generator
        Source of randomness.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``tokens`` (int64) and ``mask`` (float, from :func:`completion_mask`), each
        ``(N, MAX_LEN)``. After ``EOS``, tokens are filled with ``EOS``.
    """
    n = targets.shape[0]
    tokens = torch.zeros(n, MAX_LEN, dtype=torch.long)
    prefix = torch.zeros(n, MAX_LEN, dtype=torch.long)
    done = torch.zeros(n, dtype=torch.bool)
    for s in range(MAX_LEN):
        logits = policy(targets, prefix[:, : s + 1])[:, s]
        tok = torch.multinomial(logits.softmax(-1), 1, generator=generator).squeeze(-1)
        tok = torch.where(done, EOS, tok)
        tokens[:, s] = tok
        done |= tok == EOS
        if s + 1 < MAX_LEN:
            prefix[:, s + 1] = prefix[:, s] + tok
    return tokens, completion_mask(tokens)


def success_rate(policy: nn.Module, n: int = 600, seed: int = 123) -> float:
    """Mean reward of sampled answers over random targets (provided).

    Parameters
    ----------
    policy : nn.Module
        A :class:`TinyPolicy`.
    n : int
        Number of samples.
    seed : int
        Random seed.

    Returns
    -------
    float
        Fraction of correct answers.
    """
    gen = torch.Generator().manual_seed(seed)
    targets = torch.randint(1, MAX_TARGET + 1, (n,), generator=gen)
    tokens, _ = sample_completions(policy, targets, gen)
    return sum(reward_fn(int(t), c.tolist()) for t, c in zip(targets, tokens, strict=True)) / n


# ---------------------------------------------------------------- core


def reward_fn(target: int, completion: list[int]) -> float:
    """Score an answer with a verifiable outcome reward: 1.0 iff well-formed and correct.

    Well-formed means ``EOS`` appears; only the tokens before the first ``EOS``
    count. Correct means they are all digits and sum to ``target``. Tokens after
    ``EOS`` (padding) are ignored.

    Parameters
    ----------
    target : int
        The prompt.
    completion : list[int]
        Generated token ids, possibly padded with ``EOS``.

    Returns
    -------
    float
        ``1.0`` or ``0.0``.

    Notes
    -----
    ``list.index(EOS)`` finds the first ``EOS``. Use the module constants
    ``EOS`` and ``DIGITS``. Return a float.

    Examples
    --------
    >>> reward_fn(4, [1, 3, EOS, EOS]), reward_fn(4, [2, 2]), reward_fn(3, [EOS])
    (1.0, 0.0, 0.0)
    """
    raise NotImplementedError(
        "TODO: 0.0 without EOS; else check tokens before the first EOS are digits summing to target"
    )


def group_advantages(
    rewards: torch.Tensor, scale_by_std: bool = True, eps: float = 1e-4
) -> torch.Tensor:
    """Group-relative advantages (DeepSeekMath, section 4.1.2).

    ``A = (r - mean_group(r)) / (std_group(r) + eps)``. ``std`` is the unbiased
    sample std, as in TRL's ``GRPOTrainer``. With ``scale_by_std=False`` (Dr. GRPO)
    it is just ``r - mean_group(r)``: dividing by std up-weights groups that are
    almost all right or all wrong (low std), a question-difficulty bias.

    Parameters
    ----------
    rewards : torch.Tensor
        Shape ``(n_prompts, G)``: one row per group.
    scale_by_std : bool
        Divide by the group std (GRPO) or not (Dr. GRPO).
    eps : float
        Added to the std so a group with equal rewards gives zeros, not NaN.

    Returns
    -------
    torch.Tensor
        Shape ``(n_prompts, G)``.

    Notes
    -----
    Reduce over ``dim=1`` with ``keepdim=True`` so broadcasting works.
    ``Tensor.std`` is unbiased by default; keep it. Add ``eps`` to the std,
    not to the numerator.

    Examples
    --------
    >>> group_advantages(torch.tensor([[1.0, 0.0, 0.0, 1.0]]), scale_by_std=False)
    tensor([[ 0.5000, -0.5000, -0.5000,  0.5000]])
    """
    raise NotImplementedError(
        "TODO: subtract the per-row mean; divide by per-row std + eps only if scale_by_std"
    )


def kl_k3(logp: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    r"""Per-token unbiased KL estimator :math:`k_3` (DeepSeekMath eq. 4; Schulman 2020).

    :math:`\frac{\pi_{ref}}{\pi_\theta} - \log\frac{\pi_{ref}}{\pi_\theta} - 1`, which is
    always :math:`\ge 0` and estimates :math:`\mathrm{KL}(\pi_\theta \| \pi_{ref})` for
    tokens sampled from :math:`\pi_\theta`.

    Parameters
    ----------
    logp : torch.Tensor
        Log-probs of the sampled tokens under the current policy.
    logp_ref : torch.Tensor
        Log-probs of the same tokens under the reference policy.

    Returns
    -------
    torch.Tensor
        Same shape as ``logp``.

    Notes
    -----
    Check: it is 0 when the two are equal and positive otherwise.

    Examples
    --------
    >>> kl_k3(torch.tensor([-1.0]), torch.tensor([-1.0]))
    tensor([0.])
    """
    raise NotImplementedError("TODO: with d = logp_ref - logp, return exp(d) - d - 1")


def grpo_loss(
    logp: torch.Tensor,
    logp_old: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip_eps: float = 0.2,
    beta: float = 0.0,
    logp_ref: torch.Tensor | None = None,
    loss_type: LossType = "grpo",
) -> torch.Tensor:
    r"""Clipped GRPO policy loss with optional KL penalty.

    Per token: :math:`\ell_t = -[\min(\rho_t A, \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A)
    - \beta\, k_3]` with :math:`\rho_t = \exp(\log\pi - \log\pi_{old})`.
    Aggregation over the ``N`` sequences of length ``T``:

    - ``"grpo"``: mean over each sequence's own tokens, then mean over sequences
      (:math:`\frac{1}{G}\sum_i \frac{1}{|o_i|}\sum_t`). This favors short correct
      answers and long wrong ones (the length bias Dr. GRPO points out).
    - ``"dr_grpo"``: sum over all tokens divided by ``N * T``, a constant.

    Parameters
    ----------
    logp : torch.Tensor
        Shape ``(N, T)``. Current policy log-probs of the sampled tokens (with grad).
    logp_old : torch.Tensor
        Shape ``(N, T)``. Log-probs under the policy that sampled them (no grad).
    advantages : torch.Tensor
        Shape ``(N,)``. One advantage per sequence, shared by its tokens.
    mask : torch.Tensor
        Shape ``(N, T)``. 1 for generated tokens, 0 for padding.
    clip_eps : float
        PPO clip range :math:`\epsilon`.
    beta : float
        KL coefficient. ``0`` disables the KL term (common in 2025 RLVR recipes).
    logp_ref : torch.Tensor or None
        Shape ``(N, T)``. Needed when ``beta > 0``.
    loss_type : {"grpo", "dr_grpo"}
        Token aggregation.

    Returns
    -------
    torch.Tensor
        Scalar loss to minimize.

    Notes
    -----
    1. ``ratio = exp(logp - logp_old)``; broadcast ``advantages[:, None]`` over tokens.
    2. ``torch.min`` of the unclipped and clipped surrogate (``Tensor.clamp``).
    3. Negate (we minimize), add ``beta * kl_k3`` when ``beta > 0``, multiply by ``mask``.
    4. ``grpo``: per-sequence mean over ``mask.sum(-1)`` tokens, then mean.
       ``dr_grpo``: total sum divided by ``mask.numel()`` (``N * T``, a constant).
    Raise ``ValueError`` for an unknown ``loss_type`` or a missing ``logp_ref``.
    """
    raise NotImplementedError(
        "TODO: ratio=exp(logp-logp_old); -min(ratio*A, clip(ratio)*A) (+beta*k3); mask; aggregate"
    )


def train_grpo(
    policy: nn.Module,
    steps: int = 150,
    n_prompts: int = 16,
    group_size: int = 8,
    lr: float = 0.02,
    inner_steps: int = 2,
    clip_eps: float = 0.2,
    beta: float = 0.0,
    loss_type: LossType = "grpo",
    seed: int = 0,
) -> list[float]:
    """Train ``policy`` with GRPO on the toy task.

    Each step: sample ``n_prompts`` targets, repeat each ``group_size`` times,
    sample completions, score them with :func:`reward_fn`, compute group
    advantages, then take ``inner_steps`` optimizer steps on the same batch
    (``logp_old`` stays fixed, so the ratio and clipping matter after the first).

    Parameters
    ----------
    policy : nn.Module
        A :class:`TinyPolicy`. Trained in place.
    steps : int
        Number of sample-then-update rounds.
    n_prompts : int
        Prompts per round.
    group_size : int
        Completions per prompt (``G``).
    lr : float
        Adam learning rate.
    inner_steps : int
        Gradient steps per batch of samples.
    clip_eps : float
        PPO clip range.
    beta : float
        KL coefficient against a frozen copy of the initial policy.
    loss_type : {"grpo", "dr_grpo"}
        ``"dr_grpo"`` also turns off std scaling of advantages.
    seed : int
        Seed for prompt and completion sampling.

    Returns
    -------
    list[float]
        Mean reward of the sampled batch at each step.

    Notes
    -----
    Per step: ``targets = torch.randint(1, MAX_TARGET + 1, (n_prompts,), generator=gen)``
    then ``repeat_interleave(group_size)`` so each group is contiguous.
    Use :func:`sample_completions` and :func:`completion_logprobs`; compute
    ``logp_old`` (and ``logp_ref`` from ``copy.deepcopy`` of the initial policy
    when ``beta > 0``) under ``torch.no_grad()``. Reshape rewards to
    ``(n_prompts, group_size)`` for :func:`group_advantages`; Dr. GRPO uses
    ``scale_by_std=False``. Recompute ``logp`` with grad on every inner step.
    """
    raise NotImplementedError(
        "TODO: loop: sample groups, score, advantages, then inner_steps of grpo_loss + Adam"
    )
