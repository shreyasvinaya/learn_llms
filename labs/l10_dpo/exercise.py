r"""L10 exercise: DPO loss and Bradley-Terry reward modeling.

DPO (Rafailov et al., 2023, "Direct Preference Optimization: Your Language
Model is Secretly a Reward Model", arXiv:2305.18290) trains the policy
:math:`\pi_\theta` directly on preference pairs :math:`(x, y_w, y_l)`:

.. math::

    \mathcal{L}_{DPO} = -\log \sigma\Big(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)}
                         - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\Big)

The implicit reward of a response is :math:`\hat r(x, y) = \beta \log \frac{\pi_\theta(y|x)}
{\pi_{ref}(y|x)}`. A reward model trained with the Bradley-Terry loss
:math:`-\log \sigma(r(x, y_w) - r(x, y_l))` (Ouyang et al., 2022, arXiv:2203.02155)
is the explicit counterpart.

Fill in every function that raises ``NotImplementedError``. Run the tests with::

    LAB_TARGET=exercise uv run pytest tests/labs/test_l10_dpo.py -q
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: F401  (you need F.logsigmoid)

IGNORE_INDEX = -100


def sequence_logprobs(
    logits: torch.Tensor, labels: torch.Tensor, average: bool = False
) -> torch.Tensor:
    r"""Sum (or mean) of the log-probabilities of the response tokens.

    Labels are aligned with ``input_ids`` (the L09 convention): position ``t``
    of ``logits`` scores ``labels[t + 1]``. Tokens with label ``-100``
    (prompt, padding) are left out.

    Parameters
    ----------
    logits : torch.Tensor
        Shape ``(batch, seq, vocab)``.
    labels : torch.Tensor
        Shape ``(batch, seq)``, int64, ``-100`` where not scored.
    average : bool
        If ``True``, divide by the number of scored tokens (length-normalized,
        as in SimPO / IPO variants). DPO uses the sum.

    Returns
    -------
    torch.Tensor
        Shape ``(batch,)``: :math:`\log \pi(y|x) = \sum_t \log \pi(y_t | x, y_{<t})`.

    Notes
    -----
    Drop the last logit step and the first label so position ``t`` scores token ``t+1``.
    ``torch.gather`` cannot take ``-100``: replace masked labels by any valid id first,
    then multiply the gathered log-probs by the mask. Use ``log_softmax``, not
    ``log(softmax)`` (it underflows).

    Examples
    --------
    >>> logits = torch.zeros(1, 3, 4)  # uniform over 4 tokens
    >>> sequence_logprobs(logits, torch.tensor([[-100, 1, 2]]))  # 2 tokens x log(1/4)
    tensor([-2.7726])
    """
    raise NotImplementedError(
        "TODO: shift by one, log_softmax, gather label log-probs, mask -100, sum per row"
    )


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""DPO loss (Rafailov et al., 2023, eq. 7) and the implicit rewards.

    With :math:`h = \beta[(\log\pi_\theta(y_w) - \log\pi_{ref}(y_w))
    - (\log\pi_\theta(y_l) - \log\pi_{ref}(y_l))]`, the per-pair loss is
    :math:`-(1 - \epsilon)\log\sigma(h) - \epsilon\log\sigma(-h)`.
    :math:`\epsilon` = ``label_smoothing`` is "conservative DPO" (cDPO, Mitchell 2023):
    it assumes each label is flipped with probability :math:`\epsilon`.

    Parameters
    ----------
    policy_chosen_logps, policy_rejected_logps : torch.Tensor
        Shape ``(batch,)``. Sequence log-probs under the policy.
    ref_chosen_logps, ref_rejected_logps : torch.Tensor
        Shape ``(batch,)``. Sequence log-probs under the frozen reference.
    beta : float
        Strength of the implicit KL constraint. Small beta lets the policy move
        far from the reference; large beta keeps it close.
    label_smoothing : float
        cDPO label noise :math:`\epsilon` in ``[0, 0.5)``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ``(loss, chosen_rewards, rejected_rewards)``: scalar mean loss, and the
        detached implicit rewards :math:`\beta(\log\pi_\theta - \log\pi_{ref})`, each ``(batch,)``.

    Notes
    -----
    Use ``F.logsigmoid`` for stability. With ``label_smoothing`` eps the per-pair loss is
    ``-(1 - eps) * logsigmoid(h) - eps * logsigmoid(-h)``. Return the batch mean.
    The rewards are logged, not trained through: ``.detach()`` them.

    Examples
    --------
    >>> z = torch.zeros(1)
    >>> loss, rc, rr = dpo_loss(z, z, z, z)  # policy == reference
    >>> round(loss.item(), 4)  # log 2
    0.6931
    """
    raise NotImplementedError(
        "TODO: h = beta * (chosen log-ratio - rejected log-ratio); loss = -logsigmoid(h)"
    )


def bradley_terry_loss(
    chosen_rewards: torch.Tensor, rejected_rewards: torch.Tensor, margin: torch.Tensor | None = None
) -> torch.Tensor:
    r"""Reward-model loss under the Bradley-Terry preference model.

    :math:`P(y_w \succ y_l) = \sigma(r_w - r_l)`, so the negative log-likelihood
    is :math:`-\log\sigma(r_w - r_l - m)`. The optional margin :math:`m` (Llama 2,
    Touvron et al., 2023) asks for a larger gap on pairs rated "much better".

    Parameters
    ----------
    chosen_rewards, rejected_rewards : torch.Tensor
        Shape ``(batch,)``. Scalar rewards from the reward model.
    margin : torch.Tensor or None
        Shape ``(batch,)``, non-negative. ``None`` means zero.

    Returns
    -------
    torch.Tensor
        Scalar mean loss.

    Notes
    -----
    This is binary cross-entropy on the reward difference with target 1.

    Examples
    --------
    >>> round(bradley_terry_loss(torch.zeros(1), torch.zeros(1)).item(), 4)
    0.6931
    """
    raise NotImplementedError("TODO: -logsigmoid(chosen - rejected - margin).mean()")


def reward_accuracy(chosen_rewards: torch.Tensor, rejected_rewards: torch.Tensor) -> float:
    """Fraction of pairs where the chosen response gets the strictly higher reward.

    Parameters
    ----------
    chosen_rewards, rejected_rewards : torch.Tensor
        Shape ``(batch,)``.

    Returns
    -------
    float
        Accuracy in ``[0, 1]``.

    Examples
    --------
    >>> reward_accuracy(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]))
    0.5
    """
    return (chosen_rewards > rejected_rewards).float().mean().item()
