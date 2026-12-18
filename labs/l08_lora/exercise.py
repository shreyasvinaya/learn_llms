"""L08 exercise: LoRA from scratch.

LoRA (Hu et al., 2021, arXiv:2106.09685) freezes a pretrained weight ``W0``
(shape ``(d_out, d_in)``) and learns a low-rank update ``(alpha / r) * B @ A`` with
``A`` of shape ``(r, d_in)`` and ``B`` of shape ``(d_out, r)``. ``B`` starts at zero.

Fill in every function that raises ``NotImplementedError``. Run the tests with::

    LAB_TARGET=exercise uv run pytest tests/labs/test_l08_lora.py -q
"""

from __future__ import annotations

import math  # noqa: F401  (you need math.sqrt for the A init)
from collections.abc import Iterable

import torch
from torch import nn


class LoRALinear(nn.Module):
    """A frozen ``nn.Linear`` plus a trainable low-rank update.

    Computes ``h = W0 x + b + (alpha / r) * B A dropout(x)`` (Hu et al., 2021, eq. 3).

    Parameters
    ----------
    base : nn.Linear
        The pretrained layer. Its parameters are frozen (``requires_grad=False``).
    r : int
        Rank of the update. Must be positive.
    alpha : float
        Scaling numerator. The update is multiplied by ``alpha / r``.
    dropout : float
        Dropout probability applied to the input of the LoRA branch only.

    Attributes
    ----------
    lora_A : nn.Parameter
        Shape ``(r, in_features)``, Kaiming-uniform init (as in Microsoft's ``loralib``/PEFT).
    lora_B : nn.Parameter
        Shape ``(out_features, r)``, zero init.
    scaling : float
        ``alpha / r``.
    """

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"r must be positive, got {r}")
        self.base = base
        self.r = r
        self.alpha = alpha
        self.dropout = nn.Dropout(dropout)
        # Hints:
        # - Freeze every parameter of self.base (requires_grad_(False)).
        # - self.scaling = alpha / r (not alpha, not 1 / r).
        # - lora_A: nn.Parameter of shape (r, in_features), then
        #   nn.init.kaiming_uniform_(..., a=math.sqrt(5)). It must NOT be zero,
        #   or no gradient ever reaches B (and B=0 kills A's gradient too).
        # - lora_B: nn.Parameter of zeros, shape (out_features, r).
        # - base.weight.new_empty(...) / new_zeros(...) copy its dtype and device.
        raise NotImplementedError("TODO: freeze base, set scaling, create lora_A and lora_B")

    def delta_weight(self) -> torch.Tensor:
        """Return the dense update ``(alpha / r) * B @ A``.

        Returns
        -------
        torch.Tensor
            Shape ``(out_features, in_features)``, same as ``base.weight``.
        """
        raise NotImplementedError("TODO: return scaling times the product of B and A")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the frozen layer plus the low-rank branch.

        Hints: compute the branch as two thin matmuls on the dropped-out input,
        ``dropout(x) @ A^T @ B^T``, then scale it. Do not build ``B @ A`` here.
        Dropout touches only the LoRA branch; the base path sees the raw ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(..., in_features)``.

        Returns
        -------
        torch.Tensor
            Shape ``(..., out_features)``.
        """
        raise NotImplementedError("TODO: base(x) + scaling * (dropout(x) @ A.T @ B.T)")

    def merge(self) -> nn.Linear:
        """Fold the update into a plain ``nn.Linear`` with ``W = W0 + (alpha / r) B A``.

        Hints: build a new ``nn.Linear`` with the same shapes, bias flag, dtype and
        device; copy weights inside ``torch.no_grad()``; keep the bias unchanged.

        Returns
        -------
        nn.Linear
            A new layer with the same bias as ``base``. Its parameters are frozen.
        """
        raise NotImplementedError("TODO: new nn.Linear, weight W0 + delta_weight(), same bias")


def apply_lora(
    model: nn.Module, target_names: Iterable[str], r: int, alpha: float, dropout: float = 0.0
) -> nn.Module:
    """Freeze ``model`` and wrap the targeted ``nn.Linear`` layers with :class:`LoRALinear`.

    A layer is targeted when the last component of its dotted name is in
    ``target_names`` (PEFT's ``target_modules`` convention, e.g. ``q_proj``).

    Hints:

    - ``model.requires_grad_(False)`` freezes everything first.
    - Collect ``(name, module)`` pairs from ``model.named_modules()`` into a list
      before you replace anything.
    - ``name.rpartition(".")`` gives ``(parent_name, ".", child)``;
      ``model.get_submodule(parent_name)`` gives the parent; ``setattr`` swaps the child.

    Parameters
    ----------
    model : nn.Module
        Model to adapt. Modified in place.
    target_names : Iterable[str]
        Short module names to wrap, for example ``["q_proj", "v_proj"]``.
    r : int
        LoRA rank.
    alpha : float
        LoRA scaling numerator.
    dropout : float
        LoRA dropout.

    Returns
    -------
    nn.Module
        The same ``model``. Only LoRA ``A`` and ``B`` are trainable.
    """
    raise NotImplementedError("TODO: freeze model, then replace targeted nn.Linear with LoRALinear")


def merge_lora(model: nn.Module) -> nn.Module:
    """Replace every :class:`LoRALinear` in ``model`` by its merged ``nn.Linear``.

    Hints: same collect-then-``setattr`` pattern as :func:`apply_lora`, using
    :meth:`LoRALinear.merge`.

    Parameters
    ----------
    model : nn.Module
        Model containing LoRA layers. Modified in place.

    Returns
    -------
    nn.Module
        The same ``model`` with no :class:`LoRALinear` left.
    """
    raise NotImplementedError("TODO: swap each LoRALinear for layer.merge()")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Count trainable and total parameters (provided).

    Parameters
    ----------
    model : nn.Module
        Any module.

    Returns
    -------
    tuple[int, int]
        ``(trainable, total)``.
    """
    params = list(model.parameters())
    return sum(p.numel() for p in params if p.requires_grad), sum(p.numel() for p in params)
