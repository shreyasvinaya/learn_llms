r"""L08 reference solution: LoRA from scratch.

LoRA (Hu et al., 2021, "LoRA: Low-Rank Adaptation of Large Language Models",
arXiv:2106.09685) freezes a pretrained weight :math:`W_0 \in \mathbb{R}^{d_{out} \times d_{in}}`
and learns a low-rank update :math:`\Delta W = \frac{\alpha}{r} B A` with
:math:`A \in \mathbb{R}^{r \times d_{in}}`, :math:`B \in \mathbb{R}^{d_{out} \times r}`.
``B`` starts at zero, so the adapted model is exactly the base model at step 0.
"""

from __future__ import annotations

import math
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

    Examples
    --------
    >>> layer = LoRALinear(nn.Linear(8, 4), r=2, alpha=4.0)
    >>> tuple(layer.lora_A.shape), tuple(layer.lora_B.shape), layer.scaling
    ((2, 8), (4, 2), 2.0)
    """

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"r must be positive, got {r}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        w = base.weight  # new_* tensors copy its dtype and device
        self.lora_A = nn.Parameter(w.new_empty(r, base.in_features))
        self.lora_B = nn.Parameter(w.new_zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)

    def delta_weight(self) -> torch.Tensor:
        """Return the dense update ``(alpha / r) * B @ A``.

        Returns
        -------
        torch.Tensor
            Shape ``(out_features, in_features)``, same as ``base.weight``.
        """
        return self.scaling * (self.lora_B @ self.lora_A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the frozen layer plus the low-rank branch.

        The branch is computed as ``x A^T B^T`` (two thin matmuls), never by
        materializing ``B A``: that costs ``r * (d_in + d_out)`` FLOPs per token
        instead of ``d_in * d_out``.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(..., in_features)``.

        Returns
        -------
        torch.Tensor
            Shape ``(..., out_features)``.
        """
        lora = self.dropout(x) @ self.lora_A.T @ self.lora_B.T
        return self.base(x) + self.scaling * lora

    def merge(self) -> nn.Linear:
        """Fold the update into a plain ``nn.Linear`` with ``W = W0 + (alpha / r) B A``.

        The merged layer has no extra inference cost (Hu et al., 2021, section 4.1).

        Returns
        -------
        nn.Linear
            A new layer with the same bias as ``base``. Its parameters are frozen.
        """
        base = self.base
        merged = nn.Linear(
            base.in_features,
            base.out_features,
            bias=base.bias is not None,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        with torch.no_grad():
            merged.weight.copy_(base.weight + self.delta_weight())
            if base.bias is not None and merged.bias is not None:
                merged.bias.copy_(base.bias)
        merged.requires_grad_(False)
        return merged


def apply_lora(
    model: nn.Module, target_names: Iterable[str], r: int, alpha: float, dropout: float = 0.0
) -> nn.Module:
    """Freeze ``model`` and wrap the targeted ``nn.Linear`` layers with :class:`LoRALinear`.

    A layer is targeted when the last component of its dotted name is in
    ``target_names`` (PEFT's ``target_modules`` convention, e.g. ``q_proj``).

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

    Examples
    --------
    >>> m = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
    >>> m = apply_lora(m, ["0"], r=2, alpha=2.0)
    >>> type(m[0]).__name__, type(m[2]).__name__
    ('LoRALinear', 'Linear')
    """
    targets = set(target_names)
    model.requires_grad_(False)
    # Collect first: replacing children while iterating named_modules is unsafe.
    to_wrap = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] in targets
    ]
    for name, mod in to_wrap:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        setattr(parent, child, LoRALinear(mod, r=r, alpha=alpha, dropout=dropout))
    return model


def merge_lora(model: nn.Module) -> nn.Module:
    """Replace every :class:`LoRALinear` in ``model`` by its merged ``nn.Linear``.

    Parameters
    ----------
    model : nn.Module
        Model containing LoRA layers. Modified in place.

    Returns
    -------
    nn.Module
        The same ``model`` with no :class:`LoRALinear` left.
    """
    to_merge = [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    for name, mod in to_merge:
        parent_name, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent_name), child, mod.merge())
    return model


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Count trainable and total parameters.

    Parameters
    ----------
    model : nn.Module
        Any module.

    Returns
    -------
    tuple[int, int]
        ``(trainable, total)``.

    Examples
    --------
    >>> count_parameters(nn.Linear(3, 2))
    (8, 8)
    """
    params = list(model.parameters())
    return sum(p.numel() for p in params if p.requires_grad), sum(p.numel() for p in params)
