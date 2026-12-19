r"""L17 solution: parallelism by hand (DDP, ZeRO-1, ZeRO-3, tensor parallel) on CPU.

Every strategy runs in real separate processes that talk through
``torch.distributed`` with the ``gloo`` backend (it works on CPU). Each result is
checked against one process that sees the whole batch.

Parts
-----
1. Data parallel (DDP). Each rank computes gradients on its slice of the batch,
   then all ranks average them with an all-reduce. Then the same with buckets:
   many small gradients are packed into one flat buffer per all-reduce.
   Source: Li et al., 2020, "PyTorch Distributed: Experiences on Accelerating Data
   Parallel Training", arXiv:2006.15704.
2. ZeRO-1 and ZeRO-3. ZeRO-1 shards the Adam moments: reduce-scatter the gradients,
   update your own slice, all-gather the parameters. ZeRO-3 also shards the
   parameters: all-gather a layer just before its forward and again before its
   backward, and drop the full copy right after use.
   Source: Rajbhandari et al., 2019, "ZeRO: Memory Optimizations Toward Training
   Trillion Parameter Models", arXiv:1910.02054; Zhao et al., 2023, "PyTorch FSDP:
   Experiences on Scaling Fully Sharded Data Parallel", arXiv:2304.11277.
3. Tensor parallel MLP. The first weight is split by columns, the second by rows,
   and one all-reduce in the forward pass joins the partial outputs.
   Source: Shoeybi et al., 2019, "Megatron-LM: Training Multi-Billion Parameter
   Language Models Using Model Parallelism", arXiv:1909.08053.
4. Communication volume. Bytes each rank sends per step, from the ring cost model
   taught in lesson M13, checked against what the code above really sends.

Collectives API: https://docs.pytorch.org/docs/stable/distributed.html
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn

# The tiny model used by DDP and ZeRO: 144 + 51 = 195 parameters. 195 is odd on
# purpose, so ZeRO must zero-pad the flat vector to split it over 2 or 4 ranks.
D_IN, D_HIDDEN, D_OUT = 8, 16, 3
TP_TOKENS, TP_H, TP_F = 8, 8, 32  # the tensor-parallel MLP: tokens, model width, MLP width
DTYPE = torch.float64  # float64 so that sums in a different order agree to ~1e-15

Op = Literal["all_reduce", "all_gather", "reduce_scatter", "all_to_all"]
Strategy = Literal["ddp", "zero1", "zero3", "tp"]

# Every collective wrapper below appends (op, payload bytes) here. Each process has its
# own copy of this list, so it is the log of one rank.
COMM_LOG: list[tuple[Op, int]] = []


# ============================================================ provided: processes


def worker_device() -> torch.device:
    """Return the device a worker should use (provided).

    ``cuda:<local rank>`` when the process group uses NCCL, else CPU.

    Returns
    -------
    torch.device
        The device for this rank's tensors.
    """
    if dist.is_initialized() and dist.get_backend() == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _worker_entry(
    rank: int,
    fn: Callable[..., Any],
    world_size: int,
    init_file: str,
    result_dir: str,
    args: tuple[Any, ...],
    timeout_s: float,
) -> None:
    """Run ``fn(rank, world_size, *args)`` inside a gloo process group (provided).

    The result, or the error, is saved to ``result_dir/rank<r>.pt`` so the parent can
    read it. The process group is always destroyed.

    Parameters
    ----------
    rank : int
        This process's rank.
    fn : Callable[..., Any]
        A module-level function, so that ``spawn`` can pickle it.
    world_size : int
        Number of processes.
    init_file : str
        Path of a file that does not exist yet; used for ``file://`` rendezvous.
    result_dir : str
        Directory for the result files.
    args : tuple[Any, ...]
        Extra arguments for ``fn``.
    timeout_s : float
        Timeout for every collective, in seconds.
    """
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=timeout_s),
    )
    try:
        payload = _capture(fn, rank, world_size, *args)
    finally:
        dist.destroy_process_group()
    torch.save(payload, Path(result_dir) / f"rank{rank}.pt")


def run_distributed(
    fn: Callable[..., Any], world_size: int, *args: Any, timeout_s: float = 60.0
) -> list[Any]:
    """Run ``fn(rank, world_size, *args)`` on ``world_size`` CPU processes (provided).

    Uses ``torch.multiprocessing.spawn`` and the gloo backend with a ``file://``
    rendezvous in a fresh temporary directory, so two runs never share a port.

    Parameters
    ----------
    fn : Callable[..., Any]
        A function defined at module level (spawn must pickle it by name).
    world_size : int
        Number of processes.
    *args : Any
        Extra arguments for ``fn``. They must be picklable.
    timeout_s : float
        Timeout for every collective, in seconds.

    Returns
    -------
    list[Any]
        ``fn``'s return value for each rank, in rank order.

    Raises
    ------
    NotImplementedError
        If any rank raised ``NotImplementedError`` (a TODO in the exercise).
    RuntimeError
        If any rank raised another error; the message holds its traceback.

    Examples
    --------
    >>> run_distributed(_rank_times_ten, 2)  # doctest: +SKIP
    [0, 10]
    """
    tmp = tempfile.mkdtemp(prefix="l17_")
    try:
        mp.spawn(
            _worker_entry,
            args=(fn, world_size, os.path.join(tmp, "init"), tmp, args, timeout_s),
            nprocs=world_size,
            join=True,
        )
        payloads = [
            torch.load(Path(tmp) / f"rank{r}.pt", weights_only=True) for r in range(world_size)
        ]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return [_unwrap(p, r) for r, p in enumerate(payloads)]


def _rank_times_ten(rank: int, world_size: int) -> int:
    """Return ``10 * rank`` (a smoke test for ``run_distributed``; provided).

    Parameters
    ----------
    rank : int
        This process's rank.
    world_size : int
        Number of processes (unused).

    Returns
    -------
    int
        ``10 * rank``.
    """
    return 10 * rank


# ============================================================ provided: collectives that log


def all_reduce_(t: torch.Tensor) -> torch.Tensor:
    """Sum ``t`` over all ranks, in place, and log the call (provided).

    Parameters
    ----------
    t : torch.Tensor
        The same shape on every rank.

    Returns
    -------
    torch.Tensor
        ``t``, now holding the sum.
    """
    COMM_LOG.append(("all_reduce", t.numel() * t.element_size()))
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


def all_gather_flat(shard: torch.Tensor, world_size: int) -> torch.Tensor:
    """Concatenate the 1-D ``shard`` of every rank, in rank order (provided).

    The log records the bytes of the full output.

    Parameters
    ----------
    shard : torch.Tensor
        1-D, the same length on every rank.
    world_size : int
        Number of ranks.

    Returns
    -------
    torch.Tensor
        1-D, length ``world_size * len(shard)``.
    """
    out = torch.empty(shard.numel() * world_size, dtype=shard.dtype, device=shard.device)
    COMM_LOG.append(("all_gather", out.numel() * out.element_size()))
    dist.all_gather_into_tensor(out, shard.contiguous())
    return out


def reduce_scatter_flat(full: torch.Tensor, world_size: int) -> torch.Tensor:
    """Sum the 1-D ``full`` over ranks and return this rank's slice (provided).

    Rank ``r`` gets ``sum_over_ranks(full)[r*k:(r+1)*k]`` with
    ``k = len(full) // world_size``. The log records the bytes of ``full``.

    Gloo in torch 2.16 supports ``reduce_scatter_tensor`` and ``all_to_all_single`` on
    CPU (checked on this course's machine, Dec 2026; the backend table in the docs still
    marks gloo all-to-all as unsupported). If a backend lacks reduce-scatter, build it
    from another collective. The two fallbacks cost different amounts, with
    ``S`` the bytes of ``full`` and ``P`` the world size:

    - all-reduce, then keep your slice: sends ``2 (P-1)/P * S`` per rank, twice a
      real reduce-scatter, and every rank does the whole sum.
    - all-to-all of the ``P`` chunks (chunk ``j`` goes to rank ``j``), then a local
      sum of the ``P`` chunks you receive: sends ``(P-1)/P * S`` per rank, the same
      bytes as a ring reduce-scatter, but each rank talks to ``P-1`` peers at once
      and stores ``P`` chunks before it sums them.

    Parameters
    ----------
    full : torch.Tensor
        1-D, length divisible by ``world_size``.
    world_size : int
        Number of ranks.

    Returns
    -------
    torch.Tensor
        1-D, length ``len(full) // world_size``: this rank's slice of the sum.
    """
    if full.numel() % world_size:
        raise ValueError(f"length {full.numel()} not divisible by world_size {world_size}")
    out = torch.empty(full.numel() // world_size, dtype=full.dtype, device=full.device)
    COMM_LOG.append(("reduce_scatter", full.numel() * full.element_size()))
    dist.reduce_scatter_tensor(out, full.contiguous(), op=dist.ReduceOp.SUM)
    return out


# ============================================================ provided: model, data, AdamW


class TinyMLP(nn.Module):
    """``fc2(tanh(fc1(x)))``, float64 (provided).

    Parameters
    ----------
    d_in, d_hidden, d_out : int
        Layer widths.
    """

    def __init__(self, d_in: int = D_IN, d_hidden: int = D_HIDDEN, d_out: int = D_OUT) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden, dtype=DTYPE)
        self.fc2 = nn.Linear(d_hidden, d_out, dtype=DTYPE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the MLP.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(batch, d_in)``.

        Returns
        -------
        torch.Tensor
            Shape ``(batch, d_out)``.
        """
        return self.fc2(torch.tanh(self.fc1(x)))


def make_model(seed: int) -> TinyMLP:
    """Build the same ``TinyMLP`` on every rank from ``seed`` (provided).

    Parameters
    ----------
    seed : int
        Seed for the initial weights.

    Returns
    -------
    TinyMLP
        A freshly initialized model on CPU.
    """
    torch.manual_seed(seed)
    return TinyMLP()


def make_batches(seed: int, n_steps: int, batch_size: int = 8) -> list[tuple[torch.Tensor, ...]]:
    """Make ``n_steps`` regression batches ``(x, y)`` (provided).

    Parameters
    ----------
    seed : int
        Seed for the data.
    n_steps : int
        Number of batches.
    batch_size : int
        Rows per (global) batch.

    Returns
    -------
    list[tuple[torch.Tensor, ...]]
        Each ``x`` has shape ``(batch_size, D_IN)`` and each ``y`` ``(batch_size, D_OUT)``.
    """
    g = torch.Generator().manual_seed(seed + 1)
    return [
        (
            torch.randn(batch_size, D_IN, generator=g, dtype=DTYPE),
            torch.randn(batch_size, D_OUT, generator=g, dtype=DTYPE),
        )
        for _ in range(n_steps)
    ]


def shard_batch(t: torch.Tensor, rank: int, world_size: int) -> torch.Tensor:
    """Return rank ``rank``'s contiguous slice of the batch dimension (provided).

    Parameters
    ----------
    t : torch.Tensor
        Shape ``(batch, ...)`` with ``batch`` divisible by ``world_size``.
    rank : int
        This rank.
    world_size : int
        Number of ranks.

    Returns
    -------
    torch.Tensor
        Shape ``(batch // world_size, ...)``.

    Examples
    --------
    >>> shard_batch(torch.arange(4), 1, 2)
    tensor([2, 3])
    """
    if t.shape[0] % world_size:
        raise ValueError("batch size must be divisible by world_size")
    return t.chunk(world_size)[rank]


def flat_params(model: nn.Module) -> torch.Tensor:
    """Concatenate all parameters into one detached 1-D tensor (provided).

    Parameters
    ----------
    model : nn.Module
        Any model.

    Returns
    -------
    torch.Tensor
        1-D, in ``model.parameters()`` order.
    """
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def flat_grads(model: nn.Module) -> torch.Tensor:
    """Concatenate all gradients into one 1-D tensor (provided).

    Parameters
    ----------
    model : nn.Module
        A model after ``backward()``.

    Returns
    -------
    torch.Tensor
        1-D, in ``model.parameters()`` order.
    """
    grads = []
    for p in model.parameters():
        if p.grad is None:
            raise ValueError("every parameter needs a gradient")
        grads.append(p.grad.reshape(-1))
    return torch.cat(grads)


def load_flat_params_(model: nn.Module, flat: torch.Tensor) -> None:
    """Copy a 1-D tensor back into the model's parameters, in place (provided).

    Parameters
    ----------
    model : nn.Module
        The model to overwrite.
    flat : torch.Tensor
        1-D with at least as many elements as the model has parameters.
    """
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(flat[offset : offset + n].view_as(p))
            offset += n


def pad_to_multiple(t: torch.Tensor, multiple: int) -> torch.Tensor:
    """Right-pad a 1-D tensor with zeros so its length divides by ``multiple`` (provided).

    Parameters
    ----------
    t : torch.Tensor
        1-D tensor.
    multiple : int
        The length must become a multiple of this.

    Returns
    -------
    torch.Tensor
        ``t`` itself if no padding is needed, else a padded copy.

    Examples
    --------
    >>> pad_to_multiple(torch.ones(3), 2)
    tensor([1., 1., 1., 0.])
    """
    extra = (-t.numel()) % multiple
    return F.pad(t, (0, extra)) if extra else t


@dataclass
class AdamWConfig:
    """AdamW hyperparameters (provided). Same defaults as the tests."""

    lr: float = 1e-2
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.1


@dataclass
class AdamShard:
    """Adam state for one slice of the parameters (provided).

    Attributes
    ----------
    m, v : torch.Tensor
        First and second moments, same shape as the slice.
    step : int
        Number of updates done so far.
    """

    m: torch.Tensor
    v: torch.Tensor
    step: int = 0


def adamw_update_(p: torch.Tensor, g: torch.Tensor, state: AdamShard, cfg: AdamWConfig) -> None:
    """One AdamW update of ``p`` in place, same math as ``torch.optim.AdamW`` (provided).

    AdamW is element-wise: each number is updated from its own gradient and moments.
    That is why ZeRO can cut the flat parameter vector anywhere. Source: Loshchilov
    and Hutter, 2017, "Decoupled Weight Decay Regularization", arXiv:1711.05101.

    Parameters
    ----------
    p : torch.Tensor
        Parameters (or a slice of them), updated in place.
    g : torch.Tensor
        Gradient, same shape as ``p``.
    state : AdamShard
        Moments for ``p``, updated in place.
    cfg : AdamWConfig
        Hyperparameters.
    """
    with torch.no_grad():
        state.step += 1
        p.mul_(1 - cfg.lr * cfg.weight_decay)
        state.m.mul_(cfg.beta1).add_(g, alpha=1 - cfg.beta1)
        state.v.mul_(cfg.beta2).addcmul_(g, g, value=1 - cfg.beta2)
        bc1 = 1 - cfg.beta1**state.step
        bc2 = 1 - cfg.beta2**state.step
        denom = (state.v.sqrt() / math.sqrt(bc2)).add_(cfg.eps)
        p.addcdiv_(state.m, denom, value=-cfg.lr / bc1)


def reference_train(
    seed: int,
    n_steps: int,
    optimizer: Literal["sgd", "adamw"],
    sgd_lr: float = 0.1,
    cfg: AdamWConfig | None = None,
) -> dict[str, torch.Tensor]:
    """Train ``make_model(seed)`` in one process on the full batches (provided).

    This is the ground truth every parallel run must match. It uses the built-in
    ``torch.optim.SGD`` or ``torch.optim.AdamW``.

    Parameters
    ----------
    seed : int
        Seed for the model and data.
    n_steps : int
        Number of optimizer steps.
    optimizer : {"sgd", "adamw"}
        Which optimizer.
    sgd_lr : float
        Learning rate for SGD.
    cfg : AdamWConfig or None
        AdamW hyperparameters (default ``AdamWConfig()``).

    Returns
    -------
    dict[str, torch.Tensor]
        ``"params"`` (flat). For AdamW also ``"exp_avg"`` and ``"exp_avg_sq"`` (flat).
    """
    cfg = cfg or AdamWConfig()
    model = make_model(seed)
    opt: torch.optim.Optimizer
    if optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=sgd_lr)
    else:
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.lr,
            betas=(cfg.beta1, cfg.beta2),
            eps=cfg.eps,
            weight_decay=cfg.weight_decay,
        )
    for x, y in make_batches(seed, n_steps):
        opt.zero_grad()
        F.mse_loss(model(x), y).backward()
        opt.step()
    out = {"params": flat_params(model)}
    if optimizer == "adamw":
        for key in ("exp_avg", "exp_avg_sq"):
            out[key] = torch.cat([opt.state[p][key].reshape(-1) for p in model.parameters()])
    return out


# ============================================================ part 1: data parallel


def allreduce_gradients(model: nn.Module, world_size: int) -> None:
    """Average every parameter's gradient over all ranks, one all-reduce per tensor.

    After this call every rank holds the gradient of the full-batch mean loss,
    because the mean of the per-shard mean gradients (equal shard sizes) is the
    full-batch mean gradient.

    Parameters
    ----------
    model : nn.Module
        A model after ``backward()`` on this rank's shard.
    world_size : int
        Number of ranks.
    """
    for p in model.parameters():
        if p.grad is not None:
            all_reduce_(p.grad)
            p.grad.div_(world_size)


def make_buckets(sizes_bytes: list[int], bucket_bytes: int) -> list[list[int]]:
    """Group parameter indices into buckets of at most ``bucket_bytes`` bytes.

    The design is yours within this contract:

    - every index ``0..n-1`` is in exactly one bucket;
    - each bucket is a run of neighbouring indices, and reading the buckets in
      order gives ``0..n-1`` either forward or backward (PyTorch DDP goes
      backward, because backward produces the last layer's gradients first);
    - a bucket holds at most ``bucket_bytes``, except a single tensor that is
      larger than ``bucket_bytes`` alone, which gets its own bucket;
    - a bucket closes only when the next tensor would not fit, so two
      neighbouring buckets together always exceed ``bucket_bytes``.

    Parameters
    ----------
    sizes_bytes : list[int]
        Bytes of each parameter's gradient, in ``model.parameters()`` order.
    bucket_bytes : int
        Target bucket size in bytes (PyTorch's default is 25 MiB).

    Returns
    -------
    list[list[int]]
        Parameter indices per bucket.

    Examples
    --------
    >>> make_buckets([1024, 128, 512, 32], 600)
    [[3, 2], [1], [0]]
    """
    buckets: list[list[int]] = []
    current: list[int] = []
    current_bytes = 0
    for i in reversed(range(len(sizes_bytes))):
        if current and current_bytes + sizes_bytes[i] > bucket_bytes:
            buckets.append(current)
            current, current_bytes = [], 0
        current.append(i)
        current_bytes += sizes_bytes[i]
    if current:
        buckets.append(current)
    return buckets


def bucketed_allreduce_gradients(
    model: nn.Module, buckets: list[list[int]], world_size: int
) -> None:
    """Average gradients with one all-reduce per bucket instead of per tensor.

    Each bucket's gradients are copied into one flat buffer, the buffer is
    all-reduced and averaged, and the result is copied back into each ``.grad``.
    Fewer, larger messages pay the per-message latency fewer times.

    Parameters
    ----------
    model : nn.Module
        A model after ``backward()`` on this rank's shard.
    buckets : list[list[int]]
        Output of ``make_buckets``.
    world_size : int
        Number of ranks.
    """
    params = list(model.parameters())
    for bucket in buckets:
        grads = []
        for i in bucket:
            g = params[i].grad
            if g is None:
                raise ValueError("every parameter needs a gradient")
            grads.append(g)
        flat = torch.cat([g.reshape(-1) for g in grads])
        all_reduce_(flat)
        flat.div_(world_size)
        offset = 0
        for g in grads:
            g.copy_(flat[offset : offset + g.numel()].view_as(g))
            offset += g.numel()


def ddp_worker(
    rank: int, world_size: int, seed: int, n_steps: int, bucket_bytes: int | None
) -> dict[str, Any]:
    """Train with hand-made data parallelism and SGD (lr 0.1) (provided).

    Parameters
    ----------
    rank : int
        This rank.
    world_size : int
        Number of ranks.
    seed : int
        Seed for model and data (the same on every rank).
    n_steps : int
        Number of steps.
    bucket_bytes : int or None
        ``None``: one all-reduce per tensor. Else: bucketed all-reduce.

    Returns
    -------
    dict[str, Any]
        ``"params"`` (flat, CPU) and ``"log"`` (this rank's ``COMM_LOG``).
    """
    COMM_LOG.clear()
    dev = worker_device()
    model = make_model(seed).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sizes = [p.numel() * p.element_size() for p in model.parameters()]
    buckets = make_buckets(sizes, bucket_bytes) if bucket_bytes is not None else None
    for x, y in make_batches(seed, n_steps):
        xs, ys = shard_batch(x, rank, world_size).to(dev), shard_batch(y, rank, world_size).to(dev)
        opt.zero_grad()
        F.mse_loss(model(xs), ys).backward()
        if buckets is None:
            allreduce_gradients(model, world_size)
        else:
            bucketed_allreduce_gradients(model, buckets, world_size)
        opt.step()
    return {"params": flat_params(model).cpu(), "log": list(COMM_LOG)}


# ============================================================ part 2a: ZeRO-1


def zero1_step(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    state: AdamShard,
    cfg: AdamWConfig,
    rank: int,
    world_size: int,
) -> float:
    """One ZeRO-1 AdamW step: optimizer state sharded, parameters replicated.

    Every rank holds the full model but only the Adam moments of its own slice
    (``state``) of the flat, zero-padded parameter vector. One step: local
    forward/backward on ``(x, y)``; reduce-scatter the flat gradient so each rank
    gets the averaged gradient of only its slice; AdamW on that slice; all-gather
    the updated slices so every rank has the full new parameters again.

    Reduce-scatter + all-gather moves the same bytes as one all-reduce, so ZeRO-1
    costs DDP's communication but stores ``1/world_size`` of the optimizer state.

    Parameters
    ----------
    model : nn.Module
        This rank's full replica, updated in place.
    x, y : torch.Tensor
        This rank's shard of the batch.
    state : AdamShard
        Moments for this rank's slice, each of length
        ``ceil(n_params / world_size)``.
    cfg : AdamWConfig
        Hyperparameters.
    rank : int
        This rank.
    world_size : int
        Number of ranks.

    Returns
    -------
    float
        The local loss.
    """
    model.zero_grad(set_to_none=True)
    loss = F.mse_loss(model(x), y)
    loss.backward()
    n = sum(p.numel() for p in model.parameters())
    g_shard = reduce_scatter_flat(pad_to_multiple(flat_grads(model), world_size), world_size)
    g_shard.div_(world_size)
    p_shard = pad_to_multiple(flat_params(model), world_size).chunk(world_size)[rank].clone()
    adamw_update_(p_shard, g_shard, state, cfg)
    load_flat_params_(model, all_gather_flat(p_shard, world_size)[:n])
    return loss.item()


def zero1_worker(rank: int, world_size: int, seed: int, n_steps: int) -> dict[str, Any]:
    """Train with ZeRO-1 AdamW (provided).

    Parameters
    ----------
    rank : int
        This rank.
    world_size : int
        Number of ranks.
    seed : int
        Seed for model and data.
    n_steps : int
        Number of steps.

    Returns
    -------
    dict[str, Any]
        ``"params"`` (flat), ``"m"`` and ``"v"`` (this rank's moment slices) and
        ``"log"``.
    """
    COMM_LOG.clear()
    dev = worker_device()
    model = make_model(seed).to(dev)
    n = sum(p.numel() for p in model.parameters())
    shard = math.ceil(n / world_size)
    state = AdamShard(
        torch.zeros(shard, dtype=DTYPE, device=dev), torch.zeros(shard, dtype=DTYPE, device=dev)
    )
    cfg = AdamWConfig()
    for x, y in make_batches(seed, n_steps):
        xs, ys = shard_batch(x, rank, world_size).to(dev), shard_batch(y, rank, world_size).to(dev)
        zero1_step(model, xs, ys, state, cfg, rank, world_size)
    return {
        "params": flat_params(model).cpu(),
        "m": state.m.cpu(),
        "v": state.v.cpu(),
        "log": list(COMM_LOG),
    }


# ============================================================ part 2b: ZeRO-3


class Zero3LinearFunction(torch.autograd.Function):
    """A linear layer whose weight and bias live sharded across ranks (ZeRO-3).

    The layer's parameters are ``cat(weight.flatten(), bias)``, zero-padded and cut
    into ``world_size`` equal slices; each rank stores only its slice (``shard``).

    - forward: all-gather the full parameters, compute ``x @ W.T + b``, and keep
      only ``x`` and the shard for backward. The full copy is dropped as soon as
      forward returns ("reshard after forward").
    - backward: all-gather the full parameters again, compute the input gradient
      and the full weight/bias gradient, then reduce-scatter that gradient so each
      rank receives the batch-averaged gradient of its own slice only.

    Per layer and step each rank sends ``3 (P-1)/P * S`` bytes (two all-gathers,
    one reduce-scatter), 1.5 times DDP's ``2 (P-1)/P * S``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        shard: torch.Tensor,
        out_features: int,
        in_features: int,
        world_size: int,
    ) -> torch.Tensor:
        """Gather the layer, apply it, drop the full copy.

        Parameters
        ----------
        ctx : Any
            Autograd context.
        x : torch.Tensor
            Shape ``(batch, in_features)``.
        shard : torch.Tensor
            This rank's 1-D slice of the padded flat ``[weight, bias]``.
        out_features, in_features : int
            Layer shape.
        world_size : int
            Number of ranks.

        Returns
        -------
        torch.Tensor
            Shape ``(batch, out_features)``.
        """
        full = all_gather_flat(shard, world_size)
        n_w = out_features * in_features
        w = full[:n_w].view(out_features, in_features)
        b = full[n_w : n_w + out_features]
        ctx.save_for_backward(x, shard)
        ctx.dims = (out_features, in_features, world_size)
        return F.linear(x, w, b)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # ty: ignore[incompatible-method-override]
        """Gather the layer again, compute gradients, reduce-scatter the weight grads.

        Parameters
        ----------
        ctx : Any
            Autograd context.
        grad_out : torch.Tensor
            Shape ``(batch, out_features)``.

        Returns
        -------
        tuple[torch.Tensor | None, ...]
            Gradients for ``(x, shard, out_features, in_features, world_size)``.
        """
        x, shard = ctx.saved_tensors
        out_features, in_features, world_size = ctx.dims
        full = all_gather_flat(shard, world_size)
        n_w = out_features * in_features
        w = full[:n_w].view(out_features, in_features)
        grad_x = grad_out @ w if ctx.needs_input_grad[0] else None
        grad_full = torch.cat([(grad_out.T @ x).reshape(-1), grad_out.sum(0)])
        grad_full = F.pad(grad_full, (0, full.numel() - grad_full.numel()))
        grad_shard = reduce_scatter_flat(grad_full, world_size).div_(world_size)
        return grad_x, grad_shard, None, None, None


def zero3_worker(rank: int, world_size: int, seed: int, n_steps: int) -> dict[str, Any]:
    """Train ``TinyMLP`` with ZeRO-3: parameters, gradients and moments sharded (provided).

    Each rank keeps one slice per layer. The full parameters exist only inside
    ``Zero3LinearFunction`` while a layer runs.

    Parameters
    ----------
    rank : int
        This rank.
    world_size : int
        Number of ranks.
    seed : int
        Seed for model and data.
    n_steps : int
        Number of steps.

    Returns
    -------
    dict[str, Any]
        ``"params"`` (flat full parameters, gathered once at the end for checking),
        ``"shard_numel"`` (elements stored per layer on this rank), ``"m"`` and
        ``"v"`` (this rank's Adam moment slice of each layer, one tensor per layer)
        and ``"log"`` (training steps only).
    """
    COMM_LOG.clear()
    dev = worker_device()
    model = make_model(seed)
    layers = [model.fc1, model.fc2]
    shards, states, sizes = [], [], []
    for layer in layers:
        full = torch.cat([layer.weight.detach().reshape(-1), layer.bias.detach()]).to(dev)
        sizes.append(full.numel())
        s = pad_to_multiple(full, world_size).chunk(world_size)[rank].clone().requires_grad_()
        shards.append(s)
        states.append(AdamShard(torch.zeros_like(s.detach()), torch.zeros_like(s.detach())))
    del model, layers  # from here on no rank holds the full model
    cfg = AdamWConfig()
    for x, y in make_batches(seed, n_steps):
        xs, ys = shard_batch(x, rank, world_size).to(dev), shard_batch(y, rank, world_size).to(dev)
        h = torch.tanh(Zero3LinearFunction.apply(xs, shards[0], D_HIDDEN, D_IN, world_size))
        out = Zero3LinearFunction.apply(h, shards[1], D_OUT, D_HIDDEN, world_size)
        F.mse_loss(out, ys).backward()
        for s, st in zip(shards, states, strict=True):
            if s.grad is None:
                raise ValueError("a shard got no gradient")
            adamw_update_(s, s.grad, st, cfg)
            s.grad = None
    log = list(COMM_LOG)
    with torch.no_grad():
        params = [
            all_gather_flat(s.detach(), world_size)[:n] for s, n in zip(shards, sizes, strict=True)
        ]
    return {
        "params": torch.cat(params).cpu(),
        "shard_numel": [s.numel() for s in shards],
        "m": [st.m.cpu() for st in states],
        "v": [st.v.cpu() for st in states],
        "log": log,
    }


# ============================================================ part 3: tensor parallel MLP


def make_tp_inputs(seed: int) -> dict[str, torch.Tensor]:
    """Full (unsharded) inputs for the tensor-parallel MLP check (provided).

    The MLP is ``Y = gelu(X @ A + a) @ B + b`` (lesson M13 notation, plus biases).
    ``G`` is a fixed upstream gradient: the loss is ``(Y * G).sum()``.

    Parameters
    ----------
    seed : int
        Seed.

    Returns
    -------
    dict[str, torch.Tensor]
        ``X (TP_TOKENS, TP_H)``, ``A (TP_H, TP_F)``, ``a (TP_F,)``, ``B (TP_F, TP_H)``,
        ``b (TP_H,)``, ``G (TP_TOKENS, TP_H)``.
    """
    g = torch.Generator().manual_seed(seed)
    shapes = {
        "X": (TP_TOKENS, TP_H),
        "A": (TP_H, TP_F),
        "a": (TP_F,),
        "B": (TP_F, TP_H),
        "b": (TP_H,),
        "G": (TP_TOKENS, TP_H),
    }
    return {k: torch.randn(*s, generator=g, dtype=DTYPE) for k, s in shapes.items()}


def shard_mlp_params(
    A: torch.Tensor, a: torch.Tensor, B: torch.Tensor, rank: int, world_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return this rank's pieces of the MLP weights for Megatron tensor parallelism.

    ``A`` (shape ``(h, f)``) and its bias ``a`` are split along the MLP width ``f``
    (column parallel); ``B`` (shape ``(f, h)``) is split along the same ``f``
    (row parallel). Rank ``r`` gets the ``r``-th of ``world_size`` equal pieces.
    The output bias ``b`` is not split.

    Parameters
    ----------
    A : torch.Tensor
        Shape ``(h, f)``, ``f`` divisible by ``world_size``.
    a : torch.Tensor
        Shape ``(f,)``.
    B : torch.Tensor
        Shape ``(f, h)``.
    rank : int
        This rank.
    world_size : int
        Number of ranks.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ``(A_r, a_r, B_r)`` with shapes ``(h, f/P)``, ``(f/P,)``, ``(f/P, h)``,
        contiguous copies.
    """
    return (
        A.chunk(world_size, dim=1)[rank].contiguous(),
        a.chunk(world_size)[rank].contiguous(),
        B.chunk(world_size, dim=0)[rank].contiguous(),
    )


class CopyToTensorParallel(torch.autograd.Function):
    """Megatron's ``f``: identity in forward, all-reduce (sum) of the gradient in backward.

    Put it on the input of a column-parallel layer. Each rank's backward only sees
    the part of ``dL/dX`` that flows through its own columns; the sum over ranks is
    the true ``dL/dX``.
    """

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        """Return ``x`` unchanged.

        Parameters
        ----------
        ctx : Any
            Autograd context.
        x : torch.Tensor
            The replicated input.

        Returns
        -------
        torch.Tensor
            ``x``.
        """
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> torch.Tensor:  # ty: ignore[incompatible-method-override]
        """Sum the input gradient over ranks.

        Parameters
        ----------
        ctx : Any
            Autograd context.
        grad : torch.Tensor
            This rank's partial ``dL/dX``.

        Returns
        -------
        torch.Tensor
            The full ``dL/dX``, the same on every rank.
        """
        return all_reduce_(grad.clone())


class ReduceFromTensorParallel(torch.autograd.Function):
    """Megatron's ``g``: all-reduce (sum) in forward, identity in backward.

    Put it on the output of a row-parallel layer. The output gradient is already
    the same on every rank, so backward must not sum it again.
    """

    @staticmethod
    def forward(ctx: Any, partial: torch.Tensor) -> torch.Tensor:
        """Sum the partial outputs over ranks.

        Parameters
        ----------
        ctx : Any
            Autograd context.
        partial : torch.Tensor
            This rank's partial output.

        Returns
        -------
        torch.Tensor
            The sum over ranks.
        """
        return all_reduce_(partial.clone())

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> torch.Tensor:  # ty: ignore[incompatible-method-override]
        """Pass the gradient through unchanged.

        Parameters
        ----------
        ctx : Any
            Autograd context.
        grad : torch.Tensor
            ``dL/dY``, the same on every rank.

        Returns
        -------
        torch.Tensor
            ``grad``.
        """
        return grad


def tp_mlp_forward(
    x: torch.Tensor, A_r: torch.Tensor, a_r: torch.Tensor, B_r: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    """Tensor-parallel ``gelu(x @ A + a) @ B + b`` with one all-reduce in forward.

    Parameters
    ----------
    x : torch.Tensor
        Shape ``(tokens, h)``, the same on every rank.
    A_r, a_r, B_r : torch.Tensor
        This rank's pieces from ``shard_mlp_params``.
    b : torch.Tensor
        Shape ``(h,)``, replicated on every rank.

    Returns
    -------
    torch.Tensor
        Shape ``(tokens, h)``: the full MLP output on every rank.
    """
    x = CopyToTensorParallel.apply(x)
    z = F.gelu(x @ A_r + a_r)
    return ReduceFromTensorParallel.apply(z @ B_r) + b


def tp_worker(rank: int, world_size: int, seed: int) -> dict[str, Any]:
    """Run one forward and backward of the tensor-parallel MLP (provided).

    Parameters
    ----------
    rank : int
        This rank.
    world_size : int
        Number of ranks.
    seed : int
        Seed for ``make_tp_inputs``.

    Returns
    -------
    dict[str, Any]
        ``"Y"``, ``"dX"``, ``"dA_r"``, ``"da_r"``, ``"dB_r"``, ``"db"`` (CPU) and ``"log"``.
    """
    COMM_LOG.clear()
    dev = worker_device()
    t = {k: v.to(dev) for k, v in make_tp_inputs(seed).items()}
    A_r, a_r, B_r = (
        p.requires_grad_() for p in shard_mlp_params(t["A"], t["a"], t["B"], rank, world_size)
    )
    x = t["X"].clone().requires_grad_()
    b = t["b"].clone().requires_grad_()
    y = tp_mlp_forward(x, A_r, a_r, B_r, b)
    (y * t["G"]).sum().backward()
    out: dict[str, Any] = {"Y": y.detach().cpu()}
    for name, p in [("dX", x), ("dA_r", A_r), ("da_r", a_r), ("dB_r", B_r), ("db", b)]:
        if p.grad is None:
            raise ValueError(f"{name} got no gradient")
        out[name] = p.grad.cpu()
    out["log"] = list(COMM_LOG)
    return out


# ============================================================ provided: all parts in one run


def _capture(fn: Callable[..., Any], *args: Any) -> tuple[Any, ...]:
    """Call ``fn(*args)``; return ``("ok", result)`` or ``("error", name, msg, tb)`` (provided).

    Parameters
    ----------
    fn : Callable[..., Any]
        Function to call.
    *args : Any
        Its arguments.

    Returns
    -------
    tuple[Any, ...]
        A payload that ``_unwrap`` turns back into a result or an exception.
    """
    try:
        return ("ok", fn(*args))
    except Exception as e:  # sent to the parent, which raises it again
        return ("error", type(e).__name__, str(e), traceback.format_exc())


def _unwrap(payload: tuple[Any, ...], rank: int) -> Any:
    """Return the result in ``payload`` or raise its error again (provided).

    Parameters
    ----------
    payload : tuple[Any, ...]
        Output of ``_capture``.
    rank : int
        The rank that made it (for the message).

    Returns
    -------
    Any
        The result.

    Raises
    ------
    NotImplementedError
        If the rank raised ``NotImplementedError`` (a TODO in the exercise).
    RuntimeError
        If the rank raised another error; the message holds its traceback.
    """
    if payload[0] == "ok":
        return payload[1]
    if payload[1] == "NotImplementedError":
        raise NotImplementedError(payload[2])
    raise RuntimeError(f"rank {rank} raised {payload[1]}: {payload[2]}\n{payload[3]}")


def all_parts_worker(
    rank: int, world_size: int, seed: int, n_steps: int, bucket_bytes: int
) -> dict[str, tuple[Any, ...]]:
    """Run every part in one process group, each part on its own (provided).

    Starting processes is the slow part on a laptop, so the tests start them once per
    world size. An error in one part (for example a TODO) is kept for that part only;
    the next part still runs.

    Parameters
    ----------
    rank : int
        This rank.
    world_size : int
        Number of ranks.
    seed : int
        Seed for models and data.
    n_steps : int
        Training steps for DDP and ZeRO.
    bucket_bytes : int
        Bucket size for the bucketed DDP run.

    Returns
    -------
    dict[str, tuple[Any, ...]]
        Part name (``"ddp"``, ``"ddp_bucketed"``, ``"zero1"``, ``"zero3"``, ``"tp"``)
        to a ``_capture`` payload.
    """
    return {
        "ddp": _capture(ddp_worker, rank, world_size, seed, n_steps, None),
        "ddp_bucketed": _capture(ddp_worker, rank, world_size, seed, n_steps, bucket_bytes),
        "zero1": _capture(zero1_worker, rank, world_size, seed, n_steps),
        "zero3": _capture(zero3_worker, rank, world_size, seed, n_steps),
        "tp": _capture(tp_worker, rank, world_size, seed),
    }


def part_results(results: list[dict[str, tuple[Any, ...]]], part: str) -> list[Any]:
    """Pick one part from ``all_parts_worker`` outputs, raising its error if any (provided).

    Parameters
    ----------
    results : list[dict[str, tuple[Any, ...]]]
        ``run_distributed(all_parts_worker, ...)`` output, one dict per rank.
    part : str
        A key of ``all_parts_worker``'s dict.

    Returns
    -------
    list[Any]
        That part's result for each rank.
    """
    return [_unwrap(res[part], r) for r, res in enumerate(results)]


# ============================================================ part 4: communication volume


def ring_bytes_sent(op: Op, payload_bytes: int, world_size: int) -> float:
    """Bytes one rank sends for one collective with the ring algorithm (lesson M13).

    ``payload_bytes`` is ``S`` in M13: the full buffer for all-reduce, the full
    (input) buffer for reduce-scatter, the full (output) buffer for all-gather, and
    each rank's whole send buffer for all-to-all.

    Parameters
    ----------
    op : {"all_reduce", "all_gather", "reduce_scatter", "all_to_all"}
        The collective.
    payload_bytes : int
        ``S`` in bytes.
    world_size : int
        ``P``.

    Returns
    -------
    float
        Bytes sent by each rank.

    Examples
    --------
    >>> ring_bytes_sent("all_reduce", 1000, 4)
    1500.0
    >>> ring_bytes_sent("all_gather", 1000, 4)
    750.0
    """
    frac = (world_size - 1) / world_size
    if op == "all_reduce":
        return 2 * frac * payload_bytes
    if op in ("all_gather", "reduce_scatter", "all_to_all"):
        return frac * payload_bytes
    raise ValueError(f"unknown op {op!r}")


def comm_bytes_per_rank(
    strategy: Strategy,
    world_size: int,
    n_params: int = 0,
    bytes_per_elem: int = 2,
    tokens: int = 0,
    hidden: int = 0,
    n_layers: int = 1,
    allreduces_per_layer: int = 4,
) -> float:
    """Bytes each rank sends per training step, closed form from lesson M13.

    With ``S = n_params * bytes_per_elem`` and ``P = world_size``:

    - ``"ddp"``: all-reduce of the gradients.
    - ``"zero1"``: reduce-scatter of the gradients + all-gather of the parameters
      (equal to DDP).
    - ``"zero3"``: all-gather for forward, all-gather for backward, reduce-scatter
      of the gradients (1.5 times DDP).
    - ``"tp"``: does not depend on ``n_params``. Per layer, ``allreduces_per_layer``
      all-reduces (M13: 2 forward + 2 backward for attention + MLP) of
      ``tokens * hidden * bytes_per_elem`` bytes each.

    Parameters
    ----------
    strategy : {"ddp", "zero1", "zero3", "tp"}
        Parallelism strategy.
    world_size : int
        Number of ranks in the data-parallel group (or TP degree for ``"tp"``).
    n_params : int
        Parameters (for DDP and ZeRO).
    bytes_per_elem : int
        Bytes per communicated number (2 for BF16).
    tokens : int
        Tokens per micro-batch, ``s * b`` (TP only).
    hidden : int
        Model width ``h`` (TP only).
    n_layers : int
        Transformer layers (TP only).
    allreduces_per_layer : int
        All-reduces per layer per step (TP only).

    Returns
    -------
    float
        Bytes sent by each rank per step.

    Examples
    --------
    >>> comm_bytes_per_rank("ddp", 4, n_params=1000)
    3000.0
    >>> comm_bytes_per_rank("zero3", 4, n_params=1000)
    4500.0
    """
    s = n_params * bytes_per_elem
    if strategy == "ddp":
        return ring_bytes_sent("all_reduce", s, world_size)
    if strategy == "zero1":
        return ring_bytes_sent("reduce_scatter", s, world_size) + ring_bytes_sent(
            "all_gather", s, world_size
        )
    if strategy == "zero3":
        return 2 * ring_bytes_sent("all_gather", s, world_size) + ring_bytes_sent(
            "reduce_scatter", s, world_size
        )
    if strategy == "tp":
        msg = tokens * hidden * bytes_per_elem
        return n_layers * allreduces_per_layer * ring_bytes_sent("all_reduce", msg, world_size)
    raise ValueError(f"unknown strategy {strategy!r}")


def logged_bytes_per_rank(log: list[tuple[Op, int]], world_size: int) -> float:
    """Total bytes one rank sent, from its ``COMM_LOG`` (provided).

    Parameters
    ----------
    log : list[tuple[str, int]]
        ``(op, payload_bytes)`` entries.
    world_size : int
        Number of ranks.

    Returns
    -------
    float
        Sum of ``ring_bytes_sent`` over the log.
    """
    return sum(ring_bytes_sent(op, n, world_size) for op, n in log)


# ============================================================ provided: torchrun entry point


def torchrun_main(seed: int = 0, n_steps: int = 3) -> None:
    """Run every part under ``torchrun`` and print the max error vs one process (provided).

    Uses NCCL on GPUs when CUDA is available, else gloo. Launch with
    ``torchrun --standalone --nproc-per-node=2 labs/l17_parallelism/solution.py``.
    See https://docs.pytorch.org/docs/stable/elastic/run.html

    Parameters
    ----------
    seed : int
        Seed for model and data.
    n_steps : int
        Training steps for DDP and ZeRO.
    """
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group("nccl" if use_cuda else "gloo")
    rank, ws = dist.get_rank(), dist.get_world_size()
    try:
        sgd = reference_train(seed, n_steps, "sgd")["params"]
        adamw = reference_train(seed, n_steps, "adamw")["params"]
        runs = [
            ("ddp", ddp_worker(rank, ws, seed, n_steps, None), sgd),
            ("ddp bucketed", ddp_worker(rank, ws, seed, n_steps, 600), sgd),
            ("zero1", zero1_worker(rank, ws, seed, n_steps), adamw),
            ("zero3", zero3_worker(rank, ws, seed, n_steps), adamw),
        ]
        for name, res, ref in runs:
            err = (res["params"] - ref).abs().max().item()
            sent = logged_bytes_per_rank(res["log"], ws) / n_steps
            if rank == 0:
                print(f"{name:13s} max|diff| {err:.2e}  sent per rank per step {sent:,.0f} B")
        tp = tp_worker(rank, ws, seed)
        t = {k: v.clone().requires_grad_() for k, v in make_tp_inputs(seed).items()}
        y = F.gelu(t["X"] @ t["A"] + t["a"]) @ t["B"] + t["b"]
        (y * t["G"]).sum().backward()
        if rank == 0:
            print(f"tp            max|diff| Y {(tp['Y'] - y).abs().max().item():.2e}")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    torchrun_main()
