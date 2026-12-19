# L17 · Parallelism by Hand: DDP, ZeRO and Tensor Parallel

## Goal

Write data parallelism, ZeRO-1, ZeRO-3 and a tensor-parallel MLP yourself, with real
separate processes on your laptop CPU. Then count the bytes each one sends.

Each process is a **rank** (a numbered worker). The number of ranks is the **world
size** (`P`). The ranks talk only through **collectives**: operations that every rank
calls at the same time, such as all-reduce. Here they run on `torch.distributed` with
the **gloo** backend, which works on CPU. On GPUs you would use NCCL; the code is the same.

Every result is checked against one process that sees the whole batch. The match must
hold to `1e-6` (we use float64, so the real error is about `1e-16`).

You build:

1. **Data parallel (DDP)**. Each rank computes gradients on its slice of the batch, then
   all ranks average them with an all-reduce. Then the same with **buckets**: many small
   gradients packed into one flat buffer, so you send fewer, larger messages.
2. **ZeRO-1**. Each rank keeps the Adam moments of only `1/P` of the parameters.
   Reduce-scatter the gradients, update your slice, all-gather the parameters.
   **ZeRO-3**. The parameters are sharded too. A linear layer gathers its full weights
   just before forward, drops them, and gathers them again for backward.
3. **Tensor parallel MLP** (Megatron). The first weight is split by columns, the second by
   rows. One all-reduce in forward joins the results.
4. **Communication volume** (open-ended). A closed-form count of the bytes each rank sends
   per step for DDP, ZeRO-1, ZeRO-3 and TP. The tests compare it with what your own code
   really sent.

Sources: ZeRO ([arXiv:1910.02054](https://arxiv.org/abs/1910.02054)), PyTorch DDP and
bucketing ([arXiv:2006.15704](https://arxiv.org/abs/2006.15704)), FSDP
([arXiv:2304.11277](https://arxiv.org/abs/2304.11277)), Megatron-LM
([arXiv:1909.08053](https://arxiv.org/abs/1909.08053)), and the
[torch.distributed docs](https://docs.pytorch.org/docs/stable/distributed.html).

## Read first

- **M13** · Distributed Training at Scale. Read "Collectives" (the five operations and the
  ring cost model), "Data parallelism" (DDP, ZeRO stages 1-3, FSDP) and "Megatron column
  and row splits".
- **M02** if AdamW is not fresh. The AdamW update is given here as `adamw_update_`.

## Files

- `exercise.py`: your file. Every function that raises `NotImplementedError("TODO: ...")`
  is yours.
- `solution.py`: the reference. Look only when you are stuck.
- `tests/labs/test_l17_parallelism.py`: the tests.

Given (do not change): `run_distributed` (spawns the processes), the logging collectives
`all_reduce_`, `all_gather_flat` and `reduce_scatter_flat`, `TinyMLP`, `make_model`,
`make_batches`, `shard_batch`, the flat-vector helpers, `AdamWConfig`, `AdamShard`,
`adamw_update_`, `reference_train`, all `*_worker` functions, `make_tp_inputs`,
`logged_bytes_per_rank` and `torchrun_main`.

**Always use the three given collectives**, not `dist.*` directly. They append
`(op, bytes)` to `COMM_LOG`, and the tests read that log.

How a run works: `run_distributed(fn, P, *args)` starts `P` new Python processes with
`torch.multiprocessing.spawn`. Each one joins a gloo process group (a `file://`
rendezvous in a temporary folder, so no port can clash), calls `fn(rank, P, *args)`,
sends the result back and always destroys the group. `fn` must be defined at module level,
so `spawn` can find it by name. If any rank raises, the parent raises the same
`NotImplementedError`, or a `RuntimeError` with the rank's traceback.

## Steps

1. `allreduce_gradients(model, world_size)`: after it, every rank holds the gradient of
   the full-batch loss.
2. `make_buckets(sizes_bytes, bucket_bytes)`: this part is open. Read the contract in the
   docstring: every index once, contiguous runs, a size cap, close a bucket only when the
   next tensor does not fit. You may go forward or backward through the parameters.
3. `bucketed_allreduce_gradients(model, buckets, world_size)`: one all-reduce per bucket.
4. `zero1_step(...)`: one ZeRO-1 AdamW step. Your rank's `state` covers only your slice.
5. `Zero3LinearFunction.forward` and `.backward`: a linear layer whose parameters live
   as one slice per rank. Do not keep the full weights between forward and backward.
6. `shard_mlp_params`, `CopyToTensorParallel`, `ReduceFromTensorParallel` and
   `tp_mlp_forward`: the Megatron MLP `Y = gelu(X A + a) B + b`.
7. `ring_bytes_sent(op, payload_bytes, world_size)` and `comm_bytes_per_rank(...)`: the
   M13 cost model, per collective and per strategy.

What the tests check:

- DDP (plain and bucketed), ZeRO-1 and ZeRO-3 give the same parameters as
  `torch.optim.SGD` / `torch.optim.AdamW` on the full batch in one process, on 2 and 4
  ranks, after 3 steps.
- Bucketed DDP sends the same bytes in fewer messages.
- ZeRO-1 and ZeRO-3: each rank's Adam moments are exactly its `1/P` slice of the
  moments that `torch.optim.AdamW` keeps. This check matters: Adam divides `m` by
  `sqrt(v)`, so a gradient that is `P` times too big gives almost the same parameters.
  Only the moments show that you forgot to average.
- ZeRO padding: the model has 195 parameters, which 2 and 4 do not divide. Your ZeRO code
  must pad the flat vectors with zeros, or the given `reduce_scatter_flat` raises.
- ZeRO-3: each layer is gathered twice per step (forward and backward). A version that
  keeps the gathered weights for backward still gives the right numbers, but fails here.
- TP: output, input gradient and every weight gradient equal the unsharded MLP's. Two
  classic bugs fail: adding the output bias `b` on every rank before the sum, and summing
  the output gradient again in backward.
- Communication: your formula equals the bytes your own runs logged (the tests count
  the zero padding as parameters, because it is sent too), ZeRO-1 equals DDP,
  ZeRO-3 is 1.5 times DDP, and the M13 tensor-parallel example comes out at about 18.8 GB.

## Run the tests

```bash
uv run pytest tests/labs/test_l17_parallelism.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l17_parallelism.py   # your attempt
```

The reference passes in about 6 s on a laptop CPU. Most of the time is spent starting
processes (about 1 s per run).

## Hints

Open these only when you need them.

**DDP.** All-reduce sums, so divide by `world_size` after `all_reduce_(p.grad)`. The mean
of the per-shard mean gradients equals the full-batch mean gradient because the shards
have equal size.

**Buckets.** Walk `reversed(range(n))`. Keep a current bucket and its byte count. Before
you add tensor `i`, close the current bucket if it is not empty and
`current_bytes + sizes_bytes[i] > bucket_bytes`. Add the last bucket at the end.

**Bucketed all-reduce.** `flat = torch.cat([g.reshape(-1) for g in grads])`, then
`all_reduce_(flat)`, `flat.div_(world_size)`, and copy each slice back with
`g.copy_(flat[o:o + g.numel()].view_as(g))`.

**ZeRO-1.**

1. `model.zero_grad(set_to_none=True)`, local loss, `backward()`.
2. `g = pad_to_multiple(flat_grads(model), P)`, then
   `g_shard = reduce_scatter_flat(g, P) / P`.
3. `p_shard = pad_to_multiple(flat_params(model), P).chunk(P)[rank].clone()`.
4. `adamw_update_(p_shard, g_shard, state, cfg)`.
5. `load_flat_params_(model, all_gather_flat(p_shard, P)[:n])` with `n` the true number
   of parameters (drop the padding).

**ZeRO-3 forward.** `full = all_gather_flat(shard, P)`, `W = full[:out*in].view(out, in)`,
`b = full[out*in : out*in + out]`, return `F.linear(x, W, b)`. Save only `x` and `shard`
(`ctx.save_for_backward(x, shard)`) and store the ints on `ctx` (for example
`ctx.dims = (out, in, P)`).

**ZeRO-3 backward.** Gather `full` again. `dX = dY @ W`, `dW = dY.T @ x`,
`db = dY.sum(0)`. Concatenate `[dW.reshape(-1), db]`, pad with zeros to `full.numel()`,
then `reduce_scatter_flat(...) / P`. Return one value per forward input:
`(dX, d_shard, None, None, None)`.

**Tensor parallel.**

- `A.chunk(P, dim=1)[rank]`, `a.chunk(P)[rank]`, `B.chunk(P, dim=0)[rank]`.
- `f` (`CopyToTensorParallel`): forward returns `x.view_as(x)`; backward returns
  `all_reduce_(grad.clone())`.
- `g` (`ReduceFromTensorParallel`): forward returns `all_reduce_(partial.clone())`;
  backward returns `grad` unchanged.
- `Y = g(gelu(f(X) @ A_r + a_r) @ B_r) + b`. Add `b` after `g`, or it is added `P` times.

**Ring cost (M13).** With `S` the payload bytes: all-reduce sends `2 (P-1)/P · S` per
rank; all-gather, reduce-scatter and all-to-all send `(P-1)/P · S`.

**Per strategy.** With `S = n_params · bytes_per_elem`:
DDP = all-reduce(S); ZeRO-1 = reduce-scatter(S) + all-gather(S);
ZeRO-3 = 2 · all-gather(S) + reduce-scatter(S);
TP = `n_layers · allreduces_per_layer ·` all-reduce(`tokens · hidden · bytes_per_elem`).

## Stretch goals

1. **Reduce-scatter without `reduce_scatter_tensor`.** Not every backend has it (gloo
   in torch 2.16 does). Write it two ways and log each: (a) all-reduce, then keep your slice;
   (b) `dist.all_to_all_single`, then sum the `P` chunks you receive. Expected, for the lab
   model on 4 ranks (195 float64 parameters, padded to 196, so `S = 1,568 B`): ZeRO-1
   sends **2,352 B per rank per step** with (b), the same as with `reduce_scatter_tensor`, but
   **3,528 B** (1.5 times) with (a). DDP sends 2,340 B: the 12 B gap is the zero padding.
2. **Sequence parallelism** (Korthikanti et al., [arXiv:2205.05198](https://arxiv.org/abs/2205.05198)).
   Replace `g` by a reduce-scatter along the token dimension and `f` by an all-gather.
   Check that the output still matches and that the bytes do not change: on 4 ranks the
   TP MLP sends **1,536 B per rank** per forward + backward either way.
3. **Overlap and ZeRO-2.** Start each bucket's all-reduce from a
   `register_post_accumulate_grad_hook` with `dist.all_reduce(..., async_op=True)`, and
   wait on the handles before the optimizer step. Then free each gradient after its
   reduce-scatter (ZeRO-2) and check the parameters still match.
4. **Scale it up.** With your `comm_bytes_per_rank`, Qwen3-32B (32.76 B parameters, BF16)
   on 64 data-parallel GPUs sends about **129 GB per GPU per step** with DDP or ZeRO-1 and
   **193.5 GB** with ZeRO-3. At 50 GB/s of InfiniBand per GPU that is 2.6 s and 3.9 s, if
   nothing overlaps with compute.

## Run it on 2 GPUs with NCCL (optional)

The tests use CPU and gloo. The same functions also run on GPUs. `torchrun_main` (at the
end of both files) picks NCCL when CUDA is available, else gloo. Each worker puts its
tensors on `worker_device()`, which is `cuda:<local rank>` under NCCL and CPU otherwise.
(Apple MPS has no multi-process backend, so on a Mac stay on CPU and gloo.)

`torchrun` starts one process per GPU and sets `RANK`, `WORLD_SIZE` and `LOCAL_RANK` for
each ([torchrun docs](https://docs.pytorch.org/docs/stable/elastic/run.html)). On a free
Kaggle notebook, set *Settings → Accelerator → GPU T4 x2*, then in a cell:

```bash
!git clone <your fork of this repo> learn_llms
!cd learn_llms && torchrun --standalone --nproc-per-node=2 labs/l17_parallelism/exercise.py
```

Use `solution.py` instead to see the reference. Each line prints the largest difference
from the one-process run and the bytes each rank sent per step, for example:

```text
ddp           max|diff| 2.78e-17  sent per rank per step 1,560 B
ddp bucketed  max|diff| 2.78e-17  sent per rank per step 1,560 B
zero1         max|diff| 5.55e-17  sent per rank per step 1,568 B
zero3         max|diff| 5.55e-17  sent per rank per step 2,352 B
tp            max|diff| Y 7.11e-15
```

(These are the 2-process numbers from CPU and gloo. On GPUs the differences can be a
little larger, because GPU kernels may add numbers in a different order.)

The same command works on CPU (gloo). If `--standalone` hangs on a Mac whose host name does
not resolve, use `--nnodes=1 --master-addr=127.0.0.1 --master-port=29533` instead.
