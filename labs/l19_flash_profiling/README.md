# L19 · FlashAttention, Mixed Precision and Profiling

## Goal

Build the tools that decide how fast a training step runs, and check each one against PyTorch:

1. **FlashAttention forward.** Compute exact attention tile by tile with an *online softmax* (a softmax that you update one block of columns at a time). The full `T × T` score matrix never exists. With a causal mask, skip the tiles that lie fully in the future. Source: FlashAttention (Dao et al., 2022, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)).
2. **Backward with recomputation.** A `torch.autograd.Function` that saves only `Q, K, V, O` and the per-row log-sum-exp. Its backward rebuilds each probability tile. Source: FlashAttention-2 (Dao, 2023, [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)), Algorithm 2.
3. **Memory.** How many bytes naive and flash attention keep for the backward pass. You check your formula against what autograd really saves.
4. **Precision.** Why we train with bf16 inputs but fp32 *accumulators* (the running total inside a sum or matmul). And why fp16 overflows where bf16 does not.
5. **Profiling.** Run `torch.profiler` on a tiny training step whose data loader has a planted stall (a `time.sleep` in `__getitem__`). Find the bottleneck from the profile.
6. **MFU (open-ended).** Model FLOPs utilization of the step you measured: achieved model FLOP/s divided by peak FLOP/s.

Everything runs on CPU. The tests take about 5 s.

## Read first

- **M09** · Efficient Attention and Sequence Mixers: "FlashAttention: IO-aware exact attention" (online softmax, tiling, recomputation, why it is exact).
- **M13** · Distributed Training at Scale: "Efficiency: MFU and where time goes" (the `6N + 12 L d_attn s` FLOP count and its conventions).
- **M12** for bf16 vs fp16, if you have not read it yet.

## Files

- `labs/l19_flash_profiling/exercise.py`: your file. Fill in every function that raises `NotImplementedError`. These are given: `_tile_mask`, `flash_attention` (the wrapper that calls your `autograd.Function`), `relative_error`, the model `TinyLM`, the dataset `TokenBatches` (with the planted stall), `make_loader` and `matmul_params`.
- `labs/l19_flash_profiling/solution.py`: the reference.
- `tests/labs/test_l19_flash_profiling.py`: the tests.

## Steps

**Part 1: forward.** Shapes are `(B, H, T, d)`. Scores use the scale `1/sqrt(d)`.

1. `block_pairs(t_q, t_k, block_q, block_k, causal)`: the list of (query block, key block) pairs to compute. `T` need not be a multiple of the block size. With a causal mask, drop a pair only when *all* its entries are masked. The test compares against a brute-force check of every entry.
2. `flash_attention_forward(q, k, v, causal, block_q, block_k)`: return `(out, lse)`. `out` must match `F.scaled_dot_product_attention` (fp32, `atol=1e-5`). `lse` is the log-sum-exp of each row of scaled scores, in fp32. Do the math in fp32 (fp64 for fp64 inputs), and return `out` in the input dtype.

**Part 2: backward.**

3. `flash_attention_backward(q, k, v, out, lse, grad_out, ...)`: return `(dq, dk, dv)`. Never build a `T × T` tensor.

Two tests watch *how* you compute, not only the result. One records every tensor that any op makes in your forward and backward, and fails if one is as big as the score matrix (not even a full `T × T` mask: use `_tile_mask`). The other counts matmul FLOPs (with `torch.utils.flop_counter.FlopCounterMode`) and checks that causal attention does about 36/64 of the work of full attention with 8 × 8 tiles, in both passes. So the causal skip must be in the backward too.
4. `FlashAttentionFunction.forward` / `.backward`: save tensors with `ctx.save_for_backward`. The test watches every saved tensor (with `torch.autograd.graph.saved_tensors_hooks`) and fails if one is bigger than `B·H·T·d`. It also runs `torch.autograd.gradcheck`.

**Part 3: memory.**

5. `attention_extra_memory_bytes(b, h, t, d, dtype)`: `{"naive": ..., "flash": ...}`, the bytes kept for backward beyond `Q, K, V, O`. The test checks it against a closed form, and against the bytes autograd really saves for naive attention and for your `flash_attention`.

**Part 4: precision.**

6. `sequential_sum(x, acc_dtype)`: sum along dim 0 one row at a time, rounding the running total to `acc_dtype` after every addition.
7. `accumulation_errors()` and `matmul_errors()`: relative errors of the bf16 and the fp32 accumulator against a float64 reference. `matmul_with_accumulator(a, b, acc_dtype)` builds `a @ b` from `k` rank-1 updates (one column of `a` times one row of `b`).
8. `cast_values(value)`: what fp16, bf16 and fp32 store for `value`.

**Part 5: profiling.**

9. `profile_training(model, loader, optimizer, n_steps)`: train inside `torch.profiler.profile` (CPU activity). Wrap the four parts of each step in `record_function` regions named `"data"`, `"forward"`, `"backward"`, `"optimizer"`.
10. `time_fractions(prof)`: read `prof.key_averages()` and return each label's share of the labelled time. `bottleneck(fractions)`: the label with the largest share.

The test sizes the stall to your machine (6 times a profiled step). Then `"data"` must be the bottleneck with the stall and must not be the bottleneck without it.

**Part 6: MFU (open-ended).**

11. `train_flops_per_token(n_params, n_layers, d_attn, seq_len, causal)`: weight-matmul FLOPs plus attention FLOPs per token (PaLM convention, [arXiv:2204.02311](https://arxiv.org/abs/2204.02311), Appendix B). `mfu(tokens_per_s, flops_per_token, peak_flops)`.
12. `measure_peak_flops()` and `measure_step_mfu(...)`: you choose matrix size, warmup and timing. The test checks properties only. Your peak must be at least half of what a plain 512 × 512 matmul reaches. MFU must be in `(0, 1]`. Your FLOPs per token must use one of the two conventions (causal half or full matrix). Your tokens/s must be within 4× of the test's own timing.

## Run

```bash
uv run pytest tests/labs/test_l19_flash_profiling.py -q                      # reference
LAB_TARGET=exercise uv run pytest tests/labs/test_l19_flash_profiling.py -q  # your attempt
```

## Hints

Open these only when you are stuck.

<details><summary>Part 1: block pairs</summary>

Query block `i` ends at row `r_last = min((i + 1) · block_q, t_q) − 1`. With a causal mask, key block `j` has a visible entry if and only if its first column `j · block_k ≤ r_last`. Without a mask, every pair is needed. For `T = 4096` and blocks of 128 there are 32 query blocks and 32 key blocks: 1,024 pairs in all, 528 causal pairs (`32 · 33 / 2`).

</details>

<details><summary>Part 1: online softmax</summary>

For each query block, start with `m = −∞`, `ℓ = 0`, `acc = 0` (shapes `(B, H, rows, 1)`, `(B, H, rows, 1)`, `(B, H, rows, d)`). For each key block `j` of that query block:

```
s     = q_i @ k_j^T / sqrt(d)            # (B, H, rows, cols)
s     = s.masked_fill(mask, -inf)        # only in tiles that cross the diagonal (use _tile_mask)
m_new = max(m, rowmax(s))
p     = exp(s - m_new)
corr  = exp(m - m_new)                   # rescales the old values to the new max
ℓ     = corr · ℓ + rowsum(p)
acc   = corr · acc + p @ v_j
m     = m_new
```

At the end: `out_i = acc / ℓ` and `lse_i = m + log ℓ`.

Go through key blocks in increasing order. Then block 0 always holds a visible key (key 0), so `m` is finite after the first block. If `m` and `m_new` are both `−∞`, then `exp(m − m_new)` is `exp(nan)` = NaN.

</details>

<details><summary>Part 2: backward (FlashAttention-2, Algorithm 2)</summary>

First compute `D = rowsum(dO ∘ O)`, one number per query row (`∘` is the element-wise product). Then, for each pair (key block `j` outside, query block `i` inside):

```
s   = q_i @ k_j^T / sqrt(d)
p   = exp(s - lse_i)          # set masked entries to 0
dv_j += p^T @ dO_i
dp  = dO_i @ v_j^T
ds  = p ∘ (dp - D_i)
dq_i += ds @ k_j / sqrt(d)
dk_j += ds^T @ q_i / sqrt(d)
```

Why `D`: the softmax backward is `ds = p ∘ (dp − rowsum(p ∘ dp))`, and `rowsum(p ∘ dp)_r = Σ_c p_rc (dO_r · v_c) = dO_r · O_r`. So you never need a full row of `p` at once.

In the `autograd.Function`: `ctx.save_for_backward(q, k, v, out, lse)`, keep the ints and bools as plain attributes (`ctx.causal = causal`), and return one gradient per input of `forward`, with `None` for `causal`, `block_q` and `block_k`.

</details>

<details><summary>Part 3: memory</summary>

Naive attention keeps the probabilities `P`: `B · H · T²` elements of `dtype` (2 bytes for bf16, 4 for fp32). Autograd needs `P` for the softmax backward and for the `P @ V` backward; it is the same tensor, so it counts once. Flash attention keeps `lse`: `B · H · T` fp32 numbers, 4 bytes each. Example: `B = 1`, `H = 64`, `T = 32,768`, bf16 gives 128 GiB for naive and 8 MiB for flash.

</details>

<details><summary>Part 4: precision</summary>

- `sequential_sum`: `acc = torch.zeros(x.shape[1:], dtype=acc_dtype)`, then `acc = acc + row.to(acc_dtype)` for each row. Adding two bf16 tensors gives a bf16 result, so the rounding happens at every step.
- Why bf16 accumulation fails: bf16 keeps 8 significant bits. At a running total of 16, the gap between two bf16 numbers is `2⁻³ = 0.125`. Adding `0.005` rounds back to the same total, so the sum stops growing ("stagnation").
- `matmul_with_accumulator`: `products = a.float().T[:, :, None] * b.float()[:, None, :]` has shape `(k, m, n)`; pass it to `sequential_sum`. The product of two bf16 numbers is exact in fp32.
- Draw the data with a seeded `torch.Generator`. Expected values with the defaults: `accumulation_errors()` gives about `{"bf16": 0.80, "fp32": 1.6e-7}`, and `matmul_errors()` gives about `{"bf16": 0.05, "fp32": 3.9e-7}`.
- `cast_values`: `float(torch.tensor(value, dtype=torch.float64).to(dtype))`. fp16's largest finite value is 65,504, so `1e5` becomes `inf`. bf16 stores `99,840`.

</details>

<details><summary>Part 5: profiling</summary>

```python
it = iter(loader)
with profile(activities=[ProfilerActivity.CPU]) as prof:
    for _ in range(n_steps):
        with record_function("data"):
            inputs, targets = next(it)
        with record_function("forward"):
            loss = model(inputs, targets)
        ...
```

In `prof.key_averages()` every event has `.key` (the name) and `.cpu_time_total` (microseconds, children included, summed over all calls). Do not use `.self_cpu_time_total`: it leaves out the time of the ops inside the region, so `"forward"` would look almost free.

</details>

<details><summary>Part 6: MFU</summary>

- FLOPs per token: `6N` for the weight matmuls (forward `2N`, backward `4N`). Attention adds `12 · L · d_attn · s` if you count the full `s × s` matrix, or half of that if you count only the causal half. `N` here is `matmul_params(model)`: embeddings and norms are left out.
- `mfu = tokens_per_s · flops_per_token / peak_flops`.
- Peak: a square `n × n` matmul costs `2n³` FLOPs. Run one warmup, then take the best of a few timed runs (`time.perf_counter`).
- Step time: run one warmup step, then take the median of a few timed steps. `tokens_per_s = B · T / step_time`.
- On the laptop used to write this lab, the fp32 matmul peak was about 2 TFLOP/s and `TinyLM` reached an MFU of 5-8%. Small matmuls, layer norms, the optimizer step and Python overhead take the rest.

</details>

## Run it on a GPU (optional)

The tests run on CPU. To try your forward pass and MFU on a GPU, pick the device like this and move the tensors and the model there:

```python
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
```

On CUDA, add `ProfilerActivity.CUDA` to the profiler and call `torch.cuda.synchronize()` before you read a timer: GPU work runs asynchronously, so without it you time only the kernel launches. Measure the peak with a bf16 matmul and compare with the data sheet (for example, about 989 TFLOP/s dense bf16 on an H100).

## Stretch goals

- **Causal skipping pays.** Time `flash_attention_forward` with `B = 1, H = 8, T = 2048, d = 64` and blocks of 128, with and without `causal=True`. Expected: it computes 136 of 256 tile pairs (53%), so the causal run takes a bit more than half the time (55-60% on the laptops used to write and review this lab; the diagonal tiles also pay for the mask).
- **Hide the stall.** Make a loader with `num_workers=2` and `prefetch_factor=2` (run it from a script with an `if __name__ == "__main__":` guard). With a stall shorter than about 2 compute steps, the workers prepare batches while the main process trains, and `"data"` should drop from the bottleneck to a small share. When does it come back?
- **Low-precision accumulators in attention.** Change `_compute_dtype` to return `torch.bfloat16` and compare with fp64 attention at `T = 1024`. Expected: the relative error rises from about `2.5e-7` to about `6e-3` (part of it comes from rounding the inputs to bf16).
- **HFU vs MFU.** Wrap each `Block` in `torch.utils.checkpoint.checkpoint` (activation recomputation, M13). Count the FLOPs the hardware really does (about `8N` per token instead of `6N`). Which of HFU (hardware FLOPs utilization) and MFU goes up?
