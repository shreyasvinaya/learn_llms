# L12 · LLM Sizing Calculator

**Goal:** write the calculator you use before you rent a single GPU: parameter count of a dense or MoE config, training FLOPs, Chinchilla-optimal tokens, GPU-hours and cost, model-state memory per GPU under ZeRO/FSDP, and KV-cache size. Then apply it to a 32B model.

**Read first:** M12 (Pretraining: Objective, Scaling Laws and Recipe), M13 (Distributed Training at Scale), O02 (Capstone: Blueprint for Your Own 30-40B Model).

## Files

- `labs/l12_sizing/exercise.py` — your file. Fill in every function that raises `NotImplementedError`.
- `labs/l12_sizing/solution.py` — the reference.
- `tests/labs/test_l12_sizing.py` — the tests (exact counts for Llama-2 7B/70B, reported numbers for Qwen3 and the ZeRO paper).

## Steps

1. **`param_count`.** Embedding (twice if untied) + per layer (attention with GQA, two RMSNorms, SwiGLU MLP or MoE experts + router) + final norm. With `active=True`, count only the experts a token uses. Check: Llama-2-7B gives exactly 6,738,415,616.
2. **`training_flops`.** `C = 6 N D`. For MoE, `N` is the active count.
3. **`chinchilla_optimal_tokens` and `chinchilla_optimal_allocation`.** `D = 20 N`; and from a compute budget, `N = sqrt(C / 120)`.
4. **`gpu_hours` and `training_cost`.** Divide by peak FLOP/s times MFU (model FLOPs utilisation); convert seconds to hours.
5. **`model_state_bytes_per_gpu`.** 16 bytes/param for mixed-precision Adam; ZeRO-1 shards the 12 optimizer bytes, ZeRO-2 also the 2 gradient bytes, ZeRO-3/FSDP also the 2 parameter bytes.
6. **`kv_cache_bytes`.** `2 × layers × kv_heads × head_dim × tokens × batch × bytes`.
7. **Apply it.** `plan()` is given; it calls your functions.

## Run

```bash
uv run pytest tests/labs/test_l12_sizing.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l12_sizing.py   # your attempt
uv run python -m labs.l12_sizing.exercise                         # plan a Qwen3-32B-shaped run
```

Expected (solution): 32.8B parameters; 36T tokens is about 55× Chinchilla; about 7.1e24 FLOPs, 5.0M H100-hours at 40% MFU, about 100 days on 2048 GPUs, about $12M at $2.50/GPU-hour; 8.6 GB of BF16 KV cache per 32k-token sequence.

## Stretch goals

- Add activation memory per GPU (Korthikanti et al., 2022, https://arxiv.org/abs/2205.05198): `s·b·h·(34 + 5·a·s/h)` bytes per layer without recomputation; then with FlashAttention and with full recomputation.
- Add tensor and pipeline parallel degrees: parameters per GPU are divided by TP × PP, ZeRO shards over the DP degree only.
- Add attention FLOPs (`12 · L · d · s` per token, forward + backward) and see when they stop being small vs `6N`.
- Design a 32B-active / 200B-total MoE. What changes in FLOPs, memory and KV cache vs the dense 32B?
