# L07 · Mixture-of-Experts Layer

## Goal

Build the MoE feed-forward layer used by DeepSeek-V3, Qwen3-MoE and similar models:
a top-k router, SwiGLU experts, an optional shared expert, the Switch-style
load-balancing loss, and the auxiliary-loss-free bias update. Tests check the routing
math by hand, compare the layer with a slow token-by-token reference, and run a gradient
check.

## Read first

- **M11** · Mixture of Experts (main lesson)
- **M10** for SwiGLU and the rest of the modern block.

## Files

- `exercise.py` — your file. Fill in every `NotImplementedError("TODO: ...")`. Hints are in the docstrings under "Notes".
- `solution.py` — the reference.
- Tests: `tests/labs/test_l07_moe.py`.

## Steps

1. **`SwiGLU.forward`**: `W2 (silu(W1 x) * W3 x)`.
2. **`TopKRouter.forward`**: scores are `softmax` or `sigmoid` of `W x`. *Select* experts with `topk(scores + bias)`, but take the gate *weights* from the unbiased scores. Optionally renormalise the `k` weights to sum to 1. Also return `probs`, the scores normalised over experts.
3. **`expert_counts`**: tokens per expert, with `torch.bincount`.
4. **`load_balancing_loss`**: `E * sum_i f_i * P_i`. `f_i` is the fraction of the `N * k` assignments that went to expert `i` (no gradient). `P_i` is the mean router probability. Uniform routing gives exactly 1.
5. **`update_bias`**: `b_i += u * sign(mean(c) - c_i)`. Overloaded experts go down, underloaded go up.
6. **`MoELayer.forward`**: flatten tokens, route, run each expert only on its tokens, add `weight * output` back with `index_add`, add the shared expert, and return `MoEOutput(y, aux_loss, counts)`.

## Run

```bash
uv run pytest tests/labs/test_l07_moe.py                         # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l07_moe.py     # your attempt
```

## Stretch goals

- Train a 2-layer model with an MoE layer on a toy task, once with the aux loss (`alpha = 0.01`) and once with only bias updates. Plot max-load / mean-load per step for both.
- Add a capacity factor: drop the tokens beyond `capacity = ceil(c * N * k / E)` per expert and count how many are dropped at `c = 1.0` and `c = 1.25`.
- Replace the Python loop over experts with sort-by-expert plus one batched matmul over padded groups. Check that the outputs do not change.
- Add DeepSeek-V3 node-limited routing: group experts into `G` groups and let each token use at most `M` groups.
