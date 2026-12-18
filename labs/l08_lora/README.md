# L08 · LoRA From Scratch

## Goal

Build LoRA (Low-Rank Adaptation, Hu et al. 2021, [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)) for `nn.Linear` by hand. You will:

- wrap a frozen layer: `h = W0 x + b + (alpha / r) * B A x`,
- start with `B = 0`, so the model is exactly the base model at step 0,
- freeze everything except `A` and `B`,
- merge `W = W0 + (alpha / r) B A` back into a plain `nn.Linear` for inference.

## Read first

- **M15** · Supervised Fine-Tuning and PEFT (section on LoRA math).

## Files

- `labs/l08_lora/exercise.py`: your file. Fill in every `NotImplementedError`.
- `labs/l08_lora/solution.py`: the reference. Read it after you try.
- `tests/labs/test_l08_lora.py`: the tests.

## Steps

1. `LoRALinear.__init__`: freeze `base`, set `scaling = alpha / r`, create `lora_A` (shape `(r, d_in)`, Kaiming-uniform) and `lora_B` (shape `(d_out, r)`, zeros).
2. `LoRALinear.delta_weight`: return `scaling * B @ A`.
3. `LoRALinear.forward`: `base(x) + scaling * (dropout(x) @ A.T @ B.T)`. Dropout acts on the LoRA branch only.
4. `LoRALinear.merge`: return a new `nn.Linear` with weight `W0 + delta_weight()` and the same bias.
5. `apply_lora`: freeze the model, then swap each `nn.Linear` whose short name is in `target_names` (for example `q_proj`, `v_proj`) for a `LoRALinear`.
6. `merge_lora`: swap each `LoRALinear` back for its merged `nn.Linear`.

The tests check: output equals the base output at init, only `A` and `B` get gradients, the forward pass matches the formula for several `(r, alpha)`, merge is exact, the trainable count is `r * (d_in + d_out)` per wrapped layer, and LoRA can learn a rank-2 weight change.

## Run

```bash
uv run pytest tests/labs/test_l08_lora.py -q                      # reference
LAB_TARGET=exercise uv run pytest tests/labs/test_l08_lora.py -q  # your attempt
```

## Stretch goals

- rsLoRA (Kalajdzievski 2023, [arXiv:2312.03732](https://arxiv.org/abs/2312.03732)): use `alpha / sqrt(r)`. Train with `r = 4` and `r = 64` at the same learning rate and compare how fast the loss drops.
- DoRA (Liu et al. 2024, [arXiv:2402.09353](https://arxiv.org/abs/2402.09353)): split `W` into magnitude and direction, and apply LoRA to the direction only.
- `unmerge()`: subtract the update again. Check the round-trip error in `bfloat16` vs `float32`.
- Count the optimizer-state memory saved for a 32B model with LoRA `r = 16` on all attention and MLP projections.
