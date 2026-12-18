# L04 · Train a Tiny Modern GPT

## Goal

Build a small Llama-style decoder (RMSNorm, RoPE, SwiGLU, GQA), count its parameters
from the config alone, write the optimizer pieces (AdamW, warmup + cosine and WSD
schedules, gradient clipping) and train it on a built-in text until the loss falls from
about ln(V) ≈ 3.6 to below 1.0. Training takes about 1 s on a laptop CPU.

## Read first

- **M07** — the decoder-only transformer, end to end
- **M10** — normalization, activations and the modern block (RMSNorm, SwiGLU, pre-norm)
- **M12** — the pretraining recipe: warmup, cosine vs WSD schedules
- **M02** if AdamW (decoupled weight decay), the schedule formulas or gradient clipping
  are not fresh: they are taught there

Do lab **L03** first: the GQA + RoPE `Attention` here is the one you built there and is given.

## Files

- `exercise.py` — your file. Every function that raises `NotImplementedError` is yours.
- `solution.py` — the reference.
- `tests/labs/test_l04_tiny_gpt.py` — the tests.

Given (do not change): `TEXT`, `CharTokenizer`, `get_batch`, `rope_cos_sin`, `apply_rope`,
`GPTConfig`, `Attention` and every `__init__`.

## Steps

1. `RMSNorm.forward` — $y = x / \sqrt{\mathrm{mean}(x^2) + \epsilon} \cdot g$, in float32.
2. `SwiGLU.forward` — $W_2(\mathrm{SiLU}(W_1 x) \odot W_3 x)$.
3. `Block.forward` — pre-norm residual: `x + attn(norm(x))`, then `x + mlp(norm(x))`.
4. `GPT.forward` — embed → blocks → final norm → LM head; cross-entropy when targets are given.
5. `count_parameters(cfg)` — by hand from the config. The test compares it with
   `sum(p.numel() for p in model.parameters())`, with and without tied embeddings.
6. `cosine_lr` and `wsd_lr` — linear warmup, then cosine decay or hold-then-linear-decay.
7. `adamw_step` — one AdamW update with decoupled weight decay; must equal
   `torch.optim.AdamW` over 6 steps.
8. `clip_grad_norm` — global L2 norm clipping; must equal `torch.nn.utils.clip_grad_norm_`.
9. `param_groups` — decay matrices, not norm gains.
10. `train` — put it all together. Print `losses[::10]` and watch it fall.

## Run

```bash
uv run pytest tests/labs/test_l04_tiny_gpt.py -q                       # reference
LAB_TARGET=exercise uv run pytest tests/labs/test_l04_tiny_gpt.py -q   # your attempt
LAB_TARGET=exercise uv run pytest tests/labs/test_l04_tiny_gpt.py -q -k "lr or adamw"
uv run python -c "from labs.l04_tiny_gpt.solution import *; print(train(GPTConfig())[1][::20])"
```

## Stretch goals

- Add `generate(model, idx, n)` with temperature and top-p sampling; sample 200
  characters after training.
- Plot the loss for `schedule="cosine"` vs `"wsd"` at equal steps. Then branch a WSD run:
  stop the stable phase at 50% and decay from there. Compare with the full run.
- Use `count_parameters` on a 32B-class config (d=5120, L=64, H=40, H_kv=8, f=27648,
  V=152064, the shape of Qwen2.5-32B) and check you get about 32.8 B. Where do most
  parameters live?
- Train in bf16 autocast and confirm `RMSNorm` still gives the same loss curve.
- Add z-loss ($10^{-4} \cdot \log^2 Z$) and log the max logit; compare with and without it.
