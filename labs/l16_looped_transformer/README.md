# L16 · Looped (Recurrent-Depth) Transformer

## Goal

Build a language model that gets its depth from a loop, not from more layers: a
*prelude* embeds the input once, a weight-shared *core* runs `r` times on a latent state
with the input re-injected each time, and a *coda* produces logits (the Huginn layout of
Geiping et al. 2025). You will compare its parameter count with the unrolled model of
the same compute, change the loop count at inference, and train it with a random loop
count per step and truncated backprop.

## Read first

- **M20** — looped / recurrent-depth transformers and latent reasoning

Labs **L03** and **L04** help: the `Block` here is a standard pre-norm block and is given.

## Files

- `exercise.py` — your file. Every function that raises `NotImplementedError` is yours.
- `solution.py` — the reference.
- `tests/labs/test_l16_looped_transformer.py` — the tests.

Given: `TEXT`, `encode`, `get_batch`, `n_params`, `LoopConfig`, `Block`,
`LoopedLM.__init__`, `LoopedLM.embed_input`, `LoopedLM.initial_state`, `loss_vs_loops`.

## Steps

1. `LoopedLM.core_step(s, e)` — input injection: `adapter(cat([s, e]))`, then the core
   blocks. `e` goes in at every step.
2. `LoopedLM.forward(idx, num_loops, backprop_depth, targets)` — prelude, random `s_0`,
   `r` core steps (the first `r - k` under `torch.no_grad()`), coda, head, loss.
3. `param_report(model, r)` — looped vs unrolled parameters and effective depth. The
   test builds a real unrolled model with `copy.deepcopy` and compares.
4. `sample_num_loops(mean, gen)` — log-normal Poisson: `tau ~ N(log(mean) - sigma^2/2, sigma)`,
   `r = Poisson(exp(tau)) + 1`.
5. `train(cfg)` — AdamW loop: sample `r`, forward with `backprop_depth`, clip, step.
6. Look at `loss_vs_loops(model, [1, 2, 4, 8, 16, 32])` after training.

## Run

```bash
uv run pytest tests/labs/test_l16_looped_transformer.py -q                       # reference
LAB_TARGET=exercise uv run pytest tests/labs/test_l16_looped_transformer.py -q   # your attempt
uv run python -c "
from labs.l16_looped_transformer.solution import *
m, losses = train(LoopConfig())
print(losses[::20]); print(param_report(m, 8)); print(loss_vs_loops(m, [1, 2, 4, 8, 32]))"
```

## What to notice

- `param_report(m, 8)`: the looped model runs 18 blocks per token with the parameters of
  4 blocks + adapter. Compute per token grows with `r`; memory for weights does not.
- `loss_vs_loops`: after training with random `r`, the state settles. Going from 8 to 32
  loops changes the loss by almost nothing, and nothing blows up. On this tiny,
  memorisable text more loops barely help; loops pay off on tasks that need serial
  computation (see stretch goals).
- Truncated backprop keeps training memory fixed at `k` core steps whatever `r` is, and
  the prelude still learns because `e` enters the last `k` steps.

## Stretch goals

- Make a task where depth matters: e.g. running sums mod 10 over 20 digits, or k-hop
  pointer chasing. Train with `mean_loops=4` and show accuracy rises with `r` at test time,
  beyond the training mean.
- Replace the concat adapter with additive injection `s + e` (Yang et al. 2024) and compare.
- Add an early-exit rule: stop looping per token when the KL between successive steps'
  output distributions is below a threshold. Plot the average loops used per token.
- Compare against an unrolled model with the same *compute* (`effective_depth` distinct
  blocks) and one with the same *parameters* (4 blocks). Which wins at equal steps?
