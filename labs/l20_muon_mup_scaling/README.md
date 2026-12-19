# L20 · Muon, muP and IsoFLOP Scaling

## Goal

Build three tools that you use before a large pretraining run. All of them run on a
laptop CPU in a few seconds.

1. **Muon.** Write the Newton-Schulz iteration that makes a matrix almost orthogonal
   (all singular values near 1), and the Muon optimizer around it. Muon trains the 2D
   hidden matrices of a tiny transformer. AdamW trains the rest.
2. **muP** (Maximal Update Parametrization). Write the muP init and learning-rate rules
   for a small MLP. Then check two things: the activations stay the same size as the
   width grows (a "coordinate check"), and the best learning rate stays the same at width
   64 and width 512.
3. **IsoFLOP scaling.** From a synthetic sweep of (model size, tokens, loss) runs, find
   the compute-optimal model size for each compute budget and fit the power law
   `N_opt = k · C^a`. Then fit the full Chinchilla loss law with a method you choose.

Conventions used in this lab (the tests depend on them):

- **Muon** uses the lesson's form: momentum buffer `M = μM + G`, Nesterov orthogonalizes
  `G + μM`. The update is scaled for RMS matching as in Moonlight
  ([arXiv:2502.16982](https://arxiv.org/abs/2502.16982)): its RMS (root mean square
  entry) is about 0.2, so Muon can use AdamW's learning rate. This is the step of
  `torch.optim.Muon(..., adjust_lr_fn="match_rms_adamw")`, and one test compares with it.
- **muP** follows Table 3 (Adam column) of Tensor Programs V
  ([arXiv:2203.03466](https://arxiv.org/abs/2203.03466)): the output layer gets a smaller
  init, and the hidden and output layers get a smaller learning rate. There is no output
  multiplier. Everything is relative to a base width of 64, so muP and SP (standard
  parametrization) give the same model at width 64. M12 also mentions the "output
  multiplier" form (Table 8 of the paper). It gives the same training, but its rules are
  different: the output weights get an init that does not shrink with width, the logits
  are multiplied by `1/m` (`m` = width / base width), and the output learning rate does
  not change with width. Do not mix the two forms.
- **IsoFLOP data** comes from the Chinchilla law `L = E + A/N^α + B/D^β` with the
  published constants (E = 1.69, A = 406.4, B = 410.7, α = 0.34, β = 0.28; Hoffmann et
  al. 2022, [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)), times 0.3% noise.
  `C = 6ND`. The true exponent is `β/(α+β) = 0.4516`.

## Read first

- **M02** · Gradient Descent and Optimizers: the sections "Muon: orthogonalized
  momentum", "Muon at scale: Moonlight and Kimi K2 MuonClip" and "Muon in production
  (2026)".
- **M12** · Pretraining: "Deriving the compute-optimal split", "Kaplan (2020) vs Chinchilla
  (2022)" and "muP and hyperparameter transfer".

## Files

- `labs/l20_muon_mup_scaling/exercise.py`: your file. Fill in every function that raises
  `NotImplementedError`.
- `labs/l20_muon_mup_scaling/solution.py`: the reference.
- `tests/labs/test_l20_muon_mup_scaling.py`: the tests (37, about 3 s on a laptop CPU).

Given (do not change): `TinyLM`, `markov_chain`, `markov_entropy`, `sample_markov`,
`train_tiny_lm`, `MLP`, `teacher_data`, `train_mlp`, `lr_sweep`, `chinchilla_loss`,
`make_isoflop_data` and `Muon.__init__`.

## Steps

**Part 1: Muon**

1. `newton_schulz5(G)`: 5 steps of the quintic Newton-Schulz iteration with
   `(a, b, c) = (3.4445, -4.7750, 2.0315)`. It must work for wide and tall matrices,
   for any scale of `G`, and return the same dtype. The tests compare it with a closed
   form computed from the SVD (singular value decomposition), check that all singular
   values are in the band 5 steps give (about 0.68 to 1.20; not exactly 1), and check
   that it is close to the polar factor `U Vᵀ`.
2. `muon_update_scale(shape)`: the factor that gives an orthogonalized update of this
   shape an RMS of 0.2, for any shape.
3. `Muon.step()`: momentum (with the Nesterov option), Newton-Schulz, decoupled weight
   decay, then the scaled update. The tests compare 6 steps with `torch.optim.Muon`.
4. `split_muon_params(model)`: the Muon list gets the 2D hidden matrices. The AdamW list
   gets the embeddings and the output head (both 2D too), the norm gains and the biases.
5. `build_optimizers(model, "muon" | "adamw", lr)`. Then run `train_tiny_lm("muon")`:
   the loss falls from about ln 32 = 3.47 to near the entropy of the data, 1.87 nats.

**Part 2: muP**

6. `init_mlp_(mlp, "sp" | "mup")`: SP uses variance `1/fan_in` everywhere. muP changes
   the output layer (Table 3). Biases are 0.
7. `mlp_param_groups(mlp, lr, "sp" | "mup")`: Adam groups. Under muP some weights get a
   learning rate that falls with width (Table 3).
8. `coord_check(parametrization, widths)`: for each width, train 5 Adam steps with
   `train_mlp`, then measure the RMS of the last hidden activation and of the logits on
   the training inputs. The test checks that under SP the logits grow about 4× from
   width 64 to 1024, and under muP they stay inside 0.67× to 1.5×.
9. Nothing to write: `lr_sweep` uses your init and groups. The test sweeps 12 learning
   rates (powers of 2) at widths 64 and 512. Under muP the best index is the same (±1);
   under SP it moves down by at least 2 (measured: 3).

**Part 3: IsoFLOP scaling**

10. `compute_optimal_exponent(alpha, beta)`: the exponent `a` in `N_opt ∝ C^a`. Derive it.
11. `parabola_argmin(x, y)`: least-squares parabola, return the `x` of its vertex. Raise
    `ValueError` if it opens downward (the runs do not bracket a minimum).
12. `isoflop_optima(C, N, L)`: for each budget, the best `N` from a parabola in `ln N`
    (Hoffmann et al., Approach 2).
13. `fit_power_law(x, y)`: fit `y = k · x^a`, return `(k, a)`. The test checks that
    `a` is within 0.02 of 0.4516.
14. **Open-ended:** `fit_chinchilla_law(N, D, L)`: fit `E, A, B, α, β` with any method
    you like (numpy and torch only, no scipy). The tests check the recovered
    `β/(α+β)` (within 0.02), the predicted loss of a 1e22-FLOP run (within 1%), and
    that four runs with 8% too-high loss do not move `E`, `α` or `β` much. A plain
    least-squares fit fails the last test: it gives E ≈ 1.53, α ≈ 0.30, β ≈ 0.24.

## Run

```bash
uv run pytest tests/labs/test_l20_muon_mup_scaling.py -q                      # reference
LAB_TARGET=exercise uv run pytest tests/labs/test_l20_muon_mup_scaling.py -q  # your attempt
LAB_TARGET=exercise uv run pytest tests/labs/test_l20_muon_mup_scaling.py -q -k "newton or muon"
uv run python -c "from labs.l20_muon_mup_scaling.solution import *; print(coord_check('sp')); print(coord_check('mup'))"
```

## Hints

Read a hint only when you are stuck. They give the formulas.

1. **Newton-Schulz setup.** Work in float32. If the matrix is tall (more rows than
   columns), transpose it first and transpose back at the end, so `X Xᵀ` is the smaller
   Gram matrix. Divide by the Frobenius norm plus `eps`: the Frobenius norm is at least
   the largest singular value, so after this every singular value is at most 1, where the
   iteration is stable.
2. **Newton-Schulz step.** With `A = X Xᵀ`, do `X ← a·X + (b·A + c·A·A)·X`, 5 times.
   Each singular value σ becomes `aσ + bσ³ + cσ⁵`.
3. **RMS scale.** A semi-orthogonal `m × n` matrix has `min(m, n)` singular values equal
   to 1. So its squared Frobenius norm is `min(m, n)`, and its RMS is
   `sqrt(min / (m·n)) = 1/sqrt(max(m, n))`. Multiply by `0.2 · sqrt(max(m, n))` to get
   RMS 0.2.
4. **Muon step.** For each parameter `p` with a gradient `g`: keep a buffer in
   `self.state[p]` (zeros at first). `buf = μ·buf + g`. The update is `g + μ·buf` with
   Nesterov, else `buf`. `O = newton_schulz5(update)`. Then
   `p ← p·(1 − lr·wd)` and `p ← p − lr · muon_update_scale(p.shape, rms) · O`.
5. **Split.** Loop over `model.named_parameters()`. A parameter goes to Muon when
   `p.ndim == 2` and its name contains neither `"embed"` nor `"head"`.
6. **muP init.** With width `n`, base width `n₀` and `m = n / n₀`: `inp` std
   `1/sqrt(d_in)` and `hidden` std `1/sqrt(n)` in both. `out` std `1/sqrt(n)` in SP and
   `1/sqrt(n·m)` in muP (variance `n₀/n²`, which is ∝ 1/fan_in², Table 3).
7. **muP learning rates.** `hidden.weight` and `out.weight` get `lr / m`. `inp.weight`
   and all biases keep `lr`. In SP everything gets `lr`. For the coordinate check, use
   `mlp(x, return_hidden=True)` under `torch.no_grad()` and `z.pow(2).mean().sqrt()`.
8. **IsoFLOP and Chinchilla fits.** `np.polyfit(x, y, 2)` gives `p₂, p₁, p₀`; the
   vertex is at `−p₁ / (2p₂)`. For the power law, `np.polyfit(ln x, ln y, 1)` gives
   `a` and `ln k`. The exponent is `β/(α+β)` (M12). For Approach 3, Hoffmann et al.
   write `A = eᵃ, B = eᵇ, E = eᵉ` and minimize
   `Σ Huber_δ(LSE(a − α ln N, b − β ln D, e) − ln L)` with `δ = 10⁻³`, where LSE is
   log-sum-exp (`torch.logsumexp`) and `F.huber_loss(..., delta=1e-3)` gives Huber. They
   ran L-BFGS from a grid of starts: a, b in {0, 5, ..., 25}, e in {−1, −0.5, ..., 1},
   α, β in {0, 0.5, ..., 2}. Evaluate the objective on all 4,500 starts at once, then run
   `torch.optim.LBFGS` (float64, `line_search_fn="strong_wolfe"`) from the best few. The
   Huber loss with a small δ acts like an absolute-value loss, so a few bad runs do not
   pull the fit.

## Stretch goals

- **Chinchilla's budget.** Use the law's constants to find the compute-optimal size for
  Gopher's and Chinchilla's budget, C = 5.76e23 FLOPs. Expected: N_opt ≈ 32 B
  parameters on ≈ 3.0 T tokens, about 93 tokens per parameter. Your Approach 2 fit on
  `make_isoflop_data(noise=0.003, seed=0)` gives k ≈ 0.73, a ≈ 0.448 and predicts
  ≈ 31.8 B. Chinchilla itself was 70 B on 1.4 T tokens (20 per parameter): M12 explains
  why the published Approach 3 constants disagree with the IsoFLOP method.
- **Polish the singular values.** After `newton_schulz5`, add 2 steps with
  `(a, b, c) = (2, −1.5, 0.5)`, as in DeepSeek-V4's hybrid schedule (M02). For
  `randn(64, 256)` with seed 0, the band goes from about [0.682, 1.134] to about
  [0.99999, 1.0005]. Does the tiny LM train any differently?
- **Muon vs AdamW.** Run `train_tiny_lm` for both at lr 3e-3, 1e-2 and 3e-2. Measured
  mean of the last 5 losses: Muon 2.04 / 1.94 / 1.94, AdamW 1.97 / 1.94 / 1.94 (the floor
  is 1.87). At this size both reach the floor. Make the task harder (bigger vocab, longer
  run, wider model) until the two differ, and compare the best learning rate of each.
- **Break muP on purpose.** Keep the muP learning rates but use the SP output init. Which
  test fails, and what happens to the logits RMS at width 1024?
