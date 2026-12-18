# L10 · DPO Loss

## Goal

Build the core of offline preference optimization by hand:

- sequence log-probs `log π(y|x)` from logits and `-100`-masked labels (the L09 label format),
- the DPO loss (Rafailov et al. 2023, [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)) and its implicit rewards `β · (log π_θ(y|x) − log π_ref(y|x))`,
- conservative DPO (label smoothing),
- the Bradley-Terry reward-model loss used in RLHF, with the Llama 2 margin option.

The tests check hand-computed values, the DPO gradient formula (paper Section 4, "What does the DPO update do?"), finite differences, and how `β` sets the loss, the gradient and how far the policy moves from the reference.

## Read first

- **M16** · Preference Optimization: RLHF and DPO (Bradley-Terry, the DPO derivation, `β`).

## Files

- `labs/l10_dpo/exercise.py`: your file. Fill in every `NotImplementedError`.
- `labs/l10_dpo/solution.py`: the reference.
- `tests/labs/test_l10_dpo.py`: the tests.

## Steps

1. `sequence_logprobs(logits, labels, average=False)`: shift by one (`logits[:, :-1]` scores `labels[:, 1:]`), take `log_softmax`, gather the label log-probs, zero the `-100` positions, sum per row. With `average=True`, divide by the number of scored tokens.
2. `dpo_loss(...)`: `h = β · [(log π_θ(y_w) − log π_ref(y_w)) − (log π_θ(y_l) − log π_ref(y_l))]`, loss `−(1−ε)·logσ(h) − ε·logσ(−h)`, batch mean. Return the detached implicit rewards too.
3. `bradley_terry_loss(r_w, r_l, margin=None)`: `−logσ(r_w − r_l − m)`, batch mean.

`reward_accuracy` is given.

## Run

```bash
uv run pytest tests/labs/test_l10_dpo.py -q                      # reference
LAB_TARGET=exercise uv run pytest tests/labs/test_l10_dpo.py -q  # your attempt
```

## Stretch goals

- IPO (Azar et al. 2023, [arXiv:2310.12036](https://arxiv.org/abs/2310.12036)): loss `(h/β − 1/(2τ))²`. Show that, unlike DPO, its optimum stays finite on deterministic preferences.
- SimPO (Meng et al. 2024, [arXiv:2405.14734](https://arxiv.org/abs/2405.14734)): no reference model, `average=True` log-probs, and a target margin `γ`.
- In `test_dpo_trains_tiny_policy`, log `rc` and `rr` over the steps. Both often go down: DPO can lower the chosen log-prob as long as the rejected one drops faster. Explain why this happens.
- Precompute reference log-probs once for the whole dataset and cache them. How much memory and compute does that save for a 32B policy?
