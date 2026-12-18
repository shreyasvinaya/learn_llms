# L11 · GRPO on a Toy Task

## Goal

Train a tiny policy with GRPO (Group Relative Policy Optimization, DeepSeekMath, Shao et al. 2024, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)) on a task with a verifiable reward, on CPU, in about one second.

**Task.** The prompt is a target `t` in `1..6`. The policy writes digits from `{1, 2, 3}`, then `EOS` (end of sequence), in at most 6 tokens. Reward is `1.0` if the digits sum to `t` and the answer ends with `EOS`, else `0.0`. A random policy succeeds about 7% of the time. After training, it succeeds more than 85% of the time.

You build:

- the verifiable reward function,
- group-relative advantages `(r − mean) / std` per group of `G` answers to the same prompt,
- the clipped policy loss with an optional `k3` KL penalty against a frozen reference,
- the Dr. GRPO variant (Liu et al. 2025, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)): no std scaling and a constant length normalizer,
- the training loop.

## Read first

- **M17** · RL for Reasoning and Agents (policy gradients, clipping, GRPO and its variants).
- **D12** · RL Data, Verifiers and Environments (verifiable rewards, format rewards, reward hacking).

## Files

- `labs/l11_grpo/exercise.py`: your file. The policy (`TinyPolicy`), sampler (`sample_completions`), log-prob helper (`completion_logprobs`) and `success_rate` are given. Fill in every function under "core".
- `labs/l11_grpo/solution.py`: the reference.
- `tests/labs/test_l11_grpo.py`: the tests.

## Steps

1. `reward_fn(target, completion)`: `0.0` if there is no `EOS`; else check that the tokens before the first `EOS` are digits that sum to `target`.
2. `group_advantages(rewards, scale_by_std=True)`: rewards have shape `(n_prompts, G)`. Subtract each row's mean; divide by the row's (unbiased) std `+ eps` only when `scale_by_std`. A group where every answer has the same reward must give zeros.
3. `kl_k3(logp, logp_ref)`: with `d = logp_ref − logp`, return `exp(d) − d − 1`.
4. `grpo_loss(...)`: ratio `ρ = exp(logp − logp_old)`, per-token loss `−min(ρA, clip(ρ, 1−ε, 1+ε)A) + β·k3`, masked. Aggregate:
   - `"grpo"`: mean over each answer's own tokens, then mean over answers,
   - `"dr_grpo"`: sum over all tokens divided by `N · T` (a constant).
5. `train_grpo(...)`: each step, sample `n_prompts` targets, repeat each `G` times, sample, score, compute advantages, compute `logp_old` (and `logp_ref`) without grad, then take `inner_steps` Adam steps on `grpo_loss`.

The tests check hand values, the gradient at `ρ = 1`, all four clipping cases (sign of `A` × side of the clip), that `k3` is an unbiased estimate of `KL(π‖π_ref)`, the length bias of `"grpo"` vs `"dr_grpo"`, the training-loop wiring (contiguous groups, fixed `logp_old` across inner steps, frozen reference, no std scaling for Dr. GRPO), and that the policy learns the task.

## Run

```bash
uv run pytest tests/labs/test_l11_grpo.py -q                      # reference
LAB_TARGET=exercise uv run pytest tests/labs/test_l11_grpo.py -q  # your attempt
```

## Stretch goals

- DAPO (Yu et al. 2025, [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)): token-level mean over the whole batch, asymmetric clip (`ε_low = 0.2`, `ε_high = 0.28`), and dynamic sampling that drops groups with all-equal rewards.
- Log the policy entropy per step. Does it collapse? Does a larger `ε_high` slow the collapse?
- Add a "format reward" (0.1 for any answer that ends with `EOS`). Does the policy learn faster, or does it learn to stop early?
- Reward hacking: change `reward_fn` to ignore `EOS`. Watch what the policy does with its last tokens.
- RLOO baseline (Ahmadian et al. 2024, [arXiv:2402.14740](https://arxiv.org/abs/2402.14740)): use the leave-one-out mean of the other `G − 1` rewards as the baseline.
