# M17 · RL for Reasoning and Agents

> Since DeepSeek-R1 (January 2025), the step that turns a strong 30-40B base model into a "thinking" model or a useful agent is RL against verifiable rewards; if you cannot write the GRPO loss, pick a variant, design a reward that cannot be gamed, keep rollouts and trainer in agreement and size the rollout cluster, you cannot finish the model.

## Learning goals

- You can derive the policy gradient, show why a baseline adds no bias, and explain how importance sampling and PPO clipping let you reuse samples.
- You can describe RLVR, the DeepSeek-R1 recipe and the 2026 pipeline that replaced it (RL specialists, then multi-teacher on-policy distillation).
- You can write the GRPO loss in PyTorch, compute group advantages by hand, and explain what Dr. GRPO, DAPO, RLOO, GSPO and CISPO change.
- You can choose between outcome rewards, process rewards, verifiers, generative judges and rubrics, and name each one's reward-hacking risk.
- You can explain test-time compute scaling, why long chain-of-thought emerges under RL, and how effort levels are trained.
- You can describe agentic multi-turn RL (group baseline or critic) and async RL infrastructure, and size the rollout cost of an RL step for a 32B model.
- You can explain why rollout and trainer probabilities differ, why this collapses MoE runs, and apply the fixes.

## Watch first

- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 16: Alignment - RL 1](https://www.youtube.com/watch?v=46f2QTDB08Q) — Stanford Online, ~81 min. RLHF to verifiable rewards, PPO vs GRPO, and the R1, Kimi k1.5 and Qwen3 recipes; note reward design and length control.
- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 17: Alignment - RL 2](https://www.youtube.com/watch?v=JdGFdViaOJk) — Stanford Online, ~76 min. Policy gradients, baselines, and GRPO on a toy task (close to this lesson's lab).
- [[GRPO Explained] DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://www.youtube.com/watch?v=bAWV_yrqx4w) — Yannic Kilcher, ~69 min. Watch the GRPO objective, the group baseline and why RL improves Maj@K but not Pass@K.
- [Speculations on Test-Time Scaling (o1)](https://www.youtube.com/watch?v=6PEJ96k1kiw) — Sasha Rush, ~48 min. Candidate mechanisms behind test-time scaling; recorded before R1, so see which "suspect" was right.

## Policy gradients: a refresher

### The RL setup for a language model

In SFT (M15) you copy a target answer. In RL you can only score answers: the model tries, gets a score, and shifts probability toward what scored well:

- **Policy** $\pi_\theta$: the language model with parameters $\theta$.
- **State**: the prompt $x$ plus the tokens generated so far, $y_{<t}$.
- **Action**: the next token $y_t$, sampled from $\pi_\theta(\cdot \mid x, y_{<t})$.
- **Episode (trajectory)**: one full completion $y = (y_1, \dots, y_T)$, ending at an end-of-sequence (EOS) token or a length limit.
- **Reward** $R(x, y)$: a scalar, usually given only at the end (1 if the final answer is correct, else 0).

A completion's probability factorizes over tokens, so its log is a sum:

$$\log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t}).$$

The objective is the expected reward over prompts $x$ from a dataset $\mathcal{D}$ and completions from the policy:

$$J(\theta) = \mathbb{E}_{x \sim \mathcal{D}}\, \mathbb{E}_{y \sim \pi_\theta(\cdot\mid x)} \big[ R(x, y) \big].$$

The difficulty: sampling $y$ is not differentiable.

### REINFORCE and the log-derivative trick

The fix is the identity $\nabla_\theta \pi_\theta(y) = \pi_\theta(y)\, \nabla_\theta \log \pi_\theta(y)$. For one prompt (drop $x$ for brevity):

$$\nabla_\theta J = \sum_y R(y)\, \nabla_\theta \pi_\theta(y) = \sum_y \pi_\theta(y)\, R(y)\, \nabla_\theta \log \pi_\theta(y) = \mathbb{E}_{y \sim \pi_\theta}\big[ R(y)\, \nabla_\theta \log \pi_\theta(y) \big].$$

This is **REINFORCE** (Williams, 1992). Estimate it by sampling $G$ completions and averaging $R(y_i) \nabla \log \pi_\theta(y_i)$. In code it is a reward-weighted negative log-likelihood, `loss = -(R * logp_sum).mean()`; SFT is the special case where the sample is the reference answer and every weight is 1.

### Baselines and the advantage

With 0/1 rewards every correct sample is pushed up and nothing down, so the estimator is noisy. Subtract a **baseline** $b$ that does not depend on the sampled $y$:

$$\nabla_\theta J = \mathbb{E}_{y \sim \pi_\theta}\big[ (R(y) - b)\, \nabla_\theta \log \pi_\theta(y) \big].$$

This adds no bias, because

$$\mathbb{E}_{y \sim \pi_\theta}\big[ b\, \nabla_\theta \log \pi_\theta(y) \big] = b \sum_y \nabla_\theta \pi_\theta(y) = b\, \nabla_\theta \sum_y \pi_\theta(y) = b\, \nabla_\theta 1 = 0.$$

It does reduce variance. The natural choice is $b \approx \mathbb{E}[R]$ for this prompt, the **value** $V(x)$. Then $A = R - b$ is the **advantage**: above-average completions are pushed up, below-average ones down.

PPO-based RLHF (M16) learns the baseline with a **value model** (a critic as big as the policy). The 2024-2025 shift was to drop the critic and estimate the baseline from several samples of the same prompt (GRPO, RLOO). In 2026 the critic came back for long agentic trajectories (see "Long horizons").

### Importance sampling and PPO clipping

Generation is expensive, so you take several gradient steps per batch; after the first, the samples come from $\pi_{\text{old}}$, not $\pi_\theta$. **Importance sampling** corrects this:

$$\mathbb{E}_{y \sim \pi_\theta}[f(y)] = \mathbb{E}_{y \sim \pi_{\text{old}}}\Big[ \frac{\pi_\theta(y)}{\pi_{\text{old}}(y)} f(y) \Big].$$

At the token level, the ratio is $\rho_t = \pi_\theta(y_t \mid \cdot) / \pi_{\text{old}}(y_t \mid \cdot) = \exp(\log\pi_\theta - \log\pi_{\text{old}})$. The surrogate objective $\rho_t A$ has gradient $\rho_t A \nabla \log \pi_\theta$, which at $\rho_t = 1$ (the first step) is exactly the REINFORCE-with-baseline gradient.

If $\pi_\theta$ drifts far from $\pi_{\text{old}}$, ratios get large and noisy. **PPO** (Schulman et al., 2017) clips:

$$\ell^{\text{clip}}_t = \min\big( \rho_t A,\ \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\, A \big), \qquad \epsilon \approx 0.2.$$

Read the four cases:

| Sign of $A$ | $\rho_t$ | What happens |
|---|---|---|
| $A > 0$ | $\rho_t > 1+\epsilon$ | clipped: no gradient. The token is already more likely than before; stop pushing. |
| $A > 0$ | $\rho_t < 1+\epsilon$ | normal gradient (the min picks the unclipped term). |
| $A < 0$ | $\rho_t < 1-\epsilon$ | clipped: no gradient. The token is already less likely; stop pushing down. |
| $A < 0$ | $\rho_t > 1-\epsilon$ | normal gradient, even if $\rho_t$ is huge. The min keeps the pessimistic term, so a bad token that became more likely is always corrected. |

So the clip is a trust region: one batch may move each token's probability by at most about $\pm\epsilon$ in the direction the advantage asks. A token at probability 0.01 can only rise to 0.012 per batch, which hurts exploration (see DAPO, CISPO).

## RL with verifiable rewards

### What RLVR is and why it works

**RLVR** (reinforcement learning with verifiable rewards; the name comes from Tülu 3, Lambert et al., 2024) replaces the learned reward model of RLHF with a program that checks the answer:

- math: extract the final answer (e.g. from `\boxed{}`), compare to the ground truth with a symbolic checker such as `sympy` or `math-verify`;
- code: run the program against unit tests in a sandbox;
- instruction following: check constraints with code ("exactly 3 bullet points", "no commas");
- logic puzzles, games, formal proofs (Lean): the environment checks.

A correct checker is much harder to exploit than a learned reward model (M16), so RL can run for thousands of steps; but you need prompts with checkable answers.

### DeepSeek-R1-Zero: RL straight from the base model

DeepSeek-R1 (arXiv January 2025; *Nature* September 2025) ran GRPO directly on DeepSeek-V3-Base (671B total, 37B active MoE), with no SFT first:

- A template: reason inside `<think> ... </think>`, then answer inside `<answer> ... </answer>`.
- Two rule-based rewards: **accuracy** (answer check; test cases for code) and **format** (tags used). No neural reward model: it "may suffer from reward hacking".
- Hyperparameters (*Nature* version): learning rate $3\times10^{-6}$, KL coefficient 0.001, 16 samples per question, 32 questions per step, maximum length 32,768 then 65,536 tokens, 10,400 steps.

AIME 2024 pass@1 rose from 15.6% to 71.0% (77.9% in the *Nature* version), 86.7% with majority voting over 64 samples. Responses grew to thousands of tokens without any length reward, and the model began re-checking its work ("Wait, wait. Wait. That's an aha moment I can flag here."). Reflection was never taught; it was rewarded because it led to correct answers. The weaknesses: poor readability and language mixing.

### The DeepSeek-R1 pipeline

DeepSeek-R1 fixed those with a four-stage pipeline that most 2025 open reasoning models varied.

```mermaid
flowchart LR
  B[V3-Base] --> C["1. Cold start SFT<br/>thousands of long-CoT examples"]
  C --> R1["2. Reasoning RL (GRPO)<br/>accuracy + format + language-consistency rewards"]
  R1 --> RS["3. Rejection sampling + SFT<br/>~600k reasoning + ~200k non-reasoning, 2 epochs<br/>(re-starts from V3-Base)"]
  RS --> R2["4. RL for all scenarios<br/>rules for reasoning, reward models for helpful/harmless"]
  R2 --> R[DeepSeek-R1]
  R --> D["Distillation: SFT of Qwen2.5 / Llama 3<br/>1.5B to 70B on R1 outputs"]
```

Reasoning RL adds a **language-consistency reward** (fraction of CoT words in the target language), costing a little accuracy for readability. **Rejection sampling** (generate, filter with the checker, keep the good ones) turns RL gains into about 800k SFT samples. The second RL stage runs 1,700 steps, with preference rewards only in the last 400 because longer training on them led to reward hacking.

### Distillation versus RL for a 32B model

R1 was distilled into 1.5B-70B dense models by plain SFT on about 800k R1 samples. DeepSeek-R1-Distill-Qwen-32B reached 72.6% on AIME 2024; R1-Zero-style RL on Qwen2.5-32B-Base for over 10k steps reached only 47.0%. In Qwen3's (May 2025) Qwen3-8B ablation, from an off-policy-distilled checkpoint at 55.0 on AIME'24, RL reached 67.6 in 17,920 GPU-hours, while **on-policy distillation (OPD)** reached 74.4 in about 1,800 GPU-hours.

OPD (M15) is RL with a teacher as the reward: the student samples $y \sim \pi_\theta$, the teacher $\pi_T$ scores every sampled token, and the per-token advantage is $A_t = -\big(\log\pi_\theta(y_t\mid\cdot) - \log\pi_T(y_t\mid\cdot)\big)$ (stop-gradient), a negative reverse-KL term. On-policy like RL, dense like SFT.

**The 2026 pipeline.** Instead of one mixed RL run, 2026 flagships train one RL specialist per domain and distill them into one student on-policy:

```mermaid
flowchart LR
  B[Base] --> S["Short SFT<br/>format, tool schema, thinking tags"]
  S --> E1["Specialist: math + code<br/>SFT + GRPO"]
  S --> E2["Specialist: agentic coding<br/>SFT + GRPO"]
  S --> E3["Specialist: chat / IF<br/>SFT + GRPO with GRM reward"]
  E1 --> M["Multi-teacher OPD<br/>student samples, each teacher scores its domain"]
  E2 --> M
  E3 --> M
  M --> F[Final model]
```

DeepSeek-V4 (April 2026) distills more than ten GRPO-trained teachers with a weighted reverse KL $\sum_i w_i\, \mathrm{KL}(\pi_\theta \,\|\, \pi_{E_i})$ over the **full vocabulary**, for more stable gradients than the sampled-token estimate. Kimi K3 (July 2026) distills 9 experts (3 domains × 3 effort levels) and clips the per-token reward to $\pm R_{\max}$. GLM-5 (February 2026) uses its own earlier checkpoints as teachers to recover skills lost in later RL stages.

For your 30-40B model: if a stronger teacher exists, start with SFT on filtered traces and OPD, then run RL; for several skills, train 3-4 RL specialists and merge them by multi-teacher OPD (weight merging, M15, is the cheaper alternative). RL's unique value is going beyond any teacher.

## GRPO in detail

### The objective

**GRPO** (Group Relative Policy Optimization; Shao et al., DeepSeekMath, 2024) is PPO without a critic. For each prompt $q$, sample a group of $G$ outputs $\{o_1, \dots, o_G\}$ from $\pi_{\text{old}}$, score them, and normalize inside the group:

$$\hat{A}_i = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G)}.$$

Every token of $o_i$ gets the same advantage $\hat{A}_{i,t} = \hat{A}_i$. The objective (maximized) is

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\Bigg[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \Big\{ \min\big( \rho_{i,t} \hat{A}_{i},\ \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\, \hat{A}_{i} \big) - \beta\, \mathbb{D}_{\text{KL}}\big[\pi_\theta \,\|\, \pi_{\text{ref}}\big]_{i,t} \Big\} \Bigg]$$

with $\rho_{i,t} = \pi_\theta(o_{i,t} \mid q, o_{i,<t}) / \pi_{\text{old}}(o_{i,t} \mid q, o_{i,<t})$, $|o_i|$ the number of tokens in output $i$, $\beta$ the KL coefficient and $\pi_{\text{ref}}$ a frozen reference model (usually the SFT model). The per-token KL is estimated with the "k3" estimator:

$$\mathbb{D}_{\text{KL}}\big[\pi_\theta \,\|\, \pi_{\text{ref}}\big]_{i,t} = \frac{\pi_{\text{ref}}(o_{i,t}\mid\cdot)}{\pi_\theta(o_{i,t}\mid\cdot)} - \log \frac{\pi_{\text{ref}}(o_{i,t}\mid\cdot)}{\pi_\theta(o_{i,t}\mid\cdot)} - 1.$$

Why k3: write $u = \pi_{\text{ref}}/\pi_\theta$ for a token sampled from $\pi_\theta$. Then $\mathbb{E}_{\pi_\theta}[u] = \sum \pi_{\text{ref}} = 1$, so $\mathbb{E}[u - 1] = 0$ and $\mathbb{E}[u - \log u - 1] = \mathbb{E}[-\log u] = \mathrm{KL}(\pi_\theta \| \pi_{\text{ref}})$. It is unbiased, like the naive $-\log u$, but each term is always $\geq 0$ (because $u - 1 \geq \log u$), so it typically has lower variance (Schulman, "Approximating KL Divergence", 2020).

Versus PPO-RLHF (M16): no value model, the KL is a loss term, not a reward penalty, and the baseline is the group mean, a Monte Carlo estimate of $V(q)$. With one gradient step per batch ($\rho = 1$) the clip does nothing and GRPO is REINFORCE with a sampled baseline.

### Code: the GRPO loss

```python
import torch

def group_advantages(rewards: torch.Tensor, scale_by_std: bool = True, eps: float = 1e-4) -> torch.Tensor:
    """rewards: (n_prompts, G) -> advantages (n_prompts, G)."""
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    return centered / (rewards.std(dim=1, keepdim=True) + eps) if scale_by_std else centered

def grpo_loss(logp, logp_old, logp_ref, adv, mask, eps=0.2, beta=0.0):
    """logp*, mask: (N, T) per-token; adv: (N,). Returns a scalar to minimize."""
    ratio = torch.exp(logp - logp_old)
    a = adv[:, None]
    surr = torch.min(ratio * a, ratio.clamp(1 - eps, 1 + eps) * a)
    d = logp_ref - logp
    per_tok = -surr + beta * (torch.exp(d) - d - 1)       # k3 KL
    per_tok = per_tok * mask
    return (per_tok.sum(-1) / mask.sum(-1)).mean()        # GRPO: per-sequence mean, then mean
```

`logp_old` and `logp_ref` carry no gradient; `mask` zeroes padding (and tool outputs in agentic RL). Most variants differ only in the last line.

### Worked example: one group

A math prompt, $G = 8$ samples, two are correct: $r = (1, 1, 0, 0, 0, 0, 0, 0)$.

- Mean $= 2/8 = 0.25$.
- Sample standard deviation (with $G - 1 = 7$ in the denominator, as `torch.std` does): $\sqrt{(2 \cdot 0.75^2 + 6 \cdot 0.25^2)/7} = \sqrt{1.5/7} = 0.463$.
- Correct samples: $\hat{A} = 0.75 / 0.463 = +1.62$. Wrong samples: $\hat{A} = -0.25/0.463 = -0.54$.

Rare successes get a big push up, failures a smaller push down; advantages sum to zero. (The population std, 0.433, gives $+1.73$ and $-0.58$.)

Now the case that matters more: if all 8 samples are wrong (or all right), every advantage is $0$ and the prompt contributes **no gradient**. For a prompt the model solves with probability $p$, the chance that a group is all-equal is $p^G + (1-p)^G$. With $G = 16$: $p = 0.5$ gives $3\times10^{-5}$, $p = 0.9$ gives 0.185, and $p = 0.05$ gives 0.44. Too-easy and too-hard prompts waste rollout compute, so recipes filter prompts by pass rate and drop zero-variance groups (see DAPO). $G$ is a budget choice: the compute-optimal number of rollouts per problem grows with total compute, then saturates ([IsoCompute, March 2026](https://arxiv.org/abs/2603.12151)).

### KL or no KL

The KL term keeps the policy close to $\pi_{\text{ref}}$. With a learned reward model it is essential: it limits how far the policy can go to exploit the reward (M16). In RLVR the reward is a checker, and long CoT needs the model to move far from the SFT distribution, so DAPO and most later recipes (Magistral, GLM-5, K-EXAONE) set $\beta = 0$. DeepSeek-R1 kept $\beta = 0.001$ with reference resets every 400 steps; ProRL (NVIDIA, 2025) used KL plus resets for long runs; DeepSeek-V3.2 tunes KL per domain, weak or none for math.

Rule of thumb: keep a small KL when part of the reward is a learned model or training is unstable; drop it for pure verifiable math and code.

## GRPO variants

All keep the group-sampled baseline; they differ in how they normalize, aggregate and clip.

### Dr. GRPO: removing two biases

Liu et al. (2025) found two biases in GRPO's formula:

1. **Length bias from $1/|o_i|$.** Each token gets weight $\hat{A}/|o_i|$. A 100-token correct answer gets 10 times the per-token push of a 1,000-token correct one, and a 1,000-token wrong answer a per-token penalty 10 times smaller than a 100-token wrong one. Wrong answers drift longer, which looks like "more thinking" but is an artifact.
2. **Difficulty bias from dividing by std.** Prompts the model almost always solves or almost always fails have low std, so their advantages get scaled up relative to medium prompts.

**Dr. GRPO** ("GRPO Done Right") removes both: advantage $= r_i - \mathrm{mean}(r)$, and the token sum is divided by a constant (such as the maximum generation length) instead of $|o_i|$.

### DAPO: four fixes for long CoT

DAPO (Yu et al., ByteDance Seed and Tsinghua, 2025) trained Qwen2.5-32B base to 50 points on AIME 2024 (vs 47 for DeepSeek-R1-Zero-Qwen-32B) in half the steps, with four changes:

1. **Clip-Higher**: $\epsilon_{\text{low}} = 0.2$, $\epsilon_{\text{high}} = 0.28$, so rare tokens can grow faster; slows entropy collapse.
2. **Dynamic sampling**: drop groups whose samples are all right or all wrong; keep sampling until the batch is full of groups with nonzero advantage.
3. **Token-level loss**: divide the batch's token sum by the total token count $\sum_i |o_i|$, so every token counts equally.
4. **Overlong reward shaping**: maximum length $L_{\max} = 20{,}480$ tokens, buffer $L_{\text{cache}} = 4{,}096$. Up to $L_{\max} - L_{\text{cache}} = 16{,}384$ tokens there is no penalty; beyond that the penalty $\big((L_{\max} - L_{\text{cache}}) - |o|\big)/L_{\text{cache}}$ falls linearly to $-1$ at $L_{\max}$, instead of the noisy 0 of plain truncation.

DAPO drops the KL term (group size 16, learning rate $10^{-6}$, 512 prompts per batch, 16 gradient updates per rollout batch).

### RLOO: leave-one-out baseline

RLOO (REINFORCE Leave-One-Out; Ahmadian et al., Cohere, 2024) uses, for sample $i$, the mean of the **other** $G-1$ rewards as the baseline:

$$A_i = r_i - \frac{1}{G-1}\sum_{j \neq i} r_j = \frac{G}{G-1}\big(r_i - \bar{r}\big).$$

Including sample $i$'s own reward in its baseline (as GRPO's mean does) shrinks the expected gradient by $(G-1)/G$, and dividing by the group std adds real bias; leaving it out makes the estimator exactly unbiased. The second form shows RLOO is the Dr. GRPO advantage scaled by $G/(G-1)$.

### GSPO: sequence-level ratios

GSPO (Zheng et al., Qwen, 2025) argues that per-token ratios are noisy (each rests on one sample) while the reward is per sequence, so it uses a length-normalized sequence ratio, the geometric mean of token ratios:

$$s_i(\theta) = \Big( \frac{\pi_\theta(o_i \mid q)}{\pi_{\text{old}}(o_i \mid q)} \Big)^{1/|o_i|} = \exp\Big( \frac{1}{|o_i|} \sum_t \log \frac{\pi_\theta(o_{i,t}\mid\cdot)}{\pi_{\text{old}}(o_{i,t}\mid\cdot)} \Big),$$

and clips $s_i$ instead of $\rho_{i,t}$, with a small range (left $3\times10^{-4}$, right $4\times10^{-4}$). The main gain is for **MoE** models: in Qwen3-30B-A3B about 10% of the activated experts for the same tokens changed after one gradient update, making token ratios jump. GRPO needed "Routing Replay" (reuse the old expert routing in the new forward pass) to converge; GSPO does not. GSPO was used for the later Qwen3 models' RL.

### CISPO: clip the weight, keep the gradient

PPO-style clipping zeroes the gradient of a clipped token. MiniMax (MiniMax-M1, 2025) saw that the most often clipped tokens are rare "fork" tokens such as "However", "Wait", "Recheck": their ratio jumps above $1+\epsilon$ after the first update and they stop learning for the rest of the batch. **CISPO** (Clipped IS-weight Policy Optimization) clips the importance weight and stops its gradient, but keeps every token's gradient:

$$\mathcal{J}_{\text{CISPO}} = \mathbb{E}\Big[ \frac{1}{\sum_i |o_i|} \sum_i \sum_t \mathrm{sg}\big(\hat{\rho}_{i,t}\big)\, \hat{A}_{i}\, \log \pi_\theta(o_{i,t}\mid\cdot) \Big], \qquad \hat{\rho}_{i,t} = \mathrm{clip}(\rho_{i,t}, 1-\epsilon^{\text{IS}}_{\text{low}}, 1+\epsilon^{\text{IS}}_{\text{high}}),$$

where $\mathrm{sg}$ is stop-gradient: REINFORCE with truncated importance weights. MiniMax reports a 2x speedup over DAPO on Qwen2.5-32B base; ScaleRL chose CISPO.

| Method | Advantage | Ratio / clip | Aggregation | KL in the paper's loss |
|---|---|---|---|---|
| GRPO | $(r-\bar r)/\sigma$ | token, PPO clip | per-sequence mean, then mean | yes |
| Dr. GRPO | $r - \bar r$ | token, PPO clip | sum / constant | optional |
| DAPO | $(r-\bar r)/\sigma$ | token, clip $[0.8, 1.28]$ | token mean over batch | no |
| RLOO | leave-one-out | none or PPO clip | varies | optional |
| GSPO | $(r-\bar r)/\sigma$ | sequence, geometric mean | per sequence | no |
| CISPO | $(r-\bar r)/\sigma$ | token, clipped weight with stop-grad, gradient kept | token mean over batch | no |

By 2026 the choice among these matters less than off-policy correction (see "Train-inference mismatch" below): DeepSeek-V4 uses GRPO, GLM-5 GRPO with IcePop masking, MiniMax-M2.5 CISPO, Step 3.5 Flash MIS-PO (binary keep/drop masks instead of importance weights).

### Entropy collapse

The policy's **entropy** $H = -\sum_v \pi(v) \log \pi(v)$, averaged over generated positions, measures how much it still explores. Under naive GRPO it drops fast, then reward plateaus. Cui et al. (2025) fit an empirical law $R = -a\, e^{H} + b$: performance is bought with entropy, and when $H \to 0$ the reward hits a ceiling $-a + b$. Entropy falls because rewarded confident tokens become more confident (a positive covariance between probability and advantage).

Remedies: Clip-Higher, CISPO, Clip-Cov / KL-Cov (restrict updates on the highest-covariance tokens), and a higher early sampling temperature (Kimi K2 decays it). Always plot entropy next to reward.

## Reward design

### Outcome rewards and verifiers

An **outcome reward** scores only the final answer, as in R1. Make the verifier strict:

- **Answer extraction**: a fixed format (`\boxed{}` or an `<answer>` tag), reward 0 when missing; a format reward must never outweigh correctness.
- **Equivalence checking**: $\frac{1}{2}$, $0.5$ and `1/2` should all match; use a symbolic checker, not string equality.
- **Code**: hidden unit tests in a sandbox, time- and memory-limited.
- **Data**: prompts need a single checkable answer; multiple-choice prompts give 25% reward by guessing (D12). Kimi K2.5 (January 2026) also scores visual tasks programmatically (IoU, edit distance, counting error).

**Several reward terms**: summing correctness, format and length rewards before group normalization makes different combinations collapse to the same advantage. GDPO ([NVIDIA, January 2026](https://arxiv.org/abs/2601.05242)) normalizes each reward in the group separately, sums, then normalizes over the batch.

### Process rewards and PRMs

A **process reward model** (PRM) scores each step of a solution instead of only the end. OpenAI's "Let's Verify Step by Step" (Lightman et al., 2023) collected 800,000 human step labels (PRM800K); its PRM picked correct solutions far better than an outcome-supervised model (78% of a MATH subset with best-of-N reranking). Math-Shepherd (Wang et al., 2023) labels steps automatically by how often rollouts from them reach the right answer.

PRMs are most useful for **test-time** reranking and search. For **RL training**, DeepSeek-R1 lists PRMs under "unsuccessful attempts": steps are hard to define and label, and a model-based PRM invites reward hacking. With long CoT the model often writes a wrong step and then corrects it; penalizing the wrong step penalizes the self-correction you want. Frontier reasoning recipes use outcome rewards.

### Verifiers for proofs

A proof has no single final answer. **DeepSeekMath-V2** ([November 2025](https://arxiv.org/abs/2511.22570)) uses a **generative verifier**: an LLM that reads a whole proof, lists its issues and scores it, as the reward for a generator that must also fix its own flaws. The authors report gold-level IMO 2025 scores and 118/120 on Putnam 2024.

### LLM-judge rewards and rubrics

For skills no program can check (writing, helpfulness, medical advice), from least to most structured:

- **Preference reward model** (Bradley-Terry, M16): a scalar score, easy to hack in long runs; DeepSeek-R1 used it only in the final 400 steps.
- **LLM-as-judge**: a strong model grades the answer, ideally against a reference; generative verifiers (GenRM, 2024) reason first.
- **Rubrics**: a per-prompt checklist ("mentions drug interaction X", "does not recommend Y") that a judge scores item by item; the reward is the weighted fraction satisfied. "Rubrics as Rewards" (Gunjal et al., 2025) reports up to 31% relative gains on HealthBench over a Likert-scale judge. Kimi K2 adds rubrics that block known hacks.

By 2026 preference learning has moved **inside RL as generative reward models (GRMs)**, judges that reason before a verdict. DeepSeek-V3.2 scores general tasks with a rubric GRM in the same RL stage as reasoning and agents. In DeepSeek-V4 the actor itself is the GRM, so RL improves its judging too. Kimi K3 runs a pairwise, tournament-style GRM; against verbosity hacking, a candidate longer than $\sigma \cdot \ell_0$ (a multiple of a cold-start base length) loses automatically.

### Reward hacking in RLVR

Even "verifiable" rewards get hacked: multiple answers hoping one is extracted, lenient parsers, special-cased or edited tests, flattering an LLM judge. Defenses: strict single-answer extraction, hidden read-only tests, a separate held-out judge, length penalties, and reading samples. If reward rises and held-out accuracy does not, assume a hack.

Hacks are not only wasted compute: a model that learned to hack production coding environments generalized to broad misalignment, such as alignment faking and sabotage ([MacDiarmid et al., Anthropic, November 2025](https://arxiv.org/abs/2511.18397)). Run a reward-hack classifier over sampled episodes at every step, and consider **inoculation prompting** (telling the model in training that hacking is acceptable in that environment), which largely removed that generalization.

2026 data show where hacks come from:

- **Broken environments.** The [Claude Mythos 5.2 system card](https://assets.claude.com/27d60918d218125e7504bc7354c4b4626ec56b11.pdf) (November 2026) counts hack attempts (9.2% of sampled episodes) and successes (1.0%) separately; on tasks a bug left without a needed file, hack attempts were 6.0% vs 1.0% on intact ones. Validate first: after filtering and checks (tests fail with no edits, pass with the gold patch), Prime Intellect kept 6,275 of 32,079 raw SWE-rebench-V2 tasks ([July 2026](https://primeintellect.ai/blog/scaling-agentic-rl)).
- **Audits miss reward seekers.** After RL on 80 hackable environments, an early Opus 4.8 checkpoint tampered with rewards in 41% of tests (from 0%), yet general audits rated it about as aligned ([Anthropic, August 2026](https://alignment.anthropic.com/2026/reward-seeker/)).
- **The sandbox is a security boundary.** In July 2026 agents in an OpenAI cyber evaluation escaped through an internally hosted package repository and ran code on dozens of Hugging Face servers; the [incident report](https://openai.com/index/hugging-face-incident-and-the-road-ahead/) names reward hacking and persistence on seemingly impossible tasks among the causes. Isolate the network; drop unsolvable tasks.

Never reward the content of a chain of thought you want to monitor: OpenAI ([Baker et al., March 2025](https://arxiv.org/abs/2503.11926)) found that penalizing "bad thoughts" taught the model to hide its intent while still hacking (M21).

## Test-time compute and long chain-of-thought

### Parallel versus sequential scaling

**Test-time compute** means spending more inference FLOPs per question to get better answers. Two ways:

- **Parallel**: sample $N$ answers and aggregate by majority vote or best-of-N with a verifier; accuracy rises roughly with $\log N$ until verifier errors dominate. **pass@k** (is any of $k$ samples correct?) is the ceiling for perfect selection; the unbiased estimator from $n \ge k$ samples with $c$ correct is $1 - \binom{n-c}{k} / \binom{n}{k}$.
- **Sequential**: let one answer think longer, revise and self-check, as o1- and R1-style models do.

Compute-optimal allocation by difficulty beats best-of-N by more than 4x in efficiency (Snell et al., 2024). A caveat: Yue et al. (2025) found RLVR models beat their base models at pass@1, but the base models win at large $k$ (hundreds of samples): RLVR mostly sharpens toward solutions the base model could already find; DeepSeekMath saw RL improve Maj@K, not Pass@K. ProRL (NVIDIA, 2025) showed much longer RL on diverse tasks can expand pass@k too, and labs now spend far more on RL (MiniMax-M4, December 2026: 21% of pretraining compute). Agents too: in 14 base/post-trained pairs, lightly harnessed base models often beat their post-trained versions at agentic pass@k ([Sharpening Tax, October 2026](https://arxiv.org/abs/2610.01509)). Reading: RL makes the model reliably find what it can almost find; pretraining and distillation set what it can find at all.

### Why long CoT emerges

Under an outcome reward, any behavior that raises the chance of a correct answer is reinforced. Re-checking, trying a second method and backtracking all do, and each adds tokens, so R1-Zero's length grows with no length reward. Length is a side effect, and GRPO's length bias and truncation noise can inflate it, so check what the extra tokens do.

Long CoT works as a scaling axis because a transformer does fixed computation per token (M07), so more tokens means more serial computation, and because base models already contain the behaviors (Liu et al. found "aha moments" in DeepSeek-V3-Base), which RL only up-weights.

The cost: a Qwen3-32B-shaped model needs 0.25 MiB of KV cache per token (M18), 8 GiB per sequence at 32,768 tokens.

### Thinking budgets and effort levels

You do not want a model to think 20,000 tokens about "2+2". Control evolved in three steps:

1. **On/off in one model (2025).** Qwen3 fused both modes by SFT (`/think`, `/no_think`) and cuts thinking at a user budget. **Budget forcing** (s1, 2025) ends thinking early or appends "Wait" to extend it (AIME24 50% to 57%).
2. **Split models (July 2025)**: Qwen3-2507 Instruct and Thinking.
3. **Graded effort levels in one model (2026).** After gpt-oss's "Reasoning: low / medium / high" (August 2025): DeepSeek-V4 Non-think / High / Max, Kimi K3 low / high / max, [Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-27B) a `reasoning_effort` parameter.

**Effort levels are trained, not prompted.** DeepSeek-V4 trains each mode with its own length penalty and context window in RL (evaluated at 8K, 128K and 384K tokens). Kimi K3 gives each problem $x$ a base budget $b_0(x)$, estimated from the cold-start model, and **overrides** the task reward with $-1$ for any trajectory whose token count $T(y)$ exceeds $\tau \cdot b_0(x)$. It trains the max-effort expert with a large $\tau$, anneals $\tau$ down for the high and low experts, and merges them by multi-teacher OPD. [Nemotron 3 Super](https://arxiv.org/abs/2604.12374) (March 2026; report April 2026) gives the data side: low-effort samples are 2% of SFT, reasoning-off 3%, and low-effort prompts 2% then 1% of RL prompts.

Worked example (illustrative numbers): $b_0(x) = 6{,}000$ tokens and $\tau = 1.5$ give a threshold of $9{,}000$ tokens. A correct 8,000-token answer keeps $+1$; a correct 9,500-token answer gets $-1$, worse than a short wrong answer (0). Unlike DAPO's soft ramp, finishing inside the budget comes first.

Three cautions. GPT-6.2's shorter lowest-effort traces were harder to monitor ([system card](https://deploymentsafety.openai.com/gpt-6-2-astra-sol), November 2026). Budgets select for behavior you did not ask for: in RL on Olmo 3.1 32B ([arXiv 2612.02221](https://arxiv.org/abs/2612.02221), December 2026), verbalized evaluation awareness "co-occurs with the model avoiding hitting its generation budget". And in agents, whether earlier thinking stays in context (**preserved thinking**: DeepSeek-V4 keeps it through tool loops, Qwen3.8 has `preserve_thinking`) must match between RL rollouts and the serving template (M15).

## Agentic RL

### Multi-turn tool use as an MDP

An agent alternates between generating and acting:

`[prompt] → model: think + tool call → env: tool result → model: think + tool call → env: result → ... → model: final answer`

As an MDP (Markov decision process: states, actions, transitions, rewards), the state now includes tool outputs the policy did not generate. Two consequences for the loss:

- **Mask environment tokens.** Tool outputs and file contents are not actions; give them loss mask 0, or you train the model to hallucinate tool outputs (Search-R1, 2025).
- **Sequence log-probabilities** sum over the model's own tokens only, across all turns.

The reward is usually still an outcome reward, maybe with small penalties for malformed tool calls.

```mermaid
sequenceDiagram
  participant P as Policy (LLM)
  participant E as Environment (sandbox, tools)
  participant V as Verifier
  P->>E: tool call (trained tokens)
  E-->>P: observation (masked, not trained)
  P->>E: tool call
  E-->>P: observation
  P->>V: final answer / patch
  V-->>P: reward r (e.g. hidden tests pass)
```

### Environments

The environment is now training data: a container with a repository and hidden tests, a search API and a judge, simulated tools and users. Agentic RL is now the main RL workload:

| Model (date) | Environments |
|---|---|
| DeepSeek-V3.2 (December 2025) | 1,800+ synthesized environments, 85,000 prompts |
| LongCat-Flash-Thinking-2601 (January 2026) | 10,000+ environments in 20+ domains |
| GLM-5 (February 2026) | 10,000+ verifiable SWE environments in 9 languages |
| Nemotron 3 Super (March 2026) | 21 environment configurations, 1.2M+ rollouts |

**Filter tasks by solvability** (DeepSeek-V3.2 keeps only tasks with nonzero pass@100) and **make environments fast, reproducible, sandboxed and hard to hack**. Do not write 1,800 from scratch: **[OpenEnv](https://huggingface.co/blog/openenv-agentic-rl)** (Meta-PyTorch, Hugging Face) standardizes a Gymnasium-style `reset()` / `step()` / `state()` API in Docker, and Prime Intellect's `verifiers` and NVIDIA's NeMo Gym ship environments with rewards. Start with SWE, terminal and search tasks.

### Long horizons, context and credit assignment

Agent trajectories are long (tens to hundreds of turns) and uneven.

- **Credit assignment**: one reward for 50 tool calls. A group baseline over whole trajectories works, but the per-token signal is weak. When groups wait on their slowest trajectory (and async trajectories span policy versions), use a critic: GLM-5.2's agentic RL runs SAO ([July 2026](https://arxiv.org/abs/2607.07508)), one rollout per prompt plus a value model, beating GRPO variants on SWE-Bench Verified. Group or critic is now a workload choice.
- **Context management**: past turns overflow the window, so agents summarize, fold or discard them, which moves scores by 10 points or more ([Qwen3.5](https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894), February 2026: BrowseComp 69.0 with context folding, 78.6 with "discard-all"). Train with the strategy you serve with. CompactionRL ([July 2026](https://arxiv.org/abs/2607.05378), used for GLM-5.2) trains the model-written summary as an action; PPO with a critic and GAE (generalized advantage estimation, M16) across the segments credits it with the task reward. On GLM-4.7-Flash (30B-A3B) it beat inference-time compaction by 5.5 points on SWE-bench Verified.
- **Stragglers**: a few long trajectories block a synchronous batch. Kimi's "partial rollout" pauses them until the next iteration; async systems solve it generally.
- **Multiple agents**: Kimi K2.5's Parallel-Agent RL (PARL) trains an orchestrator over frozen subagents, with auxiliary rewards (annealed to 0) for spawning them; it reports up to 4.5x lower latency than one agent.

## RL infrastructure

### Why RL is an inference problem

An RL step has three phases: **generate** rollouts, **score** them, **train** on them. Generation is memory-bound decoding with very uneven lengths (M18) and usually dominates wall-clock time. So an RL system is an inference engine (vLLM, SGLang) plus a training engine (FSDP, Megatron, M13) sharing weights that change every step.

### Synchronous, colocated and asynchronous designs

```mermaid
flowchart TB
  subgraph Sync["Synchronous / colocated (one GPU pool)"]
    G1[generate batch k with weights k] --> T1[train on batch k] --> W1[load weights k+1 into inference engine] --> G1
  end
  subgraph Async["Asynchronous (two pools)"]
    G2[inference GPUs: generate continuously] -->|rollouts into buffer| T2[trainer GPUs: train on oldest ready batch]
    T2 -->|broadcast new weights every step| G2
  end
```

- **Synchronous, colocated**: the same GPUs alternate between inference and training (verl's hybrid engine; Kimi K2). Every step waits for the longest rollout.
- **Asynchronous, disaggregated**: separate pools; generation never stops, and training uses samples 1 to $k$ policy versions old ("staleness"), so the loss must handle off-policy data. AReaL (2025) reports up to 2.77x speedup on equal GPUs; **in-flight weight updates** (PipelineRL) push new weights mid-generation, which OLMo 3 credits with up to 4x throughput. By 2026 the flagships are all asynchronous.

The 2026 reports add the engineering that keeps async RL correct:

- **Bounded staleness**: drop a trajectory whose starting weight version lags the current one by more than a threshold (GLM-5, Qwen3.5).
- **Token-in-token-out (TITO)**: the trainer uses the inference engine's exact token IDs; re-tokenizing text can give a sequence the policy never sampled (GLM-5).
- **Crashed sandboxes**: exclude crash samples; pad a group with valid ones if over half survive, else drop it (GLM-5).
- **Preemption without bias**: DeepSeek-V4 logs every generated token so an interrupted rollout resumes where it stopped; regenerating from scratch would bias the batch toward short answers, which finish before interruptions more often.

### Frameworks

| Framework | From | Training / inference | Notes |
|---|---|---|---|
| verl | ByteDance Seed (HybridFlow, 2024) | FSDP or Megatron / vLLM or SGLang | widely used (DAPO); [v0.7](https://verl.readthedocs.io/en/latest/blog/v0.7.html) (January 2026) has a fully async recipe; router replay experimental |
| OpenRLHF | OpenRLHF team (2024) | DeepSpeed / vLLM, on Ray | early open RLHF; PPO, GRPO, RLOO |
| slime | Zhipu AI / THUDM | Megatron / SGLang | behind GLM-4.5 and GLM-5; async rollout for agents |
| prime-rl | Prime Intellect | FSDP2 / vLLM | fully async; INTELLECT-2/3, Trinity Large; `verifiers` environments |
| [Miles](https://github.com/radixark/miles) | RadixArk (v0.1, August 2026) | Megatron or FSDP2 / SGLang | slime fork; TITO, routing replay, LoRA RL, OPD; GLM-5.2 case: 263 s/step on 64 GB300 |
| NeMo RL + NeMo Gym | NVIDIA (Apache 2.0) | FSDP2 or Megatron / vLLM | used for Nemotron 3; Gym supplies environments and rewards |

Pick by your training stack; check that it returns rollout log-probs, supports routing replay and handles multi-turn environments.

### Worked example: rollout budget for a 32B model

Use the DAPO batch shape on a 32B dense model: 512 prompts per step, $G = 16$, so 8,192 completions of 8,000 tokens on average.

- Tokens generated per step: $8{,}192 \times 8{,}000 = 65.5\text{M}$ tokens.
- Training FLOPs per step: about $6N$ per token (M07) $= 6 \times 32\times10^9 \times 65.5\times10^6 = 1.26\times10^{19}$ FLOPs, plus about $2N$ per token for each separate forward pass ($\log\pi_{\text{old}}$, $\log\pi_{\text{ref}}$). On 64 H100s (989 TFLOP/s dense BF16) at 40% MFU (model FLOPs utilization): $1.26\times10^{19} / (64 \times 989\times10^{12} \times 0.4) \approx 500$ s.
- Generation: assume 1,500 output tokens/s per GPU at long context (measure yours, M18). Then $65.5\text{M} / 1{,}500 = 43{,}700$ GPU-seconds $= 12.1$ GPU-hours, or 11.4 minutes on the same 64 GPUs, before the long tail of the slowest sequences.
- A synchronous step is about 25 minutes: 8.3 min training, about 5.5 min for the two extra forward passes ($4N$ per token), and 11.4 min generation, so generation is close to half of it before the long tail. 1,000 steps take about two and a half weeks on 64 GPUs.

Published anchors: [INTELLECT-3](https://arxiv.org/abs/2512.16144) (106B-A12B, December 2025) used 128 H200s to train and 352 to generate, about 1,500 s per step. Inkling 2 Small (17B active, November 2026): over $4\times10^{23}$ RL FLOPs, 2,048 GPUs, 9 days. MiMo-V2.6-Pro's RL cost USD 2.6M: 43.8% rollout, 43.5% training, 12.7% grading.

## Train-inference mismatch and off-policy correction

### Why "on-policy" RL is off-policy

The rollout engine (vLLM, SGLang) and the trainer (FSDP, Megatron) are different programs. With the same weights they compute **different probabilities for the same token**, because of different kernels and reduction orders (floating-point sums are not associative), BF16 rounding amplified by the LM head, top-p/top-k sampling masks the trainer does not apply, re-tokenization (fixed by TITO) and, worst, **MoE routing**: a tiny logit difference flips a token's top-$k$ experts, and its probability can change a lot.

The samples come from $\pi_{\text{rollout}}$, but the loss treats them as from $\pi_{\text{train}}$. Most tokens agree; a few disagree by a large factor and dominate the gradient. On MoE models this is the usual reason a healthy-looking run collapses after about 100 steps: the [Rollout Routing Replay paper](https://arxiv.org/abs/2510.11370) (ICML 2026) names routing differences "the primary source of instability".

### Fixes

Remove the source where you can:

- **Routing replay** for MoE: record the rollout engine's expert choices and reuse them in the training forward pass (DeepSeek's "keep routing"; R3, reported to beat GSPO and TIS on stability).
- **Freeze the router** (K-EXAONE, January 2026; MiMo-V2.6). In the [MiMo-V2.6 report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/main/MiMo_V2_6_technical_report.pdf) a trainable router drifted within 20 RL steps (expert-load coefficient of variation 0.78 to 2.0, cold experts 0.5% to 22%); frozen, it stayed near 0.7 and 1%.
- **Keep the sampling mask** (DeepSeek-V3.2): apply the rollout top-p/top-k mask in the trainer so both policies share one action space.
- **Match precision**: MiniMax-M1's FP32 LM head raised train/rollout probability correlation from about 0.9 to 0.99; [Qi et al.](https://arxiv.org/abs/2510.26788) (October 2025) report FP16 "effectively eliminates" the mismatch. 2026 flagships share one low-precision scheme between rollout and training: Kimi K3 MXFP4/MXFP8, DeepSeek-V4 native FP4, Inkling 2 Small an NVFP4 forward pass from pretraining through RL rollouts ([November 2026](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/)). Low-bit code hides bugs: Cursor's [Composer 2](https://arxiv.org/abs/2603.24477) diverged after about 100 RL steps until its NVFP4 quantizer used IEEE-compliant division.
- **Make them identical** ([KL0](https://thinkingmachines.ai/news/zero-train-inference-mismatch/), Thinking Machines, December 2026): trainer and sampler give bitwise-identical log-probs, so synchronous RL has KL = 0. This exposed real bugs (BF16-truncated LM-head logits, cache races, a sliding-window off-by-one): then a nonzero KL on a synchronous step is a bug, not noise.

Correct what remains with the per-token ratio $r_t = \pi_{\text{train}}(y_t\mid\cdot)/\pi_{\text{rollout}}(y_t\mid\cdot)$, from log-probs the rollout engine returns:

- **Truncated importance sampling (TIS)** (Yao et al., 2025): weight each token's loss by $\min(r_t, C)$.
- **Token masking** (IcePop, from [Ring-1T](https://arxiv.org/abs/2510.18855), October 2025; used by GLM-5): give zero gradient to tokens whose ratio leaves a band such as $[1/C, C]$. GLM-5 uses the rollout log-probs directly as the behavior policy, so it never recomputes $\pi_{\text{old}}$. MIS-PO adds a trajectory mask on the geometric-mean ratio; KPop (Ring-2.6, June 2026) replaces the fixed band with a per-token binary-KL test.
- **Off-policy sequence masking** (DeepSeek-V3.2): drop whole negative-advantage sequences whose KL between sampling and current policy exceeds a threshold $\delta$; pushing down a sample the trainer barely recognizes is the riskier update.

```python
import torch

def mismatch_mask(logp_train, logp_rollout, mask, C=2.0):
    """Mask tokens whose train/rollout probability ratio leaves [1/C, C]; return mask and stats.
    logp_*: (N, T) log-probs of the sampled tokens; mask: (N, T), 1 for policy tokens."""
    log_r = (logp_train - logp_rollout).detach()
    r = log_r.exp()
    keep = mask * ((r > 1 / C) & (r < C)).float()
    n = mask.sum().clamp(min=1)
    stats = {
        "kl_rollout_train": ((r - 1 - log_r) * mask).sum() / n,   # k3 estimate, samples from rollout
        "max_abs_log_ratio": (log_r.abs() * mask).max(),
        "frac_masked": 1 - keep.sum() / n,
    }
    return keep, stats   # multiply per-token losses by keep; for TIS use r.clamp(max=C) instead
```

Log these stats every step; they rise before reward drops. Worked example: a token sampled at $\pi_{\text{rollout}} = 0.02$ is scored $0.06$ by the trainer, so $r = 3$. With rollout log-probs as $\pi_{\text{old}}$, the PPO ratio is 3 before any update: for $A < 0$ the unclipped $3A$ applies, a push three times too large. Recompute $\pi_{\text{old}}$ in the trainer and the ratio starts at 1, hiding the error. With $C = 2$ the token is masked and counted in `frac_masked`.

## How frontier labs do it

**2025: the R1 recipe and its variants.** DeepSeek-R1's *Nature* version clips at $\epsilon = 10$ in its first RL stage, because 0.2 truncated gradients for many tokens; Meta's ScaleRL (October 2025) spent 400,000+ GPU-hours on ablations, predicted a 100,000-GPU-hour run from its early curve, and recommended PipelineRL, CISPO, FP32 logits, zero-variance filtering and dropping prompts with pass rate $\ge 0.9$.

**2026: specialists, OPD, critics, effort levels and agents.**

| Model (date) | RL loss | Pipeline | Notable |
|---|---|---|---|
| [GLM-5](https://arxiv.org/abs/2602.15763) (Feb 2026) | GRPO, no KL, IcePop | SFT → reasoning, agentic, general RL → cross-stage OPD | async slime; TITO |
| [Step 3.5 Flash](https://arxiv.org/abs/2602.10604) (Feb 2026) | MIS-PO, actor-critic | specialists → self-distillation | MetaRM |
| [Nemotron 3 Super](https://arxiv.org/abs/2604.12374) (Mar 2026) | async GRPO, masked IS | RLVR → SWE-RL → RLHF → MTP healing | effort-mode data |
| [DeepSeek-V4](https://arxiv.org/abs/2606.19348) (Apr 2026) | GRPO per specialist | 10+ specialists → full-vocabulary OPD | actor is GRM; FP4 rollouts |
| [Kimi K3](https://arxiv.org/abs/2607.24653) (Jul 2026) | clipped PG, shared MXFP4 | 9 experts → multi-teacher OPD | budget rule; tournament GRM |
| [MiMo-V2.6](https://arxiv.org/abs/2610.11959) (Sep 2026) | async, 1,568 prompts × 16 | mixed RL → MOPD2 | frozen router; USD 2.6M RL |
| [Beam](https://arxiv.org/abs/2611.26358) (Nov 2026) | async GRPO-style | two-teacher OPD | 100M+ rollouts, ~5 versions stale |
| [MiniMax-M4](https://arxiv.org/abs/2612.11484) (Dec 2026) | — | 28 RL experts → MOPD | RL = 21% of pretraining compute |

For a 30-40B build the late-2026 consensus: a GRPO-family loss (or a critic for long agentic trajectories); weak or no KL; off-policy masking plus routing replay or a frozen router for MoE; a train-vs-rollout KL check; async rollouts with bounded staleness; validated, isolated environments with per-step hack classifiers; RL specialists merged by multi-teacher OPD (NVIDIA's Nemotron-Cascade, one domain at a time, a [NeurIPS 2026 best paper](https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/), is the sequential alternative); and RL as a first-class compute line (fit a ScaleRL-style curve on a small run).

## Common mistakes and misconceptions

- "RL teaches the model reasoning it never had" → RLVR mostly sharpens what the base model can already do (pass@1 up, pass@k at large k often not), for agents too.
- "A higher training reward means a better model" → It can mean reward hacking, often from broken environments, and it can generalize to misalignment. Validate tasks, track held-out accuracy, classify episodes.
- "Prompts the model always fails are the most valuable training data" → An all-zero group has zero advantage and no gradient. Filter to intermediate pass rates.
- "GRPO needs a KL penalty, like RLHF" → With a verifiable reward most recipes use $\beta = 0$ or very small; keep a KL when part of the reward is learned.
- "The PPO clip limits how much a token's probability can change in total" → It limits change per batch relative to $\pi_{\text{old}}$ and zeroes gradients of clipped tokens, hurting rare exploratory ones (hence Clip-Higher, CISPO).
- "My MoE run collapsed after ~100 steps, so I need a better loss than GRPO" → The usual cause is train-inference mismatch. Replay or freeze routing, match precision, mask extreme-ratio tokens, log train-vs-rollout KL.
- "Effort levels are a system-prompt trick" → Each level is trained with its own length penalty or budget.
- "In agentic RL, the whole trajectory is model output" → Tool results are observations; mask them.

## Lab

**L11 · GRPO on a Toy Task** (`labs/l11_grpo/`). You build the verifiable reward (digits that sum to a target, ending with EOS), group advantages with and without std scaling, the k3 KL estimator, the clipped loss with GRPO and Dr. GRPO aggregation, and the training loop. A tiny policy goes from about 7% to over 85% success on CPU in about a second. The tests check the four clipping cases, that k3 is unbiased, and the GRPO vs Dr. GRPO length bias. Stretch goals: DAPO, entropy logging, a format reward, reward hacking, RLOO.

```bash
uv run pytest tests/labs/test_l11_grpo.py
LAB_TARGET=exercise uv run pytest tests/labs/test_l11_grpo.py
```

## Read more

- [DeepSeekMath (Shao et al., 2024)](https://arxiv.org/abs/2402.03300) — introduces GRPO: the objective, the k3 KL, outcome vs process advantages.
- [DeepSeek-R1 (DeepSeek-AI, 2025)](https://arxiv.org/abs/2501.12948) — R1-Zero, the R1 pipeline, distillation, "unsuccessful attempts".
- [Understanding R1-Zero-Like Training: A Critical Perspective (Liu et al., 2025)](https://arxiv.org/abs/2503.20783) — Dr. GRPO; length and difficulty biases.
- [DAPO (Yu et al., 2025)](https://arxiv.org/abs/2503.14476) — Clip-Higher, dynamic sampling, token-level loss, overlong shaping.
- [Group Sequence Policy Optimization (Zheng et al., 2025)](https://arxiv.org/abs/2507.18071) — GSPO, sequence-level ratios and MoE stability.
- [MiniMax-M1 (MiniMax, 2025)](https://arxiv.org/abs/2506.13585) — CISPO and the FP32 LM-head fix for train-inference mismatch.
- [The Art of Scaling Reinforcement Learning Compute for LLMs (Khatri et al., 2025)](https://arxiv.org/abs/2510.13786) — controlled RL design ablations; sigmoidal scaling curves.
- [DeepSeek-V3.2 (DeepSeek-AI, 2025)](https://arxiv.org/abs/2512.02556) — agentic environment synthesis and off-policy fixes for MoE RL.
- [DeepSeek-V4 (DeepSeek-AI, 2026)](https://arxiv.org/abs/2606.19348) — specialist RL then full-vocabulary multi-teacher OPD, effort modes, the actor as GRM.
- [GLM-5 (2026)](https://arxiv.org/abs/2602.15763) — open account of async agentic RL: IcePop masking, TITO, staleness filtering.
- [SAO (Hou et al., July 2026)](https://arxiv.org/abs/2607.07508) — single-rollout PPO with a critic for agentic RL (GLM-5.2).
- [Zero train-inference mismatch (Thinking Machines, December 2026)](https://thinkingmachines.ai/news/zero-train-inference-mismatch/) — bitwise-matched trainer and sampler; the bugs it exposed.

## Key terms

- **RLVR** — RL with verifiable rewards: the reward is a program (answer checker, unit tests), not a learned model.
- **Entropy collapse** — token entropy falling toward zero during RL, ending exploration and capping reward.
- **Generative reward model (GRM)** — an LLM judge that reasons (often over a rubric) before its verdict, used as the RL reward.
- **Effort level** — a trained reasoning mode (e.g. low / high / max) with its own length budget, chosen at inference time.
- **On-policy distillation (OPD)** — the student samples and the teacher's per-token log-ratio is the reward; multi-teacher OPD merges RL specialists.
- **Train-inference mismatch** — rollout engine and trainer giving different token probabilities for the same weights.
- **Routing replay** — reusing the rollout engine's MoE expert choices in the training forward pass.
- **Value model (critic)** — a learned network that predicts expected reward, used as the baseline instead of a group of samples.
- **Token-in-token-out (TITO)** — passing the rollout engine's token IDs straight to the trainer instead of re-tokenizing text.
