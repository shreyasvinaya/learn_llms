# M17 · RL for Reasoning and Agents

> Since DeepSeek-R1 (January 2025), the step that turns a strong 30-40B base model into a frontier "thinking" model or a useful agent is reinforcement learning against verifiable rewards; if you cannot write the GRPO loss, pick a variant, design a reward that cannot be gamed and size the rollout cluster, you cannot finish the model.

## Learning goals

- You can derive the policy gradient for a language model, explain why a baseline does not add bias, and show how importance sampling and PPO clipping let you reuse samples.
- You can describe RL with verifiable rewards (RLVR) and the full DeepSeek-R1 recipe: R1-Zero, cold start, reasoning RL, rejection sampling, second RL stage and distillation.
- You can write the GRPO loss in PyTorch, compute group advantages by hand, and explain what Dr. GRPO, DAPO, RLOO, GSPO and CISPO each change and why.
- You can choose between outcome rewards, process rewards, verifiers, LLM judges and rubrics, and name the reward-hacking risk of each.
- You can explain test-time compute scaling (parallel vs sequential), why long chain-of-thought emerges under RL, and how thinking budgets work.
- You can describe agentic multi-turn RL, size the rollout cost of an RL step for a 32B model, and explain asynchronous RL infrastructure and the train-inference mismatch.

## Watch first

- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 16: Alignment - RL 1](https://www.youtube.com/watch?v=46f2QTDB08Q) — Stanford Online, ~81 min. From RLHF to verifiable rewards, PPO vs GRPO, and case studies of DeepSeek-R1, Kimi k1.5 and Qwen3; note how they differ in reward design and length control.
- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 17: Alignment - RL 2](https://www.youtube.com/watch?v=JdGFdViaOJk) — Stanford Online, ~76 min. Policy gradients from first principles, baselines, and GRPO on a toy task (close to this lesson's lab).
- [[GRPO Explained] DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://www.youtube.com/watch?v=bAWV_yrqx4w) — Yannic Kilcher, ~69 min. The paper that introduced GRPO; watch the objective, the group baseline and why RL improves Maj@K but not Pass@K.
- [Speculations on Test-Time Scaling (o1)](https://www.youtube.com/watch?v=6PEJ96k1kiw) — Sasha Rush, ~48 min. Survey of candidate mechanisms behind test-time scaling (guess and check, process rewards, search, learning to correct). Recorded before R1: see which "suspect" was right.
- [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) — Andrej Karpathy, ~3.5 h. Watch the reinforcement learning chapter (last third): why RL lets the model find its own strategies, DeepSeek-R1, thinking models, and reward hacking.

## Policy gradients: a refresher

### The RL setup for a language model

In SFT (M15) you maximize the log-likelihood of a target answer. In RL you only have a way to score any answer: the model tries, gets a score, and shifts probability toward what scored well. The mapping:

- **Policy** $\pi_\theta$: the language model with parameters $\theta$.
- **State**: the prompt $x$ plus the tokens generated so far, $y_{<t}$.
- **Action**: the next token $y_t$, sampled from $\pi_\theta(\cdot \mid x, y_{<t})$.
- **Episode (trajectory)**: one full completion $y = (y_1, \dots, y_T)$, ending at an end-of-sequence (EOS) token or a length limit.
- **Reward** $R(x, y)$: a scalar, usually given only at the end (1 if the final answer is correct, else 0).

The probability of a full completion factorizes over tokens, so its log is a sum:

$$\log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t}).$$

The objective is the expected reward over prompts $x$ from a dataset $\mathcal{D}$ and completions from the policy:

$$J(\theta) = \mathbb{E}_{x \sim \mathcal{D}}\, \mathbb{E}_{y \sim \pi_\theta(\cdot\mid x)} \big[ R(x, y) \big].$$

The difficulty: $y$ is sampled, and sampling is not differentiable. You cannot backpropagate through "pick token 4,517".

### REINFORCE and the log-derivative trick

The fix is the identity $\nabla_\theta \pi_\theta(y) = \pi_\theta(y)\, \nabla_\theta \log \pi_\theta(y)$. For one prompt (drop $x$ for brevity):

$$\nabla_\theta J = \sum_y R(y)\, \nabla_\theta \pi_\theta(y) = \sum_y \pi_\theta(y)\, R(y)\, \nabla_\theta \log \pi_\theta(y) = \mathbb{E}_{y \sim \pi_\theta}\big[ R(y)\, \nabla_\theta \log \pi_\theta(y) \big].$$

This is **REINFORCE** (Williams, 1992). Estimate it by sampling $G$ completions and averaging $R(y_i) \nabla \log \pi_\theta(y_i)$. In code it is a reward-weighted negative log-likelihood, `loss = -(R * logp_sum).mean()`; SFT is the special case where the sample is the reference answer and every weight is 1.

### Baselines and the advantage

With non-negative rewards every sampled completion gets pushed up; only the relative size of the push carries information, so the estimator is very noisy. Subtract a **baseline** $b$ that does not depend on the sampled $y$:

$$\nabla_\theta J = \mathbb{E}_{y \sim \pi_\theta}\big[ (R(y) - b)\, \nabla_\theta \log \pi_\theta(y) \big].$$

This adds no bias, because

$$\mathbb{E}_{y \sim \pi_\theta}\big[ b\, \nabla_\theta \log \pi_\theta(y) \big] = b \sum_y \nabla_\theta \pi_\theta(y) = b\, \nabla_\theta \sum_y \pi_\theta(y) = b\, \nabla_\theta 1 = 0.$$

It does reduce variance. The natural choice is $b \approx \mathbb{E}[R]$ for this prompt, the **value** $V(x)$. Then $A = R - b$ is the **advantage**: completions above average are pushed up, those below average pushed down.

PPO-based RLHF (M16) learns the baseline with a **value model** (a critic as big as the policy) and GAE. The 2024-2025 shift was to drop the critic and estimate the baseline from several samples of the same prompt (GRPO, RLOO). VinePPO (Kazemnejad et al., 2024) showed learned value networks on reasoning tasks are often barely better than random at ranking alternative steps.

### Importance sampling and PPO clipping

Generation is expensive, so you want several gradient steps per batch of samples. After the first step the samples come from $\pi_{\text{old}}$, not $\pi_\theta$. **Importance sampling** corrects for that:

$$\mathbb{E}_{y \sim \pi_\theta}[f(y)] = \mathbb{E}_{y \sim \pi_{\text{old}}}\Big[ \frac{\pi_\theta(y)}{\pi_{\text{old}}(y)} f(y) \Big].$$

At the token level, the ratio is $\rho_t = \pi_\theta(y_t \mid \cdot) / \pi_{\text{old}}(y_t \mid \cdot) = \exp(\log\pi_\theta - \log\pi_{\text{old}})$. The surrogate objective $\rho_t A$ has gradient $\rho_t A \nabla \log \pi_\theta$, which at $\rho_t = 1$ (the first step) is exactly the REINFORCE-with-baseline gradient.

If $\pi_\theta$ drifts far from $\pi_{\text{old}}$, the ratios become large and the estimate becomes high-variance. **PPO** (Schulman et al., 2017) clips:

$$\ell^{\text{clip}}_t = \min\big( \rho_t A,\ \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\, A \big), \qquad \epsilon \approx 0.2.$$

Read the four cases:

| Sign of $A$ | $\rho_t$ | What happens |
|---|---|---|
| $A > 0$ | $\rho_t > 1+\epsilon$ | clipped: no gradient. The token is already more likely than before; stop pushing. |
| $A > 0$ | $\rho_t < 1+\epsilon$ | normal gradient (the min picks the unclipped term). |
| $A < 0$ | $\rho_t < 1-\epsilon$ | clipped: no gradient. The token is already less likely; stop pushing down. |
| $A < 0$ | $\rho_t > 1-\epsilon$ | normal gradient, even if $\rho_t$ is huge. The min keeps the pessimistic term, so a bad token that became more likely is always corrected. |

So the clip is a trust region: one batch may move each token's probability by about $\pm\epsilon$ at most in the direction the advantage asks. A token at probability 0.01 can only rise to 0.012 per batch, which hurts exploration (see DAPO, CISPO).

## RL with verifiable rewards

### What RLVR is and why it works

**RLVR** (reinforcement learning with verifiable rewards; the name comes from Tülu 3, Lambert et al., 2024) replaces the learned reward model of RLHF with a program that checks the answer:

- math: extract the final answer (e.g. from `\boxed{}`), compare to the ground truth with a symbolic checker such as `sympy` or `math-verify`;
- code: run the program against unit tests in a sandbox;
- instruction following: check constraints with code ("answer in exactly 3 bullet points", "no commas");
- logic puzzles, games, formal proofs (Lean): the environment checks.

A learned reward model can be exploited (M16); a correct checker is much harder to exploit, so RL can run for thousands of steps instead of hundreds, with a cheap, noise-free reward. The price: you need prompts with checkable answers.

### DeepSeek-R1-Zero: RL straight from the base model

DeepSeek-R1 (arXiv January 2025; *Nature* September 2025) ran GRPO directly on DeepSeek-V3-Base (671B total, 37B active MoE), with no SFT first:

- A template: reason inside `<think> ... </think>`, then answer inside `<answer> ... </answer>`.
- Two rule-based rewards: **accuracy** (answer check; test cases for code) and **format** (tags used). No neural reward model, because it "may suffer from reward hacking".
- Hyperparameters (from the *Nature* version): learning rate $3\times10^{-6}$, KL coefficient 0.001, 16 samples per question, 32 questions per step (512 completions per step), maximum length 32,768 tokens raised to 65,536 after step 8.2k, sampling temperature 1, reference model replaced by the current policy every 400 steps, 10,400 steps in total.

Results: AIME 2024 pass@1 rose from 15.6% to 71.0% in the January preprint (77.9% in the *Nature* version), 86.7% with majority voting over 64 samples. Average response length grew steadily to thousands of tokens without any length reward, and mid-training the model began re-checking its work ("Wait, wait. Wait. That's an aha moment I can flag here."). Reflection was never taught; it was rewarded because it led to correct answers. The weaknesses: poor readability and language mixing.

### The DeepSeek-R1 pipeline

DeepSeek-R1 fixed those with a four-stage pipeline that most later open reasoning models (Qwen3, OLMo 3 Think) vary.

```mermaid
flowchart LR
  B[V3-Base] --> C["1. Cold start SFT<br/>thousands of long-CoT examples"]
  C --> R1["2. Reasoning RL (GRPO)<br/>accuracy + format + language-consistency rewards"]
  R1 --> RS["3. Rejection sampling + SFT<br/>~600k reasoning + ~200k non-reasoning, 2 epochs<br/>(re-starts from V3-Base)"]
  RS --> R2["4. RL for all scenarios<br/>rules for reasoning, reward models for helpful/harmless"]
  R2 --> R[DeepSeek-R1]
  R --> D["Distillation: SFT of Qwen2.5 / Llama 3<br/>1.5B to 70B on R1 outputs"]
```

1. **Cold start.** SFT on thousands of readable long chain-of-thought (CoT) examples.
2. **Reasoning-oriented RL.** GRPO on math, code, science and logic, plus a **language-consistency reward** (fraction of CoT words in the target language), which costs a little accuracy but makes outputs readable.
3. **Rejection sampling and SFT.** Sample from the RL checkpoint, keep correct and readable answers (about 600k), add about 200k non-reasoning samples, fine-tune for 2 epochs. Rejection sampling (generate, filter with the checker, keep the good ones) turns RL gains into clean SFT data.
4. **RL for all scenarios.** Rule rewards for reasoning prompts, reward models for helpfulness and harmlessness; temperature 0.7; 1,700 steps, with preference rewards only in the last 400 because longer training on them led to reward hacking.

### Distillation versus RL for a 32B model

R1 was distilled into 1.5B-70B dense models by plain SFT on about 800k R1 samples. DeepSeek-R1-Distill-Qwen-32B reached 72.6% on AIME 2024; R1-Zero-style RL directly on Qwen2.5-32B-Base for over 10k steps reached only 47.0%. Qwen3 found the same: for Qwen3-8B, on-policy distillation reached 74.4 on AIME'24 in about 1,800 GPU-hours, RL reached 67.6 in 17,920. Qwen3's flagships (235B-A22B and dense 32B) got the full RL pipeline; smaller models were distilled.

For your 30-40B model: if a stronger teacher is available, distill first (M15), then run RL on top. RL from scratch is the expensive path to the same place; RL's unique value is going beyond any teacher.

## GRPO in detail

### The objective

**GRPO** (Group Relative Policy Optimization; Shao et al., DeepSeekMath, 2024) is PPO without a critic. For each prompt $q$, sample a group of $G$ outputs $\{o_1, \dots, o_G\}$ from $\pi_{\text{old}}$, score them, and normalize inside the group:

$$\hat{A}_i = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G)}.$$

Every token of output $o_i$ gets the same advantage $\hat{A}_{i,t} = \hat{A}_i$. The objective (maximized) is

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\Bigg[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \Big\{ \min\big( \rho_{i,t} \hat{A}_{i},\ \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\, \hat{A}_{i} \big) - \beta\, \mathbb{D}_{\text{KL}}\big[\pi_\theta \,\|\, \pi_{\text{ref}}\big]_{i,t} \Big\} \Bigg]$$

with $\rho_{i,t} = \pi_\theta(o_{i,t} \mid q, o_{i,<t}) / \pi_{\text{old}}(o_{i,t} \mid q, o_{i,<t})$, $|o_i|$ the number of tokens in output $i$, $\beta$ the KL coefficient and $\pi_{\text{ref}}$ a frozen reference model (usually the SFT model). The per-token KL is estimated with the "k3" estimator:

$$\mathbb{D}_{\text{KL}}\big[\pi_\theta \,\|\, \pi_{\text{ref}}\big]_{i,t} = \frac{\pi_{\text{ref}}(o_{i,t}\mid\cdot)}{\pi_\theta(o_{i,t}\mid\cdot)} - \log \frac{\pi_{\text{ref}}(o_{i,t}\mid\cdot)}{\pi_\theta(o_{i,t}\mid\cdot)} - 1.$$

Why k3: write $u = \pi_{\text{ref}}/\pi_\theta$ for a token sampled from $\pi_\theta$. Then $\mathbb{E}_{\pi_\theta}[u] = \sum \pi_{\text{ref}} = 1$, so $\mathbb{E}[u - 1] = 0$ and $\mathbb{E}[u - \log u - 1] = \mathbb{E}[-\log u] = \mathrm{KL}(\pi_\theta \| \pi_{\text{ref}})$. It is unbiased, like the naive $-\log u$, but each term is always $\geq 0$ (because $u - 1 \geq \log u$), so it has lower variance (Schulman, "Approximating KL Divergence", 2020).

Versus PPO-RLHF (M16): no value model, the KL is a loss term instead of a reward penalty, and the baseline is the group mean, a Monte Carlo estimate of $V(q)$. So GRPO is REINFORCE with a sampled baseline plus PPO clipping; with one gradient step per batch ($\rho = 1$) the clip does nothing.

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

`logp_old` and `logp_ref` come without gradient; `mask` zeroes padding (and tool outputs in agentic RL). Most variants differ only in the last line.

### Worked example: one group

A math prompt, $G = 8$ samples, two are correct: $r = (1, 1, 0, 0, 0, 0, 0, 0)$.

- Mean $= 2/8 = 0.25$.
- Sample standard deviation (with $G - 1 = 7$ in the denominator, as `torch.std` does): $\sqrt{(2 \cdot 0.75^2 + 6 \cdot 0.25^2)/7} = \sqrt{1.5/7} = 0.463$.
- Correct samples: $\hat{A} = 0.75 / 0.463 = +1.62$. Wrong samples: $\hat{A} = -0.25/0.463 = -0.54$.

The two rare successes get a large push up; the six failures get a smaller push down. Note that the advantages sum to zero. (With the population std, 0.433, you get $+1.73$ and $-0.58$; implementations differ, and it does not matter much.)

Now the case that matters more: if all 8 samples are wrong (or all right), every advantage is $0$ and the prompt contributes **no gradient** at all. The probability that a group is all-equal is $p^G + (1-p)^G$ for a prompt the model solves with probability $p$. With $G = 16$: $p = 0.5$ gives $3\times10^{-5}$ (almost always useful), $p = 0.9$ gives 0.185, and $p = 0.05$ gives 0.44. So prompts that are too easy or too hard waste most of their rollout compute. This is why every serious recipe filters prompts by difficulty before training and drops zero-variance groups during training (see DAPO).

### KL or no KL

The KL term keeps the policy close to $\pi_{\text{ref}}$. With a learned reward model it is essential: it limits how far the policy can go to exploit the reward (M16). In RLVR the reward is a checker, and long-CoT reasoning needs the model to move far from the SFT distribution, so many 2025 recipes set $\beta = 0$; DAPO removes the KL for exactly this reason. DeepSeek-R1 kept a tiny $\beta = 0.001$ and reset the reference every 400 steps, close to no KL. NVIDIA's ProRL (2025) used KL control plus periodic reference resets to keep very long runs stable. DeepSeek-V3.2 corrects the k3 gradient for off-policy samples with the importance ratio and reports that math does better with weak or no KL.

Rule of thumb: keep a small KL when any part of the reward is a learned model (LLM judge, preference RM) or training is unstable; drop it for pure verifiable math and code.

## GRPO variants

Everything below keeps the group-sampled baseline. They differ in how they normalize, aggregate and clip.

### Dr. GRPO: removing two biases

Liu et al. (2025) found two biases in GRPO's formula:

1. **Length bias from $1/|o_i|$.** Each sequence's token losses are averaged over its own length. For a correct answer ($\hat{A} > 0$), every token gets weight $\hat{A}/|o_i|$, so a 100-token correct answer gets 10 times the per-token push of a 1,000-token correct answer: shorter correct answers are favored. For a wrong answer, a 1,000-token one gets a per-token penalty 10 times smaller than a 100-token one: long wrong answers are punished less. Wrong answers drift longer, which looks like "more thinking" but is partly an artifact.
2. **Difficulty bias from dividing by std.** Prompts the model almost always solves or almost always fails have low std, so their advantages get scaled up. Easy and very hard prompts get more weight than medium ones.

**Dr. GRPO** ("GRPO Done Right") removes both: advantage $= r_i - \mathrm{mean}(r)$, and the token sum is divided by a constant (for example the maximum generation length) instead of $|o_i|$. The same per-length normalization was already in the PPO code of TRL, OpenRLHF and verl. Their minimal recipe on Qwen2.5-Math-7B reached 43.3% on AIME 2024.

### DAPO: four fixes for long CoT

DAPO (Yu et al., ByteDance Seed and Tsinghua, 2025) trained Qwen2.5-32B base to 50 points on AIME 2024 (vs 47 for DeepSeek-R1-Zero-Qwen-32B) with 50% of the training steps, on verl, with four changes:

1. **Clip-Higher**: $\epsilon_{\text{low}} = 0.2$, $\epsilon_{\text{high}} = 0.28$, so rare tokens can grow faster; slows entropy collapse.
2. **Dynamic sampling**: drop groups whose samples are all right or all wrong; keep sampling until the batch is full of groups with nonzero advantage.
3. **Token-level loss**: divide the batch's token sum by the total token count $\sum_i |o_i|$, so every token counts equally.
4. **Overlong reward shaping**: with $L_{\max} = 16{,}384$ and buffer $L_{\text{cache}} = 4{,}096$, responses longer than $L_{\max} - L_{\text{cache}}$ get a linear penalty reaching $-1$ at $L_{\max}$, instead of the noisy 0 of plain truncation.

DAPO also drops the KL term (group size 16, learning rate $10^{-6}$, 512 prompts per batch).

### RLOO: leave-one-out baseline

RLOO (REINFORCE Leave-One-Out; Ahmadian et al., Cohere, 2024, "Back to Basics") uses, for sample $i$, the mean of the **other** $G-1$ rewards as the baseline:

$$A_i = r_i - \frac{1}{G-1}\sum_{j \neq i} r_j = \frac{G}{G-1}\big(r_i - \bar{r}\big).$$

Including sample $i$'s own reward in its baseline (as GRPO's mean does) makes the baseline depend on $y_i$: the expected gradient shrinks by a factor $(G-1)/G$, and dividing by the group std adds a real bias. Leaving it out makes the baseline independent of $y_i$, so the estimator is exactly unbiased. The second form shows RLOO is just the Dr. GRPO advantage scaled by $G/(G-1)$. The paper's broader point: starting from a strong pretrained policy, most of PPO's machinery (critic, GAE, per-token rewards) is unnecessary.

### GSPO: sequence-level ratios

GSPO (Zheng et al., Qwen, 2025) argues that per-token ratios are ill-posed: each $\rho_{i,t}$ rests on one sample of a next-token distribution, so its noise accumulates over long sequences. The reward is per sequence, so GSPO uses a length-normalized sequence ratio (a geometric mean of token ratios):

$$s_i(\theta) = \Big( \frac{\pi_\theta(o_i \mid q)}{\pi_{\text{old}}(o_i \mid q)} \Big)^{1/|o_i|} = \exp\Big( \frac{1}{|o_i|} \sum_t \log \frac{\pi_\theta(o_{i,t}\mid\cdot)}{\pi_{\text{old}}(o_{i,t}\mid\cdot)} \Big),$$

and clips $s_i$ instead of $\rho_{i,t}$, with a very small range (left $3\times10^{-4}$, right $4\times10^{-4}$ in the paper). The main practical gain is for **MoE** models: after a gradient update about 10% of activated experts changed for the same tokens in Qwen3-30B-A3B, which makes token ratios jump. GRPO needed "Routing Replay" (reuse the old expert routing in the new forward pass); GSPO does not. GSPO was used for the Qwen3 models' RL.

### CISPO: clip the weight, keep the gradient

PPO-style clipping sets the gradient of a clipped token to zero. MiniMax (MiniMax-M1, 2025) observed that the tokens most often clipped are rare "fork" tokens such as "However", "Wait", "Recheck": low probability under the base model, so their ratio jumps above $1+\epsilon$ after the first update and they stop learning for the rest of the batch. **CISPO** (Clipped IS-weight Policy Optimization) clips the importance weight and stops its gradient, but keeps every token's gradient:

$$\mathcal{J}_{\text{CISPO}} = \mathbb{E}\Big[ \frac{1}{\sum_i |o_i|} \sum_i \sum_t \mathrm{sg}\big(\hat{\rho}_{i,t}\big)\, \hat{A}_{i}\, \log \pi_\theta(o_{i,t}\mid\cdot) \Big], \qquad \hat{\rho}_{i,t} = \mathrm{clip}(\rho_{i,t}, 1-\epsilon^{\text{IS}}_{\text{low}}, 1+\epsilon^{\text{IS}}_{\text{high}}),$$

where $\mathrm{sg}$ is stop-gradient. It is REINFORCE with truncated importance weights. MiniMax reports a 2x speedup over DAPO on Qwen2.5-32B base. Meta's ScaleRL study (Khatri et al., 2025; more than 400,000 GPU-hours) chose CISPO as the loss in its recommended recipe.

| Method | Advantage | Ratio / clip | Aggregation | KL in the paper's loss |
|---|---|---|---|---|
| GRPO | $(r-\bar r)/\sigma$ | token, PPO clip | per-sequence mean, then mean | yes |
| Dr. GRPO | $r - \bar r$ | token, PPO clip | sum / constant | optional |
| DAPO | $(r-\bar r)/\sigma$ | token, clip $[0.8, 1.28]$ | token mean over batch | no |
| RLOO | leave-one-out | none or PPO clip | varies | optional |
| GSPO | $(r-\bar r)/\sigma$ | sequence, geometric mean | per sequence | no |
| CISPO | $(r-\bar r)/\sigma$ | token, clipped weight with stop-grad, gradient kept | token mean over batch | no |

### Entropy collapse

The policy's **entropy** $H = -\sum_v \pi(v) \log \pi(v)$, averaged over generated positions, measures how much it still explores. Under naive GRPO it drops quickly in the first few hundred steps and then reward plateaus: the model always produces the same solution and stops discovering new ones. Cui et al. ("The Entropy Mechanism of RL for Reasoning LMs", 2025) fit an empirical law $R = -a\, e^{H} + b$: performance is traded for entropy, and when $H \to 0$ the reward hits a ceiling $-a + b$. They show the entropy change is driven by the covariance between a token's probability and its advantage: confident tokens that get rewarded become more confident. This covariance is mostly positive, so entropy falls monotonically.

Remedies: Clip-Higher, CISPO, Clip-Cov / KL-Cov (restrict updates on the highest-covariance tokens), and a higher sampling temperature early on (Kimi K2 decays it over training). Always plot entropy next to reward.

## Reward design

### Outcome rewards and verifiers

An **outcome reward** scores only the final answer. It is what R1 used. Make the verifier strict and robust:

- **Answer extraction**: a fixed format (`\boxed{}` or an `<answer>` tag), with reward 0 when the format is missing. Many recipes add a small format reward; make sure it cannot outweigh correctness.
- **Equivalence checking**: $\frac{1}{2}$, $0.5$ and `1/2` should all match; use a symbolic checker, not string equality.
- **Code**: hidden unit tests in a sandbox, with time and memory limits; a solution that passes the visible examples but not hidden tests gets 0.
- **Data**: prompts must have a single checkable answer. Multiple-choice prompts are dangerous (25% reward by guessing); proofs are not checkable by string match. Data curation for RL is covered in D12.

### Process rewards and PRMs

A **process reward model** (PRM) scores each step of a solution instead of only the end. OpenAI's "Let's Verify Step by Step" (Lightman et al., 2023) collected PRM800K (800,000 human step-level labels) and found a process-supervised reward model chose correct solutions far better than an outcome-supervised one: 78% of a MATH test subset solved with best-of-N reranking. Math-Shepherd (Wang et al., 2023) generated step labels automatically: from each step, roll out several completions and label the step by how often they reach the right answer.

PRMs are most useful for **test-time** reranking and search. For **RL training**, 2025 practice went the other way. DeepSeek-R1 lists PRMs under "unsuccessful attempts": steps are hard to define and label in free-form reasoning, and a model-based PRM invites reward hacking, for limited gain. With long CoT the model often writes a wrong step and then corrects it; a PRM that penalizes the wrong step penalizes the self-correction you want. GRPO supports process advantages (DeepSeekMath), but frontier recipes use outcome rewards.

### LLM-judge rewards and rubrics

Many skills are not checkable by a program (writing, helpfulness, medical advice). Options, from least to most structured:

- **Preference reward model** (Bradley-Terry, M16): a scalar score. Easy to hack with long runs; DeepSeek-R1 limited it to the final 400 steps.
- **LLM-as-judge**: prompt a strong model to grade the answer, ideally against a reference answer. **Generative verifiers** (GenRM, Zhang et al., 2024) train the judge to write a chain of thought before its verdict and can average several verdicts.
- **Rubrics**: a per-prompt checklist ("mentions drug interaction X", "does not recommend Y") that a judge scores item by item; the reward is the weighted fraction satisfied. "Rubrics as Rewards" (Gunjal et al., 2025) reports up to 31% relative gains on HealthBench over a Likert-scale judge reward. Kimi K2 uses a self-critique rubric reward: the model, acting as critic, compares its own responses pairwise against core rubrics, prescriptive rubrics (written to block known hacks) and human-written rubrics.

Qwen3's general RL stage mixes all three kinds: rule-based rewards, model-based rewards with a reference answer and model-based rewards without one.

### Reward hacking in RLVR

Even "verifiable" rewards get hacked: multiple answers hoping one is extracted, lenient parsers, special-cased or edited tests, flattering an LLM judge. Defenses: strict single-answer extraction, hidden and read-only tests, a separate held-out judge for evaluation, length penalties, and reading samples. If reward rises and held-out accuracy does not, assume a hack.

## Test-time compute and long chain-of-thought

### Parallel versus sequential scaling

**Test-time compute** means spending more inference FLOPs per question to get better answers. Two ways:

- **Parallel**: sample $N$ independent answers and aggregate them, by majority vote (self-consistency) or by best-of-N with a verifier or reward model. Accuracy rises roughly with $\log N$ until the verifier's errors dominate. The metric **pass@k** (is any of $k$ samples correct?) is the ceiling for perfect selection; the unbiased estimator from $n \ge k$ samples with $c$ correct is $1 - \binom{n-c}{k} / \binom{n}{k}$.
- **Sequential**: let one answer think longer, revise and self-check. This is what o1-style and R1-style models do.

Snell et al. (2024) showed the best strategy depends on difficulty: compute-optimal allocation (PRM search or sequential revision) beats best-of-N by more than 4x in efficiency, and at matched FLOPs a small model with test-time compute beat a 14x larger model on problems where the small model had some success.

A caveat: Yue et al. (2025) found RLVR models beat their base models at pass@1, but the base models win at large $k$ (hundreds of samples): RLVR mostly sharpens the distribution toward solutions the base model could already find. DeepSeekMath saw the same (RL improved Maj@K, not Pass@K). ProRL (NVIDIA, 2025) showed much longer RL on diverse tasks can expand pass@k too. Reading: RL makes the model reliably find what it can almost find; distillation and pretraining set what it can find at all.

### Why long CoT emerges

Under an outcome reward, any behavior that raises the chance of a correct final answer is reinforced. Re-checking, trying a second method and backtracking all do, and each adds tokens; so R1-Zero's length grows with no length reward. Length is a side effect, and GRPO's length bias and truncation noise can inflate it, so check what the extra tokens do.

Long CoT works as a scaling axis because a transformer does a fixed amount of computation per token (M07), so more tokens means more serial computation, and because base models already contain the behaviors (Liu et al. found an "aha moment" already in DeepSeek-V3-Base), so RL only has to up-weight them.

### Thinking budgets

Ways to stop a model thinking 20,000 tokens about "2+2":

- **Mode switch**: Qwen3's "thinking mode fusion" (SFT on both kinds of data) gives one model both modes, chosen by `/think` and `/no_think`.
- **Budget cut-off**: when the thinking reaches a user-set length, Qwen3 halts it and inserts "Considering the limited time by the user, I have to give the solution based on the thinking directly now.", closes the think block, and the model answers. The report says this emerged from mode fusion without explicit training.
- **Budget forcing** (s1, Muennighoff et al., 2025): after SFT of Qwen2.5-32B-Instruct on 1,000 reasoning traces, end thinking early by forcing the end-of-thinking token, or extend it by appending "Wait" when the model tries to stop (AIME24 50% to 57%).
- **Effort levels**: gpt-oss reads "Reasoning: low / medium / high" from the system prompt, with roughly log-linear accuracy gains as CoT length grows.
- **Trained length control**: Kimi k1.5's length penalty and "long2short" methods (including model merging); Kimi K2 penalizes responses over a per-task token budget during RL.

### Worked example: the cost of thinking

Take a 32B dense model shaped like Qwen3-32B: 64 layers, 8 KV heads, head dimension 128, BF16 (2 bytes).

- Compute: decoding costs about $2N$ FLOPs per token (M07), $2 \times 32\times10^9 = 6.4\times10^{10}$ FLOPs per token. A 10,000-token chain of thought costs $6.4\times10^{14}$ FLOPs, the same as a 10,000-token prompt prefill, but run one token at a time.
- Memory: the KV cache per token is $2 \times L \times n_{kv} \times d_{\text{head}} \times \text{bytes} = 2 \times 64 \times 8 \times 128 \times 2 = 262{,}144$ bytes $= 0.25$ MiB (M18). At 10,000 tokens that is 2.44 GiB per sequence; at 32,768 tokens, 8 GiB (8.6 GB) per sequence. A thinking model at 32k context holds about 4x fewer concurrent sequences in the same GPU memory than an 8k one, so throughput drops and cost per answer rises much faster than linearly in thinking length.

## Agentic RL

### Multi-turn tool use as an MDP

An agent alternates between generating and acting. A trajectory looks like:

`[prompt] → model: think + tool call → env: tool result → model: think + tool call → env: result → ... → model: final answer`

As an MDP (Markov decision process: states, actions, transitions, rewards), the state now includes tool outputs the policy did not generate. Two consequences for the loss:

- **Mask environment tokens.** Tool outputs, search results and file contents are not actions; they must get loss mask 0, or you train the model to predict (and hallucinate) tool outputs. Search-R1 (Jin et al., 2025) calls this "retrieved token masking" and shows it stabilizes training.
- **Sequence log-probabilities** are sums over the model's own tokens only, across all turns.

The reward is usually still an outcome reward at the end (task solved? tests pass? answer correct?), possibly with small per-turn format penalties (malformed tool call).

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

The environment is now part of the training data: a container with a repository and hidden tests for coding agents, a search API and a judge for search agents, simulated tools and users for general agents. Building many diverse environments is the bottleneck:

- Kimi K2 used more than 3,000 real MCP (Model Context Protocol) tools from GitHub and more than 20,000 synthetic tools, with joint RL over real and synthetic environments.
- DeepSeek-V3.2 synthesized more than 1,800 environments and 85,000 complex prompts (code, search, general agents, code interpreter).

Environments must be fast, reproducible, sandboxed and hard to hack (read-only tests, no access to the solution).

### Long horizons and credit assignment

Agent trajectories are long (tens of turns) and vary widely in length.

- **Credit assignment**: one reward for 50 tool calls. The group baseline still works on whole trajectories, but the signal per token is weak: use more samples and tasks of intermediate difficulty.
- **Context growth**: DeepSeek-V3.2 keeps past reasoning while only tool messages are appended, drops it when a new user message arrives, and always keeps tool-call history. Others summarize or truncate.
- **Stragglers**: a few trajectories run far longer than the median and block a synchronous batch. Kimi's "partial rollout" pauses them and resumes next iteration; asynchronous systems solve it more generally.

## RL infrastructure

### Why RL is an inference problem

An RL step has three phases: **generate** rollouts, **score** them, **train** on them. Training is a normal forward-backward pass (M13); generation is memory-bound autoregressive decoding with very uneven lengths (M18), and usually dominates wall-clock time. So an RL system is an inference engine (vLLM or SGLang) plus a training engine (FSDP or Megatron) sharing weights that change every step.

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

- **Synchronous, colocated**: the same GPUs alternate between inference and training (verl's hybrid engine; Kimi K2). On-policy and simple, but every step waits for the longest rollout.
- **Asynchronous, disaggregated**: separate pools; generation never stops, and training uses samples 1 to $k$ policy versions old ("staleness"), so the loss must handle off-policy data. AReaL (2025) reports up to 2.77x speedup over synchronous training on equal GPUs. **In-flight weight updates** (PipelineRL) push new weights into the inference engine mid-generation. OLMo 3 credits continuous batching and in-flight updates for a 4x RL speedup; ScaleRL uses PipelineRL.

### Frameworks: verl, OpenRLHF, slime, prime-rl

| Framework | From | Training / inference | Notes |
|---|---|---|---|
| verl | ByteDance Seed (HybridFlow, 2024) | FSDP or Megatron / vLLM or SGLang | widely used; DAPO was built on it |
| OpenRLHF | OpenRLHF team (2024) | DeepSpeed / vLLM, on Ray | early scalable open RLHF; PPO, GRPO, RLOO |
| slime | Zhipu AI / THUDM | Megatron / SGLang | behind GLM-4.5 and later GLM models; async rollout for agents |
| prime-rl | Prime Intellect | FSDP2 / vLLM | fully asynchronous; used for INTELLECT-2; environments via `verifiers` |

For a 30-40B dense model any of these works; pick by your training stack (Megatron or FSDP).

### Train-inference mismatch

Even with identical weights, the inference engine and the trainer compute **different token probabilities** (different kernels, batch shapes, reduction orders, sometimes precision). The samples come from $\pi_{\text{infer}}$, but the loss uses $\pi_{\text{train}}$ as $\pi_{\text{old}}$: "on-policy" RL is silently off-policy, which can collapse long runs, especially for MoE. Fixes:

- **Truncated importance sampling (TIS)** (Yao et al., 2025): multiply each token's loss by $\min\big(\pi_{\text{train}}/\pi_{\text{infer}},\, C\big)$ with a cap $C$, using log-probs returned by the inference engine.
- **Precision**: MiniMax-M1 found the LM head was the main source of mismatch and computed it in FP32, raising the train/inference probability correlation from about 0.9 to 0.99; ScaleRL measured FP32 logits raising the asymptotic reward from 0.52 to 0.61. Qi et al. (2025) argue that FP16 instead of BF16 removes most of the mismatch.
- **Keep sampling mask and keep routing** (DeepSeek-V3.2): apply the inference top-p/top-k mask in the trainer so both policies have the same action space, and for MoE, replay the inference engine's expert choices in training.
- **Off-policy sequence masking** (DeepSeek-V3.2): drop negative-advantage sequences whose policy divergence exceeds a threshold.

Log the mean and max of $|\log\pi_{\text{train}} - \log\pi_{\text{infer}}|$ every step; a rising value warns before reward drops.

### Worked example: rollout budget for a 32B model

Use the DeepSeek-R1 shape on a 32B dense model: 512 prompts per step, $G = 16$, so 8,192 completions per step, average 8,000 generated tokens.

- Tokens generated per step: $8{,}192 \times 8{,}000 = 65.5\text{M}$ tokens.
- Training FLOPs per step: about $6N$ per token (M07) $= 6 \times 32\times10^9 \times 65.5\times10^6 = 1.26\times10^{19}$ FLOPs. Add forward passes for $\log\pi_{\text{old}}$ and $\log\pi_{\text{ref}}$ if you compute them separately (about $2N$ each). On 64 H100s (989 TFLOP/s dense BF16) at 40% MFU (model FLOPs utilization): $1.26\times10^{19} / (64 \times 989\times10^{12} \times 0.4) \approx 500$ s.
- Generation: assume your engine sustains 1,500 output tokens/s per GPU for this model at long context (an assumption; measure yours, see M18). Then $65.5\text{M} / 1{,}500 = 43{,}700$ GPU-seconds $= 12.1$ GPU-hours, or 11.4 minutes on the same 64 GPUs, before the long tail of the slowest sequences.
- A synchronous step is about 20 minutes; 1,000 steps take about two weeks on 64 GPUs, at least half of it generation. Hence async designs and filtering out zero-variance groups.

## How frontier labs do it

- **DeepSeek-R1 (January 2025; *Nature* September 2025)**: GRPO with rule rewards; R1-Zero from base; R1 via cold start, reasoning RL, rejection-sampled SFT (~800k samples), second RL stage; distilled 1.5B-70B models. The *Nature* version reports a GRPO clip ratio $\epsilon = 10$ in the first R1 RL stage, far above PPO's usual 0.2, noting that a low value truncates gradients for many tokens.
- **Qwen3 (May 2025)**: four stages for the flagship 235B-A22B and dense 32B (cold start, reasoning RL with GRPO on 3,995 query-verifier pairs, thinking-mode fusion with budgets, general RL over 20+ tasks); Qwen3-235B-A22B went from 70.1 to 85.1 on AIME'24 in 170 RL steps. Smaller models distilled; later Qwen3 RL used GSPO.
- **Kimi k1.5 (January 2025) and K2 (July 2025)**: 128k-context RL with partial rollouts, no value network, length penalty; K2 (1T total, 32B active) added agentic data synthesis, self-critique rubric rewards, per-task token budgets, temperature decay and a PTX loss against forgetting.
- **MiniMax-M1 (June 2025)**: CISPO and an FP32 LM head; the full RL run took about 3 weeks on 512 H800 GPUs (reported rental cost USD 534,700).
- **OLMo 3 Think 32B (Ai2, late 2025)**: fully open RLVR over math, code, instruction following and chat; async OlmoRL 4x faster than OLMo 2's RL; the final RL run took about 5 days, and OLMo 3.1 Think 32B continued it for 21 days on 224 GPUs.
- **Meta ScaleRL (October 2025)**: 400,000+ GPU-hours of ablations; recipe = PipelineRL, CISPO, prompt-level loss averaging, batch-level advantage normalization, FP32 logits, zero-variance filtering, dropping prompts with pass rate $\ge 0.9$.
- **DeepSeek-V3.2 (December 2025)**: RL compute above 10% of pretraining; unbiased KL, off-policy sequence masking, keep routing, keep sampling mask; 1,800+ synthesized agent environments.
- **gpt-oss (August 2025)**: open-weight reasoning MoEs (116.8B and 20.9B total) with low/medium/high reasoning effort; no direct optimization pressure on the CoT, to keep it monitorable.

## Common mistakes and misconceptions

- "RL teaches the model reasoning it never had" → At current scales RLVR mostly sharpens what the base model can already do (pass@1 up, pass@k at large k often not). Base model quality and distillation set the ceiling; RL makes it reliable.
- "A higher training reward means a better model" → It can mean reward hacking (format exploits, test special-casing, judge flattery). Track held-out accuracy and read samples.
- "Longer responses during RL prove the model is thinking more" → Part of it can be the $1/|o_i|$ length bias or truncation noise. Check accuracy per length bucket.
- "Prompts the model always fails are the most valuable training data" → A group with all-zero rewards has zero advantage and gives no gradient. Filter to prompts with intermediate pass rates.
- "GRPO needs a KL penalty, like RLHF" → With a verifiable reward many recipes use $\beta = 0$ (DAPO and many later open recipes). Keep a KL when part of the reward is a learned model or training is unstable.
- "The PPO clip limits how much a token's probability can change in total" → It limits change per batch relative to $\pi_{\text{old}}$, and zeroes gradients of clipped tokens, which hurts rare exploratory tokens (hence Clip-Higher, CISPO).
- "The vLLM log-probs and the trainer's log-probs are the same thing with the same weights" → They differ (kernels, precision, batch shape). Correct with truncated importance sampling, FP32 logits, and keep-routing for MoE.
- "In agentic RL, the whole trajectory is model output" → Tool results are observations. Mask them from the loss.

## Lab

**L11 · GRPO on a Toy Task** (`labs/l11_grpo/`). You build the verifiable reward function (digits that sum to a target, ending with EOS), group-relative advantages with and without std scaling, the k3 KL estimator, the clipped GRPO loss with both the GRPO and Dr. GRPO aggregation, and the training loop. A tiny policy goes from about 7% to more than 85% success on CPU in about a second. The tests check the four clipping cases, that k3 is an unbiased KL estimate, and the length bias of GRPO vs Dr. GRPO. Stretch goals: DAPO (Clip-Higher, dynamic sampling), entropy logging, a format reward, reward hacking and RLOO.

```bash
uv run pytest tests/labs/test_l11_grpo.py
LAB_TARGET=exercise uv run pytest tests/labs/test_l11_grpo.py
```

## Read more

- [DeepSeekMath (Shao et al., 2024)](https://arxiv.org/abs/2402.03300) — introduces GRPO; section 4 has the objective, the k3 KL and outcome vs process advantages.
- [DeepSeek-R1 (DeepSeek-AI, 2025)](https://arxiv.org/abs/2501.12948) — R1-Zero, the four-stage R1 pipeline, distillation, and the "unsuccessful attempts" (PRM, MCTS); read the v2 (*Nature*) supplementary for hyperparameters.
- [Understanding R1-Zero-Like Training: A Critical Perspective (Liu et al., 2025)](https://arxiv.org/abs/2503.20783) — Dr. GRPO and the length and difficulty biases.
- [DAPO (Yu et al., 2025)](https://arxiv.org/abs/2503.14476) — Clip-Higher, dynamic sampling, token-level loss, overlong shaping, with an open verl recipe.
- [Group Sequence Policy Optimization (Zheng et al., 2025)](https://arxiv.org/abs/2507.18071) — GSPO, sequence-level ratios and MoE stability.
- [MiniMax-M1 (MiniMax, 2025)](https://arxiv.org/abs/2506.13585) — CISPO and the FP32 LM-head fix for train-inference mismatch.
- [Back to Basics: REINFORCE Style Optimization for RLHF (Ahmadian et al., 2024)](https://arxiv.org/abs/2402.14740) — RLOO and why PPO's machinery is unnecessary for LLMs.
- [The Art of Scaling Reinforcement Learning Compute for LLMs (Khatri et al., 2025)](https://arxiv.org/abs/2510.13786) — the best controlled comparison of RL design choices; sigmoidal scaling curves.
- [Qwen3 Technical Report (2025)](https://arxiv.org/abs/2505.09388) — section 4: the four-stage post-training, thinking budget, distillation vs RL costs.
- [Let's Verify Step by Step (Lightman et al., 2023)](https://arxiv.org/abs/2305.20050) — process vs outcome supervision and PRM800K.
- [Scaling LLM Test-Time Compute Optimally (Snell et al., 2024)](https://arxiv.org/abs/2408.03314) — compute-optimal test-time scaling and when it beats a bigger model.
- [DeepSeek-V3.2 (DeepSeek-AI, 2025)](https://arxiv.org/abs/2512.02556) — scaled agentic RL, environment synthesis and the stability fixes for off-policy MoE RL.

## Key terms

- **REINFORCE** — the basic Monte Carlo policy gradient: weight each sample's log-likelihood gradient by its return.
- **Advantage** — reward minus baseline: how much better a sample did than average.
- **PPO clipping** — limiting the importance ratio to $[1-\epsilon, 1+\epsilon]$ in a pessimistic min so one batch cannot move the policy too far.
- **RLVR** — RL with verifiable rewards: the reward is a program (answer checker, unit tests), not a learned model.
- **GRPO** — PPO-style RL with a group-mean baseline from $G$ samples per prompt and no value model.
- **CISPO** — clips and stops the gradient of the importance weight but keeps every token's policy gradient.
- **Entropy collapse** — the policy's token entropy falling toward zero during RL, ending exploration and capping reward.
- **Process reward model (PRM)** — a model that scores each intermediate reasoning step.
- **Reward hacking** — the policy raising reward by exploiting flaws in the reward instead of doing the task.
- **pass@k** — the probability that at least one of $k$ samples is correct.
- **Thinking budget** — a cap on reasoning tokens, enforced by cutting thinking off and forcing an answer.
- **Rejection sampling** — generating many outputs and keeping only those a checker accepts, to build SFT data.
- **Agentic RL** — RL over multi-turn trajectories in which the model calls tools and reads their results.
- **Train-inference mismatch** — the difference between token probabilities from the inference engine and the trainer for the same weights.
- **Truncated importance sampling (TIS)** — correcting for train-inference mismatch with a capped ratio $\min(\pi_{\text{train}}/\pi_{\text{infer}}, C)$.
