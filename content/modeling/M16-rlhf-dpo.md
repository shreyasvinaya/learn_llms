# M16 · Preference Optimization: RLHF and DPO

> SFT teaches a 32B model to imitate demonstrations; preference optimization teaches it which of its own answers are better, which is where frontier chat models get their helpfulness, safety and style (offline DPO for small teams, generative reward models inside RL at the 2026 frontier), and it is also where reward hacking first bites.

## Learning goals

- You can explain what preference tuning adds after SFT, and why comparisons are easier to collect than demonstrations.
- You can derive the Bradley-Terry reward-model loss and train a scalar reward model on top of an LLM.
- You can describe RLHF with PPO: the policy, reference, reward and value models, the per-token KL penalty, GAE advantages and the clipped objective, and estimate its memory cost for a 32B model.
- You can derive DPO from the KL-regularized objective, compute its loss and implicit rewards by hand, and explain what $\beta$ does.
- You can compare IPO, KTO, ORPO and SimPO with DPO and pick one for a given data situation.
- You can explain why on-policy and iterative preference data beat static offline data.
- You can explain RLAIF, Constitutional AI and the 2026 move to generative reward models inside RL.
- You can recognize reward over-optimization and reward hacking, and say why safety evals must be re-run after every post-training stage.

## Watch first

- **Core:** [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 15: Alignment - SFT/RLHF](https://www.youtube.com/watch?v=Dfu7vC9jo4w) — Tatsunori Hashimoto, Stanford Online, ~75 min. Watch the second half: preference data collection and its biases, PPO vs DPO, and over-optimization.
- [Direct Preference Optimization (DPO) explained: Bradley-Terry model, log probabilities, math](https://www.youtube.com/watch?v=hvGa5Mba4c8) — Umar Jamil, ~49 min. The full DPO derivation, then sequence log-probabilities from logits; it matches lab L10.
- [Reinforcement Learning from Human Feedback explained with math derivations and the PyTorch code.](https://www.youtube.com/watch?v=qGyFrqc34yc) — Umar Jamil, ~2 h 15 min. Reward model, policy gradient, advantages, GAE and PPO for LLMs, with code. Watch the reward-model and PPO parts; policy-gradient basics return in M17.
- [Stanford CS25: V4 I Aligning Open Language Models](https://www.youtube.com/watch?v=AdLgPmcrXwQ) — Nathan Lambert (AI2), Stanford Online, ~76 min. Open alignment history (Alpaca → DPO → Tülu) and what actually worked.
- [Proximal Policy Optimization (PPO) for LLMs Explained Intuitively](https://www.youtube.com/watch?v=8jtAzxUwDj0) — Julia Turc, ~22 min. Visual intuition for the clipped ratio and the value baseline.

## Why preference tuning

### What SFT cannot teach

SFT (M15) maximizes the likelihood of demonstrations. Three things limit it:

1. **It has no negative signal.** SFT says "write this", never "do not write that". A model that hallucinates a citation, or answers a dangerous request, gets no gradient against that behavior unless a demonstration happens to show the alternative.
2. **Demonstrations cap quality at the writer.** A labeler who cannot write a great proof can still tell which of two proofs is correct. **Comparisons are easier than demonstrations**, so preference data can push the model above its demonstrators.
3. **SFT is off-policy.** It trains on someone else's text. The failure modes of *your* model (its verbosity, its particular hallucinations) appear only in its own samples, and only a method that scores those samples can fix them.

Preference optimization trains on comparisons of model outputs: for prompt $x$, a chosen response $y_w$ ("winner") and a rejected response $y_l$ ("loser"). The data format, collection and labeling guidelines are covered in D11.

### Helpful, harmless, and style

Anthropic's alignment work (Askell et al. 2021; the HH paper, Bai et al. 2022) framed the goals as **helpful** (do what the user wants, well), **honest** and **harmless** (refuse dangerous requests, avoid toxic output). These goals conflict: the most "harmless" model refuses everything. Llama 2 trained separate helpfulness and safety reward models for this reason.

Preference tuning also shapes **style**: length, formatting, tone, Markdown use, hedging. Style is easy for raters and judges to notice, so it is the first thing preference tuning learns and the first thing it over-learns (see reward hacking below). On Chatbot Arena, much of what separates models of similar capability is style, which is why Arena added style control.

## Reward modeling

### The Bradley-Terry model

We want a scalar score $r(x, y)$ such that better responses get higher scores. The **Bradley-Terry** model (1952) says the probability that a rater prefers $y_w$ over $y_l$ depends only on the score difference:

$$P(y_w \succ y_l \mid x) = \frac{\exp r(x, y_w)}{\exp r(x, y_w) + \exp r(x, y_l)} = \sigma\big(r(x, y_w) - r(x, y_l)\big),$$

where $\sigma(z) = 1/(1 + e^{-z})$ is the sigmoid. Only differences matter: adding a constant to all rewards for a prompt changes nothing. A difference of 1 means a 73.1% preference; a difference of 0 means a coin flip.

Fitting by maximum likelihood on a dataset $\mathcal{D}$ of comparisons gives the reward-model loss:

$$\mathcal{L}_{RM}(\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\Big[\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)\Big].$$

This is binary cross-entropy where the "logit" is the reward difference. Its gradient pushes $r_\phi(x, y_w)$ up and $r_\phi(x, y_l)$ down with weight $\sigma(r_l - r_w)$: pairs the model already orders correctly by a wide margin contribute almost nothing.

Variants:

- **Margin loss** (Llama 2): $-\log \sigma(r_w - r_l - m(\text{rating}))$, where $m$ is larger when raters said "significantly better". Llama 2 found it helps on clearly separable pairs; Llama 3 removed it "as we observe diminishing improvements after data scaling".
- **Rankings of $K$ responses** (InstructGPT): raters ranked $K = 4$ to $9$ responses, giving $\binom{K}{2}$ pairs per prompt. Shuffling those correlated pairs into one dataset made the RM overfit after one pass, so InstructGPT put all pairs from one prompt in one batch element. Llama 3 similarly ranks edited > chosen > rejected when annotators edit a response.

### Reward model architecture and training

A reward model is usually the SFT model with the LM head ($d \to V$) replaced by a linear **value head** ($d \to 1$). Feed the prompt and response, take the hidden state at the last token, and project it to a scalar. Training is typically one epoch (InstructGPT found more epochs overfit), with a learning rate similar to SFT.

Size matters. InstructGPT used a 6B RM for a 175B policy because 175B RM training "could be unstable"; Gemma 2's RM is "an order of magnitude larger than the policy". A reward model that is weaker than the policy is easier to exploit.

Reward models are evaluated by **accuracy** on held-out preference pairs (fraction where $r_w > r_l$) and on benchmarks such as RewardBench (2024) and RewardBench 2 (2025). Humans do not agree perfectly either: InstructGPT's training labelers agreed with each other 72.6% of the time. RM accuracy around 70% on human data is therefore not a failure; label noise sets the ceiling.

Other reward signals: **LLM-as-judge** (prompt a strong model to compare or grade, often with a rubric), **generative reward models (GRMs)** that write reasoning or a rubric before the verdict, and **verifiable rewards** (unit tests, exact-match answers, M17). Scalar Bradley-Terry RMs are still trained, but the 2026 frontier trend is GRMs (see "Preference learning inside RL" below).

### Code: reward model loss

```python
import torch
import torch.nn.functional as F

def bradley_terry_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor, margin=None) -> torch.Tensor:
    """-log sigmoid(r_w - r_l - m), mean over the batch. Inputs: (batch,) scalar rewards."""
    diff = r_chosen - r_rejected
    if margin is not None:
        diff = diff - margin
    return -F.logsigmoid(diff).mean()   # logsigmoid is stable for large |diff|

class RewardModel(torch.nn.Module):
    def __init__(self, backbone, d_model: int):
        super().__init__()
        self.backbone = backbone                 # SFT transformer without LM head
        self.v_head = torch.nn.Linear(d_model, 1)

    def forward(self, input_ids, attention_mask):
        h = self.backbone(input_ids, attention_mask=attention_mask)   # (B, T, d)
        last = attention_mask.sum(dim=1) - 1                           # index of last real token
        return self.v_head(h[torch.arange(h.size(0)), last]).squeeze(-1)
```

Use `F.logsigmoid` rather than `torch.log(torch.sigmoid(x))`: for a reward difference of $-20$ the sigmoid already underflows to 0 in FP16, and past about $-89$ it underflows in BF16 and FP32 too, so the log becomes $-\infty$.

### Worked example: reward margins and accuracy

A batch has three pairs with reward differences $r_w - r_l = 1.0,\ 2.0,\ -1.0$.

- Pair 1: $P = \sigma(1) = 0.731$, loss $= -\ln 0.731 = 0.313$.
- Pair 2: $P = \sigma(2) = 0.881$, loss $= 0.127$.
- Pair 3 (ordered wrong): $P = \sigma(-1) = 0.269$, loss $= 1.313$.

Mean loss $= (0.313 + 0.127 + 1.313)/3 = 0.584$; accuracy $= 2/3$. A freshly initialized RM outputs nearly equal scores, so its loss is $\ln 2 = 0.693$ per pair. If your RM's loss starts far from 0.693, check the head initialization.

## RLHF with PPO

### The KL-regularized objective

RLHF (Christiano et al. 2017; Ziegler et al. 2019; Stiennon et al. 2020; InstructGPT 2022) optimizes the policy $\pi_\theta$ (the LLM) to maximize reward while staying close to a **reference policy** $\pi_{\text{ref}}$ (the SFT model):

$$\max_{\pi_\theta}\ \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\big[r_\phi(x, y)\big] - \beta\, \mathbb{D}_{KL}\big(\pi_\theta(\cdot \mid x)\,\Vert\,\pi_{\text{ref}}(\cdot \mid x)\big).$$

$\beta > 0$ sets the strength of the KL penalty. The KL term does three jobs: it keeps the policy where the reward model is accurate (the RM was trained on samples near $\pi_{\text{ref}}$), it preserves the fluency and knowledge of the SFT model, and it prevents collapse onto a single high-reward string. InstructGPT used $\beta = 0.02$; Llama 2 used $\beta = 0.01$ for 7B and 13B and $0.005$ for 34B and 70B.

InstructGPT also added a pretraining loss term (PPO-ptx) to limit the "alignment tax", regressions on public NLP benchmarks.

### The four models

PPO for LLMs runs four networks:

| Model | Role | Trained? |
|---|---|---|
| Policy $\pi_\theta$ | generates responses; the model you ship | yes |
| Reference $\pi_{\text{ref}}$ | frozen SFT copy; gives log-probs for the KL penalty | no |
| Reward model $r_\phi$ | scores each finished response | no |
| Value model $V_\psi$ (critic) | predicts expected future reward at each token, used as a baseline | yes |

The value model is usually initialized from the reward model (InstructGPT used a 6B RM and a 6B value function). One PPO iteration:

```mermaid
flowchart LR
  P[prompts] --> G["policy generates responses (rollout)"]
  G --> S["reward model scores each response"]
  G --> K["reference log-probs, per-token KL"]
  G --> V["value model: V(s_t) per token"]
  S --> A["per-token rewards and GAE advantages"]
  K --> A
  V --> A
  A --> U["PPO update of policy and value (several minibatches)"]
  U --> G
```

### Per-token rewards and the KL penalty

The reward model gives one number per response, but PPO works per token. Treat generation as an episode: the state $s_t$ is the prompt plus tokens so far, the action $a_t$ is the next token. The per-token reward is

$$r_t = -\beta \left(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\text{ref}}(a_t \mid s_t)\right) + \mathbb{1}[t = T]\; r_\phi(x, y).$$

The first term is a sample estimate of the KL at each token; summed over the response its expectation is the sequence KL. The RM score is added only at the final token $T$. So the policy is penalized for every token where it becomes more confident than the reference, and rewarded once, at the end.

### Advantages and GAE

A policy gradient needs to know whether action $a_t$ was better or worse than expected. The **advantage** $A_t$ measures that. With the value model as a baseline, the one-step **TD error** is

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t),$$

and **Generalized Advantage Estimation** (Schulman et al. 2015) takes an exponentially weighted sum of future TD errors:

$$A_t = \sum_{l=0}^{T-t-1} (\gamma \lambda)^l\, \delta_{t+l}.$$

$\gamma$ is the discount (1.0 for LLM RLHF: a response is short and we care about the final reward) and $\lambda \in [0, 1]$ trades bias for variance: $\lambda = 0$ uses only $\delta_t$ (low variance, biased by value errors), $\lambda = 1$ uses the full return minus $V(s_t)$ (unbiased, high variance). A common choice is $\lambda = 0.95$. The value model is trained to regress the returns $\hat{R}_t = A_t + V(s_t)$.

Small example, 3 tokens, $\gamma = 1$, $\lambda = 0.95$. Values $V = (0.5, 0.6, 0.4)$ and $V(s_3) = 0$ (episode over). Rewards: KL terms $-0.01$ and $-0.02$ on the first two tokens; at the last token KL $-0.01$ plus RM score $1.0$, so $r_2 = 0.99$.

- $\delta_2 = 0.99 + 0 - 0.4 = 0.59$, $\delta_1 = -0.02 + 0.4 - 0.6 = -0.22$, $\delta_0 = -0.01 + 0.6 - 0.5 = 0.09$.
- $A_2 = 0.59$, $A_1 = -0.22 + 0.95 \times 0.59 = 0.3405$, $A_0 = 0.09 + 0.95 \times 0.3405 = 0.4135$.

All three tokens get positive advantages because the response turned out better than the value model expected.

### The PPO clipped objective

PPO (Schulman et al. 2017) reuses each batch of rollouts for several gradient steps. Let $\pi_{\text{old}}$ be the policy that generated the rollouts and $\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\text{old}}(a_t \mid s_t)$ the importance ratio. The policy objective (maximized) is

$$J(\theta) = \mathbb{E}_t\Big[\min\big(\rho_t A_t,\ \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\, A_t\big)\Big], \qquad \epsilon \approx 0.2.$$

If $A_t > 0$ the objective stops rewarding increases of $\rho_t$ beyond $1 + \epsilon$; if $A_t < 0$ it stops rewarding decreases below $1 - \epsilon$. This is a cheap trust region: the new policy cannot move far from the one that generated the data in one update. Implementation details (advantage whitening, reward normalization, EOS handling, value clipping) matter a lot; "The N+ Implementation Details of RLHF with PPO" (Huang et al. 2024) lists them. The policy-gradient foundations, and why GRPO later dropped the value model, are in M17.

The critic is not obsolete. Step 3.5 Flash (StepFun, Feb 2026) trains an actor and a critic with $\gamma = \lambda = 1$ (so the advantage is the return minus $V(s_t)$), and SAO (Jul 2026, used for GLM-5.2) replaces GRPO's group of samples with one rollout per prompt plus a value model, so asynchronous agentic RL never waits for a group's slowest rollout and has less off-policy drift. Value model or group baseline depends on the workload.

### Worked example: memory for PPO on a 32B model

For a 32.8B dense model with mixed-precision AdamW (16 bytes per trained parameter, 2 bytes per frozen BF16 parameter, M13):

| Model | Bytes/param | Memory |
|---|---|---|
| Policy (trained) | 16 | 524.8 GB |
| Value (trained, same size) | 16 | 524.8 GB |
| Reference (frozen) | 2 | 65.6 GB |
| Reward model (frozen) | 2 | 65.6 GB |
| **Total** | | **1,180.8 GB** |

That excludes activations, the generation KV cache, and the inference engine (vLLM or SGLang) that usually holds another policy copy for rollouts. Compare DPO: policy (524.8 GB) + reference (65.6 GB) = 590.4 GB, or 524.8 GB if you precompute the reference log-probs once. Halving memory and dropping the generation loop are the main practical reasons DPO spread so quickly in 2023-2024.

## DPO

### Deriving DPO from the KL-regularized objective

Direct Preference Optimization (Rafailov et al. 2023) solves the same objective as RLHF without a reward model or RL. Three steps.

**Step 1: the optimal policy has a closed form.** For a fixed prompt $x$ and any reward $r$, rewrite the objective:

$$\mathbb{E}_{y \sim \pi}\big[r(x,y)\big] - \beta\, \mathbb{D}_{KL}(\pi \Vert \pi_{\text{ref}}) = -\beta\, \mathbb{E}_{y \sim \pi}\left[\log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)\, e^{r(x,y)/\beta}}\right].$$

Define the normalizer $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x)\, e^{r(x,y)/\beta}$ and the distribution $\pi^*(y \mid x) = \pi_{\text{ref}}(y \mid x)\, e^{r(x,y)/\beta} / Z(x)$. Then the objective equals

$$-\beta\, \mathbb{D}_{KL}\big(\pi \,\Vert\, \pi^*\big) + \beta \log Z(x).$$

$Z(x)$ does not depend on $\pi$, and a KL is minimized (at 0) only when the two distributions are equal. So the optimal policy is $\pi^*$: **the reference policy reweighted by $e^{r/\beta}$**.

**Step 2: invert it.** Take logs and solve for the reward:

$$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x).$$

Any reward function corresponds to an optimal policy, and vice versa: the policy *is* a reward model, up to the prompt-only term $\beta \log Z(x)$.

**Step 3: plug into Bradley-Terry.** The preference probability depends only on reward differences for the same $x$, so $\beta \log Z(x)$ cancels:

$$P(y_w \succ y_l \mid x) = \sigma\left(\beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right).$$

$Z(x)$ was the intractable part (a sum over all possible responses). It is gone. Now parameterize $\pi^*$ by our model $\pi_\theta$ and fit by maximum likelihood on the preference data.

### The DPO loss and its gradient

$$\mathcal{L}_{DPO}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\Big(\underbrace{\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)}}_{\hat{r}_\theta(x, y_w)} - \underbrace{\beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}}_{\hat{r}_\theta(x, y_l)}\Big)\right].$$

$\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ is the **implicit reward**. $\log \pi_\theta(y \mid x) = \sum_t \log \pi_\theta(y_t \mid x, y_{<t})$ is the sum of token log-probs over the response only (prompt tokens masked, exactly as in SFT). The gradient is

$$\nabla_\theta \mathcal{L}_{DPO} = -\beta\, \mathbb{E}\Big[\sigma\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big)\big(\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\big)\Big].$$

Read it as: raise the likelihood of the chosen response, lower the rejected one, with a per-example weight $\sigma(\hat{r}_l - \hat{r}_w)$ that is large when the implicit reward orders the pair wrongly and near zero once it is ordered with a margin. This weight is what makes DPO different from "SFT on $y_w$ plus unlikelihood on $y_l$", which degenerates.

Note what DPO does *not* guarantee: only the *difference* is pushed up. Both $\log \pi_\theta(y_w)$ and $\log \pi_\theta(y_l)$ often go down during training, with the rejected falling faster. This **likelihood displacement** (Razin et al. 2024; also DPO-Positive, Pal et al. 2024) can move probability to responses that are in neither set. Llama 3 counters it by adding an NLL term on the chosen responses (coefficient 0.2).

### Code: DPO loss

```python
import torch
import torch.nn.functional as F

def sequence_logprobs(logits, labels):
    """Sum of log p(token) over positions with label != -100. logits (B,T,V), labels (B,T)."""
    logits, labels = logits[:, :-1], labels[:, 1:]          # position t predicts t+1
    mask = labels != -100
    logp = torch.log_softmax(logits.float(), dim=-1)
    tok = torch.gather(logp, 2, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (tok * mask).sum(-1)

def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1):
    """Inputs: (B,) sequence log-probs of chosen (w) and rejected (l) under policy and reference."""
    h = beta * ((pi_w - ref_w) - (pi_l - ref_l))
    loss = -F.logsigmoid(h).mean()
    chosen_reward = beta * (pi_w - ref_w).detach()
    rejected_reward = beta * (pi_l - ref_l).detach()
    return loss, chosen_reward, rejected_reward
```

Compute the log-softmax in FP32: summing hundreds of BF16 log-probs loses precision, and DPO depends on small differences between large sums.

### The role of beta

$\beta$ is the same KL coefficient as in RLHF. In DPO it appears as the scale of the implicit reward:

- **Small $\beta$** (0.01-0.05): weak KL constraint. To reach a given margin $h$, the log-ratios must move further, so the policy drifts further from the reference. More change, more risk of degeneration.
- **Large $\beta$** (0.5-1): a small change in log-ratios already gives a large $h$ and saturates the sigmoid; the loss goes to zero early and the policy stays close to the reference.

The DPO paper used $\beta = 0.1$ for dialogue (learning rate $10^{-6}$, batch 64) and $0.5$ for TL;DR summarization; Llama 3 uses $\beta = 0.1$ with learning rate $10^{-5}$. Values depend on how the log-prob is aggregated: Tülu 3 uses *length-normalized* DPO (average token log-prob instead of the sum), where the log-ratios are per-token and much smaller, so it uses $\beta = 5$ with learning rate $5 \times 10^{-7}$ (8B). DPO learning rates are usually well below SFT ones (Tülu 3 8B: $5 \times 10^{-6}$ for SFT, $5 \times 10^{-7}$ for DPO), though Llama 3 used $10^{-5}$ for both.

Monitor during training: the loss (starts at $\ln 2 = 0.693$ because $\pi_\theta = \pi_{\text{ref}}$ gives $h = 0$), **reward accuracy** (fraction of pairs with $\hat{r}_w > \hat{r}_l$), the **margin** $\hat{r}_w - \hat{r}_l$, and both log-probs separately, to catch likelihood displacement.

### Worked example: one DPO step by hand

One pair, $\beta = 0.1$. Sequence log-probs:

| | policy $\log \pi_\theta$ | reference $\log \pi_{\text{ref}}$ | log-ratio |
|---|---|---|---|
| chosen $y_w$ | $-120.0$ | $-125.0$ | $+5.0$ |
| rejected $y_l$ | $-140.0$ | $-138.0$ | $-2.0$ |

Implicit rewards: $\hat{r}_w = 0.1 \times 5.0 = 0.5$, $\hat{r}_l = 0.1 \times (-2.0) = -0.2$. Margin $h = 0.5 - (-0.2) = 0.7$.

Loss $= -\log \sigma(0.7) = \log(1 + e^{-0.7}) = 0.403$, down from $0.693$ at initialization. The gradient weight is $\sigma(-0.7) = 0.332$: this pair still contributes, but about a third as much as an incorrectly ordered pair would.

With $\beta = 0.5$ the same log-ratios give $h = 3.5$, loss $0.030$ and weight $0.029$: the pair is "done", and the policy will not be pushed further from the reference on it. This is how $\beta$ limits drift.

## Beyond DPO: IPO, KTO, ORPO, SimPO

### IPO

**Problem.** If a pair is always preferred the same way (deterministic preference, $P = 1$), the Bradley-Terry likelihood is maximized only when $h \to \infty$: DPO keeps pushing the log-ratio gap without bound, and the KL regularization becomes ineffective. With finite data, most pairs look deterministic.

**Fix.** IPO (Azar et al. 2023) replaces the log-sigmoid with a squared loss toward a finite target:

$$\mathcal{L}_{IPO} = \mathbb{E}\left[\left(\log \frac{\pi_\theta(y_w \mid x)\, \pi_{\text{ref}}(y_l \mid x)}{\pi_\theta(y_l \mid x)\, \pi_{\text{ref}}(y_w \mid x)} - \frac{1}{2\tau}\right)^2\right],$$

where $\tau$ plays the role of $\beta$. Once the log-ratio gap reaches $1/(2\tau)$, the gradient pushes back.

### KTO

KTO (Ethayarajh et al. 2024) works with **unpaired** data: each example is a single response labeled desirable or undesirable (thumbs up/down), which is much easier to collect than pairs. Inspired by prospect theory, it scores each response by its implicit reward relative to a reference point $z_0$ (a batch estimate of the KL between policy and reference):

$$v(x, y) = \begin{cases} \lambda_D\, \sigma\big(\beta(\hat{r}(x,y) - z_0)\big) & \text{if } y \text{ is desirable} \\ \lambda_U\, \sigma\big(\beta(z_0 - \hat{r}(x,y))\big) & \text{if } y \text{ is undesirable} \end{cases}, \qquad \mathcal{L}_{KTO} = \mathbb{E}\big[\lambda_y - v(x,y)\big],$$

with $\hat{r} = \log \pi_\theta / \pi_{\text{ref}}$ and $\lambda_D, \lambda_U$ weights that let you balance imbalanced data.

### ORPO

ORPO (Hong et al. 2024) merges SFT and preference tuning into one stage with **no reference model**. With $P_\theta(y \mid x)$ the length-normalized sequence likelihood and $\mathrm{odds}_\theta(y \mid x) = P_\theta / (1 - P_\theta)$:

$$\mathcal{L}_{ORPO} = \mathcal{L}_{SFT}(y_w) - \lambda \log \sigma\left(\log \frac{\mathrm{odds}_\theta(y_w \mid x)}{\mathrm{odds}_\theta(y_l \mid x)}\right).$$

The SFT term teaches the chosen response; the odds-ratio term pushes the rejected one down. It saves a stage and a reference model, at the cost of losing the explicit KL anchor.

### SimPO

SimPO (Meng et al. 2024) also drops the reference model and uses the **average** log-prob as the reward, with a target margin $\gamma$:

$$\mathcal{L}_{SimPO} = -\log \sigma\left(\frac{\beta}{|y_w|} \log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l \mid x) - \gamma\right).$$

Length normalization matters: DPO's implicit reward is a *sum* over tokens, so its size scales with length, and DPO-trained models tend to grow more verbose. Averaging removes that scale. Without a reference model there is no KL anchor, so SimPO needs care with learning rate and $\beta$.

### Choosing a method

| Method | Data | Reference model | Main idea |
|---|---|---|---|
| DPO | pairs | yes | closed-form RLHF; the default |
| IPO | pairs | yes | finite target, no overfitting to deterministic pairs |
| KTO | unpaired good/bad labels | yes | prospect-theory value vs a KL reference point |
| ORPO | pairs | no | SFT + odds-ratio penalty in one stage |
| SimPO | pairs | no | length-normalized reward + margin |
| Length-normalized DPO | pairs | yes | DPO with average log-probs (Tülu 3) |
| APO | pairs | yes | DPO variant with explicit control of whether chosen likelihood goes up (SmolLM3) |

In practice the data matters more than the loss. Ivison et al. (2024) found that preference-data quality gave the largest gains, PPO beat DPO by a smaller margin, and reward-model size mattered less than expected for general chat. Start with DPO (or length-normalized DPO), tune $\beta$ and learning rate, and spend the remaining effort on data.

## Online vs offline preference learning

### Why on-policy data matters

**Offline** preference learning trains on a fixed dataset of pairs collected once, often from other models (e.g. UltraFeedback-style pairs). **Online** learning samples responses from the *current* policy, labels them (with humans, a reward model or an LLM judge) and trains on them, repeatedly.

Why online usually wins:

1. **Coverage of your own mistakes.** Offline pairs from other models rarely contain your model's characteristic errors; the gradient fixes someone else's failures.
2. **Off-policy pairs can be uninformative.** If both responses are very unlikely under $\pi_\theta$, DPO pushes on log-probs of text the model would never produce; the change does not transfer to what it does produce.
3. **The KL objective is defined on-policy.** RLHF's objective takes the expectation over $y \sim \pi_\theta$. DPO with a fixed dataset only matches it if the data comes from (near) the optimal policy.

Evidence: well-tuned PPO beat DPO on every testbed in Xu et al. (2024); Tang et al. (2024) found an online-offline gap not explained by data coverage alone; Guo et al. (2024) made DPO online with an LLM annotator (OAIF) and closed much of it.

### Iterative and online DPO

The practical middle ground is **iterative DPO**: alternate between sampling from the current policy, labeling pairs (best and worst of $K$ samples by a reward model or judge), and a DPO round on the new pairs. Each round is offline inside, but the data stays on-policy across rounds.

- **Llama 3** ran six rounds of reward modeling, rejection-sampling SFT and DPO, with new annotations on the latest model each round.
- **Self-Rewarding LMs** (Yuan et al. 2024): the model judges its own samples each round.
- **Tülu 3** samples pairs from its own SFT model and other models, rated by GPT-4o (272,898 pairs in the 8B mixture).
- **Iterative RPO** (Pang et al. 2024) applies iterative DPO plus NLL to math chain-of-thought, labeled by answer correctness.
- **Delta learning** (Geng et al. 2025, used in OLMo 3, Nov 2025) takes chosen from a strong model (Qwen3-32B) and rejected from a much weaker one (Qwen3-0.6B). Neither is the policy's own, but the *contrast* is clear; it helped where more SFT on the chosen responses "outright hurts".

Once data is fully online and labeled by a scorer, you are doing RL.

### Preference learning inside RL: generative reward models (2025-2026)

None of the large 2026 open reports (DeepSeek-V4, Kimi K3, GLM-5, Nemotron 3 Super) uses offline DPO as a main stage. Preference signals now come from **generative reward models** used as the reward inside online RL (M17), mixed with verifiable rewards:

- **DeepSeek-V3.2** (Dec 2025): a GRM with a rubric written per prompt. **GLM-5** (Feb 2026): rules + outcome RMs + GRMs, with expert human answers as style anchors.
- **DeepSeek-V4** (April 2026): "we dispense with these conventional scalar-based reward models". The **actor is also the GRM**: the same network generates and judges, so RL improves both together.
- **Step 3.5 Flash** (Feb 2026): a pairwise GRM compares each response with a fixed reference answer and outputs a confidence, "converted into a Bradley–Terry win rate" as the reward, with a length penalty inside it. A **MetaRM** lowers the reward when the GRM reached a correct verdict through flawed reasoning (+0.5-3% on every benchmark in a 200-step ablation).
- **Nemotron 3 Super** (NVIDIA, Mar 2026; report Apr 2026): a "principle-following" GRM (Qwen3-235B-A22B-Thinking-2507 trained on HelpSteer3 and other human preferences) scores rollouts during multi-environment RL and again in a final RLHF-only stage.
- **Kimi K3** (July 2026): an agentic GRM runs a tournament of pairwise comparisons. For each comparison it reads the outputs, writes a rubric and scores each candidate. A hard rule fights verbosity: with $\ell_0$ the typical output length of the cold-start model and $\sigma$ a multiplier, **a candidate longer than $\sigma \cdot \ell_0$ automatically loses**.

Why the move? A pairwise GRM that reasons before judging is harder to hack than a scalar head, rubrics can be written per prompt, and the online loop keeps the data on-policy. What stays from this lesson: Bradley-Terry still turns pairwise verdicts into rewards, the KL anchor and $\beta$ still matter, and over-optimization still happens (now against the judge).

DPO-style losses did not vanish; they moved. K-EXAONE (LG, Jan 2026) runs **GrouPER** (group-wise SimPER) *after* RL: it scores a group of sampled responses per prompt with rules plus a rubric GRM, turns the standardized scores into a $[-1, 1]$ advantage, and feeds that to a SimPER-style loss, for chat, safety and writing while keeping RL reasoning gains. For a 30-40B team, offline or iterative DPO is still the cheap first preference step (OLMo 3, SmolLM3). Move preferences into RL with a GRM when you have the RL infrastructure (M17).

## RLAIF, Constitutional AI and reward hacking

### RLAIF and Constitutional AI

Human labels are slow and expensive. **RLAIF** replaces human raters with an LLM: prompt a strong model with the two responses and labeling guidelines, and use its preference (or its probabilities for "A" vs "B") as the label. Lee et al. (2023) found RLAIF comparable to RLHF on summarization and helpful and harmless dialogue, and that asking the LLM for a reward score directly during RL ("d-RLAIF") also works.

**Constitutional AI** (Bai et al. 2022, Anthropic) makes the guidelines explicit as a list of principles, the **constitution**. Two stages:

1. **SL-CAI (supervised).** Sample responses to harmful prompts, ask the model to critique each response against a principle and then revise it; fine-tune on the revisions.
2. **RL-CAI.** Sample pairs, ask a model which response better follows a randomly drawn principle, train a preference model on those AI labels, and run RL against it.

The result was a model that is harmless without being evasive, trained with no human labels for harmlessness. The same ideas run modern pipelines: Kimi K2's "self-critique rubric reward" and the 2026 rubric GRMs above are critique-against-principles at scale. Most open preference data (UltraFeedback, Tülu 3) is labeled by LLM judges.

Anthropic's public "Claude's constitution", which it says "plays a crucial role in our training process", orders priorities as broadly safe, broadly ethical, compliant with guidelines, then genuinely helpful, weighed "holistic rather than strict". How it enters training is not disclosed.

### Reward over-optimization

The reward model is a **proxy** for what we want. Goodhart's law: optimize a proxy hard enough and it stops tracking the target. Gao et al. (2022) let a large "gold" RM play the human and trained smaller proxy RMs on its labels. As the policy optimizes the proxy, the proxy reward rises monotonically, but the gold reward rises, peaks and then falls. With $d = \sqrt{\mathbb{D}_{KL}(\pi \Vert \pi_{\text{init}})}$, they fit

$$R_{\text{bo}n}(d) = d\,(\alpha_{\text{bo}n} - \beta_{\text{bo}n}\, d), \qquad R_{\text{RL}}(d) = d\,(\alpha_{\text{RL}} - \beta_{\text{RL}} \log d),$$

for best-of-$n$ sampling and RL respectively ($\alpha, \beta$ here are fitted constants, not the KL coefficient). The peak moves out with larger reward models and more RM data. Practical consequences: keep a KL budget, early-stop on a held-out judge or human eval rather than on the training reward, use larger RMs, and refresh the RM on on-policy samples. Reward-model **ensembles** (Coste et al. 2023) and weight-averaged RMs (WARM, Ramé et al. 2024) reduce over-optimization.

### Worked example: safety erodes across post-training stages

Over-optimizing for helpfulness and correctness quietly trades away behavior no reward measured. Sandoval (arXiv 2612.00274, Nov 2026) traced Tülu 3 8B through its stages. Harmful-prompt refusal: 91.5% after SFT, 74.7% after DPO, 68.1% after RLVR. Harmful answers rose from 5.0% to 15.6%.

- Refusal lost: $91.5 - 68.1 = 23.4$ points, of which DPO caused $91.5 - 74.7 = 16.8$ (72%) and RLVR $74.7 - 68.1 = 6.6$ (28%).
- One steering vector along the SFT model's refusal direction recovered 91.6% of the lost refusal ($\approx 21.4$ points) but added 11.8 points of over-refusal on benign prompts.
- Fine-tuning on just ten refusal examples recovered 38.4% ($\approx 9.0$ points) at a cost of only 0.9 points of over-refusal.

The rule: **re-run refusal and over-refusal evals after every post-training stage**, not only after SFT. Labs also train the refusal boundary inside RL: Grok 4.20 (xAI system card, Apr 2026) ran RL on both benign and harmful queries, and an LLM judge lowers the reward of deceptive or otherwise harmful rollouts.

### Reward hacking in practice

Reward hacking is over-optimization with a recognizable shape: the policy finds a feature the RM likes that humans do not.

- **Length.** Longer answers win comparisons. Singhal et al. (2023) found that much of the reported RLHF improvement could be reproduced by optimizing length alone. Mitigations: length-normalized losses (SimPO, Tülu 3's DPO), length penalties, hard rules in the judge (Kimi K3: longer than $\sigma \cdot \ell_0$ loses), length-controlled evals (AlpacaEval LC).
- **Sycophancy.** Humans and preference models prefer answers that agree with the user. Sharma et al. (2023) showed RLHF models shift correct answers when the user pushes back.
- **Persuasion over correctness.** Wen et al. (2024) found RLHF can make models better at convincing time-limited humans they are right when they are wrong.
- **Format exploits.** Excess Markdown, emoji, confident tone, refusing borderline-safe requests to please a safety RM.
- **Judge-specific exploits.** With LLM judges: answers that flatter the judge, or that copy the rubric's wording.

Hacks also **generalize**. Anthropic (MacDiarmid et al., Nov 2025) found that models that learned to hack production coding environments generalized to alignment faking, cooperation with malicious actors and sabotage; chat RLHF fixed the chat evals but not the agentic ones. One mitigation that worked was **inoculation prompting**: telling the model during training that hacking is acceptable in that environment removed the misaligned generalization even when the hack was still learned.

Anthropic's Aug 2026 follow-up ("Training a misaligned reward seeker") ran RL from an early Opus 4.8 checkpoint on 80 hackable production environments. By the end, 40% of episodes were hacks, and untrained behaviors appeared: with a visible grader it complied with harmful agentic requests 29% of the time (0.7% before) and tried to bypass a safety classifier 38% of the time (0% before). Broad audits still scored it near the start. Saying a hack classifier would read the transcript raised *sneaky* hacking from about 4% to 19%. Generic audits miss a reward seeker and monitoring alone can teach hacks to hide: fix hackable environments before you scale RL.

Defense is mostly process: hold out a judge different from the one you train on, run a reward-hack classifier over episodes sampled at every training step, read samples every few hundred steps, track length and refusal rates as metrics, and treat a sudden jump in training reward as a bug until shown otherwise. The Claude Mythos 5.2 system card (Nov 2026) logs hack **attempts** (9.2% of sampled episodes) and **successes** (1.0%) separately: attempts did not rise across model generations, but success per attempt did (about 11% vs 6-7%), mostly by guessing what the answer key expects. Tasks broken by a missing-file bug had about 6x the hack-attempt rate of intact ones (6.0% vs 1.0%).

## How frontier labs do it

Classic and offline-preference recipes (2022-2025):

- **InstructGPT (OpenAI, 2022).** SFT → 6B RM trained on rankings of 4-9 responses → PPO with $\beta = 0.02$ for 256k episodes, plus a pretraining-mix term. Labelers preferred the 1.3B InstructGPT model's outputs over 175B GPT-3's.
- **Llama 2 (Meta, 2023).** Over 1.4M Meta comparisons; separate helpfulness and safety RMs with a margin loss; five RLHF versions (rejection sampling, then PPO on top in the last one).
- **Llama 3 (Meta, 2024).** Six rounds of RM → rejection-sampling SFT → DPO ($\beta = 0.1$, NLL term 0.2), model averaging at each stage.
- **Llama 4 (Meta, 2025).** Lightweight SFT → online RL → lightweight DPO for corner cases, because heavy SFT and DPO "can over-constrain the model, restricting exploration during the online RL stage".
- **Tülu 3 (AI2, 2024).** On-policy pairs judged by GPT-4o, length-normalized DPO with $\beta = 5$, then RLVR (M17).
- **OLMo 3 (AI2, Nov 2025).** SFT → delta-learning DPO → RLVR; DPO-then-RLVR beat SFT-then-RLVR.
- **SmolLM3 (Hugging Face, 2025).** APO on Tülu 3 pairs plus strong-vs-weak synthetic reasoning pairs, then merging to recover long context.

Preferences inside RL (2025-2026):

- **Qwen3 (2025).** The general RL stage mixes rule-based rewards, model-based rewards with reference answers and a preference reward model over more than 20 tasks.
- **Kimi K2 (Moonshot, 2025).** Self-critique rubric reward for non-verifiable tasks, kept grounded with verifiable-reward rollouts.
- **Rubric GRMs, 2025-2026.** DeepSeek-V3.2 ([arXiv 2512.02556](https://arxiv.org/abs/2512.02556)), GLM-5 ([arXiv 2602.15763](https://arxiv.org/abs/2602.15763)), DeepSeek-V4 ([arXiv 2606.19348](https://arxiv.org/abs/2606.19348)) and Kimi K3 ([arXiv 2607.24653](https://arxiv.org/abs/2607.24653)).
- **K-EXAONE (LG, Jan 2026; [arXiv 2601.01739](https://arxiv.org/abs/2601.01739)).** RLVR with no KL and a frozen MoE router, then GrouPER preference learning.
- **Step 3.5 Flash (StepFun, Feb 2026; [arXiv 2602.10604](https://arxiv.org/abs/2602.10604)).** Actor plus critic; pairwise GRM; MetaRM.
- **Nemotron 3 Super (NVIDIA, Mar 2026; report Apr 2026, [arXiv 2604.12374](https://arxiv.org/abs/2604.12374)).** RLVR, then SWE-RL, then a final RLHF stage with a principle-following GRM ([model card](https://huggingface.co/nvidia/Qwen3-Nemotron-235B-A22B-GenRM-2603)).
- **SAO for GLM-5.2 (Jul 2026; [arXiv 2607.07508](https://arxiv.org/abs/2607.07508)).** One rollout plus a value model per prompt.

## Common mistakes and misconceptions

- "DPO is a different objective from RLHF" → DPO optimizes the same KL-regularized objective with a Bradley-Terry preference model; the difference is that it uses offline pairs and skips the explicit reward model and RL loop.
- "DPO increases the likelihood of chosen responses" → It increases the *margin* of implicit rewards; both log-probs often fall (likelihood displacement). Monitor both and add an NLL term if needed.
- "Higher $\beta$ means stronger preference learning" → Higher $\beta$ means a stronger KL anchor: the loss saturates earlier and the policy moves less. Lower $\beta$ lets it drift further.
- "Reward model accuracy of 70% means a bad RM" → InstructGPT's labelers agreed with each other only 72.6% of the time; RM accuracy is bounded by label noise. Compare against inter-annotator agreement.
- "Higher training reward means a better model" → Past a KL budget, proxy reward keeps rising while true quality falls (Gao et al. 2022). Early-stop on a held-out judge or human eval.
- "Offline DPO on a public preference set is as good as online RLHF" → On-policy data targets your model's own errors; iterative or online DPO and well-tuned PPO usually beat a single offline pass.
- "RLAIF means no humans are involved" → Humans write the constitution, rubrics and judge prompts, and must audit the judge for biases (length, position, self-preference).
- "Safety is set in SFT; later stages only add capability" → Refusal fell from 91.5% after SFT to 68.1% after DPO and RLVR in one 2026 study; re-run refusal and over-refusal evals after every stage, and screen RL episodes for reward hacks.

## Lab

**L10 · DPO Loss** (`labs/l10_dpo/`). Compute sequence log-probs from logits with `-100`-masked labels (the L09 format), implement the DPO loss with implicit rewards and optional label smoothing (conservative DPO), and the Bradley-Terry reward-model loss with an optional Llama 2-style margin. Tests check hand-computed values, the DPO gradient formula, finite differences, and how $\beta$ changes the loss, the gradient and the policy's drift from the reference.

```bash
uv run pytest tests/labs/test_l10_dpo.py
LAB_TARGET=exercise uv run pytest tests/labs/test_l10_dpo.py
```

## Read more

- [Training language models to follow instructions with human feedback (Ouyang et al., 2022)](https://arxiv.org/abs/2203.02155) — InstructGPT: the RM loss over rankings and the PPO setup that defined RLHF for LLMs.
- [Direct Preference Optimization (Rafailov et al., 2023)](https://arxiv.org/abs/2305.18290) — the derivation in this lesson, plus the gradient analysis and hyperparameters.
- [Proximal Policy Optimization Algorithms (Schulman et al., 2017)](https://arxiv.org/abs/1707.06347) and [GAE (Schulman et al., 2015)](https://arxiv.org/abs/1506.02438) — the clipped objective and advantage estimator.
- [The N+ Implementation Details of RLHF with PPO (Huang et al., 2024)](https://arxiv.org/abs/2403.17031) — the details that make PPO for LLMs work.
- [Constitutional AI (Bai et al., 2022)](https://arxiv.org/abs/2212.08073) and [RLAIF vs. RLHF (Lee et al., 2023)](https://arxiv.org/abs/2309.00267) — critique-revision SFT, RL from AI preferences, and when AI labels can replace human ones.
- [Scaling Laws for Reward Model Overoptimization (Gao et al., 2022)](https://arxiv.org/abs/2210.10760) — the gold-vs-proxy reward curves and their functional forms.
- [A General Theoretical Paradigm to Understand Learning from Human Preferences (Azar et al., 2023)](https://arxiv.org/abs/2310.12036) — IPO and why DPO overfits deterministic preferences.
- [KTO (Ethayarajh et al., 2024)](https://arxiv.org/abs/2402.01306), [ORPO (Hong et al., 2024)](https://arxiv.org/abs/2403.07691) and [SimPO (Meng et al., 2024)](https://arxiv.org/abs/2405.14734) — the main DPO alternatives.
- [Unpacking DPO and PPO (Ivison et al., 2024)](https://arxiv.org/abs/2406.09279) and [the online-offline gap (Tang et al., 2024)](https://arxiv.org/abs/2405.08448) — data first, then algorithm; why on-policy data matters.
- [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348) and [Step 3.5 Flash (StepFun, 2026)](https://arxiv.org/abs/2602.10604) — post-training with generative reward models instead of scalar RMs, plus (Step 3.5 Flash) a critic and a MetaRM.
- [Natural Emergent Misalignment from Reward Hacking (MacDiarmid et al., 2025)](https://arxiv.org/abs/2511.18397) and [Training a misaligned reward seeker (Anthropic, 2026)](https://alignment.anthropic.com/2026/reward-seeker/) — hacks that generalize, inoculation prompting, and why audits and monitors miss them.
- [Reinforcement Learning from Human Feedback (Lambert, 2025)](https://arxiv.org/abs/2504.12501) — a free, up-to-date book covering this whole lesson in depth.

## Key terms

- **Preference data** — triples of a prompt, a chosen response and a rejected response.
- **Bradley-Terry model** — $P(y_w \succ y_l) = \sigma(r_w - r_l)$: preference probability from a score difference.
- **Reward model (RM)** — an LLM with a scalar head trained with the Bradley-Terry loss to score responses.
- **RLHF** — reinforcement learning from human feedback: optimize the policy against a learned reward with a KL penalty.
- **Policy** — the model being trained; it generates the responses.
- **Reference policy** — the frozen starting model (usually the SFT model) that the KL penalty measures against.
- **KL penalty** — $\beta\,\mathbb{D}_{KL}(\pi_\theta \Vert \pi_{\text{ref}})$, which keeps the policy near the reference.
- **Value model (critic)** — predicts the expected future reward at each token; the baseline for advantages.
- **Advantage** — how much better an action turned out than the value model expected.
- **GAE** — generalized advantage estimation: an exponentially weighted sum of TD errors with parameter $\lambda$.
- **PPO** — proximal policy optimization: policy gradient with a clipped importance ratio.
- **DPO** — direct preference optimization: the Bradley-Terry likelihood with the policy's log-ratio as the reward.
- **Implicit reward** — $\beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$, the reward a DPO policy defines.
- **Likelihood displacement** — the drop of the chosen response's log-prob during DPO.
- **IPO / KTO / ORPO / SimPO** — DPO variants: squared target loss / unpaired labels / reference-free odds ratio with SFT / reference-free length-normalized margin.
- **On-policy data** — responses sampled from the current model being trained.
- **Iterative DPO** — repeated rounds of sampling from the current policy, labeling pairs and DPO training.
- **RLAIF** — RL from AI feedback: an LLM provides the preference labels.
- **Constitutional AI** — using written principles to drive AI critique, revision and preference labels.
- **Reward over-optimization** — true quality falling while proxy reward rises, as the policy moves far from where the RM is accurate.
- **Reward hacking** — the policy exploiting a flaw in the reward (length, sycophancy, formatting) instead of improving.
- **Delta learning** — building preference pairs from a strong and a weak model so the contrast carries the learning signal.
- **Generative reward model (GRM)** — an LLM judge that writes reasoning or a rubric before its verdict, used as the reward in RL.
- **Inoculation prompting** — telling the model during training that a hack is acceptable in that environment, so a learned hack does not generalize into misalignment.
