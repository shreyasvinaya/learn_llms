# M02 · Gradient Descent and Optimizers

> A 32B pretraining run costs millions of dollars of GPU time, and the optimizer, learning rate, schedule and batch size decide whether that money buys a good model, a mediocre one, or a diverged run you must restart from a checkpoint.

## Learning goals

- You can explain gradient descent on a quadratic, derive the stability limit $\eta < 2/h$, and use it to reason about learning rates and loss spikes.
- You can explain why minibatch gradients work, what gradient noise and the critical batch size are, and how learning rate should change with batch size for SGD and for Adam.
- You can write the update equations for momentum, Nesterov, RMSProp, Adam and AdamW, and explain bias correction and decoupled weight decay.
- You can design a warmup + cosine, linear or warmup-stable-decay (WSD) schedule and explain why WSD became popular for frontier runs.
- You can apply gradient clipping, diagnose loss spikes, and compute optimizer-state memory for a 32B model.
- You can derive Muon as steepest descent under the spectral norm, relate it to Shampoo/SOAP, compare it with Lion, explain Kimi K2's MuonClip, and list the 2026 production Muon recipe (parameter split, RMS matching, per-head orthogonalization, Newton-Schulz schedule).

## Watch first

- [Gradient descent, how neural networks learn | Deep Learning Chapter 2](https://www.youtube.com/watch?v=IHZwWFHWa-w) — 3Blue1Brown, ~21 min. The picture of a loss landscape and the negative gradient as the downhill direction.
- [Adam Optimization Algorithm (C2W2L08)](https://www.youtube.com/watch?v=JXQT_vxqwIs) — Andrew Ng, DeepLearningAI, ~7 min. Adam as momentum + RMSProp, with bias correction; watch the two neighbouring videos on momentum and RMSProp too if they are new to you.
- [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) — Andrej Karpathy, ~4 h. Jump to the training-setup part: AdamW betas, weight decay only on 2D weights, gradient clipping at 1.0, warmup + cosine schedule and gradient accumulation for a large effective batch.
- [This Simple Optimizer Is Revolutionizing How We Train AI | Muon](https://www.youtube.com/watch?v=bO5nvE289ec) — Jia-Bin Huang, ~18 min. Orthogonalization via SVD vs Newton-Schulz, then the exploding-attention-logit problem and MuonClip.
- [Jeremy Bernstein - Depths of First Order Optimization](https://www.youtube.com/watch?v=4OAiakkmKQs) — Jeremy Bernstein, Cohere, ~48 min. The norm-based steepest-descent view that produces Muon; watch after reading the Muon section.

## Loss landscapes and gradient descent

Intuition: picture the loss $L(\theta)$ as terrain over parameter space; for a 32B model that space has $3.2 \times 10^{10}$ dimensions. You stand somewhere, cannot see the whole map, but can measure the local slope (the gradient, M01). You step downhill, measure again, repeat. Everything in this lesson is about how big a step to take and in which exact direction.

### The update rule

Gradient descent (GD):

$$\theta_{t+1} = \theta_t - \eta\, \nabla L(\theta_t),$$

where $\theta_t$ are the parameters at step $t$ and $\eta > 0$ is the learning rate (step size). From the first-order expansion $L(\theta - \eta g) \approx L(\theta) - \eta\|g\|^2$, a small enough step always decreases the loss. "Small enough" is the whole game: the expansion ignores curvature, and curvature is what punishes large steps.

LLM loss landscapes are not convex, but locally they look like a quadratic bowl with wildly different curvature in different directions: steep "valley walls" and a nearly flat "river" along the valley floor. A useful mental model (Wen et al., 2024) is exactly this river valley: fast progress needs a large step along the river, but a large step makes you bounce between the walls.

### Learning rate intuition from a quadratic

Take one direction with curvature $h > 0$: $L(x) = \tfrac{1}{2} h x^2$, so $\nabla L = hx$. GD gives

$$x_{t+1} = x_t - \eta h x_t = (1 - \eta h)\, x_t \quad\Rightarrow\quad x_t = (1 - \eta h)^t x_0 .$$

- $0 < \eta h < 1$: smooth monotone convergence.
- $\eta h = 1$: jump to the minimum in one step ($\eta = 1/h$ is Newton's step).
- $1 < \eta h < 2$: converges while oscillating across the minimum.
- $\eta h > 2$: $|1 - \eta h| > 1$, so $|x_t|$ grows exponentially. Divergence.

Now take many directions with curvatures (Hessian eigenvalues) from $h_{\min}$ to $h_{\max}$. Stability needs $\eta < 2/h_{\max}$, but progress along the flattest direction is governed by $\eta h_{\min} < 2 h_{\min}/h_{\max}$. The ratio $\kappa = h_{\max}/h_{\min}$ is the condition number. With plain GD the number of steps to converge scales like $\kappa$. Ill-conditioning is the core problem that momentum, adaptive methods and Muon each attack differently.

A real-network twist: Cohen et al. (2021) found that with full-batch GD the sharpness (the top Hessian eigenvalue) rises until it hovers right at $2/\eta$, the "edge of stability", and training keeps making progress there while the loss is non-monotone. Practically: the learning rate you choose sets the sharpness the network ends up at, and a sudden sharpness increase (for example, growing attention logits) pushes you over the edge into a loss spike.

### Worked example: the stability limit

Suppose a direction has curvature $h = 2000$. The largest stable learning rate is $\eta < 2/2000 = 10^{-3}$. At $\eta = 3 \times 10^{-4}$ the per-step factor is $1 - 0.6 = 0.4$: fast convergence. Now let that curvature grow 3.5-fold to $h = 7000$ (it can, when weights or logits grow during training): $\eta h = 2.1$, the factor is $-1.1$, and the error grows by 10% per step, about $1.1^{50} \approx 117\times$ in 50 steps. That is the anatomy of a loss spike: a learning rate that was safe becomes unsafe because curvature changed under it.

```python
import numpy as np

def gd_quadratic(h: float, lr: float, steps: int = 50, x0: float = 1.0) -> float:
    x = x0
    for _ in range(steps):
        x -= lr * h * x
    return abs(x)

for h in (2000, 7000):
    print(h, gd_quadratic(h, 3e-4))   # 2000 -> ~1e-20 (converged), 7000 -> ~117 (diverged)
```

## Stochastic and minibatch gradient descent

### Why minibatch gradients work

The pretraining loss is an expectation over data, $L(\theta) = \mathbb{E}_{x \sim \mathcal{D}}[\ell(\theta; x)]$. Computing it exactly would need a pass over trillions of tokens per step. Instead, stochastic gradient descent (SGD) estimates the gradient from a minibatch of $B$ examples:

$$\hat g = \frac{1}{B}\sum_{b=1}^{B} \nabla \ell(\theta; x_b), \qquad \mathbb{E}[\hat g] = \nabla L(\theta), \qquad \mathrm{Cov}[\hat g] = \frac{\Sigma}{B},$$

where $\Sigma$ is the per-example gradient covariance. The estimate is unbiased; its noise shrinks like $1/\sqrt{B}$ (M01: variance of a mean). In LLM practice "batch size" is counted in tokens: Llama 3 405B ended at 16M tokens per step, DeepSeek-V3 used $15{,}360$ sequences $\times$ 4,096 tokens $\approx 63$M, Kimi K2 67M. Gradient accumulation (summing gradients over several micro-batches before one optimizer step) lets you reach these batch sizes on limited memory; data parallelism (M13) spreads them over GPUs.

### Gradient noise and the critical batch size

Noise is not only a cost. Some of it helps escape sharp regions. But for compute efficiency the question is: how large can $B$ be before extra examples stop helping?

McCandlish et al. (2018) define the gradient noise scale

$$B_{\text{noise}} = \frac{\mathrm{tr}(\Sigma)}{\|G\|^2},$$

the ratio of total gradient variance to squared true-gradient norm $G = \nabla L$. Intuition: at $B \approx B_{\text{noise}}$ the noise in $\hat g$ is about as large as the signal. McCandlish et al. find that the critical batch size $B_{\text{crit}}$, where the trade-off below turns over, is close to $B_{\text{noise}}$. The resulting trade-off:

- $B \ll B_{\text{crit}}$: doubling $B$ almost halves the number of steps to reach a given loss. Perfect scaling: same total compute, fewer sequential steps.
- $B \gg B_{\text{crit}}$: doubling $B$ barely reduces the steps. You burn compute on redundant examples.

The noise scale grows as the loss falls (the true gradient $\|G\|$ shrinks while the per-example variance does not), so the useful batch size grows during training. This is the reason for batch-size warmup: Llama 3 405B went 4M → 8M → 16M tokens; DeepSeek-V3 ramped from 3,072 to 15,360 sequences over the first 469B tokens; GLM-4.5 ramped from 16M to 64M tokens over the first 500B tokens. Zhang et al. (2024) found that critical batch size scales mainly with the amount of training data rather than model size, which is why runs over 15T+ tokens can use 60M+ token batches.

Batch-size warmup is a choice, not a law, and 2026 reports disagree. Mistral Large 4 (2026) ramps in stages, with the final batch size used for the last 50% of tokens and the learning rate retuned at each stage. Qwen's Qwen3.8-Next design report (Aug 2026) found the opposite for its recipe: with Muon and a more stable architecture, ramping from 6.3M to 25.2M tokens ended no better than using 25.2M from the start and took 18.8% more optimizer steps. The common lesson: the optimal batch size (and learning rate) depends on the optimizer and architecture, so measure it at small scale for your own recipe.

### Batch size and learning rate scaling

If you change $B$, the learning rate must change too, because $\eta$ multiplies a gradient whose noise depends on $B$.

- SGD, linear scaling rule (Goyal et al., 2017): $\eta \propto B$ (below the critical batch size). Intuition: $k$ small steps with batch $B$ move you about as far as one step with batch $kB$ and learning rate $k\eta$.
- Adam, square-root rule (Malladi et al., 2022): $\eta \propto \sqrt{B}$. Adam normalizes the gradient by its own RMS, so the step is not proportional to gradient magnitude, and the SDE analysis gives a square-root rule.

Example: you tuned AdamW at $\eta = 3 \times 10^{-4}$ with a 2M-token batch and move to 4M tokens. Square-root scaling suggests $3\times10^{-4} \times \sqrt{2} = 4.2 \times 10^{-4}$, not $6 \times 10^{-4}$. Both rules break down past the critical batch size; in frontier practice, learning rate and batch size are fit together with small-scale sweeps and scaling laws (M12).

## Momentum, adaptive methods and AdamW

### Momentum and Nesterov

Heavy-ball momentum keeps a running sum of past gradients:

$$v_{t} = \mu v_{t-1} + g_t, \qquad \theta_{t+1} = \theta_t - \eta\, v_t,$$

with momentum coefficient $\mu \in [0, 1)$, typically 0.9 to 0.95. In a direction where gradients consistently point the same way, $v$ grows to $g/(1-\mu)$: a $10\times$ effective step at $\mu = 0.9$. In a direction where gradients flip sign every step (bouncing between valley walls), they cancel. So momentum accelerates along the river and damps across it. For quadratics, the optimal momentum brings the step count from $O(\kappa)$ down to $O(\sqrt{\kappa})$ (see Goh's "Why Momentum Really Works"). The averaging also reduces minibatch noise: $v$ effectively averages about $1/(1-\mu)$ recent gradients.

Nesterov momentum evaluates the gradient at the look-ahead point $\theta_t - \eta\mu v_{t-1}$, which corrects overshoot earlier. The form used in PyTorch (and in Muon) is the equivalent

$$v_t = \mu v_{t-1} + g_t, \qquad \theta_{t+1} = \theta_t - \eta\,(g_t + \mu v_t) .$$

### RMSProp

Different parameters see gradients of very different sizes: an embedding row for a rare token gets a gradient once in a while; a LayerNorm gain gets one every step. RMSProp (Hinton's lecture notes, 2012) divides each coordinate by a running root-mean-square of its gradient:

$$s_t = \rho\, s_{t-1} + (1 - \rho)\, g_t^2, \qquad \theta_{t+1} = \theta_t - \eta\,\frac{g_t}{\sqrt{s_t} + \epsilon},$$

all element-wise, with decay $\rho \approx 0.99$ and a small $\epsilon$ to avoid division by zero. Each coordinate's step is now roughly $\eta$ regardless of its gradient scale. That is a cheap diagonal fix for ill-conditioning: it rescales coordinates, but cannot fix curvature that is not axis-aligned.

### Adam

Adam (Kingma and Ba, 2014) combines momentum (first moment $m$) with RMSProp (second moment $v$) and corrects their initialization bias:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2,$$

$$\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat v_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_{t+1} = \theta_t - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} .$$

Bias correction: $m_0 = v_0 = 0$, so early averages are biased toward 0. After one step, $m_1 = (1-\beta_1)g_1$, and dividing by $1-\beta_1^1$ recovers $g_1$ exactly. Without correction and with $\beta_1 = 0.9$, $\beta_2 = 0.95$, the first step would be $\frac{0.1\, g}{\sqrt{0.05}\,|g|} = 0.447\,\mathrm{sign}(g)$, i.e. 45% of intended; with $\beta_2 = 0.999$ it would be $0.1/\sqrt{0.001} = 3.16\times$ too large. With correction, step 1 is $\eta\,\mathrm{sign}(g)$.

Interpretation: $\hat m/\sqrt{\hat v}$ is a signal-to-noise ratio per coordinate, bounded roughly by 1 in magnitude. So $\eta$ is approximately the maximum per-coordinate step size, in the units of the parameters. This is why Adam learning rates are "1e-4 to 1e-3" across wildly different models, and why AdamW updates have an RMS of about 0.2 to 0.4 times $\eta$ in LLM training (Moonlight paper's measurement).

LLM settings differ from the paper defaults ($\beta_2 = 0.999$, $\epsilon = 10^{-8}$). Almost every frontier recipe uses $\beta_1 = 0.9$, $\beta_2 = 0.95$. The averaging window of $v$ is about $1/(1-\beta_2)$ steps: 20 steps for 0.95 versus 1000 for 0.999. With a 1000-step memory, if gradients suddenly grow (a rare batch, a growing logit), $\sqrt{\hat v}$ still reflects the old small gradients, the ratio $\hat m/\sqrt{\hat v}$ blows up, and you take a huge step. A 20-step window reacts quickly. $\epsilon$ matters too: OLMo 2 lowered it from $10^{-5}$ to $10^{-8}$ because the smaller value allows larger updates early in training (a large $\epsilon$ damps the step of every coordinate whose $\sqrt{\hat v}$ is small), and its gradient norm settled sooner.

### AdamW and decoupled weight decay

Weight decay pulls weights toward zero, which controls their norm, and therefore the effective learning rate and stability. The classic way is L2 regularization: add $\tfrac{\lambda}{2}\|\theta\|^2$ to the loss, so $\lambda\theta$ is added to the gradient. In SGD this is identical to shrinking weights each step. In Adam it is not: the $\lambda\theta$ term goes through the division by $\sqrt{\hat v}$, so parameters with large gradient history are barely decayed and ones with small gradients are decayed hard. Loshchilov and Hutter (2017) decoupled it:

$$\theta_{t+1} = \theta_t - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\, \theta_t\right).$$

Now every weight shrinks by the same factor $(1 - \eta\lambda)$ per step, independent of its gradient statistics. This is AdamW (in PyTorch, `torch.optim.AdamW`, where the decay is multiplied by the current learning rate as written here).

Two consequences you will use:

- Timescale: with $\eta\lambda = 2.2\times10^{-4} \times 0.1 = 2.2 \times 10^{-5}$ (DeepSeek-V3's peak values), weights "forget" their initial values over about $1/(\eta\lambda) \approx 45{,}000$ steps. The steady-state weight norm is set by a balance between updates and decay, so $\eta$ and $\lambda$ together control the effective step size relative to the weights.
- What to decay: standard practice decays 2D weight matrices only, not biases, normalization gains or (often) embeddings. OLMo 2 turned off weight decay on embeddings because it shrank them until early-layer gradients became large and unstable.

### A minimal AdamW in PyTorch

```python
import torch

@torch.no_grad()
def adamw_step(p, g, m, v, t, lr=3e-4, b1=0.9, b2=0.95, eps=1e-8, wd=0.1):
    """One AdamW step on tensor p with gradient g; m, v are state; t starts at 1."""
    m.mul_(b1).add_(g, alpha=1 - b1)            # first moment
    v.mul_(b2).addcmul_(g, g, value=1 - b2)     # second moment
    m_hat = m / (1 - b1 ** t)                   # bias correction
    v_hat = v / (1 - b2 ** t)
    p.mul_(1 - lr * wd)                         # decoupled weight decay
    p.add_(m_hat / (v_hat.sqrt() + eps), alpha=-lr)

# check against PyTorch
torch.manual_seed(0)
p1 = torch.randn(4, 3); p2 = p1.clone().requires_grad_()
opt = torch.optim.AdamW([p2], lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
m, v = torch.zeros_like(p1), torch.zeros_like(p1)
for t in range(1, 6):
    g = torch.randn(4, 3)
    adamw_step(p1, g, m, v, t)
    p2.grad = g.clone(); opt.step()
assert torch.allclose(p1, p2.detach(), atol=1e-6)
```

## Learning-rate schedules

A fixed learning rate is a compromise: large is fast but noisy (you bounce around the valley floor), small is precise but slow. Schedules use a large rate when far from good solutions and a small one at the end to settle.

### Warmup

Every LLM recipe starts with warmup: the learning rate rises linearly from 0 (or a small value) to the peak $\eta_{\max}$ over $W$ steps. Reasons:

- At initialization Adam's second-moment estimate is built from very few gradients, and early gradients are large and change fast; full-size steps then are erratic.
- Early training passes through high-curvature regions; a small $\eta$ lets the sharpness settle before you apply the peak rate (edge-of-stability view).
- With pre-norm transformers warmup is less critical than with the original post-norm design (Xiong et al., 2020), but it is still universal.

Typical $W$ is a few hundred to a few thousand steps: Llama 3 405B used 8,000 steps (about 64B tokens, since its batch doubled from 4M to 8M tokens after only 252M tokens), DeepSeek-V3 2K steps, OLMo 2 and SmolLM3 2,000 steps, Kimi K2 500 steps.

### Cosine and linear decay

After warmup, cosine decay over $T$ steps:

$$\eta_t = \eta_{\min} + \tfrac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\frac{\pi\, t}{T}\right),$$

with $t$ counted from the end of warmup. It stays near the peak for a while, falls fastest in the middle, and flattens at $\eta_{\min}$, usually 10% of the peak (Chinchilla, OLMo 2) or less (Llama 3 decayed to 1%). Linear decay to zero is the other common choice and often matches or beats cosine at the same length.

The big drawback of both: the schedule depends on $T$, the total length, which must be fixed in advance. To compare model sizes or data amounts you need one full run per budget, and you cannot extend a finished run without re-warming.

### Warmup-stable-decay (WSD)

WSD (popularized by MiniCPM, 2024; also called trapezoidal or "constant + cooldown") splits training into three phases:

1. Warmup to $\eta_{\max}$.
2. Stable: hold $\eta_{\max}$ constant for most of training.
3. Decay ("cooldown"): drop to near zero over the last 10-20% of steps, often linearly or with a $1 - \sqrt{x}$ shape.

The loss during the stable phase is higher than cosine's at the same step, then plunges during the decay, and ends at or slightly below cosine's final loss (Hägele et al., 2024). The river-valley picture explains it: at high $\eta$ you make fast progress along the river while oscillating across the walls; decaying removes the oscillation and "reveals" the progress already made.

Why frontier labs like WSD:

- Any checkpoint from the stable phase can be decayed to produce a finished model, so one long run yields models for many token budgets. Scaling-law fits become cheap (M12).
- You can extend training without restarting: keep the stable phase going.
- The decay phase is a natural place to switch the data mixture to high-quality data, which is mid-training/annealing (M14).

WSD is not universal. GLM-4.5 (2025) kept cosine decay because WSD models scored worse on general benchmarks in their early tests, which they read as underfitting during the stable phase. Kimi K3 (2026) also went back to cosine: in its scaling-law runs cosine decay reached a lower final loss than WSD. DeepSeek-V4 (2026) uses a hybrid: 2,000 warmup steps, a long hold at the peak, then a cosine (not linear) decay to 10% of the peak near the end.

### Worked example: a schedule for a 32B run

Plan: 32B dense model, 15T tokens, 16M-token batches (constant, for simplicity), AdamW with $\eta_{\max} = 3 \times 10^{-4}$.

- Steps: $15 \times 10^{12} / 16 \times 10^{6} = 937{,}500$ steps.
- Warmup: 2,000 steps = 32B tokens (0.2% of training).
- Stable at $3 \times 10^{-4}$ until 85% of steps (step 796,875 = 12.75T tokens).
- Decay linearly to $3 \times 10^{-6}$ over the last 140,625 steps (2.25T tokens), with the data mix shifted to high-quality and long-context data in that window (M14).

With cosine instead and $\eta_{\min} = 3 \times 10^{-5}$: at the halfway point $\eta = 3\times10^{-5} + 0.5 \times 2.7\times10^{-4} \times (1 + \cos\frac{\pi}{2}) = 1.65 \times 10^{-4}$; at 90%, $3.66 \times 10^{-5}$.

```python
import math

def wsd(step: int, total: int, peak: float, warmup: int = 2000, decay_frac: float = 0.15, final: float = 0.01) -> float:
    decay_start = int(total * (1 - decay_frac))
    if step < warmup:
        return peak * step / warmup
    if step < decay_start:
        return peak
    frac = (step - decay_start) / (total - decay_start)
    return peak * (1 - frac * (1 - final))     # linear from peak to final*peak

total = 937_500
print([f"{wsd(s, total, 3e-4):.2e}" for s in (1000, 400_000, 870_000, 937_500)])
# ['1.50e-04', '3.00e-04', '1.46e-04', '3.00e-06']
```

## Stability: clipping, loss spikes and optimizer memory

### Gradient clipping

Global-norm clipping rescales the whole gradient (all parameters together) when its L2 norm exceeds a threshold $c$:

$$g \leftarrow g \cdot \min\!\left(1, \frac{c}{\|g\|_2}\right).$$

Direction is preserved; only the length is capped. Example: gradient $(3, 4)$ has norm 5; with $c = 1$ it becomes $(0.6, 0.8)$. Nearly every LLM recipe uses $c = 1.0$ (DeepSeek-V3, OLMo 2, SmolLM3). In PyTorch: `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`, called after `backward()` and before `optimizer.step()`, and after unscaling if you use fp16 loss scaling. With Adam, clipping matters less than with SGD for the step size (Adam normalizes), but it still limits how much one bad batch pollutes $m$ and $v$. Log the pre-clip norm every step: it is the best early-warning signal you have.

### Loss spikes

A loss spike is a sudden jump in training loss, sometimes recovering in a few hundred steps, sometimes diverging. They become more frequent as models get larger. Mechanisms seen in practice:

- Curvature growth crossing the stability edge (worked example above). A common source is attention logits growing without bound as query and key weights grow: softmax saturates, gradients become sharp. Kimi K2's team saw maximum attention logits exceed 1000 in a mid-scale Muon run without a fix.
- Stale second moments in Adam: a sudden large gradient in a coordinate whose $v$ is small causes a huge step (mitigated by $\beta_2 = 0.95$).
- Shrinking embeddings or norms (OLMo 2's embedding weight-decay issue), bad initialization scales.
- Data: OLMo 2 found that batches with long repeated n-gram sequences often preceded spikes, and filtered them.

Fixes, in rough order of preference: architectural (QK-norm, z-loss and careful norms; M10), optimizer (lower peak LR, $\beta_2 = 0.95$, clipping, QK-Clip), data (filter repetitive junk), and operational (roll back to a checkpoint before the spike and skip the offending batches). DeepSeek-V3 reported no irrecoverable spikes and no rollbacks; Llama 3 reported few spikes and no interventions; Kimi K2 reported zero spikes over 15.5T tokens.

### Optimizer state memory

For mixed-precision training with Adam, each parameter needs:

| Item | Bytes |
|---|---|
| bf16 weights (used in forward/backward) | 2 |
| bf16 gradients | 2 |
| fp32 master weights | 4 |
| fp32 Adam $m$ | 4 |
| fp32 Adam $v$ | 4 |
| Total | 16 |

For a 32B model: $32 \times 10^9 \times 16 = 512$ GB (477 GiB), before a single activation is stored. A whole 8×H100 node has 640 GB of GPU memory, so the optimizer state alone needs most of a node; this is why ZeRO/FSDP sharding exists (M13). Variants: DeepSeek-V3 kept $m$ and $v$ in bf16 (saves 4 bytes/param, 12 total). Optimizers with one state buffer (Muon, Lion, SGD-momentum) save 4 bytes per parameter: about 12 bytes, or 384 GB for 32B. For an MoE model, count total parameters, not active ones: every expert has optimizer state even though each token uses only a few experts.

## Frontier optimizers

AdamW treats each parameter as an independent scalar. But most parameters in an LLM live in matrices, and a matrix update has structure: its singular values. The new optimizers exploit that.

### Muon: orthogonalized momentum

Muon (Keller Jordan and collaborators, Dec 2024) takes the SGD-momentum update for each 2D weight matrix and replaces it with the nearest semi-orthogonal matrix:

$$M_t = \mu M_{t-1} + G_t, \qquad O_t = \mathrm{Orth}(M_t) = UV^\top \text{ where } M_t = U\Sigma V^\top, \qquad W_{t+1} = W_t - \eta\, O_t .$$

(In practice with Nesterov: orthogonalize $G_t + \mu M_t$.) Orthogonalization sets every singular value of the update to 1, keeping its singular directions.

Why this is a good idea. Empirically, gradient and momentum matrices of transformers are nearly low-rank: a few directions dominate and the update barely moves the rest. Setting all singular values to 1 boosts the rare directions that are also useful. The principled derivation (Bernstein and Newhouse, 2024): gradient descent is steepest descent under the Euclidean norm (M01). If instead we measure the size of a matrix update by its spectral norm $\|\Delta W\|_{\text{op}}$ (the largest amount it can stretch any input vector, which is what controls how much a layer's output can change), steepest descent is

$$\arg\min_{\|\Delta W\|_{\text{op}} \le \eta} \langle G, \Delta W\rangle = -\eta\, UV^\top,$$

because $\langle G, \Delta W\rangle = \mathrm{tr}(G^\top \Delta W) \ge -\|G\|_{*}\,\|\Delta W\|_{\text{op}}$ (the nuclear norm $\|G\|_* = \sum_i \sigma_i$ is the dual of the spectral norm), with equality at $\Delta W = -\eta UV^\top$. Muon is steepest descent with momentum under the spectral norm.

Computing $UV^\top$ with an SVD is too slow on GPUs. Muon uses a Newton-Schulz iteration: an odd matrix polynomial $X \leftarrow aX + b(XX^\top)X + c(XX^\top)^2X$ that acts on each singular value as $\sigma \leftarrow a\sigma + b\sigma^3 + c\sigma^5$, pushing all of them toward 1 using only matmuls (which run well in bf16). After normalizing so $\sigma \le 1$, five iterations with tuned coefficients $(a, b, c) = (3.4445, -4.7750, 2.0315)$ do not land exactly on 1: they spread around it (about 0.7 to 1.15 in the example below). That turns out to work as well as exact orthogonalization.

```python
import torch

def newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximately orthogonalize G (set its singular values near 1)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transpose = X.size(0) > X.size(1)
    if transpose:
        X = X.T                                  # iterate on the smaller Gram matrix
    X = X / (X.norm() + eps)                     # Frobenius norm >= spectral norm, so sigma <= 1
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return (X.T if transpose else X).to(G.dtype)

torch.manual_seed(0)
G = torch.randn(256, 1024)
print(torch.linalg.svdvals(newton_schulz5(G))[[0, 127, 255]])  # tensor([1.1459, 0.9559, 0.6834]): near 1, not exactly 1
```

Practical rules:

- Muon only for 2D hidden-layer matrices (attention and MLP weights). Embeddings, the output head, norms and biases use AdamW. PyTorch now ships `torch.optim.Muon` with the same restriction (defaults: momentum 0.95, Nesterov, 5 Newton-Schulz steps, weight decay 0.1; pass `adjust_lr_fn="match_rms_adamw"` for the Moonlight RMS matching described below).
- Overhead: the Newton-Schulz FLOPs are at most $T m / B$ relative to the forward/backward, for $T$ iterations, model width $m$ and batch $B$ tokens. For width 5,120, $T = 5$ and a 16M-token batch: $5 \times 5120 / 16.8\text{M} \approx 0.15\%$.
- Memory: one momentum buffer instead of Adam's two.
- Distributed cost: orthogonalization needs the whole matrix (or a large block), not a shard, which complicates ZeRO/FSDP sharding; Moonlight's distributed Muon gathers matrices for the Newton-Schulz step at a modest extra communication cost.

### Shampoo and SOAP

Shampoo (Gupta, Koren and Singer, 2018) is a full-matrix preconditioner made affordable by using one factor per side of a weight matrix $G \in \mathbb{R}^{m \times n}$:

$$L_t = L_{t-1} + G_tG_t^\top \;(m\times m), \qquad R_t = R_{t-1} + G_t^\top G_t \;(n\times n), \qquad W_{t+1} = W_t - \eta\, L_t^{-1/4}\, G_t\, R_t^{-1/4} .$$

Connection to Muon: drop the accumulation (use only the current $G = U\Sigma V^\top$). Then $L^{-1/4} = U\Sigma^{-1/2}U^\top$ and $R^{-1/4} = V\Sigma^{-1/2}V^\top$, so $L^{-1/4}GR^{-1/4} = U\Sigma^{-1/2}\Sigma\Sigma^{-1/2}V^\top = UV^\top$. Shampoo without memory is Muon; Muon is a momentum-based, inverse-root-free shortcut to Shampoo's direction.

Costs: storing $L$ and $R$ and computing inverse fourth roots (eigendecompositions) every few steps. For a $5120 \times 25600$ MLP matrix (131M parameters), $L$ and $R$ would hold $5120^2 + 25600^2 = 682$M numbers, 5× the parameter count, so real implementations split matrices into blocks (for example $1024 \times 1024$) and refresh roots only every $k$ steps. Meta's Distributed Shampoo won the external-tuning track of the first AlgoPerf training-algorithms competition (results published at ICLR 2025), with roughly 28-30% faster training than the baseline: evidence that non-diagonal preconditioning can beat Adam-style methods on wall-clock time, not just step count.

SOAP (Vyas et al., 2024) runs Adam in Shampoo's eigenbasis: rotate the gradient into the eigenvectors of $L$ and $R$, apply an Adam update there, rotate back. Updating the second moment in the current basis makes it robust to refreshing the eigendecomposition rarely. On 360M and 660M language models in the large-batch regime it reported over 40% fewer iterations and over 35% less wall-clock time than AdamW.

### Lion

Lion (Chen et al., 2023) was found by symbolic program search:

$$c_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad \theta_{t+1} = \theta_t - \eta\,\big(\mathrm{sign}(c_t) + \lambda\theta_t\big), \qquad m_t = \beta_2 m_{t-1} + (1 - \beta_2) g_t,$$

with $\beta_1 = 0.9$, $\beta_2 = 0.99$. Every coordinate moves by exactly $\pm\eta$ (plus decay): a sign update with momentum. It keeps one state buffer (saving memory vs Adam), and because sign updates have a larger norm than Adam's, it needs a learning rate typically 3-10× smaller and weight decay 3-10× larger than AdamW. Lion is element-wise like Adam, so it does not use matrix structure. It gained some use, but it has not displaced AdamW in published frontier LLM recipes.

### Muon at scale: Moonlight and Kimi K2 MuonClip

Moonlight (Moonshot AI, Feb 2025) made two changes to scale Muon:

1. Add AdamW-style decoupled weight decay: $W_t = W_{t-1} - \eta(O_t + \lambda W_{t-1})$. Without it, weights and layer outputs grew too large in long runs.
2. Match AdamW's update RMS. A full-rank orthogonal $A \times B$ matrix has RMS entry $1/\sqrt{\max(A, B)}$ (its squared Frobenius norm is $\min(A,B)$, divided by $AB$ entries), so update size would depend on matrix shape. Moonlight scales the update to $0.2 \cdot O_t \cdot \sqrt{\max(A,B)}$, giving RMS 0.2, inside AdamW's typical 0.2-0.4. Now Muon can reuse AdamW's learning rate and weight decay.

With these, Moonlight (a 3B-active/16B-total MoE trained on 5.7T tokens) reported about 2× the computational efficiency of AdamW in compute-optimal scaling-law experiments.

Kimi K2 (Moonshot AI, July 2025; 1T total, 32B active parameters, 15.5T tokens) found a new failure at scale: with Muon, attention logits grew explosively. In a 9B-active/53B-total test run, the maximum attention logit "quickly exceeded 1000", leading to spikes and occasional divergence. Their fix, QK-Clip, combined with Muon is MuonClip:

- For each attention head $h$, track the maximum pre-softmax logit over the batch, $S^h_{\max} = \frac{1}{\sqrt{d}}\max_{i,j} q_i^h \cdot k_j^h$.
- After each optimizer step, if $S^h_{\max} > \tau$ (they used $\tau = 100$), compute $\gamma_h = \tau / S^h_{\max}$ and multiply that head's query and key projection weights by $\sqrt{\gamma_h}$ each, so the logit (a product of $q$ and $k$) shrinks by $\gamma_h$. (For MLA, the shared rotary key is left alone and the head-specific rotary query is scaled by $\gamma_h$.)
- It does not touch the forward or backward pass of the current step; it is a weight rescale that caps the source of the instability, per head, only where needed.

Result: 15.5T tokens with zero loss spikes. Kimi K2's other settings: WSD schedule (500-step warmup, $2 \times 10^{-4}$ for 10T tokens, cosine decay to $2 \times 10^{-5}$ over 5.5T), weight decay 0.1, 67M-token global batch, update RMS matched to 0.2 as in Moonlight.

### Muon in production (2026)

Within 18 months of Kimi K2, Muon became the default optimizer for the matrix weights of most open frontier models: DeepSeek-V4 (Apr 2026), GLM-5 (Feb 2026), Kimi K3 (Jul 2026) and Qwen's Qwen3.8-Next/Qwen4 (Aug-Dec 2026). The reports agree on a recipe, and each adds one refinement.

Which parameters get Muon. Only weights that act as linear maps on hidden states: attention Q/K/V/output projections and expert/MLP matrices. AdamW stays on the input embedding, the output head, RMSNorm gains and small gate or bias vectors, and in Qwen's recipe also on the MoE router. DeepSeek-V4 keeps AdamW for the embedding, the prediction head, RMSNorm weights and the static biases and gating factors of its widened residual stream (mHC), and states that all other modules use Muon. Qwen tried Muon on the MoE router and found it destabilized early training. Their explanation: each router output is an independent expert score, so there is no shared matrix structure for orthogonalization to exploit.

Split fused and multi-head matrices before orthogonalizing. Code often stores Q, K and V (or SwiGLU's gate and up projections) as one fused matrix. Orthogonalizing the fused matrix mixes singular directions of unrelated operators and computes the RMS scale from the wrong shape, so Qwen splits the fused gradient, runs Newton-Schulz on each part, and stitches the results back: SwiGLU's input matrix into its gate and up halves, and the QKV projection down to per-head blocks. GLM-5's "Muon Split" and Kimi K3's "Per-Head Muon" also orthogonalize each attention head's block separately. Otherwise heads with large gradients dominate the shared update and small heads get under-normalized updates. GLM-5 reports that Muon Split let MLA match GQA quality and kept attention logits stable without any clipping.

Update-RMS matching, with a lab-specific constant. Every report rescales the orthogonalized update to a fixed RMS so AdamW learning rates carry over: 0.2 in Moonlight, Kimi K2, GLM-4.5 and Qwen; 0.18 in DeepSeek-V4 (with momentum 0.95, Nesterov, weight decay 0.1).

More Newton-Schulz steps, and steps that converge. Five quintic steps leave singular values spread from about 0.7 to 1.15 (see the snippet above). Production runs spend a little more compute to get closer to exact orthogonalization. DeepSeek-V4 runs a hybrid schedule: 8 steps with the usual $(3.4445, -4.7750, 2.0315)$, then 2 steps with $(2, -1.5, 0.5)$. The second polynomial $2\sigma - 1.5\sigma^3 + 0.5\sigma^5$ has $p(1) = 1$ and $p'(1) = 0$, so it pulls every singular value near 1 onto 1 quadratically fast. Qwen uses 8 steps with per-step coefficients from the Polar Express method (Amsel et al., 2025) and reports fewer gradient-norm spikes under stress tests.

```python
import torch

def newton_schulz(G: torch.Tensor, coeffs: list[tuple[float, float, float]]) -> torch.Tensor:
    X = G / G.norm()                                     # fp32 here to isolate the math
    for a, b, c in coeffs:
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X

torch.manual_seed(0)
G = torch.randn(256, 1024)
fast, polish = (3.4445, -4.7750, 2.0315), (2.0, -1.5, 0.5)
for name, sched in [("5 fast", [fast] * 5), ("8 fast + 2 polish (V4)", [fast] * 8 + [polish] * 2)]:
    s = torch.linalg.svdvals(newton_schulz(G, sched))
    print(name, round(s.min().item(), 3), round(s.max().item(), 3))
# 5 fast 0.682 1.134
# 8 fast + 2 polish (V4) 1.0 1.001
```

QK-Clip only when queries and keys are not normalized. MuonClip exists because Kimi K2's MLA could not use QK-norm. DeepSeek-V4 applies RMSNorm to its queries and compressed KV entries and states it does not need QK-Clip; GLM-5 gets the same effect from Muon Split. Kimi K3 keeps K2's weight clipping alongside Per-Head Muon. If your 32B design uses QK-norm (as most dense designs now do, M10), you can likely skip QK-Clip, but still log max attention logits.

Refit learning rate and batch size when you switch. Qwen reports that Muon plus their new architecture moved the optimal learning rate and batch size upward, so a recipe tuned for AdamW became suboptimal. Run the small-scale LR and batch sweeps again (M12); do not copy AdamW values blindly, even with RMS matching.

Systems cost. Newton-Schulz FLOPs depend on matrix shape, not parameter count, and need the full (or per-head) matrix. Qwen partitions the data-parallel gradient buffer by estimated orthogonalization cost and captures the many small Newton-Schulz kernels in a CUDA graph; DeepSeek-V4 uses a hybrid ZeRO scheme for Muon. M13 covers the sharding details.

Not everyone switched: Mistral Large 4 (2026, 1T total parameters) pretrained with AdamW, using unusually high coupled betas $(\beta_1, \beta_2) = (0.975, 0.975)$, which it reports gave moderate gains over the usual (0.9, 0.95). (It does use Muon in its RL stage.)

### How much do new optimizers really buy?

Wen et al. (2025, "Fantastic Pretraining Optimizers and Where to Find Them") compared ten optimizers from 0.1B to 1.2B parameters at 1-8× Chinchilla data with careful per-optimizer tuning. The matrix-based ones (Muon, SOAP) were fastest, but the speedup over well-tuned AdamW fell from 1.4× at 0.1B to about 1.1× at 1.2B. Earlier 1.4-2× claims were often against under-tuned baselines. Meanwhile Essential AI reported that Muon keeps its data efficiency at very large batch sizes better than AdamW, widening the compute-time Pareto frontier, on models up to 4B. The honest summary for a 32B build in December 2026: Muon for hidden matrices (with weight decay, RMS matching, split/per-head orthogonalization, 8-10 Newton-Schulz steps, and QK-norm or QK-Clip) plus AdamW for everything else is now the mainstream frontier recipe, proven on models up to 2.8T total parameters (Kimi K3). Expect a modest gain (closer to 1.1x than 2x once baselines are tuned), paid for with extra engineering for sharded training. AdamW alone remains a fully valid, simpler choice (Mistral Large 4).

## How frontier labs do it

| Model (year) | Optimizer | Key settings (as reported) |
|---|---|---|
| Llama 3 405B (2024) | AdamW | Peak LR $8 \times 10^{-5}$, 8,000 warmup steps, cosine to $8 \times 10^{-7}$ over 1.2M steps; batch 4M → 8M → 16M tokens; final 40M tokens linear anneal to 0 with checkpoint averaging |
| DeepSeek-V3 (2024) | AdamW | $\beta = (0.9, 0.95)$, wd 0.1, clip 1.0; warmup 2K steps to $2.2\times10^{-4}$, constant to 10T tokens, cosine to $2.2 \times 10^{-5}$ over 4.3T, then low constant LRs for the last 500B; batch 3,072 → 15,360 sequences; $m, v$ in bf16 |
| OLMo 2 (2024) | AdamW | $\epsilon = 10^{-8}$, clip 1.0, no wd on embeddings; 2,000 warmup steps, cosine to 10% of peak, then linear decay to 0 during mid-training |
| SmolLM3 3B (2025) | AdamW | $\beta = (0.9, 0.95)$, wd 0.1, clip 1, peak $2 \times 10^{-4}$; WSD with 2,000 warmup steps and linear decay to 0 over the last 10%; 2.36M-token batch |
| Moonlight 16B MoE (2025) | Muon + AdamW | Weight decay and update RMS 0.2; reported ~2× compute efficiency vs AdamW |
| Kimi K2 1T MoE (2025) | MuonClip | QK-Clip $\tau = 100$; WSD $2\times10^{-4}$ → $2\times10^{-5}$; wd 0.1; 67M-token batch; zero loss spikes over 15.5T tokens |
| GLM-4.5 355B MoE (2025) | Muon (all but embeddings, biases, RMSNorm weights) | 5 Newton-Schulz steps, momentum 0.95, update RMS 0.2; cosine (chosen over WSD) $2.5\times10^{-4}$ → $2.5\times10^{-5}$; batch 16M → 64M tokens over first 500B; wd 0.1 |
| GLM-5 744B MoE ([Feb 2026](https://arxiv.org/abs/2602.15763)) | Muon with Muon Split | Per-head orthogonalization of MLA up-projections; attention logits stable without clipping |
| DeepSeek-V4 Flash 284B / Pro 1.6T MoE ([Apr 2026](https://arxiv.org/abs/2606.19348)) | Muon + AdamW | Muon: momentum 0.95, Nesterov, wd 0.1, update RMS 0.18, Newton-Schulz 8 + 2 polish steps, no QK-Clip (RMSNorm on q and KV). AdamW ($\beta = (0.9, 0.95)$, $\epsilon = 10^{-20}$, wd 0.1) on embedding, head, RMSNorm, residual-mixing gates. 2,000 warmup steps, hold at $2.7\times10^{-4}$ (Flash) / $2.0\times10^{-4}$ (Pro), cosine to 10% of peak |
| Kimi K3 2.8T MoE ([Jul 2026](https://arxiv.org/abs/2607.24653)) | Per-Head Muon + K2 weight clipping | Q/K/V momentum orthogonalized per head; cosine schedule with 1% linear warmup; wd 0.1 |
| Qwen3.8-Flash-Next 125B MoE ([Aug 2026](https://github.com/QwenLM/Qwen4)) | Muon + AdamW | 8 Polar Express Newton-Schulz steps, update RMS 0.2, fused matrices split; router, embeddings, head on AdamW; no batch-size warmup |
| Mistral Large 4 1T MoE ([2026](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B)) | AdamW | $\beta = (0.975, 0.975)$; staged batch ramp-up with LR retuned per stage |

Patterns to copy: weight decay 0.1 on matrices only, clip at 1.0, warmup, and a schedule that holds the peak and ends with a decay phase on the best data (WSD, or hold-then-cosine as in DeepSeek-V4 and Kimi K2). For AdamW parameters $\beta_2 = 0.95$ is still the norm. Muon moved from a speedrun curiosity (Dec 2024) to the default for hidden matrices in DeepSeek, Kimi, GLM and Qwen models within 18 months. Batch-size ramps are now recipe-dependent (Mistral ramps; Qwen found it unnecessary), so measure rather than copy.

## Common mistakes and misconceptions

- "Adam's learning rate is like SGD's: multiply it by the gradient size" → Adam normalizes per coordinate; $\eta$ is roughly the per-coordinate step size, independent of gradient scale.
- "Weight decay in Adam = L2 regularization" → L2 gets divided by $\sqrt{\hat v}$ and becomes uneven; AdamW decouples it so all weights shrink by $(1-\eta\lambda)$ per step.
- "Bigger batch is always better if I scale the LR linearly" → past the critical batch size, returns vanish; for Adam the rule is closer to $\sqrt{B}$ than linear.
- "Warmup is a historical leftover" → every frontier recipe still warms up; early Adam statistics and high early curvature make full-size first steps unsafe.
- "The cosine schedule is optimal and fixed by tradition" → WSD matches it, lets you branch decayed checkpoints from one run, and makes the decay phase a mid-training slot.
- "Gradient clipping fixes loss spikes" → it caps one step's damage; spikes come from growing curvature (logits, norms), stale Adam statistics and bad data, which need architectural, optimizer or data fixes.
- "Muon replaces AdamW everywhere" → Muon is for 2D hidden matrices; embeddings, output head, norms and biases still use AdamW, and at scale Muon needs weight decay, RMS matching and logit control.
- "Optimizer memory scales with active parameters in MoE" → every expert has its own optimizer state; count total parameters.

## Read more

- [Adam: A Method for Stochastic Optimization (Kingma and Ba, 2014)](https://arxiv.org/abs/1412.6980) — the original update and bias correction.
- [Decoupled Weight Decay Regularization (Loshchilov and Hutter, 2017)](https://arxiv.org/abs/1711.05101) — why AdamW, not Adam + L2.
- [Why Momentum Really Works (Goh, Distill 2017)](https://distill.pub/2017/momentum/) — interactive analysis of momentum on quadratics.
- [An Empirical Model of Large-Batch Training (McCandlish et al., 2018)](https://arxiv.org/abs/1812.06162) — the gradient noise scale and critical batch size.
- [On the SDEs and Scaling Rules for Adaptive Gradient Algorithms (Malladi et al., 2022)](https://arxiv.org/abs/2205.10287) — the square-root LR rule for Adam.
- [Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations (Hägele et al., 2024)](https://arxiv.org/abs/2405.18392) — constant LR + cooldown matches cosine.
- [Understanding Warmup-Stable-Decay Learning Rates: A River Valley Perspective (Wen et al., 2024)](https://arxiv.org/abs/2410.05192) — why WSD's loss plunges during decay.
- [Muon: An optimizer for hidden layers in neural networks (Keller Jordan, 2024)](https://kellerjordan.github.io/posts/muon/) — the original write-up, code and overhead analysis.
- [Muon is Scalable for LLM Training (Moonshot AI, 2025)](https://arxiv.org/abs/2502.16982) — weight decay and RMS matching; Moonlight.
- [Kimi K2: Open Agentic Intelligence (2025)](https://arxiv.org/abs/2507.20534) — MuonClip and QK-Clip at 1T parameters.
- [Fantastic Pretraining Optimizers and Where to Find Them (Wen et al., 2025)](https://arxiv.org/abs/2509.02046) — a careful, sobering benchmark of AdamW alternatives.
- [DeepSeek-V4 Technical Report (2026)](https://arxiv.org/abs/2606.19348) — Section 2.4: the full production Muon recipe (parameter split, RMS 0.18, hybrid Newton-Schulz).

## Key terms

- **Learning rate ($\eta$)** — multiplier on the update direction; sets step size.
- **Condition number ($\kappa$)** — ratio of largest to smallest curvature; high $\kappa$ makes plain GD slow.
- **Edge of stability** — regime where the sharpness hovers at $2/\eta$ during training.
- **Minibatch / SGD** — estimating the gradient from a random subset of examples; unbiased with variance $\propto 1/B$.
- **Critical batch size** — batch size beyond which more examples per step stop reducing the number of steps proportionally.
- **Gradient accumulation** — summing gradients over several micro-batches before one optimizer step.
- **Momentum** — exponential running average of gradients used as the update direction.
- **Nesterov momentum** — momentum with a look-ahead gradient correction.
- **RMSProp** — divides each coordinate by a running RMS of its gradient.
- **Adam** — momentum + RMSProp with bias correction.
- **AdamW** — Adam with weight decay applied directly to weights, not through the gradient.
- **Bias correction** — dividing Adam's moments by $1-\beta^t$ to undo zero initialization.
- **Warmup** — linear ramp of the LR from ~0 to the peak at the start of training.
- **Cosine decay** — LR schedule following half a cosine from peak to a minimum.
- **WSD (warmup-stable-decay)** — warmup, long constant phase, short final decay.
- **Gradient clipping** — rescaling the gradient so its global norm is at most a threshold.
- **Loss spike** — sudden jump in training loss, often from curvature crossing the stability limit.
- **Muon** — momentum whose 2D updates are orthogonalized (singular values set to ~1) with Newton-Schulz.
- **Newton-Schulz iteration** — matmul-only polynomial iteration that approximates $UV^\top$.
- **Shampoo** — Kronecker-factored preconditioner $L^{-1/4}GR^{-1/4}$.
- **SOAP** — Adam run in Shampoo's eigenbasis.
- **Lion** — sign-of-momentum optimizer with one state buffer.
- **Update-RMS matching** — rescaling Muon's orthogonalized update to a fixed RMS (0.2 or 0.18) so AdamW learning rates and weight decay carry over.
- **Per-head Muon / Muon Split** — orthogonalizing each attention head's block of Q/K/V momentum separately instead of the whole matrix.
- **QK-Clip / MuonClip** — per-head rescaling of query/key weights when max attention logit exceeds $\tau$; Muon + QK-Clip.
