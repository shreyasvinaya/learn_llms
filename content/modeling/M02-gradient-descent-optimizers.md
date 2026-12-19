# M02 · Gradient Descent and Optimizers

> A 32B pretraining run costs millions of dollars of GPU time, and the optimizer, learning rate, schedule and batch size decide whether that money buys a good model, a mediocre one, or a diverged run you must restart from a checkpoint.

## Learning goals

- You can explain gradient descent on a quadratic, derive the stability limit $\eta < 2/h$, and use it to reason about learning rates and loss spikes.
- You can explain why minibatch gradients work, what the critical batch size is, and how learning rate should change with batch size for SGD and Adam.
- You can write the update equations for momentum, Nesterov, RMSProp, Adam and AdamW, and explain bias correction and decoupled weight decay.
- You can design a warmup + cosine, linear or warmup-stable-decay (WSD) schedule and explain why WSD became popular for frontier runs.
- You can apply gradient clipping, diagnose loss spikes, and compute optimizer-state memory for a 32B model.
- You can derive Muon as steepest descent under the spectral norm, relate it to Shampoo/SOAP, compare it with Lion, explain Kimi K2's MuonClip, and list the 2026 production Muon recipe and how to judge its gain over AdamW.

## Watch first

- **Core:** [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) — Andrej Karpathy, ~4 h. Jump to the training setup: AdamW betas, weight decay on 2D weights only, clipping at 1.0, warmup + cosine and gradient accumulation.
- [Gradient descent, how neural networks learn | Deep Learning Chapter 2](https://www.youtube.com/watch?v=IHZwWFHWa-w) — 3Blue1Brown, ~21 min. The picture of a loss landscape and the negative gradient as the downhill direction.
- [Adam Optimization Algorithm (C2W2L08)](https://www.youtube.com/watch?v=JXQT_vxqwIs) — Andrew Ng, DeepLearningAI, ~7 min. Adam as momentum + RMSProp, with bias correction; the neighbouring videos cover momentum and RMSProp.
- [This Simple Optimizer Is Revolutionizing How We Train AI | Muon](https://www.youtube.com/watch?v=bO5nvE289ec) — Jia-Bin Huang, ~18 min. Orthogonalization via SVD vs Newton-Schulz, then exploding attention logits and MuonClip.
- [Jeremy Bernstein - Depths of First Order Optimization](https://www.youtube.com/watch?v=4OAiakkmKQs) — Jeremy Bernstein, Cohere, ~48 min. The norm-based steepest-descent view behind Muon; watch after the Muon section.

## Loss landscapes and gradient descent

Intuition: picture the loss $L(\theta)$ as terrain over parameter space; for a 32B model that space has $3.2 \times 10^{10}$ dimensions. You stand somewhere, cannot see the whole map, but can measure the local slope (the gradient, M01). This lesson is about how big a step to take and in which direction.

### The update rule

Gradient descent (GD):

$$\theta_{t+1} = \theta_t - \eta\, \nabla L(\theta_t),$$

where $\theta_t$ are the parameters at step $t$ and $\eta > 0$ is the learning rate (step size). From the first-order expansion $L(\theta - \eta g) \approx L(\theta) - \eta\|g\|^2$, a small enough step always decreases the loss. But the expansion ignores curvature, which punishes large steps.

LLM loss landscapes are not convex, but locally they look like a quadratic bowl with wildly different curvature in different directions: steep "valley walls" and a nearly flat "river" along the valley floor. Wen et al. (2024) call this a river valley: fast progress needs a large step along the river, but a large step makes you bounce between the walls.

### Learning rate intuition from a quadratic

Take one direction with curvature $h > 0$: $L(x) = \tfrac{1}{2} h x^2$, so $\nabla L = hx$. GD gives

$$x_{t+1} = x_t - \eta h x_t = (1 - \eta h)\, x_t \quad\Rightarrow\quad x_t = (1 - \eta h)^t x_0 .$$

- $0 < \eta h < 1$: smooth monotone convergence.
- $\eta h = 1$: jump to the minimum in one step ($\eta = 1/h$ is Newton's step).
- $1 < \eta h < 2$: converges while oscillating across the minimum.
- $\eta h > 2$: $|1 - \eta h| > 1$, so $|x_t|$ grows exponentially. Divergence.

Now take many directions with curvatures (Hessian eigenvalues) from $h_{\min}$ to $h_{\max}$. Stability needs $\eta < 2/h_{\max}$, but progress along the flattest direction is governed by $\eta h_{\min} < 2 h_{\min}/h_{\max}$. The ratio $\kappa = h_{\max}/h_{\min}$ is the condition number. With plain GD the number of steps to converge scales like $\kappa$. Ill-conditioning is the core problem that momentum, adaptive methods and Muon each attack differently.

A real-network twist: Cohen et al. (2021) found that with full-batch GD the sharpness (the top Hessian eigenvalue) rises until it hovers right at $2/\eta$, the "edge of stability", and training keeps making progress there while the loss is non-monotone. Practically: your learning rate sets the final sharpness, and a sudden sharpness increase (for example, growing attention logits) pushes you over the edge into a loss spike.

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

Some noise helps escape sharp regions, but for compute efficiency the question is: how large can $B$ be before extra examples stop helping?

McCandlish et al. (2018) define the gradient noise scale

$$B_{\text{noise}} = \frac{\mathrm{tr}(\Sigma)}{\|G\|^2},$$

the ratio of total gradient variance to squared true-gradient norm $G = \nabla L$. Intuition: at $B \approx B_{\text{noise}}$ the noise in $\hat g$ is about as large as the signal. The critical batch size $B_{\text{crit}}$, where the trade-off below turns over, is close to $B_{\text{noise}}$:

- $B \ll B_{\text{crit}}$: doubling $B$ almost halves the number of steps to reach a given loss. Perfect scaling: same total compute, fewer sequential steps.
- $B \gg B_{\text{crit}}$: doubling $B$ barely reduces the steps. You burn compute on redundant examples.

The noise scale grows as the loss falls (the true gradient $\|G\|$ shrinks while the per-example variance does not), so the useful batch size grows during training. Hence batch-size warmup: Llama 3 405B went 4M → 8M → 16M tokens; DeepSeek-V3 ramped from 3,072 to 15,360 sequences over the first 469B tokens. Zhang et al. (2024) found that critical batch size scales mainly with the amount of training data rather than model size, which is why runs over 15T+ tokens can use 60M+ token batches.

Batch-size warmup is a choice, not a law. Mistral Large 4 (2026) ramps in stages and retunes the learning rate at each stage. Qwen's Qwen3.8-Next report (Aug 2026) found that, with Muon and a more stable architecture, ramping from 6.3M to 25.2M tokens ended no better than using 25.2M from the start and took 18.8% more optimizer steps. The optimal batch size depends on optimizer and architecture, so measure it at small scale.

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

Interpretation: $\hat m/\sqrt{\hat v}$ is a per-coordinate signal-to-noise ratio, roughly bounded by 1 in magnitude. So $\eta$ is approximately the maximum per-coordinate step size. This is why Adam learning rates are "1e-4 to 1e-3" across wildly different models, and why AdamW updates have an RMS of about 0.2 to 0.4 times $\eta$ in LLM training (Moonlight paper's measurement).

LLM settings differ from the paper defaults ($\beta_2 = 0.999$, $\epsilon = 10^{-8}$). Almost every frontier recipe uses $\beta_1 = 0.9$, $\beta_2 = 0.95$. The averaging window of $v$ is about $1/(1-\beta_2)$ steps: 20 steps for 0.95 versus 1000 for 0.999. With a 1000-step memory, if gradients suddenly grow (a rare batch, a growing logit), $\sqrt{\hat v}$ still reflects the old small gradients, the ratio $\hat m/\sqrt{\hat v}$ blows up, and you take a huge step. A 20-step window reacts quickly. $\epsilon$ matters too: OLMo 2 lowered it from $10^{-5}$ to $10^{-8}$, because a large $\epsilon$ damps the step of every coordinate whose $\sqrt{\hat v}$ is small.

### AdamW and decoupled weight decay

Weight decay pulls weights toward zero, which controls their norm, and therefore the effective learning rate and stability. The classic way is L2 regularization: add $\tfrac{\lambda}{2}\|\theta\|^2$ to the loss, so $\lambda\theta$ is added to the gradient. In SGD this is identical to shrinking weights each step. In Adam it is not: the $\lambda\theta$ term goes through the division by $\sqrt{\hat v}$, so parameters with large gradient history are barely decayed and ones with small gradients are decayed hard. Loshchilov and Hutter (2017) decoupled it:

$$\theta_{t+1} = \theta_t - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\, \theta_t\right).$$

Now every weight shrinks by the same factor $(1 - \eta\lambda)$ per step, independent of its gradient statistics. This is AdamW (in PyTorch, `torch.optim.AdamW`, where the decay is multiplied by the current learning rate as written here).

Two consequences:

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

A fixed learning rate is a compromise: large is fast but noisy, small is precise but slow. Schedules start large and end small.

### Warmup

Every LLM recipe starts with warmup: the learning rate rises linearly from 0 (or a small value) to the peak $\eta_{\max}$ over $W$ steps. Reasons:

- At initialization Adam's second-moment estimate is built from very few gradients, and early gradients are large and change fast; full-size steps then are erratic.
- Early training passes through high-curvature regions; a small $\eta$ lets the sharpness settle before you apply the peak rate (edge-of-stability view).
- Pre-norm transformers need warmup less than post-norm ones (Xiong et al., 2020), but it is still universal.

Typical $W$ is a few hundred to a few thousand steps: Llama 3 405B used 8,000, DeepSeek-V3, OLMo 2 and SmolLM3 2,000, Kimi K2 500.

### Cosine and linear decay

After warmup, cosine decay over $T$ steps:

$$\eta_t = \eta_{\min} + \tfrac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\frac{\pi\, t}{T}\right),$$

with $t$ counted from the end of warmup. It stays near the peak for a while, falls fastest in the middle, and flattens at $\eta_{\min}$, usually 10% of the peak (Chinchilla, OLMo 2) or less (Llama 3 decayed to 1%). Linear decay to zero is the other common choice and often matches or beats cosine at the same length.

The drawback of both: the schedule depends on $T$, the total length, which must be fixed in advance. To compare model sizes or data amounts you need one full run per budget, and you cannot extend a finished run without re-warming.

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

WSD is not universal. GLM-4.5 (2025) kept cosine because WSD models scored worse on general benchmarks in early tests; Kimi K3 (2026) found cosine reached a lower final loss in its scaling-law runs; Beam (Nov 2026) also uses cosine. DeepSeek-V4 (2026) uses a hybrid: a long hold at the peak, then a cosine decay to 10% of the peak near the end.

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

Direction is preserved; only the length is capped. Example: gradient $(3, 4)$ has norm 5; with $c = 1$ it becomes $(0.6, 0.8)$. Nearly every LLM recipe uses $c = 1.0$ (DeepSeek-V3, OLMo 2, SmolLM3). In PyTorch: `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` after `backward()` (and after unscaling with fp16 loss scaling), before `optimizer.step()`. Adam already normalizes the step size, but clipping still limits how much one bad batch pollutes $m$ and $v$. Log the pre-clip norm every step: it is the best early warning.

### Loss spikes

A loss spike is a sudden jump in training loss, sometimes recovering in a few hundred steps, sometimes diverging. They become more frequent as models get larger. Mechanisms seen in practice:

- Curvature growth crossing the stability edge (worked example above). A common source is attention logits growing without bound as query and key weights grow: softmax saturates, gradients become sharp.
- Stale second moments in Adam: a sudden large gradient in a coordinate whose $v$ is small causes a huge step (mitigated by $\beta_2 = 0.95$).
- Shrinking embeddings or norms (OLMo 2's embedding weight-decay issue), bad initialization scales.
- Data: OLMo 2 found that batches with long repeated n-gram sequences often preceded spikes, and filtered them.
- Numerics: rare bf16 outliers inside Muon's Newton-Schulz iteration (Step 3.5 Flash, see "Muon in production").

Fixes, in rough order of preference: architectural (QK-norm, z-loss and careful norms; M10), optimizer (lower peak LR, $\beta_2 = 0.95$, clipping, QK-Clip), data (filter repetitive junk), and operational (roll back to a checkpoint before the spike and skip the offending batches; M22 gives the full decision tree). DeepSeek-V3 reported no irrecoverable spikes and no rollbacks; Kimi K2 reported zero spikes over 15.5T tokens. 2026 reports clip more than the weight gradient: MAI Base 2 clips activation gradients at selected places (the benefit grew with scale), and Step 3.5 Flash bounded exploding activations in a few deep MoE experts only by clipping the experts' intermediate activations (weight clipping merely delayed the explosion).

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

For a 32B model: $32 \times 10^9 \times 16 = 512$ GB (477 GiB), before activations. An 8×H100 node has 640 GB, so this alone fills most of a node; hence ZeRO/FSDP sharding (M13). Variants: DeepSeek-V3 kept $m$ and $v$ in bf16 (saves 4 bytes/param, 12 total). Optimizers with one state buffer (Muon, Lion, SGD-momentum) save 4 bytes per parameter: about 12 bytes, or 384 GB for 32B. For an MoE model, count total parameters, not active ones: every expert has optimizer state, used or not.

## Frontier optimizers

AdamW treats each parameter as an independent scalar. But most parameters in an LLM live in matrices, and a matrix update has structure: its singular values. The new optimizers exploit that.

### Muon: orthogonalized momentum

Muon (Keller Jordan and collaborators, Dec 2024) takes the SGD-momentum update for each 2D weight matrix and replaces it with the nearest semi-orthogonal matrix:

$$M_t = \mu M_{t-1} + G_t, \qquad O_t = \mathrm{Orth}(M_t) = UV^\top \text{ where } M_t = U\Sigma V^\top, \qquad W_{t+1} = W_t - \eta\, O_t .$$

(In practice with Nesterov: orthogonalize $G_t + \mu M_t$.) Orthogonalization sets every singular value of the update to 1, keeping its singular directions.

Why this is a good idea. Empirically, gradient and momentum matrices of transformers are nearly low-rank: a few directions dominate and the update barely moves the rest. Setting all singular values to 1 boosts the rare directions that are also useful. The principled derivation (Bernstein and Newhouse, 2024): gradient descent is steepest descent under the Euclidean norm (M01). If instead we measure the size of a matrix update by its spectral norm $\|\Delta W\|_{\text{op}}$ (the most it can stretch any input vector, which bounds how much a layer's output can change), steepest descent is

$$\arg\min_{\|\Delta W\|_{\text{op}} \le \eta} \langle G, \Delta W\rangle = -\eta\, UV^\top,$$

because $\langle G, \Delta W\rangle = \mathrm{tr}(G^\top \Delta W) \ge -\|G\|_{*}\,\|\Delta W\|_{\text{op}}$ (the nuclear norm $\|G\|_* = \sum_i \sigma_i$ is the dual of the spectral norm), with equality at $\Delta W = -\eta UV^\top$. Muon is steepest descent with momentum under the spectral norm.

Computing $UV^\top$ with an SVD is too slow on GPUs. Muon uses a Newton-Schulz iteration: an odd matrix polynomial $X \leftarrow aX + b(XX^\top)X + c(XX^\top)^2X$ that acts on each singular value as $\sigma \leftarrow a\sigma + b\sigma^3 + c\sigma^5$, pushing all of them toward 1 using only matmuls (fast in bf16; precision caveat below). After normalizing so $\sigma \le 1$, five iterations with tuned coefficients $(a, b, c) = (3.4445, -4.7750, 2.0315)$ do not land exactly on 1: they spread around it (about 0.7 to 1.15 in the example below; about 0.68 to 1.2 in general). That turns out to work as well as exact orthogonalization.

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

- Muon only for 2D hidden-layer matrices (attention and MLP weights). Embeddings, the output head, norms and biases use AdamW. PyTorch ships `torch.optim.Muon` with the same restriction (pass `adjust_lr_fn="match_rms_adamw"` for the Moonlight RMS matching described below).
- Overhead: the Newton-Schulz FLOPs are at most $T m / B$ relative to the forward/backward, for $T$ iterations, model width $m$ and batch $B$ tokens. For width 5,120, $T = 5$ and a 16M-token batch: $5 \times 5120 / 16.8\text{M} \approx 0.15\%$.
- Memory: one momentum buffer instead of Adam's two.
- Distributed cost: orthogonalization needs the whole matrix (or a block), not a shard, which complicates ZeRO/FSDP (see "Systems cost" below).

### Shampoo and SOAP

Shampoo (Gupta, Koren and Singer, 2018) is a full-matrix preconditioner made affordable by using one factor per side of a weight matrix $G \in \mathbb{R}^{m \times n}$:

$$L_t = L_{t-1} + G_tG_t^\top \;(m\times m), \qquad R_t = R_{t-1} + G_t^\top G_t \;(n\times n), \qquad W_{t+1} = W_t - \eta\, L_t^{-1/4}\, G_t\, R_t^{-1/4} .$$

Connection to Muon: drop the accumulation (use only the current $G = U\Sigma V^\top$). Then $L^{-1/4} = U\Sigma^{-1/2}U^\top$ and $R^{-1/4} = V\Sigma^{-1/2}V^\top$, so $L^{-1/4}GR^{-1/4} = U\Sigma^{-1/2}\Sigma\Sigma^{-1/2}V^\top = UV^\top$. Shampoo without memory is Muon; Muon is a momentum-based, inverse-root-free shortcut to Shampoo's direction.

Costs: storing $L$ and $R$ and computing inverse fourth roots (eigendecompositions) every few steps. For a $5120 \times 25600$ MLP matrix (131M parameters), $L$ and $R$ would hold $5120^2 + 25600^2 = 682$M numbers, 5× the parameter count, so real implementations split matrices into blocks (for example $1024 \times 1024$) and refresh roots only every $k$ steps. Meta's Distributed Shampoo won the external-tuning track of the first AlgoPerf competition (ICLR 2025), training roughly 28-30% faster than the baseline in wall-clock time.

SOAP (Vyas et al., 2024) runs Adam in Shampoo's eigenbasis: rotate the gradient into the eigenvectors of $L$ and $R$, apply an Adam update there, rotate back. Updating the second moment in the current basis makes it robust to refreshing the eigendecomposition rarely. On 360M and 660M language models in the large-batch regime it reported over 40% fewer iterations and over 35% less wall-clock time than AdamW.

### Lion

Lion (Chen et al., 2023) was found by symbolic program search:

$$c_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad \theta_{t+1} = \theta_t - \eta\,\big(\mathrm{sign}(c_t) + \lambda\theta_t\big), \qquad m_t = \beta_2 m_{t-1} + (1 - \beta_2) g_t,$$

with $\beta_1 = 0.9$, $\beta_2 = 0.99$. Every coordinate moves by exactly $\pm\eta$ (plus decay): a sign update with momentum. It keeps one state buffer (saving memory vs Adam), and because sign updates have a larger norm than Adam's, it needs a learning rate typically 3-10× smaller and weight decay 3-10× larger than AdamW. Lion is element-wise like Adam, so it does not use matrix structure. It has not displaced AdamW in published frontier LLM recipes.

### Muon at scale: Moonlight and Kimi K2 MuonClip

Moonlight (Moonshot AI, Feb 2025) made two changes to scale Muon:

1. Add AdamW-style decoupled weight decay: $W_t = W_{t-1} - \eta(O_t + \lambda W_{t-1})$. Without it, weights and layer outputs grew too large in long runs.
2. Match AdamW's update RMS. A full-rank orthogonal $A \times B$ matrix has RMS entry $1/\sqrt{\max(A, B)}$ (its squared Frobenius norm is $\min(A,B)$, divided by $AB$ entries), so update size would depend on matrix shape. Moonlight scales the update to $0.2 \cdot O_t \cdot \sqrt{\max(A,B)}$, giving RMS 0.2, inside AdamW's typical 0.2-0.4. Now Muon can reuse AdamW's learning rate and weight decay.

With these, Moonlight (a 3B-active/16B-total MoE, 5.7T tokens) reported about 2× AdamW's compute efficiency in scaling-law experiments.

Kimi K2 (Moonshot AI, July 2025; 1T total, 32B active parameters, 15.5T tokens) found a new failure at scale: with Muon, attention logits grew explosively. In a 9B-active/53B-total test run, the maximum attention logit "quickly exceeded 1000", leading to spikes and occasional divergence. Their fix, QK-Clip, combined with Muon is MuonClip:

- For each attention head $h$, track the maximum pre-softmax logit over the batch, $S^h_{\max} = \frac{1}{\sqrt{d}}\max_{i,j} q_i^h \cdot k_j^h$.
- After each optimizer step, if $S^h_{\max} > \tau$ (they used $\tau = 100$), compute $\gamma_h = \tau / S^h_{\max}$ and multiply that head's query and key projection weights by $\sqrt{\gamma_h}$ each, so the logit (a product of $q$ and $k$) shrinks by $\gamma_h$. (For MLA, the shared rotary key is left alone and the head-specific rotary query is scaled by $\gamma_h$.)
- It does not touch the current step's forward or backward pass; it rescales weights to cap the source, per head, only where needed.

Result: zero loss spikes over 15.5T tokens.

### Muon in production (2026)

Within 18 months of Kimi K2, Muon became the default for the matrix weights of most open frontier models: GLM-5 and Step 3.5 Flash (Feb 2026), DeepSeek-V4 (Apr), Kimi K3 (Jul), Qwen3.8-Next/Qwen4 (Aug-Dec) and MiniMax-M4 (Dec 2026). Microsoft's closed MAI Base 2 (2.8T total, Oct 2026) uses it too.

Which parameters get Muon. Only linear maps on hidden states: attention Q/K/V/output and expert/MLP matrices. AdamW stays on the input embedding, the output head, RMSNorm gains and small gate or bias vectors, and in Qwen's and MiMo's recipes also on the MoE router. Qwen found Muon on the router destabilized early training: each router output is an independent expert score, so there is no shared matrix structure for orthogonalization to exploit.

Split fused and multi-head matrices before orthogonalizing. Code often stores Q, K and V (or SwiGLU's gate and up projections) as one fused matrix. Orthogonalizing it mixes singular directions of unrelated operators and computes the RMS scale from the wrong shape, so Qwen splits the fused gradient (gate/up halves, per-head QKV blocks), runs Newton-Schulz on each part, and stitches the results back. GLM-5's "Muon Split" and Kimi K3's "Per-Head Muon" also orthogonalize each attention head's block separately. Otherwise heads with large gradients dominate the shared update and small heads get under-normalized updates. GLM-5 reports that Muon Split let MLA match GQA quality and kept attention logits stable without clipping.

Update-RMS matching, with a lab-specific constant, so AdamW learning rates carry over: about 0.2 in Moonlight, Kimi K2, GLM-4.5, Qwen and MiniMax-M4; 0.18 in DeepSeek-V4.

More Newton-Schulz steps, and steps that converge. Five quintic steps leave singular values spread from about 0.7 to 1.15 (snippet above); production runs spend a little more compute to get closer to 1. DeepSeek-V4 runs a hybrid schedule: 8 steps with the usual $(3.4445, -4.7750, 2.0315)$, then 2 steps with $(2, -1.5, 0.5)$. The second polynomial $2\sigma - 1.5\sigma^3 + 0.5\sigma^5$ has $p(1) = 1$ and $p'(1) = 0$, so it pulls every singular value near 1 onto 1 quadratically fast. Qwen uses 8 steps with per-step coefficients from the Polar Express method (Amsel et al., 2025) and reports fewer gradient-norm spikes under stress tests; MiniMax-M4 runs 10 steps.

Run the iteration in enough precision. Step 3.5 Flash (6 Polar Express steps) hit rare, unrecoverable loss spikes that were non-deterministic: resuming from a nearby checkpoint often avoided them, which suggests numerics. In bf16 the iteration can rarely produce extreme intermediate outliers; casting only the iteration to float16 (3 more mantissa bits) stopped the spikes.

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

QK-Clip only when queries and keys are not normalized. Kimi K2's MLA could not use QK-norm; DeepSeek-V4 normalizes its queries and compressed KV entries and states it does not need QK-Clip; GLM-5 gets the same effect from Muon Split. Kimi K3 keeps K2's clipping alongside Per-Head Muon. With QK-norm (M10) you can likely skip QK-Clip, but still log max attention logits.

Refit learning rate and batch size when you switch. Qwen reports that Muon plus their new architecture moved the optimal learning rate and batch size upward. Rerun the small-scale LR and batch sweeps (M12), even with RMS matching. MAI Base 2 publishes a fitted Muon law: performance is most sensitive to the product of LR and weight decay, and $\eta^*\lambda^* = 17.04/\text{steps}$.

Switching mid-run can work. Xiaomi's MiMo-V2.6 (Sep 2026) pretrained with AdamW, then moved its hidden matrices to a Muon variant ("Muown") for mid-training with no loss spike (earlier work saw such switches hurt quality).

Systems cost. Qwen partitions the data-parallel gradient buffer by estimated orthogonalization cost and CUDA-graphs the many small Newton-Schulz kernels; DeepSeek-V4 uses a hybrid ZeRO scheme. Optimized, Muon took 2.1% (165 ms) of MAI Base 2's iteration time; Dion3 (Aug 2026), a drop-in replacement, claims up to 6× faster optimizer steps at Muon-level loss. M13 covers the sharding details.

Not everyone switched. Mistral Large 4 (2026) pretrained with AdamW, using unusually high betas $(\beta_1, \beta_2) = (0.975, 0.975)$, which it reports gave moderate gains over (0.9, 0.95). Reflection's Beam (Nov 2026, 501B total / 23.4B active) used AdamC (Defazio, 2025): AdamW whose decoupled weight decay follows the square of the LR schedule, reaching zero at the end. It set peak LR $\propto D^{-0.32}$ and weight decay $\propto D^{-0.64}$ in training tokens $D$, and LR $\propto B^{0.5}$ in batch size $B$ (exponents taken from prior work): the square-root rule, in production.

### How much do new optimizers really buy?

Wen et al. (2025, "Fantastic Pretraining Optimizers") compared ten optimizers from 0.1B to 1.2B parameters at 1-8× Chinchilla data, tuning each one. The matrix-based ones (Muon, SOAP) were fastest, but the speedup over well-tuned AdamW fell from 1.4× at 0.1B to about 1.1× at 1.2B. Earlier 2× claims were often against under-tuned baselines.

Two later results qualify this. First, the shrinking gain may be a hyperparameter-transfer artifact. Qiu et al. (Dec 2025, revised Jan 2026) scaled the LR with muP (a parameterization that keeps the optimal LR fixed as width grows, M12) and weight decay as $1/\text{width}$. Then Muon, SOAP and Shampoo kept a near 1.4× speedup over AdamW from 190M to 1.4B parameters; with incorrect scaling the speedup "vanishes rapidly". Second, lower pretraining loss is not the final goal. Li et al. (Nov 2026; nearly 600 pretraining and 29,000 fine-tuning runs, 30M-600M parameters) found that Muon reaches lower pretraining loss, but AdamW wins after fine-tuning once the tokens-per-parameter ratio is high enough, and that crossover falls as models grow: about 320 tokens per parameter at 30M, about 10 at 600M. A 32B model on 15T tokens (about 470 per parameter) is far past both. The evidence is small-scale, but compare optimizers after SFT, not only on pretraining loss.

Summary for a 32B build in December 2026: Muon for hidden matrices (with weight decay, RMS matching, per-head orthogonalization, 8-10 Newton-Schulz steps in adequate precision, and QK-norm or QK-Clip) plus AdamW elsewhere is the mainstream recipe, proven at 2.8T total parameters (Kimi K3, MAI Base 2). Expect 1.1-1.4× depending on how well you transfer hyperparameters, paid for with sharding engineering. AdamW (or AdamC) alone remains a valid, simpler choice (Mistral Large 4, Beam, the fully open K2-Horizon-32B), and O02 makes it the default for a first run: adopt Muon only if it wins your 1B-7B ablations from step 0, judged after SFT.

## How frontier labs do it

| Model (year) | Optimizer | Key settings (as reported) |
|---|---|---|
| Llama 3 405B (2024) | AdamW | Peak $8 \times 10^{-5}$, cosine to $8 \times 10^{-7}$; batch 4M → 16M tokens; final anneal to 0 with checkpoint averaging |
| DeepSeek-V3 (2024) | AdamW | wd 0.1, clip 1.0; $2.2\times10^{-4}$ held to 10T tokens, cosine to $2.2 \times 10^{-5}$; $m, v$ in bf16 |
| OLMo 2 (2024) | AdamW | $\epsilon = 10^{-8}$, no wd on embeddings; cosine to 10% of peak, then linear decay to 0 in mid-training |
| Moonlight 16B MoE (2025) | Muon + AdamW | Weight decay and update RMS 0.2; reported ~2× compute efficiency vs AdamW |
| Kimi K2 1T MoE (2025) | MuonClip | QK-Clip $\tau = 100$; WSD: 500 warmup steps, $2\times10^{-4}$ for 10T tokens, cosine to $2\times10^{-5}$ over 5.5T; wd 0.1; 67M-token batch; zero loss spikes over 15.5T tokens |
| GLM-4.5 355B MoE (2025) | Muon | 5 Newton-Schulz steps, update RMS 0.2; cosine (chosen over WSD) $2.5\times10^{-4}$ → $2.5\times10^{-5}$; batch 16M → 64M tokens; wd 0.1 |
| GLM-5 744B MoE ([Feb 2026](https://arxiv.org/abs/2602.15763)) | Muon with Muon Split | Per-head orthogonalization of MLA up-projections; attention logits stable without clipping |
| Step 3.5 Flash 196B MoE ([Feb 2026](https://arxiv.org/abs/2602.10604)) | Muon | 6 Polar Express steps in float16; wd 0.1, clip 1.0; peak $2.5\times10^{-4}$, cosine to $5\times10^{-5}$ in stage 1; global batch 4,096 → 16,384 |
| DeepSeek-V4 Flash 284B / Pro 1.6T MoE ([Apr 2026](https://arxiv.org/abs/2606.19348)) | Muon + AdamW | Muon: momentum 0.95, wd 0.1, update RMS 0.18, 8 + 2 polish steps, no QK-Clip; AdamW ($\epsilon = 10^{-20}$) elsewhere. Peak $2.7\times10^{-4}$ (Flash) / $2.0\times10^{-4}$ (Pro), cosine to 10% |
| Kimi K3 2.8T MoE ([Jul 2026](https://arxiv.org/abs/2607.24653)) | Per-Head Muon + K2 weight clipping | Q/K/V momentum orthogonalized per head; 1% warmup, cosine; wd 0.1 |
| Qwen3.8-Flash-Next 125B MoE ([Aug 2026](https://github.com/QwenLM/Qwen4)) | Muon + AdamW | 8 Polar Express Newton-Schulz steps, update RMS 0.2, fused matrices split; router, embeddings, head on AdamW; no batch-size warmup |
| MiMo-V2.6 Pro 1.02T MoE ([Sep 2026](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/main/MiMo_V2_6_technical_report.pdf)) | AdamW, then Muown | Hidden matrices switched to Muown at mid-training, no spike; embeddings, LM head, router on AdamW |
| MAI Base 2 2.8T MoE, closed ([Oct 2026](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/)) | Muon | FP32 momentum shards cast to BF16; 2.1% step-time overhead; $\eta^*\lambda^* = 17.04/\text{steps}$; activation-gradient clipping |
| Reflection Beam 501B MoE ([Nov 2026](https://arxiv.org/abs/2611.26358)) | AdamC | Peak $7.6\times10^{-4}$, $\beta = (0.9, 0.857)$, $\epsilon = 10^{-16}$; warmup 0.75% of tokens, cosine to 0.1% of peak; weight decay follows the squared LR schedule |
| MiniMax-M4 2.74T MoE ([Dec 2026](https://arxiv.org/abs/2612.11484)) | Muon + AdamW | 10 Newton-Schulz steps, update RMS about 0.2; AdamW on embeddings, LM head, vision encoder |
| Mistral Large 4 1T MoE ([2026](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B)) | AdamW | $\beta = (0.975, 0.975)$; staged batch ramp-up with LR retuned per stage |

Patterns to copy: weight decay 0.1 on matrices only, clip at 1.0, warmup, and a schedule that holds the peak and ends with a decay phase on the best data (WSD, or hold-then-cosine as in DeepSeek-V4 and Kimi K2). For AdamW parameters $\beta_2 = 0.95$ is still the most common value, but 2026 recipes range from 0.857 (Beam) to 0.975 (Mistral Large 4).

## Common mistakes and misconceptions

- "Adam's learning rate is like SGD's: multiply it by the gradient size" → Adam normalizes per coordinate; $\eta$ is roughly the per-coordinate step size, independent of gradient scale.
- "Weight decay in Adam = L2 regularization" → L2 gets divided by $\sqrt{\hat v}$ and becomes uneven; AdamW decouples it so all weights shrink by $(1-\eta\lambda)$ per step.
- "Bigger batch is always better if I scale the LR linearly" → past the critical batch size, returns vanish; for Adam the rule is closer to $\sqrt{B}$ than linear.
- "Warmup is a historical leftover" → every frontier recipe still warms up; early Adam statistics and high early curvature make full-size first steps unsafe.
- "The cosine schedule is optimal and fixed by tradition" → WSD roughly matches it and lets you branch decayed checkpoints from one run.
- "Gradient clipping fixes loss spikes" → it caps one step's damage; spikes come from growing curvature, stale Adam statistics, numerics and bad data, which need their own fixes.
- "Muon replaces AdamW everywhere, and its lower pretraining loss settles the choice" → Muon is for 2D hidden matrices (AdamW elsewhere), needs weight decay, RMS matching and logit control, and its edge can reverse after fine-tuning; compare after SFT.
- "Optimizer memory scales with active parameters in MoE" → every expert has its own optimizer state; count total parameters.

## Lab

**L20 · Muon, muP and IsoFLOP Scaling** (`labs/l20_muon_mup_scaling/`). You build Muon with Newton-Schulz orthogonalization and race it against AdamW, then run a muP coordinate check and transfer the learning rate across widths. M12 uses the same lab for its IsoFLOP sweep.

```bash
uv run pytest tests/labs/test_l20_muon_mup_scaling.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l20_muon_mup_scaling.py   # your attempt
```

## Read more

- [Adam: A Method for Stochastic Optimization (Kingma and Ba, 2014)](https://arxiv.org/abs/1412.6980) — the original update and bias correction.
- [Decoupled Weight Decay Regularization (Loshchilov and Hutter, 2017)](https://arxiv.org/abs/1711.05101) — why AdamW, not Adam + L2.
- [Why Momentum Really Works (Goh, Distill 2017)](https://distill.pub/2017/momentum/) — interactive analysis of momentum on quadratics.
- [An Empirical Model of Large-Batch Training (McCandlish et al., 2018)](https://arxiv.org/abs/1812.06162) — the gradient noise scale and critical batch size.
- [Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations (Hägele et al., 2024)](https://arxiv.org/abs/2405.18392) — constant LR + cooldown matches cosine.
- [Muon: An optimizer for hidden layers in neural networks (Keller Jordan, 2024)](https://kellerjordan.github.io/posts/muon/) — the original write-up and code.
- [Muon is Scalable for LLM Training (Moonshot AI, 2025)](https://arxiv.org/abs/2502.16982) — weight decay and RMS matching; Moonlight.
- [Kimi K2: Open Agentic Intelligence (2025)](https://arxiv.org/abs/2507.20534) — MuonClip and QK-Clip at 1T parameters.
- [Fantastic Pretraining Optimizers and Where to Find Them (Wen et al., 2025)](https://arxiv.org/abs/2509.02046) — a careful, sobering benchmark of AdamW alternatives.
- [Hyperparameter Transfer Enables Consistent Gains of Matrix-Preconditioned Optimizers Across Scales (Qiu et al., 2025/2026)](https://arxiv.org/abs/2512.05620) — how to transfer LR and weight decay so the gain over AdamW holds.
- [Pretraining Data Scale Reverses the Muon-AdamW Fine-Tuning Gap (Li et al., Nov 2026)](https://arxiv.org/abs/2611.03633) — judge an optimizer after fine-tuning.
- [DeepSeek-V4 Technical Report (2026)](https://arxiv.org/abs/2606.19348) — Section 2.4: a full production Muon recipe.

## Key terms

- **Learning rate ($\eta$)** — step-size multiplier on the update direction.
- **Condition number ($\kappa$)** — ratio of largest to smallest curvature; high $\kappa$ makes plain GD slow.
- **Edge of stability** — regime where the sharpness hovers at $2/\eta$ during training.
- **Minibatch / SGD** — gradient estimated from a random subset; unbiased, variance $\propto 1/B$.
- **Critical batch size** — batch size past which more examples per step stop cutting the step count proportionally.
- **Gradient accumulation** — summing micro-batch gradients before one optimizer step.
- **Momentum** — running average of gradients used as the update direction.
- **Nesterov momentum** — momentum with a look-ahead gradient correction.
- **RMSProp** — divides each coordinate by a running RMS of its gradient.
- **Adam** — momentum + RMSProp with bias correction.
- **AdamW** — Adam with weight decay applied to weights, not through the gradient.
- **Bias correction** — dividing Adam's moments by $1-\beta^t$ to undo zero initialization.
- **Warmup** — linear LR ramp from ~0 to the peak at the start.
- **Cosine decay** — half a cosine from peak LR to a minimum.
- **WSD (warmup-stable-decay)** — warmup, long constant phase, short final decay.
- **Gradient clipping** — rescaling the gradient to cap its global norm.
- **Loss spike** — sudden jump in training loss, often from curvature crossing the stability limit.
- **Muon** — momentum whose 2D updates are orthogonalized (singular values set to ~1) with Newton-Schulz.
- **Newton-Schulz iteration** — matmul-only polynomial iteration that approximates $UV^\top$.
- **Shampoo** — Kronecker-factored preconditioner $L^{-1/4}GR^{-1/4}$.
- **SOAP** — Adam run in Shampoo's eigenbasis.
- **Lion** — sign-of-momentum optimizer with one state buffer.
- **Update-RMS matching** — rescaling Muon's update to a fixed RMS (0.2 or 0.18) so AdamW hyperparameters carry over.
- **Per-head Muon / Muon Split** — orthogonalizing each attention head's Q/K/V momentum block separately.
- **AdamC** — AdamW whose weight decay follows the square of the LR schedule.
- **QK-Clip / MuonClip** — per-head query/key weight rescaling when the max attention logit exceeds $\tau$; Muon + QK-Clip.
