# M01 · Math Toolkit for LLMs

> Every later lesson (attention, optimizers, RL, FP8 training, KV-cache sizing) is written in this math, and most real bugs in a 32B training run are shape bugs, overflow bugs or precision bugs that this lesson teaches you to spot.

## Learning goals

- You can read and write the shapes of every matmul in a transformer layer, use broadcasting on purpose, and express batched products with `einsum`.
- You can compute gradients and Jacobians of small vector functions and chain them, and you can derive the gradient of a linear layer.
- You can explain conditional probability, expectation and categorical sampling as they appear in next-token prediction.
- You can derive the softmax Jacobian, explain why log-softmax uses logsumexp with max-subtraction, and show that the gradient of cross-entropy with respect to the logits is $p - y$.
- You can connect maximum likelihood, negative log-likelihood, cross-entropy, entropy and KL divergence, and say when forward or reverse KL is the right tool.
- You can decode the bit layout of fp32, fp16, bf16, fp8 E4M3 and E5M2, derive their max values, explain why range matters more than precision for pretraining (and when it does not), and explain how block scaling makes fp8 and fp4 usable.

## Watch first

- **Core:** [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lec. 2: Pytorch, Resource Accounting](https://www.youtube.com/watch?v=msHyYioAyNE) — Percy Liang, Stanford Online, ~79 min. Watch the tensor, einops and float-format parts (fp32/fp16/bf16/fp8) and the FLOP counting for matmuls.
- [The spelled-out intro to language modeling: building makemore](https://www.youtube.com/watch?v=PaCmpygFfXo) — Andrej Karpathy, ~118 min. Watch for broadcasting rules in practice, the negative log-likelihood loss and sampling from a categorical distribution with `torch.multinomial`.
- [Matrix multiplication as composition | Chapter 4, Essence of linear algebra](https://www.youtube.com/watch?v=XkY2DOUCWMU) — 3Blue1Brown, ~10 min. The geometric picture of what a weight matrix does to a vector.
- [Cross-entropy: Compression ratios as loss functions | Compression is Intelligence, part 2](https://www.youtube.com/watch?v=GlYgs6v2YfU) — 3Blue1Brown, ~34 min. Why the LLM loss is cross-entropy, and the link between loss in bits and compression.
- [Intuitively Understanding the KL Divergence](https://www.youtube.com/watch?v=SxGYPqCgJWM) — Adian Liusie, ~5 min. A short picture of KL as an expected log-ratio and why it is not symmetric.

## Tensors, shapes and einsum

Intuition: an LLM is a long chain of matrix multiplications with a few cheap element-wise functions between them. If you can track the shape of every tensor, you can read any model code, estimate its compute, and find most bugs before you run anything.

### Vectors, matrices and the matmul shape rule

A vector $x \in \mathbb{R}^d$ is a list of $d$ numbers. In an LLM, one token's hidden state is such a vector; $d$ is the model width ("hidden size"). A matrix $W \in \mathbb{R}^{m \times n}$ has $m$ rows and $n$ columns. A linear layer maps $x \in \mathbb{R}^{n}$ to $y = Wx \in \mathbb{R}^{m}$, where each output is a dot product of one row of $W$ with $x$:

$$y_i = \sum_{j=1}^{n} W_{ij}\, x_j .$$

The shape rule: $(m \times n)\,(n \times p) \to (m \times p)$. The inner dimensions must match and are summed over ("contracted"). In code we store a batch of token vectors as rows, so PyTorch's `nn.Linear` computes $Y = X W^\top$ with $X$ of shape `[tokens, in]` and `weight` of shape `[out, in]`.

Cost: a matmul of $(m \times n)(n \times p)$ does $m p$ dot products of length $n$, each with $n$ multiplies and $n$ adds, so about $2mnp$ floating-point operations (FLOPs). This "2 × product of the three dimensions" rule is the basis of all compute accounting; it gives the famous "about $2N$ FLOPs per token for the forward pass of an $N$-parameter model", because each weight is used in one multiply and one add per token (see M12 for the full $6ND$ training rule).

Geometric view: $W$ rotates, stretches and projects space. Its singular value decomposition (SVD) $W = U \Sigma V^\top$ says every matrix is "rotate ($V^\top$), scale each axis by a singular value $\sigma_i$ ($\Sigma$), rotate again ($U$)". You will meet the SVD again in M02, where the Muon optimizer sets all $\sigma_i$ of an update to 1.

### Broadcasting

Broadcasting lets you combine tensors of different shapes without copying data. PyTorch (and NumPy) align shapes from the right; two dimensions are compatible if they are equal or one of them is 1; a missing leading dimension counts as 1. The size-1 dimension is virtually repeated.

| A shape | B shape | Result | Use |
|---|---|---|---|
| `[B, T, d]` | `[d]` | `[B, T, d]` | add a bias, multiply by an RMSNorm gain |
| `[B, T, d]` | `[B, T, 1]` | `[B, T, d]` | divide each token by its own RMS |
| `[B, H, T, T]` | `[T, T]` | `[B, H, T, T]` | add a causal mask to attention scores |
| `[B, T, V]` | `[B, T]` | error | forgot `keepdim=True` on a reduction |

The last row is the most common silent bug in reverse: `x.sum(-1)` gives `[B, T]`, and if you then divide `[B, T, V]` by a `[B, T]` tensor where $T = V$ by coincidence, broadcasting aligns the wrong axes and produces garbage without an error. Use `keepdim=True` on reductions you will broadcast back.

### Einsum notation

Einstein summation names every axis with a letter. Letters that appear in the inputs but not in the output are summed over. This makes the contraction explicit and self-documenting.

```python
import torch

B, H, T, Dh = 2, 4, 8, 16
q = torch.randn(B, H, T, Dh)
k = torch.randn(B, H, T, Dh)

# attention scores: sum over the head dimension d, keep query index q and key index k
scores = torch.einsum("bhqd,bhkd->bhqk", q, k)
assert torch.allclose(scores, q @ k.transpose(-1, -2), atol=1e-5)

# a linear layer on a batch of sequences: [B,T,d_in] x [d_out,d_in] -> [B,T,d_out]
x = torch.randn(B, T, 32)
W = torch.randn(64, 32)
y = torch.einsum("btd,od->bto", x, W)
assert torch.allclose(y, x @ W.T, atol=1e-4)
```

Grouped-query attention (GQA, see M09) is a nice einsum exercise: with 64 query heads and 8 key/value heads, each KV head serves a group of 8 query heads. Reshape queries to `[B, G=8, R=8, T, Dh]` and keys to `[B, G, T, Dh]`; then `einsum("bgrqd,bgkd->bgrqk", q, k)` broadcasts each key head across its 8 query heads without copying it. The `einops` library adds readable reshapes such as `rearrange(x, "b t (h d) -> b h t d", h=64)`.

### Worked example: shapes inside a Qwen3-32B layer

The published Qwen3-32B config has hidden size $d = 5120$, 64 layers, 64 query heads, 8 key/value heads, head dimension 128, MLP intermediate size 25,600 and a vocabulary of 151,936 tokens. Take a batch of $B \cdot T = 8192$ tokens.

- Query projection: $64 \times 128 = 8192$ output features, so `q_proj.weight` is `[8192, 5120]` (note: wider than $d$). Output `[8192 tokens, 8192]`.
- Key and value projections: $8 \times 128 = 1024$ features each, weights `[1024, 5120]`.
- Output projection: `[5120, 8192]`.
- SwiGLU MLP (see M04): gate and up projections `[25600, 5120]`, down projection `[5120, 25600]`.

Parameters per layer: attention $5120 \cdot 8192 + 2 \cdot 5120 \cdot 1024 + 8192 \cdot 5120 = 94.4\text{M}$; MLP $3 \cdot 5120 \cdot 25600 = 393.2\text{M}$. Times 64 layers is 31.2B, plus input embedding and untied output head ($2 \times 151936 \times 5120 = 1.56\text{B}$) gives about 32.8B. The query projection alone costs $2 \cdot 5120 \cdot 8192 \approx 84$ MFLOPs per token. Doing this arithmetic from a config file is a skill you will use in every later lesson.

## Derivatives, gradients and the chain rule

Intuition: training asks one question millions of times: "if I nudge each weight a little, how much does the loss change?" The derivative answers it for one number; the gradient for many; the Jacobian for many outputs; the chain rule lets us compose them through a deep network.

### From derivative to gradient

For $f: \mathbb{R} \to \mathbb{R}$, the derivative $f'(x) = \lim_{h\to 0} \frac{f(x+h) - f(x)}{h}$ is the slope: $f(x + h) \approx f(x) + f'(x)\,h$ for small $h$.

For a function of many inputs $L: \mathbb{R}^n \to \mathbb{R}$ (a loss of $n$ parameters), the partial derivative $\partial L / \partial \theta_j$ is the slope along coordinate $j$ with all other coordinates fixed. Stacking them gives the gradient

$$\nabla_\theta L = \left[\frac{\partial L}{\partial \theta_1}, \dots, \frac{\partial L}{\partial \theta_n}\right]^\top, \qquad L(\theta + \delta) \approx L(\theta) + \nabla_\theta L^\top \delta .$$

The first-order approximation tells you that $-\nabla L$ is the direction of steepest decrease under the Euclidean norm: among all $\delta$ with $\|\delta\|_2 = \epsilon$, the one that lowers $L$ most is $\delta = -\epsilon\, \nabla L / \|\nabla L\|$. That is gradient descent (M02). Notice the phrase "under the Euclidean norm": change the norm and you change the steepest direction, which is exactly how Muon is derived in M02.

The gradient has the same shape as the parameter. A `[5120, 25600]` weight matrix has a `[5120, 25600]` gradient. This is why training memory includes a full copy of the model for gradients.

### Jacobians

For a vector function $f: \mathbb{R}^n \to \mathbb{R}^m$, the Jacobian $J \in \mathbb{R}^{m \times n}$ collects all partial derivatives: $J_{ij} = \partial f_i / \partial x_j$. Row $i$ is the gradient of output $i$. Then $f(x + \delta) \approx f(x) + J\delta$.

Examples you will reuse:

- Linear map $f(x) = Wx$: $J = W$.
- Element-wise function $f(x)_i = g(x_i)$ (ReLU, SiLU, exp): $J = \mathrm{diag}(g'(x_1), \dots, g'(x_n))$, a diagonal matrix. Nobody stores it; you just multiply element-wise.
- Softmax: a dense Jacobian $\mathrm{diag}(p) - pp^\top$ (derived below).

### The chain rule as Jacobian products

If $y = f(x)$ and $L = g(y)$, then $\frac{\partial L}{\partial x_j} = \sum_i \frac{\partial L}{\partial y_i}\frac{\partial y_i}{\partial x_j}$, which in matrix form is

$$\nabla_x L = J_f^\top \, \nabla_y L .$$

For a deep composition $L = f_K(\cdots f_2(f_1(x)))$ the gradient is a product of transposed Jacobians applied to the upstream gradient, right to left. Because $L$ is a scalar, we can start from the loss end and only ever multiply a vector by a Jacobian (a vector-Jacobian product), never form a full Jacobian. That is reverse-mode autodiff, the subject of M03.

### Worked example: gradient of a linear layer

Let $Y = XW^\top$ with $X \in \mathbb{R}^{N \times n}$ (N tokens), $W \in \mathbb{R}^{m \times n}$, and let the upstream gradient be $G = \partial L / \partial Y \in \mathbb{R}^{N \times m}$. Since $Y_{ti} = \sum_j X_{tj} W_{ij}$:

$$\frac{\partial L}{\partial W_{ij}} = \sum_t G_{ti} X_{tj} \;\Rightarrow\; \nabla_W L = G^\top X, \qquad \nabla_X L = G\, W .$$

Shape check: $G^\top X$ is $(m \times N)(N \times n) = m \times n$, the same as $W$. Good. Each of these two backward matmuls costs as much as the forward one ($2Nmn$ FLOPs), which is where "backward costs about twice the forward" comes from.

```python
import torch

N, n, m = 5, 3, 4
X = torch.randn(N, n, requires_grad=True)
W = torch.randn(m, n, requires_grad=True)
Y = X @ W.T
G = torch.randn(N, m)            # pretend upstream gradient dL/dY
Y.backward(G)
assert torch.allclose(W.grad, G.T @ X, atol=1e-5)
assert torch.allclose(X.grad, G @ W, atol=1e-5)
```

## Probability for language models

Intuition: an LLM is a machine that outputs a probability distribution over the next token. Everything about its loss, sampling and RL training is probability.

### Distributions, expectation and variance

A discrete distribution over a vocabulary $\mathcal{V}$ assigns $p(v) \ge 0$ to each token with $\sum_v p(v) = 1$. This is a categorical distribution; a vector of $|\mathcal{V}|$ probabilities fully describes it.

The expectation of a function $f$ under $p$ is its probability-weighted average:

$$\mathbb{E}_{v \sim p}[f(v)] = \sum_{v} p(v) f(v), \qquad \mathrm{Var}[f] = \mathbb{E}[f^2] - \mathbb{E}[f]^2 .$$

Two facts carry most of deep learning:

1. Expectations can be estimated by sample averages: $\frac{1}{B}\sum_{b=1}^{B} f(v_b) \to \mathbb{E}[f]$. The training loss is an expectation over the data distribution, and a minibatch loss is a sample average of it. Its gradient is an unbiased estimate of the full gradient.
2. The variance of a mean of $B$ independent samples is $\mathrm{Var}[f]/B$, so the standard deviation shrinks like $1/\sqrt{B}$. This is the root of the batch-size trade-offs in M02.

### Conditional probability and the chain rule of probability

$p(a \mid b) = p(a, b) / p(b)$ is the probability of $a$ once we know $b$. Applying this repeatedly gives the chain rule of probability, which is exact for any sequence:

$$p(x_1, \dots, x_T) = \prod_{t=1}^{T} p(x_t \mid x_1, \dots, x_{t-1}) .$$

A decoder-only LLM models each factor $p_\theta(x_t \mid x_{<t})$ with one forward pass that predicts all positions in parallel (M05 covers this "autoregressive factorization" and teacher forcing in detail). Because the joint is a product, its log is a sum: $\log p(x_{1:T}) = \sum_t \log p(x_t \mid x_{<t})$. Sums of logs are numerically safe; products of thousands of numbers below 1 underflow to 0 in any float format.

Bayes' rule, $p(a \mid b) = p(b \mid a) p(a) / p(b)$, appears later in DPO's derivation (M16) and in speculative decoding's acceptance rule (M19).

### Sampling from a categorical distribution

To generate text we draw $v \sim p$. The standard method: compute the cumulative sums of $p$, draw $u \sim \mathrm{Uniform}(0,1)$, and pick the first token whose cumulative sum exceeds $u$. `torch.multinomial` does this. Temperature $\tau$ reshapes the distribution before sampling: $p_\tau = \mathrm{softmax}(z/\tau)$ where $z$ are the logits. $\tau \to 0$ approaches greedy argmax; $\tau = 1$ is the model's own distribution; $\tau > 1$ flattens it.

```python
import torch

logits = torch.tensor([2.0, 1.0, 0.1])
for tau in (0.5, 1.0, 2.0):
    p = torch.softmax(logits / tau, dim=-1)
    print(tau, p.numpy().round(3))
# 0.5 [0.864 0.117 0.019]
# 1.0 [0.659 0.242 0.099]
# 2.0 [0.502 0.304 0.194]
token = torch.multinomial(torch.softmax(logits, -1), num_samples=1)
```

A useful equivalent is the Gumbel-max trick: $\arg\max_v (z_v + g_v)$ with independent Gumbel noise $g_v = -\log(-\log u_v)$ is an exact sample from $\mathrm{softmax}(z)$. It lets you sample with an argmax, which is handy on accelerators. Top-k, top-p and min-p sampling belong to M18.

## Softmax and numerical stability

Intuition: the model emits one real number (a logit) per vocabulary entry. Softmax turns logits into probabilities by exponentiating (makes them positive, amplifies differences) and normalizing (makes them sum to 1).

### Softmax and its Jacobian

$$p_i = \mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j} e^{z_j}} .$$

Properties: adding a constant $c$ to all logits leaves $p$ unchanged (the $e^{c}$ cancels); scaling logits up sharpens the distribution.

Derivative. Write $Z = \sum_j e^{z_j}$. For $i = k$: $\partial p_i / \partial z_i = \frac{e^{z_i} Z - e^{z_i} e^{z_i}}{Z^2} = p_i - p_i^2$. For $i \neq k$: $\partial p_i / \partial z_k = -\frac{e^{z_i} e^{z_k}}{Z^2} = -p_i p_k$. Together:

$$\frac{\partial p}{\partial z} = \mathrm{diag}(p) - p p^\top .$$

Each row sums to zero, which expresses that probabilities must still sum to 1 after any nudge of the logits. For a 151,936-token vocabulary this Jacobian has $2.3 \times 10^{10}$ entries, so no one forms it; combined with cross-entropy it collapses to something trivial (next section).

### Log-softmax and logsumexp

We almost always need $\log p_i$, not $p_i$:

$$\log p_i = z_i - \log \sum_j e^{z_j} = z_i - \mathrm{LSE}(z) .$$

$\mathrm{LSE}$ is the logsumexp function. Computing it naively overflows: in fp32, $e^{x}$ is infinite once $x > 88.7$ (because the fp32 max is $3.4 \times 10^{38}$ and $\ln(3.4 \times 10^{38}) \approx 88.7$); in fp16 already at $x > 11.09$. LLM logits in the tens are common, and they drift higher when training is unstable. The fix is the max-subtraction identity. With $m = \max_j z_j$:

$$\mathrm{LSE}(z) = m + \log \sum_j e^{z_j - m} .$$

Now every exponent is $\le 0$, so no term overflows, and the largest term is exactly $e^0 = 1$, so the sum is at least 1 and its log never hits $\log 0$. The same trick makes softmax safe: $\mathrm{softmax}(z) = \mathrm{softmax}(z - m)$.

```python
import torch

def log_softmax(z: torch.Tensor) -> torch.Tensor:
    m = z.max(dim=-1, keepdim=True).values          # keepdim: broadcast back over V
    return z - (m + torch.log(torch.exp(z - m).sum(dim=-1, keepdim=True)))

z = torch.tensor([1000.0, 999.0, 0.0])
print(torch.log(torch.softmax(z, -1)))   # tensor([-0.3133, -1.3133, -inf]): log(0) for the small one
print(log_softmax(z))                    # tensor([-3.1323e-01, -1.3132e+00, -1.0003e+03]): finite
print(torch.log(torch.exp(z).sum()))     # tensor(inf): the naive LSE overflows
```

The middle line shows a second failure: even a stable softmax can underflow a tiny probability to 0, and then `log` gives $-\infty$. Computing log-probabilities directly with `log_softmax` (or `F.cross_entropy`, which fuses it) avoids that. The same "running max + rescale" idea is what lets FlashAttention compute softmax in tiles without ever materializing the full score matrix (M09).

### Worked example: overflow and the vocabulary-sized softmax

Take a training micro-batch of 8192 tokens and Qwen3's 151,936-entry vocabulary.

- Logits tensor: $8192 \times 151936 = 1.245 \times 10^{9}$ numbers. In fp32 (4 bytes) that is $4.98$ GB (4.64 GiB); in bf16 2.49 GB. Plus a same-sized gradient in the backward pass. This is why production stacks fuse the output projection with the cross-entropy and process the vocabulary in chunks ("fused" or "chunked" cross-entropy), and why the loss is computed in fp32 even when the matmuls run in bf16.
- Overflow: a logit of 95 is harmless with max-subtraction but $e^{95} \approx 1.8 \times 10^{41}$ is infinite in fp32 and bf16 (both top out near $3.4 \times 10^{38}$).
- The quantity $\log Z = \mathrm{LSE}(z)$ is the "z" in z-loss: OLMo 2 adds a small penalty on $(\log Z)^2$ so the normalizer does not drift to large values, a stability trick covered in M10.

## Likelihood, cross-entropy, entropy and KL

Intuition: training an LLM means making the real text as probable as possible under the model. Every LLM loss you will meet (pretraining, SFT, distillation, the KL penalty in RLHF) is one of four closely related quantities.

### Maximum likelihood and negative log-likelihood

Given data $x^{(1)}, \dots, x^{(N)}$ drawn from an unknown distribution $p_{\text{data}}$, maximum likelihood estimation (MLE) picks parameters $\theta$ that make the data most probable: $\max_\theta \prod_n q_\theta(x^{(n)})$. Taking logs (monotone, so the argmax is unchanged) and negating gives the negative log-likelihood (NLL) to minimize:

$$\mathcal{L}(\theta) = -\frac{1}{N}\sum_{n=1}^{N} \log q_\theta(x^{(n)}) .$$

For a language model, $x^{(n)}$ is a token in its context and $q_\theta$ is the softmax over the vocabulary, so the per-token loss is $-\log q_\theta(x_t \mid x_{<t}) = -(z_{x_t} - \mathrm{LSE}(z))$. Averaged over all tokens, this is the pretraining loss. Its exponential is perplexity (M05).

### Cross-entropy and its gradient

The cross-entropy between a true distribution $p$ and a model $q$ is

$$H(p, q) = -\sum_{v} p(v) \log q(v) = \mathbb{E}_{v \sim p}[-\log q(v)] .$$

With a one-hot target $y$ (all mass on the correct token $c$), $H(y, q) = -\log q(c)$, exactly the NLL. So "cross-entropy loss" and "NLL of the next token" are the same thing in pretraining. With a soft target (a teacher's distribution in distillation, or label smoothing), the full sum matters.

The gradient with respect to the logits is the most important formula in this lesson. With $q = \mathrm{softmax}(z)$ and $\ell = -\sum_v y_v \log q_v$, using $\log q_v = z_v - \mathrm{LSE}(z)$ and $\partial\, \mathrm{LSE} / \partial z_k = q_k$:

$$\frac{\partial \ell}{\partial z_k} = -y_k + \Big(\sum_v y_v\Big) q_k = q_k - y_k \quad\Rightarrow\quad \nabla_z \ell = q - y .$$

"Predicted minus target." The big softmax Jacobian disappears. Every wrong token gets pushed down in proportion to the probability the model gave it; the correct token gets pushed up by $1 - q_c$. A confident correct prediction produces almost no gradient.

The derivation never used that $y$ is one-hot, only that it sums to 1. So with a teacher's distribution $p_T$ as the target (or with the forward KL $\mathrm{KL}(p_T \| q)$ defined below, which differs from $H(p_T, q)$ only by the constant $H(p_T)$), the gradient is $q - p_T$: each student logit is pulled toward the teacher's probability for that token, and one position teaches the student about many alternatives, not one. Distillation is also used as the pretraining loss itself. Muse Glimmer 30B (Meta Superintelligence Labs, Aug 2026; report Oct 2026) was pretrained on the top 256 logits that Meta's frontier model Muse Spark logged during its own pretraining, with a KL-only loss for the first 95% of training and plain cross-entropy on the real next tokens for the last 5%, which the report says addresses "the truncation bias inherent to top-k logit distillation" ([arXiv 2610.24628](https://arxiv.org/abs/2610.24628)). The report does not say which KL direction it uses. One way to see the bias: a target built from only 256 vocabulary entries per position says nothing about the teacher's remaining probability mass, so the run ends on the real next tokens, where nothing is cut off.

### Entropy

The entropy of a distribution is the cross-entropy with itself:

$$H(p) = -\sum_v p(v) \log p(v) .$$

It measures uncertainty: 0 for a one-hot distribution, $\log |\mathcal{V}|$ for uniform. Units: natural log gives nats, $\log_2$ gives bits; $1 \text{ nat} = 1/\ln 2 \approx 1.443$ bits. PyTorch losses are in nats. In RL for reasoning (M17), the entropy of the policy's token distribution is tracked closely because its collapse means the model stops exploring.

### KL divergence and forward vs reverse KL

The Kullback-Leibler divergence is the extra cost of coding samples from $p$ with a code built for $q$:

$$\mathrm{KL}(p \,\|\, q) = \sum_v p(v) \log \frac{p(v)}{q(v)} = H(p, q) - H(p) \;\ge\; 0 ,$$

with equality iff $p = q$. This identity is the key fact: since $H(p_{\text{data}})$ does not depend on $\theta$,

$$\arg\min_\theta H(p_{\text{data}}, q_\theta) = \arg\min_\theta \mathrm{KL}(p_{\text{data}} \,\|\, q_\theta) .$$

Minimizing cross-entropy (MLE) is minimizing forward KL from the data to the model. The loss can never go below the data's own entropy, which is why language-model loss curves flatten toward an irreducible floor (the "$E$" term of the Chinchilla scaling law, M12).

KL is not symmetric, and the direction changes behaviour:

- Forward KL, $\mathrm{KL}(p \| q)$: the average is taken under $p$. Wherever $p > 0$ and $q \approx 0$ the log-ratio explodes, so $q$ is forced to cover all of $p$'s mass ("mass-covering"). This is MLE pretraining and standard distillation.
- Reverse KL, $\mathrm{KL}(q \| p)$: the average is under $q$. $q$ is punished for putting mass where $p$ is small, but not for ignoring regions of $p$, so it tends to lock onto one mode ("mode-seeking"). The KL penalty $\mathrm{KL}(\pi_\theta \| \pi_{\text{ref}})$ in RLHF (M16) and some on-policy distillation methods (M17) use this direction, because the expectation is under the policy's own samples.

Estimating KL from samples instead of full sums is standard in RL code; M17 covers the common estimators.

### Worked example: loss at initialization

A freshly initialized LLM with small output weights gives nearly equal logits, so $q \approx$ uniform over 151,936 tokens. The expected loss is $-\log(1/151936) = \ln 151936 = 11.93$ nats ($= 17.21$ bits). If your first logged loss is 11.9, your loss code is probably right; if it is 30 or 1.2, something is wrong (bad init scale, wrong label shift, loss not averaged). This is one of the first sanity checks of every training run.

Second example, three tokens: true distribution $P = (0.7, 0.2, 0.1)$, model $Q = (0.5, 0.3, 0.2)$.

- $H(P) = -(0.7 \ln 0.7 + 0.2 \ln 0.2 + 0.1 \ln 0.1) = 0.802$ nats.
- $H(P, Q) = -(0.7 \ln 0.5 + 0.2 \ln 0.3 + 0.1 \ln 0.2) = 0.887$ nats.
- $\mathrm{KL}(P\|Q) = 0.887 - 0.802 = 0.085$ nats, while $\mathrm{KL}(Q\|P) = 0.092$ nats. Different, as promised.

## Floating-point formats

Intuition: a float is scientific notation in base 2: a sign, an exponent that sets the scale, and a mantissa that sets the digits. Exponent bits buy range (how big and how small); mantissa bits buy precision (how many significant digits). Low-precision training is the art of spending few bits where they matter.

### How a float is stored

A normal floating-point number with $E$ exponent bits and $M$ mantissa bits stores

$$x = (-1)^{s} \times 2^{e - \text{bias}} \times \left(1 + \frac{f}{2^{M}}\right),$$

where $s$ is the sign bit, $e$ the unsigned exponent field, $\text{bias} = 2^{E-1} - 1$, and $f$ the mantissa field ($0 \le f < 2^M$). The leading 1 is implicit. Two derived numbers matter:

- Machine epsilon $\varepsilon = 2^{-M}$: the gap between 1 and the next float. Relative rounding error is at most $\varepsilon/2$.
- Range: from the smallest normal $2^{1-\text{bias}}$ to the largest finite value. Below the smallest normal, "subnormals" lose precision gradually down to $2^{1-\text{bias}-M}$; below that a value underflows to 0.

The spacing between floats grows with magnitude: near 1 the bf16 step is $2^{-7} = 0.0078$; near 256 it is 2. In bf16, $256 + 1 = 256$.

### fp32, fp16 and bf16

| Format | Sign/Exp/Mantissa bits | Max finite | Smallest normal | Epsilon |
|---|---|---|---|---|
| fp32 | 1 / 8 / 23 | $3.4 \times 10^{38}$ | $1.2 \times 10^{-38}$ | $1.2 \times 10^{-7}$ |
| fp16 | 1 / 5 / 10 | 65,504 | $6.1 \times 10^{-5}$ | $9.8 \times 10^{-4}$ |
| bf16 | 1 / 8 / 7 | $3.4 \times 10^{38}$ | $1.2 \times 10^{-38}$ | $7.8 \times 10^{-3}$ |
| fp8 E4M3 | 1 / 4 / 3 | 448 | $1.6 \times 10^{-2}$ | 0.125 |
| fp8 E5M2 | 1 / 5 / 2 | 57,344 | $6.1 \times 10^{-5}$ | 0.25 |

(Values from `torch.finfo`.) Deriving the fp16 max: the largest non-special exponent field is $30$ ($31$ is reserved for inf/NaN), bias is 15, so the scale is $2^{15}$; the largest mantissa is $1 + 1023/1024$; $2^{15} \times (2 - 2^{-10}) = 65{,}504$.

Why bf16 won for training. fp16 has more precision than bf16 (10 vs 7 mantissa bits) but a tiny range. Gradients of LLMs routinely contain values below $6 \times 10^{-5}$ (they underflow to subnormals or zero) and activations or logits that exceed 65,504 (they overflow to inf). fp16 training therefore needs loss scaling: multiply the loss by a large factor before backward so small gradients stay representable, unscale before the update, and skip steps that produced inf (Micikevicius et al., 2017). bf16 keeps fp32's 8 exponent bits, so its range equals fp32's and no loss scaling is needed. Neural network training is far more sensitive to range (a single inf poisons everything) than to the 3rd significant digit of each value (noise that averages out). bf16 is simply fp32 with the low 16 mantissa bits cut off, which also makes conversion trivial.

Where bf16's precision is not enough: accumulating many small numbers. Matmul hardware accumulates bf16 products in fp32 internally. Weights are updated in fp32 "master weights" because updates are tiny relative to the weights (worked example below). Reductions such as the loss sum, softmax normalizer and norm statistics are done in fp32.

One place where precision beats range: RL fine-tuning. There the trainer must recompute the log-probabilities that the inference engine (vLLM, SGLang) computed when it sampled. Different kernels round differently, and with only 7 mantissa bits the two bf16 results can disagree by enough to bias the policy gradient. Qi et al. ("Defeating the Training-Inference Mismatch via FP16", Oct 2025) switched RL fine-tuning back to fp16 and reported that this "effectively eliminates" the mismatch and stabilizes training. It works because a pretrained model's values already sit in a safe range; the range problem that killed fp16 is mostly a from-scratch pretraining problem. The rule to keep: pick the format by asking whether your failure mode is range (pretraining) or rounding (comparing two computations of the same number).

### fp8: E4M3 and E5M2

NVIDIA Hopper (H100) and later GPUs run fp8 matmuls at about twice the bf16 rate. The two fp8 formats proposed jointly by NVIDIA, Arm and Intel (Micikevicius et al., 2022) trade range against precision:

- E4M3: 4 exponent bits, 3 mantissa bits, bias 7. To extend range it has no infinities and only one NaN mantissa pattern, so the top exponent field still holds normal numbers. Max $= 2^{15-7} \times 1.75 = 256 \times 1.75 = 448$ (mantissa $111$ with exponent $1111$ is the NaN, so the largest mantissa there is $110 = 1.75$). More precision, less range: the usual choice for weights and activations in the forward pass.
- E5M2: 5 exponent bits, 2 mantissa bits, bias 15, IEEE-style inf/NaN. Max $= 2^{30-15} \times 1.75 = 57{,}344$. More range, less precision: the classic choice for gradients, which have wide dynamic range.

With so little range, fp8 cannot hold raw tensors. Every fp8 tensor carries a scale factor $s$ in higher precision: store $x_{\text{fp8}} = \mathrm{round}(x / s)$ and use $s \cdot x_{\text{fp8}}$. Choose $s = \max|x| / 448$ so the largest value maps to the top of the E4M3 range. The problem is outliers: one value 1000× larger than the rest forces a large $s$ and crushes every normal value toward zero (or into the coarse low end). The finer the scaling granularity (per tensor → per row → per 128-element tile), the less one outlier hurts.

### Block scaling and 4-bit formats

The trend since 2024 is "small blocks, each with its own scale". Per-tensor fp8 scaling (the 2022-2023 recipe) is now superseded for large runs:

- DeepSeek-V3 (Dec 2024) used E4M3 for all fp8 tensors, with one scale per $1 \times 128$ tile of activations and per $128 \times 128$ block of weights, and promoted partial sums to fp32 every 128 elements of the inner dimension.
- The OCP Microscaling (MX) formats (Rouhani et al., 2023) define blocks of 32 elements sharing one 8-bit power-of-two scale (E8M0: 8 exponent bits, no sign, no mantissa), with elements in fp8 (MXFP8), fp6 or fp4 (MXFP4). Blackwell GPUs support these in hardware. A power-of-two scale is cheap: multiplying by it only shifts the exponent, so it adds no rounding error.
- NVFP4 (NVIDIA) uses blocks of 16 fp4 values with an E4M3 scale, plus one fp32 scale per tensor. The E4M3 block scale is finer and more precise than MXFP4's power-of-two, at $4 + 8/16 = 4.5$ bits per value.
- DeepSeek-V3.1 (Aug 2025) switched its fp8 scales to the power-of-two "UE8M0" format, so its fp8 checkpoints line up with the MX microscaling formats.

An fp4 E2M1 element can only represent the magnitudes $\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$; the block scale does all the work of placing those 8 levels where the data is. Effective storage for MXFP4 is $4 + 8/32 = 4.25$ bits per value.

Scales can also be nested. DeepSeek-V4 (Apr 2026) stores routed-expert weights as MXFP4 with $1 \times 32$ sub-blocks inside the $128 \times 128$ fp8 E4M3 blocks it already used for training. E4M3 has two more exponent bits than E2M1, so as long as the 32-element sub-scales inside one fp8 block do not spread too far apart, converting fp4 to fp8 loses nothing, and the existing fp8 kernels can consume the fp4 weights.

By 2026, 4-bit is also a production pretraining format, not only a storage format. NVIDIA pretrained Nemotron 3 Super (25T tokens) and Nemotron 3 Ultra (550B total parameters, 20T tokens) in NVFP4 (details below). The Super report has an ablation that teaches how to judge a precision choice: the team promoted every tensor to MXFP8 at 19T tokens and trained on to 20.6T. The loss improved, but no downstream metric showed a lasting gain, so the final model stayed in NVFP4 for the whole run. Lower loss from more precise arithmetic does not by itself mean a better model; check the evaluations you care about before you pay for extra bits.

### Quantization-aware training

There are two ways to get a 4-bit model. Post-training quantization (PTQ) rounds a finished bf16 model to fp4; the model never saw the rounding and can lose quality. Quantization-aware training (QAT) runs the forward pass with weights rounded to the target format during training (here, during post-training), while the optimizer still updates a high-precision copy. The gradient passes through the rounding as if it were the identity (the "straight-through estimator"), so the weights learn to sit where rounding hurts little. By 2026 low-bit QAT, mostly of the expert weights, is common for large reasoning MoEs: DeepSeek-V4 (MXFP4 experts), Kimi K3 (Jul 2026: MXFP4 expert weights and MXFP8 activations from SFT onward), and Kimi K2 Thinking and GLM-5 (INT4). A bonus for RL: if rollouts and training use the same quantized weights, one source of the train-inference mismatch above disappears (Kimi K3 states this explicitly).

### Worked example: memory and precision for a 32B model

Weights only, for the 32.8B-parameter Qwen3-32B:

| Format | Bytes/param | Weight memory |
|---|---|---|
| fp32 | 4 | 131 GB (122 GiB) |
| bf16 | 2 | 65.6 GB (61.1 GiB) |
| fp8 | 1 | 32.8 GB (30.5 GiB) |
| MXFP4 | 0.53 | 17.4 GB (16.2 GiB) |

Remember the unit traps: 1 GB $= 10^9$ bytes, 1 GiB $= 2^{30}$ bytes (7.4% larger). Vendor labels are loose (an "80 GB" H100 has about 80 GiB), and `nvidia-smi` reports MiB, so always write down which unit you mean. And bits vs bytes: "fp8" is 8 bits = 1 byte.

Why master weights stay in fp32: a weight of 0.02 in bf16 sits in $[2^{-6}, 2^{-5})$, where the bf16 spacing is $2^{-6} \times 2^{-7} = 2^{-13} \approx 1.22 \times 10^{-4}$. An update of $3 \times 10^{-5}$ (a learning rate of $3 \times 10^{-5}$ late in a decay schedule times an Adam step of order 1) is less than half that spacing, so `w + update` rounds back to `w`. The update is silently lost, every step, for every such weight. In fp32 the spacing at 0.02 is $2^{-29} \approx 1.9 \times 10^{-9}$, so the update lands. M13 counts the full memory bill this implies (about 16 bytes per parameter for mixed-precision Adam).

```python
import torch
w = torch.tensor(0.02, dtype=torch.bfloat16)
print(w + 3e-5 == w)                      # tensor(True): the update vanished
print(torch.tensor(0.02) + 3e-5 == 0.02)  # tensor(False) in fp32
print(torch.tensor(1e-8).half())          # tensor(0., dtype=torch.float16): underflow
print(torch.tensor(70000.).half())        # tensor(inf, dtype=torch.float16): overflow
```

## How frontier labs do it

- bf16 is the baseline compute format for dense pretraining (for example Llama 3, 2024, whose paper reports its utilization as BF16 MFU) and the usual reference that fp8 and fp4 runs are measured against, with fp32 master weights, accumulation and reductions as standard mixed-precision practice; released checkpoints such as Qwen3-32B ship `torch_dtype: bfloat16`.
- DeepSeek-V3 (arXiv 2412.19437, Dec 2024) was the first widely documented fp8 pretraining of a frontier-scale model: E4M3 on all fp8 tensors (not E5M2 for gradients, as earlier hybrid recipes did), fine-grained $1 \times 128$ / $128 \times 128$ scaling, fp32 accumulation promotion every 128 elements. It kept the embedding, output head, MoE gating, normalization and attention operators in bf16/fp32, stored AdamW moments in bf16, and reported a relative loss error vs a bf16 baseline that stayed below 0.25%.
- Meta reported pretraining Llama 4 Behemoth in FP8 on 32K GPUs at 390 TFLOPs/GPU (Llama 4 announcement, April 2025).
- gpt-oss (OpenAI, Aug 2025) shipped its MoE weights, over 90% of all parameters, quantized to MXFP4 at 4.25 bits per parameter, which is what lets gpt-oss-120b (116.8B total parameters) fit on one 80 GB GPU.
- DeepSeek-V3.1 (Aug 2025) trained with power-of-two UE8M0 scales for fp8 weights and activations, for compatibility with microscaling formats ([model card](https://huggingface.co/deepseek-ai/DeepSeek-V3.1)).
- NVIDIA reported pretraining a 12B hybrid Mamba-Transformer on 10T tokens in NVFP4 (arXiv 2509.25149, Sep 2025), using random Hadamard transforms, 2D weight quantization, stochastic rounding and keeping some layers in higher precision. It then became production practice: Nemotron 3 Super (120B total / 12B active, Mar 2026; report Apr 2026, [arXiv 2604.12374](https://arxiv.org/abs/2604.12374)) was pretrained on 25T tokens in NVFP4, with BF16 kept for the final 15% of the network, the attention (QKV and output) projections, the MTP layers, the latent MoE projections and the embeddings, and MXFP8 for the Mamba output projection. That exception list is the practical lesson: 4-bit everywhere except the few layers whose errors compound. Nemotron 3 Ultra (550B total / 55B active, Jun 2026, [arXiv 2606.15007](https://arxiv.org/abs/2606.15007)) was also pretrained in NVFP4, on 20T text tokens.
- DeepSeek-V4 (Apr 2026, [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)) applies fp4 (MXFP4) QAT to routed-expert weights and its sparse-attention indexer, nested inside fp8 blocks, and stores its KV cache in fp8 except the RoPE dimensions (bf16). Kimi K3 (Jul 2026, [arXiv 2607.24653](https://arxiv.org/abs/2607.24653)) does QAT with MXFP4 expert weights and MXFP8 activations through SFT and RL, using the same scheme for rollouts so training and inference agree.
- 4-bit has reached the KV cache too: DeepSeek-V4.1-Flash (Sep 2026, [arXiv 2609.19969](https://arxiv.org/abs/2609.19969)) combines cross-layer KV reuse with FP4 KV caching, which brings the KV cache that always stays in GPU memory to 890 bytes per token, about a quarter of V4-Flash's.
- Distillation as the pretraining loss: Muse Glimmer 30B (Aug 2026; report Oct 2026) trained against a teacher's top-256 logits with KL for 95% of pretraining, then cross-entropy on real tokens (see the cross-entropy section), and ships quantized to about 4 bits for one-GPU inference.
- For RL fine-tuning, the precision-vs-range trade has been re-examined: fp16 instead of bf16 removes most of the train-inference log-probability mismatch ([arXiv 2510.26788](https://arxiv.org/abs/2510.26788), Oct 2025). See M17.
- Softmax/loss numerics: all major stacks compute cross-entropy with fused, chunked log-softmax in fp32 and use online (running-max) softmax in attention kernels; OLMo 2 (arXiv 2501.00656) adds z-loss on $\log Z$ for stability.

## Common mistakes and misconceptions

- "bf16 is just a worse fp16" → bf16 has less precision but the full fp32 range, and range is what training needs most; it removed the need for loss scaling.
- "Softmax of logits is safe in fp32" → $e^{x}$ overflows fp32 above $x \approx 88.7$; always subtract the max (or use `log_softmax` / `cross_entropy`, which do).
- "Cross-entropy and NLL are different losses" → with one-hot targets they are identical; cross-entropy only differs with soft targets.
- "KL divergence is a distance" → it is not symmetric and does not satisfy the triangle inequality; $\mathrm{KL}(p\|q)$ (mass-covering) and $\mathrm{KL}(q\|p)$ (mode-seeking) give different solutions.
- "A loss of 0 is achievable on real text" → the floor is the entropy of the data; cross-entropy = entropy + KL.
- "fp8 means you can just cast tensors to 8 bits" → fp8 needs per-tensor or per-block scale factors and careful handling of outliers, plus higher-precision accumulation.
- "The gradient of a weight matrix is a vector" → it has exactly the weight's shape; for $Y = XW^\top$ it is $G^\top X$.
- "If the code runs, the shapes are right" → broadcasting can silently combine the wrong axes; assert shapes and use `keepdim=True` on reductions.

## Read more

- [FP8 Formats for Deep Learning (Micikevicius et al., 2022)](https://arxiv.org/abs/2209.05433) — the E4M3/E5M2 definitions and why E4M3 drops infinities.
- [Mixed Precision Training (Micikevicius et al., 2017)](https://arxiv.org/abs/1710.03740) — fp16 + fp32 master weights + loss scaling, the recipe bf16 later simplified.
- [Microscaling Data Formats for Deep Learning (Rouhani et al., 2023)](https://arxiv.org/abs/2310.10537) — MXFP8/MXFP6/MXFP4 block-scaled formats.
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — Section 3.3: the fine-grained FP8 training framework in full detail.
- [Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149) — the 4-bit pretraining recipe (Hadamard transforms, 2D scaling, stochastic rounding) that Nemotron 3 Super later used at 25T tokens.
- [DeepSeek-V4 Technical Report (2026)](https://arxiv.org/abs/2606.19348) — Section 5.2.1: fp4 QAT of expert weights nested inside fp8 blocks.
- [Defeating the Training-Inference Mismatch via FP16 (Qi et al., 2025)](https://arxiv.org/abs/2510.26788) — when precision, not range, is the failure mode.
- [Nemotron 3 Super technical report (NVIDIA, 2026)](https://arxiv.org/abs/2604.12374) — Section 2.2 and Table 3: a 25T-token NVFP4 pretraining run, the list of layers kept in BF16/MXFP8, and the MXFP8-promotion ablation.
- [The Matrix Calculus You Need For Deep Learning (Parr and Howard, 2018)](https://arxiv.org/abs/1802.01528) — gradients and Jacobians of vector functions, step by step.
- [Deep Learning book, Ch. 3: Probability and Information Theory](https://www.deeplearningbook.org/contents/prob.html) — entropy, cross-entropy and KL in one chapter.
- [torch.einsum documentation](https://docs.pytorch.org/docs/stable/generated/torch.einsum.html) and [einops](https://einops.rocks/) — the notation you will use for every attention variant.
- [gpt-oss model card](https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf) — a shipped model with MXFP4 weights.

## Key terms

- **Broadcasting** — implicit expansion of size-1 or missing dimensions so tensors of different shapes can be combined element-wise.
- **Einsum** — notation that names each tensor axis with a letter; letters absent from the output are summed.
- **Gradient** — vector of partial derivatives of a scalar function; same shape as the parameters.
- **Jacobian** — matrix of all partial derivatives $\partial f_i / \partial x_j$ of a vector function.
- **Chain rule** — the derivative of a composition is the product of the parts' Jacobians.
- **Categorical distribution** — a distribution over a finite set given by one probability per outcome.
- **Expectation** — probability-weighted average of a function under a distribution.
- **Softmax** — $e^{z_i} / \sum_j e^{z_j}$; maps logits to probabilities.
- **Logsumexp (LSE)** — $\log \sum_j e^{z_j}$, computed stably as $m + \log\sum_j e^{z_j - m}$.
- **Negative log-likelihood (NLL)** — $-\log q_\theta(\text{data})$; the quantity MLE minimizes.
- **Cross-entropy** — $H(p,q) = -\sum p \log q$; equals NLL for one-hot targets.
- **Entropy** — $H(p) = -\sum p \log p$; the irreducible uncertainty of a distribution.
- **KL divergence** — $\sum p \log(p/q) = H(p,q) - H(p)$; non-negative, asymmetric.
- **Machine epsilon** — gap between 1 and the next representable float, $2^{-M}$.
- **bf16** — 16-bit float with 8 exponent and 7 mantissa bits: fp32 range, low precision.
- **E4M3 / E5M2** — the two fp8 formats; E4M3 (max 448) for precision, E5M2 (max 57,344) for range.
- **Block scaling** — storing one higher-precision scale per small block of low-precision values (MX, NVFP4, DeepSeek-V3 tiles).
- **E8M0 / UE8M0 scale** — an 8-bit power-of-two scale (exponent bits only) shared by a block of values in the MX formats.
- **Quantization-aware training (QAT)** — training with weights rounded to the deployment format in the forward pass, so the model learns to tolerate the rounding.
- **Logit distillation** — training a student on a teacher's output distribution (often only its top-k logits) instead of, or before, one-hot next tokens; the logit gradient is $q - p_T$.
- **Master weights** — the fp32 copy of the parameters that receives optimizer updates in mixed-precision training.
