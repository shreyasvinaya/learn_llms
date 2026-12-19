# M03 · Backpropagation and Autograd

> Every step of a 30-40B pretraining run is one forward pass and one backward pass; the backward pass costs about twice the forward, its saved activations decide how many GPUs you need, and bad initialization or a broken gradient path kills the run before it starts.

## Learning goals

- You can draw the computational graph of a small model and run the forward and backward pass on it by hand.
- You can explain reverse-mode autodiff as a chain of vector-Jacobian products and say why one backward pass, costing about two forward passes, gives the whole gradient whatever the number of parameters.
- You can derive the gradients of a linear layer, ReLU and squared error, and check a hand-computed 2-layer MLP gradient against PyTorch.
- You can explain what PyTorch autograd builds (`grad_fn`, saved tensors, leaf `.grad` accumulation) and use `retain_graph`, `no_grad`, `inference_mode` and `detach` correctly.
- You can estimate activation memory for a real 32B transformer and say how gradient checkpointing, offloading and low-precision storage of saved tensors each trade something (compute, bandwidth, exactness) for memory.
- You can explain vanishing and exploding gradients, derive Xavier and He initialization, and say why transformers use small init, scaled residual init and residual connections (and why 2026 widened residuals must constrain or drop their mixing matrices).

## Watch first

- **Core:** [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0) — Andrej Karpathy, ~2 h 25 min. Builds a scalar autograd engine from zero; watch how each operation stores a local `_backward` closure and how topological sort orders the backward pass. This is exactly lab L01.
- [Backpropagation calculus | Deep Learning Chapter 4](https://www.youtube.com/watch?v=tIeHLnjs5U8) — 3Blue1Brown, ~10 min. The chain rule on a tiny network, with clear notation for how one weight's sensitivity is a product of local derivatives.
- [Building makemore Part 4: Becoming a Backprop Ninja](https://www.youtube.com/watch?v=q8SA3rM6ckI) — Andrej Karpathy, ~1 h 55 min. Manual backward through embedding, linear, BatchNorm, tanh and cross-entropy at the tensor level; watch for the "shapes must match, so the formula must be X^T dY" trick.
- [Building makemore Part 3: Activations & Gradients, BatchNorm](https://www.youtube.com/watch?v=P6sfmUTpUmc) — Andrej Karpathy, ~1 h 55 min. Activation and gradient histograms at initialization, saturated tanh units, Kaiming init; the best visual demo of vanishing gradients.

## Computational graphs, forward and backward

A neural network is a composition of simple functions. Write each primitive operation (add, multiply, matmul, exp, ReLU, softmax, ...) as a node, and each intermediate tensor as an edge. The result is a **computational graph**: a directed acyclic graph (DAG) from inputs and parameters to one scalar, the loss $L$.

- The **forward pass** evaluates the graph in topological order (every node after its inputs) and produces $L$.
- The **backward pass** walks the same graph in reverse topological order and computes $\partial L / \partial v$ for every node $v$. We call $\bar v = \partial L/\partial v$ the **adjoint** (or "grad") of $v$; it has the same shape as $v$.

```mermaid
graph LR
  x((x)) --> mul["* (a = w·x)"]
  w((w)) --> mul
  mul --> add["+ (z = a + b)"]
  b((b)) --> add
  add --> relu["ReLU (h)"]
  relu --> sq["L = ½(h − y)²"]
  y((y)) --> sq
```

### The chain rule on a graph

If $L$ depends on $v$ only through the nodes $u_1, \dots, u_k$ that consume $v$, then

$$\bar v = \sum_{i=1}^{k} \bar u_i \, \frac{\partial u_i}{\partial v}.$$

Two facts follow, and they are the whole algorithm:

1. **Local derivatives are enough.** Each node only needs to know the derivative of its own output with respect to its own inputs (its **local derivative**). It never needs to know what the rest of the network does.
2. **Fan-out means sum.** If a tensor is used in two places (a residual connection, a tied embedding, a weight shared across time steps), its adjoint is the *sum* of the adjoints flowing back from each use.

To run backward you set $\bar L = 1$, then for each node in reverse topological order you take its output adjoint, multiply by the local derivative, and add the result into the adjoint of each input.

### A scalar example by hand

Take the graph above with $x = 2$, $w = 3$, $b = -1$, $y = 4$.

Forward: $a = w x = 6$, $z = a + b = 5$, $h = \mathrm{ReLU}(z) = 5$, $L = \tfrac12 (h - y)^2 = 0.5$.

Backward (each line is "adjoint of output × local derivative"):

- $\bar h = h - y = 1$
- $\bar z = \bar h \cdot \mathbb{1}[z > 0] = 1$
- $\bar a = \bar z \cdot 1 = 1$, and $\bar b = \bar z \cdot 1 = 1$ (addition copies the gradient to both inputs)
- $\bar w = \bar a \cdot x = 2$, and $\bar x = \bar a \cdot w = 3$ (multiplication swaps the other input in)

Two patterns to memorize: **add distributes** the adjoint unchanged; **multiply routes** the adjoint times the *other* input. That is why the backward pass needs the forward values: $\bar w$ needs $x$, so $x$ must be **saved** from the forward pass. This single fact is the origin of activation memory (see "Activation memory" below).

## Reverse-mode autodiff and vector-Jacobian products

### Jacobians are never built

Let one node compute $u = f(v)$ with $v \in \mathbb{R}^n$ and $u \in \mathbb{R}^m$. Its **Jacobian** $J = \partial u / \partial v$ is an $m \times n$ matrix with $J_{ij} = \partial u_i / \partial v_j$ (M01 covers Jacobians). The chain rule in vector form is

$$\bar v^\top = \bar u^\top J, \qquad \text{i.e.} \qquad \bar v = J^\top \bar u.$$

The product $\bar u^\top J$ is a **vector-Jacobian product (VJP)**. Autodiff systems never form $J$. They implement, for each primitive, a function that maps $\bar u$ to $\bar v$ directly. Examples:

| Primitive | Forward | VJP (backward) |
|---|---|---|
| elementwise $u = \sigma(v)$ | $u_i = \sigma(v_i)$ | $\bar v = \bar u \odot \sigma'(v)$ |
| matmul $Y = X W$ | $X \in \mathbb{R}^{B\times n}$, $W \in \mathbb{R}^{n \times m}$ | $\bar X = \bar Y W^\top$, $\bar W = X^\top \bar Y$ |
| sum $u = \sum_i v_i$ | scalar | $\bar v = \bar u \cdot \mathbf{1}$ (broadcast) |
| broadcast add $Y = X + b$ | $b$ added to every row | $\bar b = \sum_{\text{rows}} \bar Y$ |

Why this matters: an elementwise op on a tensor with $n = 10^8$ entries has a $10^8 \times 10^8$ Jacobian (diagonal, but still), which no one could store. Its VJP is one elementwise multiply.

### Forward mode vs reverse mode

There are two ways to apply the chain rule to $L = f_K(\dots f_2(f_1(\theta)))$, with Jacobians $J_1, \dots, J_K$:

$$\nabla_\theta L^\top = \underbrace{1}_{1\times 1} \cdot J_K J_{K-1} \cdots J_1.$$

- **Forward mode** multiplies from the right: it pushes a tangent vector $\dot\theta$ through, computing **Jacobian-vector products (JVPs)** $J_K \cdots J_1 \dot\theta$. One forward-mode pass gives the derivative of *all outputs* with respect to *one input direction*. To get the full gradient of a scalar loss with respect to $N$ parameters you need $N$ passes.
- **Reverse mode** multiplies from the left: it starts from $\bar L = 1$ and pulls a row vector back through, computing VJPs. One reverse pass gives the derivative of *one output* with respect to *all inputs*.

Rule of thumb: the cost of a full Jacobian is (number of passes) × (cost of one pass), and the number of passes is the input dimension for forward mode and the output dimension for reverse mode. Training has $N \approx 3.3 \times 10^{10}$ inputs (parameters of a 32B model) and one output (the scalar loss). Forward mode would need $3.3 \times 10^{10}$ passes; reverse mode needs one. That asymmetry is why every deep learning framework is built around reverse mode, and why "backpropagation" is simply reverse-mode autodiff applied to a network.

The price of reverse mode is memory: the VJPs run in reverse order, so you must keep every intermediate value from the forward pass that some local derivative needs, until backward reaches that node. Forward mode needs no such storage. You trade compute for memory either way, a theme that comes back in gradient checkpointing.

### What backward costs: the 2× rule

For a linear layer $Y = XW$ with $X \in \mathbb{R}^{B \times n}$ and $W \in \mathbb{R}^{n \times m}$, the forward matmul costs $2Bnm$ FLOPs (one multiply and one add per term). The backward needs two matmuls of the same size: $\bar X = \bar Y W^\top$ and $\bar W = X^\top \bar Y$, each $2Bnm$ FLOPs. So backward ≈ 2 × forward, and a training step ≈ 3 × forward. Since a dense transformer's forward costs about $2N$ FLOPs per token ($N$ = parameter count), training costs about $6N$ FLOPs per token. For a 32.8B model on 1 token that is about $2 \times 10^{11}$ FLOPs. M07 derives the $2N$ forward count and M12 uses $6ND$ for compute budgets.

The general theorem (Baur-Strassen, and Griewank's "cheap gradient principle") says reverse mode computes a gradient for at most a small constant times the cost of evaluating the function. In deep learning the backward pass costs about 2× the forward for matmul-dominated models, so forward plus backward is about 3×.

## Worked backprop through a 2-layer MLP by hand

### Matrix gradient rules for a linear layer

PyTorch stores a linear layer weight as $W \in \mathbb{R}^{d_\text{out} \times d_\text{in}}$ and computes $Y = X W^\top + b$ for a batch $X \in \mathbb{R}^{B \times d_\text{in}}$. Given the upstream adjoint $\bar Y \in \mathbb{R}^{B \times d_\text{out}}$:

$$\bar X = \bar Y W, \qquad \bar W = \bar Y^\top X, \qquad \bar b = \sum_{i=1}^{B} \bar Y_{i,:}.$$

Derivation of $\bar W$: $Y_{ij} = \sum_k X_{ik} W_{jk} + b_j$, so $\partial Y_{ij} / \partial W_{jk} = X_{ik}$, and summing over every output that $W_{jk}$ touches gives $\bar W_{jk} = \sum_i \bar Y_{ij} X_{ik} = (\bar Y^\top X)_{jk}$. A fast check is shapes: $\bar W$ must be $d_\text{out} \times d_\text{in}$, and the only product of $\bar Y$ ($B \times d_\text{out}$) and $X$ ($B \times d_\text{in}$) with that shape is $\bar Y^\top X$. Note the sum over the batch: the weight gradient is a sum of per-example outer products.

Two more local rules: ReLU passes the adjoint where its input was positive and zeros it elsewhere, $\bar z = \bar h \odot \mathbb{1}[z > 0]$. Squared error $L = \tfrac12(\hat y - y)^2$ gives $\bar{\hat y} = \hat y - y$.

### The worked example

One example, two inputs, two hidden ReLU units, one output:

$$x = \begin{bmatrix}1 \\ 2\end{bmatrix},\quad W_1 = \begin{bmatrix}0.5 & -0.5 \\ 0.25 & 1.0\end{bmatrix},\quad b_1 = \begin{bmatrix}0 \\ -1\end{bmatrix},\quad w_2 = \begin{bmatrix}1 \\ 2\end{bmatrix},\quad b_2 = 0.5,\quad y = 2.$$

Model: $z_1 = W_1 x + b_1$, $h = \mathrm{ReLU}(z_1)$, $\hat y = w_2^\top h + b_2$, $L = \tfrac12(\hat y - y)^2$.

**Forward.**

- $z_1 = [0.5 \cdot 1 - 0.5 \cdot 2 + 0,\; 0.25 \cdot 1 + 1.0 \cdot 2 - 1] = [-0.5,\; 1.25]$
- $h = [0,\; 1.25]$ (the first unit is off)
- $\hat y = 1 \cdot 0 + 2 \cdot 1.25 + 0.5 = 3.0$
- $L = \tfrac12 (3 - 2)^2 = 0.5$

**Backward.**

- $\bar{\hat y} = \hat y - y = 1$
- $\bar w_2 = \bar{\hat y}\, h = [0,\; 1.25]$, $\bar b_2 = 1$
- $\bar h = \bar{\hat y}\, w_2 = [1,\; 2]$
- $\bar z_1 = \bar h \odot \mathbb{1}[z_1 > 0] = [0,\; 2]$ (the dead unit blocks its gradient)
- $\bar W_1 = \bar z_1 x^\top = \begin{bmatrix}0 & 0 \\ 2 & 4\end{bmatrix}$, $\bar b_1 = [0,\; 2]$
- $\bar x = W_1^\top \bar z_1 = [0.25 \cdot 2,\; 1.0 \cdot 2] = [0.5,\; 2]$

Observe three things. First, the whole first row of $\bar W_1$ is zero: a ReLU unit that is off for an example gets no gradient from it. If it is off for *every* example it is a **dead ReLU** and never recovers. Second, every gradient is proportional to the error $\hat y - y$; with $y = 4$ instead of $2$ all gradients flip sign. Third, $\bar W_1$ is an outer product: rank one per example. A batch gradient is a sum of $B$ such rank-one terms.

### Check it with PyTorch

```python
import torch

x = torch.tensor([1.0, 2.0])
W1 = torch.tensor([[0.5, -0.5], [0.25, 1.0]], requires_grad=True)
b1 = torch.tensor([0.0, -1.0], requires_grad=True)
w2 = torch.tensor([1.0, 2.0], requires_grad=True)
b2 = torch.tensor(0.5, requires_grad=True)

h = torch.relu(W1 @ x + b1)
loss = 0.5 * (w2 @ h + b2 - 2.0) ** 2
loss.backward()
print(W1.grad)  # tensor([[0., 0.], [2., 4.]])
print(w2.grad)  # tensor([0.0000, 1.2500])
```

For anything new you write by hand (a custom kernel, a fused loss), check it with `torch.autograd.gradcheck`, which compares your backward against finite differences $\big(f(\theta + \epsilon e_i) - f(\theta - \epsilon e_i)\big) / 2\epsilon$ in float64.

## How PyTorch autograd works

PyTorch builds the graph **dynamically**: every operation on a tensor that requires grad records itself as it runs ("define-by-run"). There is no separate graph-compilation step, which is why Python control flow (if, for, early exit) just works.

### Tensors, requires_grad and grad_fn

- A tensor you create with `requires_grad=True`, such as an `nn.Parameter`, is a **leaf**. Its `grad_fn` is `None` and backward writes its gradient into `.grad`.
- Every tensor produced by an operation on a grad-requiring input gets a `grad_fn`: a node object (for example `MulBackward0`, `AddmmBackward0`) that holds the VJP for that op and pointers (`next_functions`) to the nodes of its inputs. These pointers *are* the graph.
- Each node keeps the tensors its VJP needs in **saved tensors** (for `mul`, the two inputs; for `relu`, its output; for `addmm`, the input and the weight). This is where activation memory lives.
- `loss.backward()` runs the engine: it topologically sorts the nodes reachable from `loss.grad_fn`, calls each node's backward with the incoming adjoint, sums adjoints at fan-in, and writes results into the leaves' `.grad`.

```python
import torch

x = torch.randn(3, requires_grad=True)
y = (x * 2).relu().sum()
print(y.grad_fn)                     # <SumBackward0 ...>
print(y.grad_fn.next_functions)      # ((<ReluBackward0 ...>, 0),)
y.backward()
print(x.grad)                        # 2 where x > 0, else 0
```

### Gradient accumulation and zero_grad

Backward **adds** into `.grad`; it does not overwrite. This is a feature: to get the gradient of a batch too big for memory, you run forward and backward on several micro-batches and let the gradients accumulate, then take one optimizer step (**gradient accumulation**). It is also a classic bug: forget `optimizer.zero_grad()` (which by default sets `.grad = None`) and each step uses the sum of all past gradients. If you accumulate over $k$ micro-batches, scale each micro-batch loss by $1/k$ (or divide gradients by $k$) so the result equals the mean over the full batch.

### retain_graph and higher-order gradients

By default `backward()` **frees the saved tensors** of the graph as it goes, to release memory as early as possible. Calling backward a second time on the same graph then raises an error ("Trying to backward through the graph a second time"). `loss.backward(retain_graph=True)` keeps them, which you need when two losses share part of a graph and you call backward on each separately. Usually the better fix is to add the losses and call backward once.

`torch.autograd.grad(outputs, inputs, create_graph=True)` returns gradients as tensors *and* records the backward ops themselves in the graph, so you can differentiate again (Hessian-vector products, gradient penalties, meta-learning). LLM pretraining almost never needs second derivatives.

### no_grad, inference_mode and detach

- `with torch.no_grad():` runs operations without recording a graph and without saving tensors. Use it for evaluation and for in-place parameter updates inside a hand-written optimizer.
- `with torch.inference_mode():` is a stricter, faster `no_grad`: tensors created inside are marked as inference tensors and can never enter autograd later. Use it for serving and generation.
- `t.detach()` returns a tensor that shares storage with `t` but is cut from the graph: gradients stop there. Use it for targets that must be treated as constants (for example a frozen reference model's log-probs in DPO, M16).
- `model.eval()` is unrelated to gradients: it switches modules like dropout and BatchNorm to inference behavior. You usually want both `model.eval()` and `torch.no_grad()` at evaluation time.

### Custom autograd Functions

When you write a fused kernel, you tell autograd its VJP by subclassing `torch.autograd.Function`:

```python
import torch

class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)          # what backward will need
        return x * x

    @staticmethod
    def backward(ctx, grad_out):          # grad_out is the adjoint of the output
        (x,) = ctx.saved_tensors
        return grad_out * 2 * x           # VJP: adjoint times local derivative

x = torch.randn(4, dtype=torch.float64, requires_grad=True)
assert torch.autograd.gradcheck(Square.apply, (x,))
```

`ctx.save_for_backward` is the explicit version of what every built-in op does. FlashAttention, fused RMSNorm and fused cross-entropy kernels are custom Functions whose main trick is choosing to save *less* and recompute more.

`torch.compile` does not change these semantics. Its AOTAutograd step traces the forward and backward into one joint graph ahead of time, which lets the compiler decide which intermediates to save and which to recompute.

## Activation memory and gradient checkpointing

### Why activations dominate

Training memory has four parts (M13 does the full breakdown):

1. Parameters (bf16: 2 bytes/param).
2. Gradients (2-4 bytes/param).
3. Optimizer state (AdamW in mixed precision: fp32 master weights plus two fp32 moments, 12 bytes/param).
4. **Activations**: the saved tensors from the forward pass.

Items 1-3 scale with the parameter count $N$ and are fixed. They can be sharded across GPUs with ZeRO/FSDP. Activations scale with **tokens in flight** × **layers** × **width**: roughly $s \cdot b \cdot L \cdot h$ times a constant, where $s$ is sequence length, $b$ the micro-batch size in sequences, $L$ the number of layers and $h$ the hidden size. Double the context length and activation memory doubles while weight memory stays the same. At the long sequence lengths of modern pretraining, activations are the term you fight.

### What gets saved, layer by layer

From the VJP rules: a linear layer saves its **input** (to compute $\bar W = \bar Y^\top X$); an elementwise nonlinearity saves its input or output; a norm saves its input (and small per-token statistics). Count elements per token for one pre-norm decoder layer with RMSNorm, attention and a SwiGLU MLP (M04 explains SwiGLU), in 16-bit precision, ignoring small terms (norm statistics, softmax log-sum-exp):

- Attention sub-block: norm input $h$, norm output $h$ (input to the QKV projections), $Q$ ($d_q$), $K$ and $V$ ($d_{kv}$ each), attention output ($d_q$, input to the output projection). Total $2h + 2d_q + 2d_{kv}$.
- MLP sub-block: norm input $h$, norm output $h$ (input to gate and up projections), gate pre-activation $f$, up projection $f$, their gated product $f$ (input to the down projection). Total $2h + 3f$.

Here $d_q$ = (query heads × head dim), $d_{kv}$ = (KV heads × head dim) and $f$ = MLP intermediate size. With FlashAttention, the $s \times s$ attention matrix is never stored (M09); without it, attention scores and softmax would add $O(a s^2)$ per layer, with $a$ the number of heads.

### Worked example: Qwen3-32B at 4k context

Qwen3-32B (published config): $h = 5120$, $L = 64$, 64 query heads and 8 KV heads of dim 128 (so $d_q = 8192$, $d_{kv} = 1024$), $f = 25600$, vocabulary 151,936.

- Per token per layer: $2(5120) + 2(8192) + 2(1024) + 2(5120) + 3(25600) = 115{,}712$ elements = 231,424 bytes ≈ 231 KB in bf16.
- Per token, all 64 layers: ≈ 14.8 MB.
- One sequence of $s = 4096$ tokens: $4096 \times 14.8\ \text{MB} \approx 60.7\ \text{GB}$.

Compare: the bf16 weights of the whole 32.8B model are 65.6 GB, and they get sharded over many GPUs. A *single* 4k-token sequence needs about as much activation memory as all the weights, and an 80 GB H100 cannot hold it next to anything else. The logits add more: $4096 \times 151{,}936$ fp32 values ≈ 2.5 GB, which is why fused cross-entropy kernels that never materialize all logits are common.

The classic reference count is from Korthikanti et al. (2022): for a GPT-style layer with a $4h$ GELU MLP, dropout and 16-bit activations, activation memory per layer is

$$s b h \left(34 + \frac{5 a s}{h}\right) \text{ bytes}.$$

The $5as/h$ term is the stored softmax output, its dropout mask and the dropout output (the $s \times s$ attention tensors). For $a = 64$, $s = 4096$, $h = 5120$ it is $256$, which dwarfs the 34: that is why FlashAttention, which never stores scores, was so important. Dropping it, $34 s b h L = 34 \times 4096 \times 5120 \times 64 \approx 45.6$ GB for one sequence of a 64-layer, $h = 5120$ model. Our SwiGLU/GQA count is larger mainly because Qwen3-32B's MLP is $5h$ wide with three matrices.

### Gradient checkpointing

**Gradient checkpointing** (activation recomputation; Chen et al., 2016) keeps only some activations ("checkpoints") from the forward pass and recomputes the rest during backward by re-running the forward of each segment.

- **Full recomputation, one checkpoint per layer:** save only each layer's input ($h$ elements per token). Memory becomes $2 s b h L$ bytes in bf16 plus one layer's worth of full activations during its backward. For Qwen3-32B at 4096 tokens: $2 \times 4096 \times 5120 \times 64 \approx 2.7$ GB plus ≈ 0.95 GB for the layer being processed, down from ≈ 60.7 GB. Cost: one extra forward pass, so a step goes from 3 to about 4 forward-equivalents, ≈ 33% more compute.
- **$\sqrt{L}$ segments** (Chen et al.): checkpoint every $\sqrt{L}$ layers, giving $O(\sqrt{L})$ memory for one extra forward.
- **Selective recomputation** (Korthikanti et al., 2022): save the outputs that are expensive to recompute (the large linear-layer matmuls) and recompute only the parts that are cheap in FLOPs but large in memory. In the paper this is the attention core (scores, softmax, dropout, the product with $V$), which removes the $5as/h$ term for 1.6-2.7% extra FLOPs on their GPT-3 175B and MT-NLG 530B configs. Later stacks apply the same idea to norms and activation functions.

```python
import torch
from torch.utils.checkpoint import checkpoint

class Block(torch.nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.ff = torch.nn.Sequential(torch.nn.Linear(d, 4 * d), torch.nn.GELU(),
                                      torch.nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Saves only x; the MLP internals are recomputed during backward.
        return x + checkpoint(self.ff, x, use_reentrant=False)
```

PyTorch asks you to pass `use_reentrant` explicitly and recommends `use_reentrant=False`. For selective recomputation it offers `create_selective_checkpoint_contexts`, which takes a policy saying which ops to save (for example matmuls) and which to recompute. M13 covers how recomputation combines with tensor, sequence and pipeline parallelism.

Recomputed FLOPs keep the GPU busy but do no new work for the model. Reports therefore split utilization. **MFU** (model FLOPs utilization) counts only the FLOPs the model needs (about $6N$ per token). **HFU** (hardware FLOPs utilization) also counts recomputation. The [Mistral Large 4 technical report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) (late 2026) says its 36% MFU excludes recomputation. With full recomputation (4 forward-equivalents instead of 3), MFU is about 3/4 of HFU.

### Beyond recomputation: offload and compress saved tensors

Recomputation answers one question: where does a saved tensor wait until backward needs it? There are other answers, and 2026 training stacks choose per tensor, sometimes combining two (Kimi K3 stores most activations in FP8 *and* offloads them):

| Policy | Where the tensor waits | What it costs | Exact gradient? |
|---|---|---|---|
| Save | GPU memory (HBM) | memory | yes |
| Recompute | nowhere; the segment's forward runs again | FLOPs | yes |
| Offload | host (CPU) RAM, or another GPU's memory | link bandwidth; the copy must overlap with compute | yes |
| Quantize | GPU memory, in a smaller format such as FP8 | quantize/dequantize kernels | **no** |

The last column is the one to remember. Recompute and offload return the same bits, so the gradient does not change. If you store $X$ in FP8, the VJP $\bar W = \bar Y^\top X$ uses a rounded copy of $X$, and the gradient itself changes. That is a low-precision approximation that you must validate with loss curves (M12), like any other.

PyTorch gives you the hook for all of this: `torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)`. Inside the context, every tensor that autograd saves goes through `pack_hook` (called once, at save time), and backward gets it back through `unpack_hook`. `torch.autograd.graph.save_on_cpu(pin_memory=True)` is the built-in offload version. The selective-checkpointing `CheckpointPolicy` enum has `MUST_CPU_OFFLOAD` and `PREFER_CPU_OFFLOAD` next to the save and recompute options. In PyTorch 2.16, `checkpoint` raises an error if selective checkpointing saves a tensor while one of your hooks is active, until you pass `respect_saved_tensors_hooks=True` or `False`.

```python
import torch

def pack(t: torch.Tensor) -> tuple[torch.device, torch.Tensor]:
    return t.device, t.to("cpu")          # runs once, when autograd saves t

def unpack(packed: tuple[torch.device, torch.Tensor]) -> torch.Tensor:
    device, t_cpu = packed
    return t_cpu.to(device)               # runs when backward needs t

lin = torch.nn.Linear(512, 512)
x = torch.randn(64, 512, requires_grad=True)
with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
    loss = torch.relu(lin(x)).sum()       # saved tensors now wait on the CPU
loss.backward()                           # same gradients as without hooks
```

Offload is free only if the copy hides behind compute. A worked check for one Qwen3-32B layer and one 4,096-token sequence, with two *assumed* round numbers: a 50 GB/s host link and 400 TFLOP/s achieved matmul throughput. The layer has about 0.49B parameters, so its forward costs $2 \times 0.49 \times 10^9 \times 4096 \approx 4.0 \times 10^{12}$ FLOPs ≈ 10 ms. Its saved activations are ≈ 0.95 GB (from the count above), which take ≈ 19 ms to copy. The copy is about twice as slow as the compute, so you would offload only some tensors, or use a faster link. This is why labs offload selectively and why fast CPU-GPU links (such as NVLink-C2C on Grace-Blackwell) matter.

## Vanishing and exploding gradients

### Products of Jacobians

For a deep stack $h_\ell = f_\ell(h_{\ell-1})$, the gradient reaching layer 1 is

$$\bar h_0 = J_1^\top J_2^\top \cdots J_L^\top \, \bar h_L.$$

A product of $L$ matrices behaves like a product of $L$ numbers. If the typical gain $\|J_\ell\|$ is $0.9$, after $L = 64$ layers the gradient shrinks by $0.9^{64} \approx 1.2 \times 10^{-3}$ (**vanishing**); if it is $1.1$, it grows by $1.1^{64} \approx 445$ (**exploding**). Vanishing means early layers stop learning. Exploding means loss spikes and NaNs. Causes:

- **Saturating activations.** $\tanh'(z) \to 0$ and $\sigma'(z) \le 0.25$: once units saturate, each layer multiplies the gradient by a small number. This is what killed deep sigmoid networks and long RNNs (Hochreiter, 1991; Bengio et al., 1994).
- **Badly scaled weights.** Each linear layer multiplies variance by roughly $n \cdot \mathrm{Var}(W)$. Too large and activations and gradients explode; too small and they vanish.

### Xavier and He initialization

Derive the right scale. Let $y_j = \sum_{k=1}^{n_\text{in}} W_{jk} x_k$, with weights i.i.d. with mean 0 and variance $\sigma^2$, independent of inputs with mean 0 and variance $v$. Then

$$\mathrm{Var}(y_j) = n_\text{in}\, \sigma^2\, v.$$

To keep the forward variance constant, set $\sigma^2 = 1 / n_\text{in}$ (**LeCun init**). Backward, $\bar x = W^\top \bar y$ sums over $n_\text{out}$ terms, so constant gradient variance needs $\sigma^2 = 1/n_\text{out}$. **Xavier/Glorot** (2010) compromises:

$$\sigma^2 = \frac{2}{n_\text{in} + n_\text{out}}.$$

ReLU zeros half its inputs, so $\mathbb{E}[\mathrm{ReLU}(z)^2] = \tfrac12 \mathrm{Var}(z)$ for symmetric $z$. To compensate, **He/Kaiming** (2015) doubles the variance:

$$\sigma^2 = \frac{2}{n_\text{in}}.$$

Numbers for $n_\text{in} = n_\text{out} = 5120$ (a 32B model's width): LeCun and Xavier give $\sigma = \sqrt{1/5120} \approx 0.0140$; He gives $\sigma = \sqrt{2/5120} \approx 0.0198$. Note that the famous LLM default $\sigma = 0.02$ is close to He init at this width, but about 2.5× larger than $1/\sqrt{n} \approx 0.008$ at width 16,384.

```python
import torch

d = 1024
for name, std in [("tiny", 0.002), ("lecun", d ** -0.5), ("big", 0.05)]:
    x = torch.randn(256, d)
    for _ in range(32):                      # 32 linear layers, no residuals
        x = x @ (torch.randn(d, d) * std)
    print(name, x.std().item())              # vanishes, stays ~1, explodes
```

### Initialization for transformers

Transformers add two twists. Normalization layers (M04) rescale activations, which takes care of the forward scale inside each block. But the residual stream sums the outputs of all $2L$ sub-blocks (attention and MLP in each of $L$ layers). If each adds variance $v$, the stream's variance grows like $2Lv$, and at init the last layers' updates dominate. Fixes in use:

- **Small init.** Draw weights from $\mathcal{N}(0, \sigma^2)$ with $\sigma$ smaller than He. GPT-NeoX's "small_init" uses $\sigma = \sqrt{2/(5d)}$, from Nguyen and Salazar (2019, "Transformers without Tears"); for $d = 5120$ that is ≈ 0.0088. Many released configs list $\sigma = 0.02$. DeepSeek-V3 (2024) reports initializing all parameters with standard deviation 0.006.
- **Scaled residual init.** Initialize the *output* projection of each sub-block (attention out-proj and MLP down-proj) with a smaller std so each block starts close to the identity. GPT-2 (2019) scales the residual-layer weights by $1/\sqrt{N}$ with $N$ the number of residual layers. Megatron-LM and nanoGPT use $\sigma / \sqrt{2L}$ for those layers; with $\sigma = 0.02$ and $L = 64$ that is $0.02/\sqrt{128} \approx 0.00177$. The variance each block adds is then $\propto 1/(2L)$, so the total over $2L$ blocks stays $O(1)$.
- **Plain init plus better norms.** OLMo 2 (2024-2025) went the other way: it *dropped* its depth-scaled init and initializes every parameter from a truncated $\mathcal{N}(0, 0.02^2)$, together with norm placement changes and QK-norm. The team reports fewer loss spikes and a gradient-norm spike score falling from 0.40 to 0.03 in their ablation. The lesson: initialization, normalization placement and learning rate interact, and you validate the combination with small runs (M12).
- **muP** (maximal update parametrization) chooses init scales and per-layer learning rates as functions of width so that hyperparameters tuned on a small model transfer to a big one. See M12.

### Residual connections

A **residual connection** computes $h_\ell = h_{\ell-1} + F_\ell(h_{\ell-1})$ instead of $h_\ell = F_\ell(h_{\ell-1})$ (He et al., 2015). The Jacobian becomes

$$\frac{\partial h_\ell}{\partial h_{\ell-1}} = I + \frac{\partial F_\ell}{\partial h_{\ell-1}},$$

and the gradient to the first layer is $\prod_\ell (I + J_{F_\ell})^\top \bar h_L$. Expand the product: it contains the identity term $\bar h_L$ itself, plus a sum over every subset of blocks. There is always a direct path from the loss to every layer that multiplies by $I$, not by a possibly-small $J$. In graph terms: the add node copies the adjoint unchanged to the skip branch ("add distributes"), so the gradient reaches the bottom of a 64-layer stack at full strength. That is what makes 60-120-layer transformers trainable at all. With a small output-projection init, each $F_\ell$ starts near zero and the whole network starts near the identity map, which is an easy, well-conditioned starting point. M04 develops the "residual stream" view of the same structure.

The identity path is the property to protect when you change the residual. The 2025-2026 widened residuals (M04) keep $n$ parallel streams. Hyper-Connections and mHC mix them with a learned $n \times n$ matrix $H_\ell$ at every sub-block, so the skip path through the network becomes the product $H_L \cdots H_1$ instead of $I$. If the $H_\ell$ are unconstrained, that product can vanish or explode exactly like a product of Jacobians, and the original Hyper-Connections were unstable at scale. DeepSeek's mHC (December 2025, used in DeepSeek-V4) forces each $H_\ell$ to be doubly stochastic (non-negative, rows and columns summing to 1). Any product of such matrices is again doubly stochastic, with largest singular value exactly 1. So the skip path can never amplify the gradient, and it always carries the mean over the streams through unchanged, whatever the depth (the mHC paper calls this "norm preservation" and "compositional closure").

Qwen's **Gated Residual** (GR; Qwen3.8-Flash-Next design report, [arXiv 2608.30320](https://arxiv.org/abs/2608.30320), Aug 2026) takes the other route and drops the mixing matrix. It keeps 4 branches. A block reads them through an elementwise sigmoid gate and adds its output $y$ to each branch with one scalar, $R_i \leftarrow R_i + s_i y$. No matrix ever mixes the branches, so each branch keeps a plain identity skip path, exactly as in an ordinary residual. In the report's ablation, removing the mixing matrix cost nothing. It also removed one read of the whole residual state per block, and GR needed no special initialization. Two ways to protect the identity path, then: constrain the mixing (mHC) or remove it (GR).

Normalization placement matters for the gradient path too. In **post-norm** ($h_\ell = \mathrm{Norm}(h_{\ell-1} + F(h_{\ell-1}))$, the 2017 Transformer) the norm sits on the main path and rescales the gradient at every layer, which needs careful learning-rate warmup. **Pre-norm** ($h_\ell = h_{\ell-1} + F(\mathrm{Norm}(h_{\ell-1}))$) keeps the skip path clean and is the default for LLMs (M07, M10).

## How frontier labs do it

- **Reverse mode everywhere, with fused custom backward kernels.** All frontier training stacks (Megatron-LM, TorchTitan, DeepSpeed, JAX-based stacks) run reverse-mode autodiff with hand-written backward kernels for attention (FlashAttention 2/3, and [FlashAttention-4](https://arxiv.org/abs/2603.05451) for Blackwell GPUs in March 2026, which cuts shared-memory traffic and atomic adds in the backward pass), norms, activation functions and cross-entropy. The kernels save fewer tensors and recompute the cheap ones.
- **Activation recomputation is standard.** Megatron-LM provides full and selective recomputation (Korthikanti et al., 2022). DeepSeek-V3 (Dec 2024) recomputes all RMSNorm operations and MLA up-projections during backpropagation so it does not have to store their outputs, and in its MoE layers caches only the inputs of the SwiGLU operator and recomputes its output in the backward pass. PyTorch-native stacks (TorchTitan) expose full and selective policies and pick per-region what to keep.
- **2026: recomputation at tensor level, and new architectures shaped by activation memory.** DeepSeek-V4 (April 2026, [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)) describes a framework where developers write only the forward pass and mark single tensors for checkpointing. The framework traces the graph with TorchFX, finds the smallest subgraph that recomputes each marked tensor, and inserts it before the matching gradient computation. V4's 4-stream mHC residual (M04) would make residual activations 4× larger, so V4 recomputes most hidden states between layers and all normalized layer inputs. Kimi's Attention Residuals ([arXiv 2603.15031](https://arxiv.org/abs/2603.15031), March 2026) show the same pressure from the other side. Attending over all earlier layer outputs costs no extra memory in plain training, because backward keeps those outputs anyway. Under recomputation and pipeline parallelism, however, they would have to be kept and sent between GPUs, so Kimi groups layers into blocks and keeps only one summary per block.
- **July-December 2026: every saved tensor gets a storage policy.** Kimi K3 (July 2026, [arXiv 2607.24653](https://arxiv.org/abs/2607.24653)) puts all saved activations behind one "unified activation manager". Recomputation, quantization and offload (to host or to remote memory) are storage policies that it combines per tensor. In K3, most activations are stored in block-wise FP8 and offloaded, and element-wise operators are recomputed. The MoE layers save only the dispatch input and recompute the grouped-GEMM input in backward. With interleaved 1F1B pipelining, early pipeline ranks hold more activations, so K3 moves some of them into other pipeline ranks' memory. Mistral Large 4 (late 2026 report) uses fine-grained recomputation plus activation CPU offload over the NVLink-C2C link to the Grace CPU of its GB200 nodes. NexTron (Physion Labs, Dec 2026, [arXiv 2612.20313](https://arxiv.org/abs/2612.20313)) moves the other memory term instead. It keeps persistent model states in host RAM and only the working set in GPU memory, which the authors say leaves room for larger batches and less recomputation. They report up to 54.9% BF16 MFU and 1.13-6.6× the per-GPU throughput of Megatron Bridge, on 4B to 2.8T models. These are one team's numbers, not yet reproduced by others.
- **Init.** GPT-2 (2019) introduced $1/\sqrt{N}$ scaling of residual-layer weights; Megatron-LM and nanoGPT use $\sigma/\sqrt{2L}$ for output projections. DeepSeek-V3 reports std 0.006 for all parameters. OLMo 2 (arXiv Jan 2025) uses $\mathcal{N}(0, 0.02^2)$ for every parameter after finding its older depth-scaled init less stable. The Hugging Face configs of Qwen3, Llama 3.1, OLMo 2/3, DeepSeek-V3 and Kimi K2 all list `initializer_range = 0.02`. That field only controls how the library initializes new weights, so do not read it as each lab's exact pretraining init.
- **Stability tools on top of init.** OLMo 2 pairs its init with reordered norms, QK-norm and no weight decay on embeddings. Qwen3 and Gemma 3 use QK-norm. Kimi K2 uses MuonClip (M02). DeepSeek-V4 (2026) applies RMSNorm to every query head and to the compressed KV entries, so it does not need QK-Clip, and it clamps the SwiGLU branches to remove activation outliers (M04). Qwen3.8-Flash-Next (Aug 2026) reports a full-scale run with no loss spike and no unusual gradient-norm swings, without QK-clip or SwiGLU-clip. In its stress test (a 28-layer MoE held at 4× its optimal learning rate), the older AdamW recipe spiked 183 times per 10k steps, and the Muon + Gated Residual recipe had zero loss spikes. The report names the GR gate as a key reason. These are covered in M10 and M12.
- **Gradient clipping** at global norm 1.0 is used in most published recipes (DeepSeek-V3 and OLMo 2 both report 1.0) as a guard against the occasional exploding step (M02).

## Common mistakes and misconceptions

- "Backprop is a different algorithm from autodiff" → Backpropagation is reverse-mode automatic differentiation applied to a neural network's graph; nothing more.
- "The backward pass computes Jacobian matrices" → It computes vector-Jacobian products directly; full Jacobians of large tensors are never formed.
- "Backward costs about the same as forward" → For matmul-heavy models backward is about 2× forward (one matmul for $\bar X$, one for $\bar W$), so a training step is about 3× forward, or 4× with full recomputation.
- "`.backward()` overwrites `.grad`" → It accumulates into `.grad`. You must zero gradients between optimizer steps, and you can use this to accumulate micro-batches on purpose.
- "`model.eval()` turns off gradients" → `eval()` only changes module behavior (dropout, BatchNorm). Use `torch.no_grad()` or `torch.inference_mode()` to stop graph recording.
- "Training memory is mostly weights and optimizer state" → For long sequences, activations dominate: a single 4k-token sequence through Qwen3-32B saves about 60 GB of activations without recomputation, about the size of the bf16 weights.
- "Gradient checkpointing is an approximation" → It is exact: it recomputes the same values (same RNG state for dropout), and it only costs extra compute. Offloading is exact too. Storing saved tensors in FP8 (as Kimi K3 does) is the approximation.
- "Any random init works if you have normalization" → The residual stream still accumulates variance over $2L$ sub-blocks. Init scale, output-projection scaling and norm placement decide whether a deep model trains stably.

## Lab

Lab L01 builds a scalar autograd engine in the spirit of micrograd: a `Value` class that supports `+`, `*`, `pow`, `tanh`, `relu`, `exp` and `log`, a backward pass ordered by topological sort, a tiny MLP trained on a toy dataset, and gradient checks against PyTorch. Path: `labs/l01_autograd/`.

One difference from PyTorch: the lab's `Value.backward` sets every `.grad` in the graph to 0 before it runs, so calling it twice does not accumulate.

- Check the reference solution: `uv run pytest tests/labs/test_l01_autograd.py`
- Check your attempt: `LAB_TARGET=exercise uv run pytest tests/labs/test_l01_autograd.py`

## Read more

- [Automatic differentiation in machine learning: a survey (Baydin et al., 2015)](https://arxiv.org/abs/1502.05767) — the clearest treatment of forward vs reverse mode, JVPs and VJPs.
- [PyTorch: Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) — official notes on saved tensors, `grad_fn`, no-grad and inference modes, in-place ops.
- [PyTorch: torch.utils.checkpoint](https://docs.pytorch.org/docs/stable/checkpoint.html) — the checkpoint API, `use_reentrant`, and selective activation checkpointing.
- [Training Deep Nets with Sublinear Memory Cost (Chen et al., 2016)](https://arxiv.org/abs/1604.06174) — gradient checkpointing and the $O(\sqrt{L})$ memory schedule.
- [Reducing Activation Recomputation in Large Transformer Models (Korthikanti et al., 2022)](https://arxiv.org/abs/2205.05198) — the $sbh(34 + 5as/h)$ activation count and selective recomputation.
- [Understanding the difficulty of training deep feedforward neural networks (Glorot and Bengio, 2010)](https://proceedings.mlr.press/v9/glorot10a.html) — Xavier init and the variance argument.
- [Delving Deep into Rectifiers (He et al., 2015)](https://arxiv.org/abs/1502.01852) — He/Kaiming init for ReLU networks.
- [Deep Residual Learning for Image Recognition (He et al., 2015)](https://arxiv.org/abs/1512.03385) — residual connections.
- [2 OLMo 2 Furious (OLMo Team, 2025)](https://arxiv.org/abs/2501.00656) — an open, ablated account of init and stability choices for 7-32B models.
- [DeepSeek-V3 Technical Report (2024)](https://arxiv.org/abs/2412.19437) — section 3.2.3 on recomputation and memory saving at 671B scale.
- [mHC: Manifold-Constrained Hyper-Connections (DeepSeek, 2025)](https://arxiv.org/abs/2512.24880) — why an unconstrained widened residual breaks the identity path, the doubly stochastic fix, and recomputation of the wider residual state.
- [On the Design of Qwen3.8-Next Architecture (Qwen Team, 2026)](https://arxiv.org/abs/2608.30320) — the Gated Residual, which widens the residual without a mixing matrix, and the stress tests that check its stability.

## Key terms

- **Computational graph** — DAG of primitive operations from inputs and parameters to the loss.
- **Adjoint** — $\bar v = \partial L / \partial v$, the gradient of the loss with respect to an intermediate value; same shape as $v$.
- **Local derivative** — derivative of one node's output with respect to its own inputs.
- **Vector-Jacobian product (VJP)** — $\bar u^\top J$; what each node's backward computes without forming $J$.
- **Jacobian-vector product (JVP)** — $J \dot v$; the forward-mode primitive.
- **Reverse-mode autodiff** — computes the gradient of one output with respect to all inputs in one backward pass; backpropagation.
- **Leaf tensor** — a tensor created by the user (for example a parameter) whose `.grad` is filled by backward.
- **grad_fn** — the autograd node attached to a non-leaf tensor that holds its VJP and links to its inputs' nodes.
- **Saved tensors** — forward values kept for use in backward; the source of activation memory.
- **Gradient accumulation** — summing gradients over several micro-batches before one optimizer step.
- **Gradient checkpointing (activation recomputation)** — saving only some activations and recomputing the rest during backward.
- **Activation offloading** — moving saved tensors to host RAM or another device after forward and copying them back for backward; exact, but costs link bandwidth.
- **MFU / HFU** — model / hardware FLOPs utilization; HFU also counts recomputed FLOPs, MFU does not.
- **Vanishing / exploding gradients** — gradients shrinking or growing exponentially with depth because of repeated Jacobian products.
- **Xavier / He initialization** — weight variance $2/(n_\text{in}+n_\text{out})$ or $2/n_\text{in}$, chosen to keep signal variance constant across layers.
- **Scaled residual init** — smaller init std (for example $\sigma/\sqrt{2L}$) for sub-block output projections so the residual stream does not grow with depth.
- **Residual connection** — $h_\ell = h_{\ell-1} + F(h_{\ell-1})$; gives the gradient an identity path through every layer.
- **Doubly stochastic mixing (mHC)** — constraining a widened residual's stream-mixing matrix so rows and columns sum to 1; the skip path then has spectral norm at most 1 and keeps the mean over streams, at any depth.
