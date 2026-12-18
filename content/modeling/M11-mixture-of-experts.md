# M11 · Mixture of Experts

> Almost every open frontier model of 2025-2026 above ~30B parameters (DeepSeek-V3/V4, Qwen3-235B-A22B, Kimi K2, gpt-oss, Llama 4) is a mixture of experts, so before you commit to a 30-40B design you must know what an MoE buys you, what it costs you in engineering, and when a dense 32B is still the better choice.

## Learning goals

- You can explain the difference between total and active parameters and count both for a real MoE config (Mixtral 8x7B, Qwen3-30B-A3B, DeepSeek-V3).
- You can write a top-k router with softmax or sigmoid scores, and say why DeepSeek-V3 and Kimi K2 use sigmoid scores with normalized gates.
- You can explain fine-grained experts and shared experts (DeepSeekMoE) and why they improve specialization.
- You can derive the Switch-style load-balancing loss, implement auxiliary-loss-free bias balancing, and compute expert capacity and dropped tokens for a given capacity factor.
- You can describe expert parallelism, estimate the all-to-all traffic of one MoE layer, and explain node-limited routing.
- You can reason about MoE inference: memory vs compute, how batch size changes which experts are loaded, and when MoE decoding is memory-bound.
- You can make and defend the choice between a dense 32B and an MoE such as 30B-A3B for your own model.

## Watch first

- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 4: Mixture of experts](https://www.youtube.com/watch?v=LPv1KfUXLCo) — Tatsunori Hashimoto, Stanford Online, ~82 min. The best single overview: why MoEs won, routing variants, balancing losses, DeepSeek-V1 to V3 in sequence. Watch for the argument that "FLOPs are not parameters".
- [Stanford CS25: V4 I Demystifying Mixtral of Experts](https://www.youtube.com/watch?v=RcJ1YXHLv5o) — Albert Jiang (Mistral AI), Stanford Online, ~65 min. An author talk on Mixtral 8x7B: top-2 routing, what the experts do (and do not) specialize in, and serving.
- [A Visual Guide to Mixture of Experts (MoE) in LLMs](https://www.youtube.com/watch?v=sOPDGQjFcuM) — Maarten Grootendorst, ~20 min. Fast visual intuition for routers, top-k, load balancing, capacity and the Switch Transformer. Good before the CS336 lecture.
- [Mistral / Mixtral Explained: Sliding Window Attention, Sparse Mixture of Experts, Rolling Buffer](https://www.youtube.com/watch?v=UiX8K-xBUpE) — Umar Jamil, ~86 min. Watch the sparse-MoE part: a line-by-line walk through a reference MoE forward pass and the gating math.
- [Stanford CS25: V1 I Mixture of Experts (MoE) paradigm and the Switch Transformer](https://www.youtube.com/watch?v=U8J32Z3qV8s) — Barret Zoph and Irwan Bello (Google), Stanford Online, ~66 min. The origin of capacity factor, the auxiliary loss and the router z-loss, told by the people who made them work at scale.

## Dense vs sparse: total and active parameters

### The idea in one picture

In a dense transformer every token goes through every weight. In M07 you saw that roughly two thirds of the parameters of a modern block are in the MLP (also called the FFN). A **mixture-of-experts (MoE)** layer replaces that one MLP with $E$ smaller or same-size MLPs called **experts**, plus a tiny **router** that picks $k$ of them for each token. The token is processed only by its $k$ experts, and their outputs are added together with router weights.

```mermaid
flowchart LR
  X["token hidden state x (d)"] --> R["router: scores = f(W_r x)"]
  R -->|top-k ids + gates| D{dispatch}
  X --> D
  D --> E1["expert 1 (SwiGLU)"]
  D --> E2["expert 2"]
  D --> E3["..."]
  D --> EE["expert E"]
  X --> S["shared expert (always on)"]
  E1 --> C["combine: sum of g_i * expert_i(x)"]
  E2 --> C
  EE --> C
  S --> C
  C --> Y["y, added to the residual stream"]
```

Attention, norms and embeddings stay dense. Only the MLP becomes sparse. This gives you a model with many more **total parameters** (everything stored) than **active parameters** (everything a single token touches). The point is to decouple two things that are tied together in a dense model:

- **Capacity** (how much the model can store) grows with total parameters. M12 cites a result that a transformer stores about 2 bits of knowledge per parameter, so more parameters means more facts and skills.
- **Compute per token** grows with active parameters: a forward pass costs about $2N_{\text{active}}$ FLOPs per token, and training costs about $6N_{\text{active}}$ (M07, M12).

An MoE buys capacity without paying the matching compute. You pay in memory (all experts must live somewhere), communication (tokens must travel to their experts) and engineering complexity.

### Counting total and active parameters

Let $d$ be the model width, $d_e$ the hidden width of one expert, $L$ the number of layers, $E$ the routed experts per MoE layer, $k$ the routed experts per token and $S$ the shared experts. A SwiGLU expert has three matrices ($W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d_e \times d}$, $W_{\text{down}} \in \mathbb{R}^{d \times d_e}$), so

$$P_{\text{expert}} = 3\, d\, d_e .$$

The router is one matrix $W_r \in \mathbb{R}^{E \times d}$, so $P_{\text{router}} = E d$ (negligible). Per MoE layer:

$$P^{\text{total}}_{\text{MoE layer}} = (E + S)\cdot 3 d d_e + E d, \qquad P^{\text{active}}_{\text{MoE layer}} = (k + S)\cdot 3 d d_e + E d .$$

Add the attention, norms and embeddings (all always active, with the M07 formulas) to get the totals. The ratio $E/k$ is often called the **sparsity**; Kimi K2 calls $384/8 = 48$ its sparsity.

### Worked example: Mixtral 8x7B and Qwen3-30B-A3B

**Mixtral 8x7B** (Mistral AI, 2024): $d = 4096$, $L = 32$, $E = 8$, $k = 2$, $d_e = 14{,}336$, no shared experts, GQA with 32 query and 8 KV heads of size 128, vocabulary 32,000, untied embeddings.

- One expert: $3 \times 4096 \times 14{,}336 = 176.2\text{M}$ parameters.
- Experts in all layers: $8 \times 32 \times 176.2\text{M} = 45.1\text{B}$.
- Attention per layer: $W_Q, W_O$ are $4096 \times 4096$, $W_K, W_V$ are $4096 \times 1024$, so $4096 \times (2 \cdot 4096 + 2 \cdot 1024) = 41.9\text{M}$; times 32 is $1.34\text{B}$.
- Embedding + output head: $2 \times 32{,}000 \times 4096 = 0.26\text{B}$.

Total $\approx 46.7\text{B}$; active $= 2 \times 32 \times 176.2\text{M} + 1.34\text{B} + 0.26\text{B} \approx 12.9\text{B}$. The paper rounds to "47B total, 13B active". The name "8x7B" is misleading: it is not 56B, because only the MLPs are replicated.

**Qwen3-30B-A3B** (Qwen, 2025): $d = 2048$, $L = 48$, $E = 128$, $k = 8$, $d_e = 768$, no shared experts, 32 query / 4 KV heads of size 128, vocabulary 151,936, untied. Running the lab L12 `param_count` on this config gives 30.53B total and 3.35B active (the report says 30.5B / 3.3B). Each expert is tiny: $3 \times 2048 \times 768 = 4.7\text{M}$ parameters, and each token uses 8 of 128 of them in every layer.

**DeepSeek-V3** (DeepSeek, Dec 2024): $d = 7168$, 61 layers of which the first 3 are dense, $E = 256$ routed + $S = 1$ shared, $k = 8$, $d_e = 2048$. One expert is $3 \times 7168 \times 2048 = 44.0\text{M}$; the experts of the 58 MoE layers alone are $58 \times 257 \times 44.0\text{M} = 656\text{B}$ of the 671B total. Per token, each MoE layer uses $9 \times 44.0\text{M} = 396\text{M}$ expert parameters, and the model has 37B active in total.

## The router and top-k gating

### Softmax top-k gating

The router is a linear map from the token's hidden state $x \in \mathbb{R}^d$ to one logit per expert: $u = W_r x \in \mathbb{R}^E$. Think of row $e_i$ of $W_r$ as a learned **centroid** for expert $i$: the logit $u_i = e_i^\top x$ is high when the token points in that expert's direction.

The classic sparse gate (Shazeer et al., 2017; GShard, 2020) takes a softmax over all $E$ logits, keeps the $k$ largest and renormalizes:

$$p = \mathrm{softmax}(u), \qquad \mathcal{T} = \mathrm{TopK}(p, k), \qquad g_i = \frac{p_i}{\sum_{j \in \mathcal{T}} p_j} \ \text{for } i \in \mathcal{T}, \ g_i = 0 \text{ otherwise}.$$

The layer output is

$$y = \sum_{i \in \mathcal{T}} g_i \, \mathrm{FFN}_i(x) .$$

Mixtral writes it as $G(x) = \mathrm{softmax}(\mathrm{Top2}(x W_g))$: a softmax over only the two kept logits, which is the same thing as renormalizing. Qwen3 MoE uses softmax over all 128 experts and renormalizes the top 8 (`norm_topk_prob = true` in its config). gpt-oss computes "the softmax of the router projection over only the selected experts".

How does the router learn if top-k is not differentiable? The selection $\mathcal{T}$ gets no gradient, but the gate values $g_i$ do: they multiply the expert outputs, so $\partial \mathcal{L}/\partial g_i = \langle \partial \mathcal{L}/\partial y, \mathrm{FFN}_i(x) \rangle$ flows back into $W_r$. If expert $i$ helped, $g_i$ goes up, its logit goes up, and it is more likely to be selected next time. This is why $k \geq 2$ was long thought necessary (the router can compare two experts); Switch Transformer (2021) showed $k = 1$ also works if you balance the load.

### Sigmoid gating and gate normalization

Softmax makes experts compete: raising one probability lowers all others, and with $E = 256$ the probabilities are tiny (uniform would be $1/256 \approx 0.004$). DeepSeek-V3 switched to **sigmoid** scores, which judge each expert independently:

$$s_i = \sigma(e_i^\top x), \qquad g'_i = \begin{cases} s_i & i \in \mathrm{TopK}(s, k) \\ 0 & \text{else} \end{cases}, \qquad g_i = \frac{g'_i}{\sum_j g'_j} .$$

Because each $s_i$ lives in $(0, 1)$ on its own, adding experts does not shrink everyone's score, and the selection is a per-expert "how well do I match" test. After normalization the gates sum to 1, so DeepSeek-V3 and Kimi K2 multiply the routed output by a constant `routed_scaling_factor` (2.5 and 2.827 in their configs) to keep its magnitude comparable to the shared expert. There is no strong theory here; it is an empirical choice that worked at 671B and 1T scale. DeepSeek-V4 (April 2026) lists yet another score function (`sqrtsoftplus`) in its config, which tells you this detail is still moving.

| Model | Score function | Which scores are normalized | $E$ routed / $k$ / shared |
|---|---|---|---|
| Mixtral 8x7B | softmax | over the top-2 logits | 8 / 2 / 0 |
| Qwen3-30B-A3B, 235B-A22B | softmax | over all, then top-8 renormalized | 128 / 8 / 0 |
| gpt-oss-120b | softmax | over the top-4 only | 128 / 4 / 0 |
| DeepSeek-V3 | sigmoid | top-8 sigmoid scores normalized | 256 / 8 / 1 |
| Kimi K2 | sigmoid | top-8 sigmoid scores normalized | 384 / 8 / 1 |

### Code: a top-k MoE layer

The lab (L07) builds this piece by piece. Here is the core in about 30 lines. Real kernels sort tokens by expert and run one **grouped GEMM** (many small matrix multiplies in one kernel launch); the loop is for clarity.

```python
import torch, torch.nn as nn, torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w_gate, self.w_up = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False)
        self.w_down = nn.Linear(h, d, bias=False)
    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class MoE(nn.Module):
    def __init__(self, d, d_e, n_experts, k, n_shared=1, sigmoid=True):
        super().__init__()
        self.k, self.sigmoid = k, sigmoid
        self.router = nn.Linear(d, n_experts, bias=False)
        self.register_buffer("bias", torch.zeros(n_experts))  # aux-loss-free balancing
        self.experts = nn.ModuleList(SwiGLU(d, d_e) for _ in range(n_experts))
        self.shared = SwiGLU(d, n_shared * d_e) if n_shared else None

    def forward(self, x):                      # x: (N tokens, d)
        logits = self.router(x)
        s = logits.sigmoid() if self.sigmoid else logits.softmax(-1)
        idx = (s + self.bias).topk(self.k, dim=-1).indices   # bias picks experts...
        g = s.gather(-1, idx)                                 # ...but gates use raw scores
        g = g / g.sum(-1, keepdim=True)
        y = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            tok, slot = (idx == e).nonzero(as_tuple=True)
            if tok.numel():
                y.index_add_(0, tok, g[tok, slot, None] * expert(x[tok]))
        if self.shared is not None:
            y = y + self.shared(x)
        counts = torch.bincount(idx.flatten(), minlength=len(self.experts))
        return y, counts
```

## Fine-grained and shared experts (DeepSeekMoE)

### Fine-grained segmentation

DeepSeekMoE (Dai et al., Jan 2024) asked: with 16 experts and top-2 routing, can each expert really specialize? Each expert must cover $1/8$ of everything the model sees, so it ends up holding a mix of unrelated knowledge. Their fix is **fine-grained expert segmentation**: split each expert into $m$ smaller experts with $1/m$ of the hidden width, and route each token to $m$ times as many of them. Total parameters and FLOPs per token stay the same; what changes is the number of possible combinations.

The paper's example: $N = 16$ experts with top-2 gives $\binom{16}{2} = 120$ combinations. Splitting each into $m = 4$ gives 64 experts with top-8, and $\binom{64}{8} = 4{,}426{,}165{,}368$ combinations. Each small expert can hold a narrow skill, and a token assembles the exact mix it needs.

This is why every 2025 MoE has many small experts: Qwen3-30B-A3B uses 128 experts of width 768, DeepSeek-V3 uses 256 of width 2048 when its dense layers use 18,432, Kimi K2 384 of width 2048, and Qwen3-Next-80B-A3B (Sep 2025) 512 of width 512 with 10 routed per token. The cost: more, smaller matrix multiplies (harder to run fast) and more routing decisions to communicate.

### Shared experts

Some knowledge is needed by every token (common syntax, frequent words, basic composition). If it must be routed, several routed experts each learn a copy of it, which wastes capacity. **Shared expert isolation** sets aside $S$ experts that every token always uses:

$$y = \sum_{j=1}^{S} \mathrm{FFN}^{(s)}_j(x) + \sum_{i \in \mathcal{T}} g_i\, \mathrm{FFN}^{(r)}_i(x) .$$

The shared expert holds the common part; routed experts are free to specialize. DeepSeekMoE 16B (2.8B active) matched Llama 2 7B with about 40% of its computation. DeepSeek-V2, V3, V4 and Kimi K2 all use one shared expert; Llama 4 Maverick uses one shared plus one routed expert per token.

Not everyone agrees. Qwen3 dropped the shared expert that Qwen2.5-MoE had ("Unlike Qwen2.5-MoE, the Qwen3-MoE design excludes shared experts"), and gpt-oss has none. Qwen3-Next brought one back. The honest summary in 2026: shared experts are a cheap, safe default; their benefit is real but small, and it interacts with how you balance load (next section).

## Load balancing

### Why imbalance happens: routing collapse

At initialization the router is random, so some experts get slightly more tokens. Those experts receive more gradient, get better, get higher scores, and attract even more tokens. Left alone, this positive feedback ends in **routing collapse**: a few experts do all the work and the rest are dead parameters. Imbalance also hurts hardware: with expert parallelism (below) each GPU holds a subset of experts, and the step takes as long as the most loaded GPU.

So there are two separate goals, and it helps to keep them apart:

1. **Quality**: all experts should be used and trained (no dead experts).
2. **Systems**: per-device load in a step should be even (no stragglers, no overflow).

### The auxiliary load-balancing loss

The Switch Transformer loss (Fedus et al., 2021), generalized to top-$k$, adds to the LM loss

$$\mathcal{L}_{\text{bal}} = \alpha \cdot E \sum_{i=1}^{E} f_i\, P_i, \qquad f_i = \frac{1}{kT}\sum_{t=1}^{T} \mathbb{1}[i \in \mathcal{T}_t], \qquad P_i = \frac{1}{T} \sum_{t=1}^{T} p_{i,t},$$

where $T$ is the number of tokens in the batch, $f_i$ is the fraction of the $kT$ token-to-expert assignments that went to expert $i$, and $P_i$ is the mean router probability of expert $i$.

Why this form? $f_i$ comes from a hard top-k, so it has no gradient. $P_i$ is differentiable. Treat $f$ as a constant in each step: the gradient of $\sum_i f_i P_i$ pushes down the probability of experts that are *already* overloaded (large $f_i$) more than others. Under perfect balance $f_i = P_i = 1/E$, so $E \sum_i f_i P_i = E \cdot E \cdot (1/E^2) = 1$: the factor $E$ makes the loss equal to 1 at balance for any number of experts, so $\alpha$ means the same thing at any $E$.

Worked example ($E = 4$, $k = 1$, $T = 8$ tokens). Counts $[5, 1, 1, 1]$ give $f = [0.625, 0.125, 0.125, 0.125]$. Suppose the mean probabilities are $P = [0.55, 0.15, 0.15, 0.15]$. Then $\sum_i f_i P_i = 0.34375 + 3 \times 0.01875 = 0.4$, and $E \sum f_i P_i = 1.6$, well above the balanced value of 1.0.

The catch is the coefficient. Switch used $\alpha = 10^{-2}$; Qwen3's config sets `router_aux_loss_coef = 0.001`. A strong $\alpha$ balances load but fights the LM loss: it pushes tokens to experts that are worse for them. Wang et al. (2024) showed that the $\alpha$ needed for good balance measurably hurts perplexity.

A second subtlety is *where* you compute $f_i$. Frameworks usually compute the loss per micro-batch on each GPU, and a micro-batch holds only a few sequences, so the loss effectively forces every *sequence* to use all experts evenly. A code file is then pushed to spread over the "poetry" experts too. Qwen's "Demons in the detail" paper (Qiu et al., 2025) synchronizes $f_i$ across all micro-batches and computes a **global-batch** balance loss instead. This balances at the corpus level, lets domain experts emerge, and improved perplexity and downstream scores in their tests up to 42.8B total parameters. Qwen3 uses it.

### Auxiliary-loss-free balancing with a routing bias

Wang et al. (Aug 2024) proposed removing the trade-off entirely. Give each expert a bias $b_i$ that is added to its score **only for selection**:

$$\mathcal{T}_t = \mathrm{TopK}\big(\{ s_{i,t} + b_i \}_{i=1}^{E},\, k\big), \qquad g_{i,t} \propto s_{i,t} \ \text{for } i \in \mathcal{T}_t .$$

After each step, count the tokens $c_i$ per expert over the whole batch and nudge the bias against the error:

$$b_i \leftarrow b_i + u \cdot \mathrm{sign}(\bar{c} - c_i),$$

where $\bar c$ is the mean count and $u$ the update rate. Overloaded experts get a lower bias and lose marginal tokens; underloaded experts gain them. The bias is not a learned parameter and gets no gradient, and it never touches the gate values, so it does not distort the function the expert computes. It is a feedback controller, not a loss. Example with $u = 0.1$: counts $[10, 2, 6]$ (mean 6) give bias updates $[-0.1, +0.1, 0]$.

DeepSeek-V3 uses this with $u = \gamma = 0.001$ for the first 14.3T tokens and $0$ for the last 500B, plus a tiny **complementary sequence-wise loss** ($\alpha = 10^{-4}$) only to stop extreme imbalance inside a single sequence. In their ablations the bias method beat a pure aux-loss baseline on most benchmarks at both 15.7B and 228.7B total parameters. Kimi K2 and DeepSeek-V4 configs list the same method (`topk_method: noaux_tc`).

### Capacity factor and token dropping

Hardware likes fixed shapes. GShard and Switch gave each expert a fixed buffer:

$$\text{capacity} = \mathrm{CF} \times \frac{k\, T}{E},$$

where $T$ is the tokens in the group (e.g. per device) and $\mathrm{CF}$ is the **capacity factor**. Tokens beyond an expert's capacity are **dropped**: that expert skips them, and they pass through the layer only via the residual connection (and any other experts that accepted them).

Worked example: $T = 4096$ tokens, $E = 64$, $k = 8$. The balanced load is $4096 \times 8 / 64 = 512$ assignments per expert. With $\mathrm{CF} = 1.25$ each expert gets 640 slots. If a popular expert receives 900 assignments, 260 of them are dropped. A larger CF drops fewer tokens but wastes memory and compute on padding when load is balanced.

Dropping tokens is a quality problem (some tokens silently skip computation) and a train/inference mismatch (at inference you usually do not drop). Modern training is **dropless**: MegaBlocks (2022) reformulated MoE as block-sparse matrix multiplies that handle any number of tokens per expert, and grouped GEMM kernels do the same. DeepSeek-V3 reports dropping no tokens in training or inference. Dropless training only works if balance is good, because a hot expert now makes its GPU slow instead of dropping work.

A different idea is **expert-choice routing** (Zhou et al., 2022): each expert picks its top tokens, so balance is perfect by construction. It is not used in autoregressive LLMs because a token's routing then depends on other tokens in the batch, including future ones, which breaks causal decoding.

### Router z-loss and other stabilizers

Routers are a known source of training instability: one large logit makes the softmax saturate. ST-MoE (Zoph et al., 2022) added a **router z-loss**

$$\mathcal{L}_z = c_z \cdot \frac{1}{T} \sum_{t=1}^{T} \Big(\log \sum_{i=1}^{E} e^{u_{i,t}}\Big)^2, \qquad c_z = 10^{-3},$$

which penalizes large router logits without changing which expert wins. Other common tricks: compute router logits and softmax in fp32 even when the rest is bf16; keep the first one to three layers dense (DeepSeek-V3: 3, Kimi K2: 1) because early-layer routing is hard to learn and those layers see the rawest token signal; and initialize the router with small weights. M12 covers the general z-loss on the output softmax.

## Expert parallelism and all-to-all

### Dispatch and combine

A 671B model cannot keep all experts on every GPU. **Expert parallelism (EP)** places different experts on different GPUs: with EP degree $G$, each GPU holds $E/G$ experts of every MoE layer. Attention is still done with data parallelism (each GPU processes its own tokens). Each MoE layer then needs two **all-to-all** collectives (M13 covers collectives):

1. **Dispatch**: every GPU sends each of its tokens' hidden states to the GPUs holding that token's $k$ experts.
2. Each GPU runs its local experts on the tokens it received (a grouped GEMM).
3. **Combine**: results go back to the token's home GPU, where they are weighted by $g_i$ and summed.

The backward pass repeats both in reverse. Unlike all-reduce, all-to-all traffic depends on routing, so imbalance causes both compute stragglers and network hot spots.

```mermaid
sequenceDiagram
  participant G0 as GPU 0 (experts 0-31)
  participant G1 as GPU 1 (experts 32-63)
  Note over G0,G1: attention (data parallel, local tokens)
  G0->>G1: dispatch tokens routed to experts 32-63
  G1->>G0: dispatch tokens routed to experts 0-31
  Note over G0,G1: local experts run (grouped GEMM)
  G1->>G0: combine expert outputs back to home GPU
  G0->>G1: combine
  Note over G0,G1: weighted sum + shared expert, next layer
```

### Worked example: all-to-all traffic for one MoE layer

Take a DeepSeek-V3-shaped layer ($d = 7168$, $k = 8$, $d_e = 2048$) and 4096 tokens per GPU per micro-batch. Upper bound (every routed copy leaves the GPU):

- Dispatch in FP8 (1 byte per value, as DeepSeek-V3 does): $4096 \times 8 \times 7168 \times 1 \text{ B} = 235 \text{ MB}$.
- Combine in BF16 (2 bytes, DeepSeek-V3 keeps combine in BF16 for precision): $470 \text{ MB}$.
- Total $\approx 0.70$ GB per GPU per MoE layer, forward only. At 50 GB/s per GPU of InfiniBand that is about 14 ms.
- Expert compute for the same tokens: $4096 \times 8 \times 2 \times 3 \times 7168 \times 2048 \approx 2.9 \times 10^{12}$ FLOPs, about 3 ms at the H100's 989 TFLOP/s dense BF16 peak, or about 6 ms at a realistic 50%.

So naive cross-node EP spends more time talking than computing. DeepSeek reports that after their optimizations the computation-to-communication ratio was still "approximately 1:1", which is why they built DualPipe to overlap one micro-batch's all-to-all with another's computation (M13).

### Node-limited routing and overlap

Three tricks make EP practical:

- **Node-limited routing.** DeepSeek-V3 lets each token reach experts on at most $M = 4$ nodes (of 8 in its EP64 group), chosen by the sum of the top $k/M = 2$ affinity scores of the experts on each node. A token crosses InfiniBand (about 50 GB/s per GPU in their cluster) at most once per node, then fans out over NVLink (about 160 GB/s) inside the node. They note that this would let them use up to 13 experts per token (4 nodes × 3.2 experts per node) at the same IB cost.
- **Low-precision dispatch.** FP8 activations halve dispatch bytes.
- **Overlap.** Split the batch into two micro-batches and run one's all-to-all while the other computes; libraries such as DeepEP (DeepSeek, open source, 2025) provide fused dispatch/combine kernels that use a small fraction of the GPU's streaming multiprocessors (DeepSeek-V3 used 20 of the H800's 132 SMs).

Fine-grained experts make the problem harder (more destinations per token) and the EP group size is a design choice. Kimi K2 picked the smallest feasible EP size (16) so that EP communication could be fully overlapped with computation, which also relaxed balance constraints.

## MoE inference trade-offs

### Memory vs compute

At inference an MoE needs **memory for total parameters** but **compute for active parameters**. Qwen3-30B-A3B needs about 61 GB for BF16 weights, nearly as much as a dense 32B (65.5 GB), but each generated token costs about $2 \times 3.35\text{B} \approx 6.7$ GFLOPs instead of about 66 GFLOPs.

Decoding one token at a time is **memory-bandwidth bound**: the GPU must read the weights it uses from HBM. At batch size 1, Qwen3-30B-A3B reads only the attention weights plus 8 experts per layer, about 6.7 GB per token, versus 65.5 GB for the dense 32B. On an H100 (3.35 TB/s HBM) that is about 2 ms vs 20 ms per token if weights fit. This is why MoEs feel fast on a single machine, and why gpt-oss-120b (116.8B total, 5.1B active, with MXFP4 expert weights at 4.25 bits per parameter) fits on one 80 GB GPU and still decodes quickly.

The KV cache depends on attention, not on the MoE. Qwen3-30B-A3B (48 layers, 4 KV heads of 128) needs $2 \times 48 \times 4 \times 128 \times 2 \text{ B} = 96$ KiB per token, 3.2 GB for a 32k-token sequence; Qwen3-32B (64 layers, 8 KV heads) needs 8.6 GB. That difference comes from fewer layers and KV heads, not from sparsity (M09, M18).

### Batch size and expert coverage

Serving systems batch many requests. With $B$ tokens in a decode step and uniform routing, the probability that a given expert is used by at least one token is

$$1 - \Big(1 - \frac{k}{E}\Big)^{B}.$$

For Qwen3-30B-A3B ($k/E = 8/128$): $B = 1$ touches 6.25% of experts, $B = 8$ about 40%, $B = 32$ about 87%, $B = 64$ about 98%. So at modest batch sizes you read essentially all expert weights every step, like a dense model, but each expert sees only $Bk/E$ tokens: at $B = 32$ that is 2 tokens per expert.

Arithmetic intensity makes this concrete. A BF16 matrix multiply over $b$ tokens does $2b$ FLOPs per weight and reads 2 bytes per weight, so its intensity is $b$ FLOPs per byte. An H100's ridge point is $989 / 3.35 \approx 295$ FLOPs per byte. To be compute-bound, each expert needs about 300 tokens per step, which for Qwen3-30B-A3B means $B \approx 295 \times 128 / 8 \approx 4{,}700$ tokens in flight. Below that, MoE decoding wastes compute while waiting on memory.

This is why large-scale MoE serving uses **wide EP**: spread experts over many GPUs so each GPU holds few experts and receives tokens from a huge combined batch. DeepSeek-V3's decoding setup used 320 GPUs (EP320, one expert per GPU, 64 GPUs for redundant and shared experts) and reports that per-expert batches are "usually within 256 tokens". It also duplicates hot experts (32 **redundant experts** in prefill) and re-balances them from live statistics about every 10 minutes. Small deployments get the low-latency benefit; big deployments need EP engineering to get the throughput benefit. M18 covers batching and quantization in depth.

## Dense 32B vs MoE 30B-A3B: which should you build?

### The model zoo

| Model (year) | Total | Active | Layers | Routed $E$ / $k$ / shared | Notes |
|---|---|---|---|---|---|
| Mixtral 8x7B (2024) | 46.7B | 12.9B | 32 | 8 / 2 / 0 | coarse experts, softmax top-2 |
| DeepSeek-V3 (Dec 2024) | 671B | 37B | 61 (3 dense) | 256 / 8 / 1 | sigmoid, aux-loss-free, node-limited, MLA, FP8 training |
| Qwen3-30B-A3B (Apr 2025) | 30.5B | 3.3B | 48 | 128 / 8 / 0 | global-batch balance loss |
| Qwen3-235B-A22B (Apr 2025) | 235B | 22B | 94 | 128 / 8 / 0 | same recipe as 30B-A3B, 36T tokens |
| Llama 4 Maverick (Apr 2025) | 400B | 17B | n/a | 128 / 1 / 1 | alternating dense and MoE layers |
| Kimi K2 (Jul 2025) | 1.04T | 32B | 61 (1 dense) | 384 / 8 / 1 | sparsity 48, 64 heads, MuonClip |
| gpt-oss-120b (Aug 2025) | 116.8B | 5.1B | 36 | 128 / 4 / 0 | softmax over top-4, MXFP4 experts |
| gpt-oss-20b (Aug 2025) | 20.9B | 3.6B | 24 | 32 / 4 / 0 | runs in 16 GB |
| Qwen3-Next-80B-A3B (Sep 2025) | 80B | 3B | 48 | 512 / 10 / 1 | hybrid linear attention (M09) |
| DeepSeek-V4-Pro (Apr 2026) | 1.6T | 49B | 61 | 384 / 6 / 1 | FP4 expert weights in release, Muon |
| DeepSeek-V4-Flash (Apr 2026) | 284B | 13B | 43 | 256 / 6 / 1 | 1M context |

The trend from 2024 to 2026 is clear: more and smaller experts, $E/k$ from 4 (Mixtral) to 32-64, a single shared expert or none, bias-based or global-batch balancing, and no token dropping.

### Worked comparison

Compare a Qwen3-32B-shaped dense model with a Qwen3-30B-A3B-shaped MoE, both trained on 15T tokens:

| | Dense 32B | MoE 30B-A3B |
|---|---|---|
| Total / active params | 32.8B / 32.8B | 30.5B / 3.35B |
| Training FLOPs, $6 N_{\text{active}} D$ | $2.95 \times 10^{24}$ | $3.0 \times 10^{23}$ (about 10× less) |
| BF16 weights | 65.5 GB | 61 GB |
| Training state at 16 B/param (M13) | 525 GB | 489 GB |
| KV cache, 32k tokens | 8.6 GB | 3.2 GB |
| Decode weight reads, batch 1 | 65.5 GB/token | about 6.7 GB/token |
| Rough quality class | 32B dense | Qwen reports MoE bases match dense bases with about 5× the active params, so roughly a 15B-dense class |

Read this table carefully. At **equal training compute**, the MoE wins clearly: for the same FLOPs you can train it on ten times the tokens, or make it much bigger. At **equal memory**, the dense model wins: 30B of MoE weights hold less "useful capability" than 32B of dense weights. The MoE's real advantage is cheap tokens, at training and at low-batch inference.

### How to decide for your 30-40B model

1. **What is fixed: compute or memory?** If you have a fixed GPU-hour budget and want the best model, choose MoE. If you must serve on a fixed memory footprint (one 80 GB GPU, a laptop) with the best quality per byte, choose dense, or an MoE with aggressive expert quantization like gpt-oss.
2. **Can you build the systems?** MoE training needs grouped GEMMs, all-to-all, EP-aware checkpointing, balance monitoring and more hyperparameters. Megatron-LM and TorchTitan support it (M13), but it is the riskiest part of a first run. Dense is the safer first build.
3. **Do you have the data?** A 3B-active MoE trained with the compute of a dense 32B on 15T tokens would want about 150T tokens, far more than any open high-quality corpus. Equal-compute comparisons push you toward larger active counts (10-20B active), that is, toward a 100-200B total MoE, which is no longer a 30-40B model.
4. **What will people do with it?** Fine-tuning, LoRA and quantization tooling are simpler for dense models. MoE fine-tuning must keep balance and often freezes the router.

A reasonable 2026 default for a solo or small-team "30-40B" build is a dense 32B (OLMo 3 32B and Qwen3-32B show this is still competitive), with a small MoE (for example 1B active / 7B total, like OLMoE) as a side project to learn the machinery. If your compute budget is large and your systems team is strong, a ~30-40B-*active* MoE with 200-300B total is where the frontier labs are.

## How frontier labs do it

- **DeepSeek-V3 (Dec 2024)**: 671B total / 37B active; 256 fine-grained routed experts of width 2048 plus 1 shared, top-8, sigmoid scores normalized over the selected experts; auxiliary-loss-free bias balancing ($\gamma = 0.001$) plus a sequence-wise loss with $\alpha = 10^{-4}$; node-limited routing to 4 nodes; no token dropping; trained with EP64 across 8 nodes, 16-way pipeline parallel and ZeRO-1, no tensor parallelism. Served with EP32 for prefill and EP320 for decode, with redundant hot experts.
- **Qwen3 (May 2025)**: 30B-A3B and 235B-A22B, both 128 experts with 8 active, no shared experts, global-batch load-balancing loss. Reports that MoE bases match dense bases with 1/5 of the activated parameters on the same data, and Qwen3-30B-A3B beats Qwen2.5-14B-Base with 1/5 of the activated non-embedding parameters.
- **Kimi K2 (Jul 2025)**: 1.04T / 32B; a sparsity scaling study found that at fixed active parameters, sparsity 48 needs about 1.69× fewer FLOPs than sparsity 8 to reach the same validation loss; they halved attention heads to 64 to save long-context inference cost; EP16 in training.
- **gpt-oss (Aug 2025)**: 117B / 5.1B and 21B / 3.6B, top-4, softmax over the selected experts, MoE weights (90%+ of parameters) released in MXFP4 so the 120B fits in 80 GB.
- **Llama 4 (Apr 2025)**: Meta's first MoE generation; Maverick alternates dense and MoE layers and uses 1 shared + 1 routed expert of 128. Meta reports the 2T-total Behemoth teacher was trained in FP8 on 32K GPUs.
- **DeepSeek-V4 (Apr 2026)**: Pro (1.6T / 49B) and Flash (284B / 13B), 6 routed + 1 shared per token, aux-loss-free routing in the released configs, Muon optimizer, pretrained on more than 32T tokens; experts released in FP4.
- **Open and research**: OLMoE-1B-7B (2024, 7B total / 1B active, fully open with data and logs) is the best small MoE to read code from; Qwen3-Next (2025) combines 512 experts with hybrid linear attention.

## Common mistakes and misconceptions

- "Mixtral 8x7B has 56B parameters" → It has 46.7B, because attention, norms and embeddings are shared; only the MLPs are replicated. Always count from the config.
- "MoE experts specialize by topic, like a math expert and a history expert" → Mixtral's analysis found routing that follows syntax more than domain (indentation tokens, 'self' in Python), and Qwen found that micro-batch balance losses actively suppress domain specialization. Specialization is real but fine-grained and not human-labeled.
- "Training FLOPs for an MoE use total parameters" → Use active parameters: $C \approx 6 N_{\text{active}} D$. Using total parameters over-estimates DeepSeek-V3's compute by about 18×.
- "An MoE needs less GPU memory because only a few experts are active" → All experts must be in memory (or be paged in at great cost). An MoE saves compute and bandwidth per token, not capacity.
- "A strong auxiliary loss is free insurance" → A large $\alpha$ trades perplexity for balance. Prefer a small $\alpha$ computed on the global batch, or bias-based aux-loss-free balancing with a tiny sequence-level loss.
- "The routing bias is a learned parameter" → In aux-loss-free balancing the bias gets no gradient and only affects selection; gates still use the raw scores. Putting it in the optimizer or into the gates changes the method.
- "MoE inference is always faster" → At batch 1 it reads far fewer bytes per token. At moderate batch sizes almost all experts are touched each step while each expert sees few tokens, so throughput needs very large batches or wide expert parallelism.
- "Dropping a few tokens at capacity is harmless" → It silently removes computation for those tokens and differs from inference. 2025-2026 recipes are dropless.

## Lab

**L07 · Mixture-of-Experts Layer** (`labs/l07_moe/`). You build a top-k router with softmax or sigmoid scores and gate normalization, SwiGLU experts, an optional fused shared expert, the Switch-style load-balancing loss $E \sum_i f_i P_i$, and the auxiliary-loss-free bias update, then check the routing math against hand-computed cases. Read "The router and top-k gating" and "Load balancing" first.

```bash
uv run pytest tests/labs/test_l07_moe.py                          # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l07_moe.py      # your attempt
```

## Read more

- [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538) — Shazeer et al., 2017. The modern sparse MoE layer, noisy top-k gating and the first balancing losses.
- [GShard](https://arxiv.org/abs/2006.16668) — Lepikhin et al., 2020. Top-2 routing, expert capacity and the first large-scale expert-parallel sharding.
- [Switch Transformers](https://arxiv.org/abs/2101.03961) — Fedus, Zoph, Shazeer, 2021. Top-1 routing, the $\alpha E \sum f_i P_i$ loss, capacity factor, selective precision for the router.
- [ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906) — Zoph et al., 2022. The router z-loss and a practical guide to MoE instabilities.
- [MegaBlocks: Efficient Sparse Training with Mixture-of-Experts](https://arxiv.org/abs/2211.15841) — Gale et al., 2022. Dropless MoE with block-sparse kernels.
- [Mixtral of Experts](https://arxiv.org/abs/2401.04088) — Jiang et al., 2024. The open MoE that made top-2 of 8 mainstream; routing analysis.
- [DeepSeekMoE](https://arxiv.org/abs/2401.06066) — Dai et al., 2024. Fine-grained expert segmentation and shared expert isolation.
- [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664) — Wang et al., 2024. The bias-based balancing used in DeepSeek-V3.
- [Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized Mixture-of-Expert Models](https://arxiv.org/abs/2501.11873) — Qiu et al. (Qwen), 2025. Why micro-batch balance losses kill specialization; global-batch fix.
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — 2024. Sigmoid routing, node-limited routing, EP, DualPipe, and inference deployment of a 671B MoE.
- [OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060) — Muennighoff et al., 2024. Fully open small MoE with many ablations; the best code to read.
- [DeepEP](https://github.com/deepseek-ai/DeepEP) — DeepSeek, 2025. Open-source all-to-all dispatch/combine kernels for expert parallelism.

## Key terms

- **Mixture of experts (MoE)** — A layer with many expert MLPs and a router that sends each token to a few of them.
- **Expert** — One MLP (usually SwiGLU) inside an MoE layer.
- **Router (gate)** — A linear layer that scores every expert for a token; its top-k scores choose the experts and set their weights.
- **Total parameters** — All parameters stored, including every expert.
- **Active parameters** — The parameters one token uses in a forward pass; they set FLOPs per token.
- **Top-k gating** — Keeping the $k$ highest-scoring experts per token and zeroing the rest.
- **Sparsity ($E/k$)** — Routed experts divided by routed experts per token.
- **Fine-grained experts** — Many narrow experts with more of them active, giving more combinations at the same cost.
- **Shared expert** — An expert every token always uses, holding common knowledge.
- **Routing collapse** — A failure where a few experts take most tokens and the rest stop learning.
- **Load-balancing (auxiliary) loss** — $\alpha E \sum_i f_i P_i$, which pushes routing toward uniform load.
- **Global-batch balance loss** — The balance loss computed with expert counts synchronized over the whole batch, not per micro-batch.
- **Auxiliary-loss-free balancing** — A per-expert bias added to scores only for selection and updated by $\pm u$ from load counts.
- **Capacity factor** — The multiplier on balanced load that sets each expert's token buffer size.
- **Token dropping** — Skipping tokens that overflow an expert's capacity; modern recipes are dropless.
- **Router z-loss** — A penalty on the squared log-sum-exp of router logits to keep them small and stable.
- **Expert parallelism (EP)** — Placing different experts on different GPUs.
- **All-to-all (dispatch / combine)** — The collective that sends tokens to their experts' GPUs and brings results back.
- **Node-limited routing** — Restricting each token's experts to a few nodes to cap cross-node traffic.
- **Grouped GEMM** — One kernel that runs many small matrix multiplies of different sizes, used to run all local experts at once.
- **Redundant experts** — Extra copies of hot experts placed on other GPUs at inference to balance load.
