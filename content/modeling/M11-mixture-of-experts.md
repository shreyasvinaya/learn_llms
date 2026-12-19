# M11 · Mixture of Experts

> Almost every open frontier model of 2025-2026 above ~30B parameters (DeepSeek-V3/V4, Qwen3 to Qwen4, Kimi K2/K3, gpt-oss, Mistral Large 4) is a mixture of experts, so before you commit to a 30-40B design, know what an MoE buys, what it costs in engineering, and when a dense 32B is still better.

## Learning goals

- You can count total and active parameters for a real MoE config (Mixtral 8x7B, Qwen3-30B-A3B, DeepSeek-V3).
- You can write a top-k router with softmax or sigmoid scores, and say why DeepSeek-V3 and Kimi K2 use sigmoid scores with normalized gates.
- You can explain fine-grained experts and shared experts (DeepSeekMoE) and why they improve specialization.
- You can derive the Switch-style balance loss, implement auxiliary-loss-free bias balancing, and compute capacity and dropped tokens for a capacity factor.
- You can describe expert parallelism, estimate the all-to-all traffic of one MoE layer, and explain node-limited routing.
- You can reason about MoE inference: memory vs compute, how batch size changes which experts are loaded, and when MoE decoding is memory-bound.
- You can name the 2026 MoE knobs (sqrt-softplus scores, hash-routed early layers, latent MoE, per-EP-group balancing, zero-computation experts, conditional memory, router freezing in RL) and say which problem each one solves.
- You can make and defend the choice between a dense 32B and an MoE such as 30B-A3B for your own model.

## Watch first

- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 4: Mixture of experts](https://www.youtube.com/watch?v=LPv1KfUXLCo) — Tatsunori Hashimoto, Stanford Online, ~82 min. Best single overview: routing, balancing losses, DeepSeek-V1 to V3. Watch for "FLOPs are not parameters".
- [Stanford CS25: V4 I Demystifying Mixtral of Experts](https://www.youtube.com/watch?v=RcJ1YXHLv5o) — Albert Jiang (Mistral AI), Stanford Online, ~65 min. Author talk: top-2 routing, what experts do (and do not) specialize in, serving.
- [A Visual Guide to Mixture of Experts (MoE) in LLMs](https://www.youtube.com/watch?v=sOPDGQjFcuM) — Maarten Grootendorst, ~20 min. Visual intuition for routers, top-k, balancing and capacity; watch before CS336.
- [Stanford CS25: V1 I Mixture of Experts (MoE) paradigm and the Switch Transformer](https://www.youtube.com/watch?v=U8J32Z3qV8s) — Barret Zoph and Irwan Bello (Google), Stanford Online, ~66 min. Capacity factor, the auxiliary loss and the router z-loss, from their inventors.

## Dense vs sparse: total and active parameters

### The idea in one picture

In a dense transformer every token goes through every weight. In M07 you saw that about two thirds of a modern block's parameters are in the MLP (FFN). A **mixture-of-experts (MoE)** layer replaces that MLP with $E$ smaller or same-size MLPs called **experts**, plus a tiny **router** that picks $k$ of them per token. Only those $k$ experts process the token, and their outputs are summed with router weights.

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

Attention, norms and embeddings stay dense; only the MLP becomes sparse. So the model has many more **total parameters** (everything stored) than **active parameters** (what one token touches). This decouples two things dense models tie together:

- **Capacity** (how much the model can store) grows with total parameters. M12 cites about 2 bits of knowledge stored per parameter.
- **Compute per token** grows with active parameters: a forward pass costs about $2N_{\text{active}}$ FLOPs per token, and training costs about $6N_{\text{active}}$ (M07, M12).

An MoE buys capacity without the matching compute. You pay in memory (all experts live somewhere), communication (tokens travel to their experts) and engineering complexity.

### Counting total and active parameters

Let $d$ be the model width, $d_e$ the hidden width of one expert, $L$ the number of layers, $E$ the routed experts per MoE layer, $k$ the routed experts per token and $S$ the shared experts. A SwiGLU expert has three matrices ($W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d_e \times d}$, $W_{\text{down}} \in \mathbb{R}^{d \times d_e}$), so

$$P_{\text{expert}} = 3\, d\, d_e .$$

The router $W_r \in \mathbb{R}^{E \times d}$ adds a negligible $E d$. Per MoE layer:

$$P^{\text{total}}_{\text{MoE layer}} = (E + S)\cdot 3 d d_e + E d, \qquad P^{\text{active}}_{\text{MoE layer}} = (k + S)\cdot 3 d d_e + E d .$$

Add the always-active attention, norms and embeddings (M07 formulas) to get the totals. The ratio $E/k$ is often called the **sparsity**; Kimi K2 calls $384/8 = 48$ its sparsity.

### Worked example: Mixtral 8x7B and Qwen3-30B-A3B

**Mixtral 8x7B** (Mistral AI, 2024): $d = 4096$, $L = 32$, $E = 8$, $k = 2$, $d_e = 14{,}336$, no shared experts, GQA with 32 query and 8 KV heads of size 128, vocabulary 32,000, untied embeddings.

- One expert: $3 \times 4096 \times 14{,}336 = 176.2\text{M}$ parameters.
- Experts in all layers: $8 \times 32 \times 176.2\text{M} = 45.1\text{B}$.
- Attention per layer: $W_Q, W_O$ are $4096 \times 4096$, $W_K, W_V$ are $4096 \times 1024$, so $4096 \times (2 \cdot 4096 + 2 \cdot 1024) = 41.9\text{M}$; times 32 is $1.34\text{B}$.
- Embedding + output head: $2 \times 32{,}000 \times 4096 = 0.26\text{B}$.

Total $\approx 46.7\text{B}$; active $= 2 \times 32 \times 176.2\text{M} + 1.34\text{B} + 0.26\text{B} \approx 12.9\text{B}$. The paper rounds to "47B total, 13B active". "8x7B" is not 56B, because only the MLPs are replicated.

**Qwen3-30B-A3B** (Qwen, 2025): $d = 2048$, $L = 48$, $E = 128$, $k = 8$, $d_e = 768$, no shared experts, 32 query / 4 KV heads of size 128, vocabulary 151,936, untied. Running the lab L12 `param_count` on this config gives 30.53B total and 3.35B active (the report says 30.5B / 3.3B). Each expert is tiny: $3 \times 2048 \times 768 = 4.7\text{M}$ parameters, and each token uses 8 of 128 of them in every layer.

**DeepSeek-V3** (DeepSeek, Dec 2024): $d = 7168$, 61 layers of which the first 3 are dense, $E = 256$ routed + $S = 1$ shared, $k = 8$, $d_e = 2048$. One expert is $3 \times 7168 \times 2048 = 44.0\text{M}$; the experts of the 58 MoE layers alone are $58 \times 257 \times 44.0\text{M} = 656\text{B}$ of the 671B total. Per token, each MoE layer uses $9 \times 44.0\text{M} = 396\text{M}$ expert parameters, and the model has 37B active in total.

## The router and top-k gating

### Softmax top-k gating

The router maps the token's hidden state $x \in \mathbb{R}^d$ to one logit per expert: $u = W_r x \in \mathbb{R}^E$. Think of row $e_i$ of $W_r$ as a learned **centroid** for expert $i$: the logit $u_i = e_i^\top x$ is high when the token points in that expert's direction.

The classic sparse gate (Shazeer et al., 2017; GShard, 2020) takes a softmax over all $E$ logits, keeps the $k$ largest and renormalizes:

$$p = \mathrm{softmax}(u), \qquad \mathcal{T} = \mathrm{TopK}(p, k), \qquad g_i = \frac{p_i}{\sum_{j \in \mathcal{T}} p_j} \ \text{for } i \in \mathcal{T}, \ g_i = 0 \text{ otherwise}.$$

The layer output is

$$y = \sum_{i \in \mathcal{T}} g_i \, \mathrm{FFN}_i(x) .$$

Mixtral writes it as $G(x) = \mathrm{softmax}(\mathrm{Top2}(x W_g))$, a softmax over the two kept logits, which equals renormalizing. Qwen3 MoE takes a softmax over all 128 experts and renormalizes the top 8 (`norm_topk_prob = true`); gpt-oss takes the softmax over only the selected experts.

How does the router learn if top-k is not differentiable? The selection $\mathcal{T}$ gets no gradient, but the gate values $g_i$ do: they multiply the expert outputs, so $\partial \mathcal{L}/\partial g_i = \langle \partial \mathcal{L}/\partial y, \mathrm{FFN}_i(x) \rangle$ flows back into $W_r$. If expert $i$ helped, its gate and logit rise, so it is likelier to be selected next time. So $k \geq 2$ was long thought necessary (to compare two experts); Switch Transformer (2021) showed $k = 1$ works if load is balanced.

### Sigmoid gating and gate normalization

Softmax makes experts compete: raising one probability lowers all others, and with $E = 256$ the probabilities are tiny (uniform would be $1/256 \approx 0.004$). DeepSeek-V3 switched to **sigmoid** scores, which judge each expert independently:

$$s_i = \sigma(e_i^\top x), \qquad g'_i = \begin{cases} s_i & i \in \mathrm{TopK}(s, k) \\ 0 & \text{else} \end{cases}, \qquad g_i = \frac{g'_i}{\sum_j g'_j} .$$

Each $s_i$ lives in $(0, 1)$ on its own, so adding experts does not shrink everyone's score; selection is a per-expert "how well do I match" test. The normalized gates sum to 1, so DeepSeek-V3 and Kimi K2 multiply the routed output by a constant `routed_scaling_factor` (2.5 and 2.827) to keep it comparable to the shared expert, an empirical choice.

**Sqrt-softplus scores (DeepSeek-V4, April 2026).** V4 uses $s_i = \sqrt{\mathrm{softplus}(e_i^\top x)}$, with $\mathrm{softplus}(u) = \ln(1 + e^u)$. Positive and per-expert like the sigmoid, it does not saturate: for logits $u = [-2, 0, 2, 4]$ the sigmoid gives $[0.12, 0.50, 0.88, 0.98]$ (the two strong experts look alike), sqrt-softplus gives $[0.36, 0.83, 1.46, 2.00]$ (they stay distinct), growing only like $\sqrt{u}$. Gates are the normalized selected scores times `routed_scaling_factor` (1.5 Flash, 2.5 Pro). The report gives no ablation; treat the score function as a tunable detail.

| Model | Score function | Which scores are normalized | $E$ routed / $k$ / shared |
|---|---|---|---|
| Mixtral 8x7B | softmax | over the top-2 logits | 8 / 2 / 0 |
| Qwen3-30B-A3B, 235B-A22B | softmax | over all, then top-8 renormalized | 128 / 8 / 0 |
| gpt-oss-120b | softmax | over the top-4 only | 128 / 4 / 0 |
| DeepSeek-V3 | sigmoid | top-8 sigmoid scores normalized | 256 / 8 / 1 |
| Kimi K2 | sigmoid | top-8 sigmoid scores normalized | 384 / 8 / 1 |
| DeepSeek-V4-Flash / Pro | sqrt(softplus) | top-6 scores normalized | 256 / 6 / 1 and 384 / 6 / 1 |

### Code: a top-k MoE layer

The lab (L07) builds this piece by piece. Real kernels sort tokens by expert and run one **grouped GEMM** (many small matrix multiplies in one kernel launch); the loop is for clarity.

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

DeepSeekMoE (Dai et al., Jan 2024) asked: with 16 experts and top-2 routing, can each expert specialize? Each must cover $1/8$ of everything the model sees, so it holds a mix of unrelated knowledge. Their fix is **fine-grained expert segmentation**: split each expert into $m$ smaller experts with $1/m$ of the hidden width, and route each token to $m$ times as many of them. Parameters and FLOPs per token stay the same; the number of possible combinations grows.

The paper's example: $N = 16$ experts with top-2 gives $\binom{16}{2} = 120$ combinations. Splitting each into $m = 4$ gives 64 experts with top-8, and $\binom{64}{8} = 4{,}426{,}165{,}368$ combinations. Each small expert holds a narrow skill, and a token assembles the mix it needs.

So most 2025-2026 MoEs have many small experts: Qwen3-30B-A3B 128 of width 768, DeepSeek-V3 256 of width 2048 (its dense layers use 18,432), Qwen3.5-397B-A17B 512 with 10 routed, Kimi K3 896 with 16. The cost: more, smaller matrix multiplies (harder to run fast) and more routing traffic.

There is a limit. For Mistral Large 4 (2026), granularity 8 instead of 4 cut FLOPs to a matched perplexity by about 4.3% but slowed training by about 5%, so it kept 4.

### Shared experts

Some knowledge is needed by every token (common syntax, frequent words). If it must be routed, several experts each learn a copy, which wastes capacity. **Shared expert isolation** sets aside $S$ experts that every token always uses:

$$y = \sum_{j=1}^{S} \mathrm{FFN}^{(s)}_j(x) + \sum_{i \in \mathcal{T}} g_i\, \mathrm{FFN}^{(r)}_i(x) .$$

The shared expert holds the common part; routed experts are free to specialize. DeepSeekMoE 16B (2.8B active) matched Llama 2 7B with about 40% of its computation. DeepSeekMoE 16B, DeepSeek-V2 and Kimi K3 use two shared experts; DeepSeek-V3, V4 and Kimi K2 use one.

Not everyone agreed. Qwen3 dropped the shared expert of Qwen2.5-MoE, and gpt-oss has none; Qwen brought it back from Qwen3-Next to Qwen4. Most 2026 MoEs (Step 3.5 Flash, Trinity, Amazon Ergo, Ai2's next Olmo) keep one; MiMo-V2.6 and LongCat-2.5 have none. Its benefit is real but small and interacts with load balancing (next section).

## Load balancing

### Why imbalance happens: routing collapse

At initialization some experts get slightly more tokens by chance. They receive more gradient, get better, score higher and attract even more tokens. Left alone, this ends in **routing collapse**: a few experts do all the work and the rest are dead parameters. Imbalance also hurts hardware: with expert parallelism (below) the step waits for the most loaded GPU.

Two goals: **quality** (every expert is used and trained) and **systems** (even per-device load, no stragglers or overflow).

### The auxiliary load-balancing loss

The Switch Transformer loss (Fedus et al., 2021), generalized to top-$k$, adds to the LM loss

$$\mathcal{L}_{\text{bal}} = \alpha \cdot E \sum_{i=1}^{E} f_i\, P_i, \qquad f_i = \frac{1}{kT}\sum_{t=1}^{T} \mathbb{1}[i \in \mathcal{T}_t], \qquad P_i = \frac{1}{T} \sum_{t=1}^{T} p_{i,t},$$

where $T$ is the number of tokens in the batch, $f_i$ is the fraction of the $kT$ token-to-expert assignments that went to expert $i$, and $P_i$ is the mean router probability of expert $i$.

Why this form? $f_i$ comes from a hard top-k, so it has no gradient; $P_i$ is differentiable. With $f$ treated as constant, the gradient of $\sum_i f_i P_i$ pushes down the probability of experts that are *already* overloaded (large $f_i$) more than others. Under perfect balance $f_i = P_i = 1/E$, so $E \sum_i f_i P_i = E \cdot E \cdot (1/E^2) = 1$: the factor $E$ makes the loss equal to 1 at balance for any number of experts, so $\alpha$ means the same thing at any $E$.

Worked example ($E = 4$, $k = 1$, $T = 8$ tokens). Counts $[5, 1, 1, 1]$ give $f = [0.625, 0.125, 0.125, 0.125]$. Suppose the mean probabilities are $P = [0.55, 0.15, 0.15, 0.15]$. Then $\sum_i f_i P_i = 0.34375 + 3 \times 0.01875 = 0.4$, and $E \sum f_i P_i = 1.6$, well above the balanced value of 1.0.

The catch is the coefficient. Switch used $\alpha = 10^{-2}$; Qwen3's config sets `router_aux_loss_coef = 0.001`. A strong $\alpha$ balances load but fights the LM loss by pushing tokens to experts that are worse for them; Wang et al. (2024) showed the $\alpha$ needed for good balance measurably hurts perplexity.

A second subtlety is *where* you compute $f_i$. Frameworks usually compute it per micro-batch on each GPU, which holds only a few sequences, so the loss forces every *sequence* to use all experts evenly: a code file is pushed onto the "poetry" experts too. Qwen's "Demons in the detail" paper (Qiu et al., 2025) synchronizes $f_i$ across all micro-batches and computes a **global-batch** balance loss instead, which lets domain experts emerge and improved perplexity and downstream scores up to 42.8B total parameters. Qwen3 uses it.

Mistral Large 4 (2026) picks a middle scope: the **expert-parallel (EP) group**, the GPUs that exchange tokens with each other (next section). Its counts measure what makes a step slow, the tokens arriving at each GPU, and it beat the other scopes in Mistral's comparisons. Step 3.5 Flash (Feb 2026) adds an EP-group loss (coefficient 0.001) to bias balancing. The cost: the loss depends on the parallel layout, so an ablation with a different EP layout is not a faithful proxy.

| Where $f_i$ is computed | What it balances | Effect |
|---|---|---|
| Each micro-batch (a few sequences) | every sequence | suppresses domain specialization |
| Each EP group | tokens arriving per GPU | targets stragglers directly; tied to the parallel layout |
| Global batch | the whole corpus | best specialization; needs one small all-reduce of counts |

### Auxiliary-loss-free balancing with a routing bias

Wang et al. (Aug 2024) proposed removing the trade-off entirely. Give each expert a bias $b_i$ that is added to its score **only for selection**:

$$\mathcal{T}_t = \mathrm{TopK}\big(\{ s_{i,t} + b_i \}_{i=1}^{E},\, k\big), \qquad g_{i,t} \propto s_{i,t} \ \text{for } i \in \mathcal{T}_t .$$

After each step, count the tokens $c_i$ per expert over the whole batch and nudge the bias against the error:

$$b_i \leftarrow b_i + u \cdot \mathrm{sign}(\bar{c} - c_i),$$

where $\bar c$ is the mean count and $u$ the update rate. Overloaded experts get a lower bias and lose marginal tokens; underloaded experts gain them. The bias gets no gradient and never touches the gate values, so it does not distort what the experts compute. It is a feedback controller, not a loss. Example with $u = 0.1$: counts $[10, 2, 6]$ (mean 6) give bias updates $[-0.1, +0.1, 0]$.

DeepSeek-V3 uses this with $u = \gamma = 0.001$ for the first 14.3T tokens and $0$ for the last 500B, plus a tiny **complementary sequence-wise loss** ($\alpha = 10^{-4}$) only to stop extreme imbalance inside a single sequence. In ablations at 15.7B and 228.7B total parameters, the bias method beat a pure aux-loss baseline on most benchmarks. Kimi K2 and DeepSeek-V4 use the same method (`topk_method: noaux_tc`; V4 keeps 0.001 and 0.0001). Kimi K3 (Jul 2026) sets each bias from a quantile of the router-score distribution ("Quantile Balancing") instead of the $\pm u$ sign rule, and freezes it at inference.

**Zero-computation experts** use the bias controller to vary compute per token. Meituan's [LongCat-Flash](https://arxiv.org/abs/2509.01322) (Sep 2025) adds $Z$ experts that return their input unchanged to its $N$ FFN experts; top-$k$ picks from all $N + Z$. Picking a zero expert saves compute, so active parameters become an average: with 512 FFN and 256 zero experts at $k = 12$, LongCat-Flash activates 18.6B-31.3B per token, 27B on average. Only FFN experts get bias updates, steered (by a PID controller) toward the share implied by $K_e < k$ real experts per token; the average settled within 1% after about 20B tokens.

### Capacity factor and token dropping

GShard and Switch gave each expert a fixed buffer, because hardware likes fixed shapes:

$$\text{capacity} = \mathrm{CF} \times \frac{k\, T}{E},$$

where $T$ is the tokens in the group (e.g. per device) and $\mathrm{CF}$ is the **capacity factor**. Tokens beyond an expert's capacity are **dropped**: that expert skips them, and they pass only via the residual (and any other experts that took them).

Worked example: $T = 4096$ tokens, $E = 64$, $k = 8$. The balanced load is $4096 \times 8 / 64 = 512$ assignments per expert. With $\mathrm{CF} = 1.25$ each expert gets 640 slots. If a popular expert receives 900 assignments, 260 of them are dropped. A larger CF drops fewer tokens but wastes memory and compute on padding.

Dropping tokens hurts quality (tokens silently skip computation) and is a train/inference mismatch (inference usually does not drop). Modern training is **dropless**: MegaBlocks (2022) reformulated MoE as block-sparse matrix multiplies that handle any number of tokens per expert, and grouped GEMM kernels do the same. DeepSeek-V3 drops no tokens in training or inference. Dropless only works if balance is good, because a hot expert now makes its GPU slow instead of dropping work.

**Expert-choice routing** (Zhou et al., 2022) lets each expert pick its top tokens, so balance is perfect by construction. Autoregressive LLMs do not use it: a token's routing would depend on other tokens in the batch, including future ones, which breaks causal decoding.

### Router z-loss and other stabilizers

Routers are a known source of instability: one large logit saturates the softmax. ST-MoE (Zoph et al., 2022) added a **router z-loss**

$$\mathcal{L}_z = c_z \cdot \frac{1}{T} \sum_{t=1}^{T} \Big(\log \sum_{i=1}^{E} e^{u_{i,t}}\Big)^2, \qquad c_z = 10^{-3},$$

which penalizes large router logits without changing which expert wins. Other tricks: router logits and softmax in fp32, small router initialization. M12 covers the z-loss on the output softmax.

**The first layers.** Early-layer routing is hard to learn, because those layers see little more than the token identity:

- **Keep them dense.** DeepSeek-V3 makes its first 3 layers dense, Kimi K2 its first 1.
- **Hash routing** (DeepSeek-V4, 2026). In the first 3 MoE layers a fixed hash of the input **token ID** picks the experts, so no learned router can collapse (from Hash Layers, Roller et al., 2021).

**Anticipatory routing** (DeepSeek-V4) is a recovery tool. After a loss spike, training rolls back and runs for a while with features from the current parameters $\theta_t$ but routing indices from older parameters $\theta_{t-\Delta t}$, decoupling router and expert updates. It costs about 20% extra wall-clock time, so it runs only after spikes.

### Expert health and router drift: 2026 failure reports

- **Expert failures under healthy routing.** StepFun's [Step 3.5 Flash](https://arxiv.org/abs/2602.10604) (Feb 2026) saw two failures hidden from token counts and the loss. Some experts went dead (near-zero activations) "even when router dispatch remains stable"; a falling min-to-median norm ratio flags it early. In the deepest layers, the activation norm of one or two experts blew up; weight clipping only delayed it, and clipping activations inside the experts stopped it. Key metric: the **max-to-median ratio of per-expert activation norms** per layer.
- **Router collapse fixed by six changes at once.** In its first runs, Arcee's Trinity Large (Feb 2026) saw load drift until experts collapsed and MaxVio (the most-loaded expert's excess over the mean) climbed. Six simultaneous changes fixed it (a new bias-update rule, BF16 instead of MXFP8 kernels, z-loss, a sequence-wise aux loss, 6 dense first layers instead of 3, intra-document masking), with no attribution. A bug had also zeroed the z-loss weight. Log every stabilizer, and change one thing at a time.
- **Router drift during RL.** Xiaomi's [MiMo-V2.6 report](https://arxiv.org/abs/2610.11959) (Sep 2026; on arXiv Oct 2026) ran RL with a trainable and a frozen router. Trainable router: in one 384-expert layer the load's coefficient of variation (standard deviation over mean) rose from 0.78 to 2.0 within 20 steps, peak load from 6× to 16× the mean, cold experts (below 0.1× the mean) from 0.5% to 22%. Frozen: about 0.7, 5.5× and 1%, with benchmarks still improving. Resetting the router to its pre-RL weights restored balance, so router drift, not damaged experts, was the cause. Freeze the router during RL (M17).

## Expert parallelism and all-to-all

### Dispatch and combine

**Expert parallelism (EP)** places different experts on different GPUs: with EP degree $G$, each GPU holds $E/G$ experts of every MoE layer, while attention stays data parallel (each GPU processes its own tokens). Each MoE layer then needs two **all-to-all** collectives (M13 covers collectives):

1. **Dispatch**: every GPU sends each of its tokens' hidden states to the GPUs holding that token's $k$ experts.
2. Each GPU runs its local experts on the tokens it received (a grouped GEMM).
3. **Combine**: results go back to the token's home GPU, where they are weighted by $g_i$ and summed.

The backward pass repeats both in reverse. Traffic depends on routing, so imbalance causes compute stragglers and network hot spots.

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

So naive cross-node EP talks longer than it computes. Even optimized, DeepSeek's computation-to-communication ratio was "approximately 1:1", so they built DualPipe to overlap one micro-batch's all-to-all with another's computation (M13).

### Node-limited routing and overlap

Three tricks make EP practical:

- **Node-limited routing.** DeepSeek-V3 lets each token reach experts on at most $M = 4$ nodes (of 8 in its EP64 group), ranked by the sum of each node's top $k/M = 2$ expert affinities. A token crosses InfiniBand (about 50 GB/s per GPU) at most once per node, then fans out over NVLink (about 160 GB/s) inside the node.
- **Low-precision dispatch.** FP8 activations halve dispatch bytes. Thinking Machines (Nov 2026) dispatches in NVFP4 (4-bit) and combines in an 8-bit block format after a random Hadamard rotation (MXFP8 combine was hurt by outliers).
- **Overlap.** Split the batch into two micro-batches and run one's all-to-all while the other computes. DeepSeek's open-source DeepEP has fused dispatch/combine kernels that use few streaming multiprocessors (20 of the H800's 132 SMs for V3). DeepEP V2 (Apr 2026) rewrote it on NCCL Gin instead of NVSHMEM; V2.5 removed V1, so 2025 code needs porting.

Fine-grained experts make this harder (more destinations per token). Kimi K2 picked the smallest feasible EP size (16) so its communication could be fully overlapped.

### Latent MoE: shrink what you send

Dispatch bytes scale with $k \cdot d$. **LatentMoE** (NVIDIA Nemotron 3 Super, Mar 2026) shrinks $d$: a shared down-projection maps each token to a latent width $\ell < d$ before dispatch, routed experts work there, and an up-projection maps back after combine. Router and shared expert stay at full width. All-to-all bytes and expert weight reads fall by $d/\ell$, which buys more experts and a larger $k$. Nemotron 3 Super uses $d = 4096$, $\ell = 1024$, 512 experts and top-22; Kimi K3 halves the width (3,584 of 7,168). In the worked example above, $\ell = d/4$ turns 0.70 GB per GPU per layer into 0.18 GB at the same $k$.

## MoE inference trade-offs

### Memory vs compute

At inference an MoE needs **memory for total parameters** but **compute for active parameters**. Qwen3-30B-A3B needs about 61 GB for BF16 weights, nearly as much as a dense 32B (65.5 GB), but each generated token costs about $2 \times 3.35\text{B} \approx 6.7$ GFLOPs instead of about 66 GFLOPs.

Decoding one token at a time is **memory-bandwidth bound**: the GPU must read the weights it uses from HBM. At batch size 1, Qwen3-30B-A3B reads only attention plus 8 experts per layer, about 6.7 GB per token, versus 65.5 GB for the dense 32B: about 2 ms vs 20 ms per token on an H100 (3.35 TB/s). So MoEs feel fast on one machine, and gpt-oss-120b (116.8B total, 5.1B active, MXFP4 experts at 4.25 bits per parameter) fits on one 80 GB GPU and decodes quickly.

The KV cache depends on attention, not on the MoE. Qwen3-30B-A3B (48 layers, 4 KV heads of 128) needs $2 \times 48 \times 4 \times 128 \times 2 \text{ B} = 96$ KiB per token, 3.2 GB for a 32k-token sequence; Qwen3-32B (64 layers, 8 KV heads) needs 8.6 GB. The gap comes from fewer layers and KV heads, not sparsity (M09, M18).

### Batch size and expert coverage

With $B$ tokens in a decode step and uniform routing, the probability that a given expert is used by at least one token is

$$1 - \Big(1 - \frac{k}{E}\Big)^{B}.$$

For Qwen3-30B-A3B ($k/E = 8/128$): $B = 1$ touches 6.25% of experts, $B = 8$ about 40%, $B = 32$ about 87%, $B = 64$ about 98%. So at modest batch sizes you read almost all expert weights every step, like a dense model, but each expert sees only $Bk/E$ tokens (2 at $B = 32$).

A BF16 matrix multiply over $b$ tokens does $2b$ FLOPs per weight and reads 2 bytes per weight, so its intensity is $b$ FLOPs per byte. An H100's ridge point is $989 / 3.35 \approx 295$ FLOPs per byte. To be compute-bound, each expert needs about 300 tokens per step, which for Qwen3-30B-A3B means $B \approx 295 \times 128 / 8 \approx 4{,}700$ tokens in flight. Below that, MoE decoding waits on memory.

So large-scale MoE serving uses **wide EP**: each of many GPUs holds few experts and receives tokens from a huge combined batch. DeepSeek-V3 decodes on 320 GPUs (EP320, one expert per GPU), with per-expert batches "usually within 256 tokens", and duplicates hot experts (32 **redundant experts** in prefill), re-balanced from live statistics about every 10 minutes. Small deployments get the latency benefit; throughput needs EP engineering (M18).

## Conditional memory: a second sparsity axis

An MoE is **conditional compute**: each token runs only some weights. But much stored knowledge is lookup-like ("after *New York* comes *City* or *Times*"), and recalling it with matrix multiplies is wasteful. **Conditional memory** adds a huge embedding table indexed by the last few tokens (an N-gram), so recall costs a table read, not FLOPs.

**Engram** (DeepSeek, Jan 2026) hashes the last 2-3 token IDs (suffix N-grams) into large embedding tables, scales the looked-up vector by a sigmoid gate from the current hidden state (switching off memory that conflicts with the context), and adds it to the residual stream at one or two early layers. The address depends only on token IDs, so the needed rows are known before the forward pass reaches that layer: the table can live in host (CPU) memory, prefetched over PCIe (offloading a 100B-parameter table cost at most 2.8% throughput). The key finding is a **U-shaped allocation law**: at a fixed total parameter budget, moving some parameters from experts into Engram memory lowers the loss, up to a point. A 27B Engram model beat an MoE baseline matched in parameters and FLOPs (MMLU +3.4, BBH +5.0).

Qwen shipped it: Qwen3.8-Flash-Next (Aug 2026) adds 51B of N-gram tables to a 125B-total, 6B-active MoE, and **Qwen4-35B-A3B** (Dec 2026) adds 20B (at layer 2, 10M bigram and trigram entries) to a 35B-A3B MoE. Qwen's report is also a caution: about 25% in tables gave the lowest loss but no clear downstream gain, and a bigger N-gram vocabulary lowered loss while accuracy saturated.

Meituan's LongCat-Flash-Lite (Jan 2026) gives a sizing rule. It puts 31.4B of a 68.5B MoE (46%) into hashed N-gram embeddings. Embeddings beat more experts only once the MoE was already sparse enough that extra experts gave little, and the edge vanished as the embedding share neared 50%: keep N-gram embeddings at or below half of total parameters. Trap: hash collisions spike when the N-gram vocabulary size is near a multiple of the 128k base vocabulary. Count N-gram tables apart from "total parameters" (they cost host memory and PCIe bandwidth, not HBM or FLOPs), and judge them on benchmarks, not loss.

## Dense 32B vs MoE 30B-A3B: which should you build?

### The model zoo

| Model (year) | Total | Active | Layers | Routed $E$ / $k$ / shared | Notes |
|---|---|---|---|---|---|
| Mixtral 8x7B (2024) | 46.7B | 12.9B | 32 | 8 / 2 / 0 | coarse experts, softmax top-2 |
| DeepSeek-V3 (Dec 2024) | 671B | 37B | 61 (3 dense) | 256 / 8 / 1 | sigmoid, aux-loss-free, node-limited |
| Qwen3-30B-A3B (Apr 2025) | 30.5B | 3.3B | 48 | 128 / 8 / 0 | global-batch balance loss |
| Llama 4 Maverick (Apr 2025) | 400B | 17B | n/a | 128 / 1 / 1 | alternating dense and MoE layers |
| Kimi K2 (Jul 2025) | 1.04T | 32B | 61 (1 dense) | 384 / 8 / 1 | sparsity 48, MuonClip |
| gpt-oss-120b (Aug 2025) | 116.8B | 5.1B | 36 | 128 / 4 / 0 | softmax over top-4, MXFP4 experts |
| Qwen3.5-397B-A17B (Feb 2026) | 397B | 17B | 60 | 512 / 10 / 1 | hybrid Gated DeltaNet, multimodal |
| Step 3.5 Flash (Feb 2026) | 196B | 11B | 45 (3 dense) | 288 / 8 / 1 | EP-group loss, activation clipping |
| Trinity Large (Feb 2026) | 400B | 13B | 60 (6 dense) | 256 / 4 / 1 | normalized sigmoid, Muon |
| Nemotron 3 Super (Mar 2026) | 120.6B | 12.7B | 88 | 512 / 22 / 1 | LatentMoE, hybrid Mamba |
| DeepSeek-V4-Flash (Apr 2026) | 284B | 13B | 43 | 256 / 6 / 1 | sqrt-softplus, 3 hash-routed layers |
| DeepSeek-V4-Pro (Apr 2026) | 1.6T | 49B | 61 | 384 / 6 / 1 | same design, FP4 experts |
| Kimi K3 (Jul 2026) | 2.8T | 104B | 93 | 896 / 16 / 2 | half-width latent MoE |
| Mistral Large 4 (2026) | ~1T | 49B (52B with embeddings) | 72 (1 dense) | 128 / 4 / 1 | per-EP-group balance loss |
| MiMo-V2.6-Pro (Sep 2026) | 1.02T | 42B | 70 | 384 / 8 / 0 | router frozen during RL |
| Amazon Ergo (Dec 2026) | 1.1T | 55B | 64 (1 dense) | 256 / 8 / 1 | non-gated ReLU² experts, MXFP4 release |
| LongCat-2.5 (Nov 2026) | 1.6T | ~48B (varies) | 38 | 768 / 12 / 0, + 128 zero | zero-computation experts, W4A4 experts |
| Qwen4-35B-A3B (Dec 2026) | 35B + 20B N-gram | 3B | 40 | 256 / 8 / 1 | N-gram tables, hybrid attention |

The trend from 2024 to 2026 is clear: more and smaller experts, $E/k$ from 4 (Mixtral) to about 23-64, usually one shared expert, bias-based or global/EP-group balancing, no token dropping, and FP4 expert weights for serving.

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
| Rough quality class | 32B dense | about a 15B-dense class (Qwen: MoE bases match dense bases with 5× the active params) |

At **equal training compute**, the MoE wins clearly: the same FLOPs train it on ten times the tokens, or make it much bigger. At **equal memory**, dense wins: 30B of MoE weights hold less capability than 32B of dense weights. The MoE's real advantage is cheap tokens, in training and low-batch inference.

### How to decide for your 30-40B model

1. **What is fixed: compute or memory?** A fixed GPU-hour budget favors MoE. A fixed serving memory footprint (one 80 GB GPU, a laptop) favors dense, or an MoE with aggressive expert quantization like gpt-oss.
2. **Can you build the systems?** MoE training needs grouped GEMMs, all-to-all, EP-aware checkpointing, balance and expert-health monitoring, and more hyperparameters. Megatron-LM and TorchTitan support it (M13), but it is a first run's riskiest part.
3. **Do you have the data?** A 3B-active MoE given the compute of a dense 32B on 15T tokens would want about 150T tokens, far more than any open corpus. Equal-compute comparisons push you toward 10-20B active, that is, a 100-200B total MoE, no longer a 30-40B model.
4. **What will people do with it?** Fine-tuning and quantization tooling are simpler for dense models.

If systems risk binds, a dense 32B (OLMo 3 32B, Qwen3-32B) is still the safe first build, with a small MoE (like OLMoE, 1B active / 7B total) as a side project to learn the machinery. But late-2026 evidence moves the line toward MoE once you can run EP:

- **Same data, two shapes.** K2-Horizon (Sep 2026; report Nov 2026) trained a dense 32B and a 36B-A4B MoE (which also changes its attention) on the same 22T tokens. Mid-pretraining, the MoE trailed by only 1.2-3.7 points on four base benchmarks with about one-seventh the active parameters, and stays within a few points after post-training.
- **A fully open lab switching.** Ai2's next Olmo (Dec 2026 checkpoints; release early 2027) is a 72.6B-total, 4.1B-active MoE. Preliminary evaluations put it on par with or better than Olmo 3 32B at about 70% less training compute.

With a large budget and a strong systems team, the frontier is a ~30-50B-*active* MoE with several hundred billion total parameters.

Qwen ships a 35B-A3B shape at your size (Qwen3.6, Qwen4), a strong *serving* design given Qwen-scale data and tooling. DeepSeek-V4-Flash (13B active, 284B total) on 32T tokens costs $6 \times 13\text{B} \times 32\text{T} \approx 2.5 \times 10^{24}$ FLOPs, less than a dense 32B on 15T tokens ($2.9 \times 10^{24}$): a dense 32B's compute buys a 13B-active MoE with about 9× the total parameters, given 32T tokens and EP engineering.

## How frontier labs do it

- **DeepSeek-V3 (Dec 2024)**: the reference design; trained with EP64, 16-way pipeline parallel and ZeRO-1, no tensor parallelism.
- **Qwen3 (May 2025)**: Qwen3-30B-A3B is comparable to Qwen3-14B-Base.
- **Kimi K2 (Jul 2025)**: at fixed active parameters, sparsity 48 needed about 1.69× fewer FLOPs than sparsity 8 for the same validation loss.
- **gpt-oss (Aug 2025)**: MXFP4 expert weights are 90%+ of parameters.
- **2026 reports whose MoE choices are taught above**: [DeepSeek-V4](https://arxiv.org/abs/2606.19348) (Apr; also Muon and FP4 experts by quantization-aware training), [Kimi K3](https://arxiv.org/abs/2607.24653) (Jul), [Nemotron 3 Super](https://arxiv.org/abs/2604.12374) (Mar; also NVFP4 pretraining, M12), [Mistral Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B), and Qwen3.5 to Qwen4 (Feb-Dec; 3:1 Gated DeltaNet hybrid attention, M09).
- **Resizing a trained MoE (2026).** K-EXAONE 2.0 (LG, Aug 2026; [report](https://arxiv.org/abs/2608.04505)) grew 236B-A23B to 750B-A37B (48 to 78 layers, 128 to 256 experts, copies get random rotation noise). Inkling 2 Mini (Thinking Machines, Nov 2026; [post](https://thinkingmachines.ai/news/inkling-2-mini/)) pruned 384 to 128 experts in mid-training, healed by about 1T tokens of distillation. ERNIE 5.0 (Baidu, Feb 2026; [report](https://arxiv.org/abs/2602.04705)) samples fewer layers, an expert subset or a smaller top-k 20-25% of the time, so one run yields usable sub-models.
- **Amazon Ergo (Dec 2026)** ([card](https://huggingface.co/Amazon-FMR/Ergo); [LMSYS post](https://lmsys.org/blog/2026-12-01-amazon-ergo/)): non-gated ReLU² experts instead of SwiGLU, MXFP4 as the default checkpoint.
- **Meituan LongCat-2.5 (Nov 2026)** ([card](https://huggingface.co/meituan-longcat/LongCat-2.5)): 1.6T total, about 48B active: 768 FFN experts plus 128 zero experts, top-12, no shared expert. Each of 38 layers has two attention blocks and two dense MLPs around one MoE: LongCat-Flash's shortcut-connected layout, which runs a dense MLP during the all-to-all. So about 23B active parameters ($2 \times 38 \times 3 \times 8192 \times 12{,}288$) never vary with routing. Experts are W4A4: a shared input transform quantizes each token once, *before* copy and dispatch, so the same INT4 data is sent and multiplied.
- **Not an MoE: IBM Granite Switch 4.2 8B Preview (17 Dec 2026)** ([card](https://huggingface.co/ibm-granite/granite-switch-4.2-preview)). IBM calls it "coarse-grained expert switching", but a control token picks one adapter for all layers over a token span, on a dense base, with no learned router: a PEFT serving pattern (M15).
- **Microsoft MAI Base 2 (Oct 2026)** ([post](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/)): 2.8T / 80B active, weights not public, MoE in every layer (MAI Base 1 used every other layer); MoE-layer MFU rose from 24% to 35%.
- **Open and research**: OLMoE-1B-7B (2024, fully open) is the best small MoE to read code from; K2-Horizon-36B-A4B (with data, checkpoints and logs), Qwen4-35B-A3B and Arcee's [Trinity Mini](https://arxiv.org/abs/2602.17004) (26B-A3B, 10T tokens) are the open MoEs closest to your target size.

## Common mistakes and misconceptions

- "Mixtral 8x7B has 56B parameters" → 46.7B: only the MLPs are replicated. Always count from the config.
- "MoE experts specialize by topic, like a math expert and a history expert" → Mixtral's routing follows syntax more than domain (indentation, 'self' in Python), and micro-batch balance losses suppress domain specialization. Specialization is fine-grained, not human-labeled.
- "Training FLOPs for an MoE use total parameters" → Use active parameters: $C \approx 6 N_{\text{active}} D$. Total parameters over-estimate DeepSeek-V3's compute about 18×.
- "An MoE needs less GPU memory because only a few experts are active" → All experts must be in memory. An MoE saves compute and bandwidth per token, not capacity.
- "A strong auxiliary loss is free insurance" → A large $\alpha$ trades perplexity for balance. Prefer a small global-batch $\alpha$, or bias balancing with a tiny sequence-level loss.
- "The routing bias is a learned parameter" → The bias gets no gradient and only affects selection; gates use the raw scores. Putting it in the optimizer or the gates changes the method.
- "MoE inference is always faster" → At batch 1 it reads far fewer bytes per token; at moderate batches it reads almost all experts while each sees few tokens, so throughput needs very large batches or wide EP.
- "Balanced token counts mean healthy experts" → Step 3.5 Flash saw experts die under stable dispatch and others blow up unseen by the loss. Also track per-expert activation norms.

## Lab

**L07 · Mixture-of-Experts Layer** (`labs/l07_moe/`). You build a top-k router with softmax or sigmoid scores and gate normalization, SwiGLU experts, an optional fused shared expert, the Switch-style balance loss $E \sum_i f_i P_i$ and the auxiliary-loss-free bias update, and check the routing math against hand-computed cases. Read "The router and top-k gating" and "Load balancing" first.

```bash
uv run pytest tests/labs/test_l07_moe.py                          # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l07_moe.py      # your attempt
```

## Read more

- [Switch Transformers](https://arxiv.org/abs/2101.03961) — Fedus, Zoph, Shazeer, 2021. Top-1 routing, the $\alpha E \sum f_i P_i$ loss, capacity factor, selective precision for the router.
- [ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906) — Zoph et al., 2022. The router z-loss and a practical guide to MoE instabilities.
- [Mixtral of Experts](https://arxiv.org/abs/2401.04088) — Jiang et al., 2024. The open MoE that made top-2 of 8 mainstream; routing analysis.
- [DeepSeekMoE](https://arxiv.org/abs/2401.06066) — Dai et al., 2024. Fine-grained expert segmentation and shared expert isolation.
- [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664) — Wang et al., 2024. The bias-based balancing used in DeepSeek-V3.
- [Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized Mixture-of-Expert Models](https://arxiv.org/abs/2501.11873) — Qiu et al. (Qwen), 2025. Why micro-batch balance losses kill specialization.
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — 2024. Sigmoid and node-limited routing, EP, DualPipe, and serving a 671B MoE.
- [OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060) — Muennighoff et al., 2024. Fully open small MoE with many ablations.
- [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372) — Cheng et al. (DeepSeek), 2026. Engram N-gram memory and the U-shaped experts-vs-memory allocation law.
- [Step 3.5 Flash technical report](https://arxiv.org/abs/2602.10604) — StepFun, 2026. Concrete MoE failure notes: dead experts under stable routing, activation vs weight clipping, EP-group balancing.
- [K2-Horizon technical report](https://arxiv.org/abs/2611.21003) — K2 Team, 2026. A dense 32B and a 36B-A4B MoE on the same data, fully open: the closest dense-vs-MoE comparison at your size.

## Key terms

- **Mixture of experts (MoE)** — Many expert MLPs plus a router that sends each token to a few of them.
- **Router (gate)** — A linear layer scoring every expert; the top-k scores pick experts and set their weights.
- **Total vs active parameters** — Everything stored (sets memory) vs what one token uses (sets FLOPs per token).
- **Sparsity ($E/k$)** — Routed experts divided by routed experts per token.
- **Fine-grained experts** — Many narrow experts, more of them active: more combinations at the same cost.
- **Shared expert** — An expert every token uses, holding common knowledge.
- **Routing collapse** — A few experts take most tokens and the rest stop learning.
- **Load-balancing (auxiliary) loss** — $\alpha E \sum_i f_i P_i$, which pushes routing toward uniform load.
- **Auxiliary-loss-free balancing** — A per-expert bias, used only for selection, updated by $\pm u$ from load counts.
- **Capacity factor** — Multiplier on balanced load that sets each expert's buffer.
- **Token dropping** — Skipping tokens that overflow an expert's capacity.
- **Router z-loss** — A penalty on the squared log-sum-exp of router logits.
- **Expert parallelism (EP)** — Different experts on different GPUs.
- **All-to-all (dispatch / combine)** — Sends tokens to their experts' GPUs and brings results back.
- **Node-limited routing** — Capping each token's experts to a few nodes to limit cross-node traffic.
- **Sqrt-softplus gating** — DeepSeek-V4's router score $\sqrt{\ln(1+e^{u})}$: positive, per-expert, non-saturating.
- **Hash routing** — Choosing experts by a fixed hash of the token ID instead of a learned router.
- **Anticipatory routing** — Routing with older parameters $\theta_{t-\Delta t}$ to damp router-expert feedback after a loss spike.
- **Zero-computation expert** — An identity expert; picking it saves compute, so active parameters vary per token.
- **Router drift / router freezing** — Load collapse from router updates during RL; prevented by freezing the router.
- **LatentMoE** — Routed experts in a latent width $\ell < d$, cutting all-to-all bytes and weight reads by $d/\ell$.
- **Conditional memory (Engram, N-gram embeddings)** — Hashed N-gram embedding tables read by lookup: parameters without FLOPs or HBM.
