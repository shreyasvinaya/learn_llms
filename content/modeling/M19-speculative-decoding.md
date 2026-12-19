# M19 · Speculative Decoding and Fast Generation

> Reasoning models and agents now emit tens of thousands of tokens per task, so per-user decode speed is a product feature; speculative decoding is the one trick that makes a 30-40B model generate 2-3x faster per user with provably identical outputs, and modern models (DeepSeek-V3/V4, Qwen3-Next, GLM-5, Nemotron 3, Kimi K3) train their own drafters for it.

## Learning goals

- You can explain why verifying $k$ drafted tokens costs about the same as generating one token, using the memory-bound nature of decode.
- You can state the speculative-sampling acceptance rule and prove that the output distribution equals the target model's distribution.
- You can compute the acceptance rate $\alpha$ from two distributions and the expected tokens per target call and speedup from $\alpha$, the draft length $\gamma$ and the draft cost $c$.
- You can compare drafters: separate small models, Medusa heads, EAGLE-1/2/3, multi-token-prediction (MTP) heads, 2026 parallel drafters (DFlash, DSpark), n-gram and prompt lookup, lookahead decoding, and layer-skipping self-speculation.
- You can configure speculation in vLLM and SGLang, predict when it stops helping (large batches, low acceptance, short outputs), and explain how load-aware verification length fixes the large-batch case.

## Watch first

- [How LLMs Get Faster Without Changing Their Outputs | Speculative Decoding](https://www.youtube.com/watch?v=l8gWQlrVOKQ) — Jia-Bin Huang, ~25 min. Animated walk from draft-and-verify and the rejection-sampling proof to draft trees, Medusa, MTP, EAGLE-1/2/3, DFlash and DFlash 2. Watch first; it covers this whole lesson visually.
- [Speculative Decoding: When Two LLMs are Faster than One](https://www.youtube.com/watch?v=S-8yr_RibJ4) — Efficient NLP, ~13 min. A short, careful explanation of the acceptance rule and why the output distribution is preserved.
- [Lecture 22: Hacker's Guide to Speculative Decoding in VLLM](https://www.youtube.com/watch?v=9wNAgpX6z_4) — GPU MODE (Cade Daniel), ~69 min. How a real engine combines continuous batching with speculation: proposer/scorer/verifier, proposal methods, dynamic speculation. Watch for the batch-size discussion.
- [Speculative Decoding, Explained: Why EAGLE-3 Finally Scales | 20-Min Deep Dive](https://www.youtube.com/watch?v=aXdQ3JbRb98) — Papers by Hand, ~22 min. The EAGLE lineage in detail: feature-level drafting, dynamic trees, and EAGLE-3's training-time test.

## Draft, then verify

### Why decoding wastes the GPU

M18 showed that a decode step is memory-bandwidth-bound: each step reads every weight once to produce one token per sequence. For Qwen3-32B in BF16 on two H100s with tensor parallelism, that read takes about $65.6\ \text{GB} / 6.7\ \text{TB/s} \approx 9.8$ ms, while the FLOPs for one token would take well under a millisecond. At small batch the tensor cores sit idle almost all the time.

Speculative decoding spends that idle compute. The idea, from Leviathan, Kalman and Matias (2022) and independently Chen et al. at DeepMind (2023):

1. A cheap **drafter** guesses the next $\gamma$ tokens.
2. The big **target** model scores all $\gamma$ guesses **in one forward pass**.
3. A rule keeps the longest prefix of guesses the target agrees with, plus one token from the target itself.

If the drafter is often right, each expensive target pass yields several tokens instead of one.

### Verifying k tokens costs about one forward pass

Feeding the target $k = \gamma + 1$ tokens instead of 1 changes each linear layer from a matrix-vector product to a $k$-row matrix product. Bytes read: still all the weights, plus the KV cache, the same as before. FLOPs: $k$ times more. From M18, the arithmetic intensity of the linear layers is about $k$ FLOPs/byte at batch 1, and an H100's ridge point is about 295. As long as $k \ll 295$, the step stays bandwidth-bound and its time barely changes:

$$
t_{\text{step}}(k) \approx \max\!\left(\frac{\text{bytes}}{W},\ \frac{2 N k}{F}\right) = \frac{\text{bytes}}{W} \quad \text{for small } k,
$$

where $N$ is the parameter count, $W$ the memory bandwidth and $F$ the peak FLOP/s. Attention also reads the cache once for all $k$ new queries. So scoring 5 tokens costs essentially one decode step. This is the whole economic argument, and it also tells you when it breaks: when the batch already has enough tokens to be compute-bound (see "When speculation does not help").

The verification pass is an ordinary causal forward pass over `prefix + drafts`. Because of causal masking, position $i$'s output is exactly the target's next-token distribution given the prefix and the first $i - 1$ drafts. One pass therefore gives $p_1, \dots, p_{\gamma + 1}$: the target's distribution at every draft position, plus one more after the last draft.

### The loop step by step

```mermaid
sequenceDiagram
    participant D as Drafter (cheap)
    participant T as Target (expensive)
    Note over D: prefix x
    D->>D: sample d1 ~ q1, d2 ~ q2, ..., dγ ~ qγ (γ cheap steps)
    D->>T: x + [d1..dγ]
    T->>T: one forward pass → p1 .. pγ+1
    T->>T: accept d1..dn by the rule, then residual sample at first reject (or bonus from pγ+1)
    T-->>D: n accepted + 1 new token, caches rolled back past them
```

After each round, both models' KV caches must be **rolled back** past the rejected drafts. With a pre-allocated cache (L05) this is just moving the write pointer back; with paged caches the engine frees the extra slots.

## The acceptance rule

### Greedy verification

With greedy decoding (temperature 0), the rule is simple: accept draft $d_i$ if it equals $\arg\max p_i$; at the first mismatch, output $\arg\max p_i$ instead and stop. If all $\gamma$ match, also output $\arg\max p_{\gamma+1}$. Every output token is the target's own argmax given the tokens before it, so the output is **identical** to greedy decoding with the target alone. A test in Lab L06 checks exactly this.

### Speculative sampling

For sampling, write $q_i(\cdot)$ for the drafter's distribution and $p_i(\cdot)$ for the target's distribution at draft position $i$ (both after the same temperature and filtering). For $i = 1, \dots, \gamma$:

1. Accept $d_i$ with probability $\min\!\left(1, \dfrac{p_i(d_i)}{q_i(d_i)}\right)$.
2. If rejected, sample a replacement from the **residual distribution**
$$
r_i(x) = \frac{\max\big(0,\ p_i(x) - q_i(x)\big)}{\sum_y \max\big(0,\ p_i(y) - q_i(y)\big)}
$$
and stop the round.
3. If all $\gamma$ drafts are accepted, sample one **bonus** token from $p_{\gamma+1}$.

Intuition: where the drafter **under**-proposes a token ($q < p$), any proposal of it is accepted; where it **over**-proposes ($q > p$), the excess is thrown away by rejection, and the residual hands that probability mass back to the tokens the drafter under-proposed.

```python
import torch

def rejection_sample(p: torch.Tensor, q: torch.Tensor, drafts: torch.Tensor) -> list[int]:
    """p: (γ+1, V) target probs, q: (γ, V) draft probs, drafts: (γ,) draft token ids.
    Returns the accepted drafts plus one corrected or bonus token."""
    out = []
    for i, d in enumerate(drafts.tolist()):
        if torch.rand(()) < torch.clamp(p[i, d] / q[i, d], max=1.0):
            out.append(d)                                 # accept
            continue
        resid = torch.clamp(p[i] - q[i], min=0.0)
        out.append(int(torch.multinomial(resid / resid.sum(), 1)))  # correct and stop
        return out
    out.append(int(torch.multinomial(p[-1], 1)))         # all accepted: bonus token
    return out
```

### Proof that the output distribution is unchanged

Take one position with target $p$ and drafter $q$. Let

$$
\alpha = \sum_x \min\big(p(x), q(x)\big)
$$

be the probability that a draft is accepted (derived below). The emitted token $X$ is either an accepted draft, or a residual sample after a rejection:

$$
P(X = x) = \underbrace{q(x) \min\!\left(1, \frac{p(x)}{q(x)}\right)}_{\text{draft } x \text{, accepted}} + \underbrace{(1 - \alpha)}_{\text{some draft rejected}} \cdot r(x).
$$

The first term is $\min(q(x), p(x))$. For the second, note $\max(0, p - q) = p - \min(p, q)$, so its sum over $x$ is $1 - \alpha$ and $r(x) = (p(x) - \min(p(x), q(x))) / (1 - \alpha)$. Therefore

$$
P(X = x) = \min(p(x), q(x)) + p(x) - \min(p(x), q(x)) = p(x).
$$

So each emitted token has exactly the target's distribution given the tokens before it. By induction over positions (each later position conditions on the tokens actually emitted, and the bonus token is sampled from $p$ directly), the whole sequence has the target's distribution. The method is **lossless**: not "close", the same distribution. The drafter only affects speed.

Two practical caveats. First, losslessness holds only "up to the precision limits of hardware numerics" (vLLM's wording): verifying 5 tokens at once uses different kernel shapes than 5 single steps, so logits differ in the last bits. Second, it requires $p$ and $q$ to be the exact distributions used for sampling, after the same temperature, top-p and other filters; applying them inconsistently breaks the guarantee.

**Worked example.** Vocabulary of 3 tokens. Target $p = (0.5, 0.3, 0.2)$, drafter $q = (0.2, 0.6, 0.2)$.

- $\alpha = \min(0.5, 0.2) + \min(0.3, 0.6) + \min(0.2, 0.2) = 0.2 + 0.3 + 0.2 = 0.7$.
- Acceptance probability per draft: token A: $\min(1, 0.5/0.2) = 1$; token B: $0.3/0.6 = 0.5$; token C: $1$.
- Residual: $\max(0, p - q) = (0.3, 0, 0)$, normalized $(1, 0, 0)$. All rejected mass goes to A, the token the drafter under-proposes.
- Check: $P(A) = 0.2 + 0.3 \times 1 = 0.5$, $P(B) = 0.3$, $P(C) = 0.2$. Equal to $p$.

### Acceptance rate and total variation distance

The probability that a draft is accepted is

$$
P(\text{accept}) = \sum_x q(x) \min\!\left(1, \frac{p(x)}{q(x)}\right) = \sum_x \min(p(x), q(x)) = \alpha .
$$

Since $\sum_x \min(p, q) = 1 - \tfrac12 \sum_x |p(x) - q(x)|$, we get $\alpha = 1 - \mathrm{TV}(p, q)$, where TV is the **total variation distance**. A drafter is good exactly when its distribution is close to the target's in TV, position by position. Two consequences:

- $\alpha$ depends on the **text**, not only on the drafter: boilerplate, code and copying give high $\alpha$; creative writing at high temperature gives low $\alpha$.
- Temperature matters. At $\tau \to 0$ both distributions become one-hot and $\alpha$ is 1 or 0 (match or not). At higher temperature both spread out and $\alpha$ can move either way, so measure it with your real sampling settings.

## Expected speedup

### Tokens per target call

Let $\alpha$ be the per-position acceptance probability and assume, as Leviathan et al. do, that acceptances are independent with the same $\alpha$. Let $n$ be the number of accepted drafts in one round, $0 \le n \le \gamma$. Draft $i$ is reached and accepted only if drafts $1, \dots, i$ are all accepted: $P(n \ge i) = \alpha^i$. Every round emits $n + 1$ tokens (the accepted drafts plus one corrected or bonus token), so

$$
\mathbb{E}[\text{tokens per round}] = 1 + \sum_{i=1}^{\gamma} \alpha^i = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}.
$$

As $\gamma \to \infty$ this approaches $1 / (1 - \alpha)$: with $\alpha = 0.8$ you can never average more than 5 tokens per target call, however long the draft.

### Speedup with draft cost

Each round costs one target pass plus $\gamma$ drafter passes. Let $c$ be the cost of one drafter pass relative to one target pass. Ignoring the small extra cost of verifying $\gamma + 1$ tokens instead of 1, the **wall-clock speedup** over plain decoding is

$$
S(\alpha, \gamma, c) = \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(\gamma c + 1)} .
$$

This is the formula from Leviathan et al. (2022). It shows the two levers: raise $\alpha$ (a better drafter) and lower $c$ (a cheaper drafter). The ideal is a drafter that is almost free and agrees with the target, which is why 2024-2026 methods put the drafter **inside** the target: they reuse its hidden states (very informative, so high $\alpha$) and cost a single layer (tiny $c$).

```python
def expected_tokens(alpha: float, gamma: int) -> float:
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)

def speedup(alpha: float, gamma: int, c: float) -> float:
    return expected_tokens(alpha, gamma) / (gamma * c + 1)

best = max(range(1, 16), key=lambda g: speedup(0.8, g, 0.05))
print(expected_tokens(0.8, 4), speedup(0.8, 4, 0.05), best)   # 3.36, 2.80, 8
```

### Worked example: choosing gamma

Take a drafter with $c = 0.05$ (for example a 1.7B draft for a 32B target is about 5% of the bytes per step). Speedup $S$ for different $\gamma$:

| $\alpha$ | $\gamma=1$ | $\gamma=2$ | $\gamma=3$ | $\gamma=4$ | $\gamma=5$ | $\gamma=8$ | best $\gamma$ |
|---|---|---|---|---|---|---|---|
| 0.6 | 1.52 | 1.78 | 1.89 | **1.92** | 1.91 | 1.77 | 4 |
| 0.8 | 1.71 | 2.22 | 2.57 | 2.80 | 2.95 | **3.09** | 8 |
| 0.9 | 1.81 | 2.46 | 2.99 | 3.41 | 3.75 | 4.38 | 13 |

Readings:

- At $\alpha = 0.8, \gamma = 4$: $\mathbb{E}[\text{tokens}] = (1 - 0.8^5)/0.2 = 3.36$ and $S = 3.36 / 1.2 = 2.80$.
- The curve is flat near the optimum: $\gamma = 5$ already gives 95% of the best speedup for $\alpha = 0.8$. Because real verification costs rise with $\gamma$ (more tokens, more KV slots, rejected work at larger batch), engines use small $\gamma$, typically 2-5, or a tree.
- A more expensive drafter shrinks the best $\gamma$: with $c = 0.2$ and $\alpha = 0.6$ the best is $\gamma = 2$ at only 1.40x.
- DeepSeek-V3's MTP head is $\gamma = 1$ with $\alpha \approx 0.85$-$0.90$: expected tokens $1 + \alpha = 1.85$-$1.90$, close to the 1.8x tokens-per-second gain DeepSeek reports (the MTP module's cost and overheads explain the gap).

## Drafters that live inside the target

A separate draft model (same tokenizer, e.g. Qwen3-0.6B or 1.7B drafting for Qwen3-32B) is the simplest option, but it has its own KV cache, its own memory and its own parallelism, and it only sees tokens, not the target's internal state. The methods below attach a small drafter to the target itself.

### Medusa heads and tree attention

**Medusa** (Cai et al., 2024) adds $K$ extra **decoding heads** on the target's last hidden state $h_t$. Head $k$ predicts the token $k + 1$ positions ahead (the original LM head still predicts the next token). Each head is "a single layer of feed-forward network with a residual connection", with its own output matrix initialized from the LM head:

$$
p^{(k)}_t = \operatorname{softmax}\!\Big(W_2^{(k)} \big(\operatorname{SiLU}(W_1^{(k)} h_t) + h_t\big)\Big).
$$

All heads run in parallel from the same $h_t$, so drafting costs almost nothing. The weakness: head 3 must guess token $t + 4$ without knowing what tokens $t+2, t+3$ will be, so its accuracy falls quickly with $k$.

Medusa compensates with **tree verification**. Take the top-$s_k$ candidates of each head and form their Cartesian product (e.g. top-2 from head 1 × top-3 from head 2 = 6 candidate continuations). Pack all candidates into one sequence arranged as a tree, and verify them in one forward pass with a **tree attention mask**: each token attends only to its ancestors on its own branch, with position ids set by depth. The longest accepted path wins. Trees raise the expected accepted length at the cost of more tokens per verification pass, which is cheap while decode is memory-bound.

Medusa-1 trains only the heads on a frozen target (reported over 2.2x speedup); Medusa-2 fine-tunes target and heads together (2.3-3.6x). Medusa also proposes a "typical acceptance" rule for sampling that accepts any plausible token; the authors state it does not keep an exact correspondence with the model's distribution, so it is **not lossless**. Use standard rejection sampling (or its tree generalization from SpecInfer) when exactness matters.

### EAGLE-1, EAGLE-2 and EAGLE-3

**EAGLE** (Li et al., 2024) asks: what is the easiest thing for a tiny drafter to predict? Its answer is the target's **features** (the hidden state before the LM head), not tokens. The drafter is one transformer decoder layer that runs autoregressively on features. At each step it takes the previous feature $f_{t}$ together with the embedding of the token actually sampled at the next step, $e_{t+1}$, and predicts $f_{t+1}$; the target's frozen LM head turns $f_{t+1}$ into a token distribution. Feeding the sampled token "advanced by one time step" removes the uncertainty about which token was chosen, which the paper identified as the main source of drafting error. Reported: 2.7-3.5x latency speedup on LLaMA2-Chat 70B, lossless.

**EAGLE-2** (Li et al., 2024) keeps the drafter and changes the tree. Earlier methods used a fixed tree shape, assuming acceptance depends only on position. EAGLE-2 observed that it depends on context, and that the drafter's confidence scores are well calibrated estimates of acceptance. It grows a **dynamic draft tree** each round: expand the branches with the highest joint confidence, then rerank and keep the best nodes for verification. Reported: 3.05-4.26x, 20-40% faster than EAGLE-1.

**EAGLE-3** (Li et al., 2025) found that EAGLE's gains stopped improving with more drafter training data, and made two changes:

1. **Drop feature prediction.** The feature-regression loss constrained the drafter; EAGLE-3 predicts tokens directly.
2. **Multi-layer feature fusion.** Instead of only the top-layer feature, it concatenates low-, middle- and high-level features from the target and projects them back to the hidden size with a linear layer.

Without the feature loss, the drafter's later steps no longer get target-like inputs, so EAGLE-3 uses **training-time test**: during training it feeds the drafter its own outputs, simulating multi-step drafting (implemented with adjusted attention masks). With these changes the speedup keeps growing as drafter training data grows. Reported: up to 6.5x, about 1.4x over EAGLE-2, and 1.38x throughput at batch 64 in SGLang. Both vLLM and SGLang support it, and SGLang's docs recommend it for the best speed/quality trade-off.

### Multi-token prediction heads (DeepSeek-V3)

**Multi-token prediction (MTP)** trains the drafter during **pretraining**. Gloeckle et al. (Meta, 2024) put $n$ independent output heads on a shared trunk to predict the next $n$ tokens as an auxiliary loss; models trained with 4-token prediction were reported up to 3x faster at inference with self-speculative decoding.

**DeepSeek-V3** (Dec 2024) made the extra predictions **sequential** to keep the causal chain, like EAGLE. With depth $D$, MTP module $k$ has its own transformer block $\mathrm{TRM}_k$ and projection $M_k \in \mathbb{R}^{d \times 2d}$, and shares the embedding and output head with the main model. For token $i$ at depth $k$:

$$
h_i'^{\,k} = M_k \big[\operatorname{RMSNorm}(h_i^{k-1}) ;\ \operatorname{RMSNorm}(\operatorname{Emb}(t_{i+k}))\big], \qquad h^k = \mathrm{TRM}_k(h'^{\,k}), \qquad P^k_{i+k+1} = \operatorname{OutHead}(h_i^k),
$$

where $h^0$ is the main model's final hidden state and $[\cdot;\cdot]$ is concatenation. The MTP loss is the average cross-entropy over depths, weighted by $\lambda$ (0.3 for the first 10T tokens, 0.1 for the remaining 4.8T). DeepSeek-V3 uses $D = 1$. Its main purpose is better training signal; at inference the module can be dropped, or reused as a drafter. DeepSeek reports the second token is accepted 85-90% of the time across topics, for 1.8x tokens per second.

```python
import torch
import torch.nn as nn

class MTPModule(nn.Module):
    """One DeepSeek-V3-style MTP depth: predict token i+2 from h_i and the embedding of t_{i+1}."""
    def __init__(self, d: int, block: nn.Module, embed: nn.Embedding, head: nn.Linear):
        super().__init__()
        self.norm_h, self.norm_e = nn.RMSNorm(d), nn.RMSNorm(d)
        self.proj = nn.Linear(2 * d, d, bias=False)       # M_k
        self.block, self.embed, self.head = block, embed, head   # embed and head shared with main model

    def forward(self, h: torch.Tensor, next_tokens: torch.Tensor) -> torch.Tensor:
        x = self.proj(torch.cat([self.norm_h(h), self.norm_e(self.embed(next_tokens))], dim=-1))
        return self.head(self.block(x))                   # logits for the token after next
```

At inference with $\gamma = 1$: the main model's forward pass gives token $t+1$ and, through the MTP module, a draft for $t+2$. The next pass verifies that draft while also producing the next pair. Because the module is trained jointly on the pretraining data and sees the target's final hidden state, $\alpha$ is high without any separate drafter training.

From 2025 to mid-2026, MTP layers were the standard shipped drafter, and labs found ways to draft more than one token from them:

- **MiMo-V2-Flash** (Xiaomi, Jan 2026) trains 3 MTP layers of about 0.33B parameters each and reports up to 3.6 accepted tokens per round and 2.6x decode speedup with all three ([arXiv 2601.02780](https://arxiv.org/abs/2601.02780)).
- **DeepSeek-V4** (Apr 2026) keeps V3's MTP configuration (one module); "MTP-1" is the production baseline that DeepSeek's later drafters are measured against.
- **GLM-4.5** (Jul 2025) added an MoE layer as its MTP layer; **GLM-5** (Feb 2026) trains **3 MTP layers that share parameters**, keeping the drafter's memory at DeepSeek-V3's level while giving longer accepted lengths than DeepSeek-V3.2 at 4 speculative steps.
- **Nemotron 3 Super** (NVIDIA, Mar 2026) trains 2 shared-weight MTP layers so one head can be applied recursively for long drafts. At draft length 7 it reports a mean acceptance length of 3.45 tokens per verification step, against 2.70 for DeepSeek-R1 and 3.33 for Qwen3-Next on the same benchmark.
- **Kimi K3** (Jul 2026) pretrains one MTP layer, then **fine-tunes it into an EAGLE-3-style drafter** with the target frozen: fused features from three depths, training-time test unrolled 7 steps, and a loss equal to $-\log \alpha$ (the negative log of the acceptance rate) instead of a KL divergence to the target.

For your own 30-40B model, an MTP layer is a cheap decision at pretraining time that gives you a good drafter (pretraining side: M12); you can still upgrade it to an EAGLE-3-style drafter later. One 2026 result on the MTP loss itself: Soft-MTP (Oct 2026; [arXiv 2610.38331](https://arxiv.org/abs/2610.38331)) splits the MTP cross-entropy gradient into a KL term that pulls each head toward the model's own next-token distribution and a noisy residual, and keeps only the KL term. This one-line change gave lower perplexity and faster speculative decoding, but was tested only up to 1.2B parameters: an ablation to run, not a default.

### 2026: parallel drafters and adaptive verification

An autoregressive drafter (EAGLE, MTP applied recursively) pays $\gamma$ sequential drafter passes per round. A **parallel drafter** proposes the whole block of $\gamma$ tokens in **one** pass, so the draft cost per round no longer grows with $\gamma$. The price is that later positions are guessed without seeing the earlier drafts, so acceptance decays along the block ("suffix decay"). With a per-position conditional acceptance $\alpha_i$ the expected tokens per round become

$$
\mathbb{E}[\text{tokens per round}] = 1 + \sum_{i=1}^{\gamma} \prod_{j=1}^{i} \alpha_j ,
\qquad
S = \frac{\mathbb{E}[\text{tokens per round}]}{1 + c_{\text{round}}} ,
$$

where $\prod_{j \le i} \alpha_j$ is the probability that draft $i$ survives, and $c_{\text{round}}$ is the cost of all drafting in one round relative to one target pass. With constant $\alpha$ this reduces to the formula above.

- **DFlash** (Chen, Liang, Liu; Feb 2026, ICML 2026; [arXiv 2602.06036](https://arxiv.org/abs/2602.06036)): a small **block-diffusion** drafter (diffusion LMs: M20) conditioned on the target's hidden features fills a whole block in one forward pass. It reports over 6x lossless acceleration and up to 2.5x the speedup of EAGLE-3. **DDTree** (Apr 2026; [arXiv 2604.12989](https://arxiv.org/abs/2604.12989)) builds a draft tree from DFlash's per-position distributions instead of verifying a single path.
- **DSpark** (DeepSeek, Jul 2026; [arXiv 2607.05147](https://arxiv.org/abs/2607.05147)): a parallel backbone plus a light sequential module to fight suffix decay, and **confidence-scheduled verification**: for each request it estimates the survival probability of each draft prefix and, using a profile of the engine's throughput, verifies only as many drafts as pay off at the current load. In DeepSeek-V4 production serving it raised per-user generation speed by 60-85% over MTP-1 at matched throughput.
- **DFlare** (Jun 2026; [arXiv 2606.02091](https://arxiv.org/abs/2606.02091)): in DFlash every draft layer reads one fused feature from a few target layers; DFlare gives each draft layer its own learned mix of many target layers, so deeper drafters keep improving, and triples the training data. Reported: 5.52x on Qwen3-4B, about 11% over DFlash.
- **DSpine** (Sep 2026; [arXiv 2609.36173](https://arxiv.org/abs/2609.36173)): still one parallel pass, but at every layer each draft position receives causal conditioning from its predecessor, which attacks suffix decay directly. On Qwen3-8B at temperature 0, mean acceptance length rose from 3.77 (DFlash) to 4.82 (+27.8%), and SGLang throughput by 23.3%.
- **DMTP** (Nov 2026; [arXiv 2611.37561](https://arxiv.org/abs/2611.37561)): the model's native MTP head proposes the first token of the block and a DFlash drafter, given that token's MTP hidden state, fills the rest in parallel. Reported: up to 35.64% longer accepted length than DFlash2 on long-context workloads.

**Worked example.** Compare three drafters for one target (costs are illustrative):

| Drafter | $\gamma$ | Acceptance | Draft cost per round | $\mathbb{E}[\text{tokens}]$ | $S$ |
|---|---|---|---|---|---|
| MTP-1 | 1 | 0.85 | 0.05 | 1.85 | 1.76x |
| Autoregressive (EAGLE-like) | 5 | 0.8 at every position | $5 \times 0.05 = 0.25$ | 3.69 | 2.95x |
| Parallel block drafter | 7 | 0.90, 0.85, ..., 0.60 (decays by 0.05) | 0.10 | 4.39 | 3.99x |

The parallel drafter wins despite lower acceptance at the end of the block, because seven guesses cost one pass. If the decay were removed (0.9 at every position) it would reach 5.70 tokens and 5.18x: that is the gap DSpark's sequential module goes after. The decaying drafter's survival probabilities $\prod_{j \le i} \alpha_j$ are 0.90, 0.77, 0.61, 0.46, 0.32, 0.21, 0.13. At low load every verified slot is free, so verify all 7. At high load each verified slot costs real compute (see "When speculation does not help"), so a scheduler that verifies only slots with survival above, say, 0.3 keeps 5 drafts and 4.06 expected tokens (92% of 4.39) while verifying 6 instead of 8 tokens per sequence per step.

```python
def expected_tokens_pos(alphas: list[float]) -> float:
    """1 + sum of survival probabilities; alphas[i] = P(accept draft i+1 | drafts 1..i accepted)."""
    total, survive = 1.0, 1.0
    for a in alphas:
        survive *= a
        total += survive
    return total

decay = [0.9 - 0.05 * i for i in range(7)]
print(expected_tokens_pos(decay), expected_tokens_pos(decay[:5]))   # 4.39, 4.06
```

### Sizing a parallel drafter for serving

Section 4.6 of Reflection's Beam report (Nov 2026; [arXiv 2611.26358](https://arxiv.org/abs/2611.26358)) details one for a 501B-total, 23.4B-active MoE target. Its DFlash 2 drafter is a 5-layer, 1.93B-parameter block-diffusion model. It reads 5 of Beam's layers, reuses Beam's frozen embedding and output head, and limits context attention to a 4,096-token window so drafting cost stays constant as contexts grow. Three lessons carry over to a 30-40B model:

- **Train on the target's own outputs, including post-training rollouts.** Replacing 42% of a generic prompt set with rollouts from Beam's final distillation stage raised accepted draft tokens by 9.9%, and by 21% on agentic traces.
- **Train with long blocks, serve with short ones.** Verifying 8 positions instead of the 16 it was trained on cut acceptance length by 5-15%, but late positions are rarely accepted and each still costs verification compute. Serving with 8 was faster in 11 of 12 workload and concurrency settings: on chat, 1.63x to 1.93x at 1 request and 1.46x to 2.00x at 128 concurrent requests. A drafter trained on large blocks can be served at smaller ones with little loss, but not the reverse. Even at one request extra slots were not free, likely because in an MoE target each extra verified token can pull in more experts' weights.
- **More drafter layers can be wasted.** Eight layers instead of five added 2.8% accepted tokens in replay but changed speedup by 0.5%, within noise, for 60% more parameters. Optimize $S$, not $\alpha$.

The released drafter, with 7 drafted tokens, yields 4.38 tokens per verification step when sampling and 1.96-3.03x greedy decode throughput at one request.

Drafters can also share the target's memory. Tencent's Hy4 (770B-A49B, 2026) ships DFly2, a 5-layer, 3.3B-parameter parallel drafter whose layers each reuse the KV cache and the top-2,048 positions chosen by the sparse-attention indexer (M09) of a matching Hy4 layer. So the drafter keeps no KV cache of its own, and each draft token attends to at most about 2K keys whatever the context length ([Hy4 README](https://github.com/Tencent-Hunyuan/Hy4)).

## Drafting without a draft model

### Prompt lookup and n-gram drafting

Much generated text copies its input: summaries quote the document, code edits repeat the file, RAG answers restate passages, agents re-emit tool outputs. **Prompt lookup decoding** (Saxena, 2023) exploits this with string matching: take the last few generated tokens, find the same n-gram earlier in the context, and propose the tokens that followed it as the draft. No model, no training, near-zero cost ($c \approx 0$). The author reports about 2.4x average speedup on summarization and context QA with Mistral-7B and greedy decoding, and much less on open-ended chat. It is built into Hugging Face transformers (`prompt_lookup_num_tokens=10` in `generate`) and is vLLM's `ngram` method.

**SuffixDecoding** (Oliaro et al., Snowflake, NeurIPS 2025) generalizes this with suffix trees over prompts *and previous outputs* across requests, and adapts the draft length to how likely acceptance is. It targets agentic workloads with repetitive requests (e.g. SWE-Bench agents, Text-to-SQL) and reports up to 5.3x faster decoding. vLLM exposes it as the `suffix` method.

```python
def ngram_draft(tokens: list[int], n: int = 3, k: int = 5) -> list[int]:
    """Propose up to k tokens by copying what followed the latest earlier match of the last n tokens."""
    if len(tokens) < n:
        return []
    key = tokens[-n:]
    for start in range(len(tokens) - n - 1, -1, -1):      # search backwards, skip the suffix itself
        if tokens[start:start + n] == key:
            return tokens[start + n:start + n + k]
    return []

print(ngram_draft([5, 1, 2, 3, 9, 8, 7, 1, 2, 3]))         # [9, 8, 7, 1, 2]
```

### Lookahead decoding

**Lookahead decoding** (Fu, Bailis, Stoica, Zhang, 2024) needs neither a drafter nor repeated text. It is based on **Jacobi iteration**: guess a window of future tokens, run the model on all of them in parallel, replace each guess by the model's prediction at that position, and repeat. Each iteration produces new n-grams as by-products. Lookahead decoding runs two branches in the same forward pass: a **lookahead branch** that advances a 2-D window of Jacobi iterations and collects n-grams into a pool, and a **verification branch** that checks pool n-grams starting with the current last token. It is exact (output equals the model's), trades extra FLOPs per step for fewer steps, and reports up to 1.8x on MT-bench and up to 4x for code completion with strong scaling across multiple GPUs. Because it burns FLOPs, it only pays when decode has lots of spare compute.

### Self-speculation by layer skipping

The drafter can be **the target itself, made cheaper**:

- **Draft & Verify** (Zhang et al., 2023) drafts by skipping some intermediate layers of the target, chosen by a search, then verifies with the full model. No training, no extra memory; up to 1.99x on LLaMA-2.
- **LayerSkip** (Elhoushi et al., Meta, 2024) trains the model with layer dropout and an early-exit loss so that early layers can already predict tokens through the shared LM head. At inference it drafts by exiting early and verifies with the remaining layers, reusing the early layers' computation and cache. It reports 1.82x-2.16x depending on task.

Self-speculation avoids a second model's memory and KV cache, which matters at high batch, but usually reaches lower acceptance than a trained EAGLE or MTP head at similar draft cost.

A 2026 variant moves the drafter into the target's weights. **Uno** (Sep 2026; [arXiv 2609.04010](https://arxiv.org/abs/2609.04010)) splits the parameters into the normal autoregressive weights and light **diffusion weights**, trained in a short distillation phase, either from scratch or on top of an existing open model. Its samplers draw several tokens in parallel, losslessly with respect to the autoregressive distribution, with no draft model. It reports up to 3x over the base model, even at the largest batch the device fits. It is one paper; re-measure before relying on it (diffusion LMs: M20).

## Speculation in production

### vLLM and SGLang

Both engines combine speculation with continuous batching and paged KV caches. A sketch of the options (check the docs of your version, since the method list changes quickly):

```bash
# vLLM: EAGLE-3 drafter for a Llama 3.1 8B target
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --speculative-config '{"method": "eagle3",
                         "model": "RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3",
                         "num_speculative_tokens": 2}'

# vLLM: model-free n-gram / prompt lookup
vllm serve <target-model> \
  --speculative-config '{"method": "ngram", "num_speculative_tokens": 4,
                         "prompt_lookup_min": 2, "prompt_lookup_max": 5}'

# vLLM: built-in MTP layer (e.g. Qwen3-Next, GLM-4.5, DeepSeek-V3)
vllm serve <target-model> --speculative-config '{"method": "mtp", "num_speculative_tokens": 1}'

# SGLang: EAGLE-3 with a draft tree (3 steps, top-4 branching, 16 tokens verified)
python3 -m sglang.launch_server --model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path jamesliu1/sglang-EAGLE3-Llama-3.1-Instruct-8B \
  --speculative-num-steps 3 --speculative-eagle-topk 4 --speculative-num-draft-tokens 16
```

vLLM's `method` values (December 2026, v0.35) include `draft_model`, `ngram`, `suffix`, `eagle3`, `mtp` and `dflash` (also for DFlash2 and DSpine checkpoints), plus model-specific drafters such as DSpark and Tencent's DFly, **adaptive verification** (`enable_adaptive_verification`, which sizes verification per request from estimated acceptance) and dynamic speculation for workloads with fluctuating load such as RL rollouts. v0.33 (Nov 2026) removed Medusa and the MLP speculator and added FLy, an opt-in lossy verification rule (`rejection_sample_method: fly`) that the docs state "is not distribution preserving". SGLang's include EAGLE-2, EAGLE-3, MTP, DFlash, DSpark, a standalone draft model and n-gram; its three tree knobs are draft depth (`num-steps`), branching (`eagle-topk`) and the total number of tokens verified per round (`num-draft-tokens`).

Practical notes:

- **Train the drafter on your model's outputs.** Acceptance depends on matching the target's distribution, including its chat template and reasoning style. After you fine-tune or RL-train the target, re-train or at least re-check the drafter.
- **Measure acceptance length**, not only acceptance rate. Engines report the mean number of tokens accepted per round; that is $\mathbb{E}[n + 1]$ above.
- **Account for memory.** The drafter's weights and KV cache, and the extra KV slots for drafts, all reduce the space for the batch (M18).
- **Exactness** is up to numerics: vLLM calls speculative sampling "theoretically lossless up to the precision limits of hardware numerics". Lossy options (relaxed verification rules) exist and must be opt-in.

### When speculation does not help

Speculation converts spare compute into fewer sequential steps. It fails when there is no spare compute, or when the guesses are bad.

**Large batches.** With $B$ sequences each verifying $k = \gamma + 1$ tokens, a step processes $Bk$ tokens. Once $Bk$ passes the ridge point, the step becomes compute-bound and its time grows with $k$. Worked example: Qwen3-32B in BF16 on two H100s (6.7 TB/s, about 1,978 TFLOP/s dense), ignoring KV reads and draft cost, with $\alpha = 0.8$, $\gamma = 4$ (3.36 expected tokens per round):

| Batch $B$ | Plain step | Step verifying 5 tokens/seq | Speedup $3.36 \times$ ratio |
|---|---|---|---|
| 1-32 | 9.8 ms | 9.8 ms (memory-bound) | 3.36x |
| 64 | 9.8 ms | 10.6 ms ($64 \times 5 = 320$ tokens, just past the ridge) | 3.10x |
| 128 | 9.8 ms | 21.2 ms | 1.55x |
| 256 | 9.8 ms | 42.4 ms | **0.77x (slower)** |

For example at $B = 128$: $2 \times 32.8 \times 10^9 \times 128 \times 5 / 1.978 \times 10^{15} = 21.2$ ms. The rejected drafts are pure wasted compute at that point. This is why engines adapt or disable speculation under load, and why its main value is **latency at low to moderate load**, not peak throughput.

**The 2026 fix: size verification by load.** Instead of a fixed $\gamma$ for everyone, verify for each request only the drafts whose survival probability is worth a verification slot at the current batch size. DSpark does this with an engine throughput profile, and vLLM's adaptive verification does it per request. At low load this verifies long blocks; at high load it shrinks to the few drafts that are very likely accepted, so speculation stops hurting throughput (worked example in "2026: parallel drafters and adaptive verification").

**Long contexts change this.** At long context, each step also reads every sequence's KV cache, and that read is the same whether you verify 1 or 5 tokens. KV reads keep the step memory-bound at larger batches. MagicDec (Sadhukhan et al., 2024) used this, plus a draft with a sparse KV cache, to get up to 2.51x for Llama-3.1-8B at batch sizes 32-256 with long sequences. EAGLE-3 also reports 1.38x throughput at batch 64 in SGLang. So "speculation only helps at batch 1" is outdated; the correct rule is "it helps while the verification step stays memory-bound".

**Other failure cases:**

- **Low acceptance**: high-temperature creative sampling, a drafter trained on different data or an older version of the target, or a drafter with a different tokenizer (separate draft models must share the target's vocabulary for the standard rule).
- **Short outputs**: speculation does not speed up prefill, so TTFT is unchanged; for 20-token answers it barely matters.
- **Expensive drafters**: a separate draft model under tensor parallelism has its own communication; if $c$ is large the formula above says the best $\gamma$ is small and the gain modest.
- **Already compute-bound deployments**: big MoE models served at high batch with expert parallelism (DeepSeek-V3's 320-GPU decode units) run near the ridge; even there, DeepSeek's baseline is $\gamma = 1$ MTP, because one extra token per pass is cheap and very likely accepted.

## How frontier labs do it

- **DeepSeek-V3 / R1 (Dec 2024 - Jan 2025)**: one MTP module ($D = 1$) trained during pretraining with loss weight 0.3 then 0.1; reused as a drafter with 85-90% acceptance of the second token and 1.8x tokens per second.
- **DeepSeek-V4 (Apr 2026) and DSpark (Jul 2026)**: V4 keeps the MTP-1 module as the serving baseline; DSpark's semi-autoregressive drafter with confidence-scheduled verification raised per-user speed by 60-85% over MTP-1 at matched throughput in production ([arXiv 2607.05147](https://arxiv.org/abs/2607.05147)).
- **Qwen3-Next (Sep 2025) and Qwen3.5 (2026)**: ship native MTP layers used for speculative decoding in vLLM and SGLang.
- **GLM-4.5 (Jul 2025) and GLM-5 (Feb 2026, Zhipu)**: an MoE layer as the MTP layer in GLM-4.5 (vLLM's GLM recipe recommends 1 speculative token for best throughput); 3 parameter-shared MTP layers in GLM-5, which also uses MTP to cut tail latency of RL rollouts ([arXiv 2602.15763](https://arxiv.org/abs/2602.15763)).
- **Nemotron 3 Super (NVIDIA, Mar 2026)**: 2 shared-weight MTP layers, mean acceptance length 3.45 at draft length 7 ([arXiv 2604.12374](https://arxiv.org/abs/2604.12374)).
- **Kimi K3 (Moonshot, Jul 2026)**: MTP layer fine-tuned into an EAGLE-3-style drafter, trained with the same MXFP4 QAT setup as the served model ([arXiv 2607.24653](https://arxiv.org/abs/2607.24653)).
- **Parallel drafters replace MTP-1 in releases (Aug-Dec 2026)**: K-EXAONE 2.0 (LG, Aug 2026) ships both an MTP head and a 5-layer DSpark drafter and reports 1.81-2.57x end to end for DSpark against 1.27-1.77x for MTP ([arXiv 2608.04505](https://arxiv.org/abs/2608.04505)). MiMo-V2.6 (Xiaomi, Sep 2026) ships a 5-layer DFlash-style drafter that predicts 7 tokens per pass ([report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/main/MiMo_V2_6_technical_report.pdf)). MiniMax's M3.1-Flash (Oct 2026) and M4 (Dec 2026, 2.74T-A66B) replace their MTP module with a DSpark drafter (5 dense layers in M4) ([arXiv 2612.11484](https://arxiv.org/abs/2612.11484)). Reflection Beam (Oct 2026) and Tencent Hy4 ship DFlash 2 and DFly2 drafters (see "Sizing a parallel drafter for serving").
- **DeepInfer (DeepSeek, Oct 2026)**: DeepSeek open-sourced the inference framework behind its production serving (offline inference only), for DeepSeek-V4.1-Flash, with DSpark and confidence-scheduled verification built in next to expert parallelism and batch-invariant inference ([repo](https://github.com/deepseek-ai/DeepInfer)).
- **Open drafters for dense and mid-size models**: Mistral Small 4 (Mar 2026, 119B-A6.5B) publishes an EAGLE drafter checkpoint alongside its weights ([model card](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603)). EAGLE-3 checkpoints are published for Llama 3.x and other popular models (`eagle3` in vLLM, `EAGLE3` in SGLang); DFlash block-diffusion drafters (`dflash` in both engines) report larger speedups than EAGLE-3. Treat the numbers as reported and re-measure on your workload.
- **Model-free drafting for agents**: n-gram and suffix decoding (Snowflake's ArcticInference) exploit the heavy repetition of agentic and coding workloads.
- **Superseded practice**: a fixed $\gamma$ for all requests; separate small draft models for models that ship MTP layers; Medusa heads (removed from vLLM in v0.33, Nov 2026); and, by late 2026, MTP-1 as a release's only drafter. Engines now size verification by load, and releases ship a parallel drafter trained on the model's own outputs.

## Common mistakes and misconceptions

- "Speculative decoding approximates the big model, so quality drops a little" → With the standard rejection rule the output distribution is exactly the target's; only speed depends on the drafter. Lossy variants (Medusa's typical acceptance, relaxed verification) exist but are a separate choice.
- "Verifying $\gamma$ tokens costs $\gamma$ target forward passes" → It costs one pass with $\gamma + 1$ tokens, which takes about the same time as a 1-token pass while decode is memory-bound.
- "Accept a draft if it is the target's most likely token" → That is the greedy rule. For sampling, accept with probability $\min(1, p/q)$ and resample rejections from $\operatorname{norm}(\max(0, p - q))$; sampling from $p$ on rejection would bias the output toward tokens the drafter already over-proposes.
- "A longer draft is always better" → Expected tokens saturate at $1 / (1 - \alpha)$ while draft cost grows linearly in $\gamma$; with $\alpha = 0.6$ and $c = 0.05$ the best $\gamma$ is 4. Even with a parallel drafter, late slots still cost verification compute: Beam serves 8 positions, not the 16 it trained on, and is faster.
- "Acceptance rate is a property of the drafter" → $\alpha = 1 - \mathrm{TV}(p, q)$ depends on the context, the task and the temperature; code and copying get far higher acceptance than open-ended writing.
- "Speculation always increases throughput" → At large batch the verification step becomes compute-bound and rejected tokens waste compute; speculation can make a busy server slower unless the context is long enough to keep it memory-bound or the engine shrinks the verification length with load.
- "Any small model can be a draft model" → It must share the tokenizer, and its acceptance falls if it was not trained on outputs like the target's (chat template, reasoning style).
- "MTP is only for speculative decoding" → DeepSeek-V3 uses MTP mainly as a denser training signal; drafting is a free bonus.

## Lab

**L06 · Speculative Decoding** (`labs/l06_speculative_decoding/`). With bigram-table "models" for speed, you implement the residual distribution, the rejection-sampling rule, one speculative step (draft $\gamma$ tokens, one target call, accept/correct/bonus) and the full generation loop with statistics. The tests prove that greedy speculative output equals the target's greedy output, that the empirical output distribution matches the target's, and that measured acceptance and tokens per call match $\alpha = \sum_x \min(p, q)$ and $(1 - \alpha^{\gamma+1}) / (1 - \alpha)$.

```bash
uv run pytest tests/labs/test_l06_speculative_decoding.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l06_speculative_decoding.py   # your attempt
```

Stretch: find the best $\gamma$ for a draft costing 10% of a target call, swap the drafter for n-gram prompt lookup, and use the L05 `TinyDecoder` as the target with KV-cache rollback.

## Read more

- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) — Leviathan et al.; the acceptance rule, the proof, and the $\alpha$, $\gamma$, $c$ speedup analysis.
- [DFlash](https://arxiv.org/abs/2602.06036), [DSpine](https://arxiv.org/abs/2609.36173) — the parallel block-diffusion drafter (ICML 2026) and the Sep 2026 fix for its suffix decay.
- [DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147) — DeepSeek's 2026 production drafter and load-aware verification length.
- [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774) — parallel heads, tree attention, typical acceptance.
- [EAGLE](https://arxiv.org/abs/2401.15077), [EAGLE-2](https://arxiv.org/abs/2406.16858), [EAGLE-3](https://arxiv.org/abs/2503.01840) — the feature-level drafter lineage; read EAGLE-3 for training-time test.
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — Section 2.2 for the MTP modules and Section 5.4.3 for acceptance and speedup.
- [Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](https://arxiv.org/abs/2402.02057) — Jacobi-iteration drafting without a draft model.
- [Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding), [SuffixDecoding](https://arxiv.org/abs/2411.04975) — the simplest drafter (one page of code) and its suffix-tree generalization for agentic workloads.
- [Beam Model Technical Report](https://arxiv.org/abs/2611.26358) — Section 4.6: data, training and serving-size ablations for a production parallel drafter (Nov 2026).
- [LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding](https://arxiv.org/abs/2404.16710) — training a model to draft for itself.
- [MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding](https://arxiv.org/abs/2408.11049) — why speculation can help at large batch when contexts are long.
- [vLLM speculative decoding docs](https://docs.vllm.ai/en/latest/features/speculative_decoding/) — current methods, configs and caveats.

## Key terms

- **Speculative decoding** — a drafter proposes several tokens and the target verifies them in one forward pass, keeping the target's output distribution.
- **Drafter / target** — the cheap proposer and the model whose outputs we want.
- **Draft length $\gamma$** — number of tokens drafted per round.
- **Acceptance rate $\alpha$** — $\sum_x \min(p(x), q(x)) = 1 - \mathrm{TV}(p, q)$, the probability that a draft token is accepted.
- **Residual distribution** — $\operatorname{norm}(\max(0, p - q))$, sampled from after a rejection.
- **Bonus token** — the extra token sampled from the target's last distribution when all drafts are accepted.
- **Lossless** — the output distribution equals the target's (up to floating-point numerics).
- **Tree attention** — verifying many candidate continuations in one pass with a mask that lets each token see only its own branch.
- **Medusa heads** — extra feed-forward heads on the last hidden state, each predicting a token further ahead.
- **EAGLE** — a one-layer drafter that runs on the target's features; EAGLE-2 adds dynamic trees, EAGLE-3 multi-layer features and training-time test.
- **MTP (multi-token prediction)** — extra modules trained during pretraining to predict tokens beyond the next; reusable as drafters.
- **Parallel drafter** — a drafter that proposes a whole block of tokens in one pass (DFlash, DSpark); cheap per round, but acceptance decays along the block.
- **Suffix decay** — the drop in acceptance at later positions of a block drafted in parallel, because those positions do not see the earlier drafts.
- **Adaptive verification** — choosing per request how many drafts to verify from their estimated survival probability and the current load.
- **Prompt lookup / n-gram drafting** — drafting by copying what followed a matching n-gram earlier in the context.
- **Lookahead decoding** — drafting from n-grams produced by parallel Jacobi iterations of the model itself.
- **Self-speculation** — drafting with a cheaper version of the target, e.g. by skipping or exiting layers early.
- **KV-cache rollback** — discarding cache entries for rejected draft positions after each round.
