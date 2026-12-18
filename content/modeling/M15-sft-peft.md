# M15 · Supervised Fine-Tuning and PEFT

> A pretrained 32B model only continues text; supervised fine-tuning (SFT) is the first post-training step that turns it into an assistant, and the choices you make here (template, loss mask, packing, full vs LoRA, distillation teacher, merge) decide whether every later stage (DPO, RL) starts from a good model or a broken one.

## Learning goals

- You can explain what SFT changes in a base model and what role it plays in a 2026 post-training pipeline.
- You can render a conversation with a real chat template (ChatML, Llama 3, harmony) and say which tokens the model must learn to generate, including tool calls and thinking blocks.
- You can build SFT labels with `-100` on non-assistant tokens, pack examples with a document mask and restarting position ids, and pick a loss-aggregation rule on purpose.
- You can choose SFT hyperparameters for a 30-40B model and read training curves for signs of overfitting.
- You can derive LoRA ($W = W_0 + \frac{\alpha}{r} BA$), compute its trainable parameters and memory for Qwen3-32B, and explain what QLoRA and DoRA add.
- You can compare logit, sequence-level and on-policy distillation, write the on-policy distillation loss, and design a reasoning-trace SFT set.
- You can explain weight averaging, task arithmetic, TIES and DARE, and why 2026 labs combine specialists by multi-teacher on-policy distillation instead.

## Watch first

- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 15: Alignment - SFT/RLHF](https://www.youtube.com/watch?v=Dfu7vC9jo4w) — Tatsunori Hashimoto, Stanford Online, ~75 min. Watch the first half: what SFT data looks like and how little you need.
- [LoRA: Low-Rank Adaptation of Large Language Models - Explained visually + PyTorch code from scratch](https://www.youtube.com/watch?v=PXWYUTMt-AU) — Umar Jamil, ~27 min. The $BA$ factorization and a from-scratch implementation that matches lab L08.
- [QLoRA: Efficient Finetuning of Quantized LLMs | Tim Dettmers](https://www.youtube.com/watch?v=fQirE9N5q_Y) — Tim Dettmers, AMLD Intelligence Summit, ~31 min. The first author explains NF4, double quantization and paged optimizers.
- [Knowledge Distillation: How LLMs train each other](https://www.youtube.com/watch?v=jrJKRYAdh7I) — Julia Turc, ~16 min. Soft targets, temperature, logits vs generated text.

## From base model to chat model

### What instruction tuning changes

A base model continues web text: ask "What is the capital of France?" and it may write another quiz question. **Instruction tuning** (FLAN, Wei et al. 2021) and **SFT on demonstrations** (InstructGPT, Ouyang et al. 2022) fine-tune the same next-token objective on a different distribution: (prompt, ideal response) pairs. The model learns three things:

1. **A format.** Turns, roles and where a reply ends.
2. **A persona and style.** Answer directly, use Markdown, refuse some requests, reason in a `<think>` block.
3. **Skills it did not reliably show before.** Tool calls, long chain-of-thought, multi-turn instruction following.

The first two are cheap. LIMA (Zhou et al. 2023) fine-tuned a 65B LLaMA on only 1,000 chosen examples and got a competitive chat model: the **superficial alignment hypothesis** says almost all knowledge comes from pretraining, and SFT mostly selects a format and style the model can already produce. The third is not cheap: Tülu 3 SFT uses 939,344 prompts, DeepSeek-V3 1.5M instances, DeepSeek-R1 about 800k samples, to teach skills (math, code, reasoning, tool use).

### How much data SFT needs

A useful rule: **format needs thousands of examples, skills need hundreds of thousands, and the quality ceiling is the teacher that wrote the data.** Most SFT targets are model-generated (Llama 3 calls the stage SFT "even though many of the training targets are model-generated"), so SFT and distillation (below) are the same operation seen from two sides. Data construction is the topic of D10; here we cover training on that data.

### SFT in a 2026 pipeline

In the 2026 open reports SFT is a short first step, not the main source of capability. It does two jobs: (1) install the **format** (chat template, tool-call schema, thinking tags), and (2) give each domain **specialist** a cold start for RL. The capability gains come later, from RL (M17) and on-policy distillation (below). Examples:

- **Nemotron 3 Super** (NVIDIA, March 2026): about 7M SFT samples, taken from a 40M-sample post-training corpus, then RL over 21 environment configurations.
- **Kimi K3** (July 2026): cold-start SFT trajectories come from earlier domain-specialized Kimi models, so each specialist starts RL already in format.
- **Kimi K2.5** (January 2026): "zero-vision SFT" with text-only data still switched on visual agent skills, which shows that SFT mostly teaches *how* to act, not new perception.

For a 30-40B model, plan SFT as a small slice of post-training: spend it on format coverage and clean specialist cold starts.

## Chat templates and special tokens

### Anatomy of a template

A **chat template** is a deterministic function from a list of messages `[{role, content}, ...]` to a token sequence. It has three parts:

- **Role headers** that mark who speaks: system, user, assistant, tool.
- **Turn delimiters**: a special token that ends each message (`<|im_end|>`, `<|eot_id|>`, `<|end|>`). The assistant's delimiter doubles as the stop token at inference.
- **A generation prompt**: the header that opens an assistant turn (`<|im_start|>assistant\n`), appended at inference so the model writes the reply and not the header.

Special tokens are single vocabulary entries that ordinary text cannot produce. If `<|im_end|>` were plain text, a user could type it and fake the end of a turn (prompt injection).

### Real templates: ChatML, Llama 3, harmony

**ChatML** (used by Qwen, and the format in lab L09):

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is 2 + 2?<|im_end|>
<|im_start|>assistant
<think>

</think>

2 + 2 = 4.<|im_end|>
```

Qwen3 (April 2025) adds a reasoning block. The user (or system) message can carry `/think` or `/no_think`; in non-thinking mode the template keeps an empty `<think> </think>` block, and the model follows the last flag it saw in a multi-turn chat. In Hugging Face this is `enable_thinking=False`. This "hybrid thinking" was soon dropped: Qwen3-2507 (July 2025) split it into separate Instruct and Thinking models, and 2026 models use one model with **effort levels** set by the server (DeepSeek-V4: non-think / high / max; Qwen3.8-27B, August 2026: `reasoning_effort` low / medium / xhigh). SFT data must contain every mode the server will request.

**Llama 3**:

```text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>

What is 2 + 2?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

2 + 2 = 4.<|eot_id|>
```

**harmony** (OpenAI gpt-oss, 2025) adds **channels** so one assistant turn can contain hidden reasoning (`analysis`), tool calls (`commentary`) and the user-facing answer (`final`):

```text
<|start|>user<|message|>What is 2 + 2?<|end|>
<|start|>assistant<|channel|>analysis<|message|>Simple arithmetic.<|end|>
<|start|>assistant<|channel|>final<|message|>2 + 2 = 4.<|return|>
```

`<|return|>` and `<|call|>` are two different stop tokens: the first means "answer complete", the second "I am calling a tool, run it and come back".

**2026 additions.** DeepSeek-V4 writes tool calls in an XML-style schema marked by a special `|DSML|` token, because XML "effectively mitigates escaping failures". V4 also adds **Quick Instruction** tokens (`<|title|>`, `<|query|>`, `<|action|>`, ...): appended to a conversation, each asks the same model for an auxiliary output (a chat title, a search query, a "search or not" decision) on the existing KV cache, with no second model and no second prefill. Gemma 4 (April 2026) turns thinking on with a `<|think|>` token in the system turn. The general lesson: **a template is an interface contract between training data, the inference server and tool-calling code.** Change it after SFT and the model breaks.

### Template bugs that silently ruin a model

- **Train/inference mismatch.** You train with `"\n\n"` after the header and serve with `"\n"`. The first generated token is now out of distribution and quality drops for no visible reason. Always build training data with the same `apply_chat_template` code the server uses, and test that `encode(render(messages))` equals the token ids you train on (lab L09 tests exactly this).
- **Double BOS.** The template adds `<|begin_of_text|>` and the tokenizer adds it again.
- **Missing stop token in the labels.** If `<|im_end|>` is masked, the model never learns to stop and runs until `max_tokens`.
- **New special tokens with random embeddings.** Initialize new rows to the mean of existing rows and make them trainable; with LoRA the embedding and output layers are frozen unless you add them (PEFT `modules_to_save`).
- **Thinking history handled differently at training and at serving.** Labs differ on purpose. Qwen3 and Qwen3.5 drop earlier turns' `<think>` content. DeepSeek-V4 keeps all reasoning in tool-calling sessions, even across user turns, but drops it in plain chat. Qwen3.8 keeps it by default (`preserve_thinking`). MiniMax traced agent failures to APIs that silently dropped prior reasoning. SFT data, RL rollouts and the server must use the same rule.

## Loss masking and packing

### The masked SFT loss

SFT uses the pretraining cross-entropy, but only on tokens the assistant should produce. Let a rendered conversation be tokens $x_1, \dots, x_T$ and let $m_t \in \{0, 1\}$ be 1 when token $x_t$ belongs to an assistant reply (content plus its end-of-turn token). The loss for one sequence is

$$\mathcal{L}(\theta) = -\frac{1}{\sum_t m_t} \sum_{t=2}^{T} m_t \log p_\theta(x_t \mid x_{<t}).$$

Here $p_\theta(x_t \mid x_{<t})$ is the model's probability of the true next token given all previous tokens. The prompt still conditions the prediction; the model is just not trained to *generate* it.

Why mask the prompt?

1. **You do not want the model to write user turns.** An unmasked model may continue past its reply with "User: ...".
2. **Prompts are repetitive.** A long system prompt repeated in 100k examples would dominate the gradient.
3. **Prompts are noisy.** Real user prompts have typos and jailbreaks; responses are curated.

Some papers found small gains from also training on very short instructions, but every 2024-2026 recipe we checked masks prompts: Llama 3 trains "on the target tokens (while masking loss on prompt tokens)", SmolLM3 masks user turns and tool-call results, and TRL exposes `assistant_only_loss=True` and `completion_only_loss`.

Masking is implemented with **labels**: a copy of `input_ids` where every non-trained position is set to `-100`, the default `ignore_index` of `torch.nn.functional.cross_entropy`.

### Code: building labels

```python
import torch
import torch.nn.functional as F

def tokenize_with_labels(messages, tok):
    """Return input_ids and labels; labels are -100 except on assistant content + end token."""
    ids, labels = [], []
    for m in messages:
        header = tok.encode(f"<|im_start|>{m['role']}\n")
        body = tok.encode(m["content"] + "<|im_end|>")  # <|im_end|> is one special id
        nl = tok.encode("\n")
        ids += header + body + nl
        labels += [-100] * len(header)
        labels += body if m["role"] == "assistant" else [-100] * len(body)
        labels += [-100] * len(nl)
    return torch.tensor(ids), torch.tensor(labels)

def sft_loss(logits, labels):
    # position t predicts token t+1: shift by one
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,  # mean over trained tokens only
    )
```

Tokenize **segment by segment** so you know which ids belong to which role, then assert the concatenation equals tokenizing the full rendered string (BPE merges across a boundary can break this). Keep the label of the end-of-turn token: it is the model's only way to stop.

### Packing with document masks

SFT examples vary from 20 to 30k tokens; padding each to the longest wastes most compute. **Packing** concatenates several examples into one fixed-length row. Naive packing (EOS between examples, plain causal mask) lets example B attend to example A, so the model learns to use an unrelated conversation as context.

Correct packing needs three things (Krell et al. 2021 called this packing "without cross-contamination"):

1. **A block-causal (document) mask**: token $i$ may attend to token $j$ only if $j \le i$ and both are in the same document.
2. **Position ids that restart at 0** for each document. With learned or sinusoidal absolute positions this is required for correctness. With RoPE (M08) the score depends only on the offset $i - j$, so inside a correctly masked document a constant shift changes nothing in exact arithmetic. Restart anyway: Hugging Face's padding-free FlashAttention path finds document starts where `position_ids` restart, and BF16 rounding of large angles breaks bit-exact equality with the unpacked run.
3. **No loss across the boundary**: the first token of document B must not be predicted from the last token of document A, so its label is `-100`.

```mermaid
flowchart LR
  A["doc A: 5 tokens, pos 0..4"] --> R["packed row of 4096 tokens"]
  B["doc B: 3 tokens, pos 0..2"] --> R
  C["doc C: ..., pos 0.."] --> R
  R --> M["block-diagonal causal mask"]
  R --> P["position_ids restart per doc"]
```

In practice you never build the dense $(T \times T)$ mask. FlashAttention's variable-length kernels take `cu_seqlens`, the cumulative document lengths in the flattened batch (e.g. `[0, 5, 8, 4096]`), and skip cross-document blocks; PyTorch FlexAttention can express the same mask. TRL's `packing=True` defaults to best-fit-decreasing (`"bfd"`). The key test (lab L09): **a packed row must give the same logits and loss as each document alone.**

### Loss aggregation across a packed batch

Once examples share a row, "the mean loss" is ambiguous:

- **Token mean over the batch**: every trained token has equal weight, so long answers get more total weight.
- **Sequence mean, then mean over sequences**: a 10-token answer counts as much as a 2,000-token one. With packing you must compute per-document means explicitly.
- **Sum** (no division): Tülu 3's choice, because averaging across padding, accumulation steps and ranks weights samples inconsistently; the learning rate must be re-tuned for it.

The bug to avoid: averaging *each micro-batch* and then averaging micro-batches is not the token mean, because micro-batches hold different numbers of trained tokens (Hugging Face Transformers fixed this in late 2024). Compute the denominator over the **global** batch.

### Worked example: padding waste and SFT compute

**Padding.** Suppose an SFT set has a mean length of 600 tokens and you pad every example to a 4,096-token context. Useful tokens per row: $600 / 4096 = 14.6\%$. Packing to 4,096 tokens with best-fit decreasing usually fills more than 95% of each row, a roughly 6× speed-up for the same data.

**Compute.** SFT a 32.8B dense model (Qwen3-32B size) on 2B tokens for 2 epochs: $D = 4 \times 10^9$ tokens. Training costs about $6ND$ FLOPs (M07):

$$6 \times 32.8 \times 10^9 \times 4 \times 10^9 = 7.9 \times 10^{20} \text{ FLOPs}.$$

An H100 does about $989 \times 10^{12}$ dense BF16 FLOP/s; at 40% MFU that is $3.96 \times 10^{14}$ FLOP/s, so the run needs $7.9 \times 10^{20} / 3.96 \times 10^{14} \approx 2.0 \times 10^{6}$ GPU-seconds $\approx 550$ H100-hours: about 3 days on 8 GPUs, or 9 hours on 64. Compare with pretraining the same model on 36T tokens ($\approx 7 \times 10^{24}$ FLOPs): SFT is about $10^{-4}$ of the pretraining compute. SFT is cheap in FLOPs; it is expensive in data quality and in evaluation.

## SFT hyperparameters and overfitting

### Typical settings

Published full fine-tuning recipes for 7B-70B models are surprisingly consistent:

| Setting | Typical value | Examples |
|---|---|---|
| Optimizer | AdamW, weight decay 0-0.1 | most recipes |
| Peak learning rate | $10^{-6}$ to $2 \times 10^{-5}$, lower for bigger models | Tülu 3: $5 \times 10^{-6}$ (8B), $2 \times 10^{-6}$ (70B); Llama 3: $10^{-5}$ for the largest models over 8.5K-9K steps |
| Schedule | linear or cosine decay, warmup ~3% | Tülu 3: linear, warmup ratio 0.03 |
| Epochs | 2-4 | Tülu 3: 2; OLMo 3: 2 "to avoid overfitting"; SmolLM3: 4 |
| Batch | ~128 sequences (~0.5-1M tokens) | Tülu 3: effective batch 128, max length 4,096 |
| Max length | 4k-32k; long enough for your longest reasoning traces | OLMo 3 Think SFT: 32,768 tokens, 4M-token batches (32B) |

Why is the SFT learning rate 10-100× lower than the pretraining peak (often $3 \times 10^{-4}$ for a 7B model, M12)? The model is already near a good solution; a pretraining-sized step on a small SFT set causes **catastrophic forgetting** (M14) of knowledge and long context. The Tülu 3 numbers assume a *sum* loss; the right value depends on loss aggregation and batch size, so always sweep 3-5 values.

### Signs of overfitting and under-training

Validation loss is a weak signal in SFT. InstructGPT (2022) reports that its SFT models "overfit on validation loss after 1 epoch", yet 16 epochs "helps both the RM score and human preference ratings". The reason: validation loss scores *one particular* reference answer; a model that commits to its own style can predict another writer's wording worse while answering better. So monitor **generation-based** evals, not just loss.

Signs of overfitting:

- Training loss keeps falling while validation loss rises (memorization). There is no universal loss threshold; watch the gap between the two curves.
- Verbatim training answers for nearby prompts, or the same opening phrase for everything.
- Repetition loops and over-long answers on unfamiliar prompts.
- Held-out capabilities regress: MMLU, long-context retrieval, other languages.

Signs of under-training: the model does not stop at the end-of-turn token, it ignores the system prompt, or it does not switch between thinking and non-thinking modes reliably.

## Full fine-tuning vs PEFT

### Memory: why full fine-tuning is expensive

Full fine-tuning updates every weight. With mixed-precision AdamW (M13), each parameter costs about 16 bytes: 2 (BF16 weight) + 4 (FP32 master copy) + 4 + 4 (Adam moments) + 2 (BF16 gradient). For a 32.8B model that is $32.8 \times 10^9 \times 16 = 525$ GB before activations: at least 7 H100-80GB GPUs with ZeRO-3/FSDP just for states.

**Parameter-efficient fine-tuning (PEFT)** freezes the base and trains a few new parameters: the base needs only its BF16 weights, and each fine-tune is a small adapter file. LoRA beat earlier PEFT methods (adapters, prefix and prompt tuning) because it merges into the weights with zero inference overhead.

### LoRA math

**Intuition.** Fine-tuning changes a weight matrix $W_0 \in \mathbb{R}^{d_{out} \times d_{in}}$ by $\Delta W$. Hu et al. (2021) hypothesized that $\Delta W$ has low **intrinsic rank**: the update needed to adapt a pretrained model lives in a few directions. So parameterize it as a product of two thin matrices:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x, \qquad A \in \mathbb{R}^{r \times d_{in}},\; B \in \mathbb{R}^{d_{out} \times r},\; r \ll \min(d_{in}, d_{out}).$$

- $r$ is the **rank**. $BA$ has rank at most $r$.
- $\alpha$ is a scaling constant; the update is multiplied by $\alpha / r$.
- $W_0$ is frozen; only $A$ and $B$ are trained.

**Parameter count.** A full $\Delta W$ has $d_{out} d_{in}$ entries; LoRA has $r(d_{in} + d_{out})$. For a square $5120 \times 5120$ projection with $r = 16$: $16 \times 10240 = 163{,}840$ vs $26{,}214{,}400$, a 160× reduction.

**Initialization.** $A$ is random (Kaiming-uniform in the reference implementation), $B = 0$. Then $BA = 0$ at step 0 and the LoRA model is *exactly* the base model. This matters: you start fine-tuning from the pretrained function, not from a randomly perturbed one. Gradients still flow: $\partial \mathcal{L} / \partial B = \frac{\alpha}{r} (\partial \mathcal{L}/\partial h)\, (Ax)^\top$ is nonzero because $A$ is random, so $B$ moves first and then $A$ follows.

**Why $\alpha / r$?** With Adam, each entry of $B$ moves by roughly the learning rate per step regardless of $r$, so $BAx$ grows with $r$. Dividing by $r$ keeps the update size, and so the best learning rate, roughly independent of rank. "LoRA Without Regret" (Schulman et al., Thinking Machines, 2025) confirms near-identical early learning curves across ranks. rsLoRA uses $\alpha / \sqrt{r}$ so that high ranks still learn faster.

**Merging.** After training, compute $W = W_0 + \frac{\alpha}{r} BA$ once: inference cost equals the base model. Or serve many adapters on one base (one 65 GB base plus 100 adapters of ~270 MB each).

**FLOPs.** The forward pass and the input-gradient backward pass through frozen $W_0$ still run; LoRA skips only the weight-gradient matmul, about $2N$ of the $6N$ FLOPs per token, so it costs slightly more than $2/3$ of full fine-tuning. The big win is memory, not FLOPs.

### Code: a LoRA linear layer

```python
import math
import torch
from torch import nn

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.0):
        super().__init__()
        self.base = base.requires_grad_(False)               # W0 frozen
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))  # B = 0: start at the base model
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + self.scaling * (self.drop(x) @ self.lora_A.T @ self.lora_B.T)

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        out = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        out.weight.copy_(self.base.weight + self.scaling * self.lora_B @ self.lora_A)
        if self.base.bias is not None:
            out.bias.copy_(self.base.bias)
        return out
```

Note the order `x @ A.T @ B.T`: it costs $O(r(d_{in} + d_{out}))$ per token, never materializing the $d_{out} \times d_{in}$ matrix $BA$.

### QLoRA

QLoRA (Dettmers et al. 2023) stores the frozen base in 4 bits and trains BF16 LoRA adapters on top; gradients flow *through* the dequantized weights into the adapters. It made it possible to fine-tune a 65B model on a single 48 GB GPU. Three ideas:

1. **NF4 (4-bit NormalFloat).** Pretrained weights are roughly normal, so NF4 places its 16 levels at quantiles of a standard normal and each level is used about equally often. Weights are quantized in blocks of 64 with one absmax scale per block.
2. **Double quantization.** One FP32 scale per 64 weights costs $32/64 = 0.5$ bits per weight. Quantizing those scales to 8 bits (with one FP32 scale per 256 of them) cuts it to $8/64 + 32/(64 \cdot 256) = 0.127$ bits per weight.
3. **Paged optimizers.** Optimizer states live in unified memory that pages to CPU RAM when a long sequence causes a memory spike, instead of crashing.

Each forward pass dequantizes the 4-bit blocks to BF16 on the fly, so QLoRA is slower per step than LoRA. The adapter was trained against the *quantized* weights, so merging it into the original BF16 weights gives a slightly different model: evaluate after merging.

### DoRA and other variants

**DoRA** (Liu et al. 2024) decomposes each weight into a magnitude vector and a direction: $W = m \odot \frac{V}{\lVert V \rVert_c}$, where $\lVert V \rVert_c$ is the norm of each column and $m$ has one trainable entry per column. It applies LoRA to the direction only, $V = W_0 + BA$, and trains $m$ directly. The motivation: in full fine-tuning magnitude and direction change fairly independently, while plain LoRA couples them. DoRA usually closes part of the gap to full fine-tuning at low rank, costs extra compute for the column norms, and still merges into a plain matrix. **LoRA+** (Hayou et al. 2024) instead gives $B$ a higher learning rate than $A$.

### Choosing rank, alpha, targets and learning rate

What the 2024-2025 evidence says:

- **Target all linear layers, especially the MLP.** The original paper used $W_q$ and $W_v$ only. "LoRA Without Regret" finds attention-only LoRA "significantly underperforms" MLP-only LoRA, even at matched parameter counts. Default: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (plus MoE expert layers).
- **Learning rate about 10× full fine-tuning.** The same study finds the optimal LoRA learning rate is "consistently 10x" the full fine-tuning one; typical values are $10^{-4}$ to $2 \times 10^{-4}$.
- **Rank by data size.** LoRA matches full fine-tuning on small and medium SFT sets and falls behind when the data carries more information than the adapter can store. Rank 16-64 is typical for SFT; for RL, which gives few bits per episode, ranks "as low as 1" match full fine-tuning.
- **Smaller batches.** LoRA is "less tolerant of large batch sizes" than full fine-tuning.
- **$\alpha$.** Set it once (16, 32 or $2r$) and tune the learning rate instead.
- **LoRA learns less and forgets less** (Biderman et al. 2024): on large code and math sets it trails full fine-tuning on the target domain but keeps more of the base model's other abilities.

For the main SFT of a 30-40B model, labs use full fine-tuning. LoRA is the tool for domain adapters, per-customer variants, fast ablations of an SFT mix, and RL on limited hardware.

### Worked example: LoRA and QLoRA on a 32B model

Take Qwen3-32B: $L = 64$ layers, $d = 5120$, query projection output $64 \times 128 = 8192$, key and value outputs $8 \times 128 = 1024$ (GQA), MLP inner size $d_{ff} = 25600$, 32.8B parameters total, 31.2B outside the embedding and output layers (M07).

LoRA on all seven projections, $r = 16$. Per layer, $\sum (d_{in} + d_{out})$:

| Projection | $d_{in} + d_{out}$ |
|---|---|
| q | $5120 + 8192 = 13312$ |
| k, v | $2 \times (5120 + 1024) = 12288$ |
| o | $8192 + 5120 = 13312$ |
| gate, up, down | $3 \times (5120 + 25600) = 92160$ |
| **total** | **131,072** |

Trainable parameters $= 131{,}072 \times 16 \times 64 = 134{,}217{,}728 \approx 134$M, about 0.41% of 32.8B. (LoRA on $q, v$ only would be 19.9M.)

Memory (weights and optimizer, no activations):

- **Full fine-tuning**: $32.8 \times 10^9 \times 16$ B $= 525$ GB.
- **LoRA, BF16 base**: base $32.8 \times 10^9 \times 2 = 65.6$ GB; adapters with FP32 master + Adam $134 \times 10^6 \times 16 = 2.1$ GB. Total ≈ 68 GB: one 80 GB GPU only with short sequences, two comfortably.
- **QLoRA**: linear layers at $4 + 0.127 = 4.127$ bits: $31.2 \times 10^9 \times 4.127 / 8 = 16.1$ GB; embedding and output head kept in BF16: $2 \times 151{,}936 \times 5120 \times 2 = 3.1$ GB; adapters 2.1 GB. Total ≈ 21 GB plus activations: one 48 GB GPU is enough.

## Distillation

### Logit (token-level) distillation

**Knowledge distillation** (Hinton et al. 2015) trains a student to match a teacher's full output distribution instead of one-hot labels. A one-hot label for "The capital of France is ___" says only "Paris"; the teacher's distribution also says that "the" and "located" are plausible and "banana" is not. These **soft targets** carry many bits per token, so a student learns faster per example.

With teacher logits $z^T$, student logits $z^S$ and temperature $\tau$, define $p^T = \mathrm{softmax}(z^T/\tau)$ and $p^S = \mathrm{softmax}(z^S/\tau)$. The token-level loss is the forward KL

$$\mathcal{L}_{KD} = \tau^2 \, \mathrm{KL}\left(p^T \,\Vert\, p^S\right) = \tau^2 \sum_v p^T_v \log \frac{p^T_v}{p^S_v}.$$

Since $p^T$ is fixed, this equals cross-entropy against $p^T$ up to a constant. The factor $\tau^2$ keeps gradient size comparable across temperatures (the softened gradient scales as $1/\tau^2$). It is often mixed with the data loss: $\mathcal{L} = \lambda \mathcal{L}_{KD} + (1-\lambda) \mathcal{L}_{CE}$. Logit distillation needs the **same vocabulary** for teacher and student.

Where it is used: Gemma 2 and Gemma 3 pretrain with it (Gemma 3 samples 256 teacher logits per token), and Llama 4 Maverick was "codistilled" from Llama 4 Behemoth. These are pretraining uses (M12). In post-training the per-token KL returns in on-policy distillation (below).

### Sequence-level distillation

**Sequence-level distillation** (Kim and Rush 2016) has the teacher *generate* full outputs, then trains the student with ordinary SFT on that text. You lose the soft targets but gain three things: it works across tokenizers and architectures, it works through a text-only API, and the teacher's samples can be filtered (keep only verified answers: **rejection sampling**). Nearly every "SFT on synthetic data" pipeline is this. DeepSeek-R1's distilled Qwen2.5 and Llama 3 models were trained purely this way on about 800k R1-curated samples, with no RL.

The weakness is **exposure bias**: the student trains only on teacher prefixes, but at inference it conditions on its own, possibly wrong, earlier tokens; it never learns how to recover from its own mistakes.

### On-policy distillation

**Intuition.** On-policy distillation (OPD) fixes exposure bias: the *student* samples a response, the teacher scores every token, and the student is pulled toward the teacher on the prefixes it actually reaches, mistakes included. It joins RL's strength (on-policy states) with SFT's (a dense signal on every token). GKD (Agarwal et al. 2023) and MiniLLM (Gu et al. 2023) introduced it for LLMs.

**The loss.** Let $\pi_\theta$ be the student, $\pi_T$ the teacher and $y \sim \pi_\theta(\cdot \mid x)$ a student sample. OPD minimizes the **reverse KL** at every position $t$:

$$\mathcal{L}_{OPD}(\theta) = \mathbb{E}_{y \sim \pi_\theta}\Big[\sum_t \mathrm{KL}\big(\pi_\theta(\cdot \mid x, y_{<t}) \,\Vert\, \pi_T(\cdot \mid x, y_{<t})\big)\Big], \quad \mathrm{KL}(\pi_\theta \Vert \pi_T) = \sum_v \pi_\theta(v)\log\frac{\pi_\theta(v)}{\pi_T(v)}.$$

Reverse KL is **mode-seeking**: the student puts its mass where the teacher is confident instead of spreading thin probability over everything the teacher finds possible (MiniLLM's argument). Two ways to compute it:

- **One-sample estimate as RL.** Use only the sampled token and set the per-token **advantage** to the negative log-ratio, $A_t = -\big(\log \pi_\theta(y_t \mid \cdot) - \log \pi_T(y_t \mid \cdot)\big)$, with discount 0 (each token is judged alone). Then run an ordinary policy-gradient step (M17). Tokens the teacher likes more than the student get $A_t > 0$ and are pushed up. Thinking Machines (Oct 2025), Kimi K3 and GLM-5 use this form; K3 clips $A_t$ to $[-R_{\max}, R_{\max}]$.
- **Full vocabulary.** Sum the KL over all $V$ entries at each position. DeepSeek-V4 does this because the one-token estimate is high-variance; it costs the teacher's full logits at every student position.

```python
import torch
import torch.nn.functional as F

def opd_loss(student_logits, teacher_logits, sampled, mask, full_vocab=True):
    """student/teacher logits (B, T, V) on the student's own sample; sampled, mask (B, T)."""
    logp_s = F.log_softmax(student_logits.float(), -1)
    logp_t = F.log_softmax(teacher_logits.float(), -1).detach()
    if full_vocab:  # exact reverse KL per position (DeepSeek-V4)
        kl = (logp_s.exp() * (logp_s - logp_t)).sum(-1)
        return (kl * mask).sum() / mask.sum()
    lp_s = logp_s.gather(-1, sampled[..., None]).squeeze(-1)
    lp_t = logp_t.gather(-1, sampled[..., None]).squeeze(-1)
    adv = -(lp_s - lp_t).detach()                     # per-token advantage, discount 0
    return -(adv * lp_s * mask).sum() / mask.sum()     # policy-gradient surrogate
```

Averaged over the student's samples, the gradient of the second branch equals the gradient of the first: the one-sample form is an unbiased but noisier estimate of the same thing.

### Worked example: OPD vs RL for Qwen3-8B

**Per token.** The student samples a token with $\log \pi_\theta = -0.2$ (probability 0.82); the teacher gives it $\log \pi_T = -1.6$ (0.20). Advantage $A_t = -(-0.2 + 1.6) = -1.4$: push it down. At another position the student's token has $\log \pi_\theta = -2.3$ and the teacher's $-0.4$: $A_t = +1.9$, push it up. Every token gets a signal, unlike RL's one reward per answer.

**Per run.** The Qwen3 report (Table 21) starts Qwen3-8B from an off-policy-distilled checkpoint at 55.0% on AIME'24 and compares two continuations:

| Continuation | AIME'24 | GPU-hours | Points per 1,000 GPU-h |
|---|---|---|---|
| + RL | 67.6% | 17,920 | $12.6 / 17.92 = 0.70$ |
| + on-policy distillation | 74.4% | 1,800 | $19.4 / 1.8 = 10.8$ |

OPD scores higher at about 1/10 of the GPU-hours, roughly 15× more gain per GPU-hour, but it needs a teacher better than the student. Thinking Machines also report 9-30× less compute than continued SFT for the same score, and an **anti-forgetting** use: mid-training Qwen3-8B on internal documents dropped IFEval from 85% to 45%; mixing in 30% chat data gave 79%, and a short OPD phase on chat prompts brought it to 83% while keeping most of the new knowledge (internal QA 41%, against 43% after document-only mid-training).

**Pitfalls** (Wang et al., "Demystifying On-Policy Distillation", July 2026). OPD is an "exploration catalyst" that does not raise the capability ceiling above the teacher. Prompt diversity matters more than samples per prompt. A large teacher-student gap can make the signal stop tracking correctness. And because the loss is a sum of per-token terms, the student can game it through length (truncating or padding); clip advantages, as K3 does, and watch response length.

### Reasoning-trace SFT

Since DeepSeek-R1 (January 2025), the standard way to install long chain-of-thought is sequence-level distillation of **reasoning traces**: a reasoning teacher writes `<think>...</think>` plus an answer, you keep traces whose answer verifies, and SFT on them.

- **Distillation beats RL for small and medium students.** Distilling R1 into Qwen2.5-32B beat large-scale RL directly on Qwen2.5-32B.
- **Few examples can unlock a lot.** s1 used 1,000 curated traces, LIMO 817: the base already "knows" the math, and the traces teach the format of long, self-checking reasoning.
- **Scale still helps.** OpenThoughts (Guha et al. 2025) gains steadily up to 1.2M examples, and the best teacher was not the one with the best benchmark scores.
- **Mixing modes.** To serve several modes from one model, train on every mode with its template flag (Qwen3's "thinking mode fusion", SmolLM3's 0.8B reasoning + 1B non-reasoning tokens).
- **Length.** Traces of 10k-30k tokens need max length ≥ 32k, document masking and context parallelism (M13).

The ceiling is the teacher. OLMo 3 hit it: more SFT on Qwen3-32B traces "outright hurts" its Think SFT model. The 2026 order is trace SFT, then on-policy distillation, then RL with verifiable rewards (M17) or preference tuning with contrast (OLMo 3's delta learning, M16) to go past the teacher.

### Worked example: storing teacher logits

Offline logit distillation means storing the teacher's distribution for each training token. With Gemma 3's vocabulary of about 262k entries in BF16, one token's full distribution is $262{,}208 \times 2$ B $= 524$ KB. For 1B tokens: $524$ TB. Storing only the top-256 entries as (4-byte id, 2-byte probability) pairs is $256 \times 6 = 1{,}536$ B per token, or $1.5$ TB per billion tokens, a 340× reduction. So labs truncate teacher logits, compute them online next to the student, or use sequence-level distillation (text only). DeepSeek-V4's full-vocabulary OPD caches only each teacher's last-layer hidden states (one $d$-vector per token) and rebuilds logits on the fly with that teacher's output head.

## Model merging

### Weight averaging and model soups

**Model merging** combines the weights of several models into one model, with no extra training and no inference cost. It works when the models share an initialization (the same base or the same SFT checkpoint): fine-tuning moves weights only a short distance, and models fine-tuned from the same point often lie in one connected low-loss basin, so points on the line between them are also good.

- **Checkpoint averaging:** average checkpoints along one run to smooth out SGD noise.
- **Model soups** (Wortsman et al. 2022): average models fine-tuned from the same start with different hyperparameters or seeds, $\theta = \frac{1}{K}\sum_k \theta_k$; a *greedy soup* adds a model only if held-out accuracy improves.

### Task arithmetic, TIES and DARE

**Task arithmetic** (Ilharco et al. 2022) defines a **task vector** $\tau_k = \theta_k - \theta_{\text{base}}$, the change that fine-tuning on task $k$ made. Then

$$\theta_{\text{merged}} = \theta_{\text{base}} + \sum_k \lambda_k \tau_k,$$

where $\lambda_k$ weights each skill. Adding task vectors combines skills; subtracting one ($\lambda < 0$) removes a behavior.

Small example: one weight has base value 0.50. The code expert moved it to 0.56 ($\tau_{\text{code}} = +0.06$), the math expert to 0.47 ($\tau_{\text{math}} = -0.03$). With $\lambda = 1$ for both: $0.50 + 0.06 - 0.03 = 0.53$. A plain average of the two experts gives $0.515$, which is task arithmetic with $\lambda = 0.5$: averaging halves every update, which is why averages of *different-skill* experts often lose some of each skill.

The failure mode is **interference**: task vectors push the same weight in opposite directions, or many small noisy updates add up. Two fixes:

- **TIES-merging** (Yadav et al. 2023): **t**rim each task vector to its largest-magnitude entries (e.g. top 20%), **e**lect a sign per weight by total magnitude, then average only the entries that agree with the elected sign.
- **DARE** (Yu et al. 2023): randomly **d**rop a fraction $p$ of each task vector's entries **a**nd **re**scale the rest by $1/(1-p)$; 90% or more of SFT delta entries can be dropped with little loss.

MergeKit (Goddard et al. 2024) implements all of these; SmolLM3 and OLMo 3 used it.

### When merging works

Merging works best when all models start from the same checkpoint, were fine-tuned briefly enough to stay in one basin, and differ only in data or hyperparameters. It fails when one model trained much longer (another basin) or tokenizers differ. Treat merge weights as hyperparameters and evaluate the merge like any checkpoint.

### Combining specialists: weight merging vs multi-teacher OPD

Frontier post-training trains one **specialist** per domain (math, code, agents, chat) and then needs one model that has all their skills. There are two ways to combine them.

- **Weight merging** (2024-2025 practice). Cohere's Command A merged six SFT experts into an "SFT soup", then RL experts into an "RL soup"; Llama 3 averaged runs at every stage. It is free, but each skill is diluted and RL experts that drifted apart interfere.
- **Multi-teacher on-policy distillation, MOPD** (2026 practice). The student samples; for each prompt, the teacher of its domain scores the student's tokens. DeepSeek-V4 (April 2026) distills more than ten specialists, each trained with SFT and then GRPO, using a weighted full-vocabulary reverse KL,
  $$\mathcal{L}(\theta) = \sum_i w_i\, \mathrm{KL}\big(\pi_\theta \,\Vert\, \pi_{E_i}\big),$$
  where $\pi_{E_i}$ is expert $i$ and $w_i$ its importance. To fit the teachers in memory, V4 sorts samples by teacher so that at most one teacher's output head is on the GPU at a time. Kimi K3 (July 2026) trains 9 experts (3 domains × 3 effort levels) and merges them by MOPD with the clipped one-token advantage; it tried top-$k$ distillation and saw "no clear advantage". Xiaomi's MiMo-V2-Flash (January 2026) introduced the name MOPD. GLM-5 (February 2026) uses **cross-stage** OPD: the final checkpoints of its earlier SFT and RL stages act as teachers, to win back skills that later RL stages eroded.

MOPD wins because each teacher's signal is exact on its own domain and no conflicting weights are averaged. It costs teacher forward passes, so budget GPU memory and time for teacher logits. Merging remains the cheap choice for checkpoints from *one* stage (OLMo 3 merges two SFT runs with different learning rates; SmolLM3 merges preference-tuned checkpoints with a mid-training checkpoint to recover long context).

## How frontier labs do it

Older recipes (2024-2025), still the best open references for SFT settings:

- **Tülu 3 (AI2, 2024).** Fully open: 939,344 SFT prompts, 2 epochs, sum loss, learning rate $5 \times 10^{-6}$ (8B) / $2 \times 10^{-6}$ (70B).
- **Qwen3 (2025).** Flagships: long-CoT cold start → reasoning RL → thinking-mode fusion SFT → general RL. Small models: off-policy then on-policy distillation.
- **Llama 4 (2025).** "Lightweight SFT" after removing "more than 50%" of easy SFT data, because heavy SFT "can over-constrain the model" before RL.
- **SmolLM3 (Hugging Face, July 2025).** 1.8B SFT tokens, 4 epochs, best-fit-decreasing packing; a 0.9/0.1 merge with the mid-training checkpoint restored RULER up to 128k.
- **OLMo 3 (AI2, Nov 2025).** Think SFT for two epochs "to avoid overfitting", 32K context; final SFT checkpoint = merge of two learning-rate runs; then delta-learning DPO (M16).

2026 practice: short SFT, specialists, then on-policy distillation:

- **GLM-5 (Zhipu, Feb 2026; [arXiv 2602.15763](https://arxiv.org/abs/2602.15763)).** One multi-task SFT at a 202,752-token context → reasoning, agentic and general RL → cross-stage OPD from its own earlier checkpoints (group size 1, batch 1,024).
- **Nemotron 3 Super (NVIDIA, March 2026; [blog](https://developer.nvidia.com/blog/introducing-nemotron-3-super-an-open-hybrid-mamba-transformer-moe-for-agentic-reasoning/)).** About 7M SFT samples from a 40M-sample post-training pool, then RL over 21 environment configurations (more than 1.2M rollouts).
- **DeepSeek-V4 (April 2026; [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)).** More than ten specialists (SFT + GRPO each) → full-vocabulary multi-teacher OPD; non-think / high / max modes come from specialists trained with their own length penalties and context windows during RL (evaluated at 8K / 128K / 384K contexts). This replaces V3.2's single mixed RL stage.
- **Kimi K3 (Moonshot, July 2026; [arXiv 2607.24653](https://arxiv.org/abs/2607.24653)).** Cold-start SFT trajectories from earlier domain-specialized Kimi models; 9 RL experts (3 domains × 3 effort levels) merged by MOPD with clipped per-token log-ratio rewards.
- **Gemma 4 (Google, April 2026, report July 2026; [arXiv 2607.02770](https://arxiv.org/abs/2607.02770)).** Adds a thinking mode; post-training is only described as similar to Gemma 3 (distillation from a large instruction-tuned teacher). The report does not say it uses RL or OPD.

## Common mistakes and misconceptions

- "SFT teaches the model new knowledge" → SFT mostly teaches format, style and use of knowledge the base already has; add new facts with CPT (M14) or retrieval, since SFT on unknown facts can increase hallucination.
- "Train on the whole conversation, the prompt is free data" → Mask everything except assistant replies and their end-of-turn token, or the model learns to write user turns.
- "Packing is just concatenation" → Without a block-causal mask, restarting position ids and a `-100` label on each document's first token, examples attend to each other and the packed loss differs from the unpacked one.
- "Rising validation loss means stop SFT now" → It is a weak proxy (InstructGPT's ratings kept improving after it rose); decide with generation-based evals.
- "LoRA saves most of the compute, and q and v are enough" → LoRA saves memory, not FLOPs (about 2/3 of full fine-tuning per token); apply it to all linear layers, especially the MLP, at about 10× the full fine-tuning learning rate.
- "Distillation means copying the teacher's answers" → That is sequence-level distillation; logit distillation matches the full distribution, and on-policy distillation scores the student's own samples, fixing exposure bias.
- "Averaging two experts gives both skills at full strength" → An average halves each task vector; use task arithmetic weights, TIES or DARE and evaluate, or distill the experts into one student with multi-teacher OPD, as DeepSeek-V4 and Kimi K3 do.
- "On-policy distillation is safe because the teacher is fixed" → It has RL-style failure modes: the student can game the summed per-token signal through length, a large teacher-student gap makes the signal stop tracking correctness, and it cannot exceed the teacher. Clip per-token advantages, track response length, and use many diverse prompts rather than many samples per prompt.

## Lab

Two labs cover this lesson.

**L08 · LoRA From Scratch** (`labs/l08_lora/`). Wrap `nn.Linear` with `LoRALinear`, swap it into a model by module name, check the output equals the base model at init and only $A$, $B$ get gradients, and merge back into a plain `nn.Linear`.

```bash
uv run pytest tests/labs/test_l08_lora.py
LAB_TARGET=exercise uv run pytest tests/labs/test_l08_lora.py
```

**L09 · SFT Data: Chat Templates, Loss Masking, Packing** (`labs/l09_sft/`). Render ChatML conversations, build labels with `-100` on everything but assistant content and `<|im_end|>`, pack documents with restarting position ids and a block-causal mask, and prove that a packed row gives the same logits and loss as each document alone.

```bash
uv run pytest tests/labs/test_l09_sft.py
LAB_TARGET=exercise uv run pytest tests/labs/test_l09_sft.py
```

## Read more

- [Training language models to follow instructions with human feedback (Ouyang et al., 2022)](https://arxiv.org/abs/2203.02155) — InstructGPT; SFT that "overfits" validation loss but rates better.
- [LIMA: Less Is More for Alignment (Zhou et al., 2023)](https://arxiv.org/abs/2305.11206) — 1,000 examples and the superficial alignment hypothesis.
- [Tulu 3: Pushing Frontiers in Open Language Model Post-Training (Lambert et al., 2024)](https://arxiv.org/abs/2411.15124) — the most detailed open SFT recipe.
- [LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)](https://arxiv.org/abs/2106.09685) — the original method.
- [QLoRA: Efficient Finetuning of Quantized LLMs (Dettmers et al., 2023)](https://arxiv.org/abs/2305.14314) — NF4, double quantization, paged optimizers.
- [DoRA: Weight-Decomposed Low-Rank Adaptation (Liu et al., 2024)](https://arxiv.org/abs/2402.09353) — magnitude/direction split on top of LoRA.
- [LoRA Without Regret (Schulman et al., Thinking Machines, 2025)](https://thinkingmachines.ai/blog/lora/) — all layers, 10× learning rate, rank vs data size.
- [On-Policy Distillation (Lu et al., Thinking Machines, 2025)](https://thinkingmachines.ai/blog/on-policy-distillation/) — the reverse-KL advantage, the Qwen3 cost comparison and the anti-forgetting use.
- [DeepSeek-V4 (DeepSeek-AI, 2026)](https://arxiv.org/abs/2606.19348) — specialists, full-vocabulary multi-teacher OPD, DSML tool calls, Quick Instruction.
- [Demystifying On-Policy Distillation (Wang et al., 2026)](https://arxiv.org/abs/2607.13399) — OPD's limits and length exploitation.
- [Editing Models with Task Arithmetic (Ilharco et al., 2022)](https://arxiv.org/abs/2212.04089) and [TIES-Merging (Yadav et al., 2023)](https://arxiv.org/abs/2306.01708) — the merging toolbox.

## Key terms

- **SFT (supervised fine-tuning)** — next-token training on (prompt, ideal response) pairs, with loss only on the response.
- **Chat template** — the deterministic mapping from a list of role-tagged messages to a token sequence, shared by training and inference.
- **Block-causal (document) mask** — attention mask that allows attention only to earlier tokens of the same document.
- **LoRA** — low-rank adaptation: add $\frac{\alpha}{r}BA$ to a frozen weight, with $B$ initialized to zero.
- **QLoRA** — LoRA on top of a 4-bit (NF4) quantized frozen base model.
- **DoRA** — splits weights into magnitude and direction, and applies LoRA to the direction.
- **Knowledge distillation** — training a student to match a teacher's outputs (distribution or generated text).
- **On-policy distillation (OPD)** — the student samples, the teacher scores each token, and the student minimizes the per-token reverse KL to the teacher.
- **Multi-teacher OPD (MOPD)** — on-policy distillation from several domain specialists into one student, each prompt scored by its domain's teacher.
- **Effort level** — a server-set reasoning mode (e.g. non-think / high / max) that one model is trained to follow.
- **Exposure bias** — the mismatch between training on reference prefixes and generating from one's own prefixes.
- **Task vector** — the difference between fine-tuned and base weights, $\theta_k - \theta_{\text{base}}$.
- **TIES / DARE** — merging methods that reduce interference by trimming and sign-electing (TIES) or randomly dropping and rescaling (DARE) task-vector entries.
