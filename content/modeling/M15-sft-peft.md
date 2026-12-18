# M15 · Supervised Fine-Tuning and PEFT

> A pretrained 32B model only continues text; supervised fine-tuning (SFT) is the first post-training step that turns it into an assistant, and the choices you make here (template, loss mask, packing, full vs LoRA, distillation teacher, merge) decide whether every later stage (DPO, RL) starts from a good model or a broken one.

## Learning goals

- You can explain what instruction tuning changes in a base model and why a few thousand to a few million examples are enough.
- You can render a conversation with a real chat template (ChatML, Llama 3, harmony) and say which tokens the model must learn to generate.
- You can build SFT labels with `-100` on non-assistant tokens, pack examples with a document mask and restarting position ids, and pick a loss-aggregation rule on purpose.
- You can choose SFT hyperparameters for a 30-40B model and read training curves for signs of overfitting.
- You can derive LoRA ($W = W_0 + \frac{\alpha}{r} BA$), compute its trainable parameters and memory for Qwen3-32B, and explain what QLoRA and DoRA add.
- You can compare logit distillation, sequence-level distillation and on-policy distillation, and design a reasoning-trace SFT set.
- You can explain weight averaging, task arithmetic, TIES and DARE, and when labs merge models.

## Watch first

- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 15: Alignment - SFT/RLHF](https://www.youtube.com/watch?v=Dfu7vC9jo4w) — Tatsunori Hashimoto, Stanford Online, ~75 min. Watch the first half: what SFT data looks like, how little of it you need, and why "imitation" of a stronger model is the core of SFT. The second half previews M16.
- [LoRA: Low-Rank Adaptation of Large Language Models - Explained visually + PyTorch code from scratch](https://www.youtube.com/watch?v=PXWYUTMt-AU) — Umar Jamil, ~27 min. The rank argument, the $BA$ factorization and a from-scratch implementation; it matches lab L08 closely.
- [QLoRA: Efficient Finetuning of Quantized LLMs | Tim Dettmers](https://www.youtube.com/watch?v=fQirE9N5q_Y) — Tim Dettmers, AMLD Intelligence Summit, ~31 min. The first author explains NF4, double quantization and paged optimizers, and what quality you keep at 4 bits.
- [Knowledge Distillation: How LLMs train each other](https://www.youtube.com/watch?v=jrJKRYAdh7I) — Julia Turc, ~16 min. Soft targets, temperature, and the difference between distilling logits and distilling generated text.
- [State of GPT | BRK216HFS](https://www.youtube.com/watch?v=bZQun8Y4L2A) — Andrej Karpathy, Microsoft Developer, ~43 min. The base → SFT → reward model → RL pipeline from 2023; still the cleanest mental model of where SFT sits.

## From base model to chat model

### What instruction tuning changes

A base model is trained to continue web text. Ask it "What is the capital of France?" and a plausible continuation is another quiz question, because that is what follows such lines on the web. **Instruction tuning** (FLAN, Wei et al. 2021) and **SFT on demonstrations** (InstructGPT, Ouyang et al. 2022) fine-tune the same next-token objective on a different distribution: (prompt, ideal response) pairs. The model learns three things:

1. **A format.** Turns, roles and where a reply ends. Without an end-of-turn token the model rambles into a fake next user turn.
2. **A persona and style.** Answer directly, use Markdown, refuse some requests, show reasoning in a `<think>` block.
3. **Skills it did not reliably show before.** Tool-call syntax, long chain-of-thought, multi-turn instruction following, structured output.

The first two are cheap. LIMA (Zhou et al. 2023) fine-tuned a 65B LLaMA on only 1,000 carefully chosen examples and got a competitive chat model; the authors called this the **superficial alignment hypothesis**: almost all knowledge comes from pretraining, and SFT mostly selects a format and style that the model already can produce. The third is not cheap. Modern recipes use far more data: Tülu 3 SFT uses 939,344 prompts, DeepSeek-V3 uses 1.5M SFT instances, and DeepSeek-R1's distillation set is about 800k samples. Those sets exist to teach skills (math, code, reasoning, tool use), not just format.

### How much data SFT needs

A useful rule: **format needs thousands of examples, skills need hundreds of thousands, and the data quality ceiling is the quality of the teacher that wrote it.** Most modern SFT targets are model-generated: Llama 3 notes it calls the stage SFT "even though many of the training targets are model-generated". This is why SFT and distillation (below) are the same operation seen from two sides. Data construction (prompt sourcing, decontamination, mixing, multi-turn and system prompts) is the topic of D10; here we focus on how the model is trained on that data.

## Chat templates and special tokens

### Anatomy of a template

A **chat template** is a deterministic function from a list of messages `[{role, content}, ...]` to a token sequence. It has three parts:

- **Role headers** that mark who speaks: system, user, assistant, tool.
- **Turn delimiters**: a special token that ends each message (`<|im_end|>`, `<|eot_id|>`, `<|end|>`). The assistant's delimiter doubles as the stop token at inference.
- **A generation prompt**: the header that opens an assistant turn (`<|im_start|>assistant\n`), appended at inference so the model writes the reply and not the header.

Special tokens are single vocabulary entries that ordinary text cannot produce. If `<|im_end|>` were tokenized as `<`, `|`, `im`, `_end`, ... a user could type it and fake the end of a turn (prompt injection), and the model would need several steps to emit it. Tokenizers mark these entries as special so user text is never split into them.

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

Qwen3 adds a reasoning block. The user (or system) message can carry `/think` or `/no_think`; in non-thinking mode the template keeps an empty `<think> </think>` block, and the model follows the last flag it saw in a multi-turn chat (Qwen3 report). In Hugging Face this is exposed as `enable_thinking=False`. SmolLM3 copied the same idea with `/think` and `/no_think` in the system prompt.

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

`<|return|>` and `<|call|>` are two different stop tokens: the first means "answer complete", the second "I am calling a tool, run it and come back". The general lesson: **a template is an interface contract between training data, the inference server and tool-calling code.** Change it after SFT and the model breaks.

### Template bugs that silently ruin a model

- **Train/inference mismatch.** You train with `"\n\n"` after the header and serve with `"\n"`. The first generated token is now out of distribution and quality drops for no visible reason. Always build training data with the same `apply_chat_template` code the server uses, and test that `encode(render(messages))` equals the token ids you train on (lab L09 tests exactly this).
- **Double BOS.** The template adds `<|begin_of_text|>` and the tokenizer adds it again.
- **Missing stop token in the labels.** If `<|im_end|>` is masked, the model never learns to stop and runs until `max_tokens`.
- **New special tokens with random embeddings.** If you add tokens the base model never saw, initialize their embedding rows to the mean of existing rows and make sure those rows are trainable; with LoRA, the embedding and output layers are frozen by default (in PEFT you add them via `modules_to_save` or train only the new rows).
- **Thinking traces in history.** Qwen3's template drops earlier turns' `<think>` content from the context; if your training data keeps them, the model sees a context at training that it will never see at inference.

## Loss masking and packing

### The masked SFT loss

SFT uses the pretraining cross-entropy, but only on tokens the assistant should produce. Let a rendered conversation be tokens $x_1, \dots, x_T$ and let $m_t \in \{0, 1\}$ be 1 when token $x_t$ belongs to an assistant reply (content plus its end-of-turn token). The loss for one sequence is

$$\mathcal{L}(\theta) = -\frac{1}{\sum_t m_t} \sum_{t=2}^{T} m_t \log p_\theta(x_t \mid x_{<t}).$$

Here $p_\theta(x_t \mid x_{<t})$ is the model's softmax probability of the true next token given all previous tokens (system, user, earlier turns). The prompt still conditions the prediction; we just do not train the model to *generate* it.

Why mask the prompt?

1. **You do not want the model to learn to write user turns.** An unmasked model learns user-style text and may continue past its reply with "User: ...".
2. **Prompts are often repetitive.** A long system prompt repeated in 100k examples would dominate the gradient.
3. **Prompts are often noisy.** They come from real users (WildChat, ShareGPT) with typos and jailbreaks; responses are curated.

The evidence is mixed for very short responses (some papers found small gains from training on the instruction too), but every 2024-2026 recipe we checked masks prompts: Llama 3 trains "on the target tokens (while masking loss on prompt tokens)", SmolLM3 masks user turns and tool-call results, and TRL exposes it as `assistant_only_loss=True` for conversational data and `completion_only_loss` for prompt-completion data. Llama 3 also masks the header and termination tokens in its DPO loss (M16).

Masking is implemented with **labels**: a copy of `input_ids` where every non-trained position is set to `-100`, the default `ignore_index` of `torch.nn.functional.cross_entropy`.

### Code: building labels

```python
import torch
import torch.nn.functional as F

def tokenize_with_labels(tok, messages):
    """Return input_ids and labels; labels are -100 except on assistant content + end token."""
    ids, labels = [], []
    for m in messages:
        header = tok.encode(f"<|im_start|>{m['role']}\n")
        body = tok.encode(m["content"]) + [tok.im_end_id]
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

Two details matter. First, tokenize **segment by segment** so you know which ids belong to which role, then assert that the concatenation equals tokenizing the full rendered string (BPE merges across a boundary can break this). Second, keep the label of the end-of-turn token: it is the model's only way to stop.

### Packing with document masks

SFT examples vary from 20 tokens to 30k tokens. If you pad every example to the longest in the batch, most compute is spent on padding. **Packing** concatenates several examples into one fixed-length row. Naive packing (concatenate with an EOS between and use a plain causal mask) lets tokens of example B attend to example A. For pretraining this cross-document attention is a small harm; for SFT it is worse, because the model learns to use an unrelated conversation as context, and position ids keep counting from the previous example.

Correct packing needs three things (Krell et al. 2021 called this packing "without cross-contamination"):

1. **A block-causal (document) mask**: token $i$ may attend to token $j$ only if $j \le i$ and both are in the same document.
2. **Position ids that restart at 0** for each document, so RoPE sees the same positions as when the example is alone (M08).
3. **No loss across the boundary**: the first token of document B must not be predicted from the last token of document A, so its label is `-100`.

```mermaid
flowchart LR
  A["doc A: 5 tokens, pos 0..4"] --> R["packed row of 4096 tokens"]
  B["doc B: 3 tokens, pos 0..2"] --> R
  C["doc C: ..., pos 0.."] --> R
  R --> M["block-diagonal causal mask"]
  R --> P["position_ids restart per doc"]
```

In practice you never build the dense $(T \times T)$ mask. FlashAttention's variable-length kernels take `cu_seqlens`, the cumulative document lengths in the flattened batch (e.g. `[0, 5, 8, 4096]`), and skip the off-diagonal blocks entirely; PyTorch FlexAttention can express the same block mask. In TRL, `packing=True` defaults to best-fit-decreasing (`packing_strategy="bfd"`), and `padding_free=True` flattens the batch for FlashAttention. The key test (lab L09): **a packed row must give exactly the same logits and loss as each document alone.** If it does not, your mask or position ids are wrong.

The same document masking is used in long pretraining runs (Llama 3 masks attention between documents in its long-context stages); see D09 for long-context packing.

### Loss aggregation across a packed batch

Once examples share a row, "the mean loss" is ambiguous:

- **Token mean over the batch** (sum of token losses / number of trained tokens in the whole batch): every trained token has equal weight. Long answers get more total weight.
- **Sequence mean, then mean over sequences**: each example has equal weight, so a 10-token answer counts as much as a 2,000-token answer. With packing you must compute per-document means explicitly.
- **Sum** (no division): Tülu 3 chose a **sum loss** because averaging over padding, gradient accumulation steps and data-parallel ranks weights samples inconsistently; a sum "effectively weights all tokens equally" but needs a smaller learning rate.

The bug to avoid: with gradient accumulation, averaging *each micro-batch* and then averaging micro-batches is not the token mean over the full batch, because micro-batches contain different numbers of trained tokens. Hugging Face Transformers fixed this in late 2024 by dividing by the token count of the whole accumulated batch. Whatever rule you pick, compute the denominator over the **global** batch.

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
| Max length | 4k-32k; long enough for your longest reasoning traces | SmolLM3 APO data capped at 24k |

Why is the SFT learning rate 10-100× lower than the pretraining peak (often $3 \times 10^{-4}$ for a 7B model, M12)? The model is already near a good solution, and you want to move along a few directions without erasing others. A pretraining-sized learning rate on a small SFT set causes **catastrophic forgetting** (M14): benchmark scores for knowledge (MMLU) and long context drop. Note the Tülu 3 numbers assume a *sum* loss; the right learning rate depends on your loss aggregation and batch size, so always sweep 3-5 values. OLMo 3 sweeps the learning rate and then merges two checkpoints trained with different learning rates.

### Signs of overfitting and under-training

Validation loss is a weak signal in SFT. InstructGPT (2022) reports that its SFT models "overfit on validation loss after 1 epoch", yet training for 16 epochs "helps both the RM score and human preference ratings, despite this overfitting". LIMA trained for 15 epochs. The reason: validation loss measures how well the model predicts *one particular* reference answer; a model that becomes more confident in its own style can get worse at predicting another writer's wording while giving better answers. So monitor **generation-based** evals, not just loss.

Signs of overfitting:

- Training loss keeps falling below ~0.3-0.5 nats/token on diverse chat data while validation loss rises (memorization).
- The model reproduces training answers verbatim for nearby prompts, or uses the same opening phrase for everything.
- Repetition loops and over-long answers on prompts unlike the training set.
- Held-out capabilities regress: MMLU, long-context retrieval (SmolLM3 saw its RULER score drop after preference tuning and fixed it by merging, see below), or other languages.

Signs of under-training: the model does not stop at the end-of-turn token, it ignores the system prompt, or it does not switch between thinking and non-thinking modes reliably.

## Full fine-tuning vs PEFT

### Memory: why full fine-tuning is expensive

Full fine-tuning updates every weight. With mixed-precision AdamW (M13), each parameter costs about 16 bytes: 2 (BF16 weight) + 4 (FP32 master copy) + 4 + 4 (Adam first and second moments) + 2 (BF16 gradient). For a 32.8B model that is $32.8 \times 10^9 \times 16 = 525$ GB before activations, i.e. at least 7 H100-80GB GPUs with ZeRO-3/FSDP sharding just for states. And every fine-tuned variant is a new 65.6 GB BF16 checkpoint.

**Parameter-efficient fine-tuning (PEFT)** freezes the base weights and trains a small number of new parameters. The frozen base needs only its BF16 weights (no gradients, no optimizer states), and each "fine-tune" is a small adapter file. Earlier PEFT methods (adapters, prefix tuning, prompt tuning) added latency or underperformed; LoRA became the default because it can be merged into the weights and has zero inference overhead.

### LoRA math

**Intuition.** Fine-tuning changes a weight matrix $W_0 \in \mathbb{R}^{d_{out} \times d_{in}}$ by $\Delta W$. Hu et al. (2021) hypothesized that $\Delta W$ has low **intrinsic rank**: the update needed to adapt a pretrained model lives in a few directions. So parameterize it as a product of two thin matrices:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x, \qquad A \in \mathbb{R}^{r \times d_{in}},\; B \in \mathbb{R}^{d_{out} \times r},\; r \ll \min(d_{in}, d_{out}).$$

- $r$ is the **rank**. $BA$ has rank at most $r$.
- $\alpha$ is a scaling constant; the update is multiplied by $\alpha / r$.
- $W_0$ is frozen; only $A$ and $B$ are trained.

**Parameter count.** A full $\Delta W$ has $d_{out} d_{in}$ entries; LoRA has $r(d_{in} + d_{out})$. For a square $5120 \times 5120$ projection with $r = 16$: $16 \times 10240 = 163{,}840$ vs $26{,}214{,}400$, a 160× reduction.

**Initialization.** $A$ is random (Kaiming-uniform in the reference implementation), $B = 0$. Then $BA = 0$ at step 0 and the LoRA model is *exactly* the base model. This matters: you start fine-tuning from the pretrained function, not from a randomly perturbed one. Gradients still flow: $\partial \mathcal{L} / \partial B = \frac{\alpha}{r} (\partial \mathcal{L}/\partial h)\, (Ax)^\top$ is nonzero because $A$ is random, so $B$ moves first and then $A$ follows.

**Why $\alpha / r$?** With Adam, each entry of $B$ moves by roughly the learning rate per step regardless of $r$, so the size of $BAx$ grows with $r$. Dividing by $r$ keeps the update size, and so the best learning rate, roughly independent of rank: you can change $r$ without re-tuning. Thinking Machines' "LoRA Without Regret" (Schulman et al., 2025) confirms that with $\alpha / r$ the learning curves at the start of training are the same for every rank. rsLoRA (Kalajdzievski 2023) argues for $\alpha / \sqrt{r}$ so that high ranks still learn faster; it matters mostly when $r \ge 64$.

**Merging.** After training, compute $W = W_0 + \frac{\alpha}{r} BA$ once and replace the layer: inference cost is identical to the base model. Or keep adapters separate and serve many of them on one base model (multi-LoRA serving: one 65 GB base plus 100 adapters of ~270 MB each).

**FLOPs.** LoRA does not save much compute per token: the forward and the backward pass through the frozen $W_0$ (to compute input gradients) still run. It skips only the weight-gradient matmul for $W_0$, roughly $2N$ of the $6N$ FLOPs per token. Thinking Machines estimate LoRA at slightly more than $2/3$ of full fine-tuning FLOPs. The big win is memory, not FLOPs.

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

1. **NF4 (4-bit NormalFloat).** Pretrained weights are roughly normally distributed. NF4 places its 16 levels at quantiles of a standard normal, so each level is used about equally often, which is information-theoretically optimal for normal data. Weights are quantized in blocks of 64 with one absmax scale per block.
2. **Double quantization.** One FP32 scale per 64 weights costs $32/64 = 0.5$ bits per weight. Quantizing those scales to 8 bits (with one FP32 scale per 256 of them) cuts it to $8/64 + 32/(64 \cdot 256) = 0.127$ bits per weight.
3. **Paged optimizers.** Optimizer states live in unified memory that pages to CPU RAM when a long sequence causes a memory spike, instead of crashing.

At each forward pass the 4-bit block is dequantized to BF16 on the fly, so QLoRA is slower per step than LoRA, and the merged model is $W_0^{\text{dequant}} + \frac{\alpha}{r}BA$: if you serve in BF16 you should merge into the *original* BF16 weights carefully, because the adapter was trained against the quantized ones.

### DoRA and other variants

**DoRA** (Liu et al. 2024) decomposes each weight into a magnitude vector and a direction: $W = m \odot \frac{V}{\lVert V \rVert_c}$, where $\lVert V \rVert_c$ is the norm of each column and $m$ has one trainable entry per column. It applies LoRA to the direction only, $V = W_0 + BA$, and trains $m$ directly. The motivation: in full fine-tuning, magnitude and direction changes are weakly (even negatively) correlated, while plain LoRA couples them. DoRA usually closes part of the remaining gap to full fine-tuning at low rank, at some extra compute for the column norms; it still merges into a plain matrix.

Other variants: **LoRA+** (Hayou et al. 2024) gives $B$ a higher learning rate than $A$; **rsLoRA** uses $\alpha/\sqrt{r}$.

### Choosing rank, alpha, targets and learning rate

What the 2024-2025 evidence says:

- **Target all linear layers, especially the MLP.** The original paper applied LoRA to $W_q$ and $W_v$ only. "LoRA Without Regret" finds attention-only LoRA "significantly underperforms" MLP-only LoRA, even at matched parameter counts, and adding attention on top of MLP gives little. Default: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (plus MoE expert layers).
- **Learning rate about 10× full fine-tuning.** The same study finds the optimal LoRA learning rate is "consistently 10x" the full fine-tuning one; typical values are $10^{-4}$ to $2 \times 10^{-4}$ (TRL's docs suggest about $10^{-4}$ for adapters).
- **Rank by data size.** LoRA matches full fine-tuning on small and medium SFT sets (Tülu 3- and OpenThoughts-sized subsets) and falls behind when the dataset carries more information than the adapter can store. Rank 16-64 is typical for SFT; for RL, where each episode gives little information, Thinking Machines report full-fine-tuning performance "even with ranks as low as 1".
- **Smaller batches.** LoRA is "less tolerant of large batch sizes" than full fine-tuning.
- **$\alpha$.** Set it once (16 or 32 is common, or $\alpha = 2r$) and leave it; with $\alpha/r$ scaling, tune the learning rate instead.
- **LoRA learns less and forgets less** (Biderman et al. 2024): on large code and math continued-pretraining-sized sets, LoRA underperforms full fine-tuning on the target domain but keeps more of the base model's other abilities. This is a trade-off, not a free lunch.

For a 30-40B frontier-class model, labs use full fine-tuning for the main SFT (they have the GPUs and many millions of tokens). LoRA is the right tool for domain adapters, per-customer variants, fast ablations of an SFT mix, and RL experiments on limited hardware.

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

Since $p^T$ is fixed, minimizing this is the same as minimizing cross-entropy $-\sum_v p^T_v \log p^S_v$. The factor $\tau^2$ keeps gradient magnitudes comparable across temperatures, because the gradient of the softened softmax scales as $1/\tau^2$. Often it is mixed with the ordinary next-token loss on the data: $\mathcal{L} = \lambda \mathcal{L}_{KD} + (1-\lambda) \mathcal{L}_{CE}$. Logit distillation requires the **same tokenizer** (same vocabulary) for teacher and student, or an alignment between vocabularies.

Where it is used: Gemma 2 pretrained its 2B and 9B models with distillation (on 2T and 8T tokens), and Gemma 3 trains all its models with distillation, sampling 256 logits per token weighted by teacher probabilities and renormalizing. Llama 4 Maverick was "codistilled" from Llama 4 Behemoth during pretraining with a loss that "dynamically weights the soft and hard targets". These are pretraining uses (M12); in post-training the same loss is used in on-policy distillation (below).

### Sequence-level distillation

**Sequence-level distillation** (Kim and Rush 2016) has the teacher *generate* full outputs, then trains the student with ordinary SFT on that text. You lose the soft targets but gain three things: it works across tokenizers and architectures, it works through an API that only returns text, and the teacher's sampling can be filtered (keep only correct, verified answers: **rejection sampling**). This is what nearly every "SFT on synthetic data" pipeline is. DeepSeek-R1's distilled models (Qwen2.5-Math-1.5B/7B, Qwen2.5-14B/32B, Llama-3.1-8B, Llama-3.3-70B-Instruct) were trained purely this way, on about 800k R1-curated samples, with no RL.

The weakness is **exposure bias**: the student trains only on teacher prefixes, but at inference it conditions on its own, possibly wrong, earlier tokens; it never learns how to recover from its own mistakes.

### On-policy distillation

**On-policy distillation** fixes exposure bias: the *student* samples a response, the teacher scores every token of it, and the student minimizes a per-token divergence to the teacher on those student-generated prefixes. GKD (Agarwal et al. 2023) and MiniLLM (Gu et al. 2023) introduced it for LLMs; MiniLLM argued for the **reverse KL** $\mathrm{KL}(p^S \Vert p^T)$, which is mode-seeking: the student puts mass where the teacher is confident instead of spreading thin probability across everything the teacher considers possible.

Per token $t$ of a student sample $y \sim \pi_S$:

$$\mathcal{L}_t = \sum_v \pi_S(v \mid y_{<t}) \log \frac{\pi_S(v \mid y_{<t})}{\pi_T(v \mid y_{<t})},$$

often estimated with only the sampled token, $\log \pi_S(y_t \mid y_{<t}) - \log \pi_T(y_t \mid y_{<t})$, which turns it into an RL problem with a dense per-token reward (M17).

It is now a frontier technique. Qwen3's small models (0.6B to 30B-A3B) were built with "strong-to-weak distillation": first off-policy (SFT on teacher outputs in both thinking modes), then on-policy logit distillation from Qwen3-32B or Qwen3-235B-A22B to "minimize the KL divergence". For Qwen3-8B the report gives 1,800 GPU-hours for on-policy distillation vs 17,920 for RL, with better AIME scores, "approximately only 1/10 of the GPU hours". Thinking Machines (Lu et al., Oct 2025) reproduced this and report a 9-30× compute reduction against SFT-only approaches to the same score.

### Reasoning-trace SFT

Since DeepSeek-R1 (January 2025), the dominant way to give a model long chain-of-thought is sequence-level distillation of **reasoning traces**: prompts → a reasoning teacher writes `<think>...</think>` plus an answer → keep traces whose final answer verifies → SFT. Key facts:

- **Distillation beats RL for small and medium students.** R1's authors found that distilling R1 into Qwen2.5-32B beat running large-scale RL directly on Qwen2.5-32B.
- **Few examples can unlock a lot.** s1 (Muennighoff et al. 2025) fine-tuned Qwen2.5-32B-Instruct on 1,000 curated traces; LIMO (Ye et al. 2025) used 817. These work because the base already "knows" the math; the traces teach the format of long, self-checking reasoning.
- **Scale still helps.** OpenThoughts (Guha et al. 2025) shows steady gains up to its 1.2M-example OpenThoughts3 set, and found that the choice of teacher matters more than raw teacher benchmark scores.
- **Mixing modes.** To have one model think or not think, train on both kinds with the template flag (Qwen3's "thinking mode fusion" stage, SmolLM3's 0.8B reasoning + 1B non-reasoning SFT tokens).
- **Length.** Traces of 10k-30k tokens need long-context SFT (max length ≥ 32k), document masking and sequence/context parallelism (M13).

The ceiling is the teacher. To go beyond it you need RL with verifiable rewards (M17), or preference tuning with contrast (OLMo 3's delta learning, M16).

### Worked example: storing teacher logits

Offline logit distillation means storing the teacher's distribution for each training token. With Gemma 3's vocabulary of about 262k entries in BF16, one token's full distribution is $262{,}208 \times 2$ B $= 524$ KB. For 1B tokens: $524$ TB. Storing only the top-256 entries as (4-byte id, 2-byte probability) pairs is $256 \times 6 = 1{,}536$ B per token, or $1.5$ TB per billion tokens, a 340× reduction. This is why labs sample or truncate teacher logits, or compute them online by running the teacher next to the student (Llama 4's codistillation, on-policy distillation), and why most open recipes fall back to sequence-level distillation, which stores only text.

## Model merging

### Weight averaging and model soups

**Model merging** combines the weights of several models into one model, with no extra training and no inference cost. It works when the models share an initialization (the same base or the same SFT checkpoint): fine-tuning moves weights only a short distance, and models fine-tuned from the same point often lie in one connected low-loss basin, so points on the line between them are also good.

- **Checkpoint averaging (Polyak/EMA style):** average checkpoints along one run to smooth out SGD noise.
- **Model soups** (Wortsman et al. 2022): average models fine-tuned from the same start with different hyperparameters or seeds, $\theta = \frac{1}{K}\sum_k \theta_k$. A *greedy soup* adds a model only if held-out accuracy improves.
- **SLERP**: interpolate two models along the sphere instead of a line.

### Task arithmetic, TIES and DARE

**Task arithmetic** (Ilharco et al. 2022) defines a **task vector** $\tau_k = \theta_k - \theta_{\text{base}}$, the change that fine-tuning on task $k$ made. Then

$$\theta_{\text{merged}} = \theta_{\text{base}} + \sum_k \lambda_k \tau_k,$$

where $\lambda_k$ weights each skill. Adding task vectors combines skills; subtracting one ($\lambda < 0$) removes a behavior.

Small example: one weight has base value 0.50. The code expert moved it to 0.56 ($\tau_{\text{code}} = +0.06$), the math expert to 0.47 ($\tau_{\text{math}} = -0.03$). With $\lambda = 1$ for both: $0.50 + 0.06 - 0.03 = 0.53$. A plain average of the two experts gives $0.515$, which is task arithmetic with $\lambda = 0.5$: averaging halves every update, which is why averages of *different-skill* experts often lose some of each skill.

The failure mode is **interference**: two task vectors push the same weight in opposite directions, or many small noisy updates add up. Two fixes:

- **TIES-merging** (Yadav et al. 2023): **t**rim each task vector to its largest-magnitude entries (e.g. top 20%), **e**lect a sign per weight by total magnitude, then average only the entries that agree with the elected sign.
- **DARE** (Yu et al. 2023): randomly **d**rop a fraction $p$ of each task vector's entries **a**nd **re**scale the rest by $1/(1-p)$; they show 90% or more of SFT delta entries can be dropped with little loss, which reduces interference when merging.

MergeKit (Goddard et al. 2024) implements all of these and is what SmolLM3 and OLMo 3 used.

### When merging works

Merging works best when (1) all models start from the same checkpoint, (2) each was fine-tuned briefly enough to stay in the same basin, and (3) they differ in data or hyperparameters, not in tokenizer or architecture. It fails when one model was trained much longer (it lands in another basin), and averaging gives up some peak performance on each skill. Treat merge weights as hyperparameters and evaluate the merge like any checkpoint.

## How frontier labs do it

- **Llama 3 (2024).** Six rounds of reward modeling → rejection-sampled SFT → DPO. SFT uses cross-entropy on target tokens with prompt tokens masked, learning rate $10^{-5}$ for 8.5K-9K steps. At each RM, SFT and DPO stage they "average models obtained from experiments using various versions of data or hyperparameters".
- **Tülu 3 (AI2, 2024).** Fully open: 939,344 SFT prompts, 2 epochs, sum loss, learning rate $5 \times 10^{-6}$ (8B) / $2 \times 10^{-6}$ (70B), then DPO and RLVR (M16, M17). The best open reference for SFT hyperparameters.
- **DeepSeek-V3 / R1 (2024-2025).** V3's SFT set has 1.5M instances, with reasoning data distilled from an R1-style model. R1 fine-tunes V3-Base for two epochs on about 800k samples (600k reasoning, 200k non-reasoning), and its distilled Qwen/Llama models are SFT-only.
- **Qwen3 (2025).** Long-CoT cold-start SFT → reasoning RL → thinking-mode fusion SFT → general RL for the flagships; small models via off-policy then on-policy logit distillation, about 1/10 of the GPU hours of RL.
- **Gemma 2 / 3 (2024-2025).** Logit distillation in pretraining; post-training uses "an improved version of knowledge distillation ... from a large IT teacher" plus RL; Gemma 2 averages models from runs with different hyperparameters (citing WARP).
- **Command A (Cohere, 2025).** Merging is the backbone: six SFT experts (code, safety, RAG, math, multilingual, long-context) are merged into an "SFT soup", six RL experts trained on top are merged into an "RL soup", then a final polishing stage.
- **SmolLM3 (Hugging Face, 2025).** 1.8B SFT tokens (1B non-reasoning, 0.8B reasoning traces generated with Qwen3-32B), 4 epochs, best-fit-decreasing packing, user turns masked; after preference tuning, a MergeKit linear merge of 0.9 × (soup of preference checkpoints) + 0.1 × (mid-training checkpoint) recovered long-context RULER scores up to 128k.
- **OLMo 3 (AI2, Dec 2025).** Think SFT for two epochs; the final SFT checkpoint is a linear merge of two runs with different learning rates; they report that more SFT on Qwen3-32B traces "outright hurts", so they switched to preference tuning with contrast (M16).
- **Llama 4 (2025).** Codistillation from Behemoth in pretraining; post-training uses "lightweight SFT", then online RL, then lightweight DPO, after removing "more than 50%" of SFT data tagged as easy, because heavy SFT "can over-constrain the model" before RL.

## Common mistakes and misconceptions

- "SFT teaches the model new knowledge" → SFT mostly teaches format, style and how to use knowledge the base already has; facts not in pretraining are better added with CPT (M14) or retrieval, and SFT on unknown facts can increase hallucination.
- "Train on the whole conversation, the prompt is free data" → Mask everything except assistant replies and their end-of-turn token; otherwise the model learns to write user turns and a long repeated system prompt dominates the gradient.
- "Packing is just concatenation" → Without a block-causal mask, restarting position ids and a `-100` label on each document's first token, examples attend to each other and the packed loss differs from the unpacked one.
- "Rising validation loss means stop SFT now" → Validation loss on reference answers is a weak proxy; InstructGPT's SFT overfit on validation loss after 1 epoch while human ratings kept improving. Decide with generation-based evals.
- "LoRA saves most of the compute" → It saves most of the memory (no gradients or optimizer states for $W_0$), but still costs about 2/3 of full fine-tuning FLOPs per token.
- "LoRA on q and v is enough" → For LLM SFT, apply LoRA to all linear layers, especially the MLP; use about 10× the full fine-tuning learning rate.
- "Distillation means copying the teacher's answers" → That is sequence-level distillation; logit distillation matches the full distribution (needs a shared vocabulary), and on-policy distillation scores the student's own samples, fixing exposure bias.
- "Averaging two experts gives both skills at full strength" → An average halves each task vector; use task arithmetic weights, TIES or DARE, and evaluate, since interference can cost each skill some accuracy.

## Lab

Two labs cover this lesson.

**L08 · LoRA From Scratch** (`labs/l08_lora/`). Wrap `nn.Linear` with `LoRALinear` (frozen base, $A$ Kaiming-uniform, $B = 0$, scaling $\alpha/r$), swap it into a model by module name, check the output equals the base model at init, check that only $A$ and $B$ receive gradients, and merge back into a plain `nn.Linear` with exact output equality.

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

- [Training language models to follow instructions with human feedback (Ouyang et al., 2022)](https://arxiv.org/abs/2203.02155) — InstructGPT; the SFT → RM → PPO pipeline and the "overfit on validation loss but better ratings" observation.
- [LIMA: Less Is More for Alignment (Zhou et al., 2023)](https://arxiv.org/abs/2305.11206) — 1,000 examples and the superficial alignment hypothesis.
- [Tulu 3: Pushing Frontiers in Open Language Model Post-Training (Lambert et al., 2024)](https://arxiv.org/abs/2411.15124) — the most detailed open SFT recipe: data mix, sum loss, hyperparameters.
- [LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)](https://arxiv.org/abs/2106.09685) — the original method and the intrinsic-rank analysis.
- [QLoRA: Efficient Finetuning of Quantized LLMs (Dettmers et al., 2023)](https://arxiv.org/abs/2305.14314) — NF4, double quantization, paged optimizers.
- [DoRA: Weight-Decomposed Low-Rank Adaptation (Liu et al., 2024)](https://arxiv.org/abs/2402.09353) — magnitude/direction split on top of LoRA.
- [LoRA Without Regret (Schulman et al., Thinking Machines, 2025)](https://thinkingmachines.ai/blog/lora/) — practical rules: all layers, 10× learning rate, rank vs dataset size, rank 1 for RL.
- [LoRA Learns Less and Forgets Less (Biderman et al., 2024)](https://arxiv.org/abs/2405.09673) — the learning/forgetting trade-off on code and math.
- [Efficient Sequence Packing without Cross-contamination (Krell et al., 2021)](https://arxiv.org/abs/2107.02027) — packing with per-document masks and positions.
- [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes (Agarwal et al., 2023)](https://arxiv.org/abs/2306.13649) — GKD; why on-policy samples fix exposure bias.
- [On-Policy Distillation (Lu et al., Thinking Machines, 2025)](https://thinkingmachines.ai/blog/on-policy-distillation/) — a clear modern write-up with compute comparisons to SFT and RL.
- [Editing Models with Task Arithmetic (Ilharco et al., 2022)](https://arxiv.org/abs/2212.04089) and [TIES-Merging (Yadav et al., 2023)](https://arxiv.org/abs/2306.01708) — the merging toolbox.

## Key terms

- **SFT (supervised fine-tuning)** — next-token training on (prompt, ideal response) pairs, usually with loss only on the response.
- **Instruction tuning** — SFT on many tasks phrased as natural-language instructions, so the model follows new instructions zero-shot.
- **Chat template** — the deterministic mapping from a list of role-tagged messages to a token sequence, shared by training and inference.
- **Special token** — a vocabulary entry (e.g. `<|im_end|>`) that ordinary text cannot produce; used for role headers and turn ends.
- **Generation prompt** — the assistant header appended at inference so the model starts writing the reply.
- **Loss masking** — setting labels to `-100` so cross-entropy ignores non-assistant tokens.
- **Packing** — concatenating several examples into one fixed-length row to avoid padding.
- **Block-causal (document) mask** — attention mask that allows attention only to earlier tokens of the same document.
- **`cu_seqlens`** — cumulative sequence lengths that tell variable-length attention kernels where packed documents start and end.
- **PEFT** — parameter-efficient fine-tuning: train a small set of new parameters and keep the base frozen.
- **LoRA** — low-rank adaptation: add $\frac{\alpha}{r}BA$ to a frozen weight, with $B$ initialized to zero.
- **Rank $r$** — inner dimension of the LoRA factorization; sets the adapter's capacity.
- **QLoRA** — LoRA on top of a 4-bit (NF4) quantized frozen base model.
- **NF4** — 4-bit data type with levels at quantiles of a normal distribution.
- **DoRA** — splits weights into magnitude and direction, and applies LoRA to the direction.
- **Knowledge distillation** — training a student to match a teacher's outputs (distribution or generated text).
- **Sequence-level distillation** — SFT on teacher-generated text.
- **On-policy distillation** — the student samples, the teacher scores each token, and the student minimizes a per-token divergence.
- **Exposure bias** — the mismatch between training on reference prefixes and generating from one's own prefixes.
- **Task vector** — the difference between fine-tuned and base weights, $\theta_k - \theta_{\text{base}}$.
- **Model soup** — the average of several models fine-tuned from the same start.
- **TIES / DARE** — merging methods that reduce interference by trimming and sign-electing (TIES) or randomly dropping and rescaling (DARE) task-vector entries.
