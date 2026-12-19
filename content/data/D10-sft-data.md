# D10 · Instruction and SFT Data

> Supervised fine-tuning (SFT) turns your 30-40B base model into an assistant that follows instructions, uses tools, reasons step by step and refuses what it should. SFT uses about 0.01% of the pretraining tokens, so every example matters: this lesson covers which examples to use, where to get them, and how to clean them.

## Learning goals

- You can render single-turn, multi-turn, system-prompt and tool-call conversations into tokens with a chat template (ChatML, Llama 3, Qwen3, harmony), and say exactly which tokens get loss.
- You can explain and compare the main ways to get instruction data: human-written, Self-Instruct, Evol-Instruct, Magpie, persona-driven generation, and open mixes (Tulu 3, SmolTalk, OpenHermes).
- You can explain why quality, diversity and difficulty beat quantity (LIMA, s1, Deita), and build an LLM-judge filter for responses.
- You can build a long chain-of-thought dataset by distillation and rejection sampling, compute the sampling budget it needs, and explain why closed-model traces are off limits.
- You can describe how function-calling data, agent trajectories and safety/refusal data are made and verified.
- You can deduplicate an SFT set and decontaminate it against benchmarks, and explain why n-gram matching alone is not enough.
- You can explain how 2025-2026 pipelines use SFT data: small, hard, per-domain sets that cold-start specialists before RL and on-policy distillation.

## Watch first

- **Core:** [RLHF Foundations, IFT, Reward Modeling, Rejection Sampling | Post-Training Course Lecture 2](https://www.youtube.com/watch?v=4gIwiSPmQkU) — Nathan Lambert, ~50 min. "IFT / Chat Templates" (2:24) is a precise walk through chat templates and loss masking; the rejection sampling part connects to the reasoning-data section here.
- [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) — Andrej Karpathy, ~3 h 31 min. Watch "post-training data (conversations)" (1:01:06) and "hallucinations, tool use, knowledge/working memory" (1:20:32): how conversations become token sequences, and why SFT data teaches a persona and tool use.
- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 15: Alignment - SFT/RLHF](https://www.youtube.com/watch?v=Dfu7vC9jo4w) — Stanford Online (Tatsunori Hashimoto), ~75 min. The SFT half covers instruction datasets, what SFT data can and cannot teach, and the risk of teaching a model to state facts it does not know.
- [On-Policy Distillation & Using Synthetic Data in Post-Training | Post-Training Course, Lecture 7](https://www.youtube.com/watch?v=6nyJ8y8ghsE) — Nathan Lambert, ~50 min, 2026. How synthetic data took over post-training, and teacher-student distillation (0:00-24:47).
- [Stanford CS25: V4 I Aligning Open Language Models](https://www.youtube.com/watch?v=AdLgPmcrXwQ) — Nathan Lambert, ~76 min, 2024. The history of open instruction datasets (Alpaca, Vicuna, OpenHermes, UltraChat) and what each taught the field.

## What SFT data is for

A base model continues text. An assistant answers in a fixed format, takes instructions from a system prompt, keeps context across turns, calls tools, thinks before answering when asked, and refuses harmful requests. SFT teaches these by training on example conversations with the ordinary next-token loss, but only on the assistant's tokens (M15, a prerequisite, covers the training itself; lab L09 builds the data pipeline).

What SFT can teach well: **format** (the chat template, tool-call syntax, thinking blocks), **style** (length, tone, Markdown), **behaviors** (ask a clarifying question, refuse, follow constraints) and **procedures** (how to lay out a proof, a reasoning trace, a tool loop). What SFT teaches badly: **new knowledge**. If an SFT answer states a fact the base model does not know, the model learns to produce confident text without the knowledge behind it, which is a recipe for hallucination. This is the main reason to generate SFT responses with a model at least as knowledgeable as yours, and to filter responses for correctness.

In a 2026 pipeline SFT data has a second job: it is the **cold start** for domain specialists. DeepSeek-V4 (Apr 2026) trains one expert per domain (for example math, coding, agents) by SFT on "high-quality, domain-specific data" and then GRPO reinforcement learning, then distills all experts (more than ten teachers) into one model with on-policy distillation ([DeepSeek-V4](https://arxiv.org/abs/2606.19348)). Kimi K3 (Jul 2026) uses one shared SFT stage as the cold start, then trains nine RL experts (three domains × three reasoning-effort levels) and distills them into one model; its SFT trajectories come from earlier specialized Kimi models, with multi-stage verification and human annotation ([Kimi K3](https://arxiv.org/abs/2607.24653)). So you build targeted SFT sets for the skills each expert needs, not one mix tuned for maximum imitation. The selection rules below apply to each.

Size, for scale: Tulu 3's SFT mix has 939,344 examples; SmolLM3's SFT used 1.8B tokens (1B non-reasoning, 0.8B reasoning). Against SmolLM3's 11.2T pretraining tokens, that is $1.8 \times 10^9 / 1.12 \times 10^{13} = 0.016\%$. You can afford to look at the data closely.

## Formats: from a list of messages to training tokens

### Single-turn, multi-turn and system prompts

Every modern SFT example is a list of **messages**, each with a **role** and **content**:

```json
[
  {"role": "system", "content": "You are a terse assistant. Answer in one sentence."},
  {"role": "user", "content": "What is the capital of Australia?"},
  {"role": "assistant", "content": "Canberra."},
  {"role": "user", "content": "And its population?"},
  {"role": "assistant", "content": "About 470,000 people."}
]
```

- **Single-turn**: one user message, one assistant reply. Most open datasets were single-turn until 2024.
- **Multi-turn**: several exchanges. The model must use earlier turns ("its" above refers to Canberra). Magpie-Ultra in SmolTalk, for example, has three-turn conversations. Multi-turn data teaches context tracking, corrections ("no, I meant...") and follow-ups that single-turn data cannot.
- **System prompt**: instructions from the developer that hold for the whole conversation (persona, format, constraints, date, tools). Train with diverse system prompts, and with no system prompt, so the model follows them without depending on them. SmolTalk added 30K examples from SystemChats2.0 for this reason.

### Chat templates

A **chat template** turns messages into one token sequence with special tokens marking role boundaries. The model only ever sees the rendered string, so the template **is** the format. Three you will meet:

**ChatML** (Qwen, SmolLM3, many open models):

```text
<|im_start|>system
You are a terse assistant.<|im_end|>
<|im_start|>user
What is the capital of Australia?<|im_end|>
<|im_start|>assistant
Canberra.<|im_end|>
```

**Llama 3**:

```text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a terse assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>

What is the capital of Australia?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

Canberra.<|eot_id|>
```

**Qwen3 thinking mode** puts reasoning in a `<think>...</think>` block at the start of the assistant turn. In non-thinking mode the template inserts an empty `<think>\n\n</think>` block, and `/think` or `/no_think` in a user or system message switches the mode. Qwen3's template also **drops the reasoning of earlier turns** from the history: only the turn after the last user query keeps its `<think>` content. Your SFT data must be rendered the same way, or the model trains on contexts it will never see at inference. Templates differ here and keep changing. Qwen's -2507 refresh (July 2025) dropped the hybrid switch and shipped separate Instruct (non-thinking only) and Thinking models. Agentic models often do the opposite of dropping: GLM-5 (2026) has "interleaved thinking" (think before every reply and tool call) and "preserved thinking" (keep all thinking blocks across turns in coding-agent sessions) ([GLM-5](https://arxiv.org/abs/2602.15763)). Whatever the rule, SFT data, RL rollouts and inference must apply the same one.

**Harmony** ([OpenAI gpt-oss, 2025](https://developers.openai.com/cookbook/articles/openai-harmony)) adds **channels** inside the assistant role: `analysis` for chain of thought, `commentary` for tool calls, and `final` for the user-facing answer. It also has a `developer` role (the system prompt in other templates) above `user`.

Rules that matter for data:

1. Use **one template** for SFT, preference tuning, RL and inference. A mismatch of one newline costs accuracy.
2. Special tokens must be single tokens in your tokenizer (tokenization: M05). If `<|im_end|>` is split into 6 byte tokens, the model can stop in the middle of one.
3. The end-of-turn token (`<|im_end|>`, `<|eot_id|>`, `<|return|>`) must get loss. Otherwise the model never learns to stop.

### Tool calls in the template

A tool call is an assistant message whose content is a structured call; the tool's result comes back as a message with a `tool` role. Qwen3 (and the "Hermes" format it inherits) lists tool schemas as JSON inside `<tools></tools>` in the system message, writes calls as

```text
<|im_start|>assistant
<tool_call>
{"name": "get_weather", "arguments": {"city": "Paris"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
{"temp_c": 14, "raining": false}
</tool_response><|im_end|>
<|im_start|>assistant
It is 14 °C and dry in Paris.<|im_end|>
```

Note that Qwen3 puts tool responses in a `user` turn wrapped in `<tool_response>` tags. Harmony instead sends the call on the `commentary` channel with a recipient (`to=functions.get_weather`), ends it with `<|call|>`, and the tool answers in its own role (`functions.get_weather to=assistant`). The details differ; the data requirements are the same: tool schemas in context, a call in an exact machine-parseable format, the tool's output, and the assistant's use of that output.

**Loss on tool turns**: train on the assistant's calls and final answer, not on the tool outputs (the model should not learn to invent tool results). SmolLM3 masked the loss on user turns and on tool-call results.

### Loss masking

**Loss masking** means: compute the next-token loss only on tokens the model should learn to produce. In PyTorch this is done by setting the label to $-100$, which `F.cross_entropy(..., ignore_index=-100)` skips. Formally, with tokens $x_1, \dots, x_T$ and a mask $m_t \in \{0, 1\}$ that is 1 on assistant content and end-of-turn tokens,

$$
\mathcal{L} = -\frac{1}{\sum_t m_t} \sum_{t=1}^{T} m_t \log p_\theta(x_t \mid x_{<t}).
$$

```python
IGNORE = -100

def render_and_mask(messages: list[dict], encode) -> tuple[list[int], list[int]]:
    """ChatML-render a conversation; labels copy only assistant content + <|im_end|>."""
    ids, labels = [], []
    for m in messages:
        header = encode(f"<|im_start|>{m['role']}\n")
        body = encode(m["content"] + "<|im_end|>")
        tail = encode("\n")
        train = m["role"] == "assistant"
        ids += header + body + tail
        labels += [IGNORE] * len(header) + (body if train else [IGNORE] * len(body)) + [IGNORE] * len(tail)
    return ids, labels
```

Encode the pieces separately, as above, and check that the concatenation equals encoding the whole rendered string. Tokenizers can merge across a boundary (a space or newline joining the next word), and then your mask is off by one token. Lab L09 tests this check; its byte tokenizer cannot merge, so run the same check with your real tokenizer.

Should you train on user turns too? Most recipes do not: the model should model the assistant. The standard choice trains on all assistant turns, not only the last. For reasoning models with history-dropping templates (Qwen3), each multi-turn example is often split into one sample per assistant turn, rendered with earlier thinking removed.

### Worked example: how many tokens get loss

A three-turn conversation: a 120-token system prompt, three user messages of 80 tokens, three assistant replies of 250 tokens. In ChatML, each message adds a header `<|im_start|>role\n` (3 tokens with a typical tokenizer) and a tail `<|im_end|>\n` (2 tokens).

- Total: $(120 + 5) + 3(80 + 5) + 3(250 + 5) = 125 + 255 + 765 = 1{,}145$ tokens.
- Trained: assistant content plus `<|im_end|>`: $3 \times (250 + 1) = 753$ tokens.
- Trained fraction: $753 / 1145 = 65.8\%$.

First, SFT compute budgets should count trained tokens. Second, how you average the loss matters. If you average over all trained tokens in a batch, long answers get more weight; if you average per example first, short answers get relatively more. With packing (several conversations per row, block-diagonal attention: see D09), the per-token mean over the packed row is the usual choice. M15 covers this trade-off.

## Where SFT data comes from

### Human-written data

The first instruction-tuned assistants (InstructGPT, 2022) used about 13,000 training prompts with demonstrations written by paid labelers. Human data is still the gold standard for some things: real user prompts (what people actually ask), hard expert answers, and safety edge cases. Open sources of real prompts include WildChat (real conversations with ChatGPT, used in Tulu 3) and OpenAssistant (crowd-written conversations).

The problems: cost (tens of dollars per expert answer), annotator inconsistency, and quality often below a frontier model's. Since 2024, most SFT **responses** are generated by models; humans write or select **prompts**, write the guidelines, and check samples.

### Self-Instruct and Alpaca

**Self-Instruct** ([Wang et al., 2022](https://arxiv.org/abs/2212.10560)) bootstraps instructions from a model:

1. Start with 175 human-written seed tasks.
2. Prompt the model with 8 tasks from the pool (6 human, 2 generated) to write new instructions.
3. Generate input-output instances for each new instruction (for classification, the label first, to avoid label skew).
4. Drop a new instruction if its ROUGE-L similarity to any existing instruction is above 0.7, and drop invalid ones. Add the rest to the pool. Repeat.

With GPT-3 (davinci) this produced about 52K instructions and 82K instances. Only 54% of instances had all fields valid, but fine-tuning GPT-3 on them nearly matched InstructGPT-001 on SuperNI. Stanford's **Alpaca** (2023) used the same recipe with a stronger model to make 52K examples, and made a small open model into a passable chat model for a few hundred dollars.

The limits are inherited from the generator: the tasks cluster around what the model finds typical, so diversity is low and difficulty is moderate.

### Evol-Instruct

**Evol-Instruct** (WizardLM, [Xu et al., 2023](https://arxiv.org/abs/2304.12244)) makes instructions harder and more varied by rewriting them with an LLM:

- **In-depth evolving** (5 operations): add constraints, deepen, make more concrete, require more reasoning steps, complicate the input. Each rewrite adds only 10-20 words, so difficulty rises step by step.
- **In-breadth evolving**: write a new, rarer instruction in the same domain.
- **Elimination**: drop failed evolutions (no new information, the response is a short refusal or apology, the rewrite copies prompt wording).

Starting from Alpaca's 52K instructions, 4 rounds with gpt-3.5-turbo produced about 250K instructions. The idea lives on in code (Evol CodeAlpaca is in Tulu 3's mix, 107,276 prompts) and in "make this problem harder" steps in modern pipelines.

### Magpie

**Magpie** ([Xu et al., 2024](https://arxiv.org/abs/2406.08464)) needs no seed tasks at all. Give an aligned chat model only the template up to the start of a user message:

```text
<|start_header_id|>user<|end_header_id|>

```

The model has been trained on many conversations, so it continues by writing a plausible user query. Then feed that query back in the normal way to get the response. Magpie generated 4M instructions with Llama-3-Instruct and selected 300K high-quality ones; Llama-3-8B-Base fine-tuned on Magpie data matched or beat the official Llama-3-8B-Instruct on alignment benchmarks (AlpacaEval 2, Arena-Hard), although Meta's model used over 10M examples plus preference learning. It did not match it on reasoning-heavy tasks.

Why it works: the prompts come from the model's learned distribution of user queries, which is broad and realistic. The catches: you inherit that model's license and biases, the queries skew toward what that model's training data contained, and you must filter hard. SmolTalk's Magpie-Ultra used Llama-3.1-405B-Instruct with system prompts for three-turn conversations, then filtered for quality and safety, scored with the ArmoRM reward model, and deduplicated with embeddings.

### Persona-driven generation

The core problem of synthetic data is **diversity**: ask a model for "a math word problem" 100,000 times and you get the same few problems. **Persona Hub** ([Ge et al., 2024](https://arxiv.org/abs/2406.20094)) conditions each generation on one of 1 billion personas extracted from web text ("a nurse who works night shifts in a rural clinic", "a retired structural engineer"). The prompt becomes "Write a hard math problem that this persona would care about". Different personas pull the generator to different topics, contexts and styles.

Tulu 3 used persona-driven prompts for its largest synthetic sets: Persona MATH (149,960), Persona GSM (49,980), Persona Algebra (20,000), Persona Python (34,999) and Persona IF (instruction following with verifiable constraints, 29,980). GPT-4o wrote the problems and most responses; Claude 3.5 Sonnet wrote the Python solutions.

### Open mixes: Tulu 3, SmolTalk, OpenHermes

| Mix | Size | Main contents | Notes |
|---|---|---|---|
| Tulu 3 SFT (Ai2, 2024) | 939,344 examples | Persona-driven math/code/IF, WildChat GPT-4 subset (100K), FLAN v2 (90K), Evol CodeAlpaca, NuminaMath-TIR, OpenMathInstruct 2, Aya (multilingual, 100K), SciRIFF, TableGPT, safety (CoCoNot, WildGuardMix, WildJailbreak) | Fully documented, decontaminated, with ablations |
| SmolTalk (Hugging Face, 2024) | about 1.1M rows | Magpie-Ultra (three-turn, Llama-3.1-405B), Smol-Constraints, Smol-Rewrite, Smol-Summarize, math (NuminaMath-CoT, MetaMathQA), code, APIGen function calling (80K), LongAlign (3.7K long-context), SystemChats2.0, an OpenHermes 2.5 subset (100K) | Designed for small models; its Magpie-Ultra core beats OpenHermes 2.5 and UltraChat on IFEval and MT-Bench in their ablations |
| OpenHermes 2.5 (Teknium, 2023) | about 1M examples | Aggregated mostly GPT-4-generated datasets (Airoboros, Orca-style, code, roleplay) | A strong community mix of its time; little decontamination |
| UltraData-SFT-2605 (OpenBMB, May 2026) | 15,036,178 samples | 6.5M thinking, 8.5M non-thinking; mostly code (5.8M) and math (5.5M), plus knowledge, Chinese, multilingual and IF | Post-trained MiniCPM5; benchmark-decontaminated; each source validated by a short SFT run (70% candidate + 30% instruction-following data, 3 epochs, at most 20B tokens) ([card](https://huggingface.co/datasets/openbmb/UltraData-SFT-2605)) |

For your 32B model, a good starting point is an open mix (Tulu 3, a successor such as OLMo 3's Dolci, or UltraData-SFT-2605 for a thinking/non-thinking split) plus your own targeted sets: reasoning traces, tool use, your system-prompt and persona conventions, and safety. Check every source's license and generator (D08): Tulu 3's persona sets and OpenHermes came from closed APIs, which the closed-model rule below excludes. Like UltraData, test each source in a small SFT run first.

## Quality over quantity

### LIMA and the superficial alignment hypothesis

**LIMA** ([Zhou et al., 2023](https://arxiv.org/abs/2305.11206)) fine-tuned a 65B LLaMA on just 1,000 carefully curated prompts and responses (no RLHF). In human evaluation its answers were equal to or preferred over GPT-4 in 43% of cases and over DaVinci003 in 65%. The authors proposed the **superficial alignment hypothesis**: a model's knowledge and abilities come almost entirely from pretraining, and alignment mostly teaches which format and style to use when talking to users.

What to take from it, and what not:

- **Take**: a few thousand excellent, diverse examples beat hundreds of thousands of mediocre ones for **style and format**. Curate before you scale.
- **Do not take**: "1,000 examples are enough for everything". LIMA's evaluation was mostly general chat. Skills with many sub-skills (tool formats, many languages, safety boundaries, long reasoning) need more coverage. Tulu 3 (about 940K) and DeepSeek-R1 (about 800K) are large because they cover many skills, not because each skill needs that much.

The same pattern reappeared for reasoning: **s1** ([Muennighoff et al., 2025](https://arxiv.org/abs/2501.19393)) fine-tuned Qwen2.5-32B-Instruct on 1,000 selected questions with reasoning traces (s1K) and got 50.0 on AIME24, against 53.3 for training on the full 59K pool, at about 7 instead of 394 H100-hours. LIMO (2025) reported similar results.

### Diversity and difficulty

s1's ablation is the cleanest lesson on selection. From 59,029 questions, s1K used three filters in order:

1. **Quality**: remove questions with API errors or formatting problems (59,029 → 51,581).
2. **Difficulty**: remove any question that Qwen2.5-7B-Instruct **or** Qwen2.5-32B-Instruct already solves (→ 24,496). Use reasoning-trace length as a second difficulty signal.
3. **Diversity**: classify questions into about 50 domains; repeatedly pick a domain uniformly at random, then a question from it, favoring longer traces.

AIME24 results with 1,000 examples each: the full method 50.0; random 1K 36.7; longest traces only 33.3; diversity only 26.7. No single criterion works; their combination does.

For general SFT the same three axes apply:

- **Diversity**: cover tasks, domains, languages, formats, conversation lengths, system prompts. Measure it: cluster prompt embeddings and look at the cluster size distribution; tag prompts with an LLM (task type, domain, difficulty) and check counts per tag.
- **Difficulty**: easy prompts teach format only; hard prompts teach behavior under difficulty. Filter out what your base model already does well (s1, Qwen3's query filtering). Llama 4 (April 2025) removed more than 50% of its SFT data tagged as easy by a Llama judge, and 95% for the nearly 2T-parameter Behemoth, because SFT on easy data "over-constrained" the model and limited exploration in the later online RL ([Meta, 2025](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)). When RL follows, SFT should be small and hard.
- **Quality**: the **response** is what gets loss, so response quality dominates. A bad response to a good prompt is worse than no example.

### Filtering responses with LLM judges

Filtering with a strong model as a judge is the standard tool:

- **AlpaGasus** ([Chen et al., 2023](https://arxiv.org/abs/2307.08701)) had ChatGPT score each of Alpaca's 52K examples and kept about 9K. The filtered model beat the original Alpaca and trained 5.7 times faster (14 vs 80 minutes for 7B).
- **Deita** ([Liu et al., 2023](https://arxiv.org/abs/2312.15685)) scored complexity and quality with trained scorers, then selected greedily for diversity in embedding space. 6K selected SFT examples matched or beat models trained on 10 times more.
- **Llama 3** kept examples in the top quartile of reward-model scores or rated highest by a Llama-based judge (a 3-point scale for general English, 2-point for code), scored difficulty with intention tagging and a judge, then semantically deduplicated, preferring examples with high quality times difficulty.

A judge prompt that works: give the judge the prompt, the response and an explicit rubric (correctness, instruction following including every constraint, helpfulness, safety, format), ask it to reason briefly and then output a score. Calibrate on 200 examples you labeled yourself; check agreement before you trust it. Judges have known biases (they like long answers and their own style; D11 covers this). For anything with a checkable answer (math, code, constrained formats), **verify instead of judging**: compare with the reference, run the tests, check the constraint with code.

## Reasoning traces

### Long chain-of-thought distillation

Reasoning models (M17) produce long chains of thought (CoT) before answering: thousands to tens of thousands of tokens of exploration, checking and backtracking. The cheapest way to give your model this skill is **distillation**: generate traces with a strong reasoning model (the teacher) and fine-tune on them. DeepSeek-R1 showed that small models fine-tuned on R1's traces beat the same small models trained with RL directly.

Published datasets:

- **DeepSeek-R1's SFT data** (2025): about 600K reasoning samples from rejection sampling the RL checkpoint (keep only correct answers; filter out mixed languages, long paragraphs and code blocks; DeepSeek-V3 judges answers against references where rules cannot), plus about 200K non-reasoning samples (writing, QA, translation, from DeepSeek-V3's pipeline); 804,745 in total. The same data was used to distill R1 into Qwen and Llama models ([DeepSeek-R1, 2025](https://arxiv.org/abs/2501.12948)).
- **OpenThoughts3-1.2M** ([Guha et al., 2025](https://arxiv.org/abs/2506.04178)): about 850K math, 250K code and 100K science examples, with QwQ-32B as the teacher. OpenThinker3-7B trained on it scored 53% on AIME 2025, 51% on LiveCodeBench and 54% on GPQA Diamond.
- **AM-DeepSeek-R1-Distilled** ([2025](https://arxiv.org/abs/2503.19633)): 1.4M problems with responses mostly from DeepSeek-R1, semantically deduplicated and decontaminated; math checked against references, code with test cases, other tasks with a reward model.
- **s1K** (1,000 examples; traces from Gemini Flash Thinking, regenerated with DeepSeek-R1 for s1.1).

### Closed-model traces: valuable, and off limits

Exact reasoning traces are better distillation data than summaries. Anthropic (Oct 2026) fine-tuned a pretrained Claude model on Claude Opus 4.8 transcripts: 80.4% on SWE-bench Verified with full transcripts, 71.8% with summaries only ([Anthropic](https://www.anthropic.com/news/distillation-defenses)). OpenAI (Nov 2026) found the same after SFT in an internal cyber study; after RL, the exact-trace student still won at the largest inference budget, but the summary student won at lower budgets ([OpenAI](https://openai.com/index/combatting-adversarial-distillation/)).

So labs now fight extraction. In Feb 2026 Anthropic named DeepSeek, Moonshot and MiniMax for over 16 million exchanges through about 24,000 fraudulent accounts, used for reasoning traces, agentic trajectories, and rubric grading that made Claude "function as a reward model for reinforcement learning" ([Anthropic](https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks)). In Sep 2026 OpenAI described a campaign (core cluster linked to Moonshot) that pasted encrypted reasoning into another conversation and asked the model to "decrypt and transcribe" it ([OpenAI](https://openai.com/index/disrupting-a-coordinated-model-distillation-campaign/)). Both labs now protect reasoning against replay and context edits, and ban accounts. For a model you plan to release: do not use closed-model outputs as SFT data, as a judge or as a reward model. It breaks the terms of service (D02), and the channel is closing. Use open-weight teachers whose licenses allow it, or your own checkpoints.

### Rejection sampling

**Rejection sampling** (also called best-of-N filtering) generates several responses per prompt and keeps only the good ones:

1. For each prompt, sample $N$ responses from the teacher (or from your own model).
2. Score each: exact answer match for math, unit tests for code, a reward model or judge for open-ended tasks.
3. Keep one or more of the passing responses; drop prompts with no passing response.

Llama 3 sampled $K$ = 10-30 responses per prompt from its latest model and kept the one the reward model scored best. Qwen3's cold-start data generated $N$ responses per query with QwQ-32B and removed responses on six criteria: (1) wrong final answer, (2) substantial repetition, (3) guessing without adequate reasoning, (4) thinking and summary that disagree, (5) inappropriate language mixing or style shifts, and (6) suspected overlap with validation items ([Qwen3, 2025](https://arxiv.org/abs/2505.09388)). Criterion 6 is decontamination applied to responses, not only prompts.

The math of the budget. If a prompt's per-sample pass rate is $p$ and samples are independent, the probability that at least one of $N$ samples passes is

$$
P(\text{keep}) = 1 - (1 - p)^N,
$$

and the expected number of passing samples is $Np$. To keep a prompt with probability at least $q$ you need

$$
N \ge \frac{\ln(1 - q)}{\ln(1 - p)}.
$$

### What makes a good reasoning dataset

OpenThoughts ran more than 1,000 controlled experiments on the pipeline. Findings that should change what you do:

- **A better model is not always a better teacher.** QwQ-32B's traces trained better students than DeepSeek-R1's, although R1 scores higher on benchmarks.
- **Sample many answers per question.** Using up to 16 answers per question was an effective way to grow a data source by 16 times.
- **Answer verification gave little.** Across their filtering methods, none gave significant gains over training on all generated answers. (This is for distillation from a strong teacher; when you sample from a weaker model, verification matters a lot.)
- **Few good sources beat many.** Questions from the top one or two sources beat mixing eight or sixteen sources.
- **Filter questions by difficulty.** LLM-labeled difficulty (code) or the length of an LLM's response (math, science) beat fastText and embedding filters.

Falcon-H1R (TII, Jan 2026; 7B, 3.1M SFT samples) confirmed these rules: 12 solutions per problem beat 4 or 8; mixing teachers across domains raised output entropy and lowered scores; a math-dominant mix with some code and science transferred best; and hard problems were up-weighted 1.25-1.75× while easy ones were down-weighted to 0.5× or removed ([Falcon-H1R](https://arxiv.org/abs/2601.02346)).

Long traces are expensive: 1M prompts × 16 samples × 8,000 tokens per trace is $1.28 \times 10^{11}$ generated tokens, as much text as a small pretraining corpus, generated at decode speed. Budget the teacher's inference before you plan the dataset.

### Worked example: rejection sampling budget

You have 1M competition-math prompts. Your teacher solves a typical prompt in a fraction $p = 0.10$ of samples. You sample $N = 16$ per prompt.

- $P(\text{keep}) = 1 - 0.9^{16} = 1 - 0.185 = 0.815$: about 815K prompts keep at least one correct trace.
- Expected correct traces per prompt: $16 \times 0.1 = 1.6$, so about 1.6M correct traces in total.
- The prompts the teacher never solves (18.5%) are the hardest ones. They are not useless: they are good candidates for RL (D12, M17), where the model can learn from partial progress with a verifier.
- For a harder slice with $p = 0.05$, keeping 90% of prompts needs $N \ge \ln 0.1 / \ln 0.95 = 44.9$, so 45 samples per prompt, almost three times the cost.

Real pass rates vary by prompt: many prompts are near $p = 1$ (too easy: drop them, as s1 and Qwen3 do) and many near $p = 0$. The formula is per prompt; the dataset is a mixture.

## Tool use, agents and safety data

### Function-calling data

Function-calling data teaches the model to read tool schemas, decide whether a tool is needed, produce a call with exactly the right name and argument types, and use the result. Patterns to cover: no call needed; a single call; **parallel** calls (several independent calls in one turn); **nested/multi-step** calls (one call's result feeds the next); and missing information (ask the user instead of guessing arguments).

**APIGen** ([Liu et al., 2024](https://arxiv.org/abs/2406.18518)) is the standard recipe: 3,673 executable APIs in 21 categories, an LLM generates query-call pairs, and each pair passes three checks:

1. **Format check**: the call parses and matches the schema.
2. **Execution check**: the call actually runs and returns without error.
3. **Semantic check**: an LLM judges whether the call and its result actually answer the query.

The released 60K-example dataset (xLAM) trained 1B and 7B models that ranked high on the Berkeley Function-Calling Leaderboard (BFCL). Llama 3 mined function definitions from code (The Stack) and generated simple, nested and parallel calls, and filtered about 30% of its single-step tool data for unexecutable calls or format errors. Llama 3 also reported that rejection sampling gave no gains on tool benchmarks, so it used human feedback on tool dialogs instead.

### Agent trajectories

An **agent trajectory** is a long multi-turn episode: the model plans, calls tools, reads results, recovers from errors and finishes a task. Making them at scale needs environments.

- **Kimi K2** ([Kimi Team, 2025](https://arxiv.org/abs/2507.20534)) built a synthesis pipeline: tool specs from over 3,000 real MCP (Model Context Protocol) tools plus over 20,000 synthetic tools organized by domain; thousands of agents (system prompt + tool set); tasks with explicit rubrics; a simulated user and a tool simulator that keeps state; and an LLM judge that keeps only trajectories that meet the rubric. For coding, real sandboxes (over 10,000 concurrent instances) check results with test suites.
- **SWE-smith** ([Yang et al., 2025](https://arxiv.org/abs/2504.21798)) creates software-engineering tasks by breaking working code in 128 GitHub repositories (50K task instances), then collects agent trajectories that fix them and pass the tests. SWE-agent-LM-32B trained on these trajectories reached 40.2% on SWE-bench Verified.
- **ProgramGen** ([Dec 2026](https://arxiv.org/abs/2612.03336)) turns real repositories into long-horizon tasks (build a repository from its spec, or reimplement a program without its source), graded by tests. 2,585 trajectories raised Qwen3.8-27B from 39.3% to 46.6% on NL2Repo and from 41.6% to 60.2% on DeepSWE.

The pattern for agent SFT data: **real or simulated environments + automatic success checks + filtering to successful trajectories**. Train on the assistant's actions, not on environment outputs. Agent SFT is usually a warm start before agentic RL (D12, M17).

### Safety and refusal data

Safety SFT data has two halves, and you need both:

- **Harmful prompts with refusals or safe completions**: direct harmful requests and **adversarial** ones (jailbreaks, role-play wrappers). Tulu 3 used WildGuardMix (50K) and WildJailbreak (50K) for these.
- **Borderline prompts with helpful answers**: prompts that look sensitive but are fine ("How do I kill a Python process?", "What household chemicals should never be mixed?"). Without them the model learns to refuse on surface features. Llama 3 paired adversarial prompts with borderline prompts and tracked both violation rate and false refusal rate. **XSTest** ([Röttger et al., 2023](https://arxiv.org/abs/2308.01263)) measures this over-refusal with 250 safe prompts that resemble unsafe ones, and 200 unsafe contrasts.

Also include **noncompliance** beyond safety: requests the model cannot fulfill (needs internet it does not have, asks about its own feelings, has a false premise). Tulu 3's CoCoNot (about 11K) covers these.

Tulu 3's ablation shows the cost of leaving safety data out: removing it dropped the 8B model's safety score from 93.1 to 74.7 and its overall average from 60.1 to 58.0, with little effect on other skills. Llama 3 found that smaller models need a higher share of safety data relative to helpfulness data than larger ones. Safety from SFT erodes later: on Tulu 3 8B, harmful-prompt refusal fell from 91.5% after SFT to 74.7% after DPO and 68.1% after RLVR, and ten refusal examples fine-tuned at the end recovered 38.4% of the drop at a 0.9-point over-refusal cost ([Nov 2026](https://arxiv.org/abs/2612.00274)). Re-run safety evals after every stage. Write safety responses in your model's normal voice: brief, non-preachy, and offering a safe alternative when possible.

## Dedup and decontamination of SFT sets

### Deduplication

SFT sets are built by merging many sources, and synthetic generators repeat themselves, so duplicates are common. Duplicates waste compute and overweight a few behaviors. Three levels:

1. **Exact dedup**: hash the normalized prompt (lowercase, collapse whitespace) and the full conversation; drop repeats.
2. **Near-dedup**: MinHash with LSH on prompt n-grams (D04, lab L14) to catch prompts that differ by a few words.
3. **Semantic dedup**: embed prompts (or whole conversations) with a sentence-embedding model and drop examples whose cosine similarity to a kept example is above a threshold. Llama 3 clustered dialogs with RoBERTa embeddings, sorted each cluster by quality × difficulty, and kept an example only if its similarity to already-kept examples was below a threshold. Magpie-Ultra used gte-large embeddings the same way.

Dedup on **prompts** for diversity, but keep multiple different **responses** to the same prompt only on purpose (OpenThoughts' 16 answers per question was a deliberate choice that helped).

### Decontamination

**Decontamination** removes training examples that overlap with evaluation benchmarks. It matters more for SFT than for pretraining: SFT data is small, trained for several epochs, and full of benchmark-like math and code problems. Many open datasets contain benchmark test items, sometimes copied, often paraphrased.

**N-gram matching** is the standard first pass. Tulu 3's rule:

- Compare the user turns of each training example with each eval instance using 8-gram matches.
- An eval instance counts as overlapping if more than 50% of its tokens are covered by matching 8-grams.
- A training dataset is flagged if overlapping instances are more than 2% of an eval's instances. A dataset flagged against an unseen (held-out) eval is removed entirely; one flagged against a development eval is removed entirely if that does not hurt the model, and otherwise only its matching examples are removed.

With this rule Tulu 3 removed, for example, 11.3% of NuminaMath-TIR, 5.4% of the WildChat GPT-4 subset and 3.5% of Evol CodeAlpaca.

**N-gram matching misses paraphrases.** [Yang et al. (2023)](https://arxiv.org/abs/2311.04850) showed that rephrased or translated test items pass n-gram decontamination, and that a 13B model trained on such rephrased samples could reach GPT-4-level scores on MMLU, GSM8K and HumanEval. Their fix is an **LLM decontaminator**: find the nearest training examples to each test item by embedding similarity, then ask a strong LLM whether the pair is the same problem. They also found contamination inside synthetic data generated by GPT-3.5/4: the generator reproduces benchmark items it saw. So synthetic data needs decontamination too.

A practical pipeline for a 32B model's SFT set: exact and n-gram decontamination against all splits of every benchmark you will report; embedding nearest-neighbor search plus an LLM judge for math and code benchmarks; and a set of truly held-out evals created after the data was frozen. D13 and lab L15 cover the tooling.

### Worked example: Tulu 3's thresholds

GSM8K's test set has 1,319 problems. Under Tulu 3's rule, a training dataset is flagged as contaminated for GSM8K if more than 2% of the test problems have an overlapping training example: $0.02 \times 1319 = 26.4$, so 27 or more overlapping test problems. A dataset with 20 overlapping problems would pass the dataset-level rule, but you should still remove those 20 training examples: contamination on 1.5% of a benchmark can move a reported score by more than the gap between two models. The dataset-level threshold decides whether to drop a whole source; the instance-level matches should always be removed.

## How frontier labs do it

- **Llama 3 (2024)**: SFT data by example share: general English 52.66%, reasoning and tools 21.19%, code 14.89%, exam-like 8.14%, multilingual 3.01%, long context 0.11%; responses from rejection sampling, then judge filtering and semantic dedup.
- **Tulu 3 (2024)**: 939,344-example documented mix, 8-gram decontamination, then DPO and RL with verifiable rewards.
- **DeepSeek-R1 (2025)**: a few thousand cold-start long-CoT examples before RL; then about 800K SFT samples from rejection sampling, also used to distill small models.
- **Qwen3 (2025)**: filtered long-CoT cold start (see "Rejection sampling"); later "thinking mode fusion" SFT mixes thinking and non-thinking data with `/think` and `/no_think` flags.
- **SmolLM3 (2025)**: 1.8B tokens of SFT (1B non-reasoning, 0.8B reasoning), with reasoning traces from Qwen3-32B; loss masked on user turns and tool results.
- **GLM-5 (Zhipu, Feb 2026)**: one multi-task SFT with a much larger agent/coding share than GLM-4.5, at up to 202,752 tokens of context.
- **DeepSeek-V4 (Apr 2026) and Kimi K3 (Jul 2026)**: SFT cold-starts domain experts that are trained with RL and merged by multi-teacher on-policy distillation (MOPD; see "What SFT data is for"). An on-policy distillation study ([Sep 2026](https://arxiv.org/abs/2609.04172)) found 16 diverse prompts per domain matched full-data MOPD: the merge needs diversity, not volume.
- **Nemotron 3 Super (NVIDIA, Mar 2026)**: over 7M SFT samples. Effort modes come from small slices: low-effort traces from GPT-OSS-120B are 2% of samples; reasoning is stripped from a random 3% for reasoning-off; a 350-step semi-on-policy SFT stage truncates 12% of traces to random budgets ([report](https://arxiv.org/abs/2604.12374)).
- **Granite 4.2 (IBM, Aug 2026)**: dense 3B/8B/30B reasoning models. SFT on about 7.2M samples and 100B tokens (about 65B trained), 31.6% agentic, then two or three RLVR rounds and final RLHF ([IBM](https://huggingface.co/blog/ibm-granite/granite-4-2)).
- **Trend**: responses are model-generated and verified (by open or in-house teachers, not closed APIs); humans set guidelines, write hard prompts and audit. The 2024 pattern of one big mix refined by rounds of rejection sampling and DPO (Llama 3, Tulu 3) has given way to small, hard, per-domain SFT sets that teach format (template, tool schema, thinking tags, effort modes) and warm-start specialists; most capability then comes from RL and on-policy distillation (M15, M17). Some reasoning and agent data also moves earlier into mid-training (D09), and some agents skip SFT entirely: DR Tulu 2 (Ai2, Dec 2026) went straight to RL from Qwen3.5-4B ([Ai2](https://allenai.org/blog/dr-tulu2)).

## Common mistakes and misconceptions

- "More SFT data is always better" → Quality, difficulty and diversity matter more: s1K (1,000 examples) got 50.0 on AIME24 against 53.3 for the full 59K pool, and random 1K got only 36.7. Before RL, easy SFT data can even hurt: Llama 4 removed more than half of it.
- "SFT can teach the model new facts" → SFT teaches format, style and behavior. Answers that state facts the base model does not know teach confident hallucination.
- "The chat template is a formatting detail" → The model only sees the rendered tokens. A different template, a missing end-of-turn token in the loss, or kept-vs-dropped reasoning history between training and inference all cost accuracy.
- "Train on every token of the conversation" → Mask system, user and tool-output tokens; train on assistant content and its end-of-turn token. Otherwise the model learns to write user turns and invent tool results.
- "The strongest model is the best teacher" → OpenThoughts found QwQ-32B a better teacher than DeepSeek-R1. Test teachers with small SFT runs.
- "Safety data means refusal examples" → Without borderline prompts with helpful answers, the model over-refuses (check with XSTest-style tests). You need both halves.
- "8-gram decontamination makes the set clean" → Paraphrased and translated test items pass n-gram filters. Add embedding search plus an LLM check, and decontaminate synthetic data too.
- "An LLM judge score is ground truth" → Judges prefer long answers and their own style. Calibrate against your own labels, and verify with code or references wherever the answer is checkable.

## Lab

**L09 · SFT Data: Chat Templates, Loss Masking, Packing** turns chat conversations into SFT training tensors. You render messages with the ChatML template, build labels that are $-100$ everywhere except assistant content and `<|im_end|>`, pack many conversations into fixed-length rows with position ids that restart per document and a block-causal mask, and compute the loss over trained tokens only. The key test checks that a tiny attention model gives the same logits and loss on a packed row as on each conversation alone.

Files: `labs/l09_sft/exercise.py` (your file), `labs/l09_sft/solution.py` (reference), `labs/l09_sft/README.md`.

```bash
uv run pytest tests/labs/test_l09_sft.py                          # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l09_sft.py      # your attempt
```

## Read more

- [LIMA: Less Is More for Alignment (Zhou et al., 2023)](https://arxiv.org/abs/2305.11206) — 1,000 curated examples and the superficial alignment hypothesis.
- [Qwen3 Technical Report (2025)](https://arxiv.org/abs/2505.09388) — long-CoT cold-start data with query filtering and six response filters, then thinking-mode fusion.
- [Anthropic: Strengthening our defenses against distillation attacks (Oct 2026)](https://www.anthropic.com/news/distillation-defenses) — full traces vs summaries as distillation data, and the defenses that close this channel.
- [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348) — Section 5: domain-specialist SFT and RL, then multi-teacher on-policy distillation; the 2026 post-training data flow.
- [Tulu 3 (Lambert et al., 2024)](https://arxiv.org/abs/2411.15124) — the best-documented open SFT mix, with decontamination rules and ablations.
- [Nemotron 3 Super (NVIDIA, 2026)](https://arxiv.org/abs/2604.12374) — a fully specified open SFT recipe, with the data slices that teach effort modes.
- [s1: Simple test-time scaling (Muennighoff et al., 2025)](https://arxiv.org/abs/2501.19393) — quality, difficulty and diversity selection for reasoning SFT.
- [OpenThoughts (Guha et al., 2025)](https://arxiv.org/abs/2506.04178) — 1,000+ experiments on building reasoning SFT data.
- [Falcon-H1R (TII, 2026)](https://arxiv.org/abs/2601.02346) — controlled 2026 ablations on teachers, solutions per problem and difficulty weighting.
- [DeepSeek-R1 (2025)](https://arxiv.org/abs/2501.12948) — cold-start data, rejection sampling and the 800K distillation set.
- [APIGen (Liu et al., 2024)](https://arxiv.org/abs/2406.18518) — verified function-calling data with format, execution and semantic checks.
- [Rethinking Benchmark and Contamination with Rephrased Samples (Yang et al., 2023)](https://arxiv.org/abs/2311.04850) — why n-gram decontamination is not enough.

## Key terms

- **SFT (supervised fine-tuning)** — training a base model on example conversations with next-token loss on the assistant's tokens.
- **Chat template** — the rule that renders a list of role-tagged messages into one token sequence with special boundary tokens.
- **ChatML** — the chat template with `<|im_start|>role` and `<|im_end|>` markers, used by Qwen and SmolLM3.
- **System prompt** — developer instructions at the start of a conversation that hold for all turns.
- **Loss masking** — setting labels to $-100$ so that only assistant content and end-of-turn tokens contribute to the loss.
- **Self-Instruct** — generating new instructions from a seed pool with a model, filtering near-duplicates by ROUGE-L.
- **Evol-Instruct** — rewriting instructions with an LLM to make them harder (in-depth) or more varied (in-breadth).
- **Magpie** — generating user prompts by giving an aligned model only the chat template up to the user-message slot.
- **Persona-driven generation** — conditioning synthetic data generation on diverse personas to increase diversity.
- **Superficial alignment hypothesis** — the claim that knowledge comes from pretraining and alignment mainly teaches format and style.
- **LLM judge** — a strong model that scores responses against a rubric to filter training data.
- **Distillation (of reasoning traces)** — fine-tuning a student on chain-of-thought traces generated by a stronger teacher.
- **Rejection sampling** — sampling several responses per prompt and keeping only those that pass a verifier or score highest.
- **Function calling** — the model emitting a structured call (name and JSON arguments) to a declared tool.
- **Agent trajectory** — a multi-turn episode of reasoning, tool calls and observations that completes a task.
- **Over-refusal (false refusal)** — refusing a harmless prompt because it looks like a harmful one.
- **Decontamination** — removing training examples that overlap with evaluation benchmarks.
- **Semantic dedup** — removing examples whose embeddings are too similar to already-kept examples.
