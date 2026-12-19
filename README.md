# Build Your Own Frontier LLM

A self-study course for one goal: understand everything needed to build a 30-40B parameter LLM with the methods frontier labs use in 2025-2026, and prove it with quizzes and labs.

- **39 lessons**: 36 in two streams plus three core lessons (a start, a frontier-report survey and a capstone), each with videos, papers, a worked example and a "how frontier labs do it" section.
- **A quiz per lesson** that teaches when you are wrong: every wrong choice has its own explanation, numeric answers detect your exact slip, and open answers are graded and corrected by Claude.
- **22 hands-on labs**: you write autograd, a BPE tokenizer, attention + RoPE + GQA, a tiny modern GPT, KV cache, speculative decoding, MoE, LoRA, SFT masking, DPO, GRPO, a sizing calculator, data cleaning, MinHash dedup, decontamination, a looped transformer, multi-process DDP/ZeRO/tensor parallel, a real small pretraining run with exact checkpoint resume, FlashAttention with profiling, Muon/muP/IsoFLOP scaling, MLA/YaRN/quantization and an evaluation harness.

## Quick start

```bash
uv sync                          # install Python deps (numpy, torch, pytest, ruff, ty)
uv run python app/server.py      # open http://localhost:8000
```

Open answers are graded with the Claude Code CLI you are already logged in to (no API key). The server runs `claude -p` with no tools, no MCP and no project settings (about 1.5k tokens per grade). Change the model with `LLM_GUIDE_MODEL=opus uv run python app/server.py`. Without `claude` on your PATH, the app falls back to self-grading against the reference answer and rubric.

## How to study

1. Read [O01 · The Big Picture](content/core/O01-big-picture.md).
2. Follow the five phases (Foundations, Pretraining, Post-training, Shipping, Synthesis). Each phase mixes the two streams: the modeling stream goes from the math to frontier architectures, the data stream from raw web crawl to RL environments. Some data lessons build on modeling lessons (for example D12 needs M17), so `prereqs` in `curriculum.json` cross streams. The app's **Continue** button follows the phases and prereqs. Plan on 15-20 hours a week, 300-500 hours in total.
3. For each lesson: watch the **Core** video in **Watch first** (the others are optional), read the lesson, take the quiz, do the lab.
4. Every answer goes into the **Review** deck (spaced repetition: 1, 2, 4, 8, 16 days). A miss comes back tomorrow; a right answer comes back later, sooner for harder questions. Mastery fades when reviews are overdue. Do your due reviews first each session.
5. Use **Exam** mode to mix questions across a whole stream.
6. Read [O03 · Frontier tech reports](content/core/O03-frontier-tech-reports.md): what the 2025-2026 reports changed.
7. Finish with [O02 · Capstone](content/core/O02-capstone-blueprint.md): a full plan for your own 30-40B model.

Progress is kept in your browser's localStorage. Use Export/Import in the app to back it up.

## Curriculum

| Stream | Lessons |
|---|---|
| Start & Finish | O01 Big picture · O03 Frontier tech reports 2025-2026 · O02 Capstone blueprint |
| Modeling | M01 Math toolkit · M02 Gradient descent & optimizers · M03 Backprop & autograd · M04 NN building blocks · M05 Language modeling & tokenization · M06 Attention · M07 Transformer & decoder-only · M08 Positional encoding & long context · M09 Efficient attention & sequence mixers · M10 Modern architecture recipe · M11 Mixture of Experts · M12 Pretraining · M13 Distributed training · M14 Mid-training & CPT · M15 SFT & PEFT · M16 RLHF & DPO · M17 RL for reasoning & agents · M18 Inference & KV cache · M19 Speculative decoding · M20 Frontier architectures (looped transformers, diffusion LMs, ...) · M21 Evaluation & safety · M22 Running the cluster |
| Data | D01 Data lifecycle · D02 Sources & licensing · D03 Extraction & heuristic cleaning · D04 Deduplication · D05 Model-based filtering · D06 Code, math & multilingual · D07 Mixing & curriculum · D08 Synthetic data · D09 Long-context & mid-training data · D10 SFT data · D11 Preference data · D12 RL data & environments · D13 Eval data & decontamination · D14 Data infrastructure |

The full scope of each lesson is in [curriculum.json](curriculum.json).

## Labs

Each lab in `labs/<lab>/` has `exercise.py` (yours to fill in), `solution.py` (reference) and a README.

```bash
uv run pytest tests/labs/test_l03_attention.py                       # check the reference
LAB_TARGET=exercise uv run pytest tests/labs/test_l03_attention.py   # check your attempt
```

All lab tests run on a laptop CPU in under a minute each. Some labs (L17-L19) have optional longer runs on a GPU; [GPU_ACCESS.md](GPU_ACCESS.md) lists free GPU options and how to run the labs there.

## Repo layout

```
curriculum.json        lessons, labs, scope, order
CONTENT_SPEC.md        the format every lesson, quiz and lab follows
content/               lessons (Markdown + KaTeX + mermaid)
quizzes/               one JSON quiz per lesson
labs/                  hands-on labs; tests in tests/labs/
app/server.py          tiny stdlib server + Claude grading endpoint
web/                   the study app (no build step)
scripts/               validate_content.py, check_links.py
```

## Maintenance

```bash
uv run python scripts/validate_content.py     # every lesson and quiz follows CONTENT_SPEC.md
uv run python scripts/check_links.py          # every link and video still resolves
uv run pytest && uv run ruff check . && bun test web/logic.test.js
```

To add a lesson: add it to `curriculum.json`, write the Markdown and quiz per `CONTENT_SPEC.md`, run the validator.
