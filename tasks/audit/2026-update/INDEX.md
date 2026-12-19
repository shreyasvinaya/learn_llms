# 2026 update: index and completeness check · 2026-12-18

Inputs: the 38 per-lesson files in this folder, CROSS-LESSON.md, `git diff --stat` (79 files, +4,018 / -2,773 lines) and the three research digests. Counts are bullets in each audit file's "Added" and "Stale text fixed" sections. "Replaced" means a new question in place of an old one; "revised" means a changed prompt, option, answer or rubric; "expl" means a changed explanation only.

| Lesson | Items added | Stale fixes | Quiz changes | Open items |
|---|---|---|---|---|
| O01 | 15 | 6 | replaced q17; revised q11, q12 | K2-Horizon-32B: card text says 32B, HF metadata 35B |
| O02 | 15 | 11 | replaced q12, q13; expl q11 | No quiz question tests "One tool per stage" |
| O03 | 19 | 8 | revised q02, q13, q14, q15, q18 | None |
| D01 | 8 | 8 | revised q05, q18; expl q17 | None |
| D02 | 11 | 8 | replaced q04; revised q09; expl q07 | 2026 status of Common Pile v0.2, California AB 2013 and the In re OpenAI merits not checked; Common Crawl Opt-Out Registry not added (no word room) |
| D03 | 7 | 5 | replaced q02, q06 | None |
| D04 | 6 | 5 | replaced q11, q18 | None |
| D05 | 6 | 6 | rewrote q18; revised q11; expl q01 | None |
| D06 | 7 | 6 | replaced q11; revised q18, q15 | None |
| D07 | 11 | 7 | replaced q04, q11; revised q14 | None |
| D08 | 10 | 8 | replaced q06, q07; revised q09 | None |
| D09 | 5 | 7 | rewrote q18; revised q17 | None |
| D10 | 10 | 6 | replaced q15; expl q10, q12 | None |
| D11 | 5 | 5 | new q18 | None |
| D12 | 13 | 7 | new q18; expl q11 | None |
| D13 | 10 | 4 | replaced q14; revised q06 | None |
| D14 | 10 | 6 | replaced q05; expl q14 | None |
| M01 | 7 | 1 | revised q16, q17 | None |
| M02 | 9 | 9 | replaced q13; revised q16 | None |
| M03 | 9 | 5 | replaced q10 (mcq -> numeric); revised q15 | None |
| M04 | 7 | 4 | replaced q16; expl q06; ref answer q17 | No broad search for late-2026 norm/activation work; no quiz question now tests ReLU/GELU/SiLU |
| M05 | 8 | 5 | replaced q11, q16; ref answer q14 | No broad search for other 2026 tokenizer work |
| M06 | 5 | 2 | new q18; expl q17 | No broad search for other 2026 attention work |
| M07 | 5 | 1 | replaced q10 | CED paper does not name its baseline; no broad Jul-Dec sweep |
| M08 | 8 | 5 | replaced q10; revised q12; expl q02 | Beam: which layers use the length scaling is not stated; Nemotron 3 Ultra "after 20T" is implied, not stated |
| M09 | 9 | 8 | replaced q08; revised q10, q17 | No broad search for other 2026 attention work |
| M10 | 9 | 9 | replaced q08; revised q18; expl q10 | Granite 4.2 unties embeddings that 4.1 base ties (unexplained by IBM); difficulty mix 22/50/28% |
| M11 | 9 | 7 | replaced q03, q15; revised q17 | Step 3.5 Flash router freezing left out (word budget) |
| M12 | 20 | 10 | replaced q04; revised q18; q11 difficulty 2 -> 1 | No Jul-Dec sweep for missed pretraining items |
| M13 | 13 | 5 | replaced q15; expl q18, q06 | No sweep for pipeline / fault-tolerance papers; Ai2 post does not say "goodput" |
| M14 | 12 | 9 | replaced q03; revised q08; expl q05 | None |
| M15 | 12 | 4 | replaced q06; revised q16, q18 | About 420 words more than the committed (HEAD) lesson |
| M16 | 8 | 5 | replaced q04; expl q15, q18 | None |
| M17 | 25 | 7 | replaced q06; revised q15, q14 | Nemotron 3 Super date: closed by CROSS-LESSON (Mar 2026; report Apr 2026) |
| M18 | 12 | 6 | rewrote q10; revised q11, q16, q17 | None |
| M19 | 13 | 5 | replaced q14; revised q15, q18 | None |
| M20 | 8 | 4 | replaced q04; revised q16, q01 | "No lab has shipped a looped model above 30B" rests only on the sources found |
| M21 | 23 | 11 | replaced q05, q10; revised q04 | Research digest ARC-AGI-3 line (see below) |

Totals: 399 items added, 235 stale fixes, at least one quiz change in every lesson. All 38 quizzes have 18 questions and parse.

Validation (this pass, after all edits seen in the tree at 2026-12-18):
- `uv run --frozen python scripts/validate_content.py`: 38/38 OK.
- `uv run --frozen pytest -q`: 361 passed.

## Gaps found by the critic

Method. WebSearch was not available in this pass (the shared 200-call budget was used up before it started, as for most writers). In its place: the three research digests, the Hugging Face API (newest repos of 26 lab orgs and the trending text-generation list, both read on 2026-12-18), and direct fetches of primary pages. So "top 10" below is a judgment from those sources, not from a fresh web sweep.

Top 10 LLM-building developments of Sep-Dec 2026, and where the course covers them. All 10 are covered in the right lesson; nothing was added.

| # | Development (primary source) | Covered in |
|---|---|---|
| 1 | DeepSeek-V4.1-Flash, Sep 2026: CED (16B active in decode, 8B in prefill), CSA2 + FP4 KV at 890 B/token; DSec sandboxes; DeepInfer; 1017 and 1214 checkpoints | M07 (CED), M09, M18 (KV), M19, D12/M13 (DSec), O03 |
| 2 | Mistral Large 4 report, Oct 2026: "agentic penalty", attention surgery mid-pretraining, DSA conversion | M09, M14, M08, M10, M20, O03 |
| 3 | Microsoft MAI Base 2, 15 Oct 2026: Muon LR/WD scaling laws, 21% MFU, 89% goodput | M12 (laws, quiz q04), M13, O03 |
| 4 | Reflection Beam, weights Oct 2026, report Nov 2026: full data mix, AdamC, pairwise GRM in RL | D07, D11, M12, M04, M06, O01 |
| 5 | Kimi K3.1 Pro, Nov 2026: gated DSA in the global layers of a KDA hybrid | M09 |
| 6 | Thinking Machines: end-to-end NVFP4 recipe and Inkling 2 Small (Nov 2026); looped Inkling 2 Mini (Nov 2026) | M12, M18, M20, M11 |
| 7 | Qwen4-35B-A3B, Dec 2026: GDN + QSA block-sparse global layers, N-gram embedding | M09, M10, M11, O03 |
| 8 | MiniMax-M4 report, 7 Dec 2026: MSA2 in every layer from scratch; 28 RL experts merged by MOPD; mid-training 20% and RL 21% of pretraining compute | M09, M17, D01, O01, O02 |
| 9 | K2-Horizon (MBZUAI IFM), Sep 2026, report Nov 2026: fully open 32B dense and MoE, ~1.9T mid-training to 512K, dense beats MoE by 1.2-3.7 pts | M11, M12, M14, O01 (quiz q17), D01 |
| 10 | AI-written web text: 27.5% (Jun) -> 31.1% (Aug 2026) of filtered tokens | D01, D03, D05, D07, D08, D13, O03 |

Also covered: Thomson Reuters v. Ross, 3rd Cir., 29 Sep 2026 (D02); MiMo-V2.6 router freezing (M11, M17); vLLM v0.34 defaults (M18); Mistral 5 previews pretrained with NVIDIA (O01, O03); Vera Rubin NVL72 (M13).

Not covered (lower priority; candidates for a later pass, each needs its own primary-source check before it goes in a lesson):
- **LFM3** (Liquid AI, report arXiv 2612.00514 per the arch digest; HF repos from 2026-10-23): hardware-in-the-loop architecture search, conv + SWA + global attention, 22T tokens for 2B-class models. Fits M09 (sequence-mixer family) and M12 (tokens per parameter). M12 is over 7,000 words, so it was not added.
- **ZAYA1.5-8B-Diffusion** (Zyphra, HF 2026-12-09, card): self-speculative diffusion LM, 8.8B total / 1.3B active; one set of weights drafts 7 tokens by one-step masked diffusion and verifies autoregressively, 3.2 tokens per pass on Zyphra's prompts; Apache 2.0. Fits M19 or M20. M19 is at exactly 7,000 words. Card says the report is "to follow".
- **ERNIE 5.5 Flash** (Baidu; Base HF 2026-10-21, Preview HF 2026-11-23, card): 280B / 14B active MoE, context 128K -> 1M in mid-training, FP4 expert weights and a DSpark draft head. Fits M14 / M19 as one more data point.
- **Ternary Bonsai 2 / 2.5 27B** (PrismML, HF Sep and Nov 2026, card): ternary weights at 1.76 bits per weight on the Qwen3.8-27B architecture. Fits M18 quantization. Vendor claims only.
- **Step 5 Preview** (StepFun, HF 2026-09-20): 600B / 27B active, 1M context; the card gives no architecture or training detail.
- **LongCat-2.5** (Meituan, HF 2026-11-04): 1.6T / ~48B active, trained on domestic accelerators, W4A4 expert checkpoint. Fits M13 / M18.
- **Granite Switch 4.2 8B Preview** (IBM, card release date 17 Dec 2026): one checkpoint with a "Shadow Residual" adapter and 11 activation probes switched by control tokens. Fits M15 as a PEFT serving pattern.

Re-verified high-risk claims (all correct; no lesson or quiz edit needed):
1. D02, Thomson Reuters v. Ross: No. 25-2153, filed 29 Sep 2026, ROSS's tool "was not a generative AI", use "was not fair", quote "the market for licensing headnotes as text to train AI is rapidly developing", footnote 7 on the DOJ statement in In re OpenAI ("The concerns raised in that separate case do not apply here"). Source: https://www2.ca3.uscourts.gov/opinarch/252153p.pdf
2. M18 (text, quiz q10): vLLM v0.34.0 (16 Nov 2026) default `--block-size` 64 (was 16); `gpu_memory_utilization` defaults to 1.0 with the extensible KV cache, which sizes the cache from free memory. M19: v0.35.0 is 8 Dec 2026; v0.33 (v0.33.0rc3, 2 Nov 2026, the release) removed Medusa and the MLP speculator and added FLy. Sources: https://github.com/vllm-project/vllm/releases/tag/v0.34.0 , GitHub releases API.
3. M21 and O01, ARC-AGI-3 and METR: launch 25 Mar 2026 at 0.51%; GPT-6.3 Astra 83.0% standard / 100.0% provider adapter; Claude Fable 5.2 81.2% / 97.7%; Gemini 4 Carbon 65.1% / 99.1%; Muse Spark Open 0.1%. METR (20 Nov 2026): 40 h (95% CI 13-2,645 h), doubling every 3.61 months. Sources: https://arcprize.org/results , https://arcprize.org/blog/arc-agi-3-launch , https://metr.org/blog/2026-11-20-q4-2026-capability-update/
4. M12 quiz q04, MAI Base 2 laws: "LR* x WD* = 17.04 / steps" and "log LR* = -1.51 + 0.175 log TPP - 0.573 log steps"; 15 Oct 2026; 2.8T / 80B; 50T tokens; ~16k GB200 for 38 days; MFU 21%; goodput 89%. Source: https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/
5. O01 quiz q17 and D01 q05, K2-Horizon-32B: 22.9T at 8K; mid-training 1.1T (32K), 498B (128K), 110B (512K), 199B (512K); SFT 219B + 50B. So 1.907 / 25.076 = 7.6% is right. Source: https://huggingface.co/IFM/K2-Horizon-32B

## Open items for a human

- **7,000-word cap.** By the validator's word count (code blocks removed), 25 lessons are over 7,000. Six went over in this update (HEAD -> now): O01 6,162 -> 7,070; O02 6,138 -> 7,163; D08 6,132 -> 7,010; D11 6,934 -> 7,002; M10 6,416 -> 7,015; M16 6,820 -> 7,006. The largest: M09 7,750; M12 7,713; O03 7,680; M13 7,638; M14 7,596; M17 7,566; M15 7,484 (was 7,066 at HEAD). The validator checks only the minimum. Decide whether to run a trim pass or relax the cap.
- **D02 wording.** "The first federal appellate decision on AI training" (body) and "the first appellate AI-training fair use ruling" (Read more) are not stated in the opinion. They may be true; confirm with a source or soften to "a federal appellate decision".
- **research/frontier-2026-post-training-rl-eval.md, ARC-AGI-3 line (sec. 11).** It lists provider-adapter scores (GPT-6.3 Astra 100.00%, etc.) without saying so, and says "<1% to ~100%". The standard-harness top score is 83.0%. The lessons already use the right numbers; only the digest needs a fix (raised by M21, still open).
- **Search coverage.** The broad Jul-Dec 2026 web sweep did not run for M04-M09, M12, M13, M15, M20 or D02, and this critic pass could not search either. A follow-up with search budget should sweep at least: normalization and activations (M04), tokenizers (M05), attention (M06, M09), pipeline schedules and fault tolerance (M13), looped models above 30B (M20), and the D02 legal items.
- **Gaps above.** Decide whether LFM3, ZAYA1.5-8B-Diffusion and ERNIE 5.5 Flash earn a line each (each needs a word cut in a lesson that is already at or over the cap).
- **Date conventions** (from CROSS-LESSON): about 40 "Beam (Nov 2026)" mentions use the report date; Amazon Ergo (HF repo 2026-11-23, lessons say Dec 2026) and Muse Spark Open (HF repo 2026-09-15, lessons say 15 Oct 2026) were kept.
- **Quiz coverage.** No question tests activation functions (M04) or the open-source stack (O02). M10's difficulty mix is 22/50/28% against the spec's ~30/45/25%.
- **Small source mismatches left as published.** K2-Horizon-32B 32B (card text) vs 35B (HF metadata); Granite 4.2 untied vs Granite 4.1 base tied embeddings; Step 3.5 Flash 17.2T vs 17.6T tokens (lesson gives both).

## Gap-fill pass (2026-12-19)

A second pass covered lessons where the first writers ran few web searches (M04, M06, M07, D02, M09) and the 7 gaps above. Each lesson had a writer and an independent reviewer; nothing was reverted. Records are in the "Gap-fill" section of each lesson file.

- Added: LFM3 and ERNIE 5.5 Flash (M09), Granite Switch 4.2 and LongCat-2.5 (M11), Ternary Bonsai 2.5 (M18), ZAYA1.5-8B-Diffusion (M20), Step 5 Preview and LongCat-2.5 (O03), plus late-2026 items in M04 (squared-ReLU experts, GigaChat 4 residual warm-up), M06 (FlashAttention-4 head dims, sink vs gate), M07 and D02.
- A first gap-fill run lost its network connection after editing M04, M06, M07 and D02. The rerun checked each of those partial edits against its source and kept, fixed or undid it.
- Open: items whose source is only a model card waiting for a report (Ergo, ZAYA1.5, LongCat-2.5, Nemotron-Labs Cascade-3), and court items with only secondary sources (Raw Story v. OpenAI 2nd Cir., Kadrey v. Meta 17 Dec motion).
