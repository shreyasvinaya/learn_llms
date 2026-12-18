# Cross-lesson harmonization · 2026-12-18

Scope: content/**/*.md (38 lessons), quizzes/*.json, research/*.md. Input: the verified facts from the 38 lesson audits and the 3 research-digest audits. Method: group the facts by entity, grep every lesson, quiz and digest for each entity (rg -n), and settle disagreements in the primary source.

## Checked and already consistent (no edit)

- DeepSeek-V3: 671B / 37B, 14.8T tokens, 2,664K + 119K + 5K = 2,788K H800-hours, $5.576M at $2/h; R1 RL about $294K.
- DeepSeek-V3.2: DSA 2.1B + 943.7B tokens (lessons round to 944B / 945B / 946B total; all consistent), 1,827 environments, 85,000 prompts, post-training budget >10% of pretraining.
- DeepSeek-V4: Pro 1.6T / 49B on 33T, Flash 284B / 13B on 32T, CSA top-k 512 / 1,024, Muon update RMS 0.18, LR held then cosine to 10% near the end (M02, M12 and the arch digest agree with sec. 4.2.2 of the report), 4K -> 16K -> 64K -> 1M.
- DeepSeek-V4.1-Flash: 890 B/token, 45T tokens, report 17 Sep 2026; KV ratio vs Qwen3-32B (about 295x) agrees between M18, O03 and quizzes.
- Qwen3 / Qwen3-32B: 36T tokens, 119 languages, 151,669 tokens / 151,936 rows, 64 layers, 64 Q / 8 KV, 32.8B (32.76B), 256 KiB/token BF16 KV; OPD 74.4 at 1,800 GPU-h vs RL 67.6 at 17,920 GPU-h everywhere.
- Qwen3.5 / 3.6 / 3.8 / Qwen4: shapes, 1,048,576 context, reasoning_effort levels, report name ("On the Design of Qwen3.8-Next Architecture", model Qwen3.8-Flash-Next).
- Kimi K2 (1.04T / 32B, 15.5T) and Kimi K3 (2.8T / 104B, Jul 2026, 16 of 896 experts, 9 experts merged by MOPD).
- GLM-5: 744B / 40B, 28.5T = 27T + 1.55T, 80 layers (paper: "reduces its layer count to 80"; see open items for the HF config).
- Mistral Large 4: ~1T / 52B (49B without embeddings), 3,840 GB200, 45 days, 36% MFU; dates are "2026", "autumn 2026" or "Oct 2026", all compatible with the 6 Oct 2026 preview.
- MiniMax-M2, gpt-oss, Nemotron 3 Nano / Ultra, Llama 3 (15.6T, 38-43% MFU), SmolLM3 (11.2T; blog also says 11T; SFT 1.8B tokens x 4 epochs = ~8B), OLMo 2 32B (~6T pretraining, 6.6T total), Tülu 3 (939,344 / 271,409 paper vs 272,898 released, both labelled), DCLM-Baseline (3.8T paper, "about 4T" card), FineWeb / FineWeb-Edu, Chinchilla 20 tokens/param, H100 989 / 1,979 TFLOP/s, 16 bytes/param for mixed-precision AdamW (12 with Muon or BF16 moments, 14 per checkpoint), GRPO advantage, MOPD definition.
- O02 budget table and code recomputed: 2.02M main-run H100-hours, ~2.6M total, ~$5.3M, 77% main run; 1B run 85-420 GPU-hours; 7B run ~29.5K.
- DeepSeek-V4 effort modes: M15, M17, quiz M17 and O01 already say the 8K / 128K / 384K windows are evaluation windows.
- Known open items from per-lesson audits that were already fixed by their owners: Kimi K3 "four stages" (research/frontier-2026-data.md now says four-stage curriculum, two of them in cooldown).

## Harmonized (file, old -> new, source)

- content/core/O03-frontier-tech-reports.md (2 places): DeepSeek-V4 Non-think/High/Max "with context windows 8K/128K/384K" -> "evaluated with ..." (they are evaluation windows; the report gives no RL window sizes). https://arxiv.org/abs/2606.19348
- content/modeling/M01-math-toolkit.md: Qi et al. quote "virtually eliminates" -> "effectively eliminates" (abstract wording). https://arxiv.org/abs/2510.26788
- content/data/D02-sources-licensing.md (table + text): Common Corpus "per-document license field" / "license field on every document" -> "license metadata for most documents" / 'source and license metadata for "the vast majority of the corpus"'. https://arxiv.org/abs/2506.01732
- research/frontier-2026-post-training-rl-eval.md (release timeline, sec. 1): Kimi K2.5 2026-02-02 -> 2026-01-27 (report 2026-02-02) (https://siliconangle.com/2026/01/27/moonshot-ai-releases-open-source-kimi-k2-5-model-1t-parameters/); GLM-5 2026-02-17 -> 2026-02-11 (report 2026-02-17), row moved into date order (SCMP/Caixin launch coverage, arXiv 2602.15763 v1 17 Feb); Gemma 4 2026-07-02 -> 2026-04-02 (report 2026-07-02), row moved (https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/); Miles v0.1 2026-09-08 -> 2026-08 (report 2026-09-08), also in sec. 5 bullet (README news, https://github.com/radixark/miles). These now agree with M15, M17, O01, O03.
- Kimi K2.5 release month (released 27 Jan 2026, report arXiv 2602.02276 on 2 Feb): research/frontier-2026-architecture-pretraining-inference.md sec 4.3 "(Feb 2026)" -> "(Jan 2026; report Feb 2026)"; research/frontier-2026-data.md same; content/modeling/M17 line ~289 "(February 2026)" -> "(January 2026)"; content/core/O03 "(February 2026)" -> "(January 2026; report February 2026)". Now agrees with O01 and M15. Source: https://siliconangle.com/2026/01/27/moonshot-ai-releases-open-source-kimi-k2-5-model-1t-parameters/ , https://arxiv.org/abs/2602.02276
- research/frontier-2026-data.md: "Gemma 4 (Jul 2026)" -> "(Apr 2026; report Jul 2026)". Source: https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/ , https://arxiv.org/abs/2607.02770
- Muse Glimmer 30B date: model card says "Model Release Date: August 2026"; arXiv 2610.24628 v1 17 Oct 2026 (v3 23 Oct). Lessons mixed "Oct 2026" (as the model date) with M20's "Aug 2026". Changed the model date to Aug 2026 (adding "report Oct 2026" where the line cites the report) in O01, O02 (2 places), O03, quizzes/O03.json q-prompt, M07 (2), M08, M09 (2), M10, M12 (2), research/frontier-2026-architecture-pretraining-inference.md sec 7.2. Sources: https://huggingface.co/meta-models/Muse-Glimmer-30B , https://arxiv.org/abs/2610.24628
- OLMo 2 z-loss weight (M10 said "1e-4 text / 1e-5 table, tunable"; M12 and quiz M12 said 1e-5): settled in the paper and the released config. Paper Table 1 = 1e-5, Sec. 3.3.3 = 1e-4; official config OLMo2-7B-stage1.yaml has auxiliary_loss_multiplier: 1e-5. M10 now adds "the released training configs use 1e-5"; M12 now adds "(Table 1 and its released configs; Sec. 3.3.3 writes 1e-4)". Quiz M12 (1e-5) kept. Sources: https://arxiv.org/abs/2501.00656 , https://raw.githubusercontent.com/allenai/OLMo/main/configs/official-1124/OLMo2-7B-stage1.yaml
- Nemotron 3 Super date: released 11 Mar 2026 ("Nemotron 3 Super is live now", NVIDIA blog); report arXiv 2604.12374 is 14 Apr 2026. D10, M15, M17 said March; M01, M11 (3), M12 (2), M18, M19 (2), O03 (2), research/frontier-2026-data.md said April as the model date. Changed to "Mar 2026" (with "report Apr 2026" where the line cites the report). Sources: https://developer.nvidia.com/blog/introducing-nemotron-3-super-an-open-hybrid-mamba-transformer-moe-for-agentic-reasoning/ , https://arxiv.org/abs/2604.12374
- DeepSeek-R1 RL prompt total: research/frontier-2026-data.md said "about 154K"; D01 and D12 say "about 146K (Table 4)". Table 4 sums to 146K; the text adds "8K bug fixing problems" next to the 17K code problems. Research digest now says "about 146K prompts in Table 4, or about 154K if the 8K bug-fixing problems are counted on top". Source: https://arxiv.org/abs/2501.12948 (v2)
- content/core/O02-capstone-blueprint.md starter config: rope_theta=1_000_000 at seq_len=4096 -> rope_theta=500_000 with comment "for 4K pretraining; raise it (ABF) or use YaRN when extending (M08, M10)". Reason: M10's decision list recommends theta 500,000 for 4k-8k pretraining, and 1M is Qwen3's value after its long-context stage (Qwen3 raised the base 10,000 -> 1,000,000 in S3). Sources: https://arxiv.org/abs/2505.09388 , https://arxiv.org/abs/2407.21783
- Token budget for the 30-40B capstone: data lessons said 10-20T, D14 and quiz D03 said "needs 15-20T", M12 says 5-15T realistic, O02 plans 10-15T and works the budget at 15T. Harmonized to the O02 plan: D14 blockquote "needs 15-20T" -> "needs 10-20T (O02 plans 15T)"; quizzes/D03.json (3 places) "15-20T" -> "10-20T"; O01 "10-20T is a sensible target (O02)" -> "10-20T is a sensible range; the O02 capstone plans 15T"; D01 "(O02 makes the final choice)" -> "(O02 makes the final choice: 15T)". M12's 5-15T kept (it is a description of what 32B-class models use, and includes 15T).
- Curriculum order check (O03 order 2 before O02 order 3; O02 prereq O03): O01 already lists "O03 ... then O02" in its stream table and study order. O02 never named O03; added one pointer in "Open recipes to study closely": "O03 surveys the same reports and what changed in 2025-2026; here, the 'steal this' column is what you should copy." O03 refers forward to O02 as the plan (consistent).
- research/frontier-2026-post-training-rl-eval.md timeline: GLM-4.5 "2025-08-08" -> "2025-07-28 (report 2025-08-08)" (launch coverage: Bloomberg/Digitimes 28 Jul 2025; arXiv 2508.06471); gpt-oss "2025-08-08" -> "2025-08-05 (report 2025-08-08)" (M18 audit: released 5 Aug 2025; https://arxiv.org/abs/2508.10925).
- GLM-4.5 month: O03 and research/frontier-2026-data.md said August 2025 (report date); M19 and research arch digest say Jul 2025. O03 -> "(July 2025; report August 2025)", data digest -> "(Jul 2025; report Aug 2025)".
- OLMo 3 month: released 20 Nov 2025 (https://allenai.org/blog/olmo3), report arXiv 2512.13961 in Dec. Most lessons say Nov 2025 or Nov-Dec 2025; changed the "Dec 2025" model dates to Nov 2025 in M16 (2), O03 table row, research arch digest sec 6.4 ("Nov 2025; report Dec 2025").
- research/frontier-2026-architecture-pretraining-inference.md: "could not read architecture text from the Gemini 4 Argon PDF, so I record nothing" -> the card page says "a large scale sparse mixture-of-experts (MoE)", trained on TPUs, published 13 Oct 2026. Now agrees with O01. https://deepmind.google/models/model-cards/gemini-4-argon/
- research/frontier-2026-architecture-pretraining-inference.md sec 6.4: "Dolma 3 about 5.9T tokens" -> "Dolma 3 Mix about 5.9T tokens (the 32B run stopped at 5.5T)", matching O01/O02/O03/M12/D01. https://arxiv.org/abs/2512.13961

## Curriculum order (O03 before O02)

curriculum.json: O03 is core order 2 (prereqs M21, D14) and O02 is core order 3 (prereq O03). O01's stream table and "Suggested study order" already say "O03 ..., then O02". O03 refers to O02 as the plan that comes after it. O02 had no reference to O03; one pointer was added (see above). README.md is not in this scope (tasks/todo.md tracks the 37 -> 38 lesson update).

## Validation

`uv run --frozen python scripts/validate_content.py`: 38/38 OK after all edits. All 38 quiz JSON files parse.

## Still open

- GLM-5 layer count: the paper says 80 layers; the HF config (zai-org/GLM-5) has num_hidden_layers 78 (per the M09 audit). Lessons use the paper's 80. A human can check whether the config excludes some layers (for example MTP or dense layers counted differently).
- Qwen3 date labels: 15 places say "May 2025" (report, 14 May) and 5 say "Apr 2025" (weights, 29 Apr). Both are true for different events; left as is.
- Qwen3.5 day: HF card 16 Feb 2026, launch blog 17 Feb 2026. Lessons use the month only; the R-POST timeline keeps the blog date.
- Qwen4-35B-A3B day: HF card 3 Dec vs Qwen4 repo 4 Dec 2026. Lessons use the month only.
- Qwen4 native context: config max_position_embeddings 1,048,576, README "1,000,000 tokens". Lessons use 1,048,576.
- DCLM-Baseline size: paper 3.8T, dataset card 4T. D02 says "about 4T", D05 says 3.8T; both are within rounding and kept.
- Nemotron 3 Nano has two arXiv papers: 2512.20848 (Nano report, 23 Dec 2025) and 2512.20856 (Nemotron 3 family white paper, 24 Dec 2025). Lessons cite 2512.20848; the R-POST timeline row links the white paper with the label "Nemotron 3 (Nano 30B-A3B)". Both are real.
- Lab files are out of scope: labs/l06 README cites Leviathan et al. 2023 (ICML year) while M19 uses 2022 (arXiv year); labs/l02_bpe solution default `allowed_special=True` vs the M05 advice (from the M05 audit).
- O02 now recommends rope_theta 500,000 for 4K pretraining (M10's value). Lab L12 (labs/l12_sizing) has no RoPE setting, so no lab change is needed.
- Token budget wording still varies by purpose: data lessons say 10-20T (supply planning), M12 says 5-15T (what 32B-class models use), O02 plans 10-15T and works at 15T. All three now point to or include 15T.
