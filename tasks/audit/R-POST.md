# R-POST audit · 2026-12-18

File: `research/frontier-2026-post-training-rl-eval.md`

## Checked

- First review: about 60 claims (facts and numbers for 2025-2026 models, papers, system cards and benchmarks). Second review: all 17 edits from the first review, plus 14 "verified" claims re-read in the primary source.
- Areas: facts and numbers (yes), math (recomputed the K3 budget example: 1.5 x 6,000 = 9,000 < 9,500, so reward -1), code (none in this file), quiz (none for this file; grep of `content/`, `quizzes/` and `labs/` for the changed wording), links (yes).
- Second-review spot checks, each read in the primary source: DeepSeek-V4 abstract, GRM wording, ">10 teachers", "closely aligned" GRPO, Pro-Max table (SWE-V 80.6, BrowseComp 83.4, TB2.0 67.9), "3 to 6 months", Max system prompt (2606.19348); DeepSeek changelog dates, "GA release" wording, low/high/max, no R2 or V4.1-Pro; Kimi K2.5 BrowseComp 60.6/74.9/78.4, WideSearch 72.7 -> 79.0, 4.5x (2602.02276); Kimi K3 "follows the algorithm in Kimi K2.5", per-token regularization, MXFP4/MXFP8 from SFT, shared rollout/training quantization, tau x b0 rule, "no clear advantage" for top-k, ~2.5x (2607.24653); DeepSeek-V3.2 task table, >10% RL budget, 1,800+/85,000 (2512.02556); Claude Opus 5.5 card table (89.9, 93.9, 66.4, HLE 64.4/67.7, OSWorld 81.8/48.7), June 2026 cutoff, 0.4% vs 36%, "Common reward hacks include"; GPT-5.6 preview (Sol/Terra/Luna, severity-3, 1.3% vs 0.4%, High bio/chem + cyber); GPT-6 Astra (first Critical cyber, no steganographic CoT); Gemini 3.1 Pro card scores and cyber alert threshold; Thinking Machines OPD (Table 21 numbers, 150 steps, 9-30x, IFEval 85/45/79/83, discount 0, Qwen3.5-9B recipes); METR TH1.1 (170 -> 228 tasks, Inspect, 88.6 vs 108.9 days, GPT-5 214 min); Qwen3.8-27B card; Qwen3.5 card and blog; arXiv metadata for 2610.38095, 2606.15007, 2609.08368, 2607.13399, 2604.00626, 2601.11868, 2612.02221, 2612.00274.
- Links: `scripts/check_links.py` on the file after all edits: 74 links, 0 failed, 0 blocked. Every item has a primary-source link.

## Changed

- Timeline: Qwen3.5 date 2026-02 -> 2026-02-17; blog wording "million-scale agent scaffolds and environments" (the "million-agent environments" phrase is on the HF card, which section 8.1 cites). https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894
- Timeline: new rows for Qwen3.6 (April 2026), Qwen4-Max (2026-11-16, 2.4T total / 71B active, API only) and Qwen4-35B-A3B. https://huggingface.co/Qwen/Qwen3.6-35B-A3B , https://www.alibabacloud.com/press-room/alibaba-unveils-qwen4-max , https://huggingface.co/Qwen/Qwen4-35B-A3B
- 3.4 Gemma 3: post-training is distillation plus "a RL finetuning phase based on improved versions of BOND, WARM, and WARP"; Gemma 4 guidance reworded to match. https://arxiv.org/abs/2503.19786
- 4.1: Qwen3.5 removed from the list of "2026 open reports" (no text technical report exists). https://arxiv.org/abs/2604.15804
- 4.1 DeepSeek-V4: real quote "dispense with these conventional scalar-based reward models" and "the actor network natively functions as the GRM". https://arxiv.org/abs/2606.19348
- 5.1 Kimi: K2.5 objective "departs from" K1.5 (not "derived from"); K3 "follows the algorithm in Kimi K2.5". https://arxiv.org/abs/2602.02276 , https://arxiv.org/abs/2607.24653
- 5.2 TIS: "8-bit rollouts" -> "quantized rollouts" (no bit width on the page). https://neurips.cc/virtual/2025/124259
- 5.2 FP16: quote -> "effectively eliminates this mismatch" (exact abstract). https://arxiv.org/abs/2510.26788
- 5.3 Toggle: budget phase only above an accuracy threshold; 25-30% result is on Kimi K2 Thinking. https://arxiv.org/abs/2602.02276
- 5.3 V3.2-Speciale: quote -> "remains significantly inferior to that of Gemini-3.0-Pro". https://arxiv.org/abs/2512.02556
- 8.1 V3.2: pass@100 filter applies to synthesized general-agent tasks (1,827 environments remain). https://arxiv.org/abs/2512.02556
- 10.1/10.2: Qwen4-35B-A3B effort levels; Qwen3.5 -> 3.6 -> 3.8 -> 4 thinking-history arc; Thinking-2507 card ("supports only thinking mode"). https://huggingface.co/Qwen/Qwen3-235B-A22B-Thinking-2507
- 11: Olmo paper model name -> "Olmo-3.1-32B" (abstract). https://arxiv.org/abs/2612.02221
- 12.1 Opus 5.5: "most common hack" -> "first of the common reward hacks listed" (the card does not rank them). https://www-cdn.anthropic.com/fc1b44717c85dc068bc6ba5024219938094694bd/Claude%20Opus%205.5%20System%20Card.pdf
- 13: Qwen4 and MiniMax-M3 moved from "no primary source" to "exists, no post-training details"; Qwen3.6 bullet rewritten with its own cards. https://huggingface.co/MiniMaxAI/MiniMax-M3
- 14 item 4 and 10.2 O03 note: Qwen4 added to the effort-level list.

## Reverted or adjusted by second review

- Nemotron 3 Super SFT (adjusted, partly reverted): the first review said the blog does not say the 7M SFT samples come from the 40M pool. It does: "They're drawn from a broader post-training corpus of 40 million samples" and "(about 7 million used directly for SFT)". The original "taken from" was right. The text now quotes "drawn from a broader post-training corpus of 40 million samples", and the M15 note says "about 7M SFT samples drawn from a 40M-sample post-training corpus". https://developer.nvidia.com/blog/introducing-nemotron-3-super-an-open-hybrid-mamba-transformer-moe-for-agentic-reasoning/
- DeepSeek-V4 8K / 128K / 384K (new fix; the first review marked it "verified"): section 5.3 and section 14 item 4 said these are the RL context windows per mode. The report says each mode gets "distinct length penalties and context windows during RL training" but gives no RL window sizes; 8K / 128K / 384K are the evaluation context windows (sec 4.3). Both places now say so. https://arxiv.org/abs/2606.19348
- Qwen4-35B-A3B (adjusted): date 2026-12 -> 2026-12-04 from the Qwen4 GitHub repo news line, with the repo added as a source. Section 13 said "I found no Qwen4 technical report"; the repo holds a `tech_report.pdf`, but it is the Qwen3.8-Next architecture report (Aug 2026). The text now says that, so a reader does not take it for a Qwen4 post-training report. https://github.com/QwenLM/Qwen4
- No other reverts. The other first-review edits match the primary sources.

## Open items

- The first review's cross-lesson fact "Non-think/High/Max contexts 8K/128K/384K" for DeepSeek-V4 is wrong as RL contexts; they are evaluation contexts. M15, M17, O01 and O03 audits already fixed their lessons; any later user of that fact should say "evaluation context".
- `content/modeling/M01-math-toolkit.md` line 334 still quotes the FP16 paper as "virtually eliminates" the mismatch. The abstract says "effectively eliminates this mismatch". Not my file; the M01 owner should fix it.
- Still open from the first review: METR Nov 20, 2026 update (secondary only, marked so); Kimi K2 Thinking month (2025-11) not on its HF card; Kimi K3 sec 5.3.2 sandbox text not read in full; the 2606.19348 ID vs its 26 April 2026 v1 date (arXiv metadata confirms 2026-04-26; the ID is as arXiv serves it).
