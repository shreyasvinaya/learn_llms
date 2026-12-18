# R-ARCH audit · 2026-12-18

File: `research/frontier-2026-architecture-pretraining-inference.md`

## Checked

- First review: 52 claims (facts and numbers for about 45 models and papers). Second review: all 9 edits from the first review, plus 9 "verified" claims re-read in the primary source.
- Areas: facts and numbers (yes), math (recomputed 3,840 x 45 days x 24 h = 4.15M GPU-hours; 19T to 20.6T = 1.6T tokens; 69 + 24 = 93 layers), code (none in this file), quiz (none for this file; grep of `content/` and `quizzes/` found no text that the edits contradict), links (yes).
- Second-review spot checks, each read in the PDF or page: DeepSeek-V4 architecture table, Muon setup, LR, batch, and 1M-context efficiency (2606.19348 sec 4.2); DeepSeek-V4.1-Flash 552B, 16B/8B, 890 B/token, 1/4, 1/8, 45T (2609.19969); Kimi K3 2.78T/104.2B, 69 KDA + 24 MLA, 896/16/2, latent 3584, 8K->64K and 256K->1M (2607.24653); Qwen3.8-Flash-Next 125B/6B + 51B, 8 of 14, 2.6 points, 1/9 FLOPs, 7.6x/4.9x, batch ramp 18.8%, FlashQLA, NoPE (Qwen4 repo tech_report.pdf); GLM-5 744B/40B, 28.5T, 32K (1T) / 128K (500B) / 200K (50B) (2602.15763); MiniMax-M2 SWA ablation tables 2 and 3, 19.9T + 9.3T, 8K->32K->192K (2605.26494); Nemotron 3 Super 88 layers, 512 top-22, latent 1024, MTP 3.45 at draft length 7, 34B + 17B long-context tokens (2604.12374); Olmo 3 56 days, 1024 H100, $2.75M, 21 days on 224 GPUs (2512.13961); Muse Glimmer 29.6B, 52 layers, 6656, 19,968, window 2048, vocab 202,048, KD 95% then CE 5%, under 20 GB, DFlash 5 layers block 16 (2610.24628).
- Links: `scripts/check_links.py` on the file after all edits: 76 links, 0 failed, 0 blocked. Every model or paper item has a primary-source link. Summary sections (12, 14, 15) point back to items that have links.

## Changed

- 2.4 DeepSeek-V3.2: "1,827 environments" -> "1,827 synthesized general-agent environments". The report says an environment-synthesis agent made them and they hold the 4,417 general-agent tasks. https://arxiv.org/abs/2512.02556
- 2.6 Engram: "scaled to 27B parameters" -> "an Engram-27B model (26.7B total parameters) beats an iso-parameter, iso-FLOPs MoE-27B baseline". 27B is the size of the whole model, not of the memory table. https://arxiv.org/abs/2601.07372
- 2.7 DeepSeek-V4 infra: the mega-kernel is open-sourced as MegaMoE2 in DeepGEMM. The 1.50-1.73x speedup is over strong non-fused baselines for general inference, and up to 1.96x for RL rollouts. https://arxiv.org/abs/2606.19348
- 2.8 Multi-layer Indexer: added the date (v1, 2 Nov 2026). The 14.5% is against IndexCache alone at equal retention, not against the unmodified model. Added the 1.32x speedup over the unmodified model at 128K. https://arxiv.org/abs/2611.03768
- 4.5 Kimi K3: "block-wise FP8 activations in pretraining" -> "most stored activations kept in block-wise FP8 (with offload) to save memory". Sec 5.2.2 describes a storage policy for saved activations, not FP8 compute. https://arxiv.org/abs/2607.24653
- 6.5 Mistral Large 4: "about 3,800 GB200" -> "3,840 GB200 (report; card says about 3,800) for 45 days, about 4.15M GPU-hours, 36% MFU". https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/assets/technical_report.pdf
- 6.6 Nemotron 3 Super: MXFP8 is now described as an ablation (promoted at 19T tokens, ran to 20.6T, loss better, accuracy not). The final model is NVFP4 for the whole run. https://arxiv.org/abs/2604.12374
- 8 Claude system cards: the list is now "(2026, e.g. Opus 4.6, Opus 5, Sonnet 5.5, Haiku 5.5)". See the adjustment below. https://www.anthropic.com/news/claude-haiku-5-5
- 15 Mistral Large 4 serving: added optimized decode context parallelism (+51% decode interactivity), the adapted DSpark drafter trained on 70B tokens (+90% vs no speculation, +15% vs EAGLE-3 at 8 concurrent requests), and NVFP4 routed experts on 4x GB300. Same report as above.

## Reverted or adjusted by second review

- Claude cards (adjusted): the first review dropped Haiku 5.5 because it could not find the model. Haiku 5.5 is real: Anthropic announced it on 7 Oct 2026, and the announcement links a Haiku 5.5 System Card. I put it back in the "e.g." list. https://www.anthropic.com/news/claude-haiku-5-5
- 3.5 Qwen3.8-Flash-Next (new precision fix, a "verified" claim): "Stable at 4x the optimal LR in stress tests without QK-clip or SwiGLU-clip" mixed up two claims. The report says the new recipe stays stable at 4x the optimal LR in stress tests, while the previous structure spikes. Separately, it says the full-scale run had no loss spike without QK-clip or SwiGLU-clip. The text now gives the two claims apart. https://github.com/QwenLM/Qwen4/blob/main/tech_report.pdf
- No reverts. The other 8 first-review edits match the primary sources word for word.

## Open items

- The Mistral Large 4 HF card gives "49 billion active parameters" in one sentence and "~52B active" in another. The tech report says 52B, and the digest uses 52B. This needs no change, but a reader of the card can see a mismatch.
- The first review's open items are still open: the month labels for DeepSeek-V3.1, Qwen3-Next and Kimi K2 Thinking were not re-read in a primary source. The "Next Olmo (72.6B MoE)" line has only secondary sources, and the digest already says so.
