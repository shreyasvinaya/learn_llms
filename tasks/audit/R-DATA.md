# R-DATA audit · 2026-12-18

File: `research/frontier-2026-data.md`.

## Checked

About 70 claims across two passes. The first pass checked about 50 claims and made 15 fixes. The second review checked every line of the diff again in the primary sources and spot-checked 12 high-risk claims that the first pass marked "verified".

- Facts, from full text: DeepSeek-R1 (Table of RL prompts, App. D.1 decontamination, OpenAI-generated text in the crawl), DeepSeek-V3.1-Base card (630B / 209B), DeepSeek-V3.2 (Table 1: 24,667 / 50,275 / 4,417 / 5,908; 2.1B + 943.7B tokens; >10% RL compute; 8 SWE languages), DeepSeek-V4 (Sec 4.1 and 4.2.2), DeepSeek-V4.1-Flash (Sec 4.1), Qwen3 (3,995 pairs, 70.1 -> 85.1 in 170 steps, 1,800 vs 17,920 GPU hours, 75/25 length mix), Qwen3.5-Omni, Qwen3.8-Omni, Qwen3.8-Next, Kimi K2 (SimpleQA table, 400B + 60B, 20,000+ tools, 10,000+ sandboxes), Kimi K2.5 (500B -> 200B), Kimi K3 (Sec 3.4, nine experts), GLM-5 (27T, 28.5T, 744B, 1T / 500B / 50B, DSA 20B), MiniMax-M2 (29.2T = 19.9T + 9.3T, M2 to M2.7 scope), Nemotron 3 Nano (25T, 23.5T + 1.5T, 94%, CC-v2.1 2.1T / 110 snapshots / 9 languages / 10.6%, 428B, 31.7B, 121B, 20/1/79, 18M SFT, every RL task count), Nemotron 3 Super (25T, NVFP4), Ultra (20T, MOPD), Nemotron 3.5 (+9.82), OLMo 3 (mix table, dedup funnel, 238M -> 108M PDFs, CraneMath, TinyMATH, DROP 60,000, 56 days on 1,024 H100s), Gemma 3 (256 sampled logits), Gemma 4 (audio models, 3.8B active, January 2025 cutoff), Magistral (Table 1, 35K code), Ministral 3 (1-3T tokens), Common Corpus (licence metadata), Bartz v. Anthropic (final-approval order), EU template FAQ, OpenEnv governance post.
- Math: the R1 prompt total (about 154K), the V3.2 task total (85,267, about 85K), the GLM-5 gap (27T + 1.55T = 28.55T, about 28.5T), the M2 decay share (9.3 / 29.2 = 32%), the Qwen3.5-Omni split (4.29T, "about 4T"), the Qwen3.8-Omni split (2.6T against the stated 2.5T).
- Code and quiz: this file has no code or quiz. A grep of lessons and quizzes found no text that contradicts the edits, except one lesson row (see Open items).
- Links: `scripts/check_links.py` gives 77 links, 0 failed, 0 blocked. Every item still has a primary-source link.

## Changed

Changes from the first pass that the second review kept:

- DeepSeek-R1: "the first frontier report" to give a prompt budget by domain changed to "a frontier report". The source does not support a priority claim. https://arxiv.org/abs/2501.12948
- DeepSeek-V4: dated Apr 2026. The 1T-token dense-attention warm-up applies to Flash only; Pro "starts with a longer stage of dense attention". https://arxiv.org/abs/2606.19348 (Sec 4.2.2)
- DeepSeek-V4.1-Flash: "composition not given" replaced with the facts from Sec 4.1: 7:1 text-only to multimodal token ratio, filter of low-information model-generated and machine-translated text ("implicit duplication"), SmolVLM scoring, 196B Engram parameters. https://arxiv.org/abs/2609.19969
- Qwen3.8-Omni renamed Qwen3.8-Omni-Flash, with its general-stage split by modality, 256K -> 1M context and about 250K vocabulary. https://arxiv.org/abs/2609.25611
- Qwen3.8-Next architecture paper added (125B / 6B active + 51B n-gram parameters, 1/3 the tokens of the 397B-A17B model). Section 14 updated. https://arxiv.org/abs/2608.30320
- Kimi K3: context schedule is a four-stage curriculum in total (8K -> 64K in pretraining, 256K -> 1M in cooldown), not four cooldown stages. Tool-call quote corrected. https://arxiv.org/abs/2607.24653 (Sec 3.4)
- GLM-5: 28.5T is the total "for all the training stages" of the base model, so it agrees with 27T + mid-training. 744B parameters added. https://arxiv.org/abs/2602.15763
- Gemma 4: audio is for E2B, E4B and 12B; 26B-A4B has 3.8B active. Gemma 3 note changed from "top-k logits" to "256 logits sampled per token, weighted by teacher probabilities". https://arxiv.org/abs/2607.02770 and https://arxiv.org/abs/2503.19786
- Magistral: math RL data 699K -> 501K -> 38K, code 35K. https://arxiv.org/abs/2506.10910 (Table 1)
- Ministral 3: trained on "between 1 and 3 trillion tokens". https://arxiv.org/abs/2601.08584
- Common Corpus: "per-document licence field" softened to licence metadata for "the vast majority of the corpus". https://arxiv.org/abs/2506.01732
- EU AI Act: added the Commission FAQ, which names Art. 53(1)(d), enforcement from 2 Aug 2026 and the 2 Aug 2027 deadline. https://digital-strategy.ec.europa.eu/en/faqs/template-general-purpose-ai-model-providers-summarise-their-training-content
- Bartz v. Anthropic: court order added; $1.5B, 482,460 works, about $3,000 per work less costs and fees, destruction of LibGen / PiLiMi files, final approval dated 20 Jul 2026 (Judge Martínez-Olguín). https://storage.courtlistener.com/recap/gov.uscourts.cand.434709/gov.uscourts.cand.434709.680.0_5.pdf
- Section 4 closed-lab filter sentence made exact for each card; OLMo 3 classifier positives listed in full; V4.1-Flash filter added.
- OpenEnv: committee governance from 8 Jun 2026 now has its source (members include Meta-PyTorch, Hugging Face, Microsoft, NVIDIA). NeMo Gym narrowed to "used for Nemotron 3 Nano RL". https://huggingface.co/blog/openenv-agentic-rl and https://arxiv.org/abs/2512.20848
- Section 12: R1 decontamination filled in from App. D.1 (10-gram match, about six million math texts removed). https://arxiv.org/abs/2501.12948
- Section 14: MiniMax line notes that the M2-series report covers M2 through M2.7 and its pretraining numbers are for M2. https://arxiv.org/abs/2605.26494

## Reverted or adjusted by second review

- Adjusted: DeepSeek-R1 decontamination (section 12). The first pass wrote "applies the same filter to SFT and RL prompts". App. D.1 says only that "mathematical SFT data and RL training prompts were sourced exclusively from pre-2023 competitions and underwent the same n-gram filtering protocol". Now: "applies the same n-gram filter to its math SFT data and RL prompts (taken only from pre-2023 competitions)". https://arxiv.org/abs/2501.12948
- Adjusted: Qwen3.8-Omni-Flash. The paper says "approximately 2.5 trillion tokens", but its listed parts (1.1 + 0.7 + 0.35 + 0.15 + 0.3) sum to 2.6T. The text now quotes the paper and notes the mismatch. https://arxiv.org/abs/2609.25611
- Reverted: none. All other first-pass changes match the primary sources.

## Open items

- `content/data/D02-sources-licensing.md` line 188 still says Common Corpus has a "per-document license field". The paper says licence metadata covers "the vast majority of the corpus". The D02 owner should soften it. (Not my file.)
- The June 2025 Bartz fair-use ruling (Judge Alsup) is supported here only by Bloomberg Law coverage, so it stays marked "reported by Bloomberg Law". The final-approval order refers to it but does not restate the holding.
- No Qwen3.6 technical report and no Mistral Large 3 technical report were found. Both stay marked "no primary source found".
