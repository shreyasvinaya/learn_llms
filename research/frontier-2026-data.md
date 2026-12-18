# Frontier data digest, December 2026

A checked digest of data practice for pretraining, mid-training and post-training as of 2026-12-18. It feeds updates to lessons D01-D14, O03 and O02.

Rules used here:

- Every fact below was read in the linked primary source (arXiv paper, official tech report, model card, official blog, dataset card or official repo) during this research pass. Numbers are copied, not estimated.
- "Not disclosed" means the primary source was read and does not give the number. "No primary source found" means a search found only secondary coverage; the item is not described.
- Each item: what it is, key numbers, why it matters, source, and **Update lessons** with the concrete change.

---

## 1. What the 2025-2026 frontier reports disclose about data

### 1.1 DeepSeek line

**DeepSeek-R1 (Nature 2025; arXiv v2 2026).** RL prompt set by domain: math 26K, code 17K competition problems plus 8K bug-fixing problems, STEM 22K, logic 15K, general 66K. The paper says some web pages in the base-model crawl "contain a significant number of OpenAI-model-generated answers", and that the pre-training cooldown used only naturally occurring crawled data (no intentional OpenAI synthetic data).
Why it matters: a frontier report that gives an RLVR prompt budget by domain (about 146K prompts in Table 4, or about 154K if the 8K bug-fixing problems are counted on top) and admits that web crawls now contain model outputs.
Source: https://arxiv.org/abs/2501.12948
**Update lessons: D12** add the R1 prompt table as the reference RL prompt budget. **D03/D05** add "AI-generated text already in the crawl" as a filtering concern.

**DeepSeek-V3.1-Base (Aug 2025).** Long-context extension was scaled up: the 32K phase grew 10x to 630B tokens and the 128K phase grew 3.3x to 209B tokens. Trained with the UE8M0 FP8 scale format.
Why it matters: about 840B tokens of long-context continued pretraining, far more than the "a few billion tokens is enough" lore.
Source: https://huggingface.co/deepseek-ai/DeepSeek-V3.1-Base
**Update lessons: D09** add V3.1 as a data point for long-context token budgets (630B at 32K, 209B at 128K).

**DeepSeek-V3.2 (Dec 2025).** DeepSeek Sparse Attention added by continued training: dense warm-up of the indexer for 2.1B tokens (1,000 steps x 16 x 128K), then sparse training for 943.7B tokens (15,000 steps x 480 x 128K). Post-training RL compute "exceeding 10% of the pre-training cost". Agentic task synthesis (Table 1): code agent 24,667 tasks (real environments, extracted prompts), search agent 50,275 (real, synthesized), general agent 4,417 (1,827 synthesized environments; tasks kept only if pass@100 > 0), code interpreter 5,908; total about 85K. SWE environments: millions of GitHub issue-PR pairs filtered, a setup agent installs dependencies and runs tests; an environment is kept only if the gold patch gives >0 fail-to-pass and 0 pass-to-fail tests; "tens of thousands" of environments in 8 languages. Search-agent data kept only if the ground truth was verified correct and all candidate answers were wrong.
Why it matters: the most detailed public recipe for synthesizing agentic RL environments at scale, with explicit keep/drop rules.
Source: https://arxiv.org/abs/2512.02556
**Update lessons: D12** add the V3.2 environment table and the F2P/P2P acceptance rule as the canonical SWE-environment recipe. **D09** add the DSA continued-pretraining budget (about 945B tokens at 128K). **O03** use V3.2 as the "agentic RL at >10% of pretraining compute" example.

**DeepSeek-V4 preview (Apr 2026): V4-Pro 1.6T total / 49B active, V4-Flash 284B / 13B, 1M context.** Data: V4-Flash trained on 32T tokens, V4-Pro on 33T. Starts from V3 data; filters "batched auto-generated and templated content" from web data to reduce model-collapse risk; emphasis on long documents (scientific papers, technical reports); larger multilingual corpus; agentic coding data added in mid-training. Tokenizer stays at 128K vocab with a few new special tokens; token-splitting and FIM kept from V3. **Sample-level attention masking** across packed documents (V3 did not use it). Sequence length schedule 4K -> 16K -> 64K -> 1M; batch size up to 75.5M tokens (Flash) and 94.4M (Pro); Flash uses dense attention for the first 1T tokens and switches to sparse attention at 64K (Pro has a longer dense stage). Post-training: per-domain expert models (SFT then GRPO RL), then one student trained by on-policy distillation (reverse KL) from "more than ten teacher models"; a generative reward model trained on rubric-guided RL data with "a minimal set of diverse human annotations". Sandbox platform DSec runs "hundreds of thousands of concurrent sandbox instances" with four substrates (function call, container, microVM, full VM). Not disclosed: mix proportions, SFT size, number of RL environments, decontamination procedure.
Why it matters: (1) model-generated web text is now filtered explicitly; (2) document masking is back in a top open recipe; (3) context grows inside pretraining, not only in a late phase; (4) sandbox scale for agentic RL is now hundreds of thousands of concurrent instances.
Source: https://arxiv.org/abs/2606.19348
**Update lessons: D03/D05** add "remove templated and batched auto-generated pages" as a 2026 filter. **D09** add V4's 4K->16K->64K->1M schedule and the switch to sample-level masking. **D12/D14** add DSec as the scale reference for sandbox infra. **O03** add V4 as the current end of the DeepSeek line.

**DeepSeek-V4.1-Flash (Sep 2026).** Multimodal MoE, 552B backbone parameters, 16B active in decoding; "pretrained on a multimodal corpus comprising 45T tokens"; uses the Engram conditional-memory module (196B Engram parameters). Data: final corpus is text-only and multimodal data at a 7:1 token ratio; text curation filters "model-generated content with limited information gain", including outputs from less capable models and low-quality machine-translated text, which the paper treats as "implicit duplication"; multimodal data (image-text pairs, interleaved web/PDF data scored with SmolVLM, domain-specific OCR/grounding data) is kept in native form with no large-scale synthesis. Exact mix proportions not given.
Source: https://arxiv.org/abs/2609.19969
**Update lessons: O03** one line: the DeepSeek line went natively multimodal at 45T tokens. **D03/D05** add "filter low-information model-generated and machine-translated text" next to V4's templated-content filter.

**Papers released around V4 (architecture, cited here for O03 completeness only).** mHC, manifold-constrained hyper-connections (Dec 2025): https://arxiv.org/abs/2512.24880. Engram, conditional memory via N-gram lookup (Jan 2026): https://arxiv.org/abs/2601.07372. DeepSeek-OCR (Oct 2025) and DeepSeek-OCR 2 (Jan 2026) are in section 3.

### 1.2 Qwen line

**Qwen3 (May 2025).** 36T tokens, 119 languages and dialects. Qwen2.5-VL recognizes text in PDF-like documents and Qwen2.5 refines it ("trillions" of tokens). Qwen2.5 / -Math / -Coder synthesize "trillions" of tokens. Over 30T tokens labeled for educational value, field, domain and safety; mixture optimized at the instance level with small proxy models. Stages: >30T at 4,096; about 5T reasoning-heavy at 4,096 with faster LR decay; "hundreds of billions" at 32,768 with 75% of text 16K-32K long and 25% 4K-16K, RoPE base 10,000 -> 1,000,000. Post-training: long-CoT cold start filtered by six response criteria; reasoning RL on 3,995 query-verifier pairs (AIME'24 70.1 -> 85.1 in 170 steps for the 235B model); general RL over 20+ tasks; on-policy distillation used 1,800 GPU hours vs 17,920 for RL on Qwen3-8B.
Source: https://arxiv.org/abs/2505.09388
**Update lessons: D09** add the 75/25 length mix of the long-context stage. **D12** add "3,995 well-chosen RL prompts" as the small-data RLVR example. **D10** add the six response filters for long-CoT SFT data.

**Qwen3-Next (Sep 2025).** Trained on "a uniformly sampled subset (15T tokens) of Qwen3's 36T-token pretraining corpus"; 9.3% of the compute of Qwen3-32B; 3:1 Gated DeltaNet to gated attention; 262,144 native context.
Source: https://www.alibabacloud.com/blog/602580
**Update lessons: O03** use as the example of reusing one corpus across architecture generations.

**Qwen3-VL (Nov 2025).** Dense 2B/4B/8B/32B and MoE 30B-A3B/235B-A22B, 256K interleaved text-image-video context.
Source: https://arxiv.org/abs/2511.21631

**Qwen3.5 (Feb 2026).** Qwen3.5-397B-A17B, "trained on trillions of vision-language tokens across multilingual text, images, videos, STEM, and reasoning data"; 201 languages and dialects (up from 119). No exact token count in the official release.
Source: https://www.alibabagroup.com/en-US/document-1960233590314762240
**Update lessons: D06** update "Qwen: 119 languages" to "Qwen3.5: 201 languages and dialects". **O03** Qwen moved to native multimodal pretraining.

**Qwen3.5-Omni (Apr 2026).** LLM initialized from Qwen3.5. General stage about 4T tokens: text 0.92T, audio 1.99T, image 0.95T, video 0.14T, video-audio 0.29T. Qwen3.5 tokenizer: byte-level BPE, vocabulary 250K (up from 150K).
Source: https://arxiv.org/abs/2604.15804
**Update lessons: O03** note the 250K vocabulary jump.

**Qwen3.8-Omni-Flash (Sep 2026).** LLM initialized from Qwen3.8-Next; 256K native context in pretraining, extended to 1M after post-training. General pretraining stage "approximately 2.5 trillion tokens": text 1.1T, audio 0.7T, image 0.35T, video 0.15T, video-audio 0.3T (the listed parts sum to 2.6T; the paper does not reconcile this). Tokenizer: the Qwen3.8-Next byte-level BPE, about 250K vocabulary.
Source: https://arxiv.org/abs/2609.25611

**Qwen3.8-Next architecture paper (Aug 2026).** Qwen3.8-Flash-Next: 125B total / 6B active MoE plus 51B n-gram embedding parameters held off the accelerator; Gated DeltaNet with one full-attention layer in every four (replaced by Qwen Sparse Attention in continued pretraining). Trained on 1/3 the tokens of the previous-generation 397B-A17B flagship; no absolute token count or data mix. **No primary source found** for a Qwen3.6 technical report or a Qwen3.8 data report; do not describe them beyond this.
Source: https://arxiv.org/abs/2608.30320

### 1.3 Kimi (Moonshot) line

**Kimi K2 (Jul 2025; v2 Feb 2026).** 1.04T total / 32B active, 15.5T tokens, zero loss spikes with MuonClip. Knowledge rephrasing: style- and perspective-diverse prompts, chunk-wise autoregressive rewriting of long documents, fidelity verification; each corpus rephrased at most twice. SimpleQA: 0 rephrasings x 10 epochs 23.76; 1 rephrasing x 10 epochs 27.39; 10 rephrasings x 1 epoch 28.94. Math rewritten into "learning-note" style (after SwallowMath); non-English math translated to English. Annealing 400B tokens at 4K then 60B at 32K; YaRN to 128K. Agentic synthesis: 3,000+ real MCP tools from GitHub plus 20,000+ synthetic tools, rubric per task, LLM judge keeps passing trajectories; >10,000 concurrent coding sandboxes.
Source: https://arxiv.org/abs/2507.20534
**Update lessons: D08** keep the SimpleQA table as the core evidence that rephrasing beats repetition. **D12** add the tool-synthesis numbers.

**Kimi K2.5 (Jan 2026; report Feb 2026).** Joint pretraining on "approximately 15 trillion mixed visual and text tokens" on top of K2; text recipe adds unique tokens, more code weight, and a cap on maximum epochs per source. Constant vision:text ratio through training; ablation (10:90, 20:80, 50:50) found early fusion with a lower vision ratio better at a fixed budget. Long-context stage 32K -> 256K with mid-training data (500B -> 200B tokens per Table 3).
Source: https://arxiv.org/abs/2602.02276
**Update lessons: D07** add "cap epochs per source" as an explicit mixing control. **O03** note early-fusion multimodal pretraining.

**Kimi K3 (Jul 2026).** 2.8T total / 104B active. Four text domains (web, code, math, knowledge) plus a vision corpus; knowledge and math rephrased with the K2 method; each domain filtered by rules, classifier scores and dedup; long-context data synthesized by permuting and concatenating multimodal documents. Four-stage context curriculum: 8K then 64K in pretraining, 256K then 1M in cooldown, with long data upsampled. Nine expert models (3 domains x 3 reasoning-effort levels). Agentic tasks from a self-evolving knowledge graph and mock apps; rollouts "often over hundreds or thousands of tool calls". Not disclosed in the text read: total pretraining tokens, RL environment counts, decontamination.
Source: https://arxiv.org/abs/2607.24653
**Update lessons: D09** add K3 as the "1M context reached in cooldown" example.

**Kimi Linear (Oct 2025).** 48B total / 3B active hybrid KDA + MLA. Architecture paper; no new data method.
Source: https://arxiv.org/abs/2510.26692

### 1.4 Zhipu GLM

**GLM-4.5 (Jul 2025; report Aug 2025).** 355B / 32B active, multi-stage pretraining on 23T tokens.
Source: https://arxiv.org/abs/2508.06471

**GLM-5 (Feb 2026).** 744B parameters. Base training "began with a massive 27 trillion token corpus"; Section 2 gives 28.5T tokens as the total "for all the training stages" of the base model, consistent with 27T of pretraining plus about 1.55T of mid-training (1T + 500B + 50B, below). Web: DCLM-style sentence-embedding classifier plus a "World Knowledge" classifier to recover value from medium-low-quality text. Code: 28% more fuzzy-deduplicated unique tokens than GLM-4.5; fixed Software Heritage metadata; classifiers for low-resource languages (Scala, Swift, Lua). Math/science: LLM-scored, chunk-and-aggregate scoring for long documents, and explicit exclusion of synthetic, AI-generated or templated data. Mid-training context stages: 32K (1T tokens), 128K (500B), 200K (50B); about 10M issue-PR pairs yielding about 160B unique tokens of SWE data; small share of MRCR-like data at 200K. DSA adaptation: 20B tokens (vs 943.7B for DeepSeek-V3.2). Post-training: "over 10k verifiable environments" for SWE in 9 languages (RepoLaunch builds them), "thousands" of terminal environments with >90% Docker build accuracy.
Source: https://arxiv.org/abs/2602.15763
**Update lessons: D05** add the "World Knowledge" classifier idea. **D06** add the 28% unique-code gain and low-resource-language classifiers. **D09** add the 1T/500B/50B context ladder. **D12** add GLM-5's 10K+ SWE environments.

### 1.5 MiniMax

**MiniMax-M1 (Jun 2025).** Continued pretraining of MiniMax-Text-01 on 7.5T tokens with STEM, code, books and reasoning raised to 70%; semantic dedup of QA data; natural QA pairs extracted without synthetic data; context extended 32K -> 1M in four stages. RL data: about 50K math, about 53K logic (SynLogic, 41 task types), 30K competitive programming, "several thousand" SWE, 25K general with a generative reward model.
Source: https://arxiv.org/abs/2506.13585

**MiniMax-M2 series report (2026).** M2: 229.9B total / 9.8B active, 192K context. Pretraining 29.2T tokens: 19.9T constant-LR phase plus 9.3T decay phase; code, math and STEM upsampled; reward-model scoring plus classifiers for quality. Agentic data: SWE pipeline over 10+ languages (PR collection, agent-built Docker environments, F2P/P2P tests, bug injection, commit merging); Terminal-Gym tasks from Stack Overflow; AppDev verified by a 3-layer Agent-as-a-Verifier (execution, interaction, visual). Interleaved thinking (keep earlier reasoning across tool turns) helps agents; removing it hurts most on deep search and SWE.
Source: https://arxiv.org/abs/2605.26494
**Update lessons: D07** add M2's 19.9T + 9.3T split as a long-decay example (decay = 32% of tokens). **D12** add Terminal-Gym and Agent-as-a-Verifier.

### 1.6 NVIDIA Nemotron

**Nemotron 3 Nano 30B-A3B (Dec 2025).** 25T tokens, >3T new unique tokens vs Nemotron 2, 15 data categories. Phase 1 23.5T diverse, Phase 2 1.5T high quality, switch at 94% of training. New data: Nemotron-CC-v2.1 (2.5T new English tokens, 2.1T of them Qwen3-30B-A3B rephrasings of medium-high-quality pages from 110 snapshots, plus translations from 9 languages; about 10.6% of translated tokens later removed), Nemotron-CC-Code-v1 (about 428B tokens), Nemotron-Pretraining-Specialized-v1 (STEM reasoning QA 31.7B tokens). Long-context phase: 121B tokens mixing 512K and 4K sequences (512K alone hurt short-context scores); blend 20% document QA, 1% synthetic retrieval, 79% Phase-2 data. SFT >18M samples. Multi-environment RLVR trained jointly: math 17K + 104K, code 22K, STEM MCQ 135K, structured output 9K, IF 46K + 3K, long context 12K, about 690 workplace-assistant and about 1K banking tool tasks.
Sources: https://arxiv.org/abs/2512.20848 and https://huggingface.co/datasets/nvidia/Nemotron-CC-v2.1 (dataset card: 2,544.8B tokens total, of which 2,122.8B medium-high-quality synthetic; models trained on it may fall under Qwen, DeepSeek and Phi-4 licences because those models generated parts of it)
**Update lessons: D08** add v2.1 as the largest open rephrased corpus and its licence inheritance note. **D09** add the 512K+4K mixed-length recipe and the 20/1/79 blend. **D12** add the Nano 3 RL task table as an open multi-environment budget.

**Nemotron 3 Super 120B-A12B (Mar 2026; report Apr 2026).** 25T tokens, pretrained in NVFP4, 1M context; datasets and checkpoints released.
Source: https://arxiv.org/abs/2604.12374

**Nemotron 3 Ultra 550B-A55B (Jun 2026).** 20T text tokens, 1M context, SFT + RL + multi-teacher on-policy distillation (MOPD); training data and recipe released.
Source: https://arxiv.org/abs/2606.15007

**Nemotron 3.5 Super and Lightning (Oct 2026).** Built by large-scale distillation; Super adds Indic continued pretraining (up to +9.82 points on Indian-language benchmarks) and agentic SWE mid-training.
Source: https://arxiv.org/abs/2610.38095
**Update lessons: O02** Nemotron 3 is now the most complete open data + recipe release at 30B-550B scale; list it next to OLMo 3 as a recipe to copy.

### 1.7 Ai2 OLMo 3 (Nov-Dec 2025)

Dolma 3 pool about 9.31T tokens; Dolma 3 Mix about 5.93T: Common Crawl 76.1% (4.51T), olmOCR science PDFs 13.6% (805B), Stack-Edu 6.89% (409B), FineMath 3+ 2.56% (152B), arXiv 0.86%, Wikipedia 0.04%. Web dedup 38.7B -> 9.7B documents: exact (-67%), MinHash (23% flagged), suffix-array substring (-14% of bytes), tool "Duplodocus". Quality: fastText with OpenHermes-2.5, ELI5, UltraChat-200k, WildChat-1M positives vs DCLM-RefinedWeb negatives. WebOrganizer 24 topics x 20 quality buckets = 480 subsets; swarm-based mixing with small proxies, "conditional mixing" when sources change, then quality-aware upsampling. PDFs: 238M crawled -> 108M after OCR, MinHash, PII and heuristics. Dolmino mid-training 100B tokens from a 2.19T pool, chosen with 5-10B-token "microanneals" (e.g. CraneMath 5.6B tokens: +18.5 MATH; TinyMATH +13.2 MATH). Longmino: 50B (7B) / 100B (32B) tokens from a 640B pool of documents >8K tokens; 65K context. Decontamination tool "decon": sampled n-gram detection then cluster expansion; removed all splits of each benchmark (over 60,000 DROP training examples dropped from Flan-like sources). Olmo 3 Think 32B: about 56 days on 1,024 H100s.
Sources: https://arxiv.org/abs/2512.13961 and https://allenai.org/blog/olmo3
**Update lessons: D04** use the Dolma 3 dedup funnel as the worked example. **D07** add topic x quality buckets and microanneals. **D13** add decon. **O02** OLMo 3 remains the best fully open 32B recipe.

### 1.8 Hugging Face SmolLM3 (Jul 2025)

11.2T tokens in three stages: 0-8T web 85% / code 12% / math 3%; 8-10T 75/15/10; 10-11.1T 63/24/13 (12% of web multilingual throughout). Long context: two 50B-token steps, 4K->32K (RoPE theta 1.5M) and 32K->64K (5M), YaRN to 128K. Reasoning mid-training: 35B tokens (OpenThoughts3-1.2M + Llama-Nemotron traces) x 4 epochs = about 140B. SFT 1.8B tokens. APO preference pairs: Qwen3-32B chosen vs Qwen3-0.6B rejected. Reasoning mid-training hurt RULER; a 0.9/0.1 merge with a mid-training checkpoint recovered it.
Source: https://huggingface.co/blog/smollm3
**Update lessons: D07/D09** keep as the open three-stage schedule; add the RULER regression and merge fix to D09.

### 1.9 Google Gemma

**Gemma 3 (Mar 2025).** Tokens: 27B 14T, 12B 12T, 4B 4T, 1B 2T. 262K-entry SentencePiece vocabulary. Eval-set decontamination, quality reweighting. Distillation from 256 sampled teacher logits per token.
Source: https://arxiv.org/abs/2503.19786

**Gemma 4 (Apr 2026; report Jul 2026).** Dense 2.3B (E2B), 4.5B (E4B), 12B, 31B and MoE 26B-A4B (3.8B active). Data: web, code, images, audio (E2B, E4B and 12B), cutoff January 2025, same 262K tokenizer, benchmark decontamination, recitation and safety filtering. **Token count not disclosed.**
Source: https://arxiv.org/abs/2607.02770
**Update lessons: D05** use Gemma 3 as the "logit distillation needs teacher logits" example (256 logits sampled per token, weighted by teacher probabilities; not top-k).

### 1.10 Meta Llama 4 (Apr 2025)

More than 30T tokens (more than double Llama 3); 200 languages, 100+ with >1B tokens each; mid-training with "specialized datasets" for long context (Scout 10M). Post-training: removed more than 50% of SFT data tagged easy using Llama-as-judge, 95% for Behemoth; harder prompts for online RL.
Source: https://ai.meta.com/blog/llama-4-multimodal-intelligence/
**Update lessons: D10** add "prune easy SFT data (50-95%)" as a 2025 practice.

### 1.11 OpenAI gpt-oss (Aug 2025)

"Text-only dataset with trillions of tokens, with a focus on STEM, coding, and general knowledge"; knowledge cutoff June 2024; CBRN pretraining filters reused from GPT-4o; harmony chat format with channels; post-training with CoT RL like o3.
Source: https://arxiv.org/abs/2508.10925
**Update lessons: D05** add "reuse a safety classifier from your previous model" (gpt-oss) as a hazard-filtering example.

### 1.12 Mistral

**Magistral (Jun 2025).** RL from Mistral's own models only (no distilled traces from other labs); RL on text only kept or improved multimodal, instruction-following and function-calling skills. Math RL data: about 699K noisy problems -> 501K after format filtering -> 38K after two-stage difficulty filtering (16 samples per problem; drop never-solved and easy ones; drop items where the majority answer disagrees with the "ground truth"); code: 35K problems.
Source: https://arxiv.org/abs/2506.10910

**Ministral 3 (Jan 2026).** 3B/8B/14B from Mistral Small 3.1 by "Cascade Distillation" (iterative pruning + distillation from the 24B parent); trained on "between 1 and 3 trillion tokens", vs 36T for Qwen3 and 15T for Llama 3.
Source: https://arxiv.org/abs/2601.08584

### 1.13 Closed labs: what the cards say

- **Gemini 3 Pro model card.** Pretraining data: public web documents, text, code, images, audio, video; plus crawled data, licensed data, user data under Google's terms and controls, workforce data and "AI-generated synthetic data". Processing: "deduplication, honoring robots.txt, safety filtering ... and quality filtering". No token counts. Source: https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-3-Pro-Model-Card.pdf
- **GPT-5 system card.** Public internet data, third-party partnerships, data from users and human trainers; "advanced data filtering processes to reduce personal information"; Moderation API and safety classifiers to filter harmful content. Source: https://deploymentsafety.openai.com/gpt-5
- **Anthropic transparency hub.** Latest cards (to Claude Haiku 5.5, Oct 2026): "proprietary mix of publicly available information from the internet, public and private datasets", user data where users opted in, and "synthetic data generated by other models"; cleaning includes "deduplication and classification". Opus 4.5 and 4.6: knowledge cutoff May 2025. Source: https://www.anthropic.com/transparency
- **Why it matters:** the closed labs confirm the same building blocks (dedup, quality and safety classifiers, robots.txt, PII filtering, synthetic data) and nothing more. Numbers come only from open reports.
- **Update lessons: D01/D02** quote these three statements as "what closed labs admit"; do not invent mixes for them.

---

## 2. Corpora, sources and licensing

**FineWeb2 (Jun 2025).** One pipeline for over 1,000 languages, about 100 Common Crawl snapshots, 20 TB, about 5B documents; dedup-aware rebalancing that weighs duplicate count and quality.
Source: https://arxiv.org/abs/2506.20920
**Update lessons: D06** cite as the multilingual default.

**Essential-Web v1.0 (Jun 2025).** 24T tokens labeled with a 12-category taxonomy (topic, format, complexity, quality) by a 0.5B annotator within 3% of Qwen2.5-32B-Instruct agreement; simple taxonomy filters gave STEM +24.5%, web code +14.3%, medical +8.6%, math -8.0% vs specialized datasets.
Source: https://arxiv.org/abs/2506.14111
**Update lessons: D05/D07** add "label once, filter by metadata later" as a pattern.

**Common Pile v0.1 (Jun 2025).** 8 TB of public-domain and openly licensed text from 30 sources; Comma v0.1 7B models trained on 1T and 2T tokens.
Source: https://arxiv.org/abs/2506.05209

**Common Corpus (Pleias; ICLR 2026).** About 2T tokens, only uncopyrighted or openly licensed material; metadata records source URL and licence for "the vast majority of the corpus".
Source: https://arxiv.org/abs/2506.01732
**Update lessons: D02** list Common Pile and Common Corpus as the two open-licence corpora and say they are about 2T tokens at most, an order below a 30-40B model's need.

**MultiSynt/MT (Jul 2026).** About 4.8T target-language tokens in 36 languages made by translating 100B high-quality Nemotron-CC tokens; matches a native-data baseline (HPLT 2.0) with about 72% fewer tokens.
Source: https://arxiv.org/abs/2607.00890
**Update lessons: D06** add machine-translated pretraining data as a real 2026 option for mid/low-resource languages (with the caveat that culture-specific tasks still need native data).

**EU AI Act training-data summary template (24 Jul 2025).** Article 53(1)(d) requires general-purpose model providers to publish a summary of training content using the Commission template. Obligation applies from 2 Aug 2025; AI Office enforcement from 2 Aug 2026; models placed on the market before 2 Aug 2025 have until 2 Aug 2027.
Sources: https://digital-strategy.ec.europa.eu/en/news/commission-presents-template-general-purpose-ai-model-providers-summarise-data-used-train-their and https://digital-strategy.ec.europa.eu/en/faqs/template-general-purpose-ai-model-providers-summarise-their-training-content
**Update lessons: D02/D14** add: if you release in the EU, keep provenance good enough to fill this template.

**Bartz v. Anthropic settlement.** $1.5B for the 482,460 works on the Works List, downloaded from pirate libraries (estimated about $3,000 per work before costs and fees); Anthropic must destroy the files torrented from Library Genesis and Pirate Library Mirror. Final approval granted 20 Jul 2026 (N.D. Cal., Judge Araceli Martínez-Olguín). The earlier June 2025 fair-use order (Judge Alsup) held training on lawfully acquired books was fair use but left the piracy claims for trial (reported by Bloomberg Law).
Sources: https://storage.courtlistener.com/recap/gov.uscourts.cand.434709/gov.uscourts.cand.434709.680.0_5.pdf (order granting final approval) and https://news.bloomberglaw.com/ip-law/anthropic-authors-1-5-billion-deal-receives-final-approval
**Update lessons: D02** add as the key 2025-2026 case: how you acquire data matters as much as how you use it.

---

## 3. PDF and document extraction

**olmOCR 2 (Oct 2025).** 7B VLM trained with RLVR where the rewards are binary unit tests on rendered pages; largest gains on math formulas, tables and multi-column layouts.
Source: https://arxiv.org/abs/2510.19817

**FinePDFs (Hugging Face, 2025).** About 3T tokens, 475M documents, 1,733 language-script pairs, ODC-By, from 105 Common Crawl snapshots (2013 - Feb 2025) with truncated PDFs refetched. An XGBoost router (trained on 1,350 labeled PDFs) sends born-digital PDFs to CPU Docling and scanned ones to GPU RolmOCR. Exact dedup then per-language MinHash. In 1.67B-model ablations it nearly matches SmolLM3-Web; mixed with HTML data it gives a clear gain; authors advise keeping PDFs below 25% of the mix. Documents are about 2x longer than web pages.
Source: https://huggingface.co/datasets/HuggingFaceFW/finepdfs
**Update lessons: D03/D06/D09** add the route-by-PDF-type design, the <25% guidance and PDFs as a long-document source.

**DeepSeek-OCR (Oct 2025).** Optical compression: 97% OCR precision below 10x text-to-vision token compression, about 60% at 20x; 200K+ pages per day on one A100-40G for training-data generation.
Source: https://arxiv.org/abs/2510.18234

**DeepSeek-OCR 2 (Jan 2026).** DeepEncoder V2 reorders visual tokens by semantics ("visual causal flow").
Source: https://arxiv.org/abs/2601.20552

**MinerU2.5 (Sep 2025)** 1.2B two-stage layout-then-crop parser: https://arxiv.org/abs/2509.22186. **PaddleOCR-VL (Oct 2025)** 0.9B, 109 languages: https://arxiv.org/abs/2510.14528.

Lab usage: Qwen3 used Qwen2.5-VL on PDFs (1.2); OLMo 3 got 805B tokens (13.6% of the mix) from olmOCR (1.7); DeepSeek-V4 emphasizes papers and reports (1.1).
**Update lessons: D03** add a "PDF/VLM-OCR" subsection: cheap text extraction for born-digital PDFs, small VLMs (0.9-7B) for scans, unit-test rewards to train OCR. **D14** add GPU OCR throughput (200K pages/day/A100 for DeepSeek-OCR) to the cost estimate.

---

## 4. Filtering

**Generative Curation, GC-LLM (Dec 2026).** An LLM, guided by a natural-language specification, replaces heuristics and classifiers for HTML extraction and filtering. On a fixed Common Crawl pool: 13.5x the tokens of DCLM, 1.3x Nemotron-CC, and up to 12.9% lower bits per byte at 157M-2.9B. Distilled into a fastText -> 26M transformer -> 68M BERT cascade that agrees on 94.6% of decisions; released Atlantic-CC (17.1T tokens).
Source: https://arxiv.org/abs/2612.02061
**Update lessons: D05** add as the newest point on the "keep more tokens" axis after Nemotron-CC. **D03** note that LLM extraction now competes with trafilatura/resiliparse.

Other 2025-2026 filter changes from section 1: DeepSeek-V4 removes templated and batched auto-generated pages; GLM-5 excludes synthetic/templated text from math-science data and adds a world-knowledge classifier; OLMo 3 uses instruction/chat-style positives (OpenHermes-2.5, ELI5, UltraChat, WildChat) for its fastText classifier; DeepSeek-V4.1-Flash drops low-information model-generated and machine-translated text; the GPT-5 card confirms PII reduction and safety classifiers, the Gemini 3 Pro card safety and quality filtering, and gpt-oss reuses GPT-4o's CBRN filters.
**Update lessons: D05** add a "2026 filter checklist": quality classifier, topic classifier, AI-generated/template filter, PII, hazard (CBRN) filter, benchmark decon.

---

## 5. Deduplication

OLMo 3's funnel (exact -67% docs, MinHash 23%, suffix-array -14% bytes; 38.7B -> 9.7B docs) is the best public numeric example (1.7). FineWeb2 rebalances by duplicate count and quality instead of only deleting (section 2). FinePDFs runs exact then per-language MinHash across all dumps (section 3). GLM-5 reports code growth in fuzzy-deduplicated unique tokens (1.4). MiniMax-M1 uses semantic dedup of QA data (1.5).
**Update lessons: D04** replace any single-stage example with the OLMo 3 three-stage funnel and add "measure unique tokens after fuzzy dedup" as the metric that labs report.

---

## 6. Mixing and curriculum

**Nemotron-CLIMB (Apr 2025; NeurIPS 2025).** Cluster embeddings, then iteratively search mixtures with proxy models; 1B model on 400B tokens beats Llama-3.2-1B by 2.0%; released ClimbLab (1.2T, 20 clusters) and ClimbMix (400B).
Source: https://arxiv.org/abs/2504.13161

**Data-mixing survey (2026).** Covers DoReMi, DoGE, PiKE and later methods.
Source: https://arxiv.org/abs/2604.16380

Lab practice (section 1): OLMo 3 swarm + conditional mixing over 480 topic x quality buckets; Qwen3 instance-level mixing from labels; Kimi K2.5 caps epochs per source; Nemotron 3 Nano switches phase at 94% of tokens; MiniMax-M2 spends 32% of tokens in decay; SmolLM3 raises code+math from 15% to 37% across stages.
**Update lessons: D07** add a table of these six schedules; say that 2026 practice is "label everything, then mix by labels with proxy-model search, then anneal on upsampled high-quality data".

---

## 7. Synthetic data for pretraining

**REWire (Jun 2025).** Guided rewriting of documents that filters would discard; mixing raw high-quality with rewritten text adds +1.0/+1.3/+2.5 points (1B/3B/7B) on 22 DCLM tasks and beats 2x more raw web data; about 82% of rewritten text came from would-be-discarded pages.
Source: https://arxiv.org/abs/2506.04689

**BeyondWeb (Aug 2025).** Rephrasing done well beats Cosmopedia by up to 5.1 points and Nemotron-Synth by 2.6 over 14 benchmarks; a 3B model on 180B BeyondWeb tokens beats an 8B on Cosmopedia at the same budget.
Source: https://arxiv.org/abs/2508.10975

**Synthetic Bootstrapped Pretraining (Sep 2025).** Learn relations between documents, then synthesize new documents; at 3B/6B up to 1T tokens it recovers up to 60% of the gain of an oracle with 20x more unique data.
Source: https://arxiv.org/abs/2509.15248

Lab scale: Nemotron-CC-v2.1 has 2.12T rephrased tokens (1.6); Kimi K2/K3 rephrase knowledge and math (1.3); Qwen3 "trillions" of synthetic tokens (1.2). Counter-trend: DeepSeek-V4 and GLM-5 filter out auto-generated/templated text (1.1, 1.4).
**Update lessons: D08** add the "rephrase what you would discard" (REWire) and "abstract, not paraphrase" (SBP) results; add the counter-trend so learners keep a real-data floor.

---

## 8. Mid-training and long-context data

**OctoThinker (Jun 2025).** Mid-training decides RL headroom: 200B constant-LR tokens then 20B decay tokens on CoT-heavy branches; MegaMath-Web-Pro improves base and RL results, FineMath-4plus does not; QA-style long CoT helps but can destabilize RL; released MegaMath-Web-Pro-Max (70B+ tokens).
Source: https://arxiv.org/abs/2506.20512

**Nemotron-CC-Math (Aug 2025; ICLR 2026).** Lynx layout-aware rendering + LLM cleanup to LaTeX; 133B tokens (3+) and 52B (4+), 5.5x FineMath-4+.
Source: https://arxiv.org/abs/2508.15096

Long-context schedules disclosed (section 1):

| Model | Long-context data and schedule |
|---|---|
| DeepSeek-V3.1 | 630B tokens at 32K, 209B at 128K |
| DeepSeek-V4 | 4K -> 16K -> 64K -> 1M inside 32-33T pretraining; sample-level masking |
| Qwen3 | hundreds of billions at 32K; 75% 16-32K docs, 25% 4-16K |
| GLM-5 | 1T at 32K, 500B at 128K, 50B at 200K |
| Kimi K3 | four-stage curriculum: 8K -> 64K in pretraining, 256K -> 1M in cooldown |
| Nemotron 3 Nano | 121B tokens, mixed 512K + 4K sequences; 20% doc QA, 1% synthetic retrieval |
| OLMo 3 | Longmino 50-100B tokens from a 640B pool of >8K-token docs; 65K |
| SmolLM3 | 2 x 50B tokens to 64K; YaRN to 128K |

**Update lessons: D09** add this table; add "mix short sequences into long-context training" (Nemotron), "document masking is back" (V4) and "reasoning mid-training can hurt RULER" (SmolLM3). **M14 (not mine, flag only)** shares this content.

---

## 9. SFT and reasoning data

**OpenThoughts (Jun 2025).** 1,000+ controlled experiments on reasoning-data recipes; OpenThoughts3 1.2M examples with QwQ-32B teacher; OpenThoughts3-7B: AIME25 53%, LiveCodeBench 51%, GPQA-D 54%.
Source: https://arxiv.org/abs/2506.04178

**Llama-Nemotron (May 2025).** Nano 8B / Super 49B / Ultra 253B; full post-training dataset released.
Source: https://arxiv.org/abs/2505.00949

Practice from section 1: Llama 4 prunes 50-95% of easy SFT data; Qwen3 filters long-CoT responses on six criteria; Nemotron 3 Nano SFT >18M samples; DeepSeek-V4 trains domain experts then merges by on-policy distillation from 10+ teachers; Nemotron 3 Ultra uses multi-teacher on-policy distillation.
**Update lessons: D10** add "expert SFT+RL per domain, then on-policy distillation into one model" as the 2026 post-training data flow (V4, Nemotron 3 Ultra, Kimi K3's nine experts).

---

## 10. Preference and reward-model data

**Skywork-Reward-V2 (Jul 2025; ICLR 2026).** SynPref-40M pairs, 26M curated by a human-verified, LLM-scaled pipeline; 8 RMs (0.6B-8B) evaluated on 7 RM benchmarks.
Source: https://arxiv.org/abs/2507.01352

Practice: DeepSeek-V4 generative RM on rubric-guided data with minimal human labels; Kimi K2 self-critique rubric reward; SmolLM3 large-vs-small model pairs (chosen from 32B, rejected from 0.6B); MiniMax-M1 generative RM for general tasks.
**Update lessons: D11** add "rubrics + generative RMs" as the 2026 default for non-verifiable tasks and the large-vs-small pair trick.

---

## 11. RL data, verifiers and environment hubs

**SWE-smith (Apr 2025).** 50K SWE task instances from 128 repositories (previous sets: a few thousand from 11 or fewer); SWE-agent-LM-32B 40.2% on SWE-bench Verified.
Source: https://arxiv.org/abs/2504.21798

**Reasoning Gym (May 2025).** Over 100 procedural generators with verifiers.
Source: https://arxiv.org/abs/2505.24760

**Agent World Model (Feb 2026; ICML 2026).** 1,000 synthetic code-driven, database-backed tool-use environments for RL.
Source: https://arxiv.org/abs/2602.10090

**Environment hubs.**
- Prime Intellect Environments Hub with the `verifiers` library (environments as versioned Python packages; used by prime-rl): https://github.com/PrimeIntellect-ai/verifiers
- OpenEnv (Meta-PyTorch + Hugging Face, Oct 2025; coordinated by a multi-company committee from June 2026): https://huggingface.co/blog/openenv and https://huggingface.co/blog/openenv-agentic-rl
- NVIDIA NeMo Gym (RL environment framework used for Nemotron 3 Nano RL, per its report): https://github.com/NVIDIA-NeMo/Gym

Lab scale (section 1): DeepSeek-V3.2 about 85K tasks and 1,827 synthesized environments; GLM-5 10K+ SWE environments; Kimi K2 23K+ tools; DeepSeek-V4 hundreds of thousands of concurrent sandboxes.
**Update lessons: D12** restructure around "environment = tasks + harness + verifier"; add the hubs as where to get them; add the V3.2/GLM-5 acceptance rules (gold patch passes, no regressions; pass@k > 0 to drop impossible tasks).

---

## 12. Decontamination

**"Reasoning or Memorization?" (Jul 2025; AAAI 2026).** Qwen2.5 is contaminated on common math benchmarks, so RL gains from random or wrong rewards on MATH-500/AMC/AIME are unreliable; on the clean RandomCalculation generator only accurate rewards help.
Source: https://arxiv.org/abs/2507.10532

Practice: OLMo 3 `decon` (sampled n-grams + cluster expansion, remove all splits of each benchmark); Gemma 3/4 decontaminate eval sets from pretraining; Qwen3 filters responses overlapping validation items; DeepSeek-R1 removes any pretraining text segment with a 10-gram match to evaluation questions or solutions (about six million potential pretraining texts removed in math alone) and applies the same n-gram filter to its math SFT data and RL prompts (taken only from pre-2023 competitions), while admitting n-grams cannot catch paraphrases; DeepSeek-V4, Kimi K3, GLM-5, MiniMax-M2 report no procedure in the text read.
**Update lessons: D13** add the RLVR contamination paper as the main 2025 warning; add decon as the open tool; add "test on several model families before trusting an RL gain".

---

## 13. Data infrastructure

- datatrove (Hugging Face; used for FineWeb, FineWeb2, FinePDFs): https://github.com/huggingface/datatrove
- NeMo Curator (NVIDIA; GPU data curation): https://github.com/NVIDIA-NeMo/Curator
- olmOCR (Ai2; PDF to text at scale): https://github.com/allenai/olmocr
- OLMo-core official OLMo 3 scripts and mix manifests: https://github.com/allenai/OLMo-core/tree/main/src/scripts/official/OLMo3
- Scale numbers: DeepSeek-V4 DSec (hundreds of thousands of concurrent sandboxes); Kimi K2 10,000+ concurrent coding sandboxes; DeepSeek-OCR 200K+ pages/day/A100; OLMo 3 Think 32B about 56 days on 1,024 H100s.

**Update lessons: D14** add sandbox infra (containers/microVMs) as part of "data infra" for RL; add OCR GPU cost lines; add EU template provenance needs.

---

## 14. Not verified or not found

- Qwen3.5 text-model technical report with a token count: no primary source found (only the release post and Qwen3.5-Omni report).
- Qwen3.6 technical report and any Qwen3.8 data report: no primary source found. Qwen3.8-Next has only an architecture paper (arXiv 2608.30320) with relative, not absolute, token counts.
- Kimi K3 total pretraining tokens: not found in the parts of the paper read.
- Gemma 4 token counts and mix: not disclosed.
- GLM-5: 27T is the pretraining corpus and 28.5T the total for all base-model stages; the paper gives no explicit sum, so treat the 1.55T mid-training gap as our arithmetic.
- DeepSeek-V4 decontamination, mix proportions and RL environment counts: not disclosed in the text read.
- MiniMax M2.5 standalone report: no primary source found (the M2-series report, arXiv 2605.26494, covers M2 through M2.7; its pretraining numbers are for M2).
- Mistral Large 3: no technical report found; only the release post.

---

## Top 10 changes to the guide (ranked)

1. **D12: make agentic RL environments the center of the lesson.** Use DeepSeek-V3.2's task table (about 85K tasks, 1,827 synthesized environments), GLM-5's 10K+ SWE environments, the F2P/P2P and pass@k>0 acceptance rules, and the three open hubs (Prime Intellect verifiers, OpenEnv, NeMo Gym).
2. **D09: replace the long-context section with the 2026 schedules table** (V3.1, V4, Qwen3, GLM-5, Kimi K3, Nemotron 3 Nano, OLMo 3, SmolLM3): context grows inside pretraining to 1M, short sequences stay in the mix, document masking returns.
3. **D10/D11/O03: add the "experts then on-policy distillation" post-training flow** (DeepSeek-V4 with 10+ teachers, Nemotron 3 Ultra MOPD, Kimi K3 nine experts) and rubric-based generative reward models.
4. **D08: update synthetic pretraining to trillion scale and add the counter-trend.** Nemotron-CC-v2.1 2.12T rephrased tokens (and licence inheritance), Kimi K2 rephrasing table, REWire, BeyondWeb, SBP; then DeepSeek-V4 and GLM-5 filtering templated/AI-generated text.
5. **D03/D06: add a PDF/VLM-OCR subsection.** FinePDFs (3T tokens, route by PDF type, keep PDFs <25%), olmOCR 2 unit-test rewards, DeepSeek-OCR, OLMo 3's 805B PDF tokens.
6. **O03: add the 2026 reports with their data numbers.** DeepSeek-V4 (32-33T), V4.1-Flash (45T multimodal), Kimi K2.5/K3, GLM-5 (28.5T), MiniMax-M2 (29.2T), Nemotron 3 Nano/Super/Ultra (25T/25T/20T), Gemma 4, Qwen3.5 (201 languages, 250K vocab), with the section 14 caveats.
7. **D04/D07: use OLMo 3 as the worked example.** Three-stage dedup funnel with numbers; 24 topics x 20 quality buckets; swarm + conditional mixing; microanneals to pick mid-training data.
8. **D05: add a 2026 filter checklist and Generative Curation.** Quality + topic classifiers, AI-generated/template filter, PII, CBRN filter, decon; GC-LLM keeps 13.5x DCLM's tokens with lower bpb.
9. **D13: add RLVR contamination.** "Reasoning or Memorization?" (spurious-reward gains vanish on clean data), the decon tool, and "check gains on several model families".
10. **D02/D14: add 2025-2026 legal and provenance changes.** EU AI Act training-data summary template (from Aug 2025), Bartz v. Anthropic $1.5B settlement over pirated books, open-licence corpora (Common Pile, Common Corpus about 2T tokens), and sandbox/OCR infrastructure costs for O02's budget.
