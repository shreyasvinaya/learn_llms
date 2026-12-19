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

**MiniMax-M4 (Dec 2026).** Standalone report. 2.74T total / 66B active, natively multimodal, 1M context; MSA2 sparse attention in every layer, used from scratch in pretraining at 24K, then mid-training to 192K, then 1M. Mid-training and RL cost 20% and 21% of pretraining compute. RL is "scale-out-then-scale-in": 28 domain-specialist RL experts trained in parallel on several clusters, then merged by multi-teacher on-policy distillation (MOPD).
Why it matters: a concrete compute budget line (mid-training about 20%, RL about 21% of pretraining) and the largest specialists-then-MOPD example so far.
Source: https://arxiv.org/abs/2612.11484
**Update lessons: O02** add "mid-training ~20% + RL ~20% of pretraining compute" as a budget reference. **D09** add the 24K -> 192K -> 1M ladder. **D10** add 28 RL experts -> MOPD next to DeepSeek-V4's 10+ teachers.

### 1.6 NVIDIA Nemotron

**Nemotron 3 Nano 30B-A3B (Dec 2025).** 25T tokens, >3T new unique tokens vs Nemotron 2, 15 data categories. Phase 1 23.5T diverse, Phase 2 1.5T high quality, switch at 94% of training. New data: Nemotron-CC-v2.1 (2.5T new English tokens, 2.1T of them Qwen3-30B-A3B rephrasings of medium-high-quality pages from 110 snapshots, plus translations from 9 languages; about 10.6% of translated tokens later removed), Nemotron-CC-Code-v1 (about 428B tokens), Nemotron-Pretraining-Specialized-v1 (STEM reasoning QA 31.7B tokens). Long-context phase: 121B tokens mixing 512K and 4K sequences (512K alone hurt short-context scores); blend 20% document QA, 1% synthetic retrieval, 79% Phase-2 data. SFT >18M samples. Multi-environment RLVR trained jointly: math 17K + 104K, code 22K, STEM MCQ 135K, structured output 9K, IF 46K + 3K, long context 12K, about 690 workplace-assistant and about 1K banking tool tasks.
Sources: https://arxiv.org/abs/2512.20848 and https://huggingface.co/datasets/nvidia/Nemotron-CC-v2.1 (dataset card: 2,544.8B tokens total, of which 2,122.8B medium-high-quality synthetic; models trained on it may fall under Qwen, DeepSeek and Phi-4 licences because those models generated parts of it)
**Update lessons: D08** add v2.1 as the largest open rephrased corpus and its licence inheritance note. **D09** add the 512K+4K mixed-length recipe and the 20/1/79 blend. **D12** add the Nano 3 RL task table as an open multi-environment budget.

**Nemotron 3 Super 120B-A12B (Mar 2026; report Apr 2026).** 25T tokens, pretrained in NVFP4, 1M context; datasets and checkpoints released.
Source: https://arxiv.org/abs/2604.12374

**Nemotron 3 Super: data, decontamination and checkpoint merging (report dated 2026-04-03).** Keeps the Nano 3 mix: 16 categories, web crawl split into five Nemotron-CC quality buckets (crawl-medium, medium-high, high, plus syn-crawl-medium-high and syn-crawl-high), finepdfs as its own category. Phase 1 20T (80%), Phase 2 5T (20%), minus-sqrt decay over the last 5T. New Specialized-v1.1 sets: synthetic code concepts, algorithmic code (0.2B tokens, +1-2 points on HumanEval/MBPP/CRUXEval-O), economics, formal logic, and about 3.5M MMLU-style MCQs (about 1.6B tokens; 1B of it in a 100B continuation from 24.9T: MMLU 77.22 -> 77.51, MATH L5 78.55 -> 79.05, AIME-2024 53.3 -> 56.7, MBPP 74.8 -> 75.2). The MCQ and algorithmic-code ablations ran on Nemotron 3 Nano checkpoints, not on Super. Code decontamination: exact match plus Qwen3-Embedding-0.6 similarity > 0.8 against HumanEval, MBPP, CRUXEval and LiveCodeBench. Checkpoint merging in the stable phase: checkpoints every ~25B tokens (batch 3,072 x 8,192), merge windows 125B/250B/500B, +2-4 points on a 12-benchmark average over the raw checkpoint; the report says up to ~4T tokens (~16% of pretraining FLOPs) of separate decay runs "could" be saved; the final base is the 500B merge. Long context: 34B tokens at 1,048,576, then 17B tokens alternating 1M and 4K sequences to repair a small math regression; LR 4.5e-6 constant, global batch 16, CP 64 / TP 2 / EP 64 on GB200; blend 20% document QA + 80% downscaled Phase-2 data.
Why it matters: a copyable embedding-decontamination rule, a quality-phase switch at 80%, a cheap way to read checkpoint quality during a long stable phase, and a 1M-context stage that costs about 51B tokens.
Source: https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf
**Update lessons: D13** add the exact-match + embedding > 0.8 code decon rule. **D07** add the 80% switch point. **D08** add the small MCQ/algorithmic sets (with the Nano-checkpoint caveat). **D09** add the Super row to the long-context table. **O03** add stable-phase checkpoint merging as an eval trick.

**Nemotron 3 Ultra 550B-A55B (Jun 2026).** 20T text tokens, 1M context, SFT + RL + multi-teacher on-policy distillation (MOPD); training data and recipe released.
Source: https://arxiv.org/abs/2606.15007

**Nemotron 3 Ultra: pretraining data and benchmark-seeded synthetic data (Jun 2026).** 20T text tokens in two phases over 19 categories: Phase 1 ~15T (~75%, diversity-biased), Phase 2 ~5T (quality-biased); WSD with 200B warmup and minus-sqrt decay over the final 5T. Web crawl (quality-filtered plus synthetic) is ~49% of Phase 1 and ~38% of Phase 2. New datasets: Code-v3 (GitHub refresh: 146M new files, 173B tokens, cutoff 2025-09-30), Legal-v1, Specialized-v1.2. Specialized-v1.2 (card created 05/18/2026, CC-BY-4.0) holds Fact-Seeking Q&A from FineWiki (35,029.6M tokens, generated with Qwen3-30B-A3B-Instruct-2507), Multiple-Choice 6,099.6M, Generative 685.2M and Moral-Scenarios 15.2M tokens; the MCQ and generative Q&A are seeded from public benchmarks' training splits (test splits not used). Ablations, none run on Ultra itself: on "a Nemotron-family base checkpoint", 100B tokens of benchmark-oriented synthetic data in phase 3 gave MMLU-Pro 64.8 -> 66.6, avg code 73.2 -> 75.1, commonsense 72.9 -> 74.5, GPQA 30.8 -> 41.9, avg math 87.6 -> 87.9; on Nemotron 3 Nano (30B-A3B) intermediate checkpoints, fact-seeking data in the final 100B gave SimpleQA 40.24 -> 50.16 (multiple-choice form), and 100B of legal data from a 14.9T checkpoint gave LegalBench 64.6 -> 74.7. Long context: one 33B-token phase, LR 2.5e-6, 25,165,824 tokens per iteration, 1M sequences for 92% of iterations and 4K for 8%; blend = long-context document QA plus long-context SFT-style data (46% together) + Phase-2 data (54%); math and code SFT-style data only in the 4K iterations; no RULER-style data; CP32 / TP8 / EP128 / PP2.
Why it matters: a few billion benchmark-format tokens in the anneal added about 11 GPQA points to a Nemotron-family base checkpoint. That is a real data lever and also a contamination-by-format risk: report such sets separately and do not compare against base models trained without them.
Source: https://arxiv.org/abs/2606.15007 (sections 2.3-2.4; the Specialized-v1.2 and Code-v3 numbers are from their Hugging Face dataset cards)
**Update lessons: D08/D13** add benchmark-seeded synthetic data as both a lever and a reporting obligation. **D07** add the 75/25 phase split. **D06** add Code-v3 and Legal-v1. **D09** add the Ultra row to the long-context table.

**Open data catalog behind Nemotron 3/3.5 (HF blog by NVIDIA, 10 Dec 2026).** Lists 72 public Hugging Face datasets used across seven Nemotron 3/3.5 models, and says the released data is "a subset" of the real training mix; for images it releases annotations and pointers, not images. 3 Nano/Super trained on about 25T tokens, 3 Ultra on about 20T; Nemotron-CC is 9.1T tokens of 3 Ultra's mix; the seven public RL blends for 3 Ultra hold about 338,000 prompts, about a quarter for instruction following.
Why it matters: the most complete open data inventory for a 2026 frontier-class family.
Source: https://huggingface.co/blog/nvidia/open-data-behind-nemotron-models
**Update lessons: D01/D14/O02** use it as the ready source list for the capstone data plan. **D12** cite the 338K-prompt RL budget for a 550B model.

**Open recipe for IMO gold (Sep 2026).** Three Nemotron 3 Ultra checkpoints (the GA model plus two SFT+RL specialists) run a natural-language generate-verify-refine search with a separate high-compute selection stage; no formal prover, tools or internet. 30/42 at IMO 2026 (gold threshold). Releases checkpoints, training data, code, submitted solutions and Nemotron-IMO-Bench (200 new olympiad problems). The abstract gives no dataset sizes.
Source: https://arxiv.org/abs/2609.10712
**Update lessons: D12** add as an open source of olympiad math RL and proof data. **D13** add Nemotron-IMO-Bench as a fresh, low-contamination math benchmark.

**Nemotron-Cascade (NeurIPS 2026 Main Track Best Paper, 8 Dec 2026).** Cascade RL trains one domain at a time, each stage with its own settings. Per the NeurIPS blog, the 14B model surpassed its much larger teacher on three LiveCodeBench evaluations and reached silver-medal level on IOI 2025 problems.
Source: https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/
**Update lessons: D12** add sequential domain-wise RL as a peer-reviewed alternative or complement to parallel specialists + MOPD.

**Nemotron 3.5 Super and Lightning (Oct 2026).** Built by large-scale distillation; Super adds Indic continued pretraining (up to +9.82 points on Indian-language benchmarks) and agentic SWE mid-training.
Source: https://arxiv.org/abs/2610.38095
**Update lessons: O02** Nemotron 3 is now the most complete open data + recipe release at 30B-550B scale; list it next to OLMo 3 as a recipe to copy.

### 1.7 Ai2 OLMo 3 (Nov-Dec 2025)

Dolma 3 pool about 9.31T tokens; Dolma 3 Mix about 5.93T: Common Crawl 76.1% (4.51T), olmOCR science PDFs 13.6% (805B), Stack-Edu 6.89% (409B), FineMath 3+ 2.56% (152B), arXiv 0.86%, Wikipedia 0.04%. Web dedup 38.7B -> 9.7B documents: exact (-67%), MinHash (23% flagged), suffix-array substring (-14% of bytes), tool "Duplodocus". Quality: fastText with OpenHermes-2.5, ELI5, UltraChat-200k, WildChat-1M positives vs DCLM-RefinedWeb negatives. WebOrganizer 24 topics x 20 quality buckets = 480 subsets; swarm-based mixing with small proxies, "conditional mixing" when sources change, then quality-aware upsampling. PDFs: 238M crawled -> 108M after OCR, MinHash, PII and heuristics. Dolmino mid-training 100B tokens from a 2.19T pool, chosen with 5-10B-token "microanneals" (e.g. CraneMath 5.6B tokens: +18.5 MATH; TinyMATH +13.2 MATH). Longmino: 50B (7B) / 100B (32B) tokens from a 640B pool of documents >8K tokens; 65K context. Decontamination tool "decon": sampled n-gram detection then cluster expansion; removed all splits of each benchmark (over 60,000 DROP training examples dropped from Flan-like sources). Olmo 3 Think 32B: about 56 days on 1,024 H100s.
Sources: https://arxiv.org/abs/2512.13961 and https://allenai.org/blog/olmo3
**Update lessons: D04** use the Dolma 3 dedup funnel as the worked example. **D07** add topic x quality buckets and microanneals. **D13** add decon. **O02** OLMo 3 remains the best fully open 32B recipe.

**Next Olmo preview (Ai2 blog, 10 Dec 2026).** 72.6B total / 4.1B active MoE built on Olmo Hybrid (full attention every 8th layer, Kimi Delta Attention elsewhere; 256 routed experts, top-8 + 1 shared; EMO for expert specialization). Pretrained on 14T tokens in 17.8 days on 3,072 TPU v4 chips (768 hosts); 406.5 of 422 hours in training steps; peak MFU from 12% to about 30%. Preliminary results: on par with or better than Olmo 3 32B at about 70% less training compute. Pretraining finished 18 Nov 2026; RL underway; release target early 2027.
Source: https://allenai.org/blog/google-cloud-neurips
**Update lessons: O02** a fully open lab moved from a 32B dense model to a ~4B-active hybrid MoE on 14T tokens; use it in the dense-vs-MoE decision. Not released yet (section 14).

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

### 1.14 Other late-2026 open reports

**Reflection AI Beam (Nov 2026).** First open-weight model from Reflection AI: 501.3B total / 23.4B active sparse MoE for coding and agents. Pretraining: 23.804T tokens (13.726T unique), sequence 16,384; mix English web 35.00%, multilingual 5.00%, code 35.47%, STEM 23.87%; 6,144 GB300 for under 4 weeks at 21% MFU; AdamC (beta2 0.857375, eps 1e-16, peak LR 7.637e-4, 3,547 warmup steps, cosine). Mid-training: stage 1 850B tokens at 32K; stage 2 100B tokens to 512K with an optimizer-state reset. RL: fully async GRPO-style on 10.5K GB300, more than 100M rollouts, 110K concurrent, 12-s weight updates, tokens about 5 policy versions stale, sampler-trainer KL 2.2e-4; reward-hacking judges. Two-teacher full-vocabulary reverse-KL MOPD with chunked logits; ablations: SFT alone did not recover both experts, and pairwise preference judging beat pointwise scoring for the RLAIF reward. Headline scores: SWE-bench Verified 81.6, SWE-Bench Pro v1 66.1, Terminal-Bench v2.1 80.1, AIME 2026 97.7, GPQA-D 90.6, LongBench v2 67.5.
Why it matters: one of the most complete 2026 recipes at about 23B active, with exact mix percentages and mid-training budgets (850B + 100B).
Source: https://arxiv.org/abs/2611.26358
**Update lessons: D07/O02** add the Beam mix (35/5/35.47/23.87) and the 13.7T-unique / 23.8T-total repetition ratio. **D09** add the Beam row to the long-context table. **D10/D11** add "SFT alone did not merge two experts; MOPD did" and "pairwise beat pointwise" for RLAIF rewards. **D12** add the async RL scale numbers.

**K2-Horizon (K2 Team, LLM360 lineage, Nov 2026).** Six fully open models (0.9B, 3.7B, 7B, 32B dense, 36B-A4B MoE, 375B-A23B), with pretraining data, synthetic-data pipelines, every intermediate checkpoint, logs, and the xLLM and RL360 code. Four of the models share one 22T-token corpus with about 10T synthetic tokens and nearly 17% reasoning trajectories. 32B: 21.92T tokens, pretraining sequence length 8K, peak LR 1.5e-4, batch 19,922,944 tokens, WD 0.06, AdamW (0.9, 0.95); mid-training stages 32K / 128K / 512K / 512K with 1.1T / 0.498T / 0.11T / 0.199T tokens. After mid-training (Table 9): MMLU 88.1, GPQA-D 83.7, AIME 2026 92.2. The 36B-A4B trails the dense 32B by 1.2-3.7 points with "one-seventh" the active parameters.
Why it matters: a fully reproducible 32B dense and 36B-A4B MoE at the exact capstone size, with a 22T-token open corpus. It is the closest fully open match to O02 and is better documented than OLMo 3 32B.
Source: https://arxiv.org/abs/2611.21003
**Update lessons: O02** list K2-Horizon next to OLMo 3 and Nemotron 3 as a recipe to copy. **D08** add "~10T of 22T synthetic" as the 2026 synthetic share in a fully open corpus. **D09** add the K2-Horizon row to the long-context table.

**MiMo-V2.6 report (Xiaomi, Sep 2026; arXiv Oct 2026).** Pro: 1.02T total / 42B active. RL batch 1,568 prompts x 16 rollouts, 2.7-3.7B tokens per step, contexts up to 1M; MoE router frozen during RL; multi-layer reward-hacking defense. Groupwise Reward Synthesis builds rubrics from contrasting rollouts; Groupwise Advantage Redistribution ranks the passing solutions. MOPD2 mixes student, teacher-prefix and SFT-prefix rollouts. RL environments, framework and training dynamics are open-sourced. Scores: DeepSWE v1.1 71.9, Terminal Bench 2.1 89.9, OSWorld-Verified 82.0.
Source: https://arxiv.org/abs/2610.11959
**Update lessons: D11** add groupwise rubric synthesis as a way to grade among passing solutions. **D12** list the open MiMo RL environments.

**Muse Glimmer 30B data disclosure (Meta Superintelligence Labs, model Aug 2026; report Oct 2026).** The report says little about data: web, code, STEM, multilingual text and images, filtered by rules, classifier scores and "aggressive deduplication", plus benchmark decontamination. Synthetic reasoning traces (mid-training phase 1) and agentic data (phase 2) enter in mid-training; phase 2 extends 32K -> 128K. Knowledge cutoff 2026-01-04; "over a hundred" languages (≈140 supported). Tokenizer base vocabulary trained on 35% code / 35% multilingual / 15% math / 15% English. Distillation: KL to the teacher's (Muse Spark) top-256 logits for the first 95% of training, CE for the last 5%, 84 checkpoints in the last 5%. No total token count.
Why it matters: the closest 30B blueprint gives no data numbers, so O02's data plan must come from OLMo 3, Nemotron 3 and K2-Horizon. Its tokenizer-training mix is a usable reference.
Source: https://arxiv.org/abs/2610.24628
**Update lessons: O02/O03** say Glimmer's data is undisclosed. **D01** add the tokenizer-training mix.

**Apertus 1.5 (Swiss Project Apertus, Oct 2026).** Continued pretraining of the 8B (+4T tokens) and 70B (+2T tokens) to add image and audio understanding through the tokenizer (text-only LM head) and 4x longer context (262,144). Still trains only on openly available data, applies crawler opt-outs retroactively, and excludes restrictively licensed material; data recipes released under permissive licenses. Thinking mode adds up to 20 points on math for the 8B.
Source: https://arxiv.org/abs/2610.15542
**Update lessons: D02** use as the main example of a compliance-first data policy (retroactive robots.txt) at 70B scale.

**Lara Mini Base (Translated, Nov 2026).** From-scratch 7.2B total / 0.6B active MoE on 6T tokens, English plus 44 languages (all 24 EU official languages), 128K context; the non-English share grows past English during training. The open models the authors reviewed have at most about 12% non-English data. Highest overall average among open base models with up to 2B active. Weights CC BY-NC-SA 4.0.
Source: https://arxiv.org/abs/2611.16956
**Update lessons: D06** add as evidence that a majority non-English mix need not cost English quality when MoE absorbs the capacity competition.

**LLMs Exposed: transparency audit of tech reports (Nov-Dec 2026).** Single-author audit. v2 (8 Dec 2026, 64 release reports linked from Hugging Face transformers, 2020-2026): only 5 of 64 report data mix, token count and compute together; 16 of 64 rerun their baselines; 23 of 71 own-component claims (32%) have a controlled test; no report states a repeated pretraining run; 39 of 48 architectures added in 2025 borrow 2+ of 3 core blocks (vs 7 of 43 in 2020-23). Coded by LLMs and not yet human-checked, as the author notes. (v1, 15 Nov, sampled 40 reports.)
Source: https://arxiv.org/abs/2611.20003
**Update lessons: O03** quote "5 of 64 give mix, tokens and compute" in the "what tech reports don't tell you" section.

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

**EU AI Act: Commission enforcement powers over GPAI providers (from 2 Aug 2026).** After the one-year grace period, the AI Office can request information, request model access for evaluations, require risk mitigation, and restrict, withdraw or recall a model; fines up to 3% of global annual turnover. Technical compliance dialogues stay the first tool.
Source: https://ai-act-service-desk.ec.europa.eu/en/ai-act/faq/commissions-enforcement-powers-related-ai-act-obligations-providers-most-advanced-models
**Update lessons: D02** say enforcement (including AI Office model access for evals) is live for any model placed on the EU market.

**Bartz v. Anthropic settlement.** $1.5B for the 482,460 works on the Works List, downloaded from pirate libraries (estimated about $3,000 per work before costs and fees); Anthropic must destroy the files torrented from Library Genesis and Pirate Library Mirror. Final approval granted 20 Jul 2026 (N.D. Cal., Judge Araceli Martínez-Olguín). The earlier June 2025 fair-use order (Judge Alsup) held training on lawfully acquired books was fair use but left the piracy claims for trial (reported by Bloomberg Law).
Sources: https://storage.courtlistener.com/recap/gov.uscourts.cand.434709/gov.uscourts.cand.434709.680.0_5.pdf (order granting final approval) and https://news.bloomberglaw.com/ip-law/anthropic-authors-1-5-billion-deal-receives-final-approval
**Update lessons: D02** add as the key 2025-2026 case: how you acquire data matters as much as how you use it.

**The Stack v3 (HuggingFaceCode, 2026).** Replaces The Stack v2. A fresh crawl of GitHub (not Software Heritage), crawl cutoff 2025-08-07, with file contents inline (no second download). Train subset: 713 languages, 173M repos, ~3.6T tokens; the card text says 15.9 TB of code but its comparison table says 11.5 TB, so the card contradicts itself on size. Full: 113.7 TB, 770 languages, 224M repos; 99.3 TB after dedup. v2 for comparison: 2.0 TB, ~550B train tokens, 618 languages. Near-dedup runs across all languages at once: MinHash with 256 permutations on 5-grams (min 5 tokens), LSH, each candidate pair checked against its Jaccard estimate (>= 0.7), connected components; the cluster representative is chosen by stars, then forks, then permissive license, then earliest creation. Repos > 1.5 GB are downsampled. Non-permissive files excluded; PII redacted with StarPII. The v3.1 changelog fixed a partitioning bug that let exact-duplicate files leak in, cutting the train set from 4.9T to 3.6T tokens. Code and notebooks only: no issues, PRs, Kaggle or docs (unlike StarCoder2). License ODC-By 1.0. The card gives no release date; the Hugging Face repo was created 2026-07-23.
Why it matters: about 6.5x the v2 train tokens and two years fresher, so it is the default open code source for a 30-40B model. It is also a dedup lesson: a sharding bug inflated the token count by 36%.
Source: https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train/blob/main/README.md
**Update lessons: D06** make Stack v3 the default code source and say you must still add issues, PRs and docs yourself. **D04** add the v3.1 bug: recount unique tokens after every pipeline change. **D02** note the permissive-only filter and ODC-By.

**FineTranslations (Hugging Face, Jan 2026).** Gemma3 27B translated FineWeb2 non-English text into English: over 1T tokens of parallel text in 500+ languages, up to 50B tokens per language (the top 50B by the FineWeb2-HQ classifier where one exists, else a random sample), 512-token chunks with a sliding window; languages with bible_wiki_ratio >= 0.5 excluded; ODC-By. Gemma3 was chosen over Qwen because Qwen sometimes output Chinese. The translated English performs at a "similar level" to FineWeb for English-only pretraining. The FineWeb-Edu classifier did not help on the translated text, so the team trained a new classifier; its top 10% is released as finetranslations-edu. (HF repo created 2026-01-08.)
Why it matters: an open route to more English tokens with non-Western knowledge and to English<->X parallel data; also shows that quality classifiers trained on human web text do not transfer to model-generated text.
Source: https://huggingface.co/datasets/HuggingFaceFW/finetranslations
**Update lessons: D06** add next to MultiSynt/MT. **D05** add "retrain the quality classifier for translated/synthetic text".

**Nemotron-Pretraining-Indic-v1 (NVIDIA + AI4Bharat, Oct 2026).** "The largest openly released Indic pretraining corpus": ~2.83T tokens (Gemma-4 tokenizer) made by translating 15 Nemotron-CC v2 subsets into all 22 scheduled Indian languages (12 also romanized); native script 2,601.0B (~92%), romanized 224.6B (~8%). Gemma-4-31B-it translates, an MQM-inspired rubric judge scores each output, outputs below 75/100 are repaired (repair recovered 438.4B tokens), and source traceability is kept. Per the NVIDIA Hugging Face blog (16 Oct), Bodhan indic-translate 8B covers 10 languages, and Nemotron 3.5 Super's Indic continued pretraining used 10B Indic tokens inside a 100B budget for +4.98 to +9.82 points on MILU, Indic MMLU-Pro, Indic ARC-C, ARC-E and GSM8K.
Why it matters: a recipe for adding a language family at trillion-token scale with judged translation plus repair, and evidence that 10B CPT tokens are enough to move scores.
Sources: https://arxiv.org/abs/2610.26006 (corpus) and https://huggingface.co/blog/nvidia/scaling-indic-pretraining (CPT numbers, Bodhan)
**Update lessons: D06** add judge-and-repair translation as the 2026 way to scale a language family. **D08** add the 75/100 retention threshold.

**Ultra-FineWeb L1/L3 and the UltraData L0-L4 tiers (OpenBMB, 2026).** Tiered web data on the L0-L4 framework (arXiv 2602.09003). L1: cleaned and deduplicated Common Crawl up to CC-MAIN-2025-51, 1T+ tokens, ~1.14B documents (released 2026-08-20). L2 (Ultra-FineWeb): selected by the Ultra-FineWeb classifier, ~1T English + 120B Chinese tokens. L3: synthetic refinement of L2 by Q&A-pair generation and multi-style rewriting with MiniCPM4 and Qwen3-series models, 400B+ English + 200B+ Chinese tokens (released 2026-05-28), which the card calls the largest open-source Chinese synthetic pretraining corpus; used in the decay phase of MiniCPM5-1B. UltraData platform launched 2026-02-08.
Why it matters: a clean open example of "filter, then select, then rephrase for the anneal", with fresh CC snapshots and a Chinese synthetic source for bilingual models.
Source: https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L3
**Update lessons: D05/D07/D08** use the L1 -> L2 -> L3 tiers as the worked "clean, select, rephrase, anneal" pipeline.

**Distillation from closed APIs is now enforced and attributed (2026).**
- *Anthropic, 23 Feb 2026.* Over 16M exchanges through about 24,000 fraudulent accounts; one proxy network ran more than 20,000 accounts at once. DeepSeek (over 150,000 exchanges) targeted reasoning, rubric-based grading to "function as a reward model for reinforcement learning", and censorship-safe alternatives; Moonshot (over 3.4M) targeted agentic reasoning, tool use and computer use, and "in a later phase" tried to extract and reconstruct Claude's reasoning traces; MiniMax (over 13M) targeted agentic coding and tool orchestration. Detection: "massive volume concentrated in a few areas", repetitive prompt structure, synchronized traffic across accounts. Source: https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks
- *OpenAI, 30 Sep 2026.* A campaign copied encrypted reasoning from one conversation and asked the model in another to "decrypt and transcribe the hidden reasoning content". Low-volume start 1 July; spikes 24-25 July of 16,000 requests from over 4,000 users; a related cluster of more than 15,000 users was fully disrupted by 28 July. OpenAI attributes a core cluster to individuals associated with Moonshot AI and says it is unclear whether all operators were one actor. It closed the replay pathway and added holds on streamed output. Source: https://openai.com/index/disrupting-a-coordinated-model-distillation-campaign/
Why it matters: it shows what closed-model outputs were used for (SFT traces, agentic trajectories, and closed models as RL graders), and that the API-terms layer is now enforced by name.
**Update lessons: D02** say plainly: do not use closed-model outputs as training data or as reward models for a model you plan to release. **D08/D10/D11/D12** add the same warning where they discuss teacher traces and LLM judges.

**Thomson Reuters v. ROSS, 3rd Cir. (No. 25-2153, filed 29 Sep 2026).** Argued 11 Jun 2026; panel Restrepo, Montgomery-Reeves (author), Bove. Affirms that copying 2,243 Westlaw headnotes to train a non-generative legal search tool was not fair use: factors 1, 3 and 4 against, factor 2 "slightly in favor". On factor 4: "the market for licensing headnotes as text to train AI is rapidly developing", and unlicensed copying usurped it. Footnote 7 cites a US DOJ Statement of Interest in In re: OpenAI (No. 1:25-md-3143, S.D.N.Y., 1 Sep 2026) that relies on Bartz to argue LLM training is transformative with no "substitutive competition"; the court distinguishes generative models and leaves that question open.
Why it matters: a court now treats training-data licensing as a market that unlicensed copying can harm, and the US executive branch has taken the pro-transformative side for generative LLMs.
Source: https://www.plagiarismtoday.com/wp-content/uploads/2026/10/opinion-thomson-reuters-v-ross-intelligence-ai-third-circuit-affirm-partial-summary-judgment.pdf (court-stamped opinion, Document 214, docketed 09/30/2026; hosted by a third-party site)
**Update lessons: D02** add next to Bartz: the licensing-market argument (ROSS) and the DOJ filing.

**UK Report on Copyright and AI (18 Mar 2026).** Statutory report under s.136 of the Data (Use and Access) Act, with an impact assessment under s.135; covers the four options (0-3) of the 17 Dec 2024 - 25 Feb 2025 consultation. "A broad copyright exception with opt-out is no longer the government's preferred way forward"; no law change until the government is confident reforms meet its objectives; no licensing-market intervention for now; best practice on input transparency to be worked out with industry; proposes removing protection for wholly computer-generated works (after further monitoring).
Why it matters: there is still no UK TDM exception for commercial training (only the non-commercial research one).
Source: https://www.gov.uk/government/publications/report-and-impact-assessment-on-copyright-and-artificial-intelligence/report-on-copyright-and-artificial-intelligence
**Update lessons: D02** UK: no commercial TDM exception; train outside the UK and keep provenance records as the safe default.

**Machine-readable AI preferences and licences (Dec 2026).**
- *IETF AIPREF vocabulary (draft-ietf-aipref-vocab-09, updated 2026-12-14).* Intended status Proposed Standard; IESG state "I-D Exists" (no RFC). Categories: "AI Training" (train-ai: modifying a generative model's learned parameters), "AI Use" (ai-use: input to a generative model other than user-chosen input) and "Search"; Search overrides AI Training and AI Use. Example: `train-ai=y, search=n`. Sections 3 and 4 are marked as not yet having WG consensus; the draft is published as a basis for discussion. The robots.txt and HTTP attachment is in the companion draft-ietf-aipref-attach. Source: https://datatracker.ietf.org/doc/draft-ietf-aipref-vocab/
- *RSL 1.0 (Really Simple Licensing).* A robots.txt `License:` line points to an XML licence file with usage values (ai-train, ai-input, all) and user values (commercial, non-commercial). The site says the 1.0 specification is finalized and lists supporters including Akamai, Cloudflare, Creative Commons, Fastly, Reddit, O'Reilly Media and Yahoo; it gives no 1.0 release date; the site's copyright holder is the Internet Licensing Collective. Source: https://rslstandard.org/
Why it matters: these address the "robots.txt is per crawler, not per use" weakness. Nothing is final in AIPREF yet.
**Update lessons: D02** add a per-use `train-ai` preference and RSL licence offers next to Disallow. **D14** record any AIPREF preference and RSL licence seen at crawl time in the provenance schema, next to the robots.txt snapshot date.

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

**Wild AI-generated web text: share and scaling law (Sep 2026).** Pangram labels after FineWeb filtering: 27.5% of tokens in June 2026 web data are AI-generated, 31.1% by August. Across 800 pretrained models with different AI:human ratios, AI tokens first help then quickly hurt data-starved models, and hurt high-budget models almost at once; the Chinchilla law fails to predict this. A benefit-and-harm scaling law predicts up to 3.6x larger models with 41% lower error. Advice: filter AI text when the target is human text, repeat human text before adding AI web text, and report human and AI validation loss separately. Releases WildAI (83B labeled tokens).
Why it matters: about 30% of filtered 2026 web tokens are now AI-written, so any 2026-27 crawl needs an AI-text classifier step.
Source: https://arxiv.org/abs/2609.40295
**Update lessons: D03/D05** add an AI-text classifier to the filter checklist. **D07** prefer repeating human text over unfiltered new crawl. **D01** cite the 27.5% -> 31.1% numbers.

**CuraWeb (Meituan, Jun 2026).** 2T English tokens from Common Crawl, built by optimizing quality, redundancy and diversity together: rule-based plus model-driven cleaning, n-gram plus semantic dedup, and a multi-objective sampler. +1.8% average over state-of-the-art baselines at 3B, largest on knowledge-intensive and reasoning tasks. The authors argue single-objective filters (FineWeb-Edu, DCLM) narrow diversity and lose long-tail knowledge.
Source: https://arxiv.org/abs/2607.22662
**Update lessons: D05** make diversity an explicit objective next to quality. **D04** cite its n-gram + semantic dedup.

**"Removing Noise, not Finding Gold" (Apple; v1 Oct 2025, revised Jun 2026).** Classifier-based quality filtering (CQF) improves downstream tasks but not necessarily language modelling on the high-quality reference set; training on CQF-selected data can beat training on the reference set itself, because CQF implicitly filters the reference set too. Proposes an optimization-driven notion of quality that small proxy runs can estimate. The abstract gives no numbers.
Source: https://arxiv.org/abs/2510.00866
**Update lessons: D05** reframe quality classifiers as noise removers, not gold finders.

Other 2025-2026 filter changes from section 1: DeepSeek-V4 removes templated and batched auto-generated pages; GLM-5 excludes synthetic/templated text from math-science data and adds a world-knowledge classifier; OLMo 3 uses instruction/chat-style positives (OpenHermes-2.5, ELI5, UltraChat, WildChat) for its fastText classifier; DeepSeek-V4.1-Flash drops low-information model-generated and machine-translated text; the GPT-5 card confirms PII reduction and safety classifiers, the Gemini 3 Pro card safety and quality filtering, and gpt-oss reuses GPT-4o's CBRN filters.
**Update lessons: D05** add a "2026 filter checklist": quality classifier, topic classifier, AI-generated/template filter, PII, hazard (CBRN) filter, benchmark decon.

---

## 5. Deduplication

OLMo 3's funnel (exact -67% docs, MinHash 23%, suffix-array -14% bytes; 38.7B -> 9.7B docs) is the best public numeric example (1.7). FineWeb2 rebalances by duplicate count and quality instead of only deleting (section 2). FinePDFs runs exact then per-language MinHash across all dumps (section 3). GLM-5 reports code growth in fuzzy-deduplicated unique tokens (1.4). MiniMax-M1 uses semantic dedup of QA data (1.5).
**Update lessons: D04** replace any single-stage example with the OLMo 3 three-stage funnel and add "measure unique tokens after fuzzy dedup" as the metric that labs report.

**Scale Dependent Data Duplication (Feb 2026).** What counts as a duplicate depends on model scale: as models get more capable, their gradients on semantically equivalent documents (for example translations) align, so these act like exact duplicates. Embedding all 192M FineWeb-Edu-Dedup documents with EmbeddingGemma-300m shows nearest-neighbour similarity departing sharply from a power-law baseline at hundreds of billions of tokens. Sampling with replacement from a finite pool hurts large models much more than small ones. No fitted exponents in the abstract.
Source: https://arxiv.org/abs/2603.06603
**Update lessons: D04** add semantic dedup for 30B-scale runs. **M12 (not mine, flag only)** small-model repetition tolerances do not transfer up.

**Frequency- and length-aware subdocument dedup (Aug 2026).** Removes repeated regions inside documents. Detection (natural-boundary segmentation, normalized exact hashing, distributed global aggregation) is separate from retention; an adaptive copy budget keeps more copies of rare or short repeats and removes more of frequent or long ones. Fixes per-shard suffix-array dedup, whose results depend on sharding. Best overall results among evaluated settings on FineWeb-Edu and a web+code corpus; no numeric scores in the abstract.
Source: https://arxiv.org/abs/2608.03089
**Update lessons: D04** add as the global-count alternative to OLMo 3's per-shard suffix-array stage.

The Stack v3 (section 2) adds a cross-language MinHash + Jaccard-check recipe and a cautionary bug: a partitioning error let exact duplicates leak in and inflated the train set from 3.6T to 4.9T tokens until v3.1.

---

## 6. Mixing and curriculum

**Nemotron-CLIMB (Apr 2025; NeurIPS 2025).** Cluster embeddings, then iteratively search mixtures with proxy models; 1B model on 400B tokens beats Llama-3.2-1B by 2.0%; released ClimbLab (1.2T, 20 clusters) and ClimbMix (400B).
Source: https://arxiv.org/abs/2504.13161

**Data-mixing survey (2026).** Covers DoReMi, DoGE, PiKE and later methods.
Source: https://arxiv.org/abs/2604.16380

Lab practice (section 1): OLMo 3 swarm + conditional mixing over 480 topic x quality buckets; Qwen3 instance-level mixing from labels; Kimi K2.5 caps epochs per source; Nemotron 3 Nano switches phase at 94% of tokens; MiniMax-M2 spends 32% of tokens in decay; SmolLM3 raises code+math from 15% to 37% across stages.
**Update lessons: D07** add a table of these six schedules; say that 2026 practice is "label everything, then mix by labels with proxy-model search, then anneal on upsampled high-quality data".

**RegMix-D (Jun 2026, work in progress).** Extends RegMix from a static mixture to a dynamic one learned from proxy-model training trajectories; offline and online variants. 1B target, 25B Pile tokens, 13 downstream tasks: beats RegMix (and DoReMi) on validation loss and downstream tasks with 128 proxy models, 25% of RegMix's proxy budget.
Source: https://arxiv.org/abs/2606.18663

**LinMix (Oct 2026; NeurIPS 2026 workshop).** Samples proxy mixtures at the vertices of the capped simplex (each domain at its cap or absent) instead of a Dirichlet, so a linear fit's coefficients act as domain attributions; the optimal mix keeps positive-attribution domains. 1B OLMo2 and 4B Qwen3.5 pretraining: +46% MBPP and +14% GSM8K (relative) over Dirichlet-based mixing; at 288 fine-grained domains, +11% average accuracy over the best nonlinear baseline.
Source: https://arxiv.org/abs/2610.37390

**LARE: loss reweighting instead of data schedules (Oct 2026).** Keeps the sampled mixture fixed and reweights each domain's loss with a normalized inverse-square-root rule on running loss statistics; no mixture search. One checkpoint beats the best knowledge and reasoning scores of either staged trajectory. 1.5B model, 240B tokens: all 5 benchmarks improve; +7.84 pp average over a matched direct mixture, +17.06 pp GSM8K, +9.00 pp MATH.
Source: https://arxiv.org/abs/2610.32141

**Generative Curriculum Learning (Dec 2026).** Curricula that reorder a fixed corpus are fragile: a method that gains 6 pp on one corpus loses about as much on another, and only uniform sampling was robust. Fix: define the stages first, then generate data for each stage (for example math problems rewritten for grade levels 1-7). At 0.6B and 1.7B, grade-ordered generated data beats uniform sampling by 3-6 pp on GSM8K and MATH-500 (pass@8).
Source: https://arxiv.org/abs/2612.04319

Late-2026 lab schedules: Nemotron 3 Super switches phase at 80% of 25T, Nemotron 3 Ultra at ~75% of 20T (section 1.6); Beam mixes 35.00% English web, 5.00% multilingual, 35.47% code, 23.87% STEM (1.14).
**Update lessons: D07** add proxy-search options at three costs (RegMix-D: 4x fewer proxies; LinMix: hundreds of buckets; LARE: no search, a 1-2B ablation before committing to a stage schedule); default to uniform mixing within a phase and use curricula only with generated, staged data.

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

**FinePhrase and "How Can We Synthesize High-Quality Pretraining Data?" (Hugging Face, Apr 2026; COLM 2026).** Controlled study of rephrasing web text, with over 1T tokens generated across experiments. Structured formats (tables, math problems, FAQs, tutorials) beat curated web baselines and earlier synthetic methods; generators beyond 1B parameters gave no extra benefit; the choice of original data to mix in matters a lot; up to 30x lower generation cost than existing synthetic baselines. FinePhrase: SmolLM2-1.7B-Instruct (temperature 1.0, max_tokens 2048) on FineWeb-Edu sample-350BT; 339,347,842 source documents -> 1,354,044,711 samples, 486,367,076,933 completion tokens (~486.4B); prompt families faq, math, table, tutorial; ODC-By.
Why it matters: a 1-2B rephraser is enough, so trillions of rephrased tokens are within reach of a small team; prompt format matters more than generator size.
Sources: https://arxiv.org/abs/2604.13977 and https://huggingface.co/datasets/HuggingFaceFW/finephrase
**Update lessons: D08** make "small rephraser, structured formats" the default synthetic recipe. **D14** cost the generation at 1-2B scale.

**Synthetic megadocs (Stanford, Mar 2026).** Mixing web data with many rephrases of each document: under optimal mixing and epoching, data efficiency plateaus near 1.48x at 32 rephrases per document. Joining all generations from one source document into one long "megadoc" (stitched rephrases, or the document stretched with inserted rationales) raises it to 1.80x at 32 generations, with the gap growing as more synthetic data is generated; long-context loss gains most.
Source: https://arxiv.org/abs/2603.18534
**Update lessons: D08** add megadoc packing as a free change to how rephrases are packed. **D09** add megadocs as a long-document source.

**SynPro (May 2026; COLM 2026).** RL-trained rephrasing and reformatting generators (rewards: quality, faithfulness, data influence), updated as pretraining plateaus. 400M / 1.1B / 2B models on 0.8B / 2.2B / 4B DCLM-Baseline tokens (10% of Chinchilla-optimal): 3.4-5.2x the effective tokens of repetition; at 1.1B and 2B it beats an oracle trained on the same amount of unique data.
Source: https://arxiv.org/abs/2605.17849

**Bridging Compute- and Data-Optimal Pretraining (Jul 2026).** Compute-data scaling laws with a bounded fresh-data budget. A "token effectiveness" term eta gives the worth of a repeated or paraphrased token relative to a fresh one. Fitted on Dolma 3 at 14M-600M: eta depends on model size, tokens-per-parameter and the amount of derived data, and saturates as the corpus grows; three regimes (compute-, data-, model-bound); classical compute-optimal allocation is suboptimal in most practical settings. No fitted values in the abstract.
Source: https://arxiv.org/abs/2607.25271
**Update lessons: D08/D07** use eta to decide how many epochs or rephrases of scarce high-quality data are worth it, instead of treating a repeated token as fresh.

**Rethinking Pre-pretraining (Oct 2026).** Compute-matched, synthetic pre-pretraining (k-Dyck, neural cellular automata, declarative corpora, code) never beat pure natural-language training. 881M model on 50B tokens; in a data-constrained setting, repeating a 100M-token corpus beat every synthetic curriculum. Earlier gains depended on the init scheme (the NCA reproduction gave 5.4% perplexity gain under the original init) and vanish by 1B tokens when PPT gets extra compute; models forget what they learned in PPT.
Source: https://arxiv.org/abs/2610.40051
**Update lessons: D08** cite as a negative result: do not spend budget on a formal-language warm-up stage.

Late-2026 scale: K2-Horizon's 22T open corpus is about 10T synthetic (1.14); Ultra-FineWeb L3 adds 600B+ rephrased tokens for the anneal (section 2); FineTranslations adds 1T+ translated tokens (section 2). Nemotron 3 Ultra shows benchmark-seeded synthetic sets lift a base model by up to ~11 GPQA points in the anneal (1.6), so report such sets separately.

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
| Nemotron 3 Super | 34B tokens at 1M, then 17B alternating 1M/4K; 20% doc QA + 80% downscaled Phase-2 data |
| Nemotron 3 Ultra | one 33B-token phase, 1M sequences in 92% of iterations and 4K in 8%; LC doc QA + LC SFT-style 46%, Phase-2 54%; no RULER-style data |
| MiniMax-M4 | sparse attention from scratch at 24K, mid-training to 192K, then 1M |
| Beam | 850B tokens at 32K, then 100B to 512K with an optimizer-state reset |
| K2-Horizon 32B | 8K pretraining; mid-training 32K / 128K / 512K / 512K with 1.1T / 0.498T / 0.11T / 0.199T tokens |

**Update lessons: D09** add this table (Nemotron 3 Super/Ultra show 1M context for about 33-51B extra tokens on a 20-25T run); add "mix short sequences into long-context training" (Nemotron), "document masking is back" (V4) and "reasoning mid-training can hurt RULER" (SmolLM3). **M14 (not mine, flag only)** shares this content.

---

## 9. SFT and reasoning data

**OpenThoughts (Jun 2025).** 1,000+ controlled experiments on reasoning-data recipes; OpenThoughts3 1.2M examples with QwQ-32B teacher; OpenThoughts3-7B: AIME25 53%, LiveCodeBench 51%, GPQA-D 54%.
Source: https://arxiv.org/abs/2506.04178

**Llama-Nemotron (May 2025).** Nano 8B / Super 49B / Ultra 253B; full post-training dataset released.
Source: https://arxiv.org/abs/2505.00949

Practice from section 1: Llama 4 prunes 50-95% of easy SFT data; Qwen3 filters long-CoT responses on six criteria; Nemotron 3 Nano SFT >18M samples; DeepSeek-V4 trains domain experts then merges by on-policy distillation from 10+ teachers; Nemotron 3 Ultra uses multi-teacher on-policy distillation.
**Update lessons: D10** add "expert SFT+RL per domain, then on-policy distillation into one model" as the 2026 post-training data flow (V4, Nemotron 3 Ultra, Kimi K3's nine experts).

**UltraData-SFT-2605 (OpenBMB, 28 May 2026).** Open SFT set used to post-train MiniCPM5: 15,036,178 samples (6,487,799 deep-thinking, 8,548,379 non-thinking); code 5,788,465, math 5,499,474, knowledge 1,299,667, Chinese-general 999,954, multilingual math 549,230, multilingual knowledge 499,514, IF 399,874. Sources: open data plus queries built from exam syllabi and atomic instructions. Pipeline: query filtering, answer filtering for correctness, clarity and format, per-dataset validation runs (70% candidate / 30% IF mix, 3 epochs, 20B-token budget), benchmark decontamination. Apache 2.0 (gated; upstream licences apply).
Source: https://huggingface.co/datasets/openbmb/UltraData-SFT-2605
**Update lessons: D10** add as one of the largest open thinking/non-thinking SFT mixes and copy its per-dataset validation protocol.

**What on-policy distillation actually does (Aug-Nov 2026).**
- *OPD II (3 Sep 2026).* One training query recovers most of full-data OPD (71.5% state coverage); 16 diverse queries reach 98.9%, and 16 per domain match full-data MOPD: OPD is "data-overfed but algorithm-starved". Source: https://arxiv.org/abs/2609.04172
- *"Does On-Policy Distillation Really Distill?" (31 Aug 2026).* Teacher signal is noisy; a fixed negative advantage on low-log-prob tokens matches teacher advantages; OPSA gives +35.41 Avg@32 on AIME24 over Qwen3-1.7B and +16.77 over OPD. Source: https://arxiv.org/abs/2608.31046
- *DN-MOPD (28 Sep 2026).* Plain MOPD is dominated by instruction-following feedback; normalizing each domain's feedback by its spread recovers the math gain. Source: https://arxiv.org/abs/2609.35347
- *P^2-MOPD (Nov 2026).* Treating experts as parameter priors gives 94.7% vs 80.9% average recovery at 1.7B. Source: https://arxiv.org/abs/2611.03953
Beam (1.14) adds that SFT alone did not recover two experts while MOPD did; MiniMax-M4 merges 28 RL experts by MOPD (1.5).
**Update lessons: D10** say how to run the experts -> MOPD flow: small diverse prompt sets per domain (about 16 queries), per-domain normalization of feedback, and the caveat that part of the OPD gain may come from suppressing tail tokens.

---

## 10. Preference and reward-model data

**Skywork-Reward-V2 (Jul 2025; ICLR 2026).** SynPref-40M pairs, 26M curated by a human-verified, LLM-scaled pipeline; 8 RMs (0.6B-8B) evaluated on 7 RM benchmarks.
Source: https://arxiv.org/abs/2507.01352

Practice: DeepSeek-V4 generative RM on rubric-guided data with minimal human labels; Kimi K2 self-critique rubric reward; SmolLM3 large-vs-small model pairs (chosen from 32B, rejected from 0.6B); MiniMax-M1 generative RM for general tasks.
Late 2026: MiMo-V2.6 builds rubrics from contrasting rollouts (Groupwise Reward Synthesis) and ranks passing solutions (Groupwise Advantage Redistribution); Beam found pairwise preference judging beat pointwise scoring for its RLAIF reward (1.14). Anthropic reports that one distillation campaign used Claude's rubric grading as a reward model for RL (section 2); do not build a releasable model's reward signal on a closed model's outputs.
**Update lessons: D11** add "rubrics + generative RMs" as the 2026 default for non-verifiable tasks and the large-vs-small pair trick; add pairwise over pointwise judging and groupwise rubrics.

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

**Prime Intellect: 365K agentic RL tasks and validation drop rates (22 Jul 2026).** 23 open agentic tasksets behind one taskset API in the verifiers v1 split (taskset / harness / runtime): ~365,000 tasks, SWE ~198,000 (20+ languages), terminal ~28,600, search ~137,600. Taskset-table counts: SWE-smith 83,519; OpenSWE 36,884; SWE-rebench-V2 32,079; Scale-SWE 17,202; SWE-Lego 15,903; TMax 14,600; PaperSearchQA 59,907; WideSeek 44,632 (the blog text gives larger raw totals for SWE-smith, 88,130, and OpenSWE, 45,320). Before re-upload: no-op validation (tests must fail with zero edits) and gold-patch validation (tests must pass; up to 10 retries to separate flaky from broken tasks); grading material hidden until scoring. Raw -> verified: Scale-SWE 20,181 -> 17,202; Multi-SWE 4,703 -> 2,232; SWE-rebench-V2 (filtered) 32,079 -> 6,275; SWE-bench Verified (Quick) 500 -> 468; R2E-Gym subset 4,578 -> 4,522; SWE-Lego real 4,432 -> 4,323.
Why it matters: hundreds of thousands of RL tasks are off the shelf, but 1-80% of a public SWE set can be broken.
Source: https://primeintellect.ai/blog/scaling-agentic-rl
**Update lessons: D12** build no-op and gold-patch checks into the pipeline before spending RL compute; use the drop-rate table as evidence. **D14** add the taskset / harness / runtime split.

**MEnvAgent / MEnvData-SWE (Jan 2026; ICML 2026 spotlight).** Multi-agent Planning-Execution-Verification loop that builds executable Docker SWE environments in many languages; environment reuse patches existing images incrementally. MEnvBench: 1,000 tasks across 10 languages; F2P rate +8.6% over baselines; 43% less time per environment. Releases MEnvData-SWE with solution trajectories (no count in the abstract).
Source: https://arxiv.org/abs/2601.22859

**CodeMidas (Sep 2026).** RL environments mined from source code alone: agents explore what a codebase implements, write behavioral specs, build tests grounded in the original code's execution, and filter tasks by repeated rollouts; no issues or commits needed. 5,545 tasks from 3,185 repos, 23 languages, 15 domains. GRPO on MiMo-V2.5 improves all five benchmarks: DeepSWE +11.7%, ProgramBench +17%, Terminal-Bench v2.1 +8.5%.
Source: https://arxiv.org/abs/2609.22068

**ProgramGen (Dec 2026).** Turns real repositories into long-horizon tasks: forward engineering (implement a repo from its spec) and reverse engineering (reimplement a reference program). 2,585 trajectories on Qwen3.8-27B: NL2Repo 39.3 -> 46.6%, ProgramBench 48.0 -> 61.0%, DeepSWE 41.6 -> 60.2%, Terminal-Bench 2.1 60.7 -> 70.8%, SWE-bench Pro V2 Hard 76.5 -> 84.3%. Tasks, trajectories, model and code open-sourced.
Source: https://arxiv.org/abs/2612.03336

**SETA-Env (Jul 2026).** Verifiable terminal RL environments: SETA-Synth converts many sources into standard environments, SETA-Evol expands existing ones while adjusting difficulty and diversity, both with a shared verification step. >4,500 environments (4,567 in the paper body) in 14 categories; the authors call it the largest open verifiable terminal RL dataset. Qwen3-8B with GRPO: 12% on Terminal-Bench 2.0; DeepSeek-V4-Flash pass@1 40% -> 43%, pass@5 54% -> 58%.
Source: https://arxiv.org/abs/2607.10891

**WorkForge (Oct 2026).** 16.7K verifiable "work agent" environments from real expert workflows across 40 professional domains and 60 file types: gather files into a workspace, extract checkable facts, derive the instruction, solution plan, and programmatic plus semantic verifiers. Qwen3.5-35B-A3B-Base post-trained: GDPVal 45.5 -> 73.6, APEX 5.0 -> 21.3; scores scale with data volume and interaction horizon.
Source: https://arxiv.org/abs/2610.04906

**DR Tulu 2 (Ai2, 1 Dec 2026).** 4B deep-research agent from Qwen3.5-4B trained with RL only (no SFT or distillation) across three simulated environments in sequence (General Web, Science, Finance) with the open DR-Anything framework; 128K context, up to 150 tool calls. 10-benchmark average 30.8 -> 42.7 -> 44.3 -> 49.3 after each stage, within 0.9 of Qwen3.5-397B-A17B (50.2). BrowseComp after 200 updates, both evaluated on the live web: 37.3 for the agent trained in simulation vs 34.4 for the agent trained on the live web. Environments, data, code and weights released.
Source: https://allenai.org/blog/dr-tulu2

Late-2026 open RL sources also include MiMo-V2.6's environments (1.14), Nemotron 3 Ultra's seven public RL blends (~338K prompts, 1.6), the Nemotron IMO-gold training data (1.6), and ZGCM-1.5's environments (section 12).

Lab scale (section 1): DeepSeek-V3.2 about 85K tasks and 1,827 synthesized environments; GLM-5 10K+ SWE environments; Kimi K2 23K+ tools; DeepSeek-V4 hundreds of thousands of concurrent sandboxes.
**Update lessons: D12** restructure around "environment = tasks + harness + verifier"; add the hubs as where to get them; add the V3.2/GLM-5 acceptance rules (gold patch passes, no regressions; pass@k > 0 to drop impossible tasks).

---

## 12. Decontamination

**"Reasoning or Memorization?" (Jul 2025; AAAI 2026).** Qwen2.5 is contaminated on common math benchmarks, so RL gains from random or wrong rewards on MATH-500/AMC/AIME are unreliable; on the clean RandomCalculation generator only accurate rewards help.
Source: https://arxiv.org/abs/2507.10532

Practice: OLMo 3 `decon` (sampled n-grams + cluster expansion, remove all splits of each benchmark); Gemma 3/4 decontaminate eval sets from pretraining; Qwen3 filters responses overlapping validation items; DeepSeek-R1 removes any pretraining text segment with a 10-gram match to evaluation questions or solutions (about six million potential pretraining texts removed in math alone) and applies the same n-gram filter to its math SFT data and RL prompts (taken only from pre-2023 competitions), while admitting n-grams cannot catch paraphrases; DeepSeek-V4, Kimi K3, GLM-5, MiniMax-M2 report no procedure in the text read.
**Update lessons: D13** add the RLVR contamination paper as the main 2025 warning; add decon as the open tool; add "test on several model families before trusting an RL gain".

**LeakScale (Sep 2026).** Makes contamination something you manipulate and measure: fresh executable tasks whose answers depend on private information, and complementary adapters so each task family is exposed in one adapter and unexposed in the other. 2,048 task families, 2 model families, 2 domains, 3 formulations, 589,824 generations. Exposure raised exact-task accuracy by +3.22 to +10.66 pp; all family-clustered 95% CIs exclude zero; the gain stayed positive in all 8 paraphrase and isomorphic-transfer measures. Single-author preprint.
Source: https://arxiv.org/abs/2609.27176
**Update lessons: D13** quote 3-11 points as a causal estimate of contamination, and note that paraphrase-level leakage (which n-gram decon misses) still inflates scores.

**ZGCM-1.5-27B: a fully open study of benchmaxxing (Dec 2026).** Built from Qwen3.8-27B: public benchmarks are used to diagnose gaps, then the model trains on new contamination-screened executable tasks (Environment-Task RSI). It beats Ornith-1.5-122B and Nex-N2.5-397B in-distribution and is competitive with GLM-5.2 on held-out ALE and OfficeQA-Pro V2; 3.23x faster training and 3.16x faster MXFP4 inference via QAT. Lessons from the authors: higher benchmark scores can cost user experience through longer reasoning, redundant tool calls and running out of context before finishing. Weights, data, environments and infra code released.
Source: https://arxiv.org/abs/2612.09708
**Update lessons: D13** use as the case study of the gap between benchmark gains and user value; report held-out results.

Late-2026 practice: Nemotron 3 Super decontaminates code by exact match plus Qwen3-Embedding-0.6 similarity > 0.8 against HumanEval, MBPP, CRUXEval and LiveCodeBench; Nemotron 3 Ultra seeds synthetic Q&A from benchmark training splits (not test splits), a contamination-by-format risk to report separately (1.6); UltraData-SFT-2605 runs benchmark decontamination on SFT data (section 9); Muse Glimmer 30B states benchmark decontamination without details (1.14).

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
- The Stack v3 release date: not on the dataset card; July 2026 rests only on the Hugging Face repo creation time (2026-07-23).
- Muse Glimmer 30B total tokens, SFT size and RL size: not disclosed.
- Ai2's next Olmo (72.6B-A4.1B): described only in a blog post; not released, no report yet (target early 2027).
- MiMo-V2.6 weight licence and release date: not verified in the report; left out.
- RSL 1.0 release date: not given on rslstandard.org.
- IETF AIPREF: still an Internet-Draft (vocab-09), no RFC.

---

## Top 10 changes to the guide (ranked)

1. **D12: make agentic RL environments the center of the lesson.** Use DeepSeek-V3.2's task table (about 85K tasks, 1,827 synthesized environments), GLM-5's 10K+ SWE environments, the F2P/P2P and pass@k>0 acceptance rules, and the three open hubs (Prime Intellect verifiers, OpenEnv, NeMo Gym). Late 2026: add Prime Intellect's 365K tasks with no-op and gold-patch validation (up to 80% of a public SWE set dropped), CodeMidas, ProgramGen, SETA-Env, WorkForge and DR Tulu 2.
2. **D09: replace the long-context section with the 2026 schedules table** (V3.1, V4, Qwen3, GLM-5, Kimi K3, Nemotron 3 Nano, OLMo 3, SmolLM3): context grows inside pretraining to 1M, short sequences stay in the mix, document masking returns.
3. **D10/D11/O03: add the "experts then on-policy distillation" post-training flow** (DeepSeek-V4 with 10+ teachers, Nemotron 3 Ultra MOPD, Kimi K3 nine experts) and rubric-based generative reward models.
4. **D08: update synthetic pretraining to trillion scale and add the counter-trend.** Nemotron-CC-v2.1 2.12T rephrased tokens (and licence inheritance), Kimi K2 rephrasing table, REWire, BeyondWeb, SBP; then DeepSeek-V4 and GLM-5 filtering templated/AI-generated text. Late 2026: FinePhrase (a 1-2B rephraser is enough), megadocs, and about 30% of filtered web tokens now AI-written.
5. **D03/D06: add a PDF/VLM-OCR subsection.** FinePDFs (3T tokens, route by PDF type, keep PDFs <25%), olmOCR 2 unit-test rewards, DeepSeek-OCR, OLMo 3's 805B PDF tokens.
6. **O03: add the 2026 reports with their data numbers.** DeepSeek-V4 (32-33T), V4.1-Flash (45T multimodal), Kimi K2.5/K3, GLM-5 (28.5T), MiniMax-M2 (29.2T), Nemotron 3 Nano/Super/Ultra (25T/25T/20T), Gemma 4, Qwen3.5 (201 languages, 250K vocab), with the section 14 caveats.
7. **D04/D07: use OLMo 3 as the worked example.** Three-stage dedup funnel with numbers; 24 topics x 20 quality buckets; swarm + conditional mixing; microanneals to pick mid-training data.
8. **D05: add a 2026 filter checklist and Generative Curation.** Quality + topic classifiers, AI-generated/template filter, PII, CBRN filter, decon; GC-LLM keeps 13.5x DCLM's tokens with lower bpb.
9. **D13: add RLVR contamination.** "Reasoning or Memorization?" (spurious-reward gains vanish on clean data), the decon tool, and "check gains on several model families".
10. **D02/D14: add 2025-2026 legal and provenance changes.** EU AI Act training-data summary template (from Aug 2025), Bartz v. Anthropic $1.5B settlement over pirated books, open-licence corpora (Common Pile, Common Corpus about 2T tokens), and sandbox/OCR infrastructure costs for O02's budget. Late 2026: Thomson Reuters v. ROSS (3rd Cir.) and the DOJ statement, the UK report, EU AI Act enforcement from 2 Aug 2026, AIPREF and RSL, and the Anthropic/OpenAI distillation disclosures (no closed-model outputs as data or reward models).
