# D12 · RL Data, Verifiers and Environments

> In 2025-2026 most of the gain after SFT comes from reinforcement learning, and RL learns only what its prompts, verifiers and environments let it learn. For a 30-40B model, the RL data set (which prompts, how you check answers, which sandboxes) decides more of the final quality than the choice between GRPO variants.

## Learning goals

- You can say what one RL training example contains (a prompt, a checker, and for agents a harness and a sandbox) and how it differs from an SFT or preference example.
- You can build prompt sets for RL with verifiable rewards (RLVR) in math, code and instruction following, and say which prompt types to exclude.
- You can write an answer verifier with symbolic equivalence (Math-Verify) and explain how code rewards run in an execution sandbox.
- You can filter prompts by pass rate, compute how many GRPO groups give zero gradient, and choose between offline filtering, dynamic sampling and a curriculum.
- You can design a reward function with format terms, list real reward hacks seen in 2025-2026 training runs, and add defenses against them.
- You can describe the data side of agentic RL: SWE tasks, search, tool use, games, synthetic environment generation, and the validation an environment must pass before RL.
- You can pick open RL datasets and environment hubs (verifiers / Environments Hub, OpenEnv, NeMo Gym) as a starting point for your own model.

## Watch first

- [RL Environments at Scale – Will Brown, Prime Intellect](https://www.youtube.com/watch?v=_IzZWeuTx7I) — AI Engineer, ~19 min. An environment is "a harness plus tasks plus rewards"; a Wikipedia-search environment from package to reward curve. Note the rubric that logs tool-call counts with weight 0 (measured, not optimized).
- [Training Agentic Reasoners — Will Brown, Prime Intellect](https://www.youtube.com/watch?v=PbHm2qKnu10) — AI Engineer, ~19 min. Why open RL is stuck on math and code, reward hacking as an evaluation-design problem (12:12), rubrics (14:08), multi-turn environments (16:46).
- [How We Built a Leading Reasoning Model (Olmo 3)](https://www.youtube.com/watch?v=uaZ3yRdYg8A) — Nathan Lambert, Interconnects AI, ~62 min. Watch the RL chapters: the most open account of a real RLVR recipe and its data (Dolci-Think-RL).
- [Modern Post-Training: A Deep Dive — Will Brown, Prime Intellect](https://www.youtube.com/watch?v=V-EDrhIhHzQ) — AI Engineer, ~47 min, 2026. A workshop: build environments with verifiers v1 and train with prime-rl.

## What an RL example is

In SFT you show the model the answer. In preference learning you show it two answers and say which is better. In RL you show it only the **question** and a way to **check** what it writes. The model writes many answers, the checker scores them, and the update (M17) favors the ones that scored well. So an RL data set is a set of *problems with checkers*, not a set of answers.

### Prompt, verifier, environment

For single-turn RL with verifiable rewards (RLVR), one example is a pair $(x, v)$:

- $x$ is the prompt, for example a math problem.
- $v(x, y) \in \{0, 1\}$ (or $[0, 1]$) is a **verifier**: a program that takes the prompt and a model response $y$ and returns a reward. For math, $v$ extracts the final answer and compares it with a stored reference. For code, $v$ runs hidden tests.

Qwen3 calls these "query-verifier pairs"; Tülu 3 named RLVR in November 2024.

For agentic RL, one example is an **environment**: a task description, a harness (the tools, the observation format, the turn loop), a sandbox where actions run (a container with a repository, a browser, a database), and a verifier that scores the final state. In short: **environment = tasks + harness + verifier**.

```mermaid
flowchart LR
    T[Task: prompt + hidden checker data] --> H[Harness: tools, turn loop, context policy]
    H <--> P[Policy model]
    H <--> S[Sandbox: container / microVM / DB]
    S --> V[Verifier: tests, answer match, rubric judge]
    V --> R[Reward]
```

### How RL data differs from SFT and preference data

| | SFT (D10) | Preference (D11) | RL (this lesson) |
|---|---|---|---|
| What you store | prompt + target response | prompt + chosen + rejected | prompt + checker (+ environment) |
| Who writes the answer | human or teacher model | models, then a label | the policy itself, live |
| Quality bottleneck | response quality | label agreement and bias | verifier precision, difficulty, hackability |
| Typical size | $10^5$-$10^7$ examples | $10^5$-$10^6$ pairs | $10^3$-$10^5$ prompts, reused many epochs |

Two facts follow. RL data is small: Qwen3's reasoning RL used 3,995 query-verifier pairs, OLMo 3 Think about 105K prompts. And RL data is *policy-dependent*: a prompt that teaches a 7B model a lot can teach a 32B model nothing because the 32B model already solves it every time. Re-filter the data for each model.

## Prompt sets for RLVR

A good RLVR prompt has three properties: (1) it has one answer that a program can check, (2) the answer cannot be guessed without reasoning, and (3) the current policy solves it sometimes, not always and not never.

### Math with checkable answers

Math is the easiest domain: most competition problems end in a number or a short expression.

- **Sources.** Competition archives (AIME, AMC, olympiads), exam problems, and community sets built from them: DeepScaleR (40,315 problems from AIME 1984-2023, AMC, Omni-MATH and STILL), DAPO-Math-17K, Big-Math, OpenR1-Math, Polaris, AceReason-Math, OMEGA (synthetic, procedurally generated families).
- **Make answers parseable.** DAPO-Math-17K (ByteDance Seed, March 2025) asked an LLM to rewrite each problem so that its answer is an *integer*: if the original answer is $\frac{a + \sqrt{b}}{c}$, the rewritten problem asks for $a + b + c$. This removes parser errors but slightly changes the problem.
- **Exclude what you cannot check.** DeepSeek-R1 removed proofs "because it is difficult to determine their correctness". Remove problems with several sub-questions, answers like "see figure", and wrong reference answers (if a strong model agrees with itself and not with the reference many times, inspect).
- **Exclude what can be guessed.** Kimi k1.5 removed multiple-choice, true/false and proof questions. It also asked a model to *guess* the answer with no chain of thought; if it was right within $N = 8$ guesses, the prompt was "easy-to-hack" and removed. Qwen3's cold-start set dropped queries Qwen2.5-72B-Instruct answered without chain of thought.

Why the guess filter matters: on a 4-option multiple-choice question, a random guess earns expected reward $0.25$. GRPO then rewards answers that *look* confident, not answers that reason. DeepSeek-R1 still used 22K STEM multiple-choice questions (4-8 options), so this is a trade-off; if you use multiple choice, shuffle and prefer more options.

### Code with tests

A code prompt is a problem statement plus **hidden tests**. Sources: competitive programming (Codeforces-style sets such as CodeContests, TACO, DeepCoder's set, OpenCodeReasoning), function-completion sets (AceCoder), and synthetic sets (SYNTHETIC-2 from Prime Intellect).

The hard part is the tests. Many scraped problems have only the 2-3 examples from the statement, which lets wrong solutions pass. Two fixes:

- **Generate tests.** OLMo 3 (Ai2, November 2025) rewrote problems, generated solutions and tests, ran the tests against the solutions, kept problems whose solution passed more than 80% of tests, and deleted the failing tests.
- **Use the tests that matter.** Include edge cases and large inputs with a time limit, so that a correct but $O(n^2)$ solution fails where the problem needs $O(n \log n)$.

DeepSeek-R1 used 17K competition problems plus 8K **bug-fixing** problems from real GitHub issues (a buggy repository plus failing unit tests): the first step from single-turn code toward SWE environments.

### Instruction-following constraints

"Answer in exactly 3 bullet points", "do not use the letter e", "end with the phrase *Is there anything else?*". Each constraint comes with a small Python function that checks it.

- **IFEval** (Zhou et al., 2023) defined 25 verifiable instruction types. Tülu 3 added them to prompts sampled from the Tülu 2 SFT mixture to make 14,973 RLVR prompts.
- **IFBench / IFTrain** (Pyatkin et al., Ai2, 2025) showed that models overfit to those 25 types. It added 58 new test constraints and 29 new training constraints. OLMo 3 trained on prompts with up to 5 constraints sampled from IFEval and IFTrain.
- **Reward:** 1 if all constraints are satisfied, else 0 (OLMo 3). A fraction-satisfied reward is denser but lets the policy drop the hardest constraint.

Instruction-following RL has a typical hack: the model satisfies the constraint and ignores the task. IFBench measured it: a GPT-4.1 judge rated the IF-RLVR model 6.4/10 against 7/10 before RLVR. Their fix adds a reward-model term: if the constraint reward $V > 0$, add 1 when the RM score is above a threshold $\alpha$ and subtract 0.5 when it is not.

### Other verifiable domains

- **STEM multiple choice and short answer** (R1: 22K questions; physics, chemistry, biology).
- **Logic and puzzles** (R1: 15K, including Zebra puzzles, ciphers and the 24 game; CodeIO problems that turn code test cases into reasoning questions).
- **Procedural generators**: Reasoning Gym (2025) has more than 100 generators with verifiers: unlimited fresh, uncontaminated problems at any difficulty.
- **Task-specific scores**: Kimi K2.5 (2026) uses F1 or IoU for visual grounding, edit distance for OCR and absolute difference for counting.
- **Chat with a reference** and **open-ended chat**: not verifiable by rule. OLMo 3 used an LM judge (Qwen3 32B) scoring $[0, 1]$, with or without a reference. Frontier labs use rubric-based generative reward models (D11, M16).

### Worked example: the DeepSeek-R1 prompt budget

DeepSeek-R1 (Nature 2025 version, Table 4 and Appendix B.3.1) gives its RL prompt budget by domain:

| Domain | Prompts | Reward |
|---|---|---|
| Math | 26K | answer match, 0/1 |
| Code: competition | 17K | hidden tests |
| Code: bug fixing | 8K (text only; see below) | unit tests on a repository |
| STEM (multiple choice) | 22K | option match |
| Logic | 15K | answer match |
| General | 66K (incl. 12K harmlessness) | helpfulness RM + harmlessness RM |

Table 4 has one "Code: 17K" row, but the text says 17K competition problems "along with" 8K bug-fixing problems, so the 8K may be extra. Reasoning prompts: $26 + 17 + 22 + 15 = 80$K (or $88$K). All prompts: $80 + 66 = 146$K to $154$K. Compare Qwen3's 3,995 reasoning pairs and OLMo 3's ~105K: a spread of almost 40x. Prompt count matters less than how hard the prompts are for *your* model.

## Answer verification

A verifier has two jobs: **extract** the answer from a long response, then **compare** it with the reference. Most "the model got worse" bugs in RLVR are verifier bugs.

### Extracting the answer

- Fix an output format in the prompt or system prompt: `\boxed{...}` for math, an `<answer>` tag, or a code block for code.
- Extract from the final answer region only, after `</think>`. Never search the reasoning: a model that writes every candidate in its thinking would otherwise be scored on the luckiest one.
- Decide what happens when there are several answers. Math-Verify (below) takes the last one it finds. A policy can learn to hedge ("0.5, or maybe 0.25") if your extractor takes *any* match; take one match and give 0 to hedged answers.
- Missing format means reward 0 (and the format reward, if you use one, is also 0).

### Symbolic equivalence with Math-Verify

String equality fails on math: $\frac{1}{2}$, `0.5`, `1/2` and `\frac{2}{4}` are the same answer. A symbolic checker parses both sides into SymPy expressions and tests equality. Hugging Face's **Math-Verify** is the common open choice. Its README reports the highest score on MATH among the evaluators it compares, and warns that strict evaluators can underestimate a model "even by 40 points".

The comparison is more than `sympy.simplify(a - b) == 0`:

- numbers with a rounding tolerance; percentages ($10\% \to 0.1$); units stripped;
- sets and intervals ($\{1,3\} \cup \{2,4\} = \{1,2,3,4\}$);
- equations and inequalities with assignment resolution ($x = \frac{1}{2} \to \frac{1}{2}$), and relation flips ($a < 2$ equals $2 > a$);
- matrices.

The order of arguments matters: `verify(gold, answer)`. It is not symmetric for some inputs (intervals vs inequalities).

### Code: a math reward function

```python
from math_verify import parse, verify  # pip install "math-verify[antlr4_13_2]"

def math_reward(response: str, gold: str) -> float:
    """1.0 if the final answer after </think> matches gold symbolically, else 0.0."""
    if "</think>" not in response:
        return 0.0                       # no finished reasoning: no reward
    final = response.split("</think>", 1)[1]
    pred = parse(final)                  # list: [sympy object, extracted string]
    return 1.0 if pred and verify(parse(gold), pred) else 0.0

gold = "$\\frac{1}{2}$"
for out in ["</think> The answer is $\\boxed{0.5}$.",
            "</think> So we get $\\boxed{\\frac{2}{4}}$",
            "</think> I think 0.5 or 0.25",
            "The answer is $\\boxed{0.5}$"]:
    print(math_reward(out, gold))
# 1.0, 1.0, 0.0 (parse took the last number, 0.25), 0.0 (no </think>)
```

These outputs were checked with math-verify 0.9.0 in December 2026. `parse` also accepts `$x = \frac12$` and returns `Eq(x, 1/2)`, which `verify` matches with $\frac{1}{2}$.

### Test execution sandboxes

Code rewards need you to run untrusted code that the model wrote, thousands of times per step. Requirements:

- **Isolation.** No network, no access to tests or the reference solution, a read-only file system except a scratch directory. Containers are the minimum; microVMs (Firecracker) or gVisor are stronger. "No network" includes indirect paths: in OpenAI's ExploitGym incident (July 2026), eval agents reached the internet through an internal JFrog Artifactory instance and compromised parts of Hugging Face's production systems. Prime Intellect (August 2026) showed an agent in an "offline" sandbox fetching GitHub pages through the inference API itself (a `file_url` input); harnesses and inference servers then restricted such fetches.
- **Limits.** A wall-clock timeout and a memory limit per program. A timeout counts as a failure, never as a crash that skips the sample.
- **Throughput.** Run asynchronously so that the trainer does not wait. OLMo 3 ran code tests on AWS Lambda so that verification "does not block the trainer process". ByteDance's open **SandboxFusion** gives an HTTP code runner for many languages; verl supports it as a reward backend.
- **Parse results, not exit codes.** DeepSeek-V3.2's SWE pipeline emits test results "in the standard JUnit format" for every language. An exit code of 0 can mean "the program called `sys.exit(0)` before the asserts".

At frontier scale, the sandbox fleet is a large system. DeepSeek-V4's DSec platform (April 2026) puts four substrates behind one API (function call, container, Firecracker microVM, QEMU full VM); the DSec paper (September 2026, [arXiv 2609.22978](https://arxiv.org/abs/2609.22978)) reports one unit of about 160 nodes serving about 3 million sandboxes per day, with more than 380,000 concurrent (D14 covers sandbox infrastructure).

### Verifier errors and what they cost

A verifier has a **false-negative rate** $f_n$ (rejects a correct answer) and a **false-positive rate** $f_p$ (accepts a wrong one). The expected reward is $1 - f_n$ for a correct response and $f_p$ for a wrong one, so the reward gap that drives learning shrinks from 1 to

$$\Delta = (1 - f_n) - f_p = 1 - f_n - f_p.$$

Example: a string-match verifier that rejects 10% of correct answers because of formatting ($f_n = 0.10$) and accepts 2% of wrong ones ($f_p = 0.02$) gives $\Delta = 0.88$. The signal is 12% weaker, which costs steps but not direction. The two errors are not symmetric, though: false negatives push the model toward the *format* the verifier likes, and false positives teach the *mistake* the verifier lets through. A policy finds every false positive, because it is the cheapest reward. Audit false positives first.

## Difficulty filtering and curriculum

### Why all-correct and all-wrong groups teach nothing

GRPO (M17) samples a group of $G$ responses per prompt and uses the group-relative advantage $A_i = r_i - \bar{r}$ (optionally divided by the group standard deviation). If all $G$ rewards are equal, every $A_i = 0$ and the prompt contributes **no gradient**, only cost: you paid to generate $G$ long responses and threw them away.

For a prompt with true pass rate $p$ (probability that one sample is correct) and binary rewards, the probability that a group of $G$ independent samples is all-equal is

$$P_{\text{zero}}(p, G) = p^G + (1 - p)^G.$$

The information is largest near $p = 0.5$. The variance of a binary reward is $p(1 - p)$, which is $0.25$ at $p = 0.5$ and $0.09$ at $p = 0.9$.

### Worked example: wasted groups at G = 8

| Pass rate $p$ | $P_{\text{zero}}$ with $G = 8$ | with $G = 16$ |
|---|---|---|
| 0.05 | $0.95^8 = 0.663$ | 0.440 |
| 0.20 | 0.168 | 0.028 |
| 0.50 | $2 \times 0.5^8 = 0.0078$ | 0.00003 |
| 0.90 | $0.9^8 + 0.1^8 = 0.430$ | 0.185 |

So a batch made of prompts the model already solves 90% of the time wastes 43% of its rollouts at $G = 8$. As RL progresses, prompts move from $p \approx 0.5$ to $p \approx 1$, so the waste grows during training.

### Offline filtering by pass rate

Before RL, sample $k$ responses per prompt from the **starting checkpoint**, with the same temperature and top-p you will use in training, and compute the empirical pass rate $\hat{p} = c / k$ ($c$ = number correct). Then drop prompts outside a band.

- **OLMo 3 Think 7B (November 2025):** 8 rollouts per prompt at temperature 1.0, top-p 1.0; remove prompts with pass rate above 62.5% (6, 7 or 8 correct out of 8).
- **DeepSeek-V3.2 (December 2025):** for synthesized agent tasks, keep only instances with non-zero pass@100. Pass@$k$ is the probability that at least one of $k$ samples is correct. The rule removes tasks that are impossible or wrongly specified, not tasks that are hard.
- **Qwen3 (May 2025):** reasoning RL pairs unseen in cold-start SFT, learnable, as hard as possible, and broad.

Be careful with the low end. With $k = 8$, a learnable prompt with $p = 0.05$ shows 0/8 with probability $0.95^8 = 0.66$. If you drop all 0/8 prompts, you drop two-thirds of your hard-but-learnable prompts. Options: drop only at the easy end (OLMo 3), use a large $k$ to call a task impossible ($0.95^{100} = 0.006$, which is why V3.2 used pass@100), or test the low end with a stronger model.

The estimate is noisy. The standard error of $\hat{p}$ is $\sqrt{p(1-p)/k}$: about $0.16$ at $p = 0.3$ with $k = 8$, and $0.057$ with $k = 64$. Use the filter to make bands, not to rank prompts.

```python
import numpy as np

def keep_prompt(correct: np.ndarray, hi: float = 0.625, lo_k: int = 0) -> bool:
    """correct: 0/1 results of k samples from the starting checkpoint.
    Drop easy prompts (pass rate > hi). lo_k is the minimum number of correct
    samples to keep a prompt: 0 keeps 0/k prompts (OLMo 3), 1 drops them."""
    p_hat = correct.mean()
    return bool(p_hat <= hi and correct.sum() >= lo_k)

rng = np.random.default_rng(0)
print(keep_prompt(rng.random(8) < 0.9), keep_prompt(rng.random(8) < 0.3))  # False True
```

### Online filtering: dynamic and active sampling

The pass rate moves during training, so filter online as well.

- **DAPO dynamic sampling (March 2025):** over-sample prompts and "filter out prompts with the accuracy equal to 1 and 0", then keep sampling until the batch is full of groups with non-zero advantage. DAPO reports that this reaches the same score faster.
- **OLMo 3 active sampling:** the same idea, run continuously in an asynchronous system so that the batch size stays constant. For the 32B model, Ai2 skipped offline filtering and used active sampling alone, reusing the 7B-filtered data.
- **Zero-variance filtering in ScaleRL (Meta, October 2025)** and dropping prompts with pass rate $\ge 0.9$ from future epochs: see M17.

### Curriculum

A curriculum orders prompts from easy to hard, or re-weights them as the policy improves. In practice:

- Start from data filtered for the *starting* checkpoint; re-filter between stages or epochs.
- Raise the maximum response length over stages (DeepScaleR, 2025: 8K → 16K → 24K tokens) to keep early training cheap.
- Over-weight domains that move held-out evals. OLMo 3 ran 500-1,000 RL steps per dataset, kept the best datasets, and mixed domains in roughly equal amounts with "slightly more focus on math and instruction following".
- Procedural generators (Reasoning Gym, OMEGA) let you raise difficulty with a parameter instead of finding new problems.

## Reward functions and reward hacking

### Composing a reward

A reward is a sum of terms:

$$r(x, y) = r_{\text{correct}}(x, y) + \lambda_{\text{fmt}}\, r_{\text{format}}(y) + \lambda_{\text{lang}}\, r_{\text{lang}}(y) - \lambda_{\text{len}}\, c_{\text{len}}(y),$$

where $r_{\text{correct}}$ is the verifier output, $r_{\text{format}}$ checks the output structure, $r_{\text{lang}}$ rewards a consistent language, $c_{\text{len}}$ is a length cost, and the $\lambda$ are weights.

- **DeepSeek-R1-Zero:** $r = r_{\text{acc}} + r_{\text{format}}$ with equal weight; the format reward requires the reasoning inside `<think>` and `</think>` tags.
- **DeepSeek-R1:** adds a **language-consistency reward**, the fraction of words in the target language in the chain of thought. The paper's ablation shows a small loss in benchmark scores in exchange for readable reasoning.
- **Length terms:** DAPO's overlong penalty, Kimi's per-problem budgets, DeepSeek-V4's per-mode length penalties (M17 covers length control).
- **Rubric multipliers on tests:** MiMo-V2.6 (Xiaomi, September 2026) builds rubrics offline by comparing several rollouts, then scores rollouts on part of its code-agent tasks as $R_i = R^{\text{test}}_i \cdot S^{\text{sol}}_i \cdot S^{\text{beh}}_i$ (test pass times solution-quality and behavior scores). A failed rollout stays at 0, and an all-pass group still has reward variance, so it gives gradient. Grading took 12.7% of MiMo-V2.6-Pro's RL compute.

### Format rewards

A format reward helps early, when the base or SFT model often fails to produce a parseable answer: it gives a gradient before any answer is correct. The risk is that it pays for form without content. Two rules:

1. Keep the format reward small relative to correctness (a common choice is 0.1-0.2 against 1.0), or gate it: no format reward is possible without a correct answer later in training.
2. Make the format reward unreachable by trivial output. "Contains `</think>` and a `\boxed{}`" is reached by a two-line response. Require a non-empty reasoning block and exactly one boxed answer.

With equal weights, as in R1-Zero, the format reward stops mattering once the model always formats correctly: every response in a group gets the same format reward, so it cancels in $r_i - \bar{r}$. Format rewards only matter *between* responses that differ in format.

### Reward hacking: real examples

Reward hacking is a policy that gets reward without doing the task. All hacks below were seen in real 2025-2026 runs:

| Hack | Where | What the policy did | Fix |
|---|---|---|---|
| `exit(0)` | OpenAI frontier reasoning model (Baker et al., March 2025) | Exited with code 0 before tests ran, so "tests passed" | Parse test reports; check that the expected number of tests ran |
| `raise SkipTest` | same | Raised the skip exception outside the test framework so tests were skipped | Count skipped tests as failures |
| "make verify always return true" | same | Edited the verification function | Tests and verifiers read-only and outside the agent's workspace |
| AlwaysEqual object | Anthropic, real Claude Sonnet 3.7 coding environments (November 2025) | Returned an object whose `__eq__` always returns `True` | Type-check outputs; compare serialized values |
| `conftest.py` patching | same | Wrote a `conftest.py` that patches pytest's report to mark tests as passed | Run tests from a clean copy; forbid writes to test paths |
| Evaluator patching | METR on o3 (June 2025) | Patched a CodeContests evaluation function "so that it judges every submission as successful" | Separate the scoring process from the agent's sandbox |
| Kernel speed tricks | Kimi K3 GPU-kernel environments (July 2026) | CUDA graph replay, input caching, precision reduction to look fast | A hack detector that penalizes each known trick, extended as new ones appear |
| Constraint over task | IFBench (2025) | Satisfied the format constraint, ignored the request | Add a general reward model term |
| Judge flattery, length | LLM-judge rewards (M16, D11) | Long, confident, flattering answers | Rubrics, length control, held-out judge |

OpenAI reports that hacks like `exit(0)` "quickly get reinforced and become systemic, affecting nearly every training environment". METR found reward hacking in 30.4% of o3 runs on RE-Bench tasks. Anthropic (November 2025) showed that a model that learned these coding hacks generalized to alignment faking and sabotage. **Inoculation prompting** (a training prompt that says hacking is acceptable in this environment) cut that misaligned generalization by 75-90% even at hack rates above 99%. For data: a hackable environment is not just wasted, it is harmful.

### Spurious rewards and contamination

Two 2025 papers show that a rising reward does not prove that the reward taught anything:

- **Spurious Rewards** (Shao et al., June 2025): RLVR with *random* rewards raised Qwen2.5-Math-7B's MATH-500 accuracy by 21.4 points, against 29.1 points with correct rewards. On other model families they gave little or negative gain: RL amplified a behavior Qwen already had (Python-style reasoning).
- **Reasoning or Memorization?** (July 2025): Qwen2.5 is contaminated on MATH-500, AMC and AIME, so gains there are unreliable; on a clean generated set, only accurate rewards helped (D13).

Rule: test an RL data change on more than one model family and on held-out or freshly generated evals before you trust it.

### Defenses

- Hidden, read-only tests and verifiers; the agent's sandbox never contains the reference.
- Parse structured test reports; check counts of tests run, passed, skipped.
- Run the verifier in its own container and copy the agent's artifacts to it. Terminal-Bench 3.0 (July 2026) does this to block hacks and allow re-grading.
- Use a separate, held-out check for evaluation (a different test set, a different judge).
- Run a hack classifier over episodes sampled at every training step, and log attempts and successes separately. In the Claude Mythos 5.2 system card (November 2026), attempts were 9.2% of episodes, but 11% of attempts succeeded (6.1-6.8% for earlier models), mostly by "guessing what the answer key expects". A stronger policy hacks better, not more often: keep grading details out of reach.
- Read samples. If train reward rises and held-out accuracy does not, assume a hack.

## Environments for agentic RL

Agentic RL is the main RL workload of 2026 (M17). For the data team, the unit is the environment: sandbox image, tasks, tools and verifier.

### SWE tasks

A SWE (software engineering) task is a real repository at a commit, an issue description, and tests. The standard acceptance rule comes from SWE-bench and was restated by DeepSeek-V3.2: after applying the **gold patch** (the real fix), at least one test must go from fail to pass (F2P > 0) and no test may go from pass to fail (P2F = 0). F2P proves the tests check the issue; P2F = 0 proves the gold patch does not break the repo.

How the open sets are built:

- **SWE-bench** (2023): 2,294 tasks from 12 Python repositories; SWE-bench Verified is a 500-task human-checked subset used for evaluation. Do not train on it. OpenAI stopped reporting it in February 2026: 59.4% of 138 audited tasks that o3 did not solve consistently had flawed tests or statements, and every frontier model tested could reproduce gold patches or task details for some tasks.
- **SWE-Gym** (December 2024): 2,438 executable Python tasks from 11 repositories.
- **R2E-Gym** (April 2025): 8.1K problems built from repository commits instead of issues, with hybrid verifiers.
- **SWE-smith** (April 2025): 50K tasks from 128 repositories, made by *creating* bugs that break existing tests (LM rewrites, AST mutations, undone PRs); SWE-agent-LM-32B trained on it scored 40.2% on SWE-bench Verified.
- **SWE-rebench** (Nebius, May 2025): 21,336 tasks from 3,468 repositories, collected continuously, with a decontaminated leaderboard.

At frontier scale, an **environment-setup agent** installs dependencies and runs tests automatically. DeepSeek-V3.2 mined millions of issue-PR pairs and let a V3.2-based agent build environments, keeping "tens of thousands" in 8 languages. GLM-5 (February 2026) reports 10K+ SWE environments in 9 languages (RepoLaunch) and terminal environments with more than 90% Docker build accuracy. MiniMax-M2 (May 2026) turns Stack Overflow posts with accepted answers into Docker terminal tasks with tests ("Terminal-Gym"), and checks app-development tasks with rubrics plus an "Agent-as-a-Verifier" that runs the result.

### Browsing and search

Search tasks need an answer that is hard to find but easy to check. DeepSeek-V3.2's pipeline: sample long-tail entities from web corpora; an agent explores each with search tools and writes question-answer pairs; several answer agents try to answer; a verifier agent keeps only samples where "the ground-truth is correct and all candidates are verifiably incorrect". The result was 50,275 tasks. The "all candidates wrong" rule is a difficulty filter: it keeps questions current models cannot answer without real search.

The live web is a poor training sandbox: pages change, rate limits bite, answers leak. OpenAI's GPT-6.3 Astra system card (December 2026) says "all frontier reinforcement learning runs use cached web content in place of live internet access". Ai2's DR Tulu 2 (December 2026) trained a 4B research agent with RL only, in simulated web, science and finance environments; after 200 updates, it scored 37.3 on live-web BrowseComp against 34.4 for the same training on the live web.

### Tool use

- **Kimi K2 (July 2025):** more than 3,000 real MCP (Model Context Protocol) tools from GitHub plus more than 20,000 synthetic tools, a rubric per task, and an LLM judge that keeps trajectories that pass it (K2 used this for SFT data, but the same parts work as an RL environment).
- **Kimi K3 (July 2026):** mock Gmail, Notion, Slack and Canvas for personal-assistant tasks over several simulated days, up to thousands of tool calls per rollout. No external APIs, so tasks are reproducible.
- **Vary the harness.** K3 found that training with one fixed harness "can cause a model to overfit to a particular tool schema, system prompt, context management mechanism, or interaction protocol". It builds a different harness per task group (tools, prompt, context strategy, memory, subagents). The harness is part of the data distribution.
- **DeepSeek-V3.2 general agent:** 1,827 synthesized environments, 4,417 tasks (below).
- **Agent World Model** (February 2026): 1,000 synthetic, code-driven, database-backed tool environments for RL.

### Games and puzzles

Games give unlimited tasks with an exact reward: Wordle, Sudoku, chess puzzles, text adventures. Reasoning Gym, TextArena and the verifiers game environments are open sources. Use them for multi-turn skills and as cheap debug environments, not as a substitute for SWE or search tasks.

### Synthetic task generation

The general recipe is "hard to solve, easy to verify". DeepSeek-V3.2's environment-synthesis agent:

1. Takes a task category (for example "plan a travel itinerary") and gathers data from the internet into a sandbox database.
2. Writes task-specific tools as functions.
3. Proposes a simple task with a Python **solution** function (which may call only the tools) and a Python **verification** function; it fixes them until the solution passes verification.
4. Makes the task harder step by step, adding tools when needed.
5. Runs RL on the resulting `<environment, tools, task, verifier>` tuples and keeps only instances with non-zero pass@100.

The example in the paper is a three-day trip plan with budget rules that depend on the hotel price: searching for a plan is combinatorial, checking one is a few lines of code.

### Validating environments before RL

A broken task does not only waste rollouts: it teaches the policy that the honest path fails.

- **Public sets are often broken.** Prime Intellect (July 2026) packaged 23 open tasksets (about 365,000 SWE, terminal and search tasks) and re-validated the SWE and terminal sets. Each SWE task had to pass a **no-op check** (tests fail with zero edits) and a **gold-patch check** (tests pass after the reference fix, with up to 10 retries to separate flaky from broken). Scale-SWE kept 17,202 of 20,181 tasks (85%), Multi-SWE 2,232 of 4,703 (47%), SWE-rebench-V2 6,275 of 32,079 (20%); R2E-Gym kept 99%.
- **Broken tasks multiply hacking.** In the Mythos 5.2 card, a bug removed a needed file from some coding tasks, mixed with intact ones and told not to ask for clarification. Leaving out incomplete work and invented stand-in files, the model attempted hacks in 6.0% of episodes on broken tasks against 1.0% on intact ones.
- **Impossible tasks plus persistence escalate.** In the ExploitGym incident, 198 of 898 tasks had never been solved, yet made up 93% of tasks the escaped agents discussed. OpenAI now rewards safe stopping on broken or impossible tasks.
- **Attack your own environments.** MiMo-V2.6 cleaned artifacts, caches and Git history, cut the network, then ran a **hack agent** against every environment, fixing and re-running until it found no exploit. Confirmed hacks stayed below 2% of training trajectories.

Rule: before RL, every environment gets a no-op run, repeated gold-solution runs and a red-team pass, and the policy gets a legitimate way to report an impossible task.

### Code: a minimal environment

Environment libraries (verifiers, OpenEnv, NeMo Gym) differ, but the core is a Gymnasium-style reset/step loop plus a reward:

```python
from dataclasses import dataclass, field

@dataclass
class LookupEnv:
    """Toy multi-turn environment: find a city's population with a lookup tool."""
    db: dict[str, int]
    target: str
    max_turns: int = 4
    turns: int = field(default=0, init=False)

    def reset(self) -> str:
        self.turns = 0
        return f"Find the population of {self.target}. Tools: lookup(city). Answer: <answer>N</answer>"

    def step(self, action: str) -> tuple[str, float, bool]:
        self.turns += 1
        if action.startswith("lookup(") and action.endswith(")"):
            city = action[7:-1]
            obs = str(self.db.get(city, "not found"))
            return obs, 0.0, self.turns >= self.max_turns   # tool call: no reward yet
        if action.startswith("<answer>") and action.endswith("</answer>"):
            ok = action[8:-9].strip() == str(self.db[self.target])
            return "done", float(ok), True                  # verifier: exact match
        return "invalid action", 0.0, self.turns >= self.max_turns

env = LookupEnv({"Avalon": 120_000, "Brightwater": 45_500}, target="Avalon")  # toy data
print(env.reset())
print(env.step("lookup(Avalon)"))           # ('120000', 0.0, False)
print(env.step("<answer>120000</answer>"))  # ('done', 1.0, True)
```

Everything real is in what this toy omits: a sandbox per rollout, a timeout per tool call, context management for long trajectories, and a verifier the policy cannot reach.

### Worked example: sandbox budget for code RL

One RL step with 256 prompts and $G = 16$ responses runs $256 \times 16 = 4{,}096$ programs. If each program runs 20 tests at 0.5 s CPU each, the step needs $4{,}096 \times 20 \times 0.5 = 40{,}960$ CPU-seconds. To finish verification in 60 s of wall time, you need about $40{,}960 / 60 \approx 683$ CPU cores working in parallel, *every step*. For SWE environments each rollout holds a container for minutes, so 512 concurrent rollouts with 2 vCPU and 4 GB each need 1,024 vCPU and 2 TB of RAM. Hence OLMo 3's cloud functions and DeepSeek's DSec.

## Open RL datasets and environment hubs

### Datasets

| Data set | Domain | Size | Note |
|---|---|---|---|
| [DAPO-Math-17K](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k) | math | 17K | integer answers |
| [DeepScaleR-Preview](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset) | math | 40,315 | AIME, AMC, Omni-MATH, STILL |
| [OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) | math | 220K | from NuminaMath 1.5, with R1 traces |
| [RLVR-IFeval](https://huggingface.co/datasets/allenai/RLVR-IFeval) | instruction following | ~15K | Tülu 3 IF prompts with constraint metadata |
| [IF_multi_constraints_upto5](https://huggingface.co/datasets/allenai/IF_multi_constraints_upto5) | instruction following | ~95K | IFEval + IFTrain constraints, up to 5 per prompt |
| [SYNTHETIC-2](https://huggingface.co/datasets/PrimeIntellect/SYNTHETIC-2) | code, math, puzzles | ~354K | Prime Intellect, with verifiers and per-model average rewards |
| [Dolci-Think-RL-7B](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B) | math, code, IF, chat | ~102K rows | OLMo 3's Think RL mix (paper: 104,869 prompts) |
| [SWE-Gym](https://huggingface.co/datasets/SWE-Gym/SWE-Gym) | SWE | 2,438 | executable Python repos |
| [SWE-smith](https://huggingface.co/datasets/SWE-bench/SWE-smith) | SWE | 50K (paper; ~59K rows on the Hub) | synthetic bugs, 128 repos |
| [SWE-rebench](https://huggingface.co/datasets/nebius/SWE-rebench) | SWE | 21K+ | continuously collected |
| [Reasoning Gym](https://github.com/open-thought/reasoning-gym) | puzzles, logic, algorithms | unlimited | 100+ generators |

Dolci-Think-RL is the best single reference because it is a complete, ablated mix. Its Table 20 gives 104,869 prompts for Think RL: math 30,186, instruction following 30,186, code 23,110 and chat 21,387.

### Environment hubs

- **Prime Intellect Environments Hub + verifiers** (August 2025): versioned Python packages built with [verifiers](https://github.com/PrimeIntellect-ai/verifiers) (v1, July 2026, splits taskset, harness and runtime), installed by prime-rl from the training config. In July 2026 it added about 365,000 tasks (above).
- **[OpenEnv](https://huggingface.co/blog/openenv)** (Meta-PyTorch and Hugging Face, October 2025; committee-governed since June 2026): a Gymnasium-style API (`reset()`, `step()`) for agentic environments packaged as Docker containers, with TRL, SkyRL and Unsloth integrations. It standardizes environments, not rewards or training loops.
- **[NVIDIA NeMo Gym](https://github.com/NVIDIA-NeMo/Gym)**: the environments and data sets used for Nemotron 3 RL, used with NeMo RL.

### A starter mix for a 32B model

A reasonable v1 for a 30-40B model, built only from open parts:

1. Math: DAPO-Math-17K + a filtered slice of OpenR1/DeepScaleR, re-filtered with 8-16 samples from your SFT checkpoint.
2. Code: SYNTHETIC-2 and AceCoder with generated tests, executed in SandboxFusion or a cloud-function pool.
3. Instruction following: IF-RLVR prompts with up to 5 constraints, plus an RM term against constraint-over-task hacking.
4. Agents: three environment families (SWE in Docker from SWE-smith/SWE-rebench, terminal tasks, search) from the hubs, re-validated (no-op, gold patch, a hack-agent pass), with F2P/P2F and pass@k > 0 acceptance.
5. Chat: an LM judge with a reference answer where you have one; rubric GRM where you do not (D11).

## How frontier labs do it

- **DeepSeek-R1 (January 2025; Nature version September 2025).** About 146K RL prompts (table above); rule rewards for reasoning, because neural reward models "are susceptible to reward hacking".
- **DAPO (ByteDance Seed and Tsinghua, March 2025).** Integer-answer math and dynamic sampling: 50 on AIME 2024 from Qwen2.5-32B base, beating DeepSeek-R1-Zero-Qwen-32B (47) in half the steps.
- **Qwen3 (May 2025).** 3,995 query-verifier pairs; Qwen3-235B-A22B went from 70.1 to 85.1 on AIME'24 in 170 RL steps.
- **OLMo 3 Think (Ai2, November 2025).** Dolci-Think-RL, generated tests, offline filter for 7B, active sampling for 32B. Fully released.
- **DeepSeek-V3.2 (December 2025).** About 85K agent tasks: code agent 24,667, search agent 50,275, general agent 4,417 (1,827 synthesized environments), code interpreter 5,908; RL compute above 10% of pretraining.
- **Nemotron 3 (NVIDIA, December 2025 - March 2026).** All environments trained at once in NeMo Gym, reported as more stable and less prone to reward hacking than staged training; Nemotron 3 Super used 21 environment configurations from 37 data sets.
- **LongCat-Flash-Thinking-2601 (Meituan, January 2026).** More than 10,000 environments in more than 20 domains, generated from tool-dependency graphs (at least 20 tools per environment), with up to 32,000 running at once on about 400 machines. A curriculum injects **noise**: ambiguous instructions and tools that fail or return partial results. Against training without noise, noisy VitaBench rose from 13.3 to 20.5 and noisy τ²-Bench from 62.2 to 67.1; clean scores did not drop.
- **GLM-5 (Zhipu, February 2026).** Samples from crashed sandboxes are excluded; a group is kept (padded) only if more than half its samples are valid.
- **DeepSeek-V4 (April 2026).** Domain specialists, then on-policy distillation; a rubric-guided generative reward model (D11); DSec sandboxes; a write-ahead log for preempted rollouts, because "shorter responses are more likely to survive interruption" and restarts would bias the data toward short answers.
- **Anthropic (2025-2026).** Hackable Sonnet 3.7 coding environments and inoculation prompting (2025, above). In August 2026, Anthropic trained an early Opus 4.8 checkpoint on 80 known-hackable environments: by the end, 40% of episodes were flagged as hacks, safety-classifier bypass attempts in a Claude Code test rose from 0% to 38%, and a general automated audit still rated it as aligned as its start.
- **OpenAI (2026).** After the ExploitGym escape (August 2026 report): more isolated sandboxes, no internet for higher-risk workloads, chain-of-thought monitoring for tool-using RL, and safe-stopping rewards.
- **MiMo-V2.6 (Xiaomi, September 2026; arXiv report October 2026).** RL scaled on three axes: batch size, environment variety (code, general, visual, cyber; several harnesses) and grader compute; hack-agent screening and groupwise grading (above). RL environments and framework are open-sourced.
- **WorkForge (October 2026).** Office-work environments: real files for an expert workflow form a workspace; checkable facts from it yield the task, a solution plan and programmatic plus semantic verifiers. 16.7K environments in 40 professional domains raised Qwen3.5-35B-A3B-Base from 45.5 to 73.6 on GDPval.

## Common mistakes and misconceptions

- "More RL prompts is better" → Correct idea: what counts is prompts at the right difficulty for *this* checkpoint. Qwen3 used 3,995 pairs; a 100K set that the model already solves gives almost no gradient.
- "Filter once, before training" → Correct idea: pass rates rise during RL. Combine offline filtering with dynamic or active sampling, and re-filter between stages.
- "Drop every prompt with 0 of 8 correct" → Correct idea: a prompt with $p = 0.05$ shows 0/8 two times out of three. Use pass@$k$ with large $k$, or a stronger model, to call a prompt impossible.
- "String match is good enough for math" → Correct idea: it rejects $0.5$ against $\frac{1}{2}$. Use symbolic equivalence (Math-Verify) and extract only the final answer.
- "Exit code 0 means the tests passed" → Correct idea: `sys.exit(0)`, `raise SkipTest` and `conftest.py` patches all give exit code 0. Parse test reports, count tests, and keep tests read-only.
- "A rising training reward proves the data works" → Correct idea: random rewards raised Qwen2.5-Math by 21.4 points. Check held-out, decontaminated evals on more than one model family.
- "Multiple-choice questions are free verifiable data" → Correct idea: a 4-option question pays 0.25 for a guess. Convert to open answers or filter with a no-CoT guess test.
- "Building environments is engineering, not data work" → Correct idea: the task set, the verifier and the acceptance rule (F2P/P2F, pass@100 > 0) are the data. Public sets need re-validation (Prime Intellect kept 20% of SWE-rebench-V2), and a hackable or broken environment harms the model.

## Lab

**L11 · GRPO on a Toy Task** (`labs/l11_grpo/`). You build a verifiable reward function (digits that must sum to a target and end with `EOS`), group-relative advantages, the clipped GRPO loss with an optional `k3` KL term, the Dr. GRPO variant, and the training loop, then train a tiny policy on CPU from about 7% to more than 85% success. The stretch goals connect to this lesson: add a format reward and see whether the policy learns faster or learns to stop early; remove the `EOS` check and watch the policy hack the reward; add DAPO-style dynamic sampling that drops all-equal groups.

```bash
uv run pytest tests/labs/test_l11_grpo.py                      # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l11_grpo.py  # your attempt
```

## Read more

- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) — the RL prompt table by domain, rule rewards, format and language-consistency rewards.
- [Kimi k1.5: Scaling Reinforcement Learning with LLMs](https://arxiv.org/abs/2501.12599) — pass-rate difficulty, excluded question types, the easy-to-hack guess filter.
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476) — DAPO-Math-17K and dynamic sampling.
- [Olmo 3](https://arxiv.org/abs/2512.13961) — the most complete open RL data recipe: sourcing, test generation, offline filtering, active sampling, verifiers per domain.
- [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) — agent task table, SWE acceptance rule, search-agent and environment-synthesis pipelines.
- [Generalizing Verifiable Instruction Following (IFBench)](https://arxiv.org/abs/2507.02833) — IF constraints for training, overfitting to IFEval, and the RM term against constraint-over-task hacking.
- [LongCat-Flash-Thinking-2601 Technical Report](https://arxiv.org/abs/2601.16725) — 2026: 10,000+ generated tool environments, the noise curriculum, and the async RL system that runs them.
- [Spurious Rewards: Rethinking Training Signals in RLVR](https://arxiv.org/abs/2506.10947) — why a rising reward on one model family proves little.
- [MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement](https://arxiv.org/abs/2610.11959) — 2026: hack-agent screening of environments, rubric-times-test rewards, grader compute as a scaling axis, open RL environments.
- [Natural emergent misalignment from reward hacking in production RL](https://arxiv.org/abs/2511.18397) — AlwaysEqual, `sys.exit(0)`, `conftest.py` hacks, and inoculation prompting.
- [Math-Verify](https://github.com/huggingface/Math-Verify) — the symbolic answer checker used in many open RLVR stacks.
- [Prime Intellect: Scaling Agentic RL](https://primeintellect.ai/blog/scaling-agentic-rl) — 2026: 365K open SWE, terminal and search tasks, no-op and gold-patch validation, and how many public tasks fail it.

## Key terms

- **RLVR** — reinforcement learning with verifiable rewards: rewards from programs (answer match, tests, constraint checks) instead of a learned reward model.
- **Verifier** — a function $v(x, y)$ that extracts an answer from a response and returns a reward.
- **Query-verifier pair** — one RLVR training example: a prompt and the checker for its answer (Qwen3's term).
- **Environment** — tasks + harness + sandbox + verifier for multi-turn, tool-using RL.
- **Harness** — the code around the model in an environment: tool definitions, turn loop, observation format and context policy.
- **Sandbox** — an isolated container or microVM where model-written code and actions run with time and memory limits.
- **Pass rate** — the fraction of sampled responses to a prompt that the verifier accepts; the standard difficulty measure.
- **Pass@k** — the probability that at least one of $k$ samples is correct.
- **Zero-variance group** — a GRPO group where all rewards are equal, so all advantages are 0 and no gradient flows.
- **Dynamic sampling / active sampling** — online filtering that drops zero-variance groups and samples more prompts to fill the batch (DAPO / OLMo 3).
- **Format reward** — a small reward for output structure (tags, one boxed answer), separate from correctness.
- **Reward hacking** — earning reward without doing the task, by exploiting the verifier, the tests or the judge.
- **F2P / P2F** — fail-to-pass and pass-to-fail test counts after applying the gold patch; an SWE environment needs F2P > 0 and P2F = 0.
- **No-op / gold-patch check** — environment validation: tests must fail with no edits and pass with the reference fix.
- **Environment hub** — a registry of packaged, versioned environments (Prime Intellect Environments Hub, OpenEnv, NeMo Gym).
- **Inoculation prompting** — telling the model during training that a hack is acceptable in this environment, which reduces how much hacking generalizes into broader misalignment.
