# Free GPUs for the labs

How to get free (or almost free) GPU time for this course, and how to run the labs there.

All facts were checked on the official pages on **2026-12-19**. Free offers change often. Check the link before you plan around a number.

## Short answer

### Do you need a GPU?

**No.** Every lab (L01-L22) runs on a laptop CPU. Every lab's tests finish in under 60 s on a CPU. You can finish the whole course with no GPU.

A GPU helps only in these places. Each lab's README (`labs/l*/README.md`) has the details.

| Lab | What a GPU adds | GPUs needed |
| --- | --- | --- |
| L18 (pretrain run) | A longer run on TinyStories: an 11M-parameter model, 1,500 steps, val loss about 1.8. The README guesses 10-15 min on a T4. | 1 |
| L17 (parallelism) | The same DDP, ZeRO and tensor-parallel code on real GPUs with NCCL (NVIDIA's library for GPU-to-GPU messages), not gloo on CPU. | 2 |
| L19 (FlashAttention, profiling) | Real CUDA timings and the CUDA profiler, and an MFU against a real GPU peak. | 1 |
| L20, L21 (Muon, muP, MLA, quantization) | The READMEs have no GPU notes. A GPU helps only if you make the sweeps or the models much bigger yourself. | 1 |

The other labs gain nothing that matters from a GPU.

### Best free picks

1. **Kaggle Notebooks.** Free. You get **2 x NVIDIA T4** (16 GB each) in one machine. This is the only free option here that runs the 2-GPU L17 lab. Recipe: [Recipe 1](#recipe-1-kaggle-2-x-t4).
2. **Google Colab (free tier).** Free. You get 1 GPU, when one is free. Google does not publish the type or the limits. Recipe: [Recipe 2](#recipe-2-google-colab).
3. **Modal Starter plan.** $30 of free compute each month, on any GPU type, with up to 8 GPUs in one container. It is code, not a notebook.

### Your two leads

**Thinking Machines (Tinker).** Tinker is **not** free GPUs. It is a managed fine-tuning service. You write the training loop on your own computer. Tinker runs the forward and backward passes on its own GPU clusters. It trains **LoRA** adapters (small low-rank weight updates, lesson M15), not full models. You never get a CUDA device, so you cannot run this course's PyTorch labs on it.

- **Free tier:** yes. One free model, `thinkingmachines/Inkling-2-Mini:peft:65536:free`. The pricing page says: "Free training and sampling have a 64K context limit and are subject to rate limits." It also says: "Prepaid accounts must have a positive balance to use the free tier." The page shows no sign-up credit. (A "$150 for new users" claim on other sites is not on the official page.)
- **Good for:** after the post-training lessons (M15-M17, labs L08-L11), you can run real SFT, DPO-style or RL fine-tuning on a real model. Tinker has cross-entropy, importance sampling, PPO, CISPO, DRO and GSPO losses, and custom losses.
- **Grants:** the Teaching grant gives $250 in Tinker credit per student, but an **instructor** must apply for a class. A solo learner does not fit it. Research grants start at $5,000. Both are assessed on a rolling basis. The Safety grants (closed 2026-09-25) and the Interactivity grants (closed 2026-06-19) are closed.
- Links: [pricing](https://thinkingmachines.ai/tinker/pricing/), [docs](https://tinker-docs.thinkingmachines.ai/), [research and teaching grants](https://thinkingmachines.ai/news/tinker-research-and-teaching-grants/).

**White Circle (whitecircle.com).** White Circle is an AI safety company. It sells a real-time "control layer" for AI apps: red teaming, policy enforcement and analytics. It gives **no free GPUs**. Its homepage has no free tier, no credits, no grants and no student program. You can only "Request a demo". It does publish **Halo**, an open-source framework for post-training open models. Halo is free software, but you must bring your own GPUs. Link: [whitecircle.com](https://whitecircle.com/).

## Free options at a glance

"Checked" is the date we read the official page. Items we could not confirm on an official page are left out.

### Free GPU for anyone

| Name | What you get | Limits | Who qualifies | Link | Checked |
| --- | --- | --- | --- | --- | --- |
| Kaggle Notebooks | Jupyter notebook with "GPU T4 x2": 2 separate T4 cards (16 GB each), 4 CPU cores, 29 GB RAM. The P100 was retired on 2026-09-15. | 12 h per session. 20 min idle timeout in an interactive session. 20 GB of saved output in `/kaggle/working`. A weekly GPU quota (the docs give no number; see your account settings). T4: no fast bf16, no FlashAttention-2. | Anyone with a free Kaggle account. Phone check for GPU: widely reported, not in the docs. | [docs](https://www.kaggle.com/docs/notebooks), [P100 retirement](https://www.kaggle.com/discussions/product-announcements/735239) | 2026-12-19 |
| Google Colab (free) | Jupyter notebook with 1 GPU, "best effort". `uv` is already installed. | At most 12 h per session. GPU access is "heavily restricted" and the limits are not published. Idle timeout. No SSH. The disk is wiped at the end. | Any Google account. | [FAQ](https://research.google.com/colaboratory/faq.html) | 2026-12-19 |
| Modal Starter | $30 of free compute each month. T4, L4, A10, L40S, A100, H100, B200 and more. Up to 8 GPUs per container (A10: up to 4). | $30 buys about 55 T4-hours, 27 h of 2 x T4, 40 L4-hours or 7 H100-hours. No notebooks (Modal Notebooks were shut down). | Anyone with a Modal account. (Whether you must add a card is not stated.) | [pricing](https://modal.com/pricing), [GPU guide](https://modal.com/docs/guide/gpu) | 2026-12-19 |
| AMD Developer Cloud | $100 of credit on an AMD Instinct MI300X (192 GB). | Expires 30 days after deposit. Only for MI300X. When the credit ends, the VM and its data are **destroyed**. It uses ROCm, not CUDA: CUDA-only code may need changes (`torch.distributed` "nccl" runs on RCCL there). | Members of the free AMD AI Developer Program whose request is approved (2-3 business days; they ask for a public LinkedIn or GitHub profile). | [Developer Cloud](https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html), [how to claim](https://www.amd.com/en/developer/resources/technical-articles/2026/how-to-claim-amd-cloud-credits.html) | 2026-12-19 |
| Tinker free tier | Free LoRA fine-tuning and sampling of one model (Inkling-2-Mini) through an API. | 64K context, rate limits, one model. No raw GPU. Prepaid accounts need a positive balance. | Anyone with a Tinker account. | [pricing](https://thinkingmachines.ai/tinker/pricing/) | 2026-12-19 |
| Hugging Face ZeroGPU | A slice of an RTX Pro 6000 (48 GB or 96 GB) inside a Gradio Space, only while one function runs. | 5 GPU-minutes per day on a free account. 60 s per call by default. Gradio only. For demos, not training. Hosting rules conflict: one doc says a free account (verified email, older than 30 days) can host 2 ZeroGPU Spaces; another says a new GPU Space needs a paid plan. | Anyone can use Spaces. See the note on hosting. | [ZeroGPU docs](https://huggingface.co/docs/hub/spaces-zerogpu) | 2026-12-19 |

### Looks free, but gives no free GPU time

| Name | Why it does not help | Link | Checked |
| --- | --- | --- | --- |
| White Circle | AI safety product. No free tier, credits or GPUs. Only the open-source Halo framework (bring your own GPUs). | [whitecircle.com](https://whitecircle.com/) | 2026-12-19 |
| Lightning AI Free | Free plan: 1 free **CPU** Studio that restarts every 4 h, 50 GB disk, no card, phone number needed. GPUs are pay-as-you-go. The Free plan lists no free credits. Only 1 GPU per Studio. | [pricing](https://lightning.ai/pricing) | 2026-12-19 |
| Amazon SageMaker Studio Lab | Closed to new customers. Existing users keep 4 GPU-hours per 24 h. | [docs](https://docs.aws.amazon.com/sagemaker/latest/dg/studio-lab-overview.html) | 2026-12-19 |
| Deepnote Free | CPU only. GPU machines need the paid Team plan. | [pricing](https://deepnote.com/pricing) | 2026-12-19 |
| Google Cloud free trial | $300 for 90 days, but you cannot add GPUs until you upgrade to a paid account. Then charges apply after the credit. | [docs](https://docs.cloud.google.com/free/docs/free-cloud-features) | 2026-12-19 |
| AWS Free Tier | $100 credit, up to $100 more from tasks, for up to 6 months. The doc does not say if GPU instances are allowed on the Free plan. | [docs](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html) | 2026-12-19 |
| Azure free account | $200 for 30 days. The page does not mention GPUs. | [page](https://azure.microsoft.com/en-us/pricing/purchase-options/azure-account) | 2026-12-19 |
| Azure for Students | $100 for 12 months, no card, full-time students. The page does not mention GPUs. | [page](https://azure.microsoft.com/en-us/free/students) | 2026-12-19 |
| AWS Educate | Free training and labs only. No credits. | [page](https://aws.amazon.com/education/awseducate/) | 2026-12-19 |
| GitHub Student Developer Pack | Partner offers for students. No GPU offer we could confirm. | [page](https://education.github.com/pack) | 2026-12-19 |
| Together AI | No free trial for new accounts. The first purchase must be at least $15. | [billing docs](https://docs.together.ai/docs/billing) | 2026-12-19 |
| Inference.net grants | Up to $10,000, but only for inference APIs, not training. For open-source AI projects. | [page](https://inference.net/grants) | 2026-12-19 |

## Recipe 1: Kaggle (2 x T4)

### Set up the notebook

1. Sign in at [kaggle.com](https://www.kaggle.com/). Make a new notebook.
2. In the right panel, open **Settings → Accelerator** and pick **GPU T4 x2**. (Kaggle may ask you to verify a phone number first. Many users report this, but the docs do not say it.)
3. Internet is on by default for new notebooks. If `git clone` fails, check the Internet switch in the same settings panel.

In a notebook, a line that starts with `!` runs a shell command. Each `!` line runs in a new shell, so `!cd` does not last. Use `%cd` to change folder.

### Get the code and the environment

Run each block in its own cell.

```bash
!nvidia-smi                      # you should see two Tesla T4 cards
!git clone https://github.com/shreyasvinaya/learn_llms
%cd /kaggle/working/learn_llms
!pip install -q uv
```

Put the virtual environment outside `/kaggle/working`. Kaggle saves everything in that folder as output (20 GB at most), and PyTorch with its CUDA libraries is several GB.

```bash
%env UV_PROJECT_ENVIRONMENT=/tmp/learn_llms_venv
!uv sync --frozen
!uv run --frozen python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

`uv sync --frozen` installs the exact versions in `uv.lock`, including `pytest`. The last line must print `True 2`.

**If it prints `False`:** the PyTorch in `uv.lock` (2.16, built for CUDA 13) may need a newer NVIDIA driver than the machine has. Use the PyTorch that Kaggle already has instead (Plan B):

```bash
!pip install -q pytest
!python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

Then, in every command below, write `python` (or `python -m pytest`) instead of `uv run --frozen python` (or `uv run --frozen pytest`), and plain `torchrun` instead of `uv run --frozen torchrun`. Kaggle's PyTorch may be older than the lock file, so a test that uses a very new PyTorch call can fail. If that happens, run that test on your laptop.

### Run a lab's tests

```bash
!uv run --frozen pytest tests/labs/test_l18_pretrain_run.py -q                      # reference
!LAB_TARGET=exercise uv run --frozen pytest tests/labs/test_l18_pretrain_run.py -q  # your code
```

The tests always run on CPU, so they take about the same time as on a laptop. Push your edited `exercise.py` files to your own fork, and clone the fork, so your work is in the notebook.

### Run the L18 pretraining on the GPU

This is the TinyStories run from `labs/l18_pretrain_run/README.md`, with `--device cuda` and the output in `/kaggle/working`:

```bash
!uv run --frozen python -m labs.l18_pretrain_run.solution --dataset tinystories \
  --vocab-size 2048 --tokenizer-bytes 1000000 \
  --d-model 384 --n-layers 6 --n-heads 6 --n-kv-heads 2 --ffn-hidden 1024 \
  --seq-len 256 --batch-size 64 --steps 1500 --warmup 100 --max-lr 1e-3 --min-lr 1e-4 \
  --eval-every 250 --eval-batches 16 --ckpt-every 500 \
  --device cuda --out-dir /kaggle/working/runs/l18_ts
```

- Use `labs.l18_pretrain_run.exercise` to run your own code.
- The T4 has no native bf16, so the run prints a note and trains in fp32.
- It uses one GPU. The second T4 waits.
- Run the same command again and it resumes from `ckpt.pt` in `--out-dir`. Add `--no-resume` for a fresh run.
- `--help` lists all flags.

**Long runs.** An interactive session stops after 20 min with no activity. For a long run, use **Save Version**, then **Save & Run All**. It runs the whole notebook in the background. It must finish in 12 h. Files in `/kaggle/working` are kept as the notebook's output. To go on later, add that output as input to a new notebook, copy `ckpt.pt` back into an `--out-dir`, and run the command again.

### Run L17 on 2 GPUs with NCCL

`torchrun` starts one process per GPU. It gives each process its `RANK`, `WORLD_SIZE` and `LOCAL_RANK`. The lab's `torchrun_main` picks the **nccl** backend when CUDA is available, and puts each rank on `cuda:<LOCAL_RANK>`.

```bash
!NCCL_DEBUG=INFO uv run --frozen torchrun --standalone --nproc_per_node=2 labs/l17_parallelism/solution.py
```

- `NCCL_DEBUG=INFO` makes NCCL print its setup lines (they start with `NCCL INFO`). They prove that the run uses NCCL. Leave it out for clean output.
- Use `labs/l17_parallelism/exercise.py` to run your own code.
- `--nproc_per_node` and `--nproc-per-node` (the README's spelling) do the same thing.

Each line prints the largest difference from a one-process run, and the bytes each rank sent per step. The README shows the CPU numbers. On GPUs the differences can be a little larger, because GPU kernels can add numbers in a different order. The byte counts must be the same.

## Recipe 2: Google Colab

1. Open [colab.research.google.com](https://colab.research.google.com/) and make a new notebook.
2. Pick **Runtime → Change runtime type → GPU**, then **Save**.
3. Run these cells. `uv` is already installed on Colab.

```bash
!nvidia-smi
!git clone https://github.com/shreyasvinaya/learn_llms
%cd /content/learn_llms
!uv sync --frozen
!uv run --frozen python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If the last line prints `False`, use Plan B from the Kaggle recipe: Colab's own PyTorch, with `python` in place of `uv run --frozen python`. If `uv` is missing, run `!pip install -q uv`.

Run a lab's tests:

```bash
!uv run --frozen pytest tests/labs/test_l19_flash_profiling.py -q
!LAB_TARGET=exercise uv run --frozen pytest tests/labs/test_l19_flash_profiling.py -q
```

The Colab disk is wiped when the session ends. So save the L18 run to Google Drive. Then a new session can resume from the checkpoint.

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
!uv run --frozen python -m labs.l18_pretrain_run.solution --dataset tinystories \
  --vocab-size 2048 --tokenizer-bytes 1000000 \
  --d-model 384 --n-layers 6 --n-heads 6 --n-kv-heads 2 --ffn-hidden 1024 \
  --seq-len 256 --batch-size 64 --steps 1500 --warmup 100 --max-lr 1e-3 --min-lr 1e-4 \
  --eval-every 250 --eval-batches 16 --ckpt-every 500 \
  --device cuda --out-dir /content/drive/MyDrive/learn_llms/runs/l18_ts
```

If Colab stops the session, run the setup cells and the same command again. The run goes on from the last checkpoint (`--ckpt-every 500`).

Colab gives one GPU, so it cannot run L17 with NCCL on 2 GPUs. Use Kaggle for that. For L19, the README tells you how to move the model to `cuda`, add `ProfilerActivity.CUDA` to the profiler, and call `torch.cuda.synchronize()` before you read a timer. Note: a T4 cannot run the FlashAttention-2 kernels. You need an Ampere GPU (A100, L4) or newer for those.

## Other ways in

- **Modal Starter ($30 per month).** Good when Kaggle and Colab are busy, or when you want a newer GPU (L4, A100, H100). It is code-first: you write a Python file and run `modal run`. You can ask for 2 GPUs with `gpu="T4:2"` or `"L4:2"`, then start `torchrun` inside the function. See the [GPU guide](https://modal.com/docs/guide/gpu).
- **AMD Developer Cloud ($100 on MI300X).** One very large GPU (192 GB) for 30 days. Copy your checkpoints off the VM before the credit ends: the VM and its data are deleted then.
- **Your university.** If you study or work at a university, ask its research computing office. University clusters are often free for members.

## Grants for bigger projects

These are for real research projects, not for doing the labs. Most need a university or research job. Amounts are "up to"; the provider decides.

| Program | What you get | Who qualifies | Status | Link | Checked |
| --- | --- | --- | --- | --- | --- |
| Google TPU Research Cloud (TRC) | Free Cloud TPU access (a pool of more than 1,000 TPU devices), "on a temporary basis". You pay for small VMs and storage ("generally minimal"). | No affiliation or country rule stated. You must share your research publicly and give feedback. | Open, rolling ("Express interest" form). | [about](https://sites.research.google/trc/about/) | 2026-12-19 |
| NAIRR Pilot (US) | Allocations from partner resources: HPC, cloud credits, GPU hours, model APIs. Awards last 12 months. | US-based researchers and educators at US institutions (also startups with federal grants). Institutional email. Grad students need a letter from their advisor. | Open. Submit by the 15th of the month. Decision in 1-3 months (the pages do not agree). | [allocations](https://nairrpilot.org/opportunities/allocations) | 2026-12-19 |
| NSF ACCESS (Explore) | Up to 400,000 ACCESS credits on US NSF systems, including GPU systems. | US-based researchers or educators, grad student or higher, with an institution. Not undergrads as PIs. Not unaffiliated people. | Open. Answer in days. | [first project](https://allocations.access-ci.org/get-your-first-project) | 2026-12-19 |
| UK AIRR Gateway (Isambard-AI, Zenith) | Up to 10,000 GPU-hours, used within 3 months. Compute only, no money. | UK-based researchers with an eligible UK organisation and an official org email. | Open, no closing date. About 1 month to access. | [UKRI page](https://www.ukri.org/opportunity/access-to-isambard-ai-and-zenith-airr-supercomputers-gateway-route/) | 2026-12-19 |
| EuroHPC Development Access | A small number of node-hours on EU supercomputers for 1 year, to develop code or AI methods. | Organisations in EuroHPC countries (details in the call documents). | Continuously open. Monthly cut-off on the 1st. | [call page](https://eurohpc-ju.europa.eu/eurohpc-ju-call-proposals-development-access_en) | 2026-12-19 |
| IndiaAI Compute Portal | **Subsidised**, not free, GPU cloud (H100, H200, B200 and more). You pay what the subsidy does not cover. | India-based researchers (with a publication record), students with AI/ML projects, startups and others. | Open. Requests from the 1st to the 25th of each month. | [IndiaAI compute page](https://indiaai.gov.in/hub/indiaai-compute-capacity) (it links to the request portal, compute.indiaai.gov.in, which did not answer from our test machine) | 2026-12-19 |
| Modal for Academics | Modal credits, up to $20,000 (the pricing page says $10,000; the pages do not agree). They last until your conference results. | Grad students, postdocs and professors in academic labs working toward a conference paper. Not undergrads. A card is required. | Open. | [page](https://modal.com/academics) | 2026-12-19 |
| Tinker Research grants | Tinker credits, from $5,000. Managed LoRA fine-tuning only. | No formal rule. They like work that trains open-weight LLMs. | Rolling, no deadline. | [page](https://thinkingmachines.ai/news/tinker-research-and-teaching-grants/) | 2026-12-19 |
| Tinker Teaching grants | $250 in Tinker credits per student. | An instructor applies for a class. | Rolling, no deadline. | [page](https://thinkingmachines.ai/news/tinker-research-and-teaching-grants/) | 2026-12-19 |
| Nebius Research Credits | GPU cloud credits plus model-API tokens. Amount per proposal. | Postgrad and PhD students, postdocs, faculty and researchers at academic or non-profit research organisations. | Open all year. Decision in about 1-2 months. | [page](https://nebius.com/nebius-research-grants) | 2026-12-19 |
| Lambda Research Grant | Up to $5,000 in Lambda cloud credits. | "Qualifying researchers" (not defined). | Form live. | [page](https://lambda.com/research) | 2026-12-19 |
| Prime Intellect RL Residency | Compute grants and mentors for open research on RL environments and evals. A small number of residents. | Not stated. | Applications invited (Nov 2026). | [post](https://www.primeintellect.ai/blog/rl-residency-retrospective) | 2026-12-19 |
| Google Cloud research credits | Research credits (Google's researcher page says $5,000). Expire 365 days after you redeem them. | Faculty, PhD students and postdocs in listed countries. Not undergrads or independent researchers. | Open. | [page](https://edu.google.com/programs/credits/research/) | 2026-12-19 |
| Google Cloud teaching credits | Up to $50 per student and $100 per teacher, for a course. | Faculty only. Students must ask their teacher. | Open. | [page](https://edu.google.com/intl/ALL_us/programs/credits/teaching/) | 2026-12-19 |
| AWS Cloud Credit for Research | AWS credits. Students: up to $5,000. Faculty: no cap. | Faculty, research staff and grad/PhD students at accredited research institutions. | Open, rolling. Review takes 90-120 days. | [page](https://aws.amazon.com/government-education/research-and-technical-computing/cloud-credit-for-research/) | 2026-12-19 |
| Oracle Research Cloud Starter Award | $1,000 in Oracle Cloud credits. | Institutional or business email. Not available in some countries (for example China). | Form live. | [page](https://go.oracle.com/research-cloud-starter-award) | 2026-12-19 |
| Microsoft for Startups | Azure credits: up to $5,000 after business checks, up to $150,000 in total. | Early-stage startups. Not a student program. | Active. | [page](https://www.microsoft.com/en-us/startups) | 2026-12-19 |
| NVIDIA Academic Grant Program | Up to 30,000 H100-hours, or RTX PRO 6000 GPUs, per call. | Full-time faculty at PhD-granting institutions. | **Closed** to new applications. | [page](https://www.nvidia.com/en-us/industries/higher-education-research/academic-grant-program/) | 2026-12-19 |

Notes:

- **TRC gives TPUs, not GPUs.** Code that needs CUDA or Triton will not run there. The old `torch_xla` project is deprecated and replaced by TorchTPU (its repo was archived on 2026-11-15).
- **A solo learner with no university** can use Kaggle, Colab, Modal Starter, the AMD credit and the Tinker free tier. Most grants above need an institution.
