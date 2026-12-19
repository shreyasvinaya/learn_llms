# M22 · Running the Cluster: Procurement, Bring-up and Incidents

> A 32B pretraining run is about 2.2M useful H100-hours, but you pay for every hour the cluster is yours: the hours lost to bad nodes, hangs, restarts, rewinds and idle days decide whether the bill is \$5.5M or \$8M, and whether a loss spike costs one hour or one week.

## Learning goals

- You can compare on-demand, short and committed contracts, and compute paid vs useful GPU-hours and the idle cost of a reserved cluster.
- You can define goodput, list where it is lost, and build a goodput budget near 0.80 for a first 32B run.
- You can run node acceptance (DCGM diagnostics, GEMM burn-in, nccl-tests, network and storage checks) and act on common Xid errors.
- You can design auto-restart, hang and straggler detection, and hot spares on Slurm or Kubernetes.
- You can set alerts with numeric thresholds and run an on-call rota with clear escalation.
- You can write a numeric go/no-go checklist for the main run.
- You can tell silent data corruption from a bad batch and from numerical drift, follow the spike decision tree, and write a post-mortem.

## Watch first

- **Core:** [State of the Art: Training 70B LLMs on 10,000 H100 clusters](https://www.youtube.com/watch?v=RiHgk4rhL3g) — Latent Space with Josh Albrecht (Imbue) and Jonathan Frankle (Databricks), ~92 min. How a small team brought up 4,088 H100s from bare metal: broken machines, flaky InfiniBand links, and the health checks they wrote.
- [NSDI '24 - MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs](https://www.youtube.com/watch?v=qa6q7J0hVUI) — ByteDance, USENIX, ~16 min. Heartbeats, self-check diagnostics, fast checkpoint and recovery, and how they found straggler hosts.
- [Bringing Llama 3 to Life](https://www.youtube.com/watch?v=ELIcy6flgQI) — Joe Spisak, Delia David, Kaushik Veeraraghavan and Ye (Charlotte) Qi (Meta), @Scale, ~48 min. The data center, network and software work behind the 16K-GPU Llama 3 runs; watch the training-reliability part.

## Why operations decide the bill

M12 and M13 compute the GPU-hours a run needs: $6ND$ FLOPs divided by what each GPU delivers. That assumes every paid hour is an hour of training at full speed. It never is. Nodes break, jobs hang, checkpoints pause training, slow nodes drag the job, evals take turns on the cluster, and a reserved cluster bills you while you fix your data pipeline. This lesson is about that gap.

### Goodput: the formula

**Goodput** is the share of paid GPU-hours that turn into useful training:

$$\text{goodput} = \frac{\text{useful training GPU-hours}}{\text{paid GPU-hours}}, \qquad \text{paid GPU-hours} = \frac{6ND \,/\, (P \cdot \text{MFU})}{\text{goodput}}.$$

Here $N$ is the parameter count, $D$ the training tokens, $P$ the peak FLOP/s of one GPU (989 TFLOP/s dense BF16 for an H100 SXM), and MFU the model FLOPs utilization on the $6N$ basis (M12, M13). The numerator, $6ND/(P \cdot \text{MFU})$ in hours, is the **useful** GPU-hours: what the run takes if every step runs at the MFU you measured in ablations. Anything slower counts as lost goodput, including a slow node. MFU says how well a healthy step uses the hardware; goodput says how many paid hours are healthy steps.

Course numbers, used everywhere:

- Plan MFU at **0.35-0.38** on H100-class BF16 for a 32B dense model.
- Plan goodput at **0.80** for a first 32B run (range 0.75-0.85).
- OLMo 3 32B is the warning: M12 computes about 0.72M GPU-hours from the formula against about 0.98M used, a ratio of about 0.73. A first run can land below 0.75.

Related names: Meta's **ETTR** (effective training time ratio) is productive time over the time a job was scheduled; Llama 3 reports "effective training time" above 90% ([Llama 3](https://arxiv.org/abs/2407.21783)). Google splits "ML Productivity Goodput" into scheduling goodput (do you have the machines), runtime goodput (do they make progress) and program goodput (how close each step is to its roofline, close to MFU) ([Google Cloud, 2024](https://cloud.google.com/blog/products/ai-machine-learning/goodput-metric-as-measure-of-ml-productivity)). Most reported "goodput" numbers are the in-run share only; they leave out bring-up and idle days.

### Where goodput goes

Restarts after failures (the "5-10%" in M13) are one part. The full list: failures and restarts; checkpoint stalls; hangs (time until a timeout fires); stragglers and degraded links; evals and maintenance on the training cluster; rewinds after spikes or data bugs, including diagnosis time; and bring-up plus idle reserved days.

An in-run budget for 1,024 H100s, 32B on 15T tokens at MFU 0.37:

| Loss | Assumption | Share of in-run time |
|---|---|---|
| Failures and restarts | 0.5-0.8 failures/day; ~30 min lost work (hourly checkpoints) + ~20 min to detect and restart | ~2.3% |
| Planned maintenance | about one stop per week, ~1 h | ~0.6% |
| Checkpoint stalls | async save, ~20 s per hourly checkpoint | ~0.6% |
| Hangs | a few per month; up to 10 min to time out + restart | ~0.5% |
| Stragglers, bad links, heat | Llama 3 saw 1-2% from time-of-day heat alone | ~2.5% |
| Evals on the training cluster | short in-loop pauses | ~1% |
| Rewinds and diagnosis | ~6 incidents that stop the run ~6 h each | ~1.5% |
| Slow start | first days below target MFU | ~1% |
| **In-run goodput** | | **~0.90** |

Add 7 days of acceptance and a few days of margin on the reservation, and the whole-contract goodput falls to about 0.80, as the next section computes.

## Buying compute

### Contract types

| Contract | How it works | Good for | Watch out |
|---|---|---|---|
| **On-demand** | Pay per hour, stop any time | Debugging, small ablations | Highest price; 1,000+ connected GPUs are rarely available |
| **Short reservation** | Book a fixed block ahead; AWS Capacity Blocks allow 1-64 instances (up to 512 GPUs) for up to six months, booked up to eight weeks ahead ([AWS](https://aws.amazon.com/ec2/capacityblocks/)) | 1B ablations, the 7B rehearsal | Fixed end date; market price |
| **Committed multi-month or multi-year** | Take-or-pay contract for a dedicated cluster, often 1-3 years from GPU clouds ("neoclouds") | The 32B main run | You pay whether or not you train; months of lead time |
| **Spot / preemptible** | Spare capacity that can be taken back | Data processing, evals (Marin used preemptible TPUs early) | Poor fit for one long synchronous job |
| **Own hardware** | Buy servers, rent racks and power | Steady, years-long demand | Capital cost, months of build-out, you do repairs |

**Take-or-pay** means the bill is fixed by the contract, not by your use. That is why idle days hurt.

### Lead times and prices in 2026

The market was tight through 2026. In April 2026 SemiAnalysis reported on-demand capacity "sold out across all GPU types", capacity coming online until August-September already booked (4-5 months ahead), and half the providers it asked for 64 Hopper GPUs sold out. Its 1-year H100 contract index rose from \$1.70 per GPU-hour (October 2025) to \$2.35 (March 2026) ([SemiAnalysis](https://newsletter.semianalysis.com/p/the-great-gpu-shortage-rental-capacity)). Silicon Data's H100 rental index read about \$3.2 per GPU-hour on 18 December 2026 ([Silicon Data](https://www.silicondata.com/products/silicon-index/h100), reported). The course keeps \$2 per GPU-hour as a round baseline and shows \$3 too.

Rule: talk to providers 3-6 months before the main run, and rent the 7B rehearsal from the same provider and network type, so the rehearsal also tests the provider.

### Reservation math: a worked 32B example

Our run: $N = 32 \times 10^9$, $D = 15 \times 10^{12}$, H100 at 989 TFLOP/s, MFU 0.37, 1,024 GPUs.

1. Useful GPU-hours: $2.88 \times 10^{24} / (989 \times 10^{12} \times 0.37 \times 3600) = 2.19$M.
2. In-run goodput 0.90, so training takes $2.19\text{M} / (0.90 \times 1024 \times 24) = 99$ days.
3. Add 7 days of acceptance before the first real step and 6 days of margin: reserve **112 days**.
4. Paid: $112 \times 24 \times 1024 = 2.75$M GPU-hours, **\$5.5M** at \$2. Whole-contract goodput $2.19 / 2.75 = 0.80$.

```python
def reservation_plan(n_params=32e9, n_tokens=15e12, n_gpus=1024, peak=989e12,
                     mfu=0.37, run_goodput=0.90, bringup_days=7, margin_days=6,
                     usd_per_gpu_hour=2.0):
    useful = 6 * n_params * n_tokens / (peak * mfu * 3600)    # GPU-hours at planned MFU
    run_days = useful / (run_goodput * n_gpus * 24)           # training days incl. in-run losses
    reserved_days = bringup_days + run_days + margin_days     # what you sign for
    paid = reserved_days * n_gpus * 24
    return dict(useful_M=useful / 1e6, run_days=run_days, reserved_days=reserved_days,
                paid_M=paid / 1e6, goodput=useful / paid, cost_M=paid * usd_per_gpu_hour / 1e6)

print(reservation_plan())                  # 2.19M useful, 99 run days, 112 reserved, goodput 0.80, $5.5M
print(reservation_plan(run_goodput=0.80))  # 111 run days: bring-up + run = 118 > 112 reserved
```

### Idle cost: late or blocked runs

**The run is late.** If in-run goodput is 0.80 instead of 0.90 (OLMo 3 territory), training takes 111 days. With bring-up you need 118 and reserved 112. The extra 6 days are about 150K GPU-hours, perhaps only at on-demand prices, or not at all if the cluster is sold to the next customer. Get extension terms in the contract.

**The run is blocked.** If the data pipeline or launch code is not ready at handover, each day costs $1024 \times 24 = 24{,}576$ GPU-hours, about **\$49K** at \$2. Ten idle days cost about \$490K and drop whole-contract goodput to about 0.73. The clock starts at handover, not when you are ready, so check the launch gates (below) on the 7B rehearsal cluster before the 32B reservation starts. Evals or small ablations on a blocked cluster are useful work, but they do not raise the main run's goodput.

### Cost sensitivity

Paid H100-hours, and cost at \$2 / \$3 per GPU-hour, for 32B on 15T tokens:

| MFU \ goodput | 0.70 | 0.80 | 0.90 |
|---|---|---|---|
| 0.30 (2.70M useful) | 3.85M h · \$7.7M / \$11.6M | 3.37M h · \$6.7M / \$10.1M | 3.00M h · \$6.0M / \$9.0M |
| 0.37 (2.19M useful) | 3.12M h · \$6.2M / \$9.4M | **2.73M h · \$5.5M / \$8.2M** | 2.43M h · \$4.9M / \$7.3M |
| 0.42 (1.93M useful) | 2.75M h · \$5.5M / \$8.3M | 2.41M h · \$4.8M / \$7.2M | 2.14M h · \$4.3M / \$6.4M |

Going from goodput 0.70 to 0.90 saves about as much as going from MFU 0.30 to 0.37. Ops work is worth as much as kernel work, and is usually cheaper. Price moves the bill most, so the contract is the first lever.

### What to put in the contract

- **Acceptance before billing**: billing starts when the cluster passes your acceptance tests, or failed nodes are credited until fixed.
- **Replacement time** for failed nodes (hours, not days) and spare nodes on site.
- **Network spec**: NIC speed per GPU (for example 8 × 400 Gb/s InfiniBand), topology, and the nccl-tests bandwidth they promise.
- **Storage** capacity and throughput you can test.
- **Support**: a named contact, response times, access to Xid, BMC and switch logs.
- **Extension terms**: price and notice to add days.

## Node acceptance and bring-up

### What breaks on day one

New clusters are rough. Imbue brought up 4,088 H100s in 511 hosts: about 10% of machines failed to boot at first (miswired cables, bad power supplies, bad NVMe drives, missing GPUs), about a quarter of hosts needed internal PCIe cables reseated, and once about 10% of the InfiniBand fabric had problems, adaptive routing could not route around them ([Imbue, 2024](https://imbue.com/blog/70b-infrastructure)). Ai2's OLMo 2 clusters needed a burn-in period to fix "ill-seated cables" and a wrong node ordering in NCCL ([OLMo 2](https://arxiv.org/abs/2501.00656)). Plan a week of acceptance.

### The acceptance ladder

Cheap tests on every node first, then groups, then the whole cluster:

| Step | Tool | Pass threshold | Time |
|---|---|---|---|
| 1. Inventory | `nvidia-smi`, `lspci`, `nvidia-smi topo -m` | 8 GPUs, same driver and firmware everywhere, ECC on, PCIe at full width (x16), NVLink complete | minutes |
| 2. GPU diagnostics | `dcgmi diag -r 3` | all pass | < 35 min per 8-GPU node |
| 3. GEMM burn-in | BF16 matmul loop | TFLOP/s within 5% of fleet median; no Xid, ECC or throttling; results match | 2-12 h |
| 4. Intra-node bandwidth | nccl-tests `all_reduce_perf`, 8 GPUs | within 10% of a reference node | minutes |
| 5. NIC and fabric | `ib_write_bw` per NIC, switch counters | near line rate; no link errors | ~15 min |
| 6. Multi-node bandwidth | nccl-tests on node pairs, racks, all nodes | within 10% of reference; no outlier pairs | ~1 h |
| 7. Storage | save and restore a full checkpoint from all nodes | meets the checkpoint budget | ~1 h |
| 8. Training burn-in | real training code on all nodes | stable tokens/s, no hangs or failures | 24-72 h |

Steps 3-6 compare each node with the fleet median or a known-good node. That catches slow outliers, which are what hurt a synchronous job.

### DCGM diagnostics

NVIDIA's Data Center GPU Manager (DCGM) has four diagnostic run levels, each including the ones below ([DCGM docs](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html); times on 8-GPU Hopper nodes):

| Level | Adds | Time |
|---|---|---|
| `-r 1` | software and driver checks | < 2.5 s |
| `-r 2` | PCIe + NVLink, GPU memory, memory bandwidth | < 10.5 min |
| `-r 3` | targeted stress and power, NVBandwidth, NCCL tests | < 35 min |
| `-r 4` | memtest, pulse test | < 2.25 h |

Run `-r 1` before every job start, `-r 3` at acceptance and after repairs, `-r 4` on suspect nodes.

```bash
dcgmi diag -r 3 -j > /var/log/accept/$(hostname)-dcgm-r3.json   # JSON result per node
```

### GEMM burn-in

A burn-in runs dense matrix multiplies at full power for hours. It finds what short tests miss: GPUs that throttle under sustained heat, GPUs slower than their peers, and GPUs that compute wrong results with no error. DeepSeek's Fire-Flyer cluster runs a weekly "validator" with GEMM at full memory occupancy, a byte-by-byte memory test, an intra-node all-reduce and a storage test, and removes failing nodes ([Fire-Flyer AI-HPC, 2024](https://arxiv.org/abs/2408.14158)).

```python
import torch

def gemm_burn_in(minutes: float = 10.0, n: int = 8192) -> tuple[float, bool]:
    """Return (TFLOP/s, results_ok). Same seeded inputs -> same output on a healthy GPU."""
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16, generator=g)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16, generator=g)
    ref = (a @ b).float().sum().item()               # fingerprint of the first result
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    iters, ok, t_ms = 0, True, 0.0
    while t_ms < minutes * 60e3:
        start.record()
        for _ in range(50):
            c = a @ b
        end.record(); torch.cuda.synchronize()
        t_ms += start.elapsed_time(end); iters += 50
        ok &= c.float().sum().item() == ref           # deterministic kernel: must match bit for bit
    return 2 * n**3 * iters / (t_ms / 1e3) / 1e12, ok
```

Run it on all GPUs of a node at once (so the node runs hot) and drain any GPU more than about 5% below the fleet median or with a mismatch. The spread between GPUs matters more than the absolute TFLOP/s.

### nccl-tests bus bandwidth

[nccl-tests](https://github.com/NVIDIA/nccl-tests) times collectives over a range of message sizes. For all-reduce it reports algorithm bandwidth $S/t$ (bytes $S$ over time $t$) and **bus bandwidth**

$$\text{busbw} = \frac{S}{t} \cdot \frac{2(n-1)}{n},$$

where $n$ is the number of ranks. The factor is the ring all-reduce traffic from M13, so busbw compares directly with the peak of the slowest link for any $n$ ([PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)). Read the rows of 1 GB and up.

Reference points for H100 HGX nodes with 8 × 400 Gb/s InfiniBand NICs, from a 2025 thread answered by an NVIDIA maintainer ([nccl-tests issue #309](https://github.com/NVIDIA/nccl-tests/issues/309)):

- One node: about 480 GB/s with NVLink SHARP (NVLS) on, about 370 GB/s with it off.
- Multi-node: the network caps busbw near 400 GB/s (8 NICs × 50 GB/s). About 366 GB/s on 4 nodes was "a good number"; tuning took one user's 8-node result from about 320 to about 391 GB/s.
- Two-node results can look too good (the tree algorithm's best case); use `NCCL_ALGO=Ring` and more nodes for a realistic number.

```bash
# 8 GPUs per node, 1 GB to 16 GB messages; run on pairs, then racks, then all nodes
srun -N 2 --ntasks-per-node=8 --gpus-per-node=8 \
  ./build/all_reduce_perf -b 1G -e 16G -f 2 -g 1
```

A degraded node shows up as slow pairs. Test all pairs in a few rounds and drain the node that appears in every slow pair.

### Network and storage checks

**InfiniBand / RoCE.** Run `ib_write_bw` from [perftest](https://github.com/linux-rdma/perftest) on each NIC with GPU memory (`--use_cuda`), long enough to catch flapping links (Imbue used about 15 minutes); a healthy 400 Gb/s NIC measures close to line rate. Check switch counters for symbol errors and link down/up events: each flapping cable is a future hang. On RoCE (Ethernet with RDMA, used for Llama 3 405B), check that flow control and congestion settings match on every switch and NIC. Imbue loaded the links close to capacity for a day and disabled ports that failed.

**Storage.** The data loader needs little: 1,024 GPUs × ~1,900 tokens/s × 4 bytes is about 8 MB/s. The checkpoint is the burst. A 32B checkpoint with optimizer state is about 450 GB (14 bytes per parameter, M12); saving it in 60 s needs about 7.5 GB/s from all nodes at once, restoring in 2 minutes about 3.8 GB/s. Llama 3's storage served 2 TB/s sustained and 7 TB/s peak, and Meta names "highly bursty checkpoint writes" as the main challenge. Test the real save and restore, not a synthetic benchmark.

### Common Xid errors

An **Xid** is an error report the NVIDIA driver writes to the kernel log (`dmesg`). Health checks must scan for them. Codes and actions follow NVIDIA's [Xid catalog](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html); "drain" means remove the node from scheduling until fixed.

| Xid | Meaning | What to do |
|---|---|---|
| 13 | Graphics engine exception, usually an application fault (out-of-bounds access) | Restart; test the GPU only if it repeats there with known-good code |
| 31 | GPU memory page fault (illegal address), usually an application or driver bug | Restart; debug with compute-sanitizer if it follows the code |
| 43 | GPU stopped processing after an application fault; GPU stays healthy | Restart the job |
| 48 | Uncorrectable (double-bit) ECC error | Drain, reset; vendor if it recurs |
| 63 | ECC row-remapping event | Reset the GPU at the next restart (remap applies after reset) |
| 64 | Row-remapping failure | Drain, reset, vendor ticket |
| 74 | NVLink error (this GPU or the one at the other end) | Drain; check NVLink with DCGM; may be the peer |
| 79 | GPU fell off the bus (PCIe) | Drain; hardware ticket |
| 94 | Contained uncorrectable ECC error | Restart the job; reset GPU when convenient |
| 95 | Uncontained uncorrectable ECC error | Drain; reset required |
| 119 / 120 | GSP (on-GPU system processor) timeout / error | Reset; vendor if it recurs |

Newer drivers add **Xid 154**, which states the recovery action an earlier Xid needs (for example "node reboot required"); let automation read it. Which codes dominate depends on hardware. On DeepSeek's PCIe A100 cluster, Xid 74 was 42.57% of all Xids and Xid 43 33.48%, with memory ECC Xids about 2% ([Fire-Flyer](https://arxiv.org/abs/2408.14158)).

## Failures at scale

### What the data says

- **Llama 3 405B (Meta, 2024)**, up to 16K H100s: 466 job interruptions in a 54-day snapshot, 47 planned and 419 unexpected. About 78% of unexpected ones were confirmed or suspected hardware; GPU issues were 58.7%, led by faulty GPUs (30.1%) and HBM3 memory (17.2%). Six were silent data corruption. Only three needed significant manual intervention ([Llama 3](https://arxiv.org/abs/2407.21783)).
- **Meta research clusters (Kokolis et al., 2024)**: 11 months, about 4 million jobs, over 150 million A100 GPU-hours on a 16K and an 8K cluster. Failure rates of 6.50 and 2.34 per 1,000 node-days; a 1,024-GPU job's mean time to failure (MTTF) was 7.9 hours, projected 1.8 hours at 16,384 GPUs ([arXiv 2410.21680](https://arxiv.org/abs/2410.21680)).
- **ByteDance MegaScale (2024)**: a multi-week run on more than 10,000 GPUs restarted over 100 times; over 90% of faults were found and fixed automatically, detection plus diagnosis took under 10 minutes, and the job caught up within 15 minutes ([arXiv 2402.15627](https://arxiv.org/abs/2402.15627)).
- **OPT-175B (Meta, 2022)**, 992 A100s: at least 35 manual restarts and over 100 hosts cycled out in 2 months, plus an estimated 70+ automatic restarts ([OPT](https://arxiv.org/abs/2205.01068)). Its [logbook](https://github.com/facebookresearch/metaseq/blob/main/projects/OPT/chronicles/OPT175B_Logbook.pdf) is the most honest public record of a large run.
- **Imbue (2024)**: "expect about 3% of machines to break every week" on new hardware, and not uniformly: a few bad machines break again and again until properly fixed.

### Your run's failure rate

Failures per GPU-day are roughly constant, so scale by GPU count:

- Llama 3: $419 / 54 / 16{,}384 = 4.7 \times 10^{-4}$ per GPU-day. On 1,024 GPUs: **0.48 per day**.
- Meta's research cluster, 6.50 per 1,000 node-days on 128 nodes: **0.83 per day**.

Plan for 0.5-0.8 failures per day, 50-80 over a 99-day run, and more in the first weeks (Imbue's 3% per week is about 4 of 128 nodes).

### Checkpoint interval

M13 derives Young's interval $\tau \approx \sqrt{2\,\delta\,M}$ ([M13 · Fault tolerance and checkpointing](M13-distributed-training.md)), with $\delta$ the stall per checkpoint and $M$ the mean time between failures. With $M = 40$ h and a 60 s stall, $\tau \approx 69$ min; with a 30 s stall, about 49 min. Hourly checkpoints are a sound default for 1,024 GPUs. Meta found that keeping ETTR near 0.9 at about 12,000 GPUs needs checkpoint overhead near 10 seconds (or a sixfold lower failure rate), hence asynchronous checkpoints: copy to CPU memory, write in the background. DeepSeek saves every 5 minutes this way.

## Scheduler and fault tolerance

### Slurm or Kubernetes

- **Slurm**, the HPC default: `sbatch -N 128` asks for nodes and `srun` starts one process per GPU. Useful: `--requeue`, `--exclude` for bad nodes, and a `HealthCheckProgram` that drains failing nodes ([slurm.conf](https://slurm.schedmd.com/slurm.conf.html)). Meta's research clusters run Slurm with health checks and automatic requeue.
- **Kubernetes**, the cloud default: a job is a group of pods; [JobSet](https://jobset.sigs.k8s.io/) and Kueue add gang scheduling (all pods start together or none) and restart policies. Ai2's own scheduler, Beaker, runs a short tensor-multiply check on each GPU before a job and cordons failing hosts, so jobs can simply restart themselves ([OLMo 2](https://arxiv.org/abs/2501.00656)).

Pick what your provider and team already run well; the design below works on both.

### The auto-restart loop

A watcher does this on every failure:

1. **Detect**: process exit, NCCL error, missing heartbeat, or no step progress.
2. **Capture**: logs, Xids from `dmesg`, NCCL flight-recorder dumps from all ranks.
3. **Diagnose**: quick checks (`dcgmi diag -r 1`, Xid scan, NIC status) on all nodes.
4. **Replace**: drain bad nodes, swap in hot spares.
5. **Restart** from the latest complete checkpoint with the same data order.
6. **Count**: more than about 3 failures in an hour stops the loop and pages a human.

Step 6 matters: Meta saw a 1,024-GPU job requeue 35 times after node failures, causing 548 preemptions of other jobs ([Kokolis et al.](https://arxiv.org/abs/2410.21680)). Restart time is its own goodput item: cache container images on local disk, and load checkpoints with one reader per data-parallel group that broadcasts to the rest (MegaScale's trick). Aim for under 15-20 minutes from failure to training.

### Hangs

A **hang** is a job that stops making progress without crashing: one stuck rank makes every other rank wait inside a collective. Llama 3 notes that NVLink failures often appear as stalled loads and stores inside CUDA kernels "without returning a clear error code". Three layers catch hangs:

- **NCCL watchdog timeout.** PyTorch aborts a collective that does not finish in time; the default for NCCL is 10 minutes ([PyTorch docs](https://docs.pytorch.org/docs/stable/distributed.html)). Set it explicitly: too short and seconds of link flapping kill the job (MegaScale raised theirs); too long and each hang wastes more time. A few minutes above your longest normal collective, checkpoint barriers included, is a good start.
- **Flight recorder.** PyTorch's NCCL flight recorder keeps each rank's recent collectives in a ring buffer (2,000 entries by default) and dumps them on timeout ([tutorial](https://docs.pytorch.org/tutorials/prototype/flight_recorder_tutorial.html)). The rank that never entered the collective is the suspect. Meta used it extensively for Llama 3.
- **Application heartbeat.** Each rank writes its step and a timestamp every few seconds; a watcher pages if any rank has not advanced in about 5× the normal step time. MegaScale's daemons also send RDMA traffic, and recovery starts if traffic stops.

### Stragglers

A **straggler** is a rank that works but is slow; everyone waits for it. Causes: a throttling GPU, a degraded NIC or cable, a noisy CPU process, Python garbage collection at different moments on different ranks. MegaScale found hosts about 10% slower on the same forward pass (removing them gave about 0.7% more MFU) and a slow MFU decline caused by irregular garbage collection. Imbue's symptom guide: about 30% of expected MFU pointed to one host with wrong GPUDirect RDMA settings; 60-80% usually meant a degraded InfiniBand link.

Log per-rank forward, backward and optimizer time and the wait inside each collective. A rank with compute time consistently more than about 5% above the median is a straggler; ranks with long waits are its victims. Turn off automatic garbage collection and run it at the same step on all ranks.

### Hot spares

A **hot spare** is a tested node, already on the job's network, kept idle so a failed node can be replaced in minutes. Imbue found 10-20% more machines than a run needs useful; Google recommends hot spares to keep scheduling goodput high. For 128 nodes, 4-8 spares (3-6%) is a reasonable start. Spares run SDC scanners and burn-in on repaired nodes, so they are never really idle. If your parallel layout needs exactly every node you have, each failure waits for a repair.

## Monitoring and on-call

### What to collect

1. **Hardware**: [DCGM exporter](https://github.com/NVIDIA/dcgm-exporter) (temperature, power, clocks and throttle reasons, ECC, Xids, NVLink errors) and node exporter (CPU, memory, disk, NICs) into Prometheus and Grafana. Imbue put both exporters on every server in its first bring-up steps.
2. **Training**: loss, held-out losses per domain, global and per-layer gradient norms, max attention logit, output log-normalizer, learning rate, tokens/s, MFU, step-time parts, data-loader wait, checkpoint save time (M12 explains each).
3. **Events**: job starts and stops, restart causes, node drains, checkpoint IDs, data-manifest position.

Mark every restart and every code or config change on the charts. Most incidents are found by asking "what changed?".

### Alert thresholds

Starting points; tune them on the 7B rehearsal so they fire rarely and mean something. A "page" wakes a person; a "ticket" waits for working hours.

| Signal | Threshold | Action |
|---|---|---|
| Loss or grad norm NaN/Inf | any | page; stop and keep the last good checkpoint |
| Loss or grad-norm spike | > 7 standard deviations above the rolling mean of the last 1,000 steps (OLMo 2's spike definition) | page if not recovered in ~200 steps; start the spike tree |
| Tokens/s | > 5% below the 1-hour median for 10 min; > 20% at once | ticket; page |
| MFU | < 90% of the rehearsal value for 30 min | ticket; look for stragglers |
| No step progress | 5× normal step time | page; dump flight recorder, restart |
| NCCL timeout or error | any | auto-restart; drain a node that is the suspect twice in 24 h |
| Xid 48, 64, 74, 79, 95 | any | auto-drain node, restart from checkpoint |
| Xid 63, 94 | any | ticket; reset GPU at next restart |
| GPU temperature | > 10 °C above its node's median, or any thermal slowdown | ticket; check cooling |
| Checkpoint | save > 2× normal, or newest good one older than 2× the interval | page |
| Data-loader wait | > 5% of step time | ticket |
| Restart loop | > 3 restarts in 1 hour | page; stop auto-restart |

The 5% tokens/s threshold sits above Llama 3's 1-2% daily heat swing. A spike detector in a few lines (spikes stay out of the baseline):

```python
from collections import deque
import math

class SpikeDetector:
    """Flag values more than k standard deviations above a rolling mean (OLMo 2 style)."""
    def __init__(self, window=1000, k=7.0, min_history=100):
        self.buf, self.k, self.min_history = deque(maxlen=window), k, min_history

    def update(self, x: float) -> bool:
        if not math.isfinite(x):
            return True                                   # NaN/Inf: always an incident
        spike = False
        if len(self.buf) >= self.min_history:
            mean = sum(self.buf) / len(self.buf)
            std = math.sqrt(sum((v - mean) ** 2 for v in self.buf) / len(self.buf))
            spike = x > mean + self.k * max(std, 1e-8)
        if not spike:
            self.buf.append(x)                            # keep spikes out of the baseline
        return spike

det = SpikeDetector()
norms = [1.0 + 0.01 * ((i * 7919) % 13 - 6) for i in range(500)] + [3.0]
print([i for i, g in enumerate(norms) if det.update(g)])   # -> [500]
```

### On-call rota and escalation

- **Rota**: primary and secondary on-call, one-week shifts, a written handover log. Staff the first two weeks more heavily: most problems appear early.
- **Response**: acknowledge a page in 15 minutes; restore training or hand off within 1 hour.
- **Runbooks**: one page per alert: what it means, the first commands to run, when to escalate.
- **Escalation**: (1) on-call: restarts, drains, hardware tickets; (2) training lead: any change to the recipe or data order (rewind, skipped batches, lower LR); on-call never changes the recipe alone; (3) infrastructure lead and the provider's support contact: repeated hardware, fabric or storage faults; (4) project lead: anything that threatens the budget or the reservation end date.

The goal is the Llama 3 pattern: hundreds of interruptions, three needing real human work. Every page a script could have handled is next week's automation task.

## Launch gates: the go/no-go checklist

Start the main run only when every gate passes. Each has a number, so "ready" is not an opinion.

| Gate | Check | Pass |
|---|---|---|
| Cluster | acceptance ladder | ≥ 98% of nodes pass; failures drained; ≥ 3% hot spares |
| Network | nccl-tests all-reduce at full job size | ≥ 90% of the reference busbw; no slow pair |
| Throughput | 2 h of the real 32B job | MFU within 5% of plan (≥ 0.35 for a plan of 0.37); tokens/s steady within 2% |
| Correctness | launch code configured as the 1B model | loss within 0.02 nats of the 1B reference curve at equal tokens, no spikes |
| Early loss | first ~20B tokens of the 32B | below the 7B rehearsal curve at equal tokens |
| Checkpoint save | async save of full 32B state | stall ≤ 30 s; full write ≤ 5 min |
| Checkpoint restore | kill the job at a random step | auto-restart ≤ 20 min; next 100 losses match an uninterrupted run (bit-identical if deterministic, else within $10^{-3}$) |
| Data | manifest | frozen and hashed (shards, mix weights, tokenizer); loader resumes at the exact next sample; realized mix within 1% of plan over 1B tokens |
| Evals | harness | runs automatically on each saved checkpoint, off the training nodes; reproduces the 7B rehearsal scores |
| Alerts | fault drill | killing a rank, hanging a rank and injecting a NaN each page on-call within 5 min |
| People | rota | on-call filled for 4 weeks; runbooks written; provider contact tested |
| Budget | reservation | covers paid GPU-hours at goodput 0.80 plus ≥ 5%; extension terms known |

The correctness gate is the one teams skip. Nothing can be compared with a 32B run directly, but its code can: shrink the config to the 1B you ablated, and the curve must match. Bugs in loading, masking, the schedule or the loss show up for the price of a 1B run. Lab L18 practises the restore gate in miniature.

## Incidents: spikes, SDC, bad batches and drift

### The four suspects

When loss or gradient norm jumps, four kinds of cause need different fixes. Tell them apart before acting.

| Suspect | Same checkpoint + batches on **fresh nodes** | Same batches from an **earlier** checkpoint | Other signs | Fix |
|---|---|---|---|---|
| **Hardware / silent data corruption** | does **not** repeat | does not repeat | one rank's local grad norm is an outlier; replicas disagree; Xids or ECC on a node | drain, deep-test (`dcgmi diag -r 4`, burn-in), vendor |
| **Bad batch** | repeats | usually repeats | extreme per-document loss; garbage, binary or long repeated n-grams | skip the batches, fix the filter, record it in the manifest |
| **State-dependent instability** | repeats | does **not** repeat | batches look normal | rewind and skip (PaLM's fix) |
| **Numerical drift / recipe** | repeats | spikes return later on **different** data | grad norm creeping up; max attention logit or output log-normalizer growing | lower LR, add or raise z-loss, QK-norm, check precision and Adam $\epsilon$ (M12) |

**Silent data corruption (SDC)** is hardware that computes or stores a wrong value with no error report. Meta reports SDC at about one fault per thousand devices, against a historical one per million ([Meta, 2025](https://engineering.fb.com/2025/07/22/data-infrastructure/how-meta-keeps-its-ai-hardware-reliable/), reported). Google expected SDC to hit Gemini training "every week or two" ([Gemini](https://arxiv.org/abs/2312.11805)). An AWS study of nodes removed for SDC found most corruptions changed results a little, but some sent training to different optima or caused loss spikes ([Ma et al., 2025](https://arxiv.org/abs/2502.12340)).

PaLM explains the earlier-checkpoint column. It saw about 20 spikes, restarted about 100 steps before each and skipped 200-500 batches, and the spike did not return. Replaying the same batches from an *earlier* checkpoint gave no spike: the cause was data and model state together, not "bad data" alone ([PaLM](https://arxiv.org/abs/2204.02311)).

### The spike decision tree

```mermaid
flowchart TD
    A["Alert: loss or grad norm > threshold<br/>vs rolling window, or NaN"] --> B{"Recovers by itself<br/>within ~200 steps?"}
    B -- yes --> C["Log it, tag the step range,<br/>keep training"]
    B -- no --> D["Stop. Rewind to the last good<br/>checkpoint, some hundreds of steps back"]
    D --> E["Re-run the same steps with the same batches<br/>on fresh nodes"]
    E --> F{"Spike reproduces?"}
    F -- no --> G["Suspect hardware / SDC:<br/>drain and deep-test the old nodes,<br/>continue on the fresh ones"]
    F -- yes --> H["Inspect the batches through<br/>the data manifest"]
    H --> I{"Bad data?"}
    I -- yes --> J["Skip those batches (PaLM-style<br/>skip-and-restart), fix the filter"]
    I -- no --> K["Skip the window anyway and continue"]
    J --> L{"Spikes recur later<br/>on different data?"}
    K --> L
    L -- no --> M["Done: write the post-mortem"]
    L -- yes --> N["Numerical / recipe problem: skipping is not enough.<br/>Lower LR, add or raise z-loss, QK-norm,<br/>check precision and optimizer epsilon"]
```

1. **Detect**: loss or gradient norm above the threshold against a rolling window (7 standard deviations over 1,000 steps, OLMo 2's definition), or any NaN.
2. **Wait briefly**: if the metric returns near its rolling mean within about 200 steps, log the step range and continue; check later that held-out losses did not shift.
3. **Stop and rewind** to the last good checkpoint, some hundreds of steps before the spike began. Keep the bad checkpoints.
4. **Re-run on fresh nodes** (spares are ideal) with the same batches, deterministically if your stack allows. No repeat: suspect hardware or SDC; drain and deep-test the old nodes, continue on the fresh ones.
5. **Inspect the batches**: if it repeats, pull the exact documents through the data manifest (the frozen record of which samples feed each step) and look at per-document loss. Bad data: skip those batches (PaLM skipped 200-500), fix the filter, record the skip. Normal-looking data: probably state-dependent; skipping the window usually still works.
6. **Watch for recurrence**: spikes on different data mean the recipe is unstable and skipping is not enough. Lower the LR from that point, add or raise z-loss, add QK-norm (needs a restart from an early checkpoint or a new run), keep softmax, norms and loss in FP32, check Adam's $\epsilon$. Marin's 32B kept spiking through tighter clipping and skipped steps until it added QK-norm (O02).

Steps 3-6 change the run, so the training lead decides them.

### Detecting silent data corruption

SDC is rare per GPU, but you have a thousand GPUs for three months. Cheapest first:

- **Per-rank gradient norms**: log each data-parallel rank's local norm before the all-reduce; one rank far from the rest on normal data points to its GPU.
- **Replica checksums**: with plain data parallelism, ZeRO-1, or the replica groups of hybrid sharding (HSDP), replicas must hold bit-identical weights after every step; compare a fingerprint every few hundred steps. A mismatch is SDC or a nondeterminism bug. (Fully sharded FSDP has no replicas to compare.)
- **Deterministic replay**: re-run a step elsewhere and compare. Gemini's deterministic stack made this fast, alongside SDC scanners on idle machines and hot standbys.
- **Scanners on spares**: Meta's Fleetscanner covers its fleet every 45-60 days (reported); run burn-in with result checks on your spares in rotation.

```python
import torch
import torch.distributed as dist

@torch.no_grad()
def replicas_agree(model: torch.nn.Module, group=None) -> bool:
    """Data-parallel replicas must hold identical weights; compare a cheap fingerprint."""
    fp = torch.zeros(2, dtype=torch.float64, device="cuda")
    for p in model.parameters():
        fp[0] += p.double().sum()
        fp[1] += p.double().abs().sum()
    out = [torch.empty_like(fp) for _ in range(dist.get_world_size(group))]
    dist.all_gather(out, fp, group=group)
    return all(torch.equal(o, out[0]) for o in out)
```

DeepSeek's 2025 hardware paper says SDC defenses still "rely on application-level heuristics" and asks vendors for checksum-based validation in hardware ([arXiv 2505.09343](https://arxiv.org/abs/2505.09343)). Until then, these checks are yours.

### Post-mortems

Write one for every incident that cost more than a few hours or changed the recipe. Keep it **blameless**: ask what let the problem happen, not who. Keep them together; they are the best training material for the next run.

```text
# Incident <date>-<short name>
Severity: SEV1 (run stopped) / SEV2 (degraded) / SEV3 (no loss)
Status: resolved / monitoring

## Impact
GPU-hours lost: ___  (wall-clock h x GPUs)   Tokens rewound: ___   Cost at $/GPU-h: ___
Checkpoints affected: <ids>   Data manifest range: <shard/sample ids>

## Timeline (UTC)
hh:mm  first signal (which metric, value, threshold)
hh:mm  alert fired / acknowledged by ___
hh:mm  decision: rewind to step ___, fresh nodes ___
hh:mm  training resumed

## Diagnosis
Which branch of the spike tree, and the evidence for it
(fresh-node re-run result, batch inspection, Xids, per-rank grad norms)

## Root cause
The underlying cause, and why our checks did not catch it earlier

## What went well / what went badly

## Action items
- [ ] <change>  owner ___  due ___  (prefer automation over a runbook step)
```

## How frontier labs do it

- **Meta, Llama 3 (Jul 2024)**: 16K H100s on RoCE for the 405B; flight recorder and NCCLX watchdogs for hangs; tools that rank suspect process groups to find stragglers; power swings of tens of megawatts when all GPUs pause together; above 90% effective training time ([arXiv 2407.21783](https://arxiv.org/abs/2407.21783)).
- **Meta research clusters (Oct 2024)**: health checks as the "first-line defense"; **lemon nodes** (machines that fail repeatedly) found from signals such as Xid counts; they were 1.2% of the larger cluster, and removing them cut large-job (512+ GPU) failures from 14% to 4%. Large jobs ran at ETTR 0.85-0.9 ([arXiv 2410.21680](https://arxiv.org/abs/2410.21680)).
- **ByteDance MegaScale (Feb 2024)**: 55.2% MFU for 175B on 12,288 GPUs; heartbeat daemons, fast self-checks (RDMA loopback, intra-node NCCL), two-stage checkpoints (GPU to host memory in seconds, then storage in the background), CUDA-event timelines for stragglers ([arXiv 2402.15627](https://arxiv.org/abs/2402.15627)).
- **Google, Gemini (Dec 2023)**: recovers from redundant in-memory copies of the model state instead of reloading from storage; goodput of the largest job rose from 85% to 97%; deterministic replay and scanners against SDC ([arXiv 2312.11805](https://arxiv.org/abs/2312.11805)). Google's fleet study measures goodput per layer of the stack ([arXiv 2502.06982](https://arxiv.org/abs/2502.06982)).
- **DeepSeek (2024-2025)**: Fire-Flyer 2 (10,000 PCIe A100s): weekly validator, 5-minute async checkpoints to the 3FS file system, a year of Xid statistics ([arXiv 2408.14158](https://arxiv.org/abs/2408.14158)). DeepSeek-V3 on 2,048 H800s: a multi-plane fat-tree network, each GPU-NIC pair on its own plane, so a failed port does not cut a node off; interconnect flaps and SDC listed as open problems ([arXiv 2505.09343](https://arxiv.org/abs/2505.09343)).
- **Ai2, OLMo 2 and OLMo 3 (2025)**: burn-in on two clusters, pre-job GPU checks with auto-cordon ([arXiv 2501.00656](https://arxiv.org/abs/2501.00656)); OLMo 3 32B took about 47 days for all pretraining stages on 512-1,024 H100s, durations that include "all crash resumptions" ([arXiv 2512.13961](https://arxiv.org/abs/2512.13961)), which M12 turns into goodput ≈ 0.73.
- **Imbue (Jun 2024)**: a full bring-up guide for 4,088 H100s with open-source health checks and an InfiniBand burn-in script ([code](https://github.com/imbue-ai/cluster-health)).
- **Microsoft AI, MAI Base 2 (Oct 2026)**: 16K GB200s for 38 days at 89% goodput, "the fraction of time training progressed", and 21% MFU; activation-gradient clipping caught a malformed example from a preprocessing bug ([post](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/)). M13 lists more 2026 goodput figures.

## Common mistakes and misconceptions

- "Paid GPU-hours = $6ND / (P \cdot \text{MFU})$" → That is useful GPU-hours. Divide by goodput: at 0.80, 2.19M useful hours cost 2.73M paid.
- "A reservation costs money once we start training" → It costs from handover; bring-up, blocked days and end margin are all paid. A 1,024-GPU idle day is about \$49K at \$2.
- "Nodes that pass DCGM are healthy" → Diagnostics miss flapping links, slow NICs and GPUs that fail only under days of load. Add all-pairs nccl-tests and a 24-72 h training burn-in.
- "Every loss spike is bad data; skip the batch" → First re-run on fresh nodes (SDC) and watch for spikes on other data (recipe). Skipping fixes only bad batches and state-dependent spikes.
- "Auto-restart should retry forever" → That makes crash loops (Meta: 35 requeues, 548 preemptions). Cap retries and drain repeat-offender nodes.
- "A hung job will raise an error" → NVLink and network stalls often hang silently. You need watchdog timeouts, heartbeats and flight-recorder dumps.
- "If MFU looks fine on day one, the network is fine" → One bad link can hold MFU at 60-80% of expected, weeks later. Alert on tokens/s against a rolling median.
- "Checkpoint as often as possible" → Each save stalls training. Use Young's interval with the real stall and failure rate, and save asynchronously.

## Lab

**L18 · Pretrain a Small Model End to End** (`labs/l18_pretrain_run/`). Shared with M12. You tokenize this course's own lesson text with the L02 BPE, write `uint16` token shards with a JSON manifest and a memory-mapped loader, and train a small GPT with a validation curve. From this lesson it practises the operations core: **exact checkpoint resume** (model, optimizer, learning-rate schedule, RNG and data-loader state), so a stopped and resumed run gives bit-identical losses on CPU (the restore launch gate in miniature), and logging tokens/s and MFU, the numbers behind the throughput alerts. An optional longer GPU run lets you try the spike detector and a restart drill.

```bash
uv run pytest tests/labs/test_l18_pretrain_run.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l18_pretrain_run.py   # your attempt
```

## Read more

- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) — Meta, 2024. Section 3.3.4 and Table 5: the interruption breakdown.
- [Revisiting Reliability in Large-Scale Machine Learning Research Clusters](https://arxiv.org/abs/2410.21680) — Kokolis et al., 2024. Failure rates, MTTF vs job size, ETTR model, lemon nodes.
- [MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs](https://arxiv.org/abs/2402.15627) — ByteDance, 2024. Heartbeats, diagnostics, fast recovery, stragglers.
- [From bare metal to a 70B model: infrastructure set-up and scripts](https://imbue.com/blog/70b-infrastructure) — Imbue, 2024. The most practical bring-up guide, with symptom-to-cause lists.
- [OPT-175B logbook](https://github.com/facebookresearch/metaseq/blob/main/projects/OPT/chronicles/OPT175B_Logbook.pdf) — Meta, 2022. Day-by-day notes from a run with dozens of restarts.
- [Gemini: A Family of Highly Capable Multimodal Models](https://arxiv.org/abs/2312.11805) — Google, 2023. Section 3: in-memory replicas, 97% goodput, SDC.
- [Fire-Flyer AI-HPC](https://arxiv.org/abs/2408.14158) — DeepSeek, 2024. Validator suite, 5-minute checkpoints, Xid data.
- [Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures](https://arxiv.org/abs/2505.09343) — DeepSeek, 2025. Multi-plane network and open robustness problems.
- [Understanding Silent Data Corruption in LLM Training](https://arxiv.org/abs/2502.12340) — Ma et al., 2025. What real SDC does to gradients and loss.
- [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311) — Chowdhery et al., 2022. Section 5.1: skip-and-restart, and why spikes are not just bad data.
- [Xid catalog](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html) — NVIDIA. Every Xid and its recovery action.
- [Introducing ML Productivity Goodput](https://cloud.google.com/blog/products/ai-machine-learning/goodput-metric-as-measure-of-ml-productivity) — Google Cloud, 2024. Scheduling, runtime and program goodput.

## Key terms

- **Goodput** — Useful training GPU-hours divided by paid GPU-hours; plan 0.80 for a first 32B run.
- **Useful GPU-hours** — $6ND / (P \cdot \text{MFU})$ in hours: the run's length if every step hits the planned MFU.
- **ETTR** — Effective training time ratio: productive time over scheduled time for a job.
- **Take-or-pay contract** — A reservation paid in full whether or not you use it.
- **Acceptance test** — Checks a cluster must pass before you accept it, ideally before billing starts.
- **Burn-in** — Hours of full load to expose weak hardware before the real run.
- **DCGM** — NVIDIA Data Center GPU Manager: GPU telemetry and diagnostics (`dcgmi diag -r 1..4`).
- **Bus bandwidth (busbw)** — nccl-tests all-reduce metric $S/t \cdot 2(n-1)/n$, comparable to link peak.
- **Xid** — An NVIDIA driver error code in the kernel log, each with a recovery action.
- **Lemon node** — A machine that causes repeated failures until fixed or removed.
- **Hot spare** — A tested node ready inside the network to replace a failed one in minutes.
- **Straggler** — A rank that works but is slow, so all others wait.
- **Hang** — A job stuck without an error, usually inside a collective.
- **Flight recorder** — PyTorch's per-rank ring buffer of recent collectives, dumped on timeout.
- **Silent data corruption (SDC)** — Hardware producing wrong values with no error report.
- **Data manifest** — The frozen record of which shards and samples feed each step.
- **Launch gate** — A numeric pass/fail check before the main run starts.
- **Post-mortem** — A blameless write-up of an incident: timeline, root cause, action items.
