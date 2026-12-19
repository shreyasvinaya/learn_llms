# L18 · Pretrain a Small Model End to End

## Goal

Run a real, small pretraining job from raw text to a trained model, with the same parts a
30-40B run has. It works offline: the corpus is this course's own lesson Markdown
(`content/**/*.md`, about 1.8 MB), read when the run starts.

You build:

- a **document split** into train and validation sets (whole documents, no leaks),
- **token shards**: documents encoded to `uint16` ids, written as raw `.bin` files plus a JSON
  manifest, read back with `np.memmap` (a memory map: the OS reads pages from disk only when
  you touch them),
- a **resumable batch loader**: deterministic order, a new shuffle each epoch, and a state dict
  you can save and restore,
- the **training step and loop**: AdamW, warmup + cosine or WSD, gradient clipping, optional
  bf16 autocast on CUDA, a validation loss on a fixed set,
- **atomic checkpoints** with model, optimizer, step, all RNG states and the loader state. A run
  that stops and resumes gives *bit-identical* losses and weights on CPU,
- **metrics**: tokens/s and MFU (model FLOPs utilization: useful model FLOP/s divided by the
  peak FLOP/s of the device).

The tokenizer is the byte-level BPE from lab L02 and the model is the Llama-style GPT from lab
L04. Both are imported from their `solution.py`, so you do not need to finish those labs first.
You can plug in your own tokenizer: any object with `encode`/`decode`, a `vocab` dict or a
`vocab_size`, and `special_tokens["<|endoftext|>"]` or an `eot_id`.

## Read first

- **M12** · Pretraining: the compute math ($C \approx 6ND$, MFU), learning-rate schedules
  (cosine and WSD), mixed precision, and the sections on monitoring and checkpointing.
- **M22** · Running the Cluster: goodput (the share of paid GPU time that trains the model),
  GEMM burn-in at node bring-up, and auto-restart from the latest checkpoint.
- Labs **L02** (BPE) and **L04** (tiny GPT) explain the two parts you import.

## Files

- `exercise.py`: your file. Every function that raises `NotImplementedError` is yours.
- `solution.py`: the reference.
- `tests/labs/test_l18_pretrain_run.py`: the tests (26, about 5 s on a laptop CPU).

Given (do not change): the corpus readers (`load_course_corpus`, `download_tinystories`,
`load_tinystories`), the tokenizer helpers (`train_tokenizer`, `save_bpe`, `load_bpe`,
`vocab_size_of`, `eot_id_of`, `tokenizer_fingerprint`), `pick_device`, `measure_peak_flops`,
`ShardLoader.__init__`, `fixed_val_batches`, `TrainConfig`, `History`, `lr_at`,
`make_optimizer`, `RunConfig`, `run` and the CLI.

## Steps

1. `split_documents(docs, val_fraction, seed)`. You choose the rule. The test checks
   properties: every document lands in exactly one split, the split is deterministic, about
   `val_fraction` goes to validation, exact duplicates never land on both sides, and a
   document's side does not change when other documents are added or removed.
2. `encode_documents(docs, tok, eot_id)`. One `uint16` array: each document's ids, then
   `eot_id`. Raise `ValueError` for an id that does not fit in 16 bits.
3. `write_shards(...)` and `read_shards(...)`. Raw `.bin` files with no header, and a
   manifest with `name`, `dtype`, `tokenizer_hash`, `total_tokens` and
   `shards: [{"file", "tokens"}]`. `read_shards` returns memmaps and raises `ValueError` if the
   tokenizer hash is wrong or a shard is shorter or longer than its manifest says.
4. `ShardLoader.next_batch`, `state_dict` and `load_state_dict`. `__init__` already lists
   the windows: `(shard index, start)` pairs, `seq_len + 1` tokens each, stride `seq_len`.
   Each epoch must visit every window once, in a new order. The state format is your design.
   The test checks one property: a fresh loader restored from the state yields exactly the
   batches the original would have yielded next: early in epoch 0, exactly at the end of an
   epoch, and inside epoch 1.
5. `train_step(...)`. Set the LR from `lr_at(step, cfg)` on every param group, run the forward
   pass (under bf16 autocast only on CUDA with `cfg.bf16`), backward, clip the global gradient
   norm, step. Return `(loss, grad_norm before clipping)`.
6. `evaluate(model, batches)`. The mean loss over the fixed batches, with no gradients, and the
   model left in the train/eval mode it had.
7. `train(...)`. The loop, as the docstring says: history, evals at step 0, every
   `eval_every` steps and at the end, and a checkpoint every `ckpt_every` steps.
8. `save_checkpoint` and `load_checkpoint`. Save model, optimizer, step, loader state and the
   Python, NumPy and torch RNG states. The save must be atomic. The key test trains 12 steps
   straight, and also 5 steps, save, load into fresh objects (a *different* random init),
   7 more steps. The data is small, so the 12 steps cover 3 epochs and the save falls inside
   epoch 1. The two runs must give the same losses (exact float equality) and the same
   weights (`torch.equal`).
9. `matmul_params`, `flops_per_token` and `mfu`. The test compares `flops_per_token` with
   PyTorch's own FLOP counter (`torch.utils.flop_counter.FlopCounterMode`) on a real forward
   and backward pass.

## Run

```bash
uv run pytest tests/labs/test_l18_pretrain_run.py -q                      # reference
LAB_TARGET=exercise uv run pytest tests/labs/test_l18_pretrain_run.py -q  # your attempt
LAB_TARGET=exercise uv run pytest tests/labs/test_l18_pretrain_run.py -q -k "loader or checkpoint"
```

The full run, from the repository root:

```bash
uv run python -m labs.l18_pretrain_run.solution --steps 300 --device auto   # reference
uv run python -m labs.l18_pretrain_run.exercise --steps 300 --device auto   # your code
uv run python -m labs.l18_pretrain_run.solution --help                      # all flags
```

The run writes the tokenizer (`tokenizer.json`), the shards and `ckpt.pt` to `--out-dir`
(default `runs/l18`). Run the same command again and it resumes from the checkpoint. Use
`--no-resume` or a new `--out-dir` for a fresh run. `--stop-after 150` stops at step 150
without a final checkpoint, like a crash. Run the command again to see the restart.

### Expected numbers (CPU)

Measured on an Apple M2 Pro CPU (approximate). Other machines differ, and the course text
changes when lessons are edited, so treat losses as ±0.1. Throughput and time depend a lot on
what else runs on the machine: the ranges below are from a busy and an idle machine.

| Command | Time | Val loss (nats/token) | Throughput | MFU |
|---|---|---|---|---|
| defaults (`--device cpu`, 300 steps, ~0.8 epoch) | ~25-50 s (8-13 s of it trains the BPE) | 6.95 → 3.9 | ~20-50k tok/s | ~6-13% |
| `--device cpu --steps 2000 --warmup 100 --eval-every 250` | ~1.5-3 min | 6.95 → 2.85 | ~25-50k tok/s | ~6-12% |

The default model has about 1.0M parameters (0.86M in matmuls), vocabulary 1,024 + 1, context
128, and batch 16. Its loss at initialization is $\ln(1025) \approx 6.93$. The run prints MFU
twice: with the attention term ($6N + 12LHQT$, PaLM's convention) and on the $6N$ basis that
lesson M22 uses for goodput budgets. MFU here is measured
against the fp32 matmul peak that `measure_peak_flops` finds on the same CPU (about
2.2-2.7 TFLOP/s). A tiny model on a CPU spends most of its time on Python and small kernels,
so a low MFU is normal. In the 2,000-step run the train loss (~2.3-2.6 over the last steps)
ends below the validation loss (~2.85): with about 0.75M training tokens, the model sees each
token about 5.4 times and starts to memorize.

## Run it on a GPU (optional)

`--device auto` picks `cuda` if available, else `mps` (Apple GPU), else `cpu`. The tests always
run on CPU. On a GPU, train on TinyStories (Eldan & Li 2023,
[arXiv:2305.07759](https://arxiv.org/abs/2305.07759)), short stories with a small vocabulary.
`--dataset tinystories` downloads `TinyStoriesV2-GPT4-valid.txt` (22.5 MB) from Hugging Face
once, with `urllib`. `--tinystories-split train` downloads the 2.2 GB training file instead.

```bash
uv run python -m labs.l18_pretrain_run.solution --dataset tinystories \
  --vocab-size 2048 --tokenizer-bytes 1000000 \
  --d-model 384 --n-layers 6 --n-heads 6 --n-kv-heads 2 --ffn-hidden 1024 \
  --seq-len 256 --batch-size 64 --steps 1500 --warmup 100 --max-lr 1e-3 --min-lr 1e-4 \
  --eval-every 250 --eval-batches 16 --ckpt-every 500 --device auto --out-dir runs/l18_ts
```

What to expect (approximate):

| Where | Time for 1,500 steps | Val loss (nats/token) | Throughput |
|---|---|---|---|
| Apple M2 Pro GPU (`mps`, fp32), measured | ~18 min | 7.70 → 1.76 | ~24k tok/s, MFU ~36% of the measured fp32 peak |
| Free Colab or Kaggle T4 (fp32), estimate, not measured | ~10-15 min | about 1.8 | ~30-40k tok/s |

The model has 11.0M parameters (10.2M in matmuls). The 22.5 MB file gives 5.5M training
tokens, so 1,500 steps of 16,384 tokens is about 4.5 epochs. The train loss (1.44) ends below
the validation loss: the model starts to memorize. For a longer run without repeats, use
`--tinystories-split train --max-bytes 200000000` (the first 200 MB, about 50M tokens).
Data preparation (BPE on 1 MB, then encoding 22.5 MB in pure Python) takes about 30 s.

bf16 autocast is on by default on CUDA. A GPU without native bf16 (such as the T4) trains in
fp32 instead; the run prints a note.

## Hints

Open these only when you are stuck.

<details><summary>1. split_documents</summary>

Hash each document's text together with the seed, for example
`u = int.from_bytes(sha256(f"{seed}\0{doc}".encode()).digest()[:8], "big") / 2**64`, which
is uniform in $[0, 1)$. The document goes to validation if `u < val_fraction`. A shuffle with
a seeded RNG is deterministic too, but it fails two properties: copies of one document can land
on both sides, and adding one document moves many others.
</details>

<details><summary>2. encode_documents</summary>

Collect the ids in a Python list, convert once with `np.asarray(ids, dtype=np.int64)`, check
`min() >= 0` and `max() <= 65535`, then `.astype(np.uint16)`. Casting to `uint16` first would
turn id 70,000 into 70,000 − 65,536 = 4,464 without an error.
</details>

<details><summary>3. write_shards / read_shards</summary>

`tokens[i : i + shard_size].tofile(path)` writes raw bytes, 2 per token.
`np.memmap(path, dtype=np.uint16, mode="r")` maps it back. The memmap length tells you if the
file was truncated. Compare it with the manifest.
</details>

<details><summary>4. ShardLoader</summary>

A compact design: when an epoch starts, save `dict(self.rng.bit_generator.state)`, then draw
`order = self.rng.permutation(n_windows)`. The state is `(epoch, position, that saved RNG
state)`. To load, set `self.rng.bit_generator.state` to the saved state, draw the permutation
again (you get the same order, and the RNG ends in the same state as the original), then set
`position`. Start a new epoch when `position + batch_size > n_windows`. For each window
`(i, s)`, the row is `shards[i][s : s + seq_len + 1]`: `x = row[:-1]` and `y = row[1:]`.
Convert with `np.stack(rows).astype(np.int64)` and `torch.from_numpy`.
</details>

<details><summary>5. train_step / evaluate</summary>

`with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_bf16):`
around the forward pass only. Then `opt.zero_grad(set_to_none=True)`, `loss.backward()`,
`norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)` (it returns
the norm *before* clipping), `opt.step()`. In `evaluate`, remember `was = model.training`,
call `model.eval()`, use `torch.no_grad()`, and finish with `model.train(was)`. All batches
have the same size, so the mean of the batch losses is the mean over tokens.
</details>

<details><summary>6. train</summary>

`done = step + 1`. Evaluate when `done % eval_every == 0 or done == cfg.steps`, and once
before the first step when `start_step == 0`. Time only the training step
(`time.perf_counter()` around `next_batch` + `train_step`; `loss.item()` waits for the GPU,
so the time is honest). Checkpoint with
`save_checkpoint(ckpt_path, model, opt, done, loader, {"history": asdict(history)})`.
</details>

<details><summary>7. save_checkpoint / load_checkpoint</summary>

Put everything in one dict: `model.state_dict()`, `opt.state_dict()` (it holds AdamW's
moments $m$ and $v$ and the step count), `step`, `loader.state_dict()`, `random.getstate()`,
`np.random.get_state()`, `torch.get_rng_state()`, and `torch.cuda.get_rng_state_all()` when
CUDA is available. Write it to `path.tmp` with `torch.save`, call `f.flush()` and
`os.fsync(f.fileno())`, then `os.replace(tmp, path)`. `os.replace` is atomic on POSIX and
Windows, so a crash leaves either the old file or the new one. In a `finally:`, delete `tmp`
if it still exists. To load, use `torch.load(path, map_location="cpu", weights_only=False)`
(the file holds non-tensor objects; load only files you wrote) and restore each part with the
matching `load_state_dict` / `setstate` / `set_rng_state`.
</details>

<details><summary>8. matmul_params / flops_per_token / mfu</summary>

$N$ = the weights (and biases) of every `nn.Linear`, each tensor counted once. A tied LM head
*is* the embedding matrix, so it counts once. An untied input embedding is a lookup and does
not count. Then (PaLM, [arXiv:2204.02311](https://arxiv.org/abs/2204.02311), Appendix B):

$$\text{FLOPs/token} = 6N + 12\,L\,H\,Q\,T.$$

$6N$: 2 FLOPs per parameter forward (multiply and add) and 4 backward (gradients for the input
and for the weight). The attention term: per layer and token, $QK^\top$ costs $2HQT$ and
$PV$ costs $2HQT$ forward, so $4HQT$. Times 3 for forward + backward gives $12HQT$ per
layer, for $L$ layers. Here $H$ is the number of query heads, $Q$ the head dimension and
$T$ the context length. This counts the full $T \times T$ score matrix even though the causal
mask makes half of it zero. Kaplan et al. ([arXiv:2001.08361](https://arxiv.org/abs/2001.08361))
count only $QK^\top$ ($6\,L\,T\,d_{\text{attn}}$, half this term); lesson M12 quotes that form.
Last:

$$\text{MFU} = \frac{\text{tokens/s} \times \text{FLOPs/token}}{\text{peak FLOP/s}}.$$

Example: $N = 10^9$, $L = 24$, $H = 16$, $Q = 128$, $T = 2048$ gives
$6\times10^9 + 1.208\times10^9 = 7.21\times10^9$ FLOPs/token. At 20,000 tokens/s on one H100
(989 TFLOP/s dense BF16) that is $1.44\times10^{14} / 9.89\times10^{14} = 14.6\%$ MFU.
</details>

## Stretch goals

- **Tokenizer size vs loss.** Compare `--vocab-size 512`, `1024` and `2048` at 300 steps.
  Nats per token are not comparable across tokenizers (a bigger vocabulary packs more text in
  each token). Convert to bits per byte:
  $\text{bpb} = \text{loss} \times \text{tokens} / (\text{bytes} \times \ln 2)$ over the
  validation set. Measured (CPU, 300 steps, approximate): vocabulary 512 gives 3.31
  nats/token and 2.67 bpb; 1,024 gives 3.98 and 2.59; 2,048 gives 4.60 and 2.50. The loss per
  token goes up, but the loss per byte goes down.
- **Cosine vs WSD.** Run `--schedule wsd` at the default 300 steps and compare the final
  validation loss. Measured (approximate): cosine 3.98, WSD 3.79 nats/token. Then branch: save a checkpoint in the stable phase, and run
  two short cooldowns from it to two different end steps. One run then gives you models at
  two token counts.
- **Loss-spike drill (lesson M22).** At step 150, feed one bad batch (random ids) with the LR
  raised 10x. Log the gradient norm, flag a spike when it is above 5x its running median, then
  rewind to the last checkpoint, skip the bad batch (advance the loader by one batch) and
  continue. Check that the final validation loss is within 0.05 of a clean run.
