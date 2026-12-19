from conftest import load_lab

impl = load_lab("l18_pretrain_run")

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from labs.l04_tiny_gpt.solution import GPT, GPTConfig, cosine_lr  # noqa: E402

# ---------------------------------------------------------------- shared fixtures


class ByteTokenizer:
    """A tokenizer the learner could plug in instead of BPE: raw UTF-8 bytes + EOT."""

    vocab_size = 257
    eot_id = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


@pytest.fixture(scope="module")
def course_docs() -> list[str]:
    return impl.load_course_corpus(max_bytes=80_000)


@pytest.fixture(scope="module")
def token_stream(course_docs: list[str]) -> np.ndarray:
    # Built with the test's own byte tokenizer, so loader and training tests do not
    # depend on the learner's encode/shard code.
    ids: list[int] = []
    for d in course_docs:
        ids += list(d.encode("utf-8")) + [256]
    return np.asarray(ids, dtype=np.uint16)


def tiny_gpt(vocab: int = 257, seed: int = 0, tie: bool = False) -> GPT:
    torch.manual_seed(seed)
    cfg = GPTConfig(
        vocab_size=vocab,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden=64,
        max_seq_len=32,
        tie_embeddings=tie,
    )
    return GPT(cfg)


def windows_of(shards: list[np.ndarray], seq_len: int) -> Counter[bytes]:
    """Brute force: every non-overlapping (seq_len + 1)-window, stride seq_len."""
    out: Counter[bytes] = Counter()
    for s in shards:
        for start in range(0, len(s) - seq_len, seq_len):
            out[np.asarray(s[start : start + seq_len + 1], dtype=np.int64).tobytes()] += 1
    return out


# ---------------------------------------------------------------- part 1-2: data


def test_course_corpus_is_split_into_documents(course_docs: list[str]) -> None:
    assert len(course_docs) >= 10
    assert all(d.strip() == d and d for d in course_docs)
    assert sum(len(d.encode()) for d in course_docs) >= 80_000


def test_split_documents_is_disjoint_complete_and_deterministic() -> None:
    docs = [f"document number {i}\n" * (i % 5 + 1) for i in range(2000)]
    train, val = impl.split_documents(docs, 0.1, seed=0)
    assert Counter(train) + Counter(val) == Counter(docs)
    assert not set(train) & set(val)
    assert 0.07 < len(val) / len(docs) < 0.13
    assert impl.split_documents(docs, 0.1, seed=0) == (train, val)
    assert impl.split_documents(docs, 0.1, seed=1)[1] != val
    # Each split keeps the input order.
    assert train == [d for d in docs if d in set(train)]


def test_split_documents_open_ended_properties() -> None:
    # Open-ended: any split rule is fine if (a) an exact duplicate never lands on both
    # sides (that would leak validation text into training) and (b) a document's side
    # does not depend on which other documents are in the corpus.
    rng = random.Random(0)
    base = [
        f"story {i}: " + " ".join(rng.choice("abcdefgh") for _ in range(20)) for i in range(800)
    ]
    docs = base + base[:300]  # 300 exact duplicates
    rng.shuffle(docs)
    train, val = impl.split_documents(docs, 0.2, seed=3)
    assert not set(train) & set(val)
    _, val_sub = impl.split_documents(base[:400], 0.2, seed=3)
    assert set(val_sub) == set(val) & set(base[:400])


def test_encode_documents_matches_reference_with_eot() -> None:
    tok = impl.train_tokenizer(["low lower lowest newest widest"] * 3, 280, 10_000)
    eot = impl.eot_id_of(tok)
    docs = ["low lower", "newest widest!", "ünïcödé ok"]
    got = impl.encode_documents(docs, tok, eot)
    expected = [i for d in docs for i in tok.encode(d) + [eot]]
    assert got.dtype == np.uint16
    assert got.tolist() == expected
    assert int((got == eot).sum()) == len(docs)


def test_encode_documents_rejects_ids_that_overflow_uint16() -> None:
    class Big:
        def encode(self, text: str) -> list[int]:
            return [70_000]  # would silently wrap to 4464 in a plain uint16 cast

    with pytest.raises(ValueError):
        impl.encode_documents(["x"], Big(), eot_id=0)


def test_shards_roundtrip_through_memmap(tmp_path: Path) -> None:
    tokens = np.random.default_rng(0).integers(0, 60_000, size=10_007).astype(np.uint16)
    manifest = impl.write_shards(tokens, tmp_path, 4096, "train", "abc123")
    meta = json.loads(Path(manifest).read_text())
    assert meta["total_tokens"] == 10_007
    assert meta["tokenizer_hash"] == "abc123"
    assert [s["tokens"] for s in meta["shards"]] == [4096, 4096, 1815]
    for s in meta["shards"]:  # raw uint16, 2 bytes per token, no header
        assert (tmp_path / s["file"]).stat().st_size == 2 * s["tokens"]
    shards = impl.read_shards(manifest, expected_hash="abc123")
    assert all(isinstance(s, np.memmap) for s in shards)
    np.testing.assert_array_equal(np.concatenate(shards), tokens)


def test_read_shards_checks_tokenizer_hash_and_sizes(tmp_path: Path) -> None:
    tokens = np.arange(100, dtype=np.uint16)
    manifest = impl.write_shards(tokens, tmp_path, 64, "val", "hash-A")
    with pytest.raises(ValueError):
        impl.read_shards(manifest, expected_hash="hash-B")
    # A truncated shard (an interrupted copy) must be caught, not read short.
    first = tmp_path / json.loads(Path(manifest).read_text())["shards"][0]["file"]
    first.write_bytes(first.read_bytes()[:-2])
    with pytest.raises(ValueError):
        impl.read_shards(manifest)


def test_loader_epoch_visits_every_window_once(token_stream: np.ndarray) -> None:
    shards = [token_stream[:5000], token_stream[5000:12_001]]
    seq_len, batch = 32, 4
    loader = impl.ShardLoader(shards, batch, seq_len, seed=0)
    ref = windows_of(shards, seq_len)
    n_batches = sum(ref.values()) // batch
    seen: Counter[bytes] = Counter()
    for _ in range(n_batches):
        x, y = loader.next_batch()
        assert x.shape == y.shape == (batch, seq_len)
        assert x.dtype == y.dtype == torch.int64
        torch.testing.assert_close(x[:, 1:], y[:, :-1])
        for row_x, row_y in zip(x, y, strict=True):
            seen[torch.cat([row_x, row_y[-1:]]).numpy().tobytes()] += 1
    # Every window at most once, and all but the dropped partial batch seen.
    assert max(seen.values()) == 1
    assert set(seen) <= set(ref)
    assert len(seen) == n_batches * batch


def test_loader_is_deterministic_and_reshuffles_each_epoch(token_stream: np.ndarray) -> None:
    shards = [token_stream[:3000]]
    n_windows = (3000 - 1) // 16

    def stream(seed: int, n: int) -> list[torch.Tensor]:
        loader = impl.ShardLoader(shards, 1, 16, seed=seed)
        return [loader.next_batch()[0][0] for _ in range(n)]

    a, b, c = stream(7, 2 * n_windows), stream(7, 2 * n_windows), stream(8, n_windows)
    assert all(torch.equal(p, q) for p, q in zip(a, b, strict=True))
    assert not all(torch.equal(p, q) for p, q in zip(a[:n_windows], c, strict=True))
    epoch1, epoch2 = a[:n_windows], a[n_windows:]
    assert sorted(t.numpy().tobytes() for t in epoch1) == sorted(
        t.numpy().tobytes() for t in epoch2
    )
    assert not all(torch.equal(p, q) for p, q in zip(epoch1, epoch2, strict=True))


# 124 + 93 = 217 windows, so 54 batches of 4 per epoch: k = 3 is early in epoch 0,
# k = 54 is exactly at the epoch boundary, k = 70 is inside epoch 1.
@pytest.mark.parametrize("k", [3, 54, 70])
def test_loader_resume_matches_uninterrupted_stream(
    token_stream: np.ndarray, tmp_path: Path, k: int
) -> None:
    # Open-ended: the state dict's contents are your design; the property is that a
    # fresh loader restored from it continues the stream exactly.
    shards = [token_stream[:4000], token_stream[4000:7000]]
    assert len(impl.ShardLoader(shards, 4, 32).windows) == 217
    ref = impl.ShardLoader(shards, 4, 32, seed=5)
    expected = [ref.next_batch() for _ in range(k + 30)]

    a = impl.ShardLoader(shards, 4, 32, seed=5)
    for _ in range(k):
        a.next_batch()
    torch.save(a.state_dict(), tmp_path / "loader.pt")
    for _ in range(10):  # the snapshot must not change when `a` moves on
        a.next_batch()
    b = impl.ShardLoader(shards, 4, 32, seed=5)
    b.next_batch()  # a used loader must be fully overwritten by load_state_dict
    b.load_state_dict(torch.load(tmp_path / "loader.pt", weights_only=False))
    for x_ref, y_ref in expected[k:]:
        x, y = b.next_batch()
        assert torch.equal(x, x_ref) and torch.equal(y, y_ref)


# ---------------------------------------------------------------- part 3: training


def test_train_step_matches_reference_update() -> None:
    cfg = impl.TrainConfig(steps=100, max_lr=1e-2, min_lr=1e-3, warmup=10, max_grad_norm=0.05)
    model, ref = tiny_gpt(seed=1), tiny_gpt(seed=1)
    opt, ref_opt = impl.make_optimizer(model, cfg), impl.make_optimizer(ref, cfg)
    gen = torch.Generator().manual_seed(0)
    for step in (0, 1, 40):
        x = torch.randint(0, 257, (4, 16), generator=gen)
        y = torch.randint(0, 257, (4, 16), generator=gen)
        loss, norm = impl.train_step(model, opt, x, y, step, cfg)

        lr = cosine_lr(step, 1e-2, 1e-3, 10, 100)
        for g in ref_opt.param_groups:
            g["lr"] = lr
        ref_opt.zero_grad()
        _, ref_loss = ref(x, y)
        ref_loss.backward()
        ref_norm = torch.nn.utils.clip_grad_norm_(ref.parameters(), 0.05)
        ref_opt.step()

        assert loss == pytest.approx(ref_loss.item(), rel=1e-6)
        assert norm == pytest.approx(ref_norm.item(), rel=1e-5)
        assert ref_norm.item() > 0.05  # clipping is active, so a missing clip fails
        assert all(g["lr"] == pytest.approx(lr) for g in opt.param_groups)
        for p, q in zip(model.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-7)


def test_evaluate_is_mean_loss_and_leaves_model_unchanged() -> None:
    model = tiny_gpt(seed=2)
    gen = torch.Generator().manual_seed(1)
    batches = [
        (
            torch.randint(0, 257, (3, 16), generator=gen),
            torch.randint(0, 257, (3, 16), generator=gen),
        )
        for _ in range(3)
    ]
    before = [p.detach().clone() for p in model.parameters()]
    model.train()
    got = impl.evaluate(model, batches)
    with torch.no_grad():
        expected = sum(model(x, y)[1].item() for x, y in batches) / 3
    assert got == pytest.approx(expected, rel=1e-6)
    assert model.training
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(p, b) for p, b in zip(model.parameters(), before, strict=True))
    model.eval()
    impl.evaluate(model, batches)
    assert not model.training


def test_train_records_history_and_learns(token_stream: np.ndarray) -> None:
    cfg = impl.TrainConfig(steps=40, max_lr=1e-2, min_lr=1e-3, warmup=5, eval_every=15)
    model = tiny_gpt(seed=0)
    loader = impl.ShardLoader([token_stream[:20_000]], 8, 32, seed=0)
    val = impl.fixed_val_batches(token_stream[20_000:30_000], 8, 32, 2)
    hist = impl.train(model, impl.make_optimizer(model, cfg), loader, val, cfg)
    assert len(hist.train_losses) == len(hist.grad_norms) == 40
    assert [s for s, _ in hist.val_losses] == [0, 15, 30, 40]  # also after the last step
    assert hist.tokens == 40 * 8 * 32
    assert hist.train_seconds > 0 and hist.tokens_per_s > 0
    assert hist.val_losses[-1][1] < hist.val_losses[0][1] - 1.0


# ---------------------------------------------------------------- part 4: checkpoints


def test_checkpoint_resume_is_bit_identical(token_stream: np.ndarray, tmp_path: Path) -> None:
    n_steps, k = 12, 5
    cfg = impl.TrainConfig(steps=n_steps, max_lr=1e-2, min_lr=1e-3, warmup=3, eval_every=0)
    # 9 + 9 = 18 windows = 4 batches per epoch: 12 steps are 3 epochs, and the save at
    # step 5 falls inside epoch 1, so the loader state must carry the epoch's order.
    shards = [token_stream[:300], token_stream[300:600]]

    def fresh(seed: int) -> tuple[GPT, Any, Any]:
        model = tiny_gpt(seed=seed)
        return model, impl.make_optimizer(model, cfg), impl.ShardLoader(shards, 4, 32, seed=11)

    model, opt, loader = fresh(0)
    straight = impl.train(model, opt, loader, [], cfg).train_losses

    model_a, opt_a, loader_a = fresh(0)
    first = impl.train(model_a, opt_a, loader_a, [], cfg, end_step=k).train_losses
    impl.save_checkpoint(tmp_path / "ckpt.pt", model_a, opt_a, k, loader_a)
    del model_a, opt_a, loader_a

    model_b, opt_b, loader_b = fresh(123)  # different init: everything must come from disk
    step, _ = impl.load_checkpoint(tmp_path / "ckpt.pt", model_b, opt_b, loader_b)
    assert step == k
    second = impl.train(model_b, opt_b, loader_b, [], cfg, start_step=step).train_losses

    assert first + second == straight  # exact float equality, not approx
    for p, q in zip(model.parameters(), model_b.parameters(), strict=True):
        assert torch.equal(p, q)


def test_checkpoint_restores_global_rng_states(token_stream: np.ndarray, tmp_path: Path) -> None:
    model = tiny_gpt()
    cfg = impl.TrainConfig()
    opt = impl.make_optimizer(model, cfg)
    loader = impl.ShardLoader([token_stream[:1000]], 2, 16)
    random.seed(1)
    np.random.seed(2)
    torch.manual_seed(3)
    impl.save_checkpoint(tmp_path / "c.pt", model, opt, 0, loader, {"note": "hi"})
    draws = (random.random(), np.random.rand(), torch.rand(1).item())
    random.seed(9)
    np.random.seed(9)
    torch.manual_seed(9)
    _, extra = impl.load_checkpoint(tmp_path / "c.pt", model, opt, loader)
    assert extra == {"note": "hi"}
    assert (random.random(), np.random.rand(), torch.rand(1).item()) == draws


def test_checkpoint_save_is_atomic(
    token_stream: np.ndarray, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tiny_gpt()
    opt = impl.make_optimizer(model, impl.TrainConfig())
    loader = impl.ShardLoader([token_stream[:1000]], 2, 16)
    path = tmp_path / "ckpt.pt"
    impl.save_checkpoint(path, model, opt, 7, loader)

    real_save = torch.save

    def crash_mid_write(obj: Any, f: Any, *args: Any, **kwargs: Any) -> None:
        if isinstance(f, str | os.PathLike):
            Path(f).write_bytes(b"half a checkpoint")
        else:
            f.write(b"half a checkpoint")
        raise OSError("node died during the write")

    monkeypatch.setattr(torch, "save", crash_mid_write)
    with pytest.raises(OSError):
        impl.save_checkpoint(path, model, opt, 8, loader)
    monkeypatch.setattr(torch, "save", real_save)

    step, _ = impl.load_checkpoint(path, model, opt, loader)
    assert step == 7  # the old checkpoint survived the crash
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt.pt"]  # no stray temp file


# ---------------------------------------------------------------- part 5: metrics


@pytest.mark.parametrize("tie", [False, True])
def test_matmul_params_excludes_embedding_lookup(tie: bool) -> None:
    model = tiny_gpt(tie=tie)
    total = sum(p.numel() for p in model.parameters())
    norms = (2 * 2 + 1) * 32  # two RMSNorm gains per layer + final norm
    embed = 0 if tie else 257 * 32  # an untied input table is a lookup, not a matmul
    assert impl.matmul_params(model) == total - norms - embed


def test_flops_per_token_matches_torch_flop_counter() -> None:
    # Independent reference: torch counts the FLOPs of every matmul it runs.
    model = tiny_gpt(seed=0)
    b, t = 2, 32
    x = torch.randint(0, 257, (b, t))
    with FlopCounterMode(display=False) as counter:
        _, loss = model(x, x)
        loss.backward()
    counts = counter.get_flop_counts()["Global"]
    mm = sum(v for op, v in counts.items() if "mm" in str(op))
    attn_fwd = sum(
        v
        for op, v in counts.items()
        if "scaled_dot_product" in str(op) and "backward" not in str(op)
    )
    # Model FLOPs: backward = 2x forward for attention too (torch's flash backward also
    # counts a recompute, a hardware FLOP that MFU leaves out).
    expected = (mm + 3 * attn_fwd) / (b * t)
    got = impl.flops_per_token(impl.matmul_params(model), 2, 4, 8, t)
    assert got == pytest.approx(expected, rel=1e-9)
    no_attn = impl.flops_per_token(impl.matmul_params(model), 2, 4, 8, t, include_attention=False)
    assert no_attn == pytest.approx(mm / (b * t), rel=1e-9)


def test_mfu_math_on_given_numbers() -> None:
    # A 1B-matmul-parameter model, L=24, H=16, Q=128, T=2048:
    # 6N = 6.0e9, attention 12*24*16*128*2048 = 1.2079595520e9.
    fpt = impl.flops_per_token(1_000_000_000, 24, 16, 128, 2048)
    assert fpt == pytest.approx(6e9 + 1_207_959_552)
    # 20,000 tok/s on one H100 (989 TFLOP/s dense BF16): about 14.6% MFU.
    assert impl.mfu(20_000.0, fpt, 989e12) == pytest.approx(20_000 * fpt / 989e12)
    assert impl.mfu(20_000.0, fpt, 989e12) == pytest.approx(0.14576, rel=1e-3)
    assert impl.mfu(1000.0, 6e9, 1e14) == pytest.approx(0.06)


def test_measure_peak_flops_is_positive_and_finite() -> None:
    peak = impl.measure_peak_flops(torch.device("cpu"), n=256, iters=3)
    assert math.isfinite(peak) and peak > 1e8


# ---------------------------------------------------------------- part 6: the run


def test_run_val_loss_drops_on_course_corpus(tmp_path: Path) -> None:
    cfg = impl.RunConfig(
        out_dir=str(tmp_path / "run"),
        max_bytes=150_000,
        vocab_size=512,
        tokenizer_bytes=60_000,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden=172,
        seq_len=64,
        batch_size=16,
        steps=150,
        warmup=15,
        eval_every=50,
        eval_batches=4,
        ckpt_every=0,
        device="cpu",
        peak_flops=1e12,
        seed=0,
    )
    result = impl.run(cfg, log=None)
    s = result.summary
    assert s["first_val_loss"] == pytest.approx(math.log(513), abs=0.3)  # uniform at init
    assert s["final_val_loss"] < s["first_val_loss"] - 1.5
    assert s["steps_done"] == 150
    assert s["tokens_per_s"] > 0 and 0 < s["mfu"] < 1
    assert (tmp_path / "run" / "train.json").exists() and (tmp_path / "run" / "ckpt.pt").exists()


def test_run_resumes_after_a_crash_like_a_straight_run(tmp_path: Path) -> None:
    common: dict[str, Any] = dict(
        max_bytes=40_000,
        val_fraction=0.3,
        d_model=32,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        ffn_hidden=64,
        seq_len=32,
        batch_size=4,
        steps=30,
        warmup=3,
        eval_every=10,
        eval_batches=2,
        ckpt_every=10,
        device="cpu",
        peak_flops=1e12,
    )
    straight = impl.run(
        impl.RunConfig(out_dir=str(tmp_path / "a"), **common), ByteTokenizer(), None
    )
    crashed = impl.RunConfig(out_dir=str(tmp_path / "b"), stop_after=17, **common)
    impl.run(crashed, ByteTokenizer(), None)  # dies at step 17; last checkpoint is step 10
    resumed = impl.run(impl.RunConfig(out_dir=str(tmp_path / "b"), **common), ByteTokenizer(), None)
    assert resumed.history.train_losses == straight.history.train_losses
    assert resumed.history.val_losses == straight.history.val_losses
    assert resumed.summary["steps_done"] == 30
    assert 0 < resumed.summary["goodput"] <= 1  # this process's time only, not the crashed one
    # A third launch finds the finished checkpoint: it trains nothing, so its goodput is 0.
    done = impl.run(impl.RunConfig(out_dir=str(tmp_path / "b"), **common), ByteTokenizer(), None)
    assert done.history.train_losses == straight.history.train_losses
    assert done.summary["goodput"] == 0
    for p, q in zip(straight.model.parameters(), resumed.model.parameters(), strict=True):
        assert torch.equal(p, q)


def test_cli_parses_flags() -> None:
    args = impl.build_parser().parse_args(
        ["--steps", "7", "--device", "cpu", "--dataset", "tinystories", "--no-bf16"]
    )
    cfg = impl.RunConfig(**vars(args))
    assert (cfg.steps, cfg.device, cfg.dataset, cfg.bf16) == (7, "cpu", "tinystories", False)
    assert cfg.max_bytes is None and cfg.resume
