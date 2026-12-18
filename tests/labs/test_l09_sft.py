from conftest import load_lab

impl = load_lab("l09_sft")

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

IGNORE = -100
TOK = impl.ByteTokenizer()
IM_START, IM_END = TOK.special["<|im_start|>"], TOK.special["<|im_end|>"]

CONV = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "2+2?"},
    {"role": "assistant", "content": "4"},
    {"role": "user", "content": "And 3+3?"},
    {"role": "assistant", "content": "6, of course."},
]


def test_render_chat_exact() -> None:
    msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Yo"}]
    expected = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nYo<|im_end|>\n"
    assert impl.render_chat(msgs) == expected
    assert impl.render_chat(msgs[:1], add_generation_prompt=True) == (
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    )
    assert impl.render_chat([]) == ""


def test_tokenize_matches_rendered_text() -> None:
    ids, labels = impl.tokenize_with_labels(CONV, TOK)
    assert ids == TOK.encode(impl.render_chat(CONV))
    assert len(labels) == len(ids)
    assert all(lab == IGNORE or lab == i for lab, i in zip(labels, ids, strict=True))


def test_labels_hand_example() -> None:
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "bc"}]
    ids, labels = impl.tokenize_with_labels(msgs, TOK)
    nl = ord("\n")
    user = [IM_START, *b"user", nl, ord("a"), IM_END, nl]
    asst = [IM_START, *b"assistant", nl, ord("b"), ord("c"), IM_END, nl]
    assert ids == user + asst
    expected = [IGNORE] * len(user) + [IGNORE] * 11 + [ord("b"), ord("c"), IM_END, IGNORE]
    assert labels == expected


def test_trained_text_is_exactly_assistant_replies() -> None:
    ids, labels = impl.tokenize_with_labels(CONV, TOK)
    trained = [lab for lab in labels if lab != IGNORE]
    assert TOK.decode(trained) == "4<|im_end|>6, of course.<|im_end|>"
    # Every <|im_end|> that closes an assistant turn is trained; others are not.
    n_end_trained = sum(1 for lab in labels if lab == IM_END)
    assert n_end_trained == 2
    assert IM_START not in trained


def test_pack_hand_example() -> None:
    ex = [([1, 2, 3], [IGNORE, 2, 3]), ([4, 5], [4, 5]), ([6, 7, 8, 9], [6, 7, 8, 9])]
    out = impl.pack_sequences(ex, max_len=6, pad_id=0)
    assert set(out) >= {"input_ids", "labels", "position_ids", "doc_ids"}
    assert all(v.dtype == torch.long for v in out.values())
    assert out["input_ids"].tolist() == [[1, 2, 3, 4, 5, 0], [6, 7, 8, 9, 0, 0]]
    assert out["labels"].tolist() == [
        [IGNORE, 2, 3, IGNORE, 5, IGNORE],
        [IGNORE, 7, 8, 9, IGNORE, IGNORE],
    ]
    assert out["position_ids"].tolist() == [[0, 1, 2, 0, 1, 0], [0, 1, 2, 3, 0, 0]]
    assert out["doc_ids"].tolist() == [[0, 0, 0, 1, 1, -1], [0, 0, 0, 0, -1, -1]]


def test_pack_exact_fit_and_truncation() -> None:
    ex = [([1, 2], [1, 2]), ([3, 4], [3, 4]), ([5, 6, 7, 8, 9], [5, 6, 7, 8, 9])]
    out = impl.pack_sequences(ex, max_len=4, pad_id=99)
    assert out["input_ids"].tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]
    assert out["position_ids"].tolist() == [[0, 1, 0, 1], [0, 1, 2, 3]]
    assert out["labels"].tolist() == [[IGNORE, 2, IGNORE, 4], [IGNORE, 6, 7, 8]]


def test_pack_preserves_all_tokens() -> None:
    torch.manual_seed(0)
    convs = [
        [
            {"role": "user", "content": "q" * int(torch.randint(1, 30, ()))},
            {"role": "assistant", "content": "a" * int(torch.randint(1, 30, ()))},
        ]
        for _ in range(12)
    ]
    ex = [impl.tokenize_with_labels(c, TOK) for c in convs]
    out = impl.pack_sequences(ex, max_len=128, pad_id=TOK.pad_id)
    flat = out["input_ids"][out["doc_ids"] >= 0].tolist()
    assert flat == [t for ids, _ in ex for t in ids]
    assert out["input_ids"].shape[0] < len(ex)  # packing actually saved rows


def test_block_causal_mask_hand_example() -> None:
    doc = torch.tensor([[0, 0, 1, 1, -1]])
    m = impl.block_causal_mask(doc)
    assert m.dtype == torch.bool and m.shape == (1, 5, 5)
    expected = torch.tensor(
        [
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 0, 0, 1],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(m[0], expected)


def test_block_causal_mask_single_doc_is_causal() -> None:
    m = impl.block_causal_mask(torch.zeros(2, 7, dtype=torch.long))
    assert torch.equal(m, torch.ones(7, 7, dtype=torch.bool).tril().expand(2, 7, 7))


def test_sft_loss_matches_manual() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 11)
    labels = torch.tensor([[IGNORE, 3, IGNORE, 4, 5], [IGNORE, IGNORE, 1, IGNORE, IGNORE]])
    terms = [
        F.cross_entropy(logits[b, t - 1], labels[b, t], reduction="none")
        for b in range(2)
        for t in range(1, 5)
        if labels[b, t] != IGNORE
    ]
    expected = torch.stack(terms).mean()
    torch.testing.assert_close(impl.sft_loss(logits, labels), expected)


def test_sft_loss_ignores_masked_logits() -> None:
    torch.manual_seed(0)
    logits = torch.randn(1, 6, 7, requires_grad=True)
    labels = torch.tensor([[IGNORE, IGNORE, 2, 3, IGNORE, IGNORE]])
    impl.sft_loss(logits, labels).backward()
    assert logits.grad is not None
    used = logits.grad[0].abs().sum(-1) > 0
    assert used.tolist() == [False, True, True, False, False, False]


class TinyLM(nn.Module):
    """One attention layer with learned absolute positions: sensitive to both mask and positions."""

    def __init__(self, vocab: int, d: int = 16, max_pos: int = 64) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_pos, d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, vocab)

    def forward(self, ids: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.tok(ids) + self.pos(pos)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(x + y)


def test_packed_equals_unpacked() -> None:
    """Packing with position_ids and block mask must reproduce per-document results."""
    torch.manual_seed(0)
    model = TinyLM(TOK.vocab_size)
    docs = [[5, 6, 7, 8], [9, 10, 11], [12, 13, 14, 15, 16]]
    ex = [(d, d) for d in docs]
    out = impl.pack_sequences(ex, max_len=14, pad_id=TOK.pad_id)
    assert out["input_ids"].shape == (1, 14)
    mask = impl.block_causal_mask(out["doc_ids"])
    packed = model(out["input_ids"], out["position_ids"], mask)
    start = 0
    for d in docs:
        n = len(d)
        alone = model(
            torch.tensor([d]),
            torch.arange(n)[None],
            torch.ones(n, n, dtype=torch.bool).tril()[None],
        )
        torch.testing.assert_close(packed[0, start : start + n], alone[0], rtol=1e-5, atol=1e-5)
        start += n
    # And the packed loss equals the token-weighted mean of the per-document losses.
    losses, counts = [], []
    for d in docs:
        n = len(d)
        logits = model(torch.tensor([d]), torch.arange(n)[None], torch.ones(n, n).bool().tril())
        losses.append(impl.sft_loss(logits, torch.tensor([d])) * (n - 1))
        counts.append(n - 1)
    expected = torch.stack(losses).sum() / sum(counts)
    torch.testing.assert_close(impl.sft_loss(packed, out["labels"]), expected)


@pytest.mark.parametrize("max_len", [16, 64])
def test_pad_rows_are_safe(max_len: int) -> None:
    ex = [impl.tokenize_with_labels(CONV[:3], TOK)]
    out = impl.pack_sequences(ex, max_len=max_len, pad_id=TOK.pad_id)
    m = impl.block_causal_mask(out["doc_ids"])
    assert m.any(-1).all(), "every query must attend at least one key"
    pad = out["doc_ids"] == -1
    assert (out["input_ids"][pad] == TOK.pad_id).all()
    assert (out["labels"][pad] == IGNORE).all()
