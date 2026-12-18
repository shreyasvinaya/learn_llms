from conftest import load_lab

impl = load_lab("l02_bpe")

import random  # noqa: E402

import pytest  # noqa: E402

WORDS = (
    "the of and to in is that for it as with was on be by this are or at from but not have "
    "model token tokens tokenizer training train trained data language large transformer "
    "attention layer layers learning rate loss gradient compute scaling parameters lower "
    "lowest newer newest wider widest café naïve résumé 東京 数据 模型 😀 🚀"
).split()


def make_corpus(n_words: int, seed: int) -> str:
    rng = random.Random(seed)
    weights = [1.0 / (i + 1) for i in range(len(WORDS))]  # Zipf-like
    out = []
    for i in range(n_words):
        out.append(rng.choices(WORDS, weights)[0])
        if i % 13 == 12:
            out.append(rng.choice([".", ",", "!", "'s", " 2026", "\n", "  ", "_x", "3.14"]))
    return " ".join(out)


CORPUS = make_corpus(4000, seed=0)
HELD_OUT = make_corpus(800, seed=1)


@pytest.fixture(scope="module")
def trained() -> "impl.ByteBPETokenizer":
    tok = impl.ByteBPETokenizer(special_tokens=["<|endoftext|>", "<|pad|>"])
    tok.train(CORPUS, vocab_size=400)
    return tok


# ---- pre-tokenization ----


@pytest.mark.parametrize(
    ("text", "chunks"),
    [
        ("Hello world's 42!!", ["Hello", " world", "'s", " 42", "!!"]),
        ("I'm here  now", ["I", "'m", " here", " ", " now"]),
        ("\n\nok_go 3.14", ["\n", "\n", "ok", "_", "go", " 3", ".", "14"]),
        ("they'll we've you're it'd", ["they", "'ll", " we", "'ve", " you", "'re", " it", "'d"]),
        ("café 東京 😀😀", ["café", " 東京", " 😀😀"]),
        ("end   ", ["end", "   "]),
    ],
)
def test_pretokenize(text: str, chunks: list[str]) -> None:
    assert impl.pretokenize(text) == chunks


def test_pretokenize_lossless() -> None:
    for text in (CORPUS, HELD_OUT, "", "  \t\n x\r\n", "a__b--c"):
        assert "".join(impl.pretokenize(text)) == text


# ---- helpers ----


def test_get_pair_counts_weighted() -> None:
    counts = impl.get_pair_counts([([1, 2, 1, 2], 1), ([1, 2], 3), ([7], 5), ([], 2)])
    assert dict(counts) == {(1, 2): 5, (2, 1): 1}


def test_merge() -> None:
    ids = [1, 1, 1, 2, 1, 1]
    assert impl.merge(ids, (1, 1), 9) == [9, 1, 2, 9]
    assert ids == [1, 1, 1, 2, 1, 1]  # not modified in place
    assert impl.merge([1, 1, 1, 1], (1, 1), 9) == [9, 9]
    assert impl.merge([3, 4], (4, 3), 9) == [3, 4]
    assert impl.merge([], (1, 2), 9) == []
    assert impl.merge([5], (5, 5), 9) == [5]


# ---- training ----


def test_train_hand_computed() -> None:
    # Bytes a=97 b=98 c=99 d=100. Round 1: (a,a) appears 4 times -> 256.
    # Then aaabdaaabac = [256 a b d 256 a b a c]: (256,a) and (a,b) tie at 2;
    # the smaller pair (97,98) wins -> 257. Then (256,257) appears twice -> 258.
    tok = impl.ByteBPETokenizer()
    tok.train("aaabdaaabac", vocab_size=259)
    assert tok.merges == {(97, 97): 256, (97, 98): 257, (256, 257): 258}
    assert tok.vocab[258] == b"aaab"
    assert tok.encode("aaabdaaabac") == [258, 100, 258, 97, 99]


def test_train_stops_when_nothing_to_merge() -> None:
    tok = impl.ByteBPETokenizer()
    tok.train("ab ab", vocab_size=1000)
    # chunks "ab", " ab": merge (a,b) -> 256, then (" ", 256) -> 257, then nothing is left.
    assert tok.merges == {(97, 98): 256, (32, 256): 257}
    assert all(len(tok.encode(c)) == 1 for c in ("ab", " ab"))


def test_vocab_size_validation() -> None:
    with pytest.raises(ValueError):
        impl.ByteBPETokenizer().train("abc", vocab_size=255)


def test_vocab_structure(trained: "impl.ByteBPETokenizer") -> None:
    assert len(trained.merges) == 400 - 256
    assert sorted(trained.merges.values()) == list(range(256, 400))
    assert trained.special_tokens == {"<|endoftext|>": 400, "<|pad|>": 401}
    assert len(trained.vocab) == 402
    for (a, b), new_id in trained.merges.items():
        assert a < new_id and b < new_id
        assert trained.vocab[new_id] == trained.vocab[a] + trained.vocab[b]


def test_merges_stay_inside_chunks(trained: "impl.ByteBPETokenizer") -> None:
    for new_id in trained.merges.values():
        text = trained.vocab[new_id].decode("utf-8", errors="replace")
        # GPT-2 chunks carry at most one leading space (or are pure whitespace).
        assert " " not in text.lstrip(" ") or text.strip() == ""


def test_special_tokens_not_learned() -> None:
    tok = impl.ByteBPETokenizer(special_tokens=["<|endoftext|>"])
    tok.train("<|endoftext|>".join([CORPUS[:2000]] * 5), vocab_size=320)
    assert not any(b"endoftext" in tok.vocab[i] for i in tok.merges.values())


def test_special_tokens_split_training_text() -> None:
    # Specials are document borders: dropping them must not invent " ab" chunks.
    tok = impl.ByteBPETokenizer(special_tokens=["<|eot|>"])
    tok.train("ab<|eot|>ab<|eot|>ab", vocab_size=1000)
    assert tok.merges == {(97, 98): 256}


def test_training_deterministic() -> None:
    a, b = impl.ByteBPETokenizer(), impl.ByteBPETokenizer()
    a.train(CORPUS, vocab_size=300)
    b.train(CORPUS, vocab_size=300)
    assert list(a.merges.items()) == list(b.merges.items())


def test_first_merge_is_most_frequent_pair() -> None:
    tok = impl.ByteBPETokenizer()
    tok.train(CORPUS, vocab_size=257)
    counts: dict[tuple[int, int], int] = {}
    for chunk in impl.pretokenize(CORPUS):
        b = chunk.encode("utf-8")
        for pair in zip(b, b[1:], strict=False):
            counts[pair] = counts.get(pair, 0) + 1
    best = max(counts.values())
    assert list(tok.merges) == [min(p for p, c in counts.items() if c == best)]


# ---- encoding / decoding ----


def reference_encode(tok: "impl.ByteBPETokenizer", text: str) -> list[int]:
    """Apply every merge, in training order, to each chunk."""
    out: list[int] = []
    for chunk in impl.pretokenize(text):
        ids = list(chunk.encode("utf-8"))
        for (a, b), new_id in tok.merges.items():
            i, nxt = 0, []
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                    nxt.append(new_id)
                    i += 2
                else:
                    nxt.append(ids[i])
                    i += 1
            ids = nxt
        out.extend(ids)
    return out


def test_encode_matches_rank_order_reference(trained: "impl.ByteBPETokenizer") -> None:
    for text in (HELD_OUT, "lowest newest widest tokenizer", "東京の数据模型 😀🚀!!"):
        assert trained.encode(text) == reference_encode(trained, text)


def test_encode_uses_rank_not_position() -> None:
    # (b,c) was learned before (a,b), so "abc" must become [a, bc], not [ab, c].
    tok = impl.ByteBPETokenizer()
    tok.merges = {(98, 99): 256, (97, 98): 257}
    tok._build_vocab()
    assert tok.encode("abc") == [97, 256]
    assert tok.encode("abcab") == [97, 256, 257]


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "hello world",
        "héllo wörld",
        "東京 数据",
        "😀🚀 emoji",
        "tabs\tand\nnewlines\r\n",
        "a" * 500,
        "x_y-z 1234567 's'",
    ],
)
def test_roundtrip(trained: "impl.ByteBPETokenizer", text: str) -> None:
    assert trained.decode(trained.encode(text)) == text
    untrained = impl.ByteBPETokenizer()
    assert untrained.encode(text) == list(text.encode("utf-8"))
    assert untrained.decode(untrained.encode(text)) == text


def test_roundtrip_corpus(trained: "impl.ByteBPETokenizer") -> None:
    assert trained.decode(trained.encode(HELD_OUT)) == HELD_OUT
    assert all(0 <= i < 400 for i in trained.encode(HELD_OUT))


def test_decode_multibyte_and_invalid() -> None:
    tok = impl.ByteBPETokenizer()
    assert tok.decode(list("é".encode())) == "é"
    assert tok.decode([0xC3]) == "\ufffd"


def test_special_tokens(trained: "impl.ByteBPETokenizer") -> None:
    eot, pad = 400, 401
    text = "hello<|endoftext|><|pad|>world<|endoftext|>"
    ids = trained.encode(text, allowed_special=True)
    assert ids.count(eot) == 2 and ids.count(pad) == 1
    assert ids[-1] == eot
    assert ids[: ids.index(eot)] == trained.encode("hello")
    assert trained.decode(ids) == text

    plain = trained.encode(text, allowed_special=False)
    assert eot not in plain and pad not in plain
    assert trained.decode(plain) == text
    assert trained.encode(text) == plain  # safe default: specials are plain text


def test_special_tokens_longest_match_first() -> None:
    tok = impl.ByteBPETokenizer(special_tokens=["<|a|>", "<|a|>b"])
    ids = tok.encode("<|a|>b<|a|>", allowed_special=True)
    assert ids == [tok.special_tokens["<|a|>b"], tok.special_tokens["<|a|>"]]


# ---- compression ----


def test_compression_ratio() -> None:
    assert impl.compression_ratio(HELD_OUT, impl.ByteBPETokenizer()) == 1.0
    ratios = []
    for size in (256, 300, 400, 600):
        tok = impl.ByteBPETokenizer()
        tok.train(CORPUS, vocab_size=size)
        ratios.append(impl.compression_ratio(HELD_OUT, tok))
    assert ratios[0] == 1.0
    assert all(b > a for a, b in zip(ratios, ratios[1:], strict=False))
    assert ratios[-1] > 2.5
    expected = len(HELD_OUT.encode("utf-8")) / len(tok.encode(HELD_OUT))
    assert ratios[-1] == pytest.approx(expected)
