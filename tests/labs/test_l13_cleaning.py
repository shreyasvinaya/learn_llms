from conftest import load_lab

impl = load_lab("l13_cleaning")

GOOD = (
    "The river town grew slowly over two centuries, and its people learned to live with the "
    "seasons.\n"
    "Farmers planted wheat in the spring and harvested it before the autumn rains arrived.\n"
    "Merchants carried grain to the coast, where ships waited to take it to distant markets.\n"
    "Children walked to the small stone school that stood beside the old mill.\n"
    "Every winter the river froze, and families gathered around the fire to share stories."
)


def test_good_document_passes_everything() -> None:
    text = impl.normalize_text(GOOD)
    assert impl.gopher_quality_reasons(text) == []
    assert impl.gopher_repetition_reasons(text) == []
    assert impl.c4_clean(text) == text
    assert impl.clean_document(GOOD) == text


# ---------------------------------------------------------------- normalization


def test_normalize_nfkc_and_invisible_chars() -> None:
    raw = "ﬁne\u200b ｗｏｒｋ\ufeff\u00a0here\r\nnext\rline\x07!"
    assert impl.normalize_text(raw) == "fine work here\nnext\nline!"


def test_normalize_whitespace_keeps_newlines() -> None:
    assert impl.normalize_text("  a \t\t b  \n\n  c  ") == "a b\n\nc"
    assert impl.normalize_text("café") == impl.normalize_text("cafe\u0301")


# ---------------------------------------------------------------- gopher quality


def _words(n: int, word: str = "the") -> str:
    return " ".join([word] * n)


def test_gopher_word_count_bounds() -> None:
    base = "the cat and the dog "
    assert "word_count" in impl.gopher_quality_reasons((base * 9).strip())  # 45 words
    assert "word_count" not in impl.gopher_quality_reasons((base * 10).strip())  # 50 words
    assert impl.gopher_quality_reasons("") == ["word_count"]
    upper = (base * 20_000).strip()  # exactly 100,000 words: kept
    assert "word_count" not in impl.gopher_quality_reasons(upper)
    assert "word_count" in impl.gopher_quality_reasons(upper + " cat")


def test_gopher_mean_word_length() -> None:
    short = "to of be an and that it is " * 10  # mean length 19/8 = 2.375
    assert "mean_word_length" in impl.gopher_quality_reasons(short)
    long = "the and " + "internationalization " * 60
    assert "mean_word_length" in impl.gopher_quality_reasons(long)
    assert "mean_word_length" not in impl.gopher_quality_reasons(GOOD)
    # The bounds are inclusive: a mean of exactly 3 or exactly 10 is kept.
    three = "the and " + "cat " * 60  # every word has 3 letters
    assert "mean_word_length" not in impl.gopher_quality_reasons(three)
    ten = "the and " + "x" * 24 + " abcdefghij" * 60  # (3 + 3 + 24 + 600) / 63 = 10
    assert "mean_word_length" not in impl.gopher_quality_reasons(ten)


def test_gopher_symbol_ratio_hash_and_ellipsis_separately() -> None:
    words = GOOD.split()[:60]
    base = " ".join(words)
    assert "#" not in base and "..." not in base and "…" not in base
    # 66 words incl. 6 '#' -> 6/66 kept; 67 words incl. 7 '#' -> 7/67 > 0.1 removed.
    assert "symbol_ratio" not in impl.gopher_quality_reasons(base + " #" * 6)
    assert "symbol_ratio" in impl.gopher_quality_reasons(base + " #" * 7)
    # Same for ellipses, both spellings.
    assert "symbol_ratio" in impl.gopher_quality_reasons(base + " ..." * 4 + " …" * 3)
    # Exactly 0.1 is kept: 54 words + 6 '#' = 6/60.
    assert "symbol_ratio" not in impl.gopher_quality_reasons(" ".join(words[:54]) + " #" * 6)
    # The two ratios are separate: 4 '#' and 4 ellipses in 68 words is 4/68 each
    # (a combined count, 8/68, would wrongly remove it).
    mixed = base + " #" * 4 + " ..." * 2 + " …" * 2
    assert "symbol_ratio" not in impl.gopher_quality_reasons(mixed)


def test_gopher_bullet_and_ellipsis_lines() -> None:
    lines = [f"- the item number {i} is good and with value" for i in range(10)]
    assert "bullet_lines" in impl.gopher_quality_reasons("\n".join(lines))
    lines[0] = "the item number 0 is good and with value"  # 9/10 = 0.9 is not > 0.9
    assert "bullet_lines" not in impl.gopher_quality_reasons("\n".join(lines))

    ell = [f"the story of item {i} went on and on and" for i in range(10)]
    for i in range(3):
        ell[i] += "..."
    assert "ellipsis_lines" not in impl.gopher_quality_reasons("\n".join(ell))  # 0.3
    ell[3] += "…"
    assert "ellipsis_lines" in impl.gopher_quality_reasons("\n".join(ell))  # 0.4


def test_gopher_alpha_words_and_stop_words() -> None:
    numbers = " ".join(["the", "and"] + ["12345"] * 20 + ["word"] * 58)  # 75% alpha
    assert "alpha_words" in impl.gopher_quality_reasons(numbers)
    numbers = " ".join(["the", "and"] + ["12345"] * 20 + ["word"] * 78)  # 80% alpha
    assert "alpha_words" not in impl.gopher_quality_reasons(numbers)

    one_stop = " ".join(["The,"] + ["river"] * 60)
    assert "stop_words" in impl.gopher_quality_reasons(one_stop)
    # Same stop word twice is still one distinct stop word.
    assert "stop_words" in impl.gopher_quality_reasons(one_stop + " the")
    # Case and punctuation are ignored.
    assert "stop_words" not in impl.gopher_quality_reasons(one_stop + " (WITH)")


# ---------------------------------------------------------------- repetition


def test_repetition_stats_hand_computed() -> None:
    s = impl.repetition_stats("a b\na b\nc d")
    assert abs(s["dup_line_frac"] - 1 / 3) < 1e-12
    assert abs(s["dup_line_char_frac"] - 3 / 9) < 1e-12
    assert s["dup_para_frac"] == 0.0
    assert abs(s["top_2gram"] - 4 / 6) < 1e-12
    assert s["top_3gram"] == 0.0  # (a b a), (b a b), (a b c), (b c d): all unique
    expected_keys = {
        "dup_line_frac",
        "dup_para_frac",
        "dup_line_char_frac",
        "dup_para_char_frac",
        *(f"top_{n}gram" for n in (2, 3, 4)),
        *(f"dup_{n}gram" for n in range(5, 11)),
    }
    assert set(s) == expected_keys


def test_repetition_paragraphs() -> None:
    text = "first para here\n\nsecond one\n\nfirst para here\n\nfirst para here"
    s = impl.repetition_stats(text)
    assert abs(s["dup_para_frac"] - 2 / 4) < 1e-12
    assert abs(s["dup_para_char_frac"] - 30 / 55) < 1e-12


def test_top_ngram_counts_overlaps_once() -> None:
    # "x x x x y": 2-gram (x, x) occurs 3 times, overlapping, covering 4 words.
    s = impl.repetition_stats("xx xx xx xx yyyy")
    assert abs(s["top_2gram"] - 8 / 12) < 1e-12


def test_top_ngram_tie_takes_largest() -> None:
    # (aa b), (b c), (c d) all occur twice. Covered chars: 6, 4, 4 of 10.
    s = impl.repetition_stats("aa b c d aa b c d")
    assert abs(s["top_2gram"] - 6 / 10) < 1e-12


def test_dup_ngram_excludes_first_occurrence() -> None:
    words = [f"w{i}" for i in range(10)]  # 10 unique words of length 2
    text = " ".join(words + words)
    s = impl.repetition_stats(text)
    # The second copy is fully covered by repeated 5-grams; the first copy is not.
    assert abs(s["dup_5gram"] - 0.5) < 1e-12
    assert abs(s["dup_10gram"] - 0.5) < 1e-12
    words2 = words + words[:7]
    s2 = impl.repetition_stats(" ".join(words2))
    assert abs(s2["dup_5gram"] - 7 / 17) < 1e-12
    assert abs(s2["dup_7gram"] - 7 / 17) < 1e-12
    assert s2["dup_8gram"] == 0.0


def test_repetition_reasons_flags_boilerplate() -> None:
    spam = "\n".join(["Click here to buy cheap watches now."] * 5 + [GOOD])
    reasons = impl.gopher_repetition_reasons(spam)
    assert "dup_line_frac" in reasons and "dup_line_char_frac" in reasons
    assert "dup_5gram" in reasons
    assert impl.clean_document(spam) is None


def test_repetition_reasons_threshold_is_strict() -> None:
    # Exactly 3 of 10 lines duplicated -> 0.30 is not > 0.30.
    uniq = [f"line number {i} talks about a different topic {i * 7}" for i in range(7)]
    text = "\n".join(uniq + uniq[:3])
    assert "dup_line_frac" not in impl.gopher_repetition_reasons(text)
    text = "\n".join(uniq + uniq[:4])
    assert "dup_line_frac" in impl.gopher_repetition_reasons(text)


def test_repetition_reasons_paragraph_thresholds() -> None:
    paras = [f"paragraph {i} is about subject {i}" for i in range(7)]  # equal lengths
    # 2 of 9 paragraphs duplicated: 0.22 of count (<= 0.30) but 0.22 of chars (> 0.20).
    reasons = impl.gopher_repetition_reasons("\n\n".join(paras + paras[:2]))
    assert "dup_para_char_frac" in reasons and "dup_para_frac" not in reasons
    # 3 of 10 is exactly 0.30: kept; 4 of 11 = 0.36: removed.
    assert "dup_para_frac" not in impl.gopher_repetition_reasons("\n\n".join(paras + paras[:3]))
    assert "dup_para_frac" in impl.gopher_repetition_reasons("\n\n".join(paras + paras[:4]))


# ---------------------------------------------------------------- C4


def test_c4_line_rules() -> None:
    page = "\n".join(
        [
            "Home | About | Contact",
            "This page uses cookies to improve your experience.",
            "Please enable JavaScript to view the comments below.",
            "Too short.",
            "The bridge was built in 1932 by local workers.",
            "It carried trains across the valley for decades!",
            'The mayor said "it will stand for another century."',
            "Read our privacy policy before you sign up today.",
            "No terminal punctuation on this long line here",
        ]
    )
    out = impl.c4_clean(page)
    assert out == "\n".join(
        [
            "The bridge was built in 1932 by local workers.",
            "It carried trains across the valley for decades!",
            'The mayor said "it will stand for another century."',
        ]
    )


def test_c4_min_five_words_per_line() -> None:
    five = "One two three four five."
    four = "One two three four."
    body = "The cat sat on the mat today. It was warm in the sun."
    assert impl.c4_clean(f"{body}\n{five}") == f"{body}\n{five}"
    assert impl.c4_clean(f"{body}\n{four}") is None  # only 2 sentences left


def test_c4_page_rules() -> None:
    body = "The cat sat on the mat today. It was warm in the sun. Then it slept for hours!"
    assert impl.c4_clean(body) == body
    assert impl.c4_clean("Lorem Ipsum dolor sit amet.\n" + body) is None
    assert impl.c4_clean(body + "\nfunction f() { return 1; } is code.") is None
    assert impl.c4_clean(body, bad_words=frozenset({"sun"})) is None
    assert impl.c4_clean(body, bad_words=frozenset({"dog"})) == body


def test_c4_needs_three_sentences() -> None:
    two = "The cat sat on the mat today. It was warm in the sun."
    assert impl.c4_clean(two) is None
    three = two + " Then it slept for hours."
    assert impl.c4_clean(three) == three
    # Decimal points are not sentence ends.
    tricky = "Pi is close to 3.14 and e to 2.72 in value. It is a fact of math here."
    assert impl.c4_clean(tricky) is None


# ---------------------------------------------------------------- PII


def test_redact_email() -> None:
    text, counts = impl.redact_pii("Write to jane.doe+news@mail.example.co.uk or bob@x.io.")
    assert text == "Write to <EMAIL> or <EMAIL>."
    assert counts == {"email": 2, "ip": 0, "phone": 0}


def test_redact_ip() -> None:
    text, counts = impl.redact_pii("Hosts 192.168.0.1, 8.8.8.8 and 255.255.255.255.")
    assert text == "Hosts <IP>, <IP> and <IP>."
    assert counts["ip"] == 3
    for not_ip in ("999.1.1.1", "1.2.3.4.5", "256.0.0.1", "version 1.2.3"):
        out, c = impl.redact_pii(not_ip)
        assert out == not_ip and c["ip"] == 0, not_ip


def test_redact_phone() -> None:
    for phone in (
        "(555) 123-4567",
        "555-123-4567",
        "555.123.4567",
        "+1 555 123 4567",
        "5551234567",
    ):
        text, counts = impl.redact_pii(f"Call {phone} now.")
        assert text == "Call <PHONE> now.", phone
        assert counts["phone"] == 1
    for not_phone in ("card 12345678901234", "in 2024-01-15 we", "code 123-45", "id abc5551234567"):
        out, c = impl.redact_pii(not_phone)
        assert out == not_phone and c["phone"] == 0, not_phone


def test_redact_order_email_before_phone() -> None:
    text, counts = impl.redact_pii("Reach 5551234567@sms.example.com today")
    assert text == "Reach <EMAIL> today"
    assert counts == {"email": 1, "ip": 0, "phone": 0}


def test_clean_document_pipeline() -> None:
    raw = GOOD.replace("old mill.", "old mill, call 555-123-4567.") + "\u200b"
    out = impl.clean_document(raw)
    assert out is not None and "<PHONE>" in out and "\u200b" not in out
    assert impl.clean_document("Buy now!!!") is None
