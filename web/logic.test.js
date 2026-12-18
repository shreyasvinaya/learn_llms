import { describe, expect, test } from "bun:test";
import * as L from "./logic.js";

const DAY = L.DAY_MS;

describe("slugify", () => {
  test("basic headings", () => {
    expect(L.slugify("How frontier labs do it")).toBe("how-frontier-labs-do-it");
    expect(L.slugify("  KV cache: memory & cost (GQA)  ")).toBe("kv-cache-memory-cost-gqa");
    expect(L.slugify("Why scale by $\\sqrt{d_k}$")).toBe("why-scale-by-sqrtdk");
    expect(L.slugify("Résumé — naïve")).toBe("resume-naive");
  });
  test("ref and heading produce the same id", () => {
    const md = "# T\n## Scaled dot-product attention\n### Why scale by $\\sqrt{d_k}$\n";
    const ids = L.headingsFromMarkdown(md).map((h) => L.slugify(h.text));
    expect(ids).toContain(L.slugify("Why scale by $\\sqrt{d_k}$"));
  });
});

describe("headingsFromMarkdown", () => {
  test("skips fenced code and trailing hashes", () => {
    const md = "# Title\n## A ##\n```python\n# comment\n## not\n```\n~~~\n## also not\n~~~\n### B\n";
    expect(L.headingsFromMarkdown(md)).toEqual([
      { depth: 1, text: "Title" },
      { depth: 2, text: "A" },
      { depth: 3, text: "B" },
    ]);
  });
  test("unclosed fence swallows the rest", () => {
    expect(L.headingsFromMarkdown("## A\n```\n## B")).toEqual([{ depth: 2, text: "A" }]);
  });
});

describe("protectMath", () => {
  test("inline and display math become placeholders", () => {
    const { text, math } = L.protectMath("a $x^2$ b\n\n$$\n\\sum_i x_i\n$$\n");
    expect(math).toEqual([
      { tex: "x^2", display: false },
      { tex: "\\sum_i x_i", display: true },
    ]);
    expect(text).toBe("a KATEXPH0END b\n\nKATEXPH1END\n");
  });
  test("code blocks and inline code are left alone", () => {
    const src = "`$x$` and ``a $b$ c``\n```bash\necho $HOME $PATH\n```\n";
    expect(L.protectMath(src)).toEqual({ text: src, math: [] });
  });
  test("currency and escaped dollars are not math", () => {
    const src = "costs $5 and $10 per hour, \\$x\\$ too";
    expect(L.protectMath(src).math).toEqual([]);
  });
  test("math does not span paragraphs", () => {
    expect(L.protectMath("$a\n\nb$").math).toEqual([]);
  });
  test("backslashes and underscores inside math survive", () => {
    const { math } = L.protectMath("$\\frac{a_1}{b_2} \\$ x$");
    expect(math[0].tex).toBe("\\frac{a_1}{b_2} \\$ x");
  });
  test("restoreMath renders in place", () => {
    const { text, math } = L.protectMath("x $a$ y $$b$$");
    const html = L.restoreMath(`<p>${text}</p>`, math, (t, d) => `[${d ? "D" : "I"}:${t}]`);
    expect(html).toBe("<p>x [I:a] y [D:b]</p>");
  });
});

describe("links and labs", () => {
  test("lessonRouteFromHref", () => {
    expect(L.lessonRouteFromHref("../modeling/M06-attention.md")).toBe("#/lesson/M06");
    expect(L.lessonRouteFromHref("M06-attention.md#kv-cache")).toBe("#/lesson/M06/kv-cache");
    expect(L.lessonRouteFromHref("https://arxiv.org/abs/1706.03762")).toBeNull();
  });
  test("labCommands", () => {
    expect(L.labCommands("labs/l01_autograd")).toEqual([
      "uv run pytest tests/labs/test_l01_autograd.py",
      "LAB_TARGET=exercise uv run pytest tests/labs/test_l01_autograd.py",
    ]);
  });
});

const seeded = (seed = 1) => () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;

describe("shuffling", () => {
  test("shuffle keeps elements", () => {
    const s = L.shuffle([1, 2, 3, 4, 5], seeded(3));
    expect([...s].sort()).toEqual([1, 2, 3, 4, 5]);
  });
  test("shuffledOrder is never the identity", () => {
    for (let seed = 1; seed < 50; seed++) {
      const s = L.shuffledOrder(3, seeded(seed));
      expect(s.some((v, i) => v !== i)).toBe(true);
    }
    expect(L.shuffledOrder(1)).toEqual([0]);
    expect(L.shuffledOrder(2, () => 0.99)).toEqual([1, 0]);
  });
  test("sampleQuestions", () => {
    expect(L.sampleQuestions([1, 2, 3], 2, seeded()).length).toBe(2);
    expect(L.sampleQuestions([1, 2, 3], 10).length).toBe(3);
  });
});

describe("checking answers", () => {
  const mcq = { options: [{ correct: false }, { correct: true }, { correct: false }, { correct: false }] };
  const multi = { options: [{ correct: true }, { correct: true }, { correct: false }, { correct: false }] };
  test("mcq", () => {
    expect(L.checkChoice(mcq, [1]).correct).toBe(true);
    expect(L.checkChoice(mcq, [2])).toEqual({ correct: false, correctIdx: [1], wrongPicked: [2], missed: [1] });
  });
  test("multi needs exactly the correct set", () => {
    expect(L.checkChoice(multi, [1, 0]).correct).toBe(true);
    expect(L.checkChoice(multi, [0]).missed).toEqual([1]);
    expect(L.checkChoice(multi, [0, 1, 2]).wrongPicked).toEqual([2]);
    expect(L.checkChoice(multi, []).correct).toBe(false);
  });
  test("parseNumber", () => {
    expect(L.parseNumber("1,234.5")).toBe(1234.5);
    expect(L.parseNumber("1.5e9")).toBe(1.5e9);
    expect(L.parseNumber(" 70B ")).toBe(7e10);
    expect(L.parseNumber("3 k")).toBe(3000);
    expect(L.parseNumber("-0.5")).toBe(-0.5);
    expect(L.parseNumber("abc")).toBeNaN();
    expect(L.parseNumber("")).toBeNaN();
    expect(L.parseNumber("2GB")).toBeNaN();
  });
  test("numeric with tolerance and common errors", () => {
    const q = { answer: 140, tolerance: 0.02, common_errors: [{ value: 70, why: "forgot K and V" }] };
    expect(L.checkNumeric(q, 141).correct).toBe(true);
    expect(L.checkNumeric(q, 150)).toEqual({ correct: false, error: null });
    expect(L.checkNumeric(q, 70.5).error.why).toBe("forgot K and V");
    expect(L.checkNumeric(q, NaN)).toEqual({ correct: false, error: null });
    expect(L.checkNumeric({ answer: 0, tolerance: 0.01 }, 0.005).correct).toBe(true);
  });
  test("order", () => {
    const q = { items: ["a", "b", "c"] };
    expect(L.checkOrder(q, [0, 1, 2]).correct).toBe(true);
    expect(L.checkOrder(q, [1, 0, 2])).toEqual({ correct: false, misplaced: [0, 1] });
    expect(L.moveItem([0, 1, 2], 2, -1)).toEqual([0, 2, 1]);
    expect(L.moveItem([0, 1, 2], 0, -1)).toEqual([0, 1, 2]);
  });
  test("free pass mark", () => {
    expect(L.freeIsCorrect(70)).toBe(true);
    expect(L.freeIsCorrect(69)).toBe(false);
  });
});

describe("progress and Leitner deck", () => {
  const t0 = 1_700_000_000_000;
  test("miss enters box 1, due tomorrow", () => {
    const p = L.recordAnswer(L.emptyProgress(), "M06-q01", false, t0);
    expect(p.deck["M06-q01"]).toEqual({ box: 1, due: t0 + DAY });
    expect(L.dueCards(p, t0)).toEqual([]);
    expect(L.dueCards(p, t0 + DAY)[0]).toMatchObject({ qid: "M06-q01", lesson: "M06", box: 1 });
  });
  test("correct due review moves up with 1, 2, 4, 8, 16 day intervals", () => {
    const p = L.recordAnswer(L.emptyProgress(), "M06-q01", false, t0);
    let now = t0;
    const gaps = [];
    for (let k = 0; k < 6; k++) {
      now = p.deck["M06-q01"].due;
      L.recordAnswer(p, "M06-q01", true, now);
      gaps.push((p.deck["M06-q01"].due - now) / DAY);
    }
    expect(gaps).toEqual([2, 4, 8, 16, 16, 16]);
    expect(p.deck["M06-q01"].box).toBe(5);
    L.recordAnswer(p, "M06-q01", false, now);
    expect(p.deck["M06-q01"].box).toBe(1);
  });
  test("correct answer before due does not promote", () => {
    const p = L.recordAnswer(L.emptyProgress(), "M06-q01", false, t0);
    L.recordAnswer(p, "M06-q01", true, t0 + 1000);
    expect(p.deck["M06-q01"].box).toBe(1);
  });
  test("correct answer never seen before does not enter the deck", () => {
    const p = L.recordAnswer(L.emptyProgress(), "M06-q02", true, t0);
    expect(p.deck).toEqual({});
    expect(p.questions["M06-q02"]).toMatchObject({ attempts: 1, correct: 1, everCorrect: true });
  });
  test("mastery", () => {
    const p = L.emptyProgress();
    const ids = ["M06-q01", "M06-q02", "M06-q03", "M06-q04"];
    L.recordAnswer(p, ids[0], true, t0);
    L.recordAnswer(p, ids[1], false, t0);
    L.recordAnswer(p, ids[1], true, t0 + 1); // correct but still in box 1
    L.recordAnswer(p, ids[2], false, t0);
    L.recordAnswer(p, ids[2], true, t0 + DAY); // promoted to box 2
    expect(L.lessonMastery(p, ids)).toBe(0.5);
    expect(L.lessonMastery(p, [])).toBe(0);
    expect(L.boxCounts(p)).toEqual([1, 1, 0, 0, 0]);
    expect(L.nextDue(p)).toBe(t0 + DAY);
  });
  test("quiz results and next lesson", () => {
    const lessons = [{ id: "O01" }, { id: "M01" }, { id: "D01" }];
    const p = L.emptyProgress();
    expect(L.nextLessonId(lessons, p)).toBe("O01");
    L.setRead(p, "O01", true, t0);
    expect(L.nextLessonId(lessons, p)).toBe("O01");
    L.recordQuizResult(p, "O01", 8, 10, ["O01-q03"], t0);
    L.recordQuizResult(p, "O01", 5, 10, [], t0);
    expect(p.lessons.O01).toMatchObject({ best: 80, last: 50, lastMissed: [] });
    expect(L.nextLessonId(lessons, p)).toBe("M01");
  });
  test("normalizeProgress", () => {
    expect(L.normalizeProgress(null)).toEqual(L.emptyProgress());
    expect(() => L.normalizeProgress([])).toThrow();
    expect(() => L.normalizeProgress({ version: 99 })).toThrow();
    const p = L.normalizeProgress({ version: 1, deck: { a: { box: 2, due: 5 }, b: { box: 9, due: 1 } } });
    expect(p.deck).toEqual({ a: { box: 2, due: 5 } });
    expect(p.lessons).toEqual({});
  });
  test("lessonOf and summarizeByLesson", () => {
    expect(L.lessonOf("M06-q14")).toBe("M06");
    expect(L.lessonOf("bad")).toBeNull();
    expect(
      L.summarizeByLesson([
        { lesson: "M06", correct: true },
        { lesson: "M06", correct: false },
        { lesson: "D01", correct: true },
      ]),
    ).toEqual({ M06: { correct: 1, total: 2 }, D01: { correct: 1, total: 1 } });
  });
});
