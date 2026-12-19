import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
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
  test("first right answer makes a card; harder questions come back sooner", () => {
    const p = L.emptyProgress();
    L.recordAnswer(p, "M06-q01", true, t0, 3);
    L.recordAnswer(p, "M06-q02", true, t0, 2);
    L.recordAnswer(p, "M06-q03", true, t0, 1);
    expect(p.deck["M06-q01"]).toEqual({ box: 2, due: t0 + 2 * DAY });
    expect(p.deck["M06-q02"]).toEqual({ box: 3, due: t0 + 4 * DAY });
    expect(p.deck["M06-q03"]).toEqual({ box: 4, due: t0 + 8 * DAY });
    expect(p.questions["M06-q02"]).toMatchObject({ attempts: 1, correct: 1, everCorrect: true });
  });
  test("first right answer without a difficulty counts as hard", () => {
    const p = L.recordAnswer(L.emptyProgress(), "M06-q01", true, t0);
    expect(p.deck["M06-q01"]).toEqual({ box: 2, due: t0 + 2 * DAY });
    L.recordAnswer(p, "M06-q02", true, t0, 7);
    expect(p.deck["M06-q02"].box).toBe(2);
  });
  test("a miss goes to box 1 whatever the difficulty", () => {
    const p = L.recordAnswer(L.emptyProgress(), "M06-q01", false, t0, 1);
    expect(p.deck["M06-q01"]).toEqual({ box: 1, due: t0 + DAY });
    L.recordAnswer(p, "M06-q02", true, t0, 1);
    L.recordAnswer(p, "M06-q02", false, t0 + DAY, 1);
    expect(p.deck["M06-q02"].box).toBe(1);
  });
  test("right answers to a card that is not due change nothing; due ones move up", () => {
    const p = L.recordAnswer(L.emptyProgress(), "M06-q01", true, t0, 2); // box 3, due t0 + 4 days
    const before = { ...p.deck["M06-q01"] };
    L.recordAnswer(p, "M06-q01", true, t0 + DAY, 2);
    expect(p.deck["M06-q01"]).toEqual(before);
    L.recordAnswer(p, "M06-q01", true, before.due, 2);
    expect(p.deck["M06-q01"]).toEqual({ box: 4, due: before.due + 8 * DAY });
  });
  test("mastery needs a right answer, a card above box 1 and a review that is not long overdue", () => {
    const p = L.emptyProgress();
    const ids = ["M06-q01", "M06-q02", "M06-q03", "M06-q04"];
    L.recordAnswer(p, ids[0], true, t0, 2); // box 3, due t0 + 4 days
    L.recordAnswer(p, ids[1], false, t0);
    L.recordAnswer(p, ids[1], true, t0 + 1, 2); // right but still in box 1
    L.recordAnswer(p, ids[2], false, t0);
    L.recordAnswer(p, ids[2], true, t0 + DAY, 2); // promoted to box 2, due t0 + 3 days
    expect(L.lessonMastery(p, ids, t0 + DAY)).toBe(0.5);
    expect(L.lessonMastery(p, [], t0)).toBe(0);
    expect(L.boxCounts(p)).toEqual([1, 1, 1, 0, 0]);
    expect(L.nextDue(p)).toBe(t0 + DAY);
    // ids[2]: box 2 (2-day interval), due t0 + 3 days: still counts up to t0 + 5 days.
    expect(L.lessonMastery(p, ids, t0 + 5 * DAY)).toBe(0.5);
    expect(L.lessonMastery(p, ids, t0 + 5 * DAY + 1)).toBe(0.25);
    // ids[0]: box 3 (4-day interval), due t0 + 4 days: fades after t0 + 8 days.
    expect(L.lessonMastery(p, ids, t0 + 8 * DAY + 1)).toBe(0);
    expect(L.isFaded(p.deck[ids[0]], t0 + 8 * DAY)).toBe(false);
    // A right answer in review brings it back.
    L.recordAnswer(p, ids[0], true, t0 + 9 * DAY, 2);
    expect(L.lessonMastery(p, ids, t0 + 9 * DAY)).toBe(0.25);
  });
  test("old saved progress still loads and works", () => {
    // Saved by the earlier app: a right first answer made no card, cards have no difficulty.
    const old = {
      version: 1,
      lessons: { M06: { read: true, best: 80 } },
      questions: {
        "M06-q01": { attempts: 1, correct: 1, everCorrect: true, last: t0, lastCorrect: true },
        "M06-q02": { attempts: 2, correct: 1, everCorrect: true, last: t0, lastCorrect: true },
        "M06-q03": { attempts: 1, correct: 0, everCorrect: false, last: t0, lastCorrect: false },
        "M06-q04": { attempts: 1, correct: 1, everCorrect: true },
      },
      deck: { "M06-q02": { box: 2, due: t0 + 2 * DAY }, "M06-q03": { box: 1, due: t0 + DAY } },
    };
    const p = L.normalizeProgress(JSON.parse(JSON.stringify(old)), t0 + DAY);
    expect(p.deck["M06-q01"]).toEqual({ box: 2, due: t0 + 2 * DAY }); // dated from its last answer
    expect(p.deck["M06-q02"]).toEqual({ box: 2, due: t0 + 2 * DAY }); // kept as it was
    expect(p.deck["M06-q03"]).toEqual({ box: 1, due: t0 + DAY });
    expect(p.deck["M06-q04"]).toEqual({ box: 2, due: t0 + 3 * DAY }); // no date: from load time
    expect(p.lessons).toEqual(old.lessons);
    const ids = ["M06-q01", "M06-q02", "M06-q03", "M06-q04"];
    expect(L.lessonMastery(p, ids, t0 + DAY)).toBe(0.75);
    expect(L.dueCards(p, t0 + 2 * DAY).map((c) => c.qid)).toEqual(["M06-q03", "M06-q02", "M06-q01"]);
    L.recordAnswer(p, "M06-q01", true, t0 + 2 * DAY, 1);
    expect(p.deck["M06-q01"]).toEqual({ box: 3, due: t0 + 6 * DAY });
    // Loading again changes nothing.
    expect(L.normalizeProgress(JSON.parse(JSON.stringify(p)), t0 + 9 * DAY)).toEqual(p);
  });
  test("edge cases: empty deck, bad cards, question with no card", () => {
    const p = L.emptyProgress();
    expect(L.lessonMastery(p, ["M06-q01"], t0)).toBe(0);
    expect(L.dueCards(p, t0)).toEqual([]);
    expect(L.nextDue(p)).toBeNull();
    // A right answer whose card was lost (bad box) gets a fresh card on load.
    const raw = {
      version: 1,
      lessons: {},
      questions: { "M06-q01": { attempts: 1, correct: 1, everCorrect: true, last: t0 } },
      deck: { "M06-q01": { box: 9, due: t0 } },
    };
    expect(L.normalizeProgress(raw, t0).deck["M06-q01"]).toEqual({ box: 2, due: t0 + 2 * DAY });
    // everCorrect without a card does not count toward mastery.
    const q = { ...L.emptyProgress(), questions: { "M06-q01": { everCorrect: true } } };
    expect(L.lessonMastery(q, ["M06-q01"], t0)).toBe(0);
  });
  test("quiz results and next lesson", () => {
    const lessons = [
      { id: "D01", stream: "data", order: 1, phase: 1, prereqs: ["O01"] },
      { id: "M01", stream: "modeling", order: 1, phase: 1, prereqs: ["O01"] },
      { id: "O01", stream: "core", order: 1, phase: 1, prereqs: [] },
    ];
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

describe("study order", () => {
  const lesson = (id, stream, order, phase, prereqs = []) => ({ id, stream, order, phase, prereqs });
  const ids = (ls) => ls.map((l) => l.id);
  const curriculum = JSON.parse(readFileSync(new URL("../curriculum.json", import.meta.url), "utf8"));

  test("phase first, then depth inside the phase, then modeling before data", () => {
    const ls = [
      lesson("D02", "data", 2, 2, ["D01"]),
      lesson("M02", "modeling", 2, 1, ["M01"]),
      lesson("O01", "core", 1, 1),
      lesson("D01", "data", 1, 1, ["O01"]),
      lesson("M03", "modeling", 3, 2, ["M02"]),
      lesson("M01", "modeling", 1, 1, ["O01"]),
      lesson("M04", "modeling", 4, 2, ["M03"]),
      lesson("D03", "data", 3, 2, ["D02"]),
    ];
    expect(ids(L.studyOrder(ls))).toEqual(["O01", "M01", "D01", "M02", "M03", "D02", "M04", "D03"]);
  });
  test("a prereq from a later phase still comes first", () => {
    const ls = [lesson("A", "modeling", 1, 1, ["B"]), lesson("B", "data", 1, 2)];
    expect(ids(L.studyOrder(ls))).toEqual(["B", "A"]);
  });
  test("missing fields, unknown prereqs and cycles do not break it", () => {
    expect(ids(L.studyOrder([{ id: "X" }, { id: "Y", prereqs: ["Z"] }]))).toEqual(["X", "Y"]);
    const cyc = [lesson("A", "modeling", 1, 1, ["B"]), lesson("B", "modeling", 2, 1, ["A"])];
    expect(ids(L.studyOrder(cyc)).sort()).toEqual(["A", "B"]);
  });
  test("real curriculum: every lesson after its prereqs, phases ascending", () => {
    const order = L.studyOrder(curriculum.lessons);
    expect(order.length).toBe(curriculum.lessons.length);
    const at = new Map(order.map((l, i) => [l.id, i]));
    for (const l of order) for (const pre of l.prereqs) expect(at.get(pre)).toBeLessThan(at.get(l.id));
    const phases = order.map((l) => l.phase);
    expect(phases).toEqual([...phases].sort((a, b) => a - b));
    expect(order[0].id).toBe("O01");
    expect(order.at(-1).id).toBe("O02");
  });
  test("real curriculum: deterministic and independent of input order", () => {
    const first = ids(L.studyOrder(curriculum.lessons));
    expect(ids(L.studyOrder(curriculum.lessons))).toEqual(first);
    for (let seed = 1; seed < 6; seed++) {
      expect(ids(L.studyOrder(L.shuffle(curriculum.lessons, seeded(seed))))).toEqual(first);
    }
    expect(ids(curriculum.lessons)).not.toEqual([]); // input is not changed
  });
  test("nextLessonId and neighbours follow the study order", () => {
    const order = ids(L.studyOrder(curriculum.lessons));
    const p = L.emptyProgress();
    expect(L.nextLessonId(curriculum.lessons, p)).toBe(order[0]);
    for (const id of order.slice(0, 3)) {
      L.setRead(p, id, true, 0);
      L.recordQuizResult(p, id, 9, 10, [], 0);
    }
    expect(L.nextLessonId(curriculum.lessons, p)).toBe(order[3]);
    expect(L.neighbours(curriculum.lessons, order[1])).toMatchObject({ prev: { id: order[0] }, next: { id: order[2] } });
    expect(L.neighbours(curriculum.lessons, order[0]).prev).toBeNull();
    expect(L.neighbours(curriculum.lessons, order.at(-1)).next).toBeNull();
    expect(L.neighbours(curriculum.lessons, "nope")).toEqual({ prev: null, next: null });
  });
});
