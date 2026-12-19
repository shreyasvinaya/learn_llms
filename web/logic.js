// Pure logic for the study app: no DOM, no network. Tested with `bun test web/logic.test.js`.

export const STORAGE_KEY = "llm-guide-progress-v1";
export const PROGRESS_VERSION = 1;
export const INTERVALS_DAYS = [1, 2, 4, 8, 16]; // Leitner boxes 1..5
export const DAY_MS = 86_400_000;
export const PASS_SCORE = 70; // free answers at or above this count as correct

// ---------------------------------------------------------------------------------------
// Markdown helpers

/** Heading text -> anchor id. Shared by lesson headings and quiz `ref` links. */
export function slugify(text) {
  return String(text)
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^\p{L}\p{N}\s-]/gu, "")
    .trim()
    .replace(/[\s-]+/g, "-");
}

const FENCE_OPEN = /( {0,3})(`{3,}|~{3,})[^\n]*/y;

/** Index just past the fenced block that opens at `i`, or -1 if `i` does not open one. */
function fenceEnd(src, i) {
  FENCE_OPEN.lastIndex = i;
  const m = FENCE_OPEN.exec(src);
  if (!m) return -1;
  const marker = m[2];
  if (marker[0] === "`" && m[0].slice(m[1].length + marker.length).includes("`")) return -1;
  const close = new RegExp(`^ {0,3}${marker[0] === "`" ? "`" : "~"}{${marker.length},}[ \\t]*$`, "gm");
  close.lastIndex = i + m[0].length;
  const c = close.exec(src);
  return c ? c.index + c[0].length : src.length;
}

/** Headings outside code fences, in document order: [{depth, text}]. */
export function headingsFromMarkdown(src) {
  const out = [];
  let i = 0;
  while (i < src.length) {
    const end = fenceEnd(src, i);
    if (end >= 0) {
      i = end;
      continue;
    }
    let nl = src.indexOf("\n", i);
    if (nl < 0) nl = src.length;
    const m = /^(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$/.exec(src.slice(i, nl));
    if (m) out.push({ depth: m[1].length, text: m[2] });
    i = nl + 1;
  }
  return out;
}

/**
 * Replace $...$ and $$...$$ with placeholders so marked cannot mangle them.
 * Code fences and inline code are left alone. Returns {text, math: [{tex, display}]}.
 */
export function protectMath(src) {
  const math = [];
  let out = "";
  let i = 0;
  const n = src.length;
  const hold = (tex, display) => {
    math.push({ tex, display });
    return `KATEXPH${math.length - 1}END`;
  };
  while (i < n) {
    if (i === 0 || src[i - 1] === "\n") {
      const end = fenceEnd(src, i);
      if (end >= 0) {
        out += src.slice(i, end);
        i = end;
        continue;
      }
    }
    const ch = src[i];
    if (ch === "\\") {
      out += src.slice(i, i + 2);
      i += 2;
      continue;
    }
    if (ch === "`") {
      let k = i;
      while (src[k] === "`") k++;
      const run = src.slice(i, k);
      const re = new RegExp(`(?<!\`)${run}(?!\`)`, "g");
      re.lastIndex = k;
      const m = re.exec(src);
      const stop = m ? m.index + run.length : k;
      out += src.slice(i, stop);
      i = stop;
      continue;
    }
    if (ch === "$" && src[i + 1] === "$") {
      const close = src.indexOf("$$", i + 2);
      if (close > i + 2) {
        out += hold(src.slice(i + 2, close).trim(), true);
        i = close + 2;
        continue;
      }
    } else if (ch === "$" && src[i + 1] && !/\s/.test(src[i + 1])) {
      let j = i + 1;
      let found = -1;
      while (j < n) {
        if (src[j] === "\\") {
          j += 2;
          continue;
        }
        if (src[j] === "\n" && src[j + 1] === "\n") break;
        if (src[j] === "$") {
          if (!/\s/.test(src[j - 1]) && !/\d/.test(src[j + 1] ?? "")) found = j;
          break;
        }
        j++;
      }
      if (found > 0) {
        out += hold(src.slice(i + 1, found), false);
        i = found + 1;
        continue;
      }
    }
    out += ch;
    i++;
  }
  return { text: out, math };
}

/** Put rendered math back. `render(tex, display)` returns HTML. */
export function restoreMath(html, math, render) {
  return html.replace(/KATEXPH(\d+)END/g, (_, k) => {
    const m = math[Number(k)];
    return m ? render(m.tex, m.display) : _;
  });
}

/** Turn a lesson Markdown link like `../modeling/M06-attention.md#x` into an app route. */
export function lessonRouteFromHref(href) {
  const m = /(?:^|\/)([A-Z]\d{2})-[^/#]*\.md(?:#(.*))?$/.exec(href);
  if (!m) return null;
  return m[2] ? `#/lesson/${m[1]}/${m[2]}` : `#/lesson/${m[1]}`;
}

export function labCommands(labPath) {
  const dir = labPath.replace(/\/+$/, "").split("/").pop();
  return [
    `uv run pytest tests/labs/test_${dir}.py`,
    `LAB_TARGET=exercise uv run pytest tests/labs/test_${dir}.py`,
  ];
}

// ---------------------------------------------------------------------------------------
// Randomness

export function shuffle(arr, rng = Math.random) {
  const a = [...arr];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

/** Shuffled indices 0..n-1 that are not already in order (when n > 1). */
export function shuffledOrder(n, rng = Math.random) {
  const idx = [...Array(n).keys()];
  if (n < 2) return idx;
  for (let tries = 0; tries < 20; tries++) {
    const s = shuffle(idx, rng);
    if (s.some((v, i) => v !== i)) return s;
  }
  return [...idx.slice(1), idx[0]];
}

export function sampleQuestions(pool, n, rng = Math.random) {
  return shuffle(pool, rng).slice(0, Math.max(0, n));
}

// ---------------------------------------------------------------------------------------
// Checking answers

/** mcq and multi. `chosen` holds original option indices. */
export function checkChoice(q, chosen) {
  const correctIdx = q.options.flatMap((o, i) => (o.correct ? [i] : []));
  const set = new Set(chosen);
  const ok = set.size === correctIdx.length && correctIdx.every((i) => set.has(i));
  return {
    correct: ok,
    correctIdx,
    wrongPicked: [...set].filter((i) => !q.options[i]?.correct),
    missed: correctIdx.filter((i) => !set.has(i)),
  };
}

/** Parse "1,234", "1.5e9", "70B", "3 k" etc. Returns NaN when it is not a number. */
export function parseNumber(input) {
  const s = String(input ?? "").trim().replace(/[,_\s]/g, "");
  const m = /^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)([kKMBGT]?)$/i.exec(s);
  if (!m) return NaN;
  const mult = { "": 1, k: 1e3, K: 1e3, M: 1e6, B: 1e9, G: 1e9, T: 1e12 }[m[2]];
  return mult === undefined ? NaN : Number(m[1]) * mult;
}

export function relClose(value, target, tol) {
  if (target === 0) return Math.abs(value) <= tol;
  return Math.abs(value - target) <= tol * Math.abs(target);
}

export function checkNumeric(q, value) {
  const tol = q.tolerance ?? 0.01;
  if (Number.isFinite(value) && relClose(value, q.answer, tol)) return { correct: true, error: null };
  const error = Number.isFinite(value)
    ? (q.common_errors ?? []).find((e) => relClose(value, e.value, tol)) ?? null
    : null;
  return { correct: false, error };
}

/** `order` holds original item indices in the learner's order. */
export function checkOrder(q, order) {
  const misplaced = order.flatMap((v, pos) => (v !== pos ? [pos] : []));
  return { correct: misplaced.length === 0 && order.length === q.items.length, misplaced };
}

/** Swap item at `pos` with its neighbour (`delta` = -1 up, +1 down). Returns a new array. */
export function moveItem(order, pos, delta) {
  const to = pos + delta;
  if (to < 0 || to >= order.length) return order;
  const a = [...order];
  [a[pos], a[to]] = [a[to], a[pos]];
  return a;
}

export function freeIsCorrect(score) {
  return score >= PASS_SCORE;
}

// ---------------------------------------------------------------------------------------
// Progress and Leitner deck

/** First box for a question answered right the first time, by difficulty (1 easy .. 3 hard). */
export const FIRST_BOX = { 1: 4, 2: 3, 3: 2 };
const LEGACY_BOX = 2; // unknown difficulty: treat as hard, the shortest gap after a right answer

const intervalMs = (box) => INTERVALS_DAYS[box - 1] * DAY_MS;

export function emptyProgress() {
  return { version: PROGRESS_VERSION, lessons: {}, questions: {}, deck: {} };
}

/**
 * Validate data from localStorage or an imported file. Throws on bad input.
 * Old saved progress (before correct answers made cards) still loads: a question that was
 * answered right and never missed has no card, so it gets a box-2 card dated from its last
 * answer. Then mastery and review treat it like any other card.
 */
export function normalizeProgress(raw, now = Date.now()) {
  if (raw == null) return emptyProgress();
  if (typeof raw !== "object" || Array.isArray(raw)) throw new Error("Progress must be a JSON object.");
  if (raw.version !== PROGRESS_VERSION) throw new Error(`Unsupported progress version: ${raw.version}`);
  const obj = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : {});
  const deck = {};
  for (const [qid, card] of Object.entries(obj(raw.deck))) {
    const box = Number(card?.box);
    const due = Number(card?.due);
    if (box >= 1 && box <= INTERVALS_DAYS.length && Number.isFinite(due)) deck[qid] = { box: Math.round(box), due };
  }
  const questions = obj(raw.questions);
  for (const [qid, q] of Object.entries(questions)) {
    if (deck[qid] || !q?.everCorrect) continue;
    const last = Number.isFinite(q.last) ? q.last : now;
    deck[qid] = { box: LEGACY_BOX, due: last + intervalMs(LEGACY_BOX) };
  }
  return { version: PROGRESS_VERSION, lessons: obj(raw.lessons), questions, deck };
}

export function lessonOf(qid) {
  const m = /^(.+)-q\d+$/.exec(qid);
  return m ? m[1] : null;
}

/**
 * Record one answer. Every answered question gets a card.
 * - A miss puts the card in box 1 (due tomorrow).
 * - A right answer to a question with no card makes one: an easy question (difficulty 1) starts
 *   in box 4, medium (2) in box 3, hard (3) in box 2; it is due after that box's interval.
 *   Unknown difficulty counts as hard.
 * - A right answer to a due card moves it up one box. Right answers before the card is due
 *   change nothing.
 * Mutates and returns `p`.
 */
export function recordAnswer(p, qid, correct, now = Date.now(), difficulty = null) {
  const q = (p.questions[qid] ??= { attempts: 0, correct: 0, everCorrect: false });
  q.attempts += 1;
  q.last = now;
  q.lastCorrect = correct;
  if (correct) {
    q.correct += 1;
    q.everCorrect = true;
  }
  const card = p.deck[qid];
  if (!correct) {
    p.deck[qid] = { box: 1, due: now + intervalMs(1) };
  } else if (!card) {
    const box = FIRST_BOX[difficulty] ?? LEGACY_BOX;
    p.deck[qid] = { box, due: now + intervalMs(box) };
  } else if (card.due <= now) {
    const box = Math.min(card.box + 1, INTERVALS_DAYS.length);
    p.deck[qid] = { box, due: now + intervalMs(box) };
  }
  return p;
}

export function dueCards(p, now = Date.now()) {
  return Object.entries(p.deck)
    .filter(([, c]) => c.due <= now)
    .sort((a, b) => a[1].due - b[1].due)
    .map(([qid, c]) => ({ qid, lesson: lessonOf(qid), ...c }));
}

export function nextDue(p) {
  const dues = Object.values(p.deck).map((c) => c.due);
  return dues.length ? Math.min(...dues) : null;
}

export function boxCounts(p) {
  const counts = INTERVALS_DAYS.map(() => 0);
  for (const c of Object.values(p.deck)) counts[c.box - 1] += 1;
  return counts;
}

/** True when a card is overdue by more than its own interval: its knowledge has faded. */
export function isFaded(card, now = Date.now()) {
  return now > card.due + intervalMs(card.box);
}

/**
 * Share of a lesson's questions that are mastered now. A question counts only when it was
 * answered right, its card is not in box 1, and its review is not overdue by more than the
 * card's own interval (now <= due + interval). So mastery fades when reviews are skipped,
 * and comes back with a right answer in review.
 */
export function lessonMastery(p, qids, now = Date.now()) {
  if (!qids.length) return 0;
  const ok = qids.filter((id) => {
    const card = p.deck[id];
    return p.questions[id]?.everCorrect && card && card.box !== 1 && !isFaded(card, now);
  });
  return ok.length / qids.length;
}

export function recordQuizResult(p, lesson, correct, total, missed, now = Date.now()) {
  const l = (p.lessons[lesson] ??= {});
  const pct = total ? Math.round((100 * correct) / total) : 0;
  l.last = pct;
  l.best = Math.max(l.best ?? 0, pct);
  l.lastMissed = missed;
  l.quizzedAt = now;
  return p;
}

export function setRead(p, lesson, read, now = Date.now()) {
  const l = (p.lessons[lesson] ??= {});
  l.read = read;
  if (read) l.readAt = now;
  return p;
}

const STREAM_RANK = { core: 0, modeling: 1, data: 2 };

/**
 * Lessons in study order. A lesson always comes after all its prereqs. Among the lessons whose
 * prereqs are done, pick the smallest key (phase, depth, stream, order, position in the input):
 * - phase: from curriculum.json (missing = 0);
 * - depth: the longest prereq chain inside the same phase, so the modeling and data streams
 *   take turns within a phase instead of one stream running first;
 * - stream: core, then modeling, then data.
 * Prereqs that are not in `lessons` are ignored. A cycle cannot stop the walk: what is left
 * is added in key order. Pure and deterministic; returns a new array.
 */
export function studyOrder(lessons) {
  const byId = new Map(lessons.map((l) => [l.id, l]));
  const pos = new Map(lessons.map((l, i) => [l.id, i]));
  const phase = (l) => (Number.isFinite(l.phase) ? l.phase : 0);
  const pre = (l) => (l.prereqs ?? []).filter((id) => byId.has(id) && id !== l.id);
  const depth = new Map();
  const depthOf = (l, seen = new Set()) => {
    if (depth.has(l.id)) return depth.get(l.id);
    if (seen.has(l.id)) return 0; // cycle
    seen.add(l.id);
    const same = pre(l).map((id) => byId.get(id)).filter((x) => phase(x) === phase(l));
    const d = same.length ? 1 + Math.max(...same.map((x) => depthOf(x, seen))) : 0;
    depth.set(l.id, d);
    return d;
  };
  const key = (l) => [phase(l), depthOf(l), STREAM_RANK[l.stream] ?? 3, l.order ?? 0, pos.get(l.id)];
  const cmp = (a, b) => {
    const ka = key(a);
    const kb = key(b);
    for (let i = 0; i < ka.length; i++) if (ka[i] !== kb[i]) return ka[i] < kb[i] ? -1 : 1;
    return 0;
  };
  const out = [];
  const done = new Set();
  let left = [...lessons].sort(cmp);
  while (left.length) {
    const k = left.findIndex((l) => pre(l).every((id) => done.has(id)));
    const l = left[k < 0 ? 0 : k];
    out.push(l);
    done.add(l.id);
    left = left.filter((x) => x !== l);
  }
  return out;
}

/** First lesson in study order that is not both read and quizzed. */
export function nextLessonId(lessons, p) {
  const l = studyOrder(lessons).find((x) => !(p.lessons[x.id]?.read && p.lessons[x.id]?.best != null));
  return l ? l.id : null;
}

/** The lessons just before and after `id` in study order: {prev, next} (null at the ends). */
export function neighbours(lessons, id) {
  const order = studyOrder(lessons);
  const i = order.findIndex((l) => l.id === id);
  if (i < 0) return { prev: null, next: null };
  return { prev: order[i - 1] ?? null, next: order[i + 1] ?? null };
}

/** Group exam answers by lesson: {lesson: {correct, total}}. */
export function summarizeByLesson(results) {
  const out = {};
  for (const r of results) {
    const s = (out[r.lesson] ??= { correct: 0, total: 0 });
    s.total += 1;
    if (r.correct) s.correct += 1;
  }
  return out;
}
