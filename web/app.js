// The study app: hash routing, lesson rendering, quizzes, review deck, exams.
// Pure logic lives in logic.js; this file owns the DOM and the network.
import * as L from "./logic.js";

const CDN = "https://cdn.jsdelivr.net/npm/";
const BASE = new URL("../", import.meta.url); // repo root as served by app/server.py
const main = document.getElementById("main");
const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");

const state = {
  curriculum: null,
  lessons: new Map(),
  labs: new Map(),
  quizzes: new Map(), // lesson id -> Promise<quiz | null>
  progress: loadProgress(),
  view: "", // key of the rendered view, used to scroll within a lesson without re-rendering
};
let lib = { marked: null, katex: null, hljs: null };

// ---------------------------------------------------------------------------------------
// Small DOM helpers

function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props ?? {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "html") el.innerHTML = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...kids.flat(Infinity).filter((x) => x != null && x !== false));
  return el;
}

/** replaceChildren that, like h(), flattens arrays and skips null/false. */
function fill(el, ...kids) {
  el.replaceChildren(...kids.flat(Infinity).filter((x) => x != null && x !== false));
  return el;
}

const pct = (x) => `${Math.round(x * 100)}%`;
const lessonHref = (id, ref) => (ref ? `#/lesson/${id}/${L.slugify(ref)}` : `#/lesson/${id}`);
const fmtDate = (ms) => new Date(ms).toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" });

function fmtNum(n) {
  if (!Number.isFinite(n)) return String(n);
  const a = Math.abs(n);
  if (a !== 0 && (a >= 1e9 || a < 1e-3)) return n.toExponential(3).replace(/\.?0+e/, "e");
  return n.toLocaleString("en", { maximumSignificantDigits: 6 });
}

function go(hash) {
  if (location.hash === hash) route();
  else location.hash = hash;
}

// ---------------------------------------------------------------------------------------
// Progress storage

function loadProgress() {
  const raw = localStorage.getItem(L.STORAGE_KEY);
  try {
    return L.normalizeProgress(raw ? JSON.parse(raw) : null);
  } catch (err) {
    console.warn("Progress was unreadable; a copy is kept under", `${L.STORAGE_KEY}-corrupt`, err);
    localStorage.setItem(`${L.STORAGE_KEY}-corrupt`, raw);
    return L.emptyProgress();
  }
}

function saveProgress() {
  localStorage.setItem(L.STORAGE_KEY, JSON.stringify(state.progress));
  const pill = document.getElementById("due-count");
  const n = L.dueCards(state.progress).length;
  pill.hidden = n === 0;
  pill.textContent = String(n);
  pill.setAttribute("aria-label", `${n} due`);
}

// ---------------------------------------------------------------------------------------
// Data loading

async function fetchText(path) {
  const res = await fetch(new URL(path, BASE));
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res.text();
}

function getQuiz(id) {
  if (!state.quizzes.has(id)) {
    const lesson = state.lessons.get(id);
    const path = lesson?.quiz ?? `quizzes/${id}.json`;
    state.quizzes.set(
      id,
      fetchText(path)
        .then((t) => JSON.parse(t))
        .catch(() => null),
    );
  }
  return state.quizzes.get(id);
}

async function allQuizzes() {
  const ids = [...state.lessons.keys()];
  const quizzes = await Promise.all(ids.map(getQuiz));
  return new Map(ids.map((id, i) => [id, quizzes[i]]));
}

const qids = (quiz) => (quiz?.questions ?? []).map((q) => q.id);

async function loadLibs() {
  const [marked, katex, hljs] = await Promise.all([
    import(`${CDN}marked@15/lib/marked.esm.js`).then((m) => m.marked).catch(() => null),
    import(`${CDN}katex@0.16/dist/katex.mjs`).then((m) => m.default).catch(() => null),
    import(`${CDN}@highlightjs/cdn-assets@11/es/highlight.min.js`).then((m) => m.default).catch(() => null),
  ]);
  lib = { marked, katex, hljs };
  marked?.setOptions({ gfm: true });
}

let mermaidReady = null;
function loadMermaid() {
  mermaidReady ??= import(`${CDN}mermaid@11/dist/mermaid.esm.min.mjs`).then((m) => {
    m.default.initialize({
      startOnLoad: false,
      securityLevel: "strict",
      theme: darkQuery.matches ? "dark" : "neutral",
      fontFamily: "Atkinson Hyperlegible Next Variable, system-ui, sans-serif",
    });
    return m.default;
  });
  return mermaidReady;
}

// ---------------------------------------------------------------------------------------
// Markdown

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function renderMath(tex, display) {
  if (!lib.katex) return `<code>${escapeHtml(tex)}</code>`;
  return lib.katex.renderToString(tex, { displayMode: display, throwOnError: false, output: "htmlAndMathml" });
}

function mdToHtml(src, inline = false) {
  const { text, math } = L.protectMath(String(src ?? ""));
  if (!lib.marked) return `<pre class="raw">${escapeHtml(src)}</pre>`;
  const html = inline ? lib.marked.parseInline(text) : lib.marked.parse(text);
  return L.restoreMath(html, math, renderMath);
}

/** Drop scripts, frames and event handlers from model-written HTML. */
function sanitize(root) {
  root.querySelectorAll("script, iframe, object, embed, style, link, meta, form").forEach((n) => n.remove());
  for (const el of root.querySelectorAll("*")) {
    for (const attr of [...el.attributes]) {
      const v = attr.value.trim().toLowerCase();
      if (attr.name.startsWith("on") || ((attr.name === "href" || attr.name === "src") && v.startsWith("javascript:")))
        el.removeAttribute(attr.name);
    }
  }
  return root;
}

/** Highlight code, draw mermaid, fix links, give headings ids. */
function enhance(root, { lessonId = null, headings = null } = {}) {
  for (const code of root.querySelectorAll("pre > code")) {
    const lang = /language-(\S+)/.exec(code.className)?.[1];
    if (lang === "mermaid") {
      const div = h("div", { class: "mermaid", role: "img", "aria-label": "Diagram" }, code.textContent);
      code.parentElement.replaceWith(div);
    } else if (lib.hljs && lang && lib.hljs.getLanguage(lang)) {
      lib.hljs.highlightElement(code);
    }
  }
  const diagrams = [...root.querySelectorAll(".mermaid")];
  if (diagrams.length) {
    loadMermaid()
      .then((m) => m.run({ nodes: diagrams }))
      .catch((err) => {
        console.warn("Mermaid failed", err);
        diagrams.forEach((d) => d.classList.add("mermaid-failed"));
      });
  }
  for (const a of root.querySelectorAll("a[href]")) {
    const href = a.getAttribute("href");
    const lessonRoute = L.lessonRouteFromHref(href);
    if (lessonRoute) a.setAttribute("href", lessonRoute);
    else if (href.startsWith("#") && !href.startsWith("#/") && lessonId) a.setAttribute("href", `#/lesson/${lessonId}/${href.slice(1)}`);
    else if (/^https?:/i.test(href)) {
      a.target = "_blank";
      a.rel = "noopener noreferrer";
    }
  }
  for (const table of root.querySelectorAll("table")) {
    table.replaceWith(h("div", { class: "table-wrap", tabindex: "0", role: "region", "aria-label": "Table" }, table.cloneNode(true)));
  }
  if (headings) {
    const seen = new Map();
    const els = root.querySelectorAll("h1, h2, h3, h4, h5, h6");
    els.forEach((el, i) => {
      const base = L.slugify(headings[i]?.text ?? el.textContent) || "section";
      const n = seen.get(base) ?? 0;
      seen.set(base, n + 1);
      el.id = n ? `${base}-${n + 1}` : base;
    });
  }
  return root;
}

function md(src, { inline = false, safe = false, cls = "md" } = {}) {
  const el = h(inline ? "span" : "div", { class: cls });
  el.innerHTML = mdToHtml(src, inline);
  if (safe) sanitize(el);
  return enhance(el);
}

// ---------------------------------------------------------------------------------------
// Router

async function route() {
  const raw = location.hash.replace(/^#\/?/, "");
  const [path, query = ""] = raw.split("?");
  const parts = path.split("/").filter(Boolean).map(decodeURIComponent);
  const params = new URLSearchParams(query);
  for (const a of document.querySelectorAll("[data-nav]")) {
    const active = a.dataset.nav === (parts[0] ?? "home");
    if (active) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  const key = parts.slice(0, 2).join("/") + "?" + query;
  if (parts[0] === "lesson" && state.view === key) {
    scrollToSection(parts[2]);
    return;
  }
  state.view = key;
  window.scrollTo(0, 0);
  try {
    if (!parts.length) await viewHome();
    else if (parts[0] === "lesson") await viewLesson(parts[1], parts[2]);
    else if (parts[0] === "quiz") await viewQuiz(parts[1], params);
    else if (parts[0] === "review") await viewReview();
    else if (parts[0] === "exam") await viewExam();
    else show(h("section", { class: "page" }, h("h1", {}, "Page not found"), h("p", {}, h("a", { href: "#/" }, "Go to the map"))));
  } catch (err) {
    console.error(err);
    show(h("section", { class: "page" }, h("h1", {}, "Something went wrong"), h("p", {}, String(err.message ?? err))));
  }
}

function show(...nodes) {
  fill(main, ...nodes);
  const heading = main.querySelector("h1");
  if (heading) {
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
  }
}

function scrollToSection(slug) {
  if (!slug) return;
  const target = document.getElementById(slug);
  if (target) {
    target.scrollIntoView({ block: "start" });
    target.tabIndex = -1;
    target.focus({ preventScroll: true });
  }
}

// ---------------------------------------------------------------------------------------
// Home: the route map

function station(lesson, quiz) {
  const p = state.progress.lessons[lesson.id] ?? {};
  const ids = qids(quiz);
  const mastery = L.lessonMastery(state.progress, ids);
  const meta = [
    h("span", { class: p.read ? "ok" : "" }, p.read ? "Read" : "Not read"),
    h("span", {}, p.best != null ? `Best quiz ${p.best}%` : quiz ? "Quiz not taken" : "Quiz not ready"),
  ];
  return h(
    "li",
    { class: `station${p.read ? " is-read" : ""}` },
    h(
      "a",
      { class: "station-link", href: lessonHref(lesson.id) },
      h("span", { class: "stop", "aria-hidden": "true" }),
      h("span", { class: "station-id" }, lesson.id),
      h("span", { class: "station-title" }, lesson.title),
    ),
    h("div", { class: "station-meta" }, meta),
    h(
      "div",
      {
        class: "mastery",
        role: "img",
        "aria-label": `Mastery ${pct(mastery)}`,
        title: `Mastery ${pct(mastery)} of ${ids.length} questions. A question counts when you got it right and its review is not long overdue.`,
      },
      h("span", { style: `width:${pct(mastery)}` }),
    ),
    lesson.labs.length || lesson.prereqs.length
      ? h(
          "div",
          { class: "station-extra" },
          lesson.labs.map((id) => h("code", { class: "lab-path", title: state.labs.get(id)?.title }, state.labs.get(id)?.path ?? id)),
          lesson.prereqs.length
            ? h("span", { class: "prereqs" }, "After ", lesson.prereqs.map((id, i) => [i ? ", " : "", h("a", { href: lessonHref(id) }, id)]))
            : null,
        )
      : null,
  );
}

const phaseOf = (lesson) => (state.curriculum.phases ?? []).find((ph) => ph.id === lesson.phase);
const phaseName = (ph) => `Phase ${ph.id}: ${ph.title}`;

/** Stations of one track in study order, with a small phase heading where the phase changes. */
function phasedStations(lessons, quizzes) {
  let last = null;
  return lessons.flatMap((l) => {
    const ph = phaseOf(l);
    const head =
      ph && ph.id !== last ? h("li", { class: "phase-head" }, h("span", {}, phaseName(ph)), ph.weeks ? h("span", { class: "muted" }, ` · ${ph.weeks} weeks`) : null) : null;
    if (ph) last = ph.id;
    return [head, station(l, quizzes.get(l.id))];
  });
}

async function viewHome() {
  const c = state.curriculum;
  const quizzes = await allQuizzes();
  const p = state.progress;
  const nextId = L.nextLessonId(c.lessons, p);
  const next = nextId && state.lessons.get(nextId);
  const due = L.dueCards(p).length;
  const nd = L.nextDue(p);

  const ordered = L.studyOrder(c.lessons);
  const [start, ...finish] = ordered.filter((l) => l.stream === "core");
  const tracks = c.streams.filter((s) => s.id !== "core");

  show(
    h(
      "section",
      { class: "home" },
      h(
        "header",
        { class: "masthead" },
        h("h1", {}, c.title),
        h("p", { class: "lede" }, c.goal),
        h(
          "div",
          { class: "actions" },
          next
            ? h("a", { class: "btn primary", href: lessonHref(next.id) }, `Continue with ${next.id}: ${next.title}`)
            : h("a", { class: "btn primary", href: "#/exam" }, "Every lesson is read and quizzed. Take an exam"),
          h(
            "a",
            { class: "btn", href: "#/review" },
            due ? `Review ${due} due question${due === 1 ? "" : "s"}` : nd ? `No reviews due until ${fmtDate(nd)}` : "Review deck is empty",
          ),
          h("a", { class: "btn", href: "#/exam" }, "Build an exam"),
        ),
      ),
      h(
        "div",
        { class: "map", "aria-label": "Lessons in study order" },
        start
          ? h("ol", { class: "track track-start", "aria-label": "Start" }, station(start, quizzes.get(start.id)))
          : null,
        h(
          "div",
          { class: "tracks" },
          tracks.map((s) =>
            h(
              "section",
              { class: `stream stream-${s.id}`, "aria-labelledby": `stream-${s.id}` },
              h("h2", { id: `stream-${s.id}` }, s.title),
              h("p", { class: "stream-summary" }, s.summary),
              h(
                "ol",
                { class: "track" },
                phasedStations(
                  ordered.filter((l) => l.stream === s.id),
                  quizzes,
                ),
              ),
            ),
          ),
        ),
        finish.length
          ? h("ol", { class: "track track-finish", "aria-label": "Finish" }, phasedStations(finish, quizzes))
          : null,
      ),
      progressTools(),
    ),
  );
}

function progressTools() {
  const file = h("input", {
    type: "file",
    accept: "application/json,.json",
    class: "visually-hidden",
    id: "import-file",
    onchange: async (e) => {
      const f = e.target.files[0];
      if (!f) return;
      try {
        const data = L.normalizeProgress(JSON.parse(await f.text()));
        if (!confirm("Replace the progress in this browser with the imported file?")) return;
        state.progress = data;
        saveProgress();
        route();
      } catch (err) {
        alert(`Could not import this file: ${err.message}`);
      } finally {
        e.target.value = "";
      }
    },
  });
  return h(
    "footer",
    { class: "progress-tools" },
    h("p", {}, "Your progress is saved in this browser only. Export it to keep a copy or move it to another machine."),
    h(
      "div",
      { class: "actions" },
      h(
        "button",
        {
          class: "btn",
          type: "button",
          onclick: () => {
            const blob = new Blob([JSON.stringify(state.progress, null, 2)], { type: "application/json" });
            const a = h("a", { href: URL.createObjectURL(blob), download: `llm-guide-progress-${new Date().toISOString().slice(0, 10)}.json` });
            a.click();
            URL.revokeObjectURL(a.href);
          },
        },
        "Export progress",
      ),
      file,
      h("label", { class: "btn", for: "import-file", tabindex: "0", role: "button", onkeydown: (e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), file.click()) }, "Import progress"),
      h(
        "button",
        {
          class: "btn danger",
          type: "button",
          onclick: () => {
            if (!confirm("Delete all reading status, quiz scores and review cards in this browser? This cannot be undone.")) return;
            state.progress = L.emptyProgress();
            saveProgress();
            route();
          },
        },
        "Reset progress",
      ),
    ),
  );
}

// ---------------------------------------------------------------------------------------
// Lesson

function copyable(cmd) {
  const btn = h("button", { class: "copy", type: "button", "aria-label": `Copy: ${cmd}` }, "Copy");
  btn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(cmd);
      btn.textContent = "Copied";
    } catch {
      btn.textContent = "Select and copy";
    }
    setTimeout(() => (btn.textContent = "Copy"), 1600);
  });
  return h("div", { class: "cmd" }, h("code", {}, cmd), btn);
}

function readToggle(id) {
  const btn = h("button", { class: "btn", type: "button", "aria-pressed": "false" });
  const sync = () => {
    const read = !!state.progress.lessons[id]?.read;
    btn.textContent = read ? "Marked as read" : "Mark as read";
    btn.setAttribute("aria-pressed", String(read));
    btn.classList.toggle("is-on", read);
  };
  btn.addEventListener("click", () => {
    L.setRead(state.progress, id, !state.progress.lessons[id]?.read);
    saveProgress();
    document.querySelectorAll(`[data-read-toggle="${id}"]`).forEach((b) => b.dispatchEvent(new Event("sync")));
  });
  btn.dataset.readToggle = id;
  btn.addEventListener("sync", sync);
  sync();
  return btn;
}

async function viewLesson(id, section) {
  const lesson = state.lessons.get(id);
  if (!lesson) return show(h("section", { class: "page" }, h("h1", {}, `No lesson ${id}`), h("p", {}, h("a", { href: "#/" }, "Go to the map"))));
  const { prev, next } = L.neighbours(state.curriculum.lessons, id);
  const phase = phaseOf(lesson);
  const stream = state.curriculum.streams.find((s) => s.id === lesson.stream);
  const [src, quiz] = await Promise.all([fetchText(lesson.file).catch(() => null), getQuiz(id)]);

  const quizBtn = quiz
    ? h("a", { class: "btn primary", href: `#/quiz/${id}` }, `Take the quiz (${quiz.questions.length} questions)`)
    : h("span", { class: "muted" }, "The quiz for this lesson is not ready yet.");

  const labs = lesson.labs.map((lid) => state.labs.get(lid)).filter(Boolean);
  const labPanel = labs.length
    ? h(
        "aside",
        { class: "lab-panel", "aria-label": "Labs" },
        labs.map((lab) => [
          h("p", {}, h("strong", {}, `${lab.id}: ${lab.title}`), " in ", h("code", {}, lab.path)),
          L.labCommands(lab.path).map((cmd, k) => h("div", {}, h("span", { class: "cmd-label" }, k ? "Test your attempt" : "Test the reference solution"), copyable(cmd))),
        ]),
      )
    : null;

  let article;
  let headings = [];
  if (src == null) {
    article = h("article", { class: "prose" }, h("h1", {}, `${lesson.id} · ${lesson.title}`), h("p", { class: "notice" }, "This lesson is not written yet. Its scope:"), h("ul", {}, lesson.scope.map((s) => h("li", {}, s))));
  } else {
    headings = L.headingsFromMarkdown(src);
    article = h("article", { class: "prose" });
    article.innerHTML = mdToHtml(src);
    enhance(article, { lessonId: id, headings });
  }

  const tocItems = headings.filter((x) => x.depth === 2 || x.depth === 3);
  const ids = [...article.querySelectorAll("h2, h3")].map((el) => el.id);
  const toc = h(
    "nav",
    { class: "toc", "aria-label": "On this page" },
    h(
      "details",
      { open: window.matchMedia("(min-width: 1100px)").matches },
      h("summary", {}, "On this page"),
      h(
        "ol",
        {},
        tocItems.map((x, k) => h("li", { class: `toc-${x.depth}` }, h("a", { href: `#/lesson/${id}/${ids[k]}`, "data-target": ids[k] }, md(x.text, { inline: true, cls: "" })))),
      ),
    ),
  );

  const navLink = (l, rel) => (l ? h("a", { class: `pager-${rel}`, href: lessonHref(l.id), rel }, h("span", { class: "muted" }, rel === "prev" ? "Previous" : "Next"), h("span", {}, `${l.id}: ${l.title}`)) : h("span"));

  show(
    h(
      "div",
      { class: "lesson-layout" },
      toc,
      h(
        "div",
        { class: "lesson-main" },
        h(
          "div",
          { class: "lesson-bar" },
          h("a", { href: "#/" }, "Map"),
          h("span", { class: "muted" }, ` / ${stream?.title ?? lesson.stream}, lesson ${lesson.order}${phase ? `. ${phaseName(phase)}` : ""}`),
          lesson.prereqs.length ? h("span", { class: "muted" }, ". Builds on ", lesson.prereqs.map((p, k) => [k ? ", " : "", h("a", { href: lessonHref(p) }, p)])) : null,
        ),
        article,
        labPanel,
        h("div", { class: "lesson-actions" }, readToggle(id), quizBtn),
        h("nav", { class: "pager", "aria-label": "Lessons" }, navLink(prev, "prev"), navLink(next, "next")),
      ),
    ),
  );
  // Insert the quick actions under the title so they are reachable without scrolling.
  const title = article.querySelector("h1");
  const anchor = title?.nextElementSibling?.tagName === "BLOCKQUOTE" ? title.nextElementSibling : title;
  anchor?.after(h("div", { class: "lesson-actions top" }, readToggle(id), quiz ? h("a", { class: "btn", href: `#/quiz/${id}` }, "Take the quiz") : null));
  trackToc(toc, article);
  if (section) requestAnimationFrame(() => scrollToSection(section));
}

function trackToc(toc, article) {
  const links = new Map([...toc.querySelectorAll("a[data-target]")].map((a) => [a.dataset.target, a]));
  if (!links.size || !("IntersectionObserver" in window)) return;
  const obs = new IntersectionObserver(
    (entries) => {
      if (!document.body.contains(article)) return obs.disconnect();
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        links.forEach((a) => a.removeAttribute("aria-current"));
        links.get(e.target.id)?.setAttribute("aria-current", "true");
      }
    },
    { rootMargin: "0px 0px -75% 0px" },
  );
  article.querySelectorAll("h2[id], h3[id]").forEach((el) => obs.observe(el));
}

// ---------------------------------------------------------------------------------------
// Quiz engine (used by lesson quizzes, review and exams)

async function api(path, body) {
  let res;
  try {
    res = await fetch(new URL(path, BASE), { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch {
    throw Object.assign(new Error("The local server is not reachable. Start it with: uv run python app/server.py"), { offline: true });
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw Object.assign(new Error(data.error || `HTTP ${res.status}`), { status: res.status });
  return data;
}

/** Build the answer input for a question. Returns {el, read(), describe(), lock()}. */
function answerInput(q) {
  const name = `answer-${q.id}`;
  if (q.type === "mcq" || q.type === "multi") {
    const multi = q.type === "multi";
    const order = L.shuffle(q.options.map((_, i) => i));
    const inputs = order.map((i) => h("input", { type: multi ? "checkbox" : "radio", name, value: String(i), id: `${name}-${i}` }));
    const el = h(
      "fieldset",
      { class: "options" },
      h("legend", {}, multi ? "Choose all that apply" : "Choose one answer"),
      order.map((i, k) => h("label", { class: "option", for: `${name}-${i}`, "data-index": String(i) }, inputs[k], md(q.options[i].text, { inline: true, cls: "option-text" }))),
    );
    const chosen = () => inputs.filter((x) => x.checked).map((x) => Number(x.value));
    return {
      el,
      read: () => (chosen().length ? chosen() : null),
      describe: (v) => (v ?? []).map((i) => q.options[i].text).join("; "),
      lock: () => inputs.forEach((x) => (x.disabled = true)),
      empty: multi ? "Pick at least one option." : "Pick an option.",
    };
  }
  if (q.type === "numeric") {
    const input = h("input", { type: "text", inputmode: "decimal", autocomplete: "off", id: name, "aria-describedby": `${name}-hint` });
    const el = h(
      "div",
      { class: "numeric" },
      h("label", { for: name }, "Your answer"),
      h("div", { class: "numeric-row" }, input, q.unit ? h("span", { class: "unit" }, q.unit) : null),
      h("p", { class: "hint", id: `${name}-hint` }, "Plain numbers, 1.5e9 or 70B all work."),
    );
    return {
      el,
      read: () => {
        const v = L.parseNumber(input.value);
        return Number.isFinite(v) ? v : null;
      },
      describe: (v) => `${fmtNum(v)}${q.unit ? ` ${q.unit}` : ""}`,
      lock: () => (input.disabled = true),
      empty: "Enter a number, for example 0.125 or 1.5e9.",
    };
  }
  if (q.type === "order") {
    let order = L.shuffledOrder(q.items.length);
    const list = h("ol", { class: "order-list", "aria-label": "Items to put in order" });
    const live = h("p", { class: "visually-hidden", "aria-live": "polite" });
    let locked = false;
    const draw = (focusPos, focusDir) => {
      fill(list, 
        ...order.map((item, pos) => {
          const text = md(q.items[item], { inline: true, cls: "order-text" });
          const label = q.items[item].slice(0, 60);
          const up = h("button", { type: "button", class: "move", "aria-label": `Move up: ${label}`, disabled: locked || pos === 0, onclick: () => move(pos, -1) }, "Up");
          const down = h("button", { type: "button", class: "move", "aria-label": `Move down: ${label}`, disabled: locked || pos === order.length - 1, onclick: () => move(pos, 1) }, "Down");
          return h("li", { class: "order-item", "data-index": String(item) }, text, h("span", { class: "move-group" }, up, down));
        }),
      );
      if (focusPos != null) {
        const btns = list.children[focusPos]?.querySelectorAll("button.move");
        const b = btns?.[focusDir < 0 ? 0 : 1];
        (b && !b.disabled ? b : btns?.[focusDir < 0 ? 1 : 0])?.focus();
      }
    };
    const move = (pos, delta) => {
      const next = L.moveItem(order, pos, delta);
      if (next === order) return;
      order = next;
      live.textContent = `Moved to position ${pos + delta + 1} of ${order.length}.`;
      draw(pos + delta, delta);
    };
    draw();
    return {
      el: h("div", { class: "order" }, h("p", { class: "hint" }, "Put the items in the right order with the Up and Down buttons."), list, live),
      read: () => [...order],
      describe: (v) => v.map((i, k) => `${k + 1}. ${q.items[i]}`).join("\n"),
      lock: () => {
        locked = true;
        draw();
      },
      list,
    };
  }
  const area = h("textarea", { id: name, rows: "8", "aria-describedby": `${name}-hint` });
  return {
    el: h(
      "div",
      { class: "free" },
      h("label", { for: name }, "Your answer"),
      area,
      h("p", { class: "hint", id: `${name}-hint` }, "Claude grades this against a rubric and explains what to fix. It takes 5 to 20 seconds. Ctrl+Enter submits."),
    ),
    read: () => (area.value.trim() ? area.value.trim() : null),
    describe: (v) => v,
    lock: () => (area.readOnly = true),
    empty: "Write an answer first, or choose I don't know.",
    area,
  };
}

function rereadLink(lesson, q) {
  if (!q.ref) return null;
  return h("p", { class: "reread" }, h("a", { href: lessonHref(lesson, q.ref) }, "Re-read: ", md(q.ref, { inline: true, cls: "" })));
}

function explanation(lesson, q) {
  return h("section", { class: "explain" }, h("h3", {}, "Explanation"), md(q.explanation), rereadLink(lesson, q));
}

function optionBlock(q, i, note) {
  const o = q.options[i];
  return h("div", { class: `opt-why ${o.correct ? "is-correct" : "is-wrong"}` }, h("p", { class: "opt-text" }, note ? h("span", { class: "tag" }, note) : null, md(o.text, { inline: true, cls: "" })), md(o.why ?? ""));
}

function choiceFeedback(q, chosen, idk) {
  const r = L.checkChoice(q, chosen ?? []);
  const parts = [];
  if (!idk && r.wrongPicked.length) {
    parts.push(h("h3", {}, r.wrongPicked.length > 1 ? "Why your choices are wrong" : "Why your choice is wrong"), r.wrongPicked.map((i) => optionBlock(q, i)));
  }
  const many = r.correctIdx.length > 1;
  parts.push(
    h("h3", {}, r.correct ? (many ? "Why these are right" : "Why this is right") : many ? "The correct answers" : "The correct answer"),
    r.correctIdx.map((i) => optionBlock(q, i, !idk && !r.correct && r.missed.includes(i) && q.type === "multi" ? "You missed this one" : null)),
  );
  return { correct: r.correct, nodes: parts };
}

function numericFeedback(q, value, idk) {
  const r = idk ? { correct: false, error: null } : L.checkNumeric(q, value);
  const unit = q.unit ? ` ${q.unit}` : "";
  const nodes = [
    h(
      "p",
      { class: "numbers" },
      idk ? null : [h("span", {}, "You answered ", h("strong", {}, `${fmtNum(value)}${unit}`)), " "],
      h("span", {}, "Correct: ", h("strong", {}, `${fmtNum(q.answer)}${unit}`), ` (within ${Math.round((q.tolerance ?? 0.01) * 1000) / 10}%)`),
    ),
  ];
  if (r.error) nodes.push(h("div", { class: "diagnosis" }, h("h3", {}, "Looks like a common slip"), md(r.error.why)));
  return { correct: r.correct, nodes };
}

function orderFeedback(q, order, idk) {
  const r = idk ? { correct: false, misplaced: [] } : L.checkOrder(q, order);
  const nodes = [];
  if (!idk && !r.correct) {
    nodes.push(
      h("h3", {}, "Your order"),
      h(
        "ol",
        { class: "order-result" },
        order.map((item, pos) => h("li", { class: r.misplaced.includes(pos) ? "misplaced" : "placed" }, md(q.items[item], { inline: true, cls: "" }), r.misplaced.includes(pos) ? h("span", { class: "tag" }, `belongs at ${item + 1}`) : null)),
      ),
    );
  }
  nodes.push(h("h3", {}, "The correct order"), h("ol", { class: "order-result" }, q.items.map((t) => h("li", { class: "placed" }, md(t, { inline: true, cls: "" })))));
  return { correct: r.correct, nodes };
}

function banner(kind, text) {
  return h("p", { class: `banner ${kind}`, tabindex: "-1" }, text);
}

function rubricList(items) {
  return h(
    "ul",
    { class: "rubric" },
    items.map((r) => h("li", { class: r.met ? "met" : "unmet" }, h("span", { class: "mark", "aria-label": r.met ? "Met" : "Not met" }, r.met ? "✓" : "✗"), h("div", {}, h("p", { class: "point" }, r.point), r.comment ? md(r.comment, { safe: true }) : null))),
  );
}

function gradeView(lesson, q, g) {
  const verdict = { correct: "Correct", partial: "Partly right", incorrect: "Not yet right" }[g.verdict] ?? g.verdict;
  return [
    banner(L.freeIsCorrect(g.score) ? "good" : g.verdict === "partial" ? "mid" : "bad", `${verdict}: ${g.score} of 100`),
    h("h3", {}, "Rubric"),
    rubricList(g.rubric ?? []),
    h("h3", {}, "What you got right"),
    md(g.what_you_got_right, { safe: true }),
    h("h3", {}, "What is wrong or missing"),
    md(g.what_is_wrong_or_missing, { safe: true }),
    h("h3", {}, "A corrected answer, built on yours"),
    h("div", { class: "corrected" }, md(g.corrected_answer, { safe: true })),
    h("h3", {}, "Next step"),
    md(g.next_step, { safe: true }),
  ];
}

function tutorChat(lesson, q, userAnswer) {
  const history = [];
  const log = h("div", { class: "chat-log", "aria-live": "polite" });
  const input = h("textarea", { rows: "3", id: `ask-${q.id}`, placeholder: "For example: why is my option wrong if the formula looks the same?" });
  const send = h("button", { class: "btn", type: "submit" }, "Send");
  const form = h(
    "form",
    {
      class: "chat-form",
      onsubmit: async (e) => {
        e.preventDefault();
        const message = input.value.trim();
        if (!message) return;
        input.value = "";
        log.append(h("div", { class: "msg user" }, h("p", {}, message)));
        const waiting = h("div", { class: "msg tutor waiting" }, h("span", { class: "spinner", "aria-hidden": "true" }), " The tutor is thinking…");
        log.append(waiting);
        send.disabled = true;
        try {
          const { reply } = await api("api/ask", { lesson, question_id: q.id, user_answer: userAnswer, message, history });
          history.push({ role: "user", content: message }, { role: "assistant", content: reply });
          waiting.replaceWith(h("div", { class: "msg tutor" }, md(reply, { safe: true })));
        } catch (err) {
          waiting.replaceWith(h("div", { class: "msg error" }, h("p", {}, `The tutor is not available: ${err.message}`)));
        } finally {
          send.disabled = false;
          input.focus();
        }
      },
    },
    h("label", { for: `ask-${q.id}` }, "Your question"),
    input,
    send,
  );
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) form.requestSubmit();
  });
  return h("details", { class: "tutor" }, h("summary", {}, "Ask the tutor"), h("p", { class: "hint" }, "Still unsure? Ask a follow-up. The tutor sees this question, its explanation, your answer and the lesson section."), log, form);
}

function selfGrade(q, reason, onDone) {
  const boxes = q.rubric.map((point, k) => h("label", { class: "self-point" }, h("input", { type: "checkbox", value: String(k) }), h("span", {}, point)));
  const save = h(
    "button",
    {
      class: "btn primary",
      type: "button",
      onclick: () => {
        const ticked = boxes.filter((b) => b.querySelector("input").checked).length;
        const score = Math.round((100 * ticked) / q.rubric.length);
        boxes.forEach((b) => (b.querySelector("input").disabled = true));
        save.disabled = true;
        onDone(L.freeIsCorrect(score), score);
      },
    },
    "Save my self-grade",
  );
  return [
    h("p", { class: "notice" }, `Automatic grading is not available: ${reason} Grade yourself instead.`),
    h("h3", {}, "Reference answer"),
    md(q.reference_answer),
    h("h3", {}, "Tick each rubric point your answer covers"),
    h("fieldset", { class: "self-grade" }, h("legend", { class: "visually-hidden" }, "Rubric"), boxes),
    save,
  ];
}

/**
 * Run a sequence of questions. items: [{lesson, q}].
 * opts: {title, subtitle, mode: "quiz" | "review" | "exam", onDone(results) -> nodes}
 */
function runSession(items, opts) {
  const results = [];
  let idx = 0;
  const root = h("section", { class: "quiz" });
  const ticks = h("ol", { class: "ticks", "aria-hidden": "true" }, items.map(() => h("li")));

  const finish = () => {
    const correct = results.filter((r) => r.correct).length;
    const missed = results.filter((r) => !r.correct);
    fill(root, 
      h("h1", {}, opts.title),
      h("p", { class: "score-big" }, h("strong", {}, `${correct} of ${results.length}`), ` correct (${results.length ? Math.round((100 * correct) / results.length) : 0}%)`),
      ticks,
      opts.onDone?.(results) ?? null,
      missed.length
        ? h(
            "section",
            { class: "missed" },
            h("h2", {}, "Questions to revisit"),
            h("p", { class: "hint" }, "Each one is in your review deck. It comes back tomorrow, then at growing gaps when you get it right."),
            h(
              "ol",
              {},
              missed.map((r) => h("li", {}, md(r.q.prompt, { cls: "missed-prompt" }), rereadLink(r.lesson, r.q))),
            ),
          )
        : h("p", {}, "No misses. Well done."),
    );
    root.querySelector("h1").focus();
  };

  const render = () => {
    const { lesson, q } = items[idx];
    const input = answerInput(q);
    const feedback = h("div", { class: "feedback", "aria-live": "polite" });
    const check = h("button", { class: "btn primary", type: "submit" }, "Check answer");
    const idk = h("button", { class: "btn quiet", type: "button" }, "I don't know");
    const error = h("p", { class: "form-error", role: "alert" });
    const lessonInfo = state.lessons.get(lesson);

    const done = (correct, nodes, answerText) => {
      results.push({ lesson, q, correct });
      L.recordAnswer(state.progress, q.id, correct, Date.now(), q.difficulty);
      saveProgress();
      ticks.children[idx].className = correct ? "good" : "bad";
      const last = idx === items.length - 1;
      const nextBtn = h(
        "button",
        {
          class: "btn primary",
          type: "button",
          onclick: () => {
            idx += 1;
            if (last) finish();
            else render();
          },
        },
        last ? "See results" : "Next question",
      );
      fill(feedback, ...nodes, tutorChat(lesson, q, answerText), h("div", { class: "next-row" }, nextBtn));
      const b = feedback.querySelector(".banner");
      (b ?? nextBtn).focus();
    };

    const submit = async (isIdk) => {
      const value = isIdk ? null : input.read();
      if (!isIdk && value == null) {
        error.textContent = input.empty ?? "";
        return;
      }
      error.textContent = "";
      input.lock();
      check.disabled = idk.disabled = true;
      const answerText = isIdk ? "I don't know" : input.describe(value);

      if (q.type === "free") {
        if (isIdk) {
          return done(false, [banner("bad", "Here is how to answer it"), h("h3", {}, "Reference answer"), md(q.reference_answer), h("h3", {}, "What a full answer covers"), h("ul", {}, q.rubric.map((r) => h("li", {}, r))), explanation(lesson, q)], answerText);
        }
        const started = Date.now();
        const timer = h("span", {}, "0 s");
        const tick = setInterval(() => (timer.textContent = `${Math.round((Date.now() - started) / 1000)} s`), 1000);
        fill(feedback, h("p", { class: "grading", role: "status" }, h("span", { class: "spinner", "aria-hidden": "true" }), " Claude is grading your answer. This usually takes 5 to 20 seconds. ", timer));
        try {
          const g = await api("api/grade", { lesson, question_id: q.id, answer: value });
          done(L.freeIsCorrect(g.score), [...gradeView(lesson, q, g), explanation(lesson, q)], answerText);
        } catch (err) {
          const reason = err.offline ? "the local server is not reachable." : `${err.message}`.replace(/\.?$/, ".");
          fill(feedback, ...selfGrade(q, reason, (correct, score) => done(correct, [banner(correct ? "good" : "bad", `You gave yourself ${score} of 100`), explanation(lesson, q)], answerText)));
          feedback.querySelector(".notice")?.setAttribute("tabindex", "-1");
          feedback.querySelector(".notice")?.focus();
        } finally {
          clearInterval(tick);
        }
        return;
      }

      const r =
        q.type === "numeric" ? numericFeedback(q, value, isIdk) : q.type === "order" ? orderFeedback(q, value, isIdk) : choiceFeedback(q, value, isIdk);
      if (q.type === "mcq" || q.type === "multi") {
        for (const label of input.el.querySelectorAll(".option")) {
          const i = Number(label.dataset.index);
          if (q.options[i].correct) label.classList.add("is-correct");
          else if ((value ?? []).includes(i)) label.classList.add("is-wrong");
        }
      }
      if (q.type === "order" && !isIdk) {
        const mis = L.checkOrder(q, value).misplaced;
        [...input.list.children].forEach((li, pos) => li.classList.add(mis.includes(pos) ? "misplaced" : "placed"));
      }
      const head = isIdk ? banner("bad", "Here is how it works") : r.correct ? banner("good", "Correct") : banner("bad", "Not quite");
      done(r.correct, [head, ...r.nodes, explanation(lesson, q)], answerText);
    };

    const form = h(
      "form",
      {
        class: "question",
        novalidate: true,
        onsubmit: (e) => {
          e.preventDefault();
          submit(false);
        },
      },
      h(
        "div",
        { class: "q-meta" },
        h("span", {}, `Question ${idx + 1} of ${items.length}`),
        h("span", { class: `difficulty d${q.difficulty}`, title: "Difficulty" }, ["", "Easy", "Medium", "Hard"][q.difficulty] ?? ""),
        opts.mode !== "quiz" && lessonInfo ? h("a", { href: lessonHref(lesson) }, `${lesson}: ${lessonInfo.title}`) : null,
      ),
      md(q.prompt, { cls: "prompt md" }),
      input.el,
      error,
      h("div", { class: "q-actions" }, check, idk),
    );
    idk.addEventListener("click", () => submit(true));
    input.area?.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) form.requestSubmit();
    });
    fill(root, h("h1", { class: "quiz-title" }, opts.title), opts.subtitle ? h("p", { class: "muted" }, opts.subtitle) : null, ticks, form, feedback);
    const prompt = form.querySelector(".prompt");
    prompt.tabIndex = -1;
    if (idx > 0) prompt.focus();
  };

  render();
  return root;
}

async function viewQuiz(id, params) {
  const lesson = state.lessons.get(id);
  const quiz = await getQuiz(id);
  if (!lesson || !quiz?.questions?.length) {
    return show(h("section", { class: "page" }, h("h1", {}, `Quiz ${id}`), h("p", {}, "This quiz is not ready yet."), lesson ? h("a", { class: "btn", href: lessonHref(id) }, "Back to lesson") : null));
  }
  const missedOnly = params.get("missed") === "1";
  const lastMissed = new Set(state.progress.lessons[id]?.lastMissed ?? []);
  const questions = missedOnly ? quiz.questions.filter((q) => lastMissed.has(q.id)) : quiz.questions;
  if (!questions.length) {
    return show(h("section", { class: "page" }, h("h1", {}, "Nothing to retry"), h("p", {}, "You missed no questions in your last attempt."), h("a", { class: "btn", href: `#/quiz/${id}` }, "Take the full quiz")));
  }
  show(
    runSession(
      questions.map((q) => ({ lesson: id, q })),
      {
        title: `${id}: ${lesson.title}`,
        subtitle: missedOnly ? `Retrying the ${questions.length} questions you missed last time` : null,
        mode: "quiz",
        onDone: (results) => {
          const correct = results.filter((r) => r.correct).length;
          const missed = results.filter((r) => !r.correct).map((r) => r.q.id);
          if (missedOnly) state.progress.lessons[id] = { ...state.progress.lessons[id], lastMissed: missed };
          else L.recordQuizResult(state.progress, id, correct, results.length, missed);
          saveProgress();
          return h(
            "div",
            { class: "actions" },
            missed.length ? h("button", { class: "btn primary", type: "button", onclick: () => go(`#/quiz/${id}?missed=1`) }, "Retry missed only") : null,
            h("a", { class: "btn", href: lessonHref(id) }, "Back to lesson"),
            h("a", { class: "btn", href: "#/" }, "Back to the map"),
          );
        },
      },
    ),
  );
}

async function viewReview() {
  const due = L.dueCards(state.progress);
  if (!due.length) {
    const counts = L.boxCounts(state.progress);
    const nd = L.nextDue(state.progress);
    return show(
      h(
        "section",
        { class: "page" },
        h("h1", {}, "Review"),
        h("p", { class: "lede" }, nd ? `Nothing is due. Your next review is on ${fmtDate(nd)}.` : "Your review deck is empty. Every question you answer lands here."),
        reviewHelp(),
        boxTable(counts),
        h("a", { class: "btn", href: "#/" }, "Back to the map"),
      ),
    );
  }
  const quizzes = await Promise.all([...new Set(due.map((d) => d.lesson))].map(async (l) => [l, await getQuiz(l)]));
  const byId = new Map(quizzes.flatMap(([l, quiz]) => (quiz?.questions ?? []).map((q) => [q.id, { lesson: l, q }])));
  const items = due.map((d) => byId.get(d.qid)).filter(Boolean);
  if (!items.length) return show(h("section", { class: "page" }, h("h1", {}, "Review"), h("p", {}, "The questions in your deck are no longer in the quizzes.")));
  show(
    runSession(items, {
      title: "Review",
      subtitle: `${items.length} question${items.length === 1 ? "" : "s"} due. A right answer moves a card up one box; a miss sends it back to box 1. Mastery fades for cards you leave overdue too long.`,
      mode: "review",
      onDone: () => [boxTable(L.boxCounts(state.progress)), h("div", { class: "actions" }, h("a", { class: "btn", href: "#/" }, "Back to the map"))],
    }),
  );
}

function reviewHelp() {
  return h(
    "p",
    { class: "hint" },
    "A miss goes to box 1 and comes back tomorrow. A first right answer starts in box 2 (hard question), 3 (medium) or 4 (easy). " +
      "Each right review moves a card up one box, and the gaps grow: 1, 2, 4, 8 and 16 days. " +
      "A question counts toward a lesson's mastery while it is above box 1 and its review is not overdue by more than its gap.",
  );
}

function boxTable(counts) {
  return h(
    "div",
    { class: "boxes", role: "list", "aria-label": "Review deck" },
    counts.map((n, i) => h("div", { class: "box", role: "listitem" }, h("strong", {}, String(n)), h("span", {}, `Box ${i + 1}`), h("span", { class: "muted" }, `every ${L.INTERVALS_DAYS[i]} day${i ? "s" : ""}`))),
  );
}

async function viewExam() {
  const quizzes = await allQuizzes();
  const c = state.curriculum;
  const count = h("input", { type: "number", id: "exam-n", min: "1", max: "200", value: "20" });
  const error = h("p", { class: "form-error", role: "alert" });
  const ordered = L.studyOrder(c.lessons);
  const groups = c.streams.map((s) => {
    const lessons = ordered.filter((l) => l.stream === s.id);
    const boxes = lessons.map((l) => {
      const n = quizzes.get(l.id)?.questions?.length ?? 0;
      return h("label", { class: "pick" }, h("input", { type: "checkbox", value: l.id, disabled: !n }), h("span", {}, `${l.id}: ${l.title}`), h("span", { class: "muted" }, n ? `${n}` : "not ready"));
    });
    const all = h(
      "button",
      {
        type: "button",
        class: "btn quiet small",
        onclick: () => {
          const inputs = boxes.map((b) => b.querySelector("input")).filter((x) => !x.disabled);
          const on = !inputs.every((x) => x.checked);
          inputs.forEach((x) => (x.checked = on));
        },
      },
      `Toggle all of ${s.title}`,
    );
    return h("fieldset", { class: "exam-group" }, h("legend", {}, s.title), all, h("div", { class: "picks" }, boxes));
  });
  const form = h(
    "form",
    {
      class: "exam-form",
      onsubmit: (e) => {
        e.preventDefault();
        const picked = [...form.querySelectorAll(".picks input:checked")].map((x) => x.value);
        const n = Number(count.value);
        if (!picked.length) return (error.textContent = "Pick at least one lesson.");
        if (!(n >= 1)) return (error.textContent = "Ask for at least one question.");
        const pool = picked.flatMap((l) => quizzes.get(l).questions.map((q) => ({ lesson: l, q })));
        const items = L.sampleQuestions(pool, n);
        state.view = "exam-running";
        show(
          runSession(items, {
            title: "Exam",
            subtitle: `${items.length} random questions from ${picked.length} lesson${picked.length === 1 ? "" : "s"}`,
            mode: "exam",
            onDone: (results) => {
              const by = L.summarizeByLesson(results.map((r) => ({ lesson: r.lesson, correct: r.correct })));
              return [
                h(
                  "table",
                  { class: "by-lesson" },
                  h("caption", {}, "Score by lesson"),
                  h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Lesson"), h("th", { scope: "col" }, "Correct"), h("th", { scope: "col" }, "Share"))),
                  h(
                    "tbody",
                    {},
                    Object.entries(by).map(([l, s]) => h("tr", {}, h("th", { scope: "row" }, h("a", { href: lessonHref(l) }, `${l}: ${state.lessons.get(l)?.title ?? ""}`)), h("td", {}, `${s.correct} of ${s.total}`), h("td", {}, pct(s.correct / s.total)))),
                  ),
                ),
                h("div", { class: "actions" }, h("button", { class: "btn primary", type: "button", onclick: () => go("#/exam") }, "Build another exam"), h("a", { class: "btn", href: "#/" }, "Back to the map")),
              ];
            },
          }),
        );
      },
    },
    groups,
    h("div", { class: "exam-n" }, h("label", { for: "exam-n" }, "Number of questions"), count),
    error,
    h("button", { class: "btn primary", type: "submit" }, "Start the exam"),
  );
  show(h("section", { class: "page" }, h("h1", {}, "Build an exam"), h("p", { class: "lede" }, "Pick lessons or whole streams. Questions are drawn at random and taught the same way as in quizzes."), form));
}

// ---------------------------------------------------------------------------------------
// Start

async function init() {
  try {
    const [curriculum] = await Promise.all([fetchText("curriculum.json").then(JSON.parse), loadLibs()]);
    state.curriculum = curriculum;
    for (const l of curriculum.lessons) state.lessons.set(l.id, l);
    for (const lab of curriculum.labs ?? []) state.labs.set(lab.id, lab);
  } catch (err) {
    main.replaceChildren(
      h(
        "section",
        { class: "page" },
        h("h1", {}, "The guide could not load"),
        h("p", {}, "Start the local server from the repository root and open the address it prints:"),
        h("pre", {}, h("code", {}, "uv run python app/server.py")),
        h("p", { class: "muted" }, String(err.message ?? err)),
      ),
    );
    return;
  }
  if (!lib.marked) console.warn("marked did not load; lessons show as plain text.");
  saveProgress();
  window.addEventListener("hashchange", route);
  route();
}

init();
