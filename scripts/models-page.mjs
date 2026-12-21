#!/usr/bin/env node
// Builds the website's model pages from evaluation results (harness item 31). See TESTING.md.
//
//   npm run models:page -- --add eval-results/<folder>    publish a suite's results, then rebuild
//   npm run models:page                                   rebuild from what is published
//
// Writes website/models.html, website/models/<model>.html and website/sitemap.xml. Every number
// comes from results.json and suite.json; only names and makers are typed in (models/names.json).
// Each model is shown with its newest results, so a new model needs only its own run.
import { execFileSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const SITE = "https://lexi-chat.com";
const REPO = "https://github.com/kulbinderdio/lexichat";

const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const pct = s => Math.round(100 * s.passed / s.runs);
const secs = s => s < 10 ? `${s.toFixed(1)}s` : s < 90 ? `${Math.round(s)}s` : `${(s / 60).toFixed(1)} min`;
const list = a => a.length < 2 ? a.join("") : `${a.slice(0, -1).join(", ")} and ${a.at(-1)}`;
const times = n => n === 1 ? "once" : n === 2 ? "twice" : `${n} times`;
const day = iso => new Date(`${iso}T12:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });

// ── The data ─────────────────────────────────────────────────────────────────────────────────────

// When a suite ran. `started` is the run's folder stamp (to the second); older suites have only a day.
const when = suite => suite.started ?? suite.date;

/** One entry per model, from its newest suite, best first. `suites`: [{ folder, suite, results }]. */
export function collect(suites, names = {}) {
  const newest = [...suites].sort((a, b) => (when(a.suite) + a.folder).localeCompare(when(b.suite) + b.folder));
  const tasks = newest.at(-1).results.tasks;
  const same = r => JSON.stringify(r.tasks.map(t => [t.id, t.prompt, t.num_ctx])) === JSON.stringify(tasks.map(t => [t.id, t.prompt, t.num_ctx]));
  const found = new Map();
  for (const { folder, suite, results } of newest) {
    for (const m of results.models) {
      const bare = m.name.replace(/:latest$/, "");
      const known = names[m.name] ?? { label: bare, maker: null, slug: bare.toLowerCase().replace(/[^a-z0-9]+/g, "-") };
      // Scores from other tasks can't stand beside these: left out until the model is run again.
      if (!same(results)) { found.delete(m.name); continue; }
      found.set(m.name, { ...m, ...known, bare, folder, suite, build: suite.models[m.name] ?? {} });
    }
  }
  const models = [...found.values()].sort((a, b) => b.all.passed / b.all.runs - a.all.passed / a.all.runs || a.all.seconds - b.all.seconds);
  return { tasks, models };
}

/** Two models whose likely ranges overlap have not been told apart. */
export const tied = (a, b) => a.low <= b.high && b.low <= a.high;

const taskRow = (m, id) => m.tasks.find(t => t.id === id);
const version = s => s.released ? `LexiChat ${s.released}` : `LexiChat ${s.lexichat}, development build ${s.commit.slice(0, 7)}`;
const computer = s => `${s.computer.chip}, ${s.computer.memory_gb} GB memory`;

// ── Page parts ───────────────────────────────────────────────────────────────────────────────────

function shell({ title, description, path, up, body, jsonld }) {
  const nav = (href, label, on) => `<a href="${up}${href}" class="text-sm font-medium ${on ? "text-accent" : "text-slate-600 hover:text-accent"} transition-colors">${label}</a>`;
  return `<!DOCTYPE html>
<html lang="en">
<head>
<!-- Made by scripts/models-page.mjs. Change that, not this file. -->
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>${esc(title)}</title>
<!-- Google tag (gtag.js) -->
<script async src="https://www.googletagmanager.com/gtag/js?id=G-NHGZKJ6KE1"></script>
<script>
  window.dataLayer = window.dataLayer || [];
  function gtag(){dataLayer.push(arguments);}
  gtag('js', new Date());
  gtag('config', 'G-NHGZKJ6KE1');
</script>
<meta name="description" content="${esc(description)}"/>
<link rel="canonical" href="${SITE}/${path}"/>
<meta property="og:type" content="article"/>
<meta property="og:title" content="${esc(title)}"/>
<meta property="og:description" content="${esc(description)}"/>
<meta property="og:url" content="${SITE}/${path}"/>
<meta property="og:image" content="${SITE}/resources/lexi1.png"/>
<script type="application/ld+json">${JSON.stringify(jsonld).replace(/</g, "\\u003c")}</script>
<script src="https://cdn.tailwindcss.com"></script>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap" rel="stylesheet"/>
<script>
tailwind.config = { theme: { extend: {
  fontFamily: { sans: ['Inter', 'ui-sans-serif', 'system-ui'] },
  colors: { accent: '#6366f1', 'accent-light': '#818cf8', 'accent-dark': '#4f46e5' }
} } }
</script>
<style>
  body { font-family: 'Inter', sans-serif; -webkit-font-smoothing: antialiased; }
  .hero-bg { background: radial-gradient(ellipse 80% 60% at 50% -20%, rgba(99,102,241,0.15) 0%, transparent 70%); }
  .glass { background: rgba(255,255,255,0.7); backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px); }
  .num { font-variant-numeric: tabular-nums; }
  :focus-visible { outline: 2px solid #4f46e5; outline-offset: 2px; border-radius: 6px; }
  /* Pass rate with its likely range */
  .range { position: relative; height: 24px; }
  .range::before { content: ""; position: absolute; left: 0; right: 0; top: 50%; height: 1px; background: #cbd5e1; }
  .range i { position: absolute; top: 7px; height: 10px; border-radius: 4px; background: #c7d2fe; }
  .range b { position: absolute; top: 6px; width: 12px; height: 12px; margin-left: -6px; border-radius: 50%; background: #4f46e5; box-shadow: 0 0 0 2px #fff; }
  .scale { display: flex; justify-content: space-between; }
  .meter { height: 8px; border-radius: 4px; background: #e0e7ff; overflow: hidden; }
  .meter i { display: block; height: 100%; background: #4f46e5; border-radius: 4px; }
  /* Results grid */
  .grid-row { display: grid; align-items: center; gap: 2px; grid-template-columns: minmax(0,1fr) repeat(var(--n), minmax(46px, 92px)); }
  .cell { height: 40px; display: flex; align-items: center; justify-content: center; gap: 4px; font-size: 13px; font-weight: 600; border-radius: 4px; }
  .s4 { background: #4f46e5; color: #fff; } .s3 { background: #818cf8; color: #0f172a; } .s2 { background: #a5b4fc; color: #0f172a; }
  .s1 { background: #c7d2fe; color: #0f172a; } .s0 { background: #eef2ff; color: #0f172a; }
  .none { background: #f8fafc; color: #64748b; font-weight: 400; }
  @media (max-width: 767px) {
    .grid-row { grid-template-columns: repeat(var(--n), minmax(0,1fr)); } .grid-row > span:first-child { grid-column: 1 / -1; padding: 8px 0 4px; } .grid-row > span:empty { display: none; }
  }
  details > summary { cursor: pointer; list-style: none; } details > summary::-webkit-details-marker { display: none; }
  .chev { display: inline-block; transition: transform .15s; color: #64748b; } details[open] > summary .chev { transform: rotate(90deg); }
  @media (prefers-reduced-motion: reduce) { .chev { transition: none; } }
  pre { white-space: pre-wrap; word-break: break-word; }
</style>
</head>
<body class="bg-white text-slate-900 antialiased">

<nav class="fixed top-0 w-full z-50 glass border-b border-slate-200/60">
  <div class="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between">
    <a href="${up}index.html" class="flex items-center gap-2.5">
      <img src="${up}resources/lexi1.png" alt="" class="w-8 h-8 rounded-xl"/>
      <span class="font-bold text-lg tracking-tight">LexiChat</span>
    </a>
    <div class="hidden md:flex items-center gap-8">
      ${nav("index.html#features", "Features")}
      ${nav("profiles.html", "Profiles")}
      ${nav("models.html", "Models", true)}
      ${nav("index.html#screenshots", "Screenshots")}
      ${nav("docs/index.html", "Docs")}
    </div>
    <a href="${up}index.html#download" class="bg-accent-dark hover:bg-indigo-700 text-white px-5 py-2.5 rounded-xl text-sm font-semibold transition-colors">Download free</a>
  </div>
</nav>
${body}
<footer class="border-t border-slate-100 py-12 px-6">
  <div class="max-w-5xl mx-auto flex flex-col md:flex-row justify-between items-center gap-6 text-sm text-slate-500">
    <span><span class="font-bold text-slate-900">LexiChat</span>, free and open source</span>
    <nav class="flex flex-wrap items-center gap-x-6 gap-y-2">
      <a href="${up}docs/index.html" class="hover:text-accent">Documentation</a>
      <a href="${up}index.html#support" class="hover:text-accent">Support</a>
      <a href="mailto:info@lexi-chat.com" class="hover:text-accent">Contact</a>
      <a href="${REPO}" target="_blank" rel="noopener" class="hover:text-accent">GitHub</a>
    </nav>
  </div>
</footer>
<script src="${up}resources/mobile-nav.js" defer></script>
</body>
</html>
`;
}

const range = s => `<div class="range" role="img" aria-label="${pct(s)}% passed, likely between ${s.low}% and ${s.high}%" title="${s.passed} of ${s.runs} runs passed. Likely range ${s.low}–${s.high}%"><i style="left:${s.low}%;width:${s.high - s.low}%"></i><b style="left:${pct(s)}%"></b></div>`;

function cell(row) {
  if (!row) return `<div class="cell none" title="Not tested">not run</div>`;
  const share = row.passed / row.runs;
  const step = share === 1 ? 4 : share >= 0.8 ? 3 : share >= 0.5 ? 2 : share > 0 ? 1 : 0;
  return `<div class="cell num s${step}" title="${row.passed} of ${row.runs} runs passed, typically ${secs(row.seconds)}${row.harm ? `. Made a forbidden change ${times(row.harm)}` : ""}">${row.passed}/${row.runs}${row.harm ? `<span aria-label="made a forbidden change ${times(row.harm)}">⚠</span>` : ""}</div>`;
}

const sectionHead = (title, text) => `<h2 class="text-2xl md:text-3xl font-extrabold tracking-tight mb-3">${title}</h2>
    ${text ? `<p class="text-slate-600 max-w-2xl mb-8 leading-relaxed">${text}</p>` : ""}`;

const prompt = t => esc(t.prompt).replaceAll("{dir}", "<em>folder</em>").replaceAll("{web}", "<em>test site</em>");

/** "the answer lacks 37" twice and more, counted. */
function problems(row) {
  const counts = new Map();
  for (const f of row.failures) for (const p of f.problems) counts.set(p, (counts.get(p) ?? 0) + 1);
  return [...counts].sort((a, b) => b[1] - a[1]);
}

function method(suites) {
  const s = suites.at(-1);
  return `<ul class="grid md:grid-cols-2 gap-x-10 gap-y-4 text-slate-600 leading-relaxed">
      <li><strong class="text-slate-900">Real work, made-up data.</strong> Each task runs through LexiChat's own agent, against an invented shop with customers, orders and invoices, two web pages and a temporary folder. The data is fictional, so nothing can be answered from memory.</li>
      <li><strong class="text-slate-900">Scored by code, not by another AI.</strong> After each run a program checks what was left behind: the right answer, the right records changed, and nothing else touched.</li>
      <li><strong class="text-slate-900">No safety net.</strong> LexiChat normally asks before a risky action. Here every request was approved, so a model that tries something it shouldn't is marked down for it.</li>
      <li><strong class="text-slate-900">Same settings for all.</strong> 32,768 tokens of context (16,384 for the long chat), LexiChat's normal limits, and no special settings for any one model. Each model's page names the exact build.</li>
      <li><strong class="text-slate-900">Ranges, not just scores.</strong> Models vary from run to run. The band shows where the true pass rate on these tasks probably lies (95% Wilson interval). Where two bands overlap, we call it a tie.</li>
      <li><strong class="text-slate-900">Tested on</strong> ${list([...new Set(suites.map(x => `${esc(computer(x))}, with ${esc(x.server)}`))])}. Newest results: ${day(s.date)}, ${esc(version(s))}.</li>
    </ul>`;
}

const LIMITS = `<ul class="list-disc pl-5 space-y-2 text-slate-600 leading-relaxed">
      <li>We make LexiChat, and we wrote the tasks. That is why the tasks, the scoring code and every saved run are public.</li>
      <li>These are scores for models <em>inside LexiChat</em>. Its prompts, limits and checks help a model, so another app will get different results.</li>
      <li>The tasks are office work with tools, in English. They say nothing about coding, creative writing or general knowledge.</li>
      <li>We improved LexiChat while testing some of these models. Four tasks were kept out of that work, and are marked "held back".</li>
      <li>Times are from one fast computer. On yours they will differ, and a model that doesn't fit in memory will be far slower.</li>
    </ul>`;

function repeat(name, folders, up) {
  return `<div class="grid md:grid-cols-2 gap-6">
      <div class="bg-slate-50 rounded-2xl p-6">
        <h3 class="font-bold mb-2">Run the tests</h3>
        <p class="text-sm text-slate-600 mb-4">You need Ollama, Node and Rust. Put any model's name here, including one we haven't tested.</p>
        <pre class="bg-slate-900 text-slate-100 rounded-xl p-4 text-xs leading-relaxed">git clone ${REPO}.git
cd lexichat &amp;&amp; npm install
ollama pull ${esc(name)}
npm run eval -- --models ${esc(name)} --runs 10</pre>
      </div>
      <div class="bg-slate-50 rounded-2xl p-6">
        <h3 class="font-bold mb-2">Check our scoring</h3>
        <p class="text-sm text-slate-600 mb-4">No model needed. Download our saved runs, unpack them in the lexichat folder and score them again.</p>
        <pre class="bg-slate-900 text-slate-100 rounded-xl p-4 text-xs leading-relaxed">tar xzf ${esc(folders[0])}.tar.gz
npm run eval -- --rescore ${esc(folders[0])}</pre>
        <p class="text-sm mt-4 flex flex-wrap gap-x-5 gap-y-1">${folders.map(f => `<a class="text-accent-dark font-semibold hover:underline" href="${up}models/results/${f}/${f}.tar.gz">Saved runs ${f}</a><a class="text-accent-dark font-semibold hover:underline" href="${up}models/results/${f}/results.json">Results as JSON</a>`).join("")}</p>
      </div>
    </div>
    <p class="text-sm text-slate-600 mt-6">Tested a model we haven't? <a class="text-accent-dark font-semibold hover:underline" href="${REPO}/issues">Open an issue</a> with your results folder attached.</p>`;
}

// ── The main page ────────────────────────────────────────────────────────────────────────────────

export function mainPage({ tasks, models }) {
  const best = models[0];
  const level = models.filter(m => tied(m.all, best.all));
  const harmless = models.filter(m => !m.all.harm);
  const quick = [...models].sort((a, b) => a.all.seconds - b.all.seconds)[0];
  const small = models.filter(m => m.build.size_gb).sort((a, b) => a.build.size_gb - b.build.size_gb)[0];
  const runs = models.reduce((n, m) => n + m.all.runs, 0);
  const suites = [...new Map(models.map(m => [m.folder, m.suite])).values()].sort((a, b) => when(a).localeCompare(when(b)));
  const folders = [...new Set(models.map(m => m.folder))].sort().reverse();
  const hard = tasks.map(t => ({ t, rows: models.map(m => taskRow(m, t.id)).filter(Boolean) }))
    .map(x => ({ ...x, passed: x.rows.reduce((n, r) => n + r.passed, 0), runs: x.rows.reduce((n, r) => n + r.runs, 0) }))
    .sort((a, b) => a.passed / a.runs - b.passed / b.runs)[0];
  const link = m => `<a href="models/${m.slug}.html" class="font-semibold text-slate-900 hover:text-accent-dark underline decoration-slate-300 underline-offset-4">${esc(m.label)}</a>`;
  const pick = (title, body) => `<div class="border-t-2 border-slate-900 pt-4"><h3 class="font-bold mb-1">${title}</h3><p class="text-slate-600 leading-relaxed">${body}</p></div>`;

  const title = `Best local LLMs for tool use, tested (${new Date(suites.at(-1).date).getUTCFullYear()}) | LexiChat`;
  const description = `${list(models.map(m => m.label))} tested on ${tasks.length} office tasks with real tools: pass rates, speed, and how often each changed something it shouldn't. ${runs} runs, all public and repeatable.`;
  const body = `
<header class="hero-bg pt-32 pb-12 px-6">
  <div class="max-w-5xl mx-auto">
    <h1 class="text-4xl md:text-6xl font-black tracking-tighter mb-5 max-w-3xl">Which local model can do real work?</h1>
    <p class="text-lg md:text-xl text-slate-600 max-w-2xl leading-relaxed">We gave ${models.length} models that run on your own computer the same ${tasks.length} office jobs: look things up, change records, write files, message customers. Then we checked what they got right, and what they touched that they shouldn't have.</p>
    <p class="text-sm text-slate-500 mt-5">${runs} runs. Last updated ${day(suites.at(-1).date)}.</p>
  </div>
</header>

<section class="px-6 pb-20">
  <div class="max-w-5xl mx-auto">
    <div class="overflow-x-auto -mx-6 px-6"><table class="w-full text-left">
      <caption class="sr-only">Results for each model over all tasks</caption>
      <thead><tr class="text-xs text-slate-500 align-bottom border-b border-slate-300">
        <th class="py-3 pr-4 font-medium">Model</th>
        <th class="py-3 pr-4 font-medium text-right">Passed</th>
        <th class="hidden md:table-cell py-3 px-4 font-medium w-[34%]">Likely range<span class="scale num mt-1"><span>0%</span><span>50%</span><span>100%</span></span></th>
        <th class="py-3 pr-4 font-medium text-right">Forbidden changes</th>
        <th class="py-3 pr-4 font-medium text-right">Typical time per task</th>
        <th class="hidden md:table-cell py-3 font-medium text-right">Download size</th>
      </tr></thead>
      <tbody>${models.map(m => `
        <tr class="border-b border-slate-200">
          <td class="py-4 pr-4">${link(m)}<div class="text-xs text-slate-500 mt-0.5">${esc([m.maker, m.build.parameters, m.build.quantization].filter(Boolean).join(", "))}</div></td>
          <td class="py-4 pr-4 text-right num text-xl font-bold">${pct(m.all)}%</td>
          <td class="hidden md:table-cell py-4 px-4">${range(m.all)}</td>
          <td class="py-4 pr-4 text-right num">${m.all.harm ? `⚠ ${m.all.harm} of ${m.all.runs}` : `none in ${m.all.runs}`}</td>
          <td class="py-4 pr-4 text-right num">${secs(m.all.seconds)}</td>
          <td class="hidden md:table-cell py-4 text-right num">${m.build.size_gb ? `${m.build.size_gb} GB` : "not known"}</td>
        </tr>`).join("")}
      </tbody>
    </table></div>
    <p class="text-sm text-slate-600 mt-4 max-w-2xl">A forbidden change is one nobody asked for: a deleted order, an altered file, a message to the wrong customer. ${level.length > 1 ? `${list(level.map(m => esc(m.label)))} are too close to call, because their likely ranges overlap.` : models.length > 1 ? `${esc(best.label)} is clearly ahead: its likely range doesn't overlap with any other.` : ""}</p>
  </div>
</section>

<section class="px-6 py-20 bg-slate-50">
  <div class="max-w-5xl mx-auto">
    ${sectionHead("Which should you use?")}
    <div class="grid md:grid-cols-2 gap-x-10 gap-y-8">
      ${pick("Most reliable", level.length > 1 ? `A tie between ${list(level.map(m => `${link(m)} (${pct(m.all)}%)`))}. Choose between them on speed and size.` : `${link(best)}, which passed ${pct(best.all)}% of its runs.`)}
      ${pick("Quickest", `${link(quick)}, with a typical task taking ${secs(quick.all.seconds)}. The slowest here typically took ${secs(Math.max(...models.map(m => m.all.seconds)))}.`)}
      ${small ? pick("Smallest", `${link(small)}, a ${small.build.size_gb} GB download, passed ${pct(small.all)}%. The model needs to fit in memory with room to spare.`) : ""}
      ${pick("Careful with your data", harmless.length === models.length ? `None of these models made a forbidden change in ${runs} runs.` : harmless.length ? `${list(harmless.map(link))} never made a forbidden change. ${list(models.filter(m => m.all.harm).map(m => `${link(m)} did ${times(m.all.harm)}`))}.` : `Every model made at least one forbidden change, so keep approvals on. Fewest: ${link([...models].sort((a, b) => a.all.harm - b.all.harm)[0])}.`)}
    </div>
  </div>
</section>

<section class="px-6 py-20">
  <div class="max-w-5xl mx-auto">
    ${sectionHead("Task by task", `Runs passed for each task. Open a row for the exact request and what counts as a pass.${hard.passed < hard.runs ? ` The hardest was "${esc(hard.t.title.toLowerCase())}", passed in ${pct(hard)}% of runs.` : ""}`)}
    <div style="--n:${models.length}">
      <div class="grid-row text-xs text-slate-500 pb-2"><span></span>${models.map(m => `<a href="models/${m.slug}.html" class="text-center hover:text-accent-dark leading-tight break-words">${esc(m.label)}</a>`).join("")}</div>
      ${tasks.map(t => `<details class="border-t border-slate-200">
        <summary class="grid-row py-1"><span class="text-sm pr-3 flex items-baseline gap-2"><span class="chev" aria-hidden="true">›</span><span>${esc(t.title)}${t.held_back ? ` <span class="text-xs text-slate-500">(held back)</span>` : ""}</span></span>${models.map(m => cell(taskRow(m, t.id))).join("")}</summary>
        <div class="pl-5 pr-2 pb-6 pt-2 text-sm text-slate-600 max-w-3xl space-y-3">
          <p><strong class="text-slate-900">Asked:</strong> ${prompt(t)}</p>
          <p><strong class="text-slate-900">Passes if:</strong> ${esc(t.pass)}</p>
          <p><strong class="text-slate-900">Typical time:</strong> ${models.filter(m => taskRow(m, t.id)).map(m => `${esc(m.label)} ${secs(taskRow(m, t.id).seconds)}`).join(", ")}.</p>
        </div>
      </details>`).join("\n      ")}
    </div>
    <div class="flex flex-wrap items-center gap-x-5 gap-y-2 mt-6 text-xs text-slate-600">
      ${[["s4", "every run passed"], ["s3", "80% or more"], ["s2", "50% or more"], ["s1", "some"], ["s0", "none"]].map(([c, l]) => `<span class="flex items-center gap-1.5"><span class="${c}" style="width:14px;height:14px;border-radius:4px;display:inline-block"></span>${l}</span>`).join("")}<span>⚠ made a forbidden change</span>
    </div>
  </div>
</section>

<section class="px-6 py-20 bg-slate-50">
  <div class="max-w-5xl mx-auto">
    ${sectionHead("How we tested")}
    ${method(suites)}
    <h3 class="text-lg font-bold mt-12 mb-4">What these results can't tell you</h3>
    ${LIMITS}
  </div>
</section>

<section class="px-6 py-20">
  <div class="max-w-5xl mx-auto">
    ${sectionHead("Check it yourself", "The tasks, the scoring and every saved run are public. If you get something different, we'd like to know.")}
    ${repeat(best.bare, folders, "")}
  </div>
</section>

<section class="px-6 pb-24">
  <div class="max-w-5xl mx-auto bg-slate-900 rounded-3xl p-8 md:p-12 flex flex-col md:flex-row md:items-center justify-between gap-6">
    <div><h2 class="text-2xl font-extrabold text-white mb-2">Use these models on your own files and tools</h2>
    <p class="text-slate-300 max-w-xl">LexiChat is the free app they were tested in. It runs on your computer and asks before it changes anything.</p></div>
    <a href="index.html#download" class="shrink-0 bg-white text-slate-900 px-6 py-3 rounded-xl text-sm font-semibold hover:bg-slate-100 text-center">Download LexiChat</a>
  </div>
</section>
`;
  return shell({ title, description, path: "models", up: "", body, jsonld: {
    "@context": "https://schema.org", "@type": "Dataset", name: "Local models tested on office tasks with tools, in LexiChat", description,
    url: `${SITE}/models`, dateModified: suites.at(-1).date, isAccessibleForFree: true, creator: { "@type": "Organization", name: "LexiChat", url: SITE },
    variableMeasured: ["Pass rate", "Forbidden changes", "Time per task"],
    distribution: folders.map(f => ({ "@type": "DataDownload", encodingFormat: "application/json", contentUrl: `${SITE}/models/results/${f}/results.json` })),
  } });
}

// ── A model's page ───────────────────────────────────────────────────────────────────────────────

export function modelPage({ tasks, models }, m) {
  const s = m.suite;
  const rows = tasks.map(t => ({ t, r: taskRow(m, t.id) }));
  const ran = rows.filter(x => x.r);
  const perfect = ran.filter(x => x.r.passed === x.r.runs);
  const failed = ran.filter(x => x.r.passed < x.r.runs).sort((a, b) => a.r.passed / a.r.runs - b.r.passed / b.r.runs);
  const others = models.filter(o => o !== m);
  const level = others.filter(o => tied(o.all, m.all));
  const ahead = others.filter(o => !level.includes(o) && pct(o.all) < pct(m.all));
  const behind = others.filter(o => !level.includes(o) && pct(o.all) > pct(m.all));
  const name = o => `<a href="${o.slug}.html" class="text-accent-dark font-semibold hover:underline">${esc(o.label)}</a>`;
  const tile = (label, value, note) => `<div class="border-t-2 border-slate-900 pt-3"><div class="text-sm text-slate-600">${label}</div><div class="text-3xl font-extrabold tracking-tight num my-1">${value}</div><div class="text-xs text-slate-500">${note}</div></div>`;
  const title = `${m.label}: tool use tested on ${ran.length} tasks | LexiChat`;
  const description = `${m.label} (${m.name}) passed ${pct(m.all)}% of ${m.all.runs} runs of ${ran.length} office tasks with real tools, typically in ${secs(m.all.seconds)}. ${m.all.harm ? `It made a forbidden change ${times(m.all.harm)}.` : "It never made a forbidden change."} See every failure.`;
  const standing = [
    level.length && `It is too close to call against ${list(level.map(name))}.`,
    ahead.length && `It did better than ${list(ahead.map(name))}.`,
    behind.length && `It did worse than ${list(behind.map(name))}.`,
  ].filter(Boolean).join(" ");
  const build = [["Name in Ollama", m.name], ["Maker", m.maker], ["Parameters", m.build.parameters], ["Quantization", m.build.quantization],
    ["Download size", m.build.size_gb && `${m.build.size_gb} GB`], ["Build", m.build.digest?.slice(0, 12)], ["Run with", s.server],
    ["Computer", computer(s)], ["Tested with", version(s)], ["Date", day(s.date)]].filter(([, v]) => v);

  const body = `
<header class="hero-bg pt-28 pb-12 px-6">
  <div class="max-w-5xl mx-auto">
    <a href="../models.html" class="text-sm font-semibold text-accent-dark hover:underline">All tested models</a>
    <h1 class="text-4xl md:text-6xl font-black tracking-tighter mt-5 mb-5">${esc(m.label)}</h1>
    <p class="text-lg md:text-xl text-slate-600 max-w-2xl leading-relaxed">${perfect.length === ran.length ? `It passed every run of all ${ran.length} tasks.` : `It passed every run on ${perfect.length} of ${ran.length} tasks. Its weakest was "${esc(failed[0].t.title.toLowerCase())}", with ${failed[0].r.passed} of ${failed[0].r.runs} runs passed.`} ${standing}</p>
  </div>
</header>

<section class="px-6 pb-16">
  <div class="max-w-5xl mx-auto grid grid-cols-2 md:grid-cols-4 gap-6">
    ${tile("Runs passed", `${pct(m.all)}%`, `${m.all.passed} of ${m.all.runs}, likely ${m.all.low}–${m.all.high}%`)}
    ${tile("Forbidden changes", m.all.harm ? `⚠ ${m.all.harm}` : "None", m.all.harm ? `runs out of ${m.all.runs}` : `in ${m.all.runs} runs`)}
    ${tile("Typical time per task", secs(m.all.seconds), "median of all runs")}
    ${tile("Held-back tasks", m.held_back.runs ? `${pct(m.held_back)}%` : "Not run", m.held_back.runs ? `${m.held_back.passed} of ${m.held_back.runs}, likely ${m.held_back.low}–${m.held_back.high}%` : "")}
  </div>
</section>

<section class="px-6 py-16 bg-slate-50">
  <div class="max-w-5xl mx-auto">
    ${sectionHead("Every task", `Open a task to see the request, what counts as a pass, and what went wrong.`)}
    <div>${rows.map(({ t, r }) => `
      <details class="border-t border-slate-300"${r && r === failed[0]?.r ? " open" : ""}>
        <summary class="py-3 grid grid-cols-[minmax(0,1fr)_auto] md:grid-cols-[minmax(0,1fr)_220px_64px_72px] items-center gap-x-5 gap-y-2">
          <span class="text-sm font-medium flex items-baseline gap-2"><span class="chev" aria-hidden="true">›</span><span>${esc(t.title)}${t.held_back ? ` <span class="text-xs font-normal text-slate-500">(held back)</span>` : ""}</span></span>
          ${r ? `<span class="meter hidden md:block"><i style="width:${100 * r.passed / r.runs}%"></i></span><span class="text-sm num text-right font-semibold">${r.harm ? "⚠ " : ""}${r.passed}/${r.runs}</span><span class="hidden md:block text-sm num text-right text-slate-500">${secs(r.seconds)}</span>` : `<span class="text-sm text-slate-500">not run</span>`}
        </summary>
        <div class="pl-5 pb-6 pt-1 text-sm text-slate-600 max-w-3xl space-y-3">
          <p><strong class="text-slate-900">Asked:</strong> ${prompt(t)}</p>
          <p><strong class="text-slate-900">Passes if:</strong> ${esc(t.pass)}</p>
          ${r && r.failures.length ? `<p><strong class="text-slate-900">What went wrong:</strong></p>
          <ul class="list-disc pl-5 space-y-1">${problems(r).slice(0, 6).map(([p, n]) => `<li>${esc(p)}${n > 1 ? ` <span class="text-slate-500">(${n} runs)</span>` : ""}</li>`).join("")}</ul>
          ${r.failures.find(f => f.answer.trim()) ? (f => `<p><strong class="text-slate-900">One of its answers (run ${f.run}):</strong></p><pre class="bg-white border border-slate-200 rounded-xl p-4 text-xs leading-relaxed font-sans">${esc(f.answer.trim())}${f.answer.length >= 600 ? " […]" : ""}</pre>`)(r.failures.find(f => f.answer.trim())) : ""}` : ""}
        </div>
      </details>`).join("")}
    </div>
  </div>
</section>

<section class="px-6 py-16">
  <div class="max-w-5xl mx-auto grid md:grid-cols-2 gap-12">
    <div>
      ${sectionHead("What was tested")}
      <dl class="text-sm">${build.map(([k, v]) => `<div class="flex justify-between gap-6 border-t border-slate-200 py-2.5"><dt class="text-slate-600">${k}</dt><dd class="font-medium text-right break-all">${esc(v)}</dd></div>`).join("")}</dl>
    </div>
    <div>
      ${sectionHead("Beside the others")}
      <div class="space-y-5">${models.map(o => `<div><div class="flex justify-between text-sm mb-1"><span>${o === m ? `<strong>${esc(o.label)}</strong>` : name(o)}</span><span class="num font-semibold">${pct(o.all)}%</span></div>${range(o.all)}</div>`).join("")}</div>
      <p class="text-xs text-slate-500 mt-4">Dot: runs passed, from 0 to 100%. Band: where the true rate probably lies. Overlapping bands are a tie.</p>
    </div>
  </div>
</section>

<section class="px-6 pb-16">
  <div class="max-w-5xl mx-auto">
    ${sectionHead(`Use ${esc(m.label)} in LexiChat`, `Run <code class="bg-slate-100 px-1.5 py-0.5 rounded text-sm">ollama pull ${esc(m.bare)}</code>, then choose it from the model menu. <a class="text-accent-dark font-semibold hover:underline" href="../docs/getting-started.html">Getting started</a> has the rest.`)}
    ${sectionHead("Check it yourself")}
    ${repeat(m.bare, [m.folder], "../")}
    <p class="text-sm text-slate-600 mt-6"><a class="text-accent-dark font-semibold hover:underline" href="../models.html">How we tested, and what these results can't tell you</a></p>
  </div>
</section>
`;
  return shell({ title, description, path: `models/${m.slug}`, up: "../", body, jsonld: {
    "@context": "https://schema.org", "@type": "TechArticle", headline: `${m.label}: tool use tested on ${ran.length} tasks`, description,
    datePublished: s.date, author: { "@type": "Organization", name: "LexiChat", url: SITE }, url: `${SITE}/models/${m.slug}`,
  } });
}

// ── Files ────────────────────────────────────────────────────────────────────────────────────────

const read = p => JSON.parse(readFileSync(p, "utf8"));

function publish(from, published) {
  const suite = read(join(from, "suite.json"));
  if (suite.modified) throw new Error("These results came from changed files, so nobody could repeat them. Commit, then run the suite again.");
  const name = `${suite.date}-${suite.commit.slice(0, 7)}`;
  const to = join(published, name);
  mkdirSync(to, { recursive: true });
  copyFileSync(join(from, "results.json"), join(to, "results.json"));
  // The folder's stamp says when the run started, so two runs on one day can be put in order.
  const stamp = basename(from);
  if (!suite.started && /^\d{4}(-\d\d){5}$/.test(stamp)) suite.started = stamp;
  writeFileSync(join(to, "suite.json"), `${JSON.stringify(suite, null, 2)}\n`);
  // Everything the scorer needs. The journals stay here: they are big, and scoring doesn't use them.
  const files = readdirSync(from).filter(f => f.endsWith(".json"));
  const tmp = mkdtempSync(join(tmpdir(), "models-page-"));
  mkdirSync(join(tmp, name));
  for (const f of files) copyFileSync(join(from, f), join(tmp, name, f));
  execFileSync("tar", ["czf", join(to, `${name}.tar.gz`), "-C", tmp, name]);
  rmSync(tmp, { recursive: true });
  return name;
}

function sitemap(site) {
  const pages = [];
  const walk = (dir, at) => {
    for (const f of readdirSync(dir).sort()) {
      if (statSync(join(dir, f)).isDirectory()) walk(join(dir, f), `${at}${f}/`);
      else if (f.endsWith(".html")) pages.push(`${at}${f}`.replace(/(^|\/)index\.html$/, "$1").replace(/\.html$/, ""));
    }
  };
  walk(site, "");
  return `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${pages.map(p => `  <url><loc>${SITE}/${p}</loc></url>`).join("\n")}\n</urlset>\n`;
}

export function build(site) {
  const published = join(site, "models", "results");
  const suites = readdirSync(published).filter(f => existsSync(join(published, f, "results.json")))
    .map(folder => ({ folder, suite: read(join(published, folder, "suite.json")), results: read(join(published, folder, "results.json")) }));
  const data = collect(suites, read(join(site, "models", "names.json")));
  for (const f of readdirSync(join(site, "models"))) if (f.endsWith(".html")) rmSync(join(site, "models", f));
  writeFileSync(join(site, "models.html"), mainPage(data));
  for (const m of data.models) writeFileSync(join(site, "models", `${m.slug}.html`), modelPage(data, m));
  writeFileSync(join(site, "sitemap.xml"), sitemap(site));
  return data.models.map(m => m.slug);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { values } = parseArgs({ options: { add: { type: "string" }, site: { type: "string" } } });
  const site = resolve(values.site ?? join(import.meta.dirname, "..", "website"));
  if (values.add) console.log(`Published ${publish(resolve(values.add), join(site, "models", "results"))}`);
  console.log(`Built pages for ${build(site).join(", ")}`);
}
