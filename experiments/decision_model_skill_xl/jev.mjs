// Step 6: Jev on the same ads, lists and wording as Decision 2. node jev.mjs INPUT.json MAX_USD   (appends jev_calls.jsonl; resumes)
// Reads TYPESAFE_API_KEY from the environment; it is never printed.
import { appendFileSync, existsSync, readFileSync } from "node:fs";
import { TypeSafeClient, choice } from "@typesafe-ai/sdk";
const apiKey = process.env.TYPESAFE_API_KEY;
if (!apiKey) throw new Error("Set TYPESAFE_API_KEY; see README.md");
const MODEL = "jev-1.16.0", USD_PER_M = 0.021, CHUNK = 200;   // introductory price until 2026-12-31 UTC; 0.042 after
const client = new TypeSafeClient({ apiKey, maxRetries: 0 });
const [inp, max] = [process.argv[2], Number(process.argv[3])];
const out = new URL("jev_calls.jsonl", import.meta.url).pathname;
const old = existsSync(out) ? readFileSync(out, "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l)) : [];
const done = new Set(old.filter((r) => !r.error).map((r) => r.i));
let usd = old.reduce((n, r) => n + r.requests.reduce((m, q) => m + (q.in ?? 0), 0), 0) * USD_PER_M / 1e6;
const todo = JSON.parse(readFileSync(inp, "utf8")).filter((a) => !done.has(a.i));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function ask(state, qs, requests) {
  for (let n = 0; ; n++) {
    const t = performance.now();
    try {
      const r = await client.systemOne({ state, questions: Object.fromEntries(qs.map((q, k) => [`s${k}`, choice(q.instructions, q.options)])), model: MODEL });
      requests.push({ ok: true, s: (performance.now() - t) / 1000, served_by: r.model, in: r.usage.input_tokens });
      return qs.map((_, k) => ({ choice: r.answers[`s${k}`].choice, probabilities: r.answers[`s${k}`].probabilities ?? r.answers[`s${k}`].confidence }));
    } catch (e) {
      requests.push({ ok: false, s: (performance.now() - t) / 1000, error: `${e.name} ${e.status ?? ""}: ${String(e.message).slice(0, 200)}` });
      if (n >= 4 || (e.status && ![408, 429, 500, 502, 503, 504, 529].includes(e.status))) throw e;
      await sleep(1000 * 2 ** n);
    }
  }
}
async function one(a) {
  if (usd > max) return;
  const rec = { i: a.i, arm: "jev", split: a.split, wording: a.wording, n: a.questions.length, requests: [] }, t = performance.now();
  try {
    const parts = []; for (let k = 0; k < a.questions.length; k += CHUNK) parts.push(a.questions.slice(k, k + CHUNK));
    const ans = (await Promise.all(parts.map((p) => ask(a.context, p, rec.requests)))).flat();
    rec.seconds = (performance.now() - t) / 1000;
    for (const c of ["essential", "optional"]) rec[c] = a.uuids.filter((_, k) => ans[k].choice === c);
  } catch (e) { rec.error = `${e.name}: ${String(e.message).slice(0, 300)}`; }
  usd += rec.requests.reduce((m, q) => m + (q.in ?? 0), 0) * USD_PER_M / 1e6;
  appendFileSync(out, JSON.stringify(rec) + "\n"); return rec;
}
const recs = []; let next = 0;
await Promise.all(Array.from({ length: 8 }, async () => { while (next < todo.length) { const r = await one(todo[next++]); if (r) recs.push(r); } }));
const ok = recs.filter((r) => !r.error), q = recs.flatMap((r) => r.requests), s = ok.map((r) => r.seconds).sort((x, y) => x - y);
console.log(`ok ${ok.length}/${todo.length}; served by ${[...new Set(q.filter((x) => x.ok).map((x) => x.served_by))]}; failed requests ${q.filter((x) => !x.ok).length}/${q.length}; median ${s[s.length >> 1]?.toFixed(2)}s; TypeSafe spend so far $${usd.toFixed(4)}`);
for (const e of new Set(recs.filter((r) => r.error).map((r) => r.error))) console.log("ERROR", e);
