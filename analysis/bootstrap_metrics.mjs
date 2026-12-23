import fs from 'node:fs';
import path from 'node:path';

const [input, jsonOut, markdownOut, drawsArg = '10000', seedArg = '20261219'] = process.argv.slice(2);
if (!input || !jsonOut || !markdownOut) {
  throw new Error('Usage: node bootstrap_metrics.mjs INPUT JSON_OUT MARKDOWN_OUT [DRAWS] [SEED]');
}
const draws = Number(drawsArg), seed = Number(seedArg);
const rows = fs.readFileSync(input, 'utf8').trim().split(/\r?\n/).filter(Boolean).map(JSON.parse);

function rng(seedValue) {
  let state = seedValue >>> 0;
  return () => { state = (state + 0x6D2B79F5) >>> 0; let t = state; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const random = rng(seed);
function grouped(policy, metric) {
  const groups = new Map();
  for (const r of rows) if (r.policy === policy) {
    const key = `${r.dataset}\0${r.question_id}`;
    if (!groups.has(key)) groups.set(key, { dataset: r.dataset, question_id: r.question_id, prompts: new Map() });
    groups.get(key).prompts.set(r.prompt_template, Number(r[metric]));
  }
  const out = new Map();
  for (const q of groups.values()) if (q.prompts.has('standard') && q.prompts.has('concise')) {
    if (!out.has(q.dataset)) out.set(q.dataset, new Map());
    out.get(q.dataset).set(q.question_id, (q.prompts.get('standard') + q.prompts.get('concise')) / 2);
  }
  return out;
}
function paired(a, b, metric) {
  const aa = grouped(a, metric), bb = grouped(b, metric), out = new Map();
  for (const [d, vals] of aa) if (bb.has(d)) {
    const diffs = [];
    for (const [qid, value] of vals) if (bb.get(d).has(qid)) diffs.push(value - bb.get(d).get(qid));
    if (diffs.length) out.set(d, diffs);
  }
  return out;
}
function promptEffect(policy) {
  const g = new Map();
  for (const r of rows) if (r.policy === policy) {
    const key = `${r.dataset}\0${r.question_id}`;
    if (!g.has(key)) g.set(key, { dataset: r.dataset, p: {} });
    g.get(key).p[r.prompt_template] = Number(r.correct);
  }
  const out = new Map();
  for (const q of g.values()) if ('standard' in q.p && 'concise' in q.p) {
    if (!out.has(q.dataset)) out.set(q.dataset, []);
    out.get(q.dataset).push(q.p.concise - q.p.standard);
  }
  return out;
}
function stats(byDataset) {
  const datasets = [...byDataset.keys()].sort();
  if (!datasets.length || datasets.some(d => (byDataset.get(d) instanceof Map ? byDataset.get(d).size : byDataset.get(d).length) === 0)) throw new Error('Empty dataset stratum');
  const valuesByDataset = new Map([...byDataset].map(([d, x]) => [d, x instanceof Map ? [...x.values()] : x]));
  const point = datasets.reduce((s, d) => s + valuesByDataset.get(d).reduce((x, v) => x + v, 0) / valuesByDataset.get(d).length, 0) / datasets.length;
  const boot = new Array(draws);
  for (let b = 0; b < draws; b++) {
    let macro = 0;
    for (const d of datasets) {
      const values = valuesByDataset.get(d); let sum = 0;
      for (let i = 0; i < values.length; i++) sum += values[Math.floor(random() * values.length)];
      macro += sum / values.length;
    }
    boot[b] = macro / datasets.length;
  }
  boot.sort((a, b) => a - b);
  return { estimate: point, ci95_low: boot[Math.floor(draws * 0.025)], ci95_high: boot[Math.min(draws - 1, Math.floor(draws * 0.975))] };
}

const policies = [...new Set(rows.map(r => r.policy))].sort();
const summary = { input, bootstrap_draws: draws, seed,
  cluster_unit: 'source question; prompt versions remain paired', dataset_strata: {}, policy_metrics: {}, paired_differences: {}, prompt_effects: {} };
for (const p of policies) {
  const acc = grouped(p, 'correct'), tokens = grouped(p, 'generated_tokens');
  summary.policy_metrics[p] = { accuracy: stats(acc), generated_tokens: stats(tokens), unique_questions_by_dataset: Object.fromEntries([...acc].map(([d, v]) => [d, v.size])) };
}
for (const [a, b] of [['learned','fixed_4'],['learned_recalibrated','fixed_4'],['length_heuristic','fixed_4'],['first_answer_heuristic','fixed_1'],['learned','fixed_1'],['learned_recalibrated','learned']]) {
  if (!policies.includes(a) || !policies.includes(b)) continue;
  summary.paired_differences[`${a} minus ${b}`] = { accuracy: stats(paired(a,b,'correct')), generated_tokens: stats(paired(a,b,'generated_tokens')) };
}
for (const p of policies) { const e = promptEffect(p); if (e.size) summary.prompt_effects[p] = { concise_minus_standard_accuracy: stats(e) }; }
const strata = new Map();
for (const r of rows) { if (!strata.has(r.dataset)) strata.set(r.dataset, new Set()); strata.get(r.dataset).add(r.question_id); }
summary.dataset_strata = Object.fromEntries([...strata].map(([d, q]) => [d, q.size]));
fs.mkdirSync(path.dirname(path.resolve(jsonOut)), { recursive: true });
fs.mkdirSync(path.dirname(path.resolve(markdownOut)), { recursive: true });
fs.writeFileSync(jsonOut, JSON.stringify(summary, null, 2));
const fmt = (x, n=3) => `${x.estimate.toFixed(n)} (${x.ci95_low.toFixed(n)}, ${x.ci95_high.toFixed(n)})`;
let md = `# Question-clustered bootstrap summary\n\nInput: \`${input}\`. ${draws.toLocaleString()} stratified bootstrap draws with seed ${seed}.\n\nQuestions are the resampling unit; standard and concise prompt versions stay paired. Dataset strata are resampled separately and averaged equally. Intervals condition on the single cached response group per question; they do not measure generation-seed variance.\n\n## Policy metrics\n\n| Policy | Accuracy (95% CI) | Tokens/question (95% CI) | Unique questions by dataset |\n|---|---:|---:|---|\n`;
for (const [p, d] of Object.entries(summary.policy_metrics)) md += `| ${p} | ${fmt(d.accuracy)} | ${fmt(d.generated_tokens,1)} | ${Object.entries(d.unique_questions_by_dataset).map(([k,v])=>`${k}: ${v}`).join(', ')} |\n`;
md += '\n## Paired policy differences\n\nPositive accuracy favors the first policy; negative token differences mean it uses fewer tokens.\n\n| Comparison | Accuracy difference (95% CI) | Token difference (95% CI) |\n|---|---:|---:|\n';
for (const [p,d] of Object.entries(summary.paired_differences)) md += `| ${p} | ${fmt(d.accuracy)} | ${fmt(d.generated_tokens,1)} |\n`;
md += '\n## Prompt-format shift\n\n| Policy | Concise minus standard accuracy (95% CI) |\n|---|---:|\n';
for (const [p,d] of Object.entries(summary.prompt_effects)) md += `| ${p} | ${fmt(d.concise_minus_standard_accuracy)} |\n`;
fs.writeFileSync(markdownOut, md);
console.log(`Wrote ${jsonOut} and ${markdownOut}`);
