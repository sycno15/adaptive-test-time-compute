import { readFileSync, writeFileSync } from 'node:fs';

const source = new URL('../results/qwen35_4b_overnight/summary.json', import.meta.url);
const rows = JSON.parse(readFileSync(source, 'utf8'))
  .filter(r => /^Q[1-4]$/.test(r.length_bucket))
  .map(r => [r.policy, r.dataset, r.prompt_template, r.length_bucket, r.n,
             r.accuracy, r.mean_tokens, r.mean_latency_ms, r.mean_candidates]);
if (!rows.length) throw Error('No question-length quartiles found');
const template = readFileSync(new URL('dashboard.template.html', import.meta.url), 'utf8');
writeFileSync(new URL('../docs/index.html', import.meta.url),
  template.replace('/*DATA*/', () => JSON.stringify(rows).replaceAll('<', '\\u003c')));
