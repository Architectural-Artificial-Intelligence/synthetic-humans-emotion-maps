/**
 * Run the PANAS evaluation through the OpenAI and Gemini Batch APIs (50% of
 * the standard price, results within 24 h).
 *
 *   node scripts/batch.js build   [views-dir]     build request files (no API calls)
 *   node scripts/batch.js submit  [model ...]     upload + start batches (skips ones already started)
 *   node scripts/batch.js status                  show progress of every batch
 *   node scripts/batch.js collect                 download results -> data/runs/results_v2/<model>/
 *                                                 (full raw responses kept in data/runs/raw_output_v2/<model>/)
 *
 * Keys: OPENAI_API_KEY, GEMINI_API_KEY. Everything is tracked in
 * data/runs/batches/state.json, so each command can be re-run safely.
 *
 * Every model gets the same prompt and image with default parameters; the
 * thinking summary is requested back (OpenAI Responses API reasoning summary,
 * Gemini includeThoughts) and saved alongside the scores.
 *
 *   node scripts/batch.js check   test keys/connection (free)
 *   node scripts/batch.js probe [--spot X] [model ...]   one live request per model with the exact batch request
 *   node scripts/batch.js add-model <model ...>   add a model to an already-built condition/run: its request
 *                                                 files are run 1's files of the same provider with only the
 *                                                 model id changed (OpenAI) or reused as is (Gemini)
 *
 * Add --condition spot8|pano to any command to work on one request per spot instead of per view:
 * spot8 = the 8 views of a spot together (labelled by direction), pano = the spot's 360° panorama.
 * Each condition has its own batches_/results_/raw_output_ folders and state.
 * Add --run 2 (3, ...) for a repeat run: build reuses run 1's request files unchanged, and
 * everything goes to _runN folders (data/runs/batches_run2, data/runs/results_spot8_run3, ...).
 */
const fs = require('fs');
const path = require('path');
const sharp = require('sharp');
const { PROMPTS, PROMPT_HASHES, parsePANASResponse } = require('../gpt');
const { saveResults } = require('../csv');

// Keys may also come from a local .env file (KEY=value lines; never committed).
(() => {
  const f = path.join(__dirname, '..', '.env');
  if (!fs.existsSync(f)) return;
  const text = fs.readFileSync(f, 'utf8').replace(/^\uFEFF/, '');
  for (const line of text.split(/\r?\n/)) {
    const m = line.match(/^\s*([A-Z_]+)\s*=\s*(.*?)\s*$/);
    if (m && !process.env[m[1]]) process.env[m[1]] = m[2].replace(/^["']|["']$/g, '');
  }
})();

const MODELS = [
  { id: 'gpt-5.4-2026-03-05', provider: 'openai' },
  { id: 'gpt-6.1-sol', provider: 'openai' },
  { id: 'gemini-3.1-pro-preview', provider: 'gemini' },
  { id: 'gemini-4-carbon', provider: 'gemini' },
  // smaller siblings of the newer models (added 2026-11-25 with "add-model", see below)
  { id: 'gpt-6.1-terra', provider: 'openai', small: true },
  { id: 'gemini-4-hydrogen', provider: 'gemini', small: true },
];
const DIRECTIONS = ['front', 'right', 'back', 'left', 'front-up', 'right-up', 'back-up', 'left-up'];
const ROOT = path.join(__dirname, '..');
// Condition (what one request contains): --condition view|spot8|pano (default view).
//   view  = one perspective view            -> data/runs/batches,       data/runs/results_v2,    data/runs/raw_output_v2
//   spot8 = all 8 views of a spot together  -> data/runs/batches_spot8, data/runs/results_spot8, data/runs/raw_output_spot8
//   pano  = the spot's 360° panorama        -> data/runs/batches_pano,  data/runs/results_pano,  data/runs/raw_output_pano
const ARGV = process.argv.slice(2);
const ci = ARGV.indexOf('--condition');
const CONDITION = ci >= 0 ? ARGV.splice(ci, 2)[1] : 'view';
if (!PROMPTS[CONDITION]) throw new Error(`unknown condition "${CONDITION}" (use view, spot8 or pano)`);
const PANAS_PROMPT = PROMPTS[CONDITION];
const PROMPT_HASH = PROMPT_HASHES[CONDITION];
const SUFFIX = CONDITION === 'view' ? null : CONDITION;
// Repeat runs (test-retest): --run 2|3 sends the identical run-1 request files again
// (same images, prompt, model, thinking level) into separate folders with a _runN suffix,
// e.g. data/runs/batches_spot8_run2, data/runs/results_spot8_run2. Run 1 is never touched.
const ri = ARGV.indexOf('--run');
const RUN = ri >= 0 ? Number(ARGV.splice(ri, 2)[1]) : 1;
if (!Number.isInteger(RUN) || RUN < 1) throw new Error('--run must be 1, 2, 3, ...');
const RS = RUN === 1 ? '' : `_run${RUN}`;
const BATCH_DIR1 = path.join(ROOT, 'data', 'runs', SUFFIX ? `batches_${SUFFIX}` : 'batches');
const BATCH_DIR = BATCH_DIR1 + RS;
const STATE = path.join(BATCH_DIR, 'state.json');
const RESULTS_DIR = path.join(ROOT, 'data', 'runs', (SUFFIX ? `results_${SUFFIX}` : 'results_v2') + RS);
const RAW_DIR = path.join(ROOT, 'data', 'runs', (SUFFIX ? `raw_output_${SUFFIX}` : 'raw_output_v2') + RS);
const PANO_WIDTH = 2048; // panoramas are sent at 2048x1024
const OPENAI_MAX_BYTES = 150 * 1024 * 1024; // OpenAI batch input limit is 200 MB per file
const JPEG_QUALITY = 90;
const GEM = 'https://generativelanguage.googleapis.com';

const loadState = () => (fs.existsSync(STATE) ? JSON.parse(fs.readFileSync(STATE, 'utf8')) : { models: {} });
const saveState = s => fs.writeFileSync(STATE, JSON.stringify(s, null, 2));
const key = name => {
  const v = (process.env[name] || '').trim();
  if (!v) throw new Error(`${name} is not set`);
  return v;
};

async function api(url, opts = {}) {
  let res;
  try {
    res = await fetch(url, opts);
  } catch (e) {
    // fetch hides the real reason in e.cause (DNS, TLS, timeout, bad header...)
    const c = e.cause || {};
    throw new Error(`${e.message} (${url.split('?')[0]}): ${c.code || ''} ${c.message || c}`);
  }
  const text = await res.text();
  let body; try { body = JSON.parse(text); } catch { body = text; }
  if (!res.ok) throw new Error(`${res.status} ${url}\n${typeof body === 'string' ? body.slice(0, 500) : JSON.stringify(body).slice(0, 500)}`);
  return { body, headers: res.headers };
}

// ---------- build ----------

// All models run at the same thinking level (THINKING_LEVEL) so reasoning depth
// is held constant; everything else stays at the API default (no token limit,
// default image detail and temperature). Summaries of the reasoning are requested back.
const THINKING_LEVEL = 'high';
// A request is a list of parts: images (base64 JPEG) and text, followed by the prompt.
// view/pano: [image]; spot8: ["View 1: front", image, "View 2: right", image, ...].
function openaiBody(model, parts) {
  return { model, reasoning: { effort: THINKING_LEVEL, summary: 'auto' }, input: [{ role: 'user', content: [
    ...parts.map(p => (p.b64 ? { type: 'input_image', image_url: `data:image/jpeg;base64,${p.b64}` } : { type: 'input_text', text: p.text })),
    { type: 'input_text', text: PANAS_PROMPT }] }] };
}
function openaiLine(customId, model, parts) {
  return JSON.stringify({ custom_id: customId, method: 'POST', url: '/v1/responses', body: openaiBody(model, parts) });
}

// Same thinking level as OpenAI; includeThoughts returns the thought summary.
function geminiRequest(parts) {
  return { contents: [{ role: 'user', parts: [
    ...parts.map(p => (p.b64 ? { inline_data: { mime_type: 'image/jpeg', data: p.b64 } } : { text: p.text })),
    { text: PANAS_PROMPT }] }],
    generationConfig: { thinkingConfig: { thinkingLevel: THINKING_LEVEL, includeThoughts: true } } };
}
function geminiLine(customId, parts) {
  return JSON.stringify({ key: customId, request: geminiRequest(parts) });
}

// Units of one request for the current condition.
function listUnits(viewsDir) {
  const spots = fs.readdirSync(viewsDir).filter(d => fs.statSync(path.join(viewsDir, d)).isDirectory()).sort();
  const units = [];
  const rel = f => path.relative(ROOT, f);
  for (const spot of spots) {
    if (CONDITION === 'view') {
      for (const dir of DIRECTIONS) {
        const file = path.join(viewsDir, spot, `${spot}_${dir}.png`);
        if (!fs.existsSync(file)) { console.warn(`missing: ${file}`); continue; }
        units.push({ id: `v${String(units.length + 1).padStart(4, '0')}`, spot, direction: dir, file: rel(file) });
      }
    } else if (CONDITION === 'spot8') {
      const files = DIRECTIONS.map(d => path.join(viewsDir, spot, `${spot}_${d}.png`));
      const miss = files.filter(f => !fs.existsSync(f));
      if (miss.length) { console.warn(`skipping ${spot}: missing ${miss.map(f => path.basename(f)).join(', ')}`); continue; }
      units.push({ id: `s${String(units.length + 1).padStart(3, '0')}`, spot, direction: 'all8', file: rel(files[0]), files: files.map(rel) });
    } else {
      const file = path.join(viewsDir, spot, `${spot}_equirectangular.png`);
      if (!fs.existsSync(file)) { console.warn(`missing: ${file}`); continue; }
      units.push({ id: `p${String(units.length + 1).padStart(3, '0')}`, spot, direction: 'pano', file: rel(file) });
    }
  }
  return units;
}
async function unitParts(u) {
  const jpeg = (f, resize) => (resize ? sharp(path.join(ROOT, f)).resize(resize.w, resize.h) : sharp(path.join(ROOT, f)))
    .jpeg({ quality: JPEG_QUALITY }).toBuffer().then(b => b.toString('base64'));
  if (CONDITION === 'spot8') {
    const parts = [];
    for (let i = 0; i < u.files.length; i++) parts.push({ text: `View ${i + 1}: ${DIRECTIONS[i]}` }, { b64: await jpeg(u.files[i]) });
    return parts;
  }
  if (CONDITION === 'pano') return [{ b64: await jpeg(u.file, { w: PANO_WIDTH, h: PANO_WIDTH / 2 }) }];
  return [{ b64: await jpeg(u.file) }];
}

// Repeat run: reuse run 1's request files byte-for-byte (its part-*.jsonl, not retry files).
function buildRepeat() {
  const s1 = JSON.parse(fs.readFileSync(path.join(BATCH_DIR1, 'state.json'), 'utf8'));
  const m1 = JSON.parse(fs.readFileSync(path.join(BATCH_DIR1, 'manifest.json'), 'utf8'));
  if (m1.promptHash !== PROMPT_HASH) throw new Error(`prompt changed since run 1 (${m1.promptHash} vs ${PROMPT_HASH}); a repeat must use the same prompt`);
  fs.mkdirSync(BATCH_DIR, { recursive: true });
  fs.copyFileSync(path.join(BATCH_DIR1, 'manifest.json'), path.join(BATCH_DIR, 'manifest.json'));
  fs.copyFileSync(path.join(BATCH_DIR1, 'prompt.txt'), path.join(BATCH_DIR, 'prompt.txt'));
  const state = { built: new Date().toISOString(), condition: CONDITION, run: RUN, repeatOf: path.relative(ROOT, BATCH_DIR1),
    promptHash: PROMPT_HASH, views: m1.views.length, models: {} };
  for (const [model, m] of Object.entries(s1.models)) {
    const jobs = m.jobs.filter(j => !path.basename(j.file).startsWith('retry-')).map(j => ({ file: j.file, requests: j.requests }));
    for (const j of jobs) if (!fs.existsSync(path.join(ROOT, j.file))) throw new Error(`missing run-1 request file ${j.file}`);
    const n = jobs.reduce((a, j) => a + j.requests, 0);
    if (n !== m1.views.length) throw new Error(`${model}: run-1 parts hold ${n} requests, manifest has ${m1.views.length}`);
    state.models[model] = { provider: m.provider, jobs };
    console.log(`${model}: ${jobs.length} file(s), ${n} requests (reused from run 1)`);
  }
  saveState(state);
  console.log(`\nRun ${RUN} (${CONDITION}) ready in ${path.relative(ROOT, BATCH_DIR)}. Prompt hash ${PROMPT_HASH}.`);
}

async function build(viewsDir) {
  // never overwrite a condition whose batches were already submitted (state holds their ids)
  const prev = loadState();
  if (Object.values(prev.models || {}).some(m => m.jobs.some(j => j.batchId)) && !ARGV.includes('--force'))
    throw new Error(`${path.relative(ROOT, BATCH_DIR)} already has submitted batches; rebuilding would lose their ids. Use a new condition, or --force.`);
  if (RUN > 1) return buildRepeat();
  viewsDir = path.resolve(viewsDir || path.join(ROOT, 'data', 'images', 'views_v2'));
  const manifest = listUnits(viewsDir); // custom_id -> unit
  fs.mkdirSync(BATCH_DIR, { recursive: true });
  fs.writeFileSync(path.join(BATCH_DIR, 'manifest.json'), JSON.stringify({ condition: CONDITION, promptHash: PROMPT_HASH, jpegQuality: JPEG_QUALITY, views: manifest }, null, 2));
  fs.writeFileSync(path.join(BATCH_DIR, 'prompt.txt'), PANAS_PROMPT);

  // open writers per model (OpenAI files split by size)
  const writers = {};
  for (const m of MODELS) {
    const dir = path.join(BATCH_DIR, m.id);
    fs.rmSync(dir, { recursive: true, force: true });
    fs.mkdirSync(dir, { recursive: true });
    writers[m.id] = { dir, part: 0, bytes: 0, fd: null, parts: [] };
  }
  const write = (m, line) => {
    const w = writers[m.id];
    const n = Buffer.byteLength(line) + 1;
    if (!w.fd || (m.provider === 'openai' && w.bytes + n > OPENAI_MAX_BYTES)) {
      if (w.fd) fs.closeSync(w.fd);
      w.part += 1; w.bytes = 0;
      const f = path.join(w.dir, `part-${w.part}.jsonl`);
      w.fd = fs.openSync(f, 'w'); w.parts.push({ file: path.relative(ROOT, f), requests: 0 });
    }
    fs.writeSync(w.fd, line + '\n'); w.bytes += n; w.parts[w.parts.length - 1].requests += 1;
  };

  for (let i = 0; i < manifest.length; i++) {
    const v = manifest[i];
    const parts = await unitParts(v);
    for (const m of MODELS) write(m, m.provider === 'openai' ? openaiLine(v.id, m.id, parts) : geminiLine(v.id, parts));
    if ((i + 1) % 50 === 0) console.log(`  ${i + 1}/${manifest.length} requests encoded`);
  }

  const state = { built: new Date().toISOString(), condition: CONDITION, promptHash: PROMPT_HASH, views: manifest.length, models: {} };
  for (const m of MODELS) {
    fs.closeSync(writers[m.id].fd);
    state.models[m.id] = { provider: m.provider, jobs: writers[m.id].parts };
    for (const p of writers[m.id].parts) {
      const mb = (fs.statSync(path.join(ROOT, p.file)).size / 1048576).toFixed(0);
      console.log(`${m.id}: ${p.file} (${p.requests} requests, ${mb} MB)`);
    }
  }
  saveState(state);
  console.log(`\nBuilt ${manifest.length} requests (${CONDITION}) x ${MODELS.length} models. Prompt hash ${PROMPT_HASH}.`);
}

// ---------- submit ----------

async function submitOpenAI(model, job) {
  const auth = { Authorization: `Bearer ${key('OPENAI_API_KEY')}` };
  if (!job.inputFileId) {
    const form = new FormData();
    form.append('purpose', 'batch');
    form.append('file', await fs.openAsBlob(path.join(ROOT, job.file)), path.basename(job.file));
    job.inputFileId = (await api('https://api.openai.com/v1/files', { method: 'POST', headers: auth, body: form })).body.id;
    console.log(`  uploaded ${job.file} -> ${job.inputFileId}`);
  }
  const { body } = await api('https://api.openai.com/v1/batches', {
    method: 'POST', headers: { ...auth, 'Content-Type': 'application/json' },
    body: JSON.stringify({ input_file_id: job.inputFileId, endpoint: '/v1/responses', completion_window: '24h',
      metadata: { project: 'panas', condition: CONDITION, run: String(RUN), model, prompt_hash: PROMPT_HASH } }),
  });
  job.batchId = body.id; job.status = body.status;
}

async function submitGemini(model, job) {
  const k = key('GEMINI_API_KEY');
  if (!job.inputFileId) {
    const file = path.join(ROOT, job.file);
    const size = fs.statSync(file).size;
    const start = await api(`${GEM}/upload/v1beta/files`, {
      method: 'POST',
      headers: { 'x-goog-api-key': k, 'X-Goog-Upload-Protocol': 'resumable', 'X-Goog-Upload-Command': 'start',
        'X-Goog-Upload-Header-Content-Length': String(size), 'X-Goog-Upload-Header-Content-Type': 'jsonl',
        'Content-Type': 'application/json' },
      body: JSON.stringify({ file: { display_name: `panas-${model}-${path.basename(file)}` } }),
    });
    const uploadUrl = start.headers.get('x-goog-upload-url');
    if (!uploadUrl) throw new Error('Gemini upload: no upload URL returned');
    const up = await api(uploadUrl, {
      method: 'POST',
      headers: { 'X-Goog-Upload-Offset': '0', 'X-Goog-Upload-Command': 'upload, finalize', 'Content-Length': String(size) },
      body: fs.readFileSync(file),
    });
    job.inputFileId = up.body.file.name;
    console.log(`  uploaded ${job.file} -> ${job.inputFileId}`);
  }
  const { body } = await api(`${GEM}/v1beta/models/${model}:batchGenerateContent`, {
    method: 'POST', headers: { 'x-goog-api-key': k, 'Content-Type': 'application/json' },
    body: JSON.stringify({ batch: { display_name: `panas-${CONDITION}${RS}-${model}-${PROMPT_HASH}`, input_config: { file_name: job.inputFileId } } }),
  });
  job.batchId = body.name; job.status = body.metadata?.state || 'submitted';
}

async function submit(only) {
  const state = loadState();
  if (!state.models || !Object.keys(state.models).length) throw new Error('Run "build" first.');
  for (const [model, m] of Object.entries(state.models)) {
    if (only.length && !only.includes(model)) continue;
    for (const job of m.jobs) {
      if (job.batchId) { console.log(`${model} ${path.basename(job.file)}: already submitted (${job.batchId})`); continue; }
      console.log(`${model} ${path.basename(job.file)}: submitting ${job.requests} requests...`);
      try {
        await (m.provider === 'openai' ? submitOpenAI(model, job) : submitGemini(model, job));
        job.submitted = new Date().toISOString();
        console.log(`  started ${job.batchId}`);
      } catch (e) {
        console.error(`  FAILED: ${e.message}`);
      }
      saveState(state); // keep uploaded file ids even on failure
    }
  }
}

// ---------- status ----------

async function refresh(model, m, job) {
  if (!job.batchId) return;
  if (m.provider === 'openai') {
    const { body } = await api(`https://api.openai.com/v1/batches/${job.batchId}`, { headers: { Authorization: `Bearer ${key('OPENAI_API_KEY')}` } });
    Object.assign(job, { status: body.status, counts: body.request_counts, outputFileId: body.output_file_id, errorFileId: body.error_file_id,
      completedAt: body.completed_at ? new Date(body.completed_at * 1000).toISOString() : undefined, batchErrors: body.errors?.data });
  } else {
    const { body } = await api(`${GEM}/v1beta/${job.batchId}`, { headers: { 'x-goog-api-key': key('GEMINI_API_KEY') } });
    const md = body.metadata || {};
    const out = body.response?.responsesFile || body.response?.output?.responsesFile || md.output?.responsesFile
      || body.dest?.fileName || body.dest?.file_name || md.dest?.fileName || md.dest?.file_name;
    const st = md.state || body.state || (body.done ? 'done' : 'running');
    Object.assign(job, { status: st, counts: md.batchStats || body.batchStats, outputFileId: out,
      completedAt: md.endTime || body.endTime || md.updateTime, batchErrors: body.error });
  }
}

async function status() {
  const state = loadState();
  for (const [model, m] of Object.entries(state.models || {})) for (const job of m.jobs) {
    try { await refresh(model, m, job); } catch (e) { job.lastError = e.message; }
    const c = job.counts ? ` ${JSON.stringify(job.counts)}` : '';
    console.log(`${model.padEnd(24)} ${path.basename(job.file).padEnd(13)} ${job.batchId ? job.status : 'not submitted'}${c}`);
    if (job.batchErrors) console.log(`   errors: ${JSON.stringify(job.batchErrors).slice(0, 300)}`);
    if (job.lastError) { console.log(`   ${job.lastError.split('\n')[0]}`); delete job.lastError; }
  }
  saveState(state);
}

// ---------- collect ----------

async function download(m, fileId) {
  if (m.provider === 'openai') {
    const res = await fetch(`https://api.openai.com/v1/files/${fileId}/content`, { headers: { Authorization: `Bearer ${key('OPENAI_API_KEY')}` } });
    if (!res.ok) throw new Error(`download ${fileId}: ${res.status}`);
    return res.text();
  }
  const res = await fetch(`${GEM}/download/v1beta/${fileId}:download?alt=media`, { headers: { 'x-goog-api-key': key('GEMINI_API_KEY') } });
  if (!res.ok) throw new Error(`download ${fileId}: ${res.status}`);
  return res.text();
}

const SEP = String.fromCharCode(10, 10);
function parseOpenAI(b) {
  const out = b.output || [];
  const text = out.filter(o => o.type === 'message').flatMap(o => o.content || []).filter(c => c.type === 'output_text').map(c => c.text).join('');
  const thinking = out.filter(o => o.type === 'reasoning').flatMap(o => o.summary || []).map(x => x.text).join(SEP);
  const u = b.usage || {};
  return { text, thinking, served: b.model, inTok: u.input_tokens, outTok: u.output_tokens,
    reasoningTok: u.output_tokens_details?.reasoning_tokens || 0, finish: b.status };
}
function parseGemini(r) {
  const parts = r.candidates?.[0]?.content?.parts || [];
  const u = r.usageMetadata || {};
  return { text: parts.filter(p => !p.thought).map(p => p.text || '').join(''),
    thinking: parts.filter(p => p.thought).map(p => p.text || '').join(SEP),
    served: r.modelVersion, inTok: u.promptTokenCount, outTok: (u.candidatesTokenCount || 0) + (u.thoughtsTokenCount || 0),
    reasoningTok: u.thoughtsTokenCount || 0, finish: r.candidates?.[0]?.finishReason };
}
function parseLine(provider, obj) {
  if (provider === 'openai') {
    const b = obj.response?.body;
    if (!b || obj.error || obj.response.status_code !== 200) return { id: obj.custom_id, error: JSON.stringify(obj.error || b?.error || obj.response?.status_code) };
    return { id: obj.custom_id, ...parseOpenAI(b) };
  }
  if (!obj.response || obj.error) return { id: obj.key, error: JSON.stringify(obj.error || 'no response') };
  return { id: obj.key, ...parseGemini(obj.response) };
}

async function collect() {
  const state = loadState();
  const manifest = JSON.parse(fs.readFileSync(path.join(BATCH_DIR, 'manifest.json'), 'utf8'));
  const byId = new Map(manifest.views.map(v => [v.id, v]));
  for (const [model, m] of Object.entries(state.models || {})) {
    const got = new Map();
    let done = true;
    for (const job of m.jobs) {
      await refresh(model, m, job).catch(e => console.error(e.message));
      if (!job.outputFileId) { done = false; continue; }
      // full provider responses, kept outside BATCH_DIR so a rebuild never deletes them
      const rawDir = path.join(RAW_DIR, model);
      fs.mkdirSync(rawDir, { recursive: true });
      const raw = path.join(rawDir, `${path.basename(job.file, '.jsonl')}.output.jsonl`);
      if (!fs.existsSync(raw)) fs.writeFileSync(raw, await download(m, job.outputFileId));
      // input ids of this part, in order (Gemini output may not echo the key)
      const inputIds = fs.readFileSync(path.join(ROOT, job.file), 'utf8').split('\n').filter(Boolean)
        .map(l => (l.match(/"(?:custom_id|key)":"([vsp]\d+)"/) || [])[1]);
      let i = 0;
      for (const line of fs.readFileSync(raw, 'utf8').split('\n')) {
        if (!line.trim()) continue;
        const obj = JSON.parse(line);
        if (m.provider === 'gemini' && !obj.key) {
          obj.key = obj.metadata?.key || inputIds[i];
          if (!obj.response && !obj.error && obj.candidates) obj.response = obj; // bare GenerateContentResponse
        }
        i++;
        const p = parseLine(m.provider, obj);
        got.set(p.id, { ...p, completedAt: job.completedAt });
      }
    }
    const rows = [];
    let errors = 0, missing = 0, inTok = 0, outTok = 0;
    for (const v of manifest.views) {
      const p = got.get(v.id);
      const base = { source_image: v.spot, direction: v.direction, output_file: path.basename(v.file), model, prompt_hash: manifest.promptHash };
      if (!p) { missing++; continue; }
      inTok += p.inTok || 0; outTok += p.outTok || 0;
      if (p.error) { errors++; rows.push({ ...base, error: p.error }); continue; }
      try {
        rows.push({ ...base, ...parsePANASResponse(p.text), model: p.served || model, timestamp: p.completedAt, input_tokens: p.inTok, output_tokens: p.outTok, reasoning_tokens: p.reasoningTok, thinking: p.thinking, raw_text: p.text });
      } catch (e) {
        errors++; rows.push({ ...base, model: p.served || model, timestamp: p.completedAt, input_tokens: p.inTok, output_tokens: p.outTok, reasoning_tokens: p.reasoningTok, thinking: p.thinking, raw_text: p.text, error: `${p.finish}: ${e.message}`.slice(0, 300) });
      }
    }
    for (const id of got.keys()) if (!byId.has(id)) console.warn(`  unknown id in output: ${id}`);
    const outDir = path.join(RESULTS_DIR, model);
    fs.mkdirSync(outDir, { recursive: true });
    if (rows.length) saveResults(rows, path.join(outDir, 'all_images_panas.csv'));
    console.log(`${model.padEnd(24)} ${rows.length - errors} ok, ${errors} errors, ${missing} not back yet` +
      `${done ? '' : ' (batch still running)'}; tokens in ${inTok}, out ${outTok}`);
  }
  saveState(state);
}

async function probe() {
  const manifest = JSON.parse(fs.readFileSync(path.join(BATCH_DIR, 'manifest.json'), 'utf8'));
  const pi = rest.indexOf('--spot');
  const v = pi >= 0 ? manifest.views.find(x => x.spot === rest[pi + 1]) : manifest.views[0];
  const b64 = await unitParts(v); // request parts, same as the batch files
  console.log(`probe ${CONDITION}: ${v.id} spot ${v.spot} (${v.direction})`);
  const names = rest.filter((a, i) => !a.startsWith('--') && rest[i - 1] !== '--spot');
  for (const m of MODELS.filter(x => (names.length ? names.includes(x.id) : !x.small))) {
    try {
      let p;
      if (m.provider === 'openai') {
        p = parseOpenAI((await api('https://api.openai.com/v1/responses', { method: 'POST',
          headers: { Authorization: `Bearer ${key('OPENAI_API_KEY')}`, 'Content-Type': 'application/json' },
          body: JSON.stringify(openaiBody(m.id, b64)) })).body);
      } else {
        p = parseGemini((await api(`${GEM}/v1beta/models/${m.id}:generateContent`, { method: 'POST',
          headers: { 'x-goog-api-key': key('GEMINI_API_KEY'), 'Content-Type': 'application/json' },
          body: JSON.stringify(geminiRequest(b64)) })).body);
      }
      const s = parsePANASResponse(p.text);
      console.log(`${m.id.padEnd(24)} ok  PA ${s.positive_affect_score} NA ${s.negative_affect_score}  tokens in ${p.inTok} out ${p.outTok} (thinking ${p.reasoningTok})  summary ${p.thinking ? p.thinking.length + ' chars' : 'none'}  reasoning field ${s.reasoning ? s.reasoning.length + ' chars' : 'MISSING'}`);
      if (s.reasoning) console.log(`    "${s.reasoning}"`);
    } catch (e) {
      console.log(`${m.id.padEnd(24)} FAILED ${e.message.split(String.fromCharCode(10)).slice(0, 2).join(' ')}`);
    }
  }
}

async function check() {
  // tiny authenticated calls, to test the keys and the connection
  for (const [name, url, h] of [
    ['OpenAI', 'https://api.openai.com/v1/models', () => ({ Authorization: `Bearer ${key('OPENAI_API_KEY')}` })],
    ['Gemini', `${GEM}/v1beta/models?pageSize=1`, () => ({ 'x-goog-api-key': key('GEMINI_API_KEY') })]]) {
    try { await api(url, { headers: h() }); console.log(`${name}: ok`); }
    catch (e) { console.log(`${name}: ${e.message.split(String.fromCharCode(10))[0]}`); }
  }
}

// ---------- add a model to an existing condition/run ----------
// Run 1: build the new model's files from run 1's files of another model of the same provider,
// so images and prompt are byte-identical (OpenAI: only "model" in each line changes; Gemini
// lines carry no model, so the same files are reused). Run 2+: reuse the new model's run-1 files.
async function addModel(only) {
  const s1 = JSON.parse(fs.readFileSync(path.join(BATCH_DIR1, 'state.json'), 'utf8'));
  const m1 = JSON.parse(fs.readFileSync(path.join(BATCH_DIR1, 'manifest.json'), 'utf8'));
  if (m1.promptHash !== PROMPT_HASH) throw new Error(`prompt changed since run 1 (${m1.promptHash} vs ${PROMPT_HASH})`);
  if (RUN > 1 && !fs.existsSync(STATE)) throw new Error(`run ${RUN} is not built yet (${path.relative(ROOT, STATE)})`);
  const state = RUN === 1 ? s1 : loadState();
  for (const id of only) {
    const m = MODELS.find(x => x.id === id);
    if (!m) throw new Error(`${id} is not in MODELS`);
    if (state.models[id]) { console.log(`${id}: already in ${path.relative(ROOT, STATE)}`); continue; }
    let jobs;
    if (s1.models[id]) jobs = s1.models[id].jobs.filter(j => !path.basename(j.file).startsWith('retry-')).map(j => ({ file: j.file, requests: j.requests }));
    else {
      if (RUN > 1) throw new Error(`${id}: add it to run 1 first`);
      const [src, sm] = Object.entries(s1.models).find(([k, x]) => x.provider === m.provider && !MODELS.find(y => y.id === k)?.small);
      const srcJobs = sm.jobs.filter(j => !path.basename(j.file).startsWith('retry-'));
      if (m.provider === 'gemini') jobs = srcJobs.map(j => ({ file: j.file, requests: j.requests }));
      else {
        const dir = path.join(BATCH_DIR1, id); fs.mkdirSync(dir, { recursive: true });
        jobs = srcJobs.map(j => {
          const lines = fs.readFileSync(path.join(ROOT, j.file), 'utf8').split(String.fromCharCode(10)).filter(Boolean);
          const from = `"body":{"model":"${src}",`, to = `"body":{"model":"${id}",`;
          const out = lines.map(l => { if (!l.includes(from)) throw new Error(`${j.file}: unexpected line format`); return l.replace(from, to); });
          const file = path.join(dir, path.basename(j.file));
          fs.writeFileSync(file, out.join(String.fromCharCode(10)) + String.fromCharCode(10));
          return { file: path.relative(ROOT, file), requests: out.length };
        });
      }
      console.log(`${id}: request files from ${src}`);
    }
    const n = jobs.reduce((a, j) => a + j.requests, 0);
    if (n !== m1.views.length) throw new Error(`${id}: ${n} requests, manifest has ${m1.views.length}`);
    state.models[id] = { provider: m.provider, jobs };
    console.log(`${id}: ${jobs.length} file(s), ${n} requests -> ${path.relative(ROOT, STATE)}`);
  }
  saveState(state);
}

// ---------- cancel / retry missing ----------
// For a batch stuck on its last few requests: "cancel <model>" stops its unfinished
// OpenAI batches (the provider still returns every request that finished), then
// "retry-missing <model>" puts the requests with no answer into a new small batch,
// copying their lines byte-for-byte from the original input files, and submits it.
// "collect" merges all of a model's batches.

async function cancel(only) {
  const state = loadState();
  for (const [model, m] of Object.entries(state.models || {})) {
    if (!only.includes(model)) continue;
    for (const job of m.jobs) {
      await refresh(model, m, job);
      if (!job.batchId || ['completed', 'failed', 'expired', 'cancelled', 'cancelling'].includes(job.status)) continue;
      if (m.provider !== 'openai') { console.log(`${model}: cancel is only implemented for OpenAI`); continue; }
      const { body } = await api(`https://api.openai.com/v1/batches/${job.batchId}/cancel`, { method: 'POST', headers: { Authorization: `Bearer ${key('OPENAI_API_KEY')}` } });
      job.status = body.status;
      console.log(`${model} ${path.basename(job.file)}: ${body.status} ${JSON.stringify(body.request_counts)}`);
    }
  }
  saveState(state);
}

async function retryMissing(only) {
  const state = loadState();
  const manifest = JSON.parse(fs.readFileSync(path.join(BATCH_DIR, 'manifest.json'), 'utf8'));
  for (const [model, m] of Object.entries(state.models || {})) {
    if (!only.includes(model)) continue;
    const answered = new Set(), inputs = new Map();
    for (const job of m.jobs) {
      await refresh(model, m, job);
      if (job.batchId && !['completed', 'failed', 'expired', 'cancelled'].includes(job.status))
        throw new Error(`${model} ${path.basename(job.file)} is still ${job.status}; cancel it (or wait) first`);
      for (const l of fs.readFileSync(path.join(ROOT, job.file), 'utf8').split('\n').filter(Boolean))
        inputs.set(l.match(/"custom_id":"([vsp]\d+)"/)[1], l);
      if (!job.outputFileId) continue;
      const raw = path.join(RAW_DIR, model, `${path.basename(job.file, '.jsonl')}.output.jsonl`);
      fs.mkdirSync(path.dirname(raw), { recursive: true });
      if (!fs.existsSync(raw)) fs.writeFileSync(raw, await download(m, job.outputFileId));
      for (const l of fs.readFileSync(raw, 'utf8').split('\n').filter(Boolean)) {
        const o = JSON.parse(l);
        if (o.response?.status_code === 200) answered.add(o.custom_id);
      }
    }
    const missing = manifest.views.map(v => v.id).filter(id => !answered.has(id));
    console.log(`${model}: ${answered.size} answered, ${missing.length} missing ${missing.join(' ')}`);
    if (!missing.length) continue;
    const n = m.jobs.filter(j => path.basename(j.file).startsWith('retry-')).length + 1;
    const file = path.join(BATCH_DIR, model, `retry-${n}.jsonl`);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, missing.map(id => inputs.get(id)).join('\n') + '\n');
    const job = { file: path.relative(ROOT, file), requests: missing.length };
    m.jobs.push(job);
    saveState(state);
    await submitOpenAI(model, job);
    job.submitted = new Date().toISOString();
    console.log(`  started ${job.batchId} (${path.basename(file)})`);
    saveState(state);
  }
}

// ---------- open models on DeepInfra (live requests, no batch) ----------
// Same units (run-1 manifest), same images, same prompt per condition and the same
// thinking level as the closed models (reasoning_effort high). Each answer is appended
// to data/runs/raw_output_*/<model>/live.jsonl as soon as it arrives, so an interrupted run
// resumes where it stopped; "open-collect" turns those into the usual results CSV.
//   node scripts/batch.js open-test    [--condition c] [model ...]   one request per model, prints it
//   node scripts/batch.js open-run     [--condition c] [--run n] [model ...]
//   node scripts/batch.js open-collect [--condition c] [--run n]
const NL = String.fromCharCode(10);
const OPEN_MODELS = ['Qwen/Qwen3.5-27B', 'Qwen/Qwen3.8-27B', 'moonshotai/Kimi-K2.6', 'moonshotai/Kimi-K3.1-Pro',
  'Qwen/Qwen3.5-9B']; // 9B: small sibling of Qwen3.5-27B (added 2026-11-25)
const DI_URL = 'https://api.deepinfra.com/v1/openai/chat/completions';
const shortName = id => id.split('/').pop();
const openPick = only => OPEN_MODELS.filter(m => !only.length || only.includes(m) || only.includes(shortName(m)));
function diBody(model, parts) {
  return { model, reasoning_effort: process.env.DI_EFFORT || THINKING_LEVEL, messages: [{ role: 'user', content: [
    ...parts.map(p => (p.b64 ? { type: 'image_url', image_url: { url: `data:image/jpeg;base64,${p.b64}` } } : { type: 'text', text: p.text })),
    { type: 'text', text: PANAS_PROMPT }] }] };
}
function parseDI(b) {
  const c = b.choices?.[0] || {}, msg = c.message || {}, u = b.usage || {};
  return { text: msg.content || '', thinking: msg.reasoning_content || msg.reasoning || '', served: b.model,
    inTok: u.prompt_tokens, outTok: u.completion_tokens, reasoningTok: u.completion_tokens_details?.reasoning_tokens || 0, finish: c.finish_reason };
}
// Node's fetch gives up when reply headers take over 5 min, and slow models (Qwen3.5-9B: ~4 min
// per answer) can pass that. Swap fetch's built-in agent for one with longer limits
// (DI_TIMEOUT_MIN, default 20). The agent is created on the first fetch, hence the HEAD request.
let longAgent = false;
async function useLongTimeouts() {
  if (longAgent) return;
  const sym = Symbol.for('undici.globalDispatcher.1');
  if (!globalThis[sym]) await fetch(DI_URL, { method: 'HEAD' }).catch(() => {});
  const ms = (+process.env.DI_TIMEOUT_MIN || 20) * 60000;
  if (globalThis[sym]) globalThis[sym] = new globalThis[sym].constructor({ headersTimeout: ms, bodyTimeout: ms });
  longAgent = true;
}
async function diCall(model, parts) {
  await useLongTimeouts();
  return (await api(DI_URL, { method: 'POST', headers: { Authorization: `Bearer ${key('DEEPINFRA_API_KEY')}`, 'Content-Type': 'application/json' },
    body: JSON.stringify(diBody(model, parts)) })).body;
}
const openManifest = () => JSON.parse(fs.readFileSync(path.join(BATCH_DIR1, 'manifest.json'), 'utf8'));

async function openTest(only) {
  const v = openManifest().views[0];
  const parts = await unitParts(v);
  const dir = path.join(ROOT, 'data', 'logs', 'deepinfra_tests'); fs.mkdirSync(dir, { recursive: true });
  console.log(`open-test ${CONDITION}: ${v.id} spot ${v.spot} (${v.direction})`);
  for (const m of openPick(only)) {
    const t0 = Date.now();
    try {
      const b = await diCall(m, parts);
      fs.writeFileSync(path.join(dir, `${CONDITION}_${shortName(m)}.json`), JSON.stringify(b, null, 2));
      const p = parseDI(b); let s = {};
      try { s = parsePANASResponse(p.text); } catch (e) { s = { error: e.message }; }
      console.log(`${shortName(m).padEnd(16)} ${s.error ? 'PARSE FAILED ' + s.error : `PA ${s.positive_affect_score} NA ${s.negative_affect_score}`}  finish ${p.finish}  ` +
        `tokens in ${p.inTok} out ${p.outTok} (reasoning ${p.reasoningTok})  thinking text ${p.thinking.length} chars  reasoning field ${s.reasoning ? s.reasoning.length + ' chars' : 'MISSING'}  served ${p.served}  ${((Date.now() - t0) / 1000).toFixed(0)}s`);
    } catch (e) { console.log(`${shortName(m).padEnd(16)} FAILED ${e.message.split('\n').slice(0, 2).join(' ')}`); }
  }
}

async function openRun(only) {
  const units = openManifest().views;
  for (const m of openPick(only)) {
    const file = path.join(RAW_DIR, shortName(m), 'live.jsonl');
    fs.mkdirSync(path.dirname(file), { recursive: true });
    const done = new Set(fs.existsSync(file) ? fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)).filter(o => o.response).map(o => o.id) : []);
    const todo = units.filter(u => !done.has(u.id));
    console.log(`${shortName(m)} ${CONDITION} run ${RUN}: ${done.size} done, ${todo.length} to go`);
    let next = 0, ok = 0, bad = 0;
    async function worker() {
      while (next < todo.length) {
        const u = todo[next++];
        const parts = await unitParts(u);
        // Any error (network drop, 429 "model busy", 5xx, 400 ...) is retried 3 times with
        // growing waits (~15 s, 45 s, 2 min). After that the request is logged as failed
        // (live.jsonl + data/logs/deepinfra_logs/failed.log) and the run moves on; open-all
        // retries all failed requests in later passes.
        const waits = [15000, 45000, 120000];
        for (let attempt = 0; ; attempt++) {
          try {
            const b = await diCall(m, parts);
            fs.appendFileSync(file, JSON.stringify({ id: u.id, at: new Date().toISOString(), response: b }) + NL); ok++; break;
          } catch (e) {
            const msg = e.message.split(NL)[0].slice(0, 300);
            if (attempt >= waits.length) {
              const at = new Date().toISOString();
              fs.appendFileSync(file, JSON.stringify({ id: u.id, at, error: e.message.slice(0, 500) }) + NL);
              fs.mkdirSync(path.join(ROOT, 'data', 'logs', 'deepinfra_logs'), { recursive: true });
              fs.appendFileSync(path.join(ROOT, 'data', 'logs', 'deepinfra_logs', 'failed.log'), [at, shortName(m), CONDITION, `run${RUN}`, u.id, msg].join(String.fromCharCode(9)) + NL);
              bad++; break;
            }
            await new Promise(r => setTimeout(r, waits[attempt] * (0.7 + 0.6 * Math.random())));
          }
        }
        if ((ok + bad) % 50 === 0) console.log(`  ${ok + bad}/${todo.length} (${bad} failed)`);
      }
    }
    await Promise.all(Array.from({ length: +process.env.WORKERS || 8 }, worker));
    console.log(`  ${shortName(m)}: ${ok} ok, ${bad} failed (failed ones are retried on the next open-run)`);
  }
  await openCollect();
}

async function openCollect() {
  const manifest = openManifest();
  for (const m of OPEN_MODELS) {
    const file = path.join(RAW_DIR, shortName(m), 'live.jsonl');
    if (!fs.existsSync(file)) continue;
    const got = new Map();
    for (const l of fs.readFileSync(file, 'utf8').split('\n').filter(Boolean)) { const o = JSON.parse(l); if (o.response) got.set(o.id, o); }
    const rows = []; let errors = 0, missing = 0;
    for (const v of manifest.views) {
      const o = got.get(v.id);
      if (!o) { missing++; continue; }
      const p = parseDI(o.response);
      const base = { source_image: v.spot, direction: v.direction, output_file: path.basename(v.file), model: p.served || m, prompt_hash: manifest.promptHash,
        timestamp: o.at, input_tokens: p.inTok, output_tokens: p.outTok, reasoning_tokens: p.reasoningTok, thinking: p.thinking, raw_text: p.text };
      try { rows.push({ ...base, ...parsePANASResponse(p.text), model: p.served || m }); }
      catch (e) { errors++; rows.push({ ...base, error: `${p.finish}: ${e.message}`.slice(0, 300) }); }
    }
    const outDir = path.join(RESULTS_DIR, shortName(m)); fs.mkdirSync(outDir, { recursive: true });
    if (rows.length) saveResults(rows, path.join(outDir, 'all_images_panas.csv'));
    console.log(`${shortName(m).padEnd(16)} ${rows.length - errors} ok, ${errors} unparseable, ${missing} missing -> ${path.relative(ROOT, outDir)}`);
  }
}

// One model at a time, all three inputs, then the next model:
//   node scripts/batch.js open-all --run n [model ...]
// Runs each (model, input) as its own process and repeats it until nothing is missing.
async function openAll(only) {
  const { spawnSync } = require('child_process');
  for (const m of openPick(only)) for (const c of ['view', 'spot8', 'pano']) {
    for (let pass = 1; pass <= 10; pass++) {
      if (pass > 1) await new Promise(r => setTimeout(r, 5 * 60000)); // let an outage or overload pass
      console.log(`\n##### ${shortName(m)} | ${c} | run ${RUN} | pass ${pass}`);
      spawnSync(process.execPath, [__filename, 'open-run', '--condition', c, '--run', String(RUN), m], { stdio: 'inherit' });
      const raw = path.join(ROOT, 'data', 'runs', (c === 'view' ? 'raw_output_v2' : `raw_output_${c}`) + RS, shortName(m), 'live.jsonl');
      const n = JSON.parse(fs.readFileSync(path.join(ROOT, 'data', 'runs', c === 'view' ? 'batches' : `batches_${c}`, 'manifest.json'), 'utf8')).views.length;
      const done = new Set(fs.existsSync(raw) ? fs.readFileSync(raw, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)).filter(o => o.response).map(o => o.id) : []);
      if (done.size >= n) break;
      console.log(`  ${n - done.size} still missing`);
    }
  }
}

const [cmd, ...rest] = ARGV; // --condition already removed
const run = { build: () => build(rest.find(a => !a.startsWith('--'))), submit: () => submit(rest), status, collect, check, probe,
  cancel: () => cancel(rest), 'add-model': () => addModel(rest), 'retry-missing': () => retryMissing(rest),
  'open-test': () => openTest(rest), 'open-run': () => openRun(rest), 'open-collect': openCollect, 'open-all': () => openAll(rest) }[cmd];
if (!run) { console.log(fs.readFileSync(__filename, 'utf8').split('*/')[0]); process.exit(1); }
run().catch(e => { console.error(e.message); process.exit(1); });
