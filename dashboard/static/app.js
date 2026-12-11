// Page logic: pickers, playback, neuron table, sliders and the edit panel. The server computes everything shown;
// this file only asks for it and draws it.
import { ArmView, linkCameras, interpolatePoses } from './viewer.js';

const STEPS_PER_SECOND = 50;            // the arms' control rate (0.002 s physics x 10): 1x is real time
const END_HOLD_SECONDS = 1.2;           // pause on the last frame before the replay loops
const DEBOUNCE_MS = 150;
const SPEEDS = [0.5, 1, 2];
const NAME_RE = /^[a-z0-9_-]{1,40}$/;
// Transport has no edit (and so no /api/edit seeds); these are its validation seeds, the same list sim.val_seeds gives.
const FALLBACK_SEEDS = Array.from({ length: 20 }, (_, i) => 100 + i);
const PHASE_COLOR = { reach: '#8b97a1', grasp: '#6f7d88', carry: '#2f7a4f', place: '#6f7d88', home: '#8b97a1' };
const PHASE_TINT = { reach: '#f3f5f6', grasp: '#eceff1', carry: '#e2eee6', place: '#eceff1', home: '#f3f5f6' };
const PHASE_LABEL = { carry: 'carry (holding)' };
const READOUT_UNIT = {
  so100_stack: 'cm from the centre of the base',
  so100_sort: 'cm (x, y) from the bin centre',
  so100_transport: 'cm clearance',
};
const TRACE_W = 140, TRACE_H = 24;

export const state = {
  task: null, group: null, edit: null, seed: null, values: {}, requestId: 0,
  runs: { original: null, edited: null }, step: 0, playing: false, mode: 'sim',
};

let tasks = [];
let edit = null;                 // /api/edit result, null for a task without an edit
let views = { original: null, edited: null };
let rows = [];                   // per card: {card, key, input, sl, v, now, svg}
let savedValues = {};
let speedIx = 1;
let loadToken = 0, batchToken = 0, verifyToken = 0, debounce = null;
let unlinkCameras = null;          // removes the previous views' camera link listeners
let endHold = 0, lastFrame = null;
let savedName = null;
let savedLine = null;            // "Saved as <name> · <status>", kept under any later message
let savedStatus = null;

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else e.setAttribute(k, v);
  }
  for (const c of children) if (c != null) e.append(c);
  return e;
}

const SVG = 'http://www.w3.org/2000/svg';   // XML namespace name, never fetched
function svgEl(tag, attrs) {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}

async function api(path, body) {
  const init = body === undefined ? {} :
    { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  const r = await fetch(path, init);
  let data = null;
  try { data = await r.json(); } catch { /* not JSON */ }
  if (!r.ok) {
    let msg = data && data.detail;
    if (Array.isArray(msg)) msg = msg.map((d) => d.msg).join('; ');
    const e = new Error(msg || `request failed (${r.status})`);
    e.status = r.status;
    throw e;
  }
  return data;
}

// ------------------------------------------------------------------ numbers and labels

const signed = (v, d) => (v < 0 ? '−' : v > 0 ? '+' : '') + Math.abs(v).toFixed(d);
const identityOf = (op) => (String(op).startsWith('scale') ? 1 : 0);   // flip: 0 = the input read as it is
const keyOf = (s) => `${s.target[0]}:${s.target[1]}`;

function decimals(s) {
  const r = Math.abs(s.max - s.min) || 1;
  return Math.max(0, Math.min(4, Math.ceil(-Math.log10(r / 20))));
}

function valueText(s, v) {
  if (String(s.op).startsWith('scale')) return v <= 1e-9 ? 'off' : `× ${v.toFixed(2)}`;
  if (s.op === 'flip') return `flip ${v.toFixed(2)}`;
  const unit = s.unit_label ? ` ${s.unit_label}` : '';
  return `${s.op} ${signed(v, decimals(s))}${unit}`;
}

function endText(s, v) {
  if (String(s.op).startsWith('scale')) return v <= 1e-9 ? 'off' : `× ${+v.toFixed(2)}`;
  if (s.op === 'flip') return v.toFixed(2);
  return signed(v, decimals(s));
}

const outOfSafe = (s, v) => !!s.safe && (v < s.safe[0] - 1e-12 || v > s.safe[1] + 1e-12);

function testSetNode(t) {
  const cls = (x) => (x === 'passed' ? 'ok' : x === 'failed' ? 'no' : 'mut');
  if (t && typeof t === 'object') {
    const td = el('td', { class: 'test' });
    Object.entries(t).forEach(([m, x], i) => {
      if (i) td.append(el('span', { class: 'mut', text: ' · ' }));
      td.append(el('span', { class: cls(x), text: `${m}: ${x === 'passed' || x === 'failed' ? x : '—'}` }));
    });
    return td;
  }
  const x = t || 'not verified';
  return el('td', { class: `test ${cls(x)}`, text: x });
}

// ------------------------------------------------------------------ pickers and loading

function editsOf(task) { return (tasks.find((t) => t.task === task) || { edits: [] }).edits; }

function fillEditPicker(task, group, name) {
  const sel = $('pick-edit');
  sel.replaceChildren();
  const list = editsOf(task);
  if (!list.length) sel.append(el('option', { value: '', text: 'none yet' }));
  for (const e of list) {
    const o = el('option', { value: `${e.group}/${e.edit}`, text: e.edit });
    if (e.group === group && e.edit === name) o.selected = true;
    sel.append(o);
  }
  sel.disabled = !list.length;
}

function setCrumb() {
  const t = tasks.find((x) => x.task === state.task);
  const c = $('crumb');
  c.replaceChildren(`${t ? t.label : state.task} / saved network ${state.task} / `);
  if (state.edit) c.append('edit ', el('span', { class: 'cur', text: state.edit }));
  else c.append(el('span', { class: 'cur', text: 'no edit yet' }));
}

async function loadTask(task, group, name) {
  clearTimeout(debounce);                // a slider re-run scheduled for the previous task must not fire
  const token = ++loadToken;
  Object.assign(state, { task, group: group || null, edit: name || null, step: 0, playing: false,
    runs: { original: null, edited: null } });
  state.requestId++;                     // anything in flight for the previous task is now stale
  batchToken++; verifyToken++;
  savedName = null;
  savedLine = savedStatus = null;
  setCrumb();
  fillEditPicker(task, group, name);
  const sortTask = (tasks.find((t) => t.task === task) || {}).env === 'so100_sort';
  $('mode-real').hidden = !sortTask;
  if (!sortTask && state.mode === 'real') setMode('sim');
  $('status').replaceChildren();
  $('verify').hidden = true;
  $('banner').hidden = true;
  setSimState('original', 'loading…');
  setSimState('edited', group ? 'loading…' : null);
  ['original', 'edited'].forEach((k) => { readout(k, null); });
  drawTimeline();

  let scene, e;
  try {
    [scene, e] = await Promise.all([
      api(`/api/scene/${task}`),
      group ? api(`/api/edit/${task}/${group}/${name}`) : Promise.resolve(null),
    ]);
  } catch (err) {
    if (token === loadToken) setSimState('original', `could not load: ${err.message}`);
    return;
  }
  if (token !== loadToken) return;
  edit = e;

  if (unlinkCameras) { unlinkCameras(); unlinkCameras = null; }
  for (const v of Object.values(views)) if (v) v.dispose();
  const simO = $('sim-original'), simE = $('sim-edited');
  for (const s of [simO, simE]) s.querySelector('canvas').replaceWith(el('canvas'));   // fresh WebGL context
  views.original = new ArmView(simO.querySelector('canvas'), scene, scene.camera);
  views.edited = edit ? new ArmView(simE.querySelector('canvas'), scene, scene.camera) : null;
  unlinkCameras = linkCameras(views.original, views.edited);
  simE.querySelector('.empty').hidden = !!edit;

  const seeds = edit ? edit.seeds : FALLBACK_SEEDS;
  const seedSel = $('pick-seed');
  seedSel.replaceChildren(...seeds.map((s) => el('option', { value: String(s), text: String(s) })));
  state.seed = seeds[0];

  buildTable();
  buildPanel();
  if (state.mode === 'real') { simStale = true; showRealNetwork(); } else runEpisode();
}

// ------------------------------------------------------------------ runs

function payloadValues() {
  const out = {};
  for (const r of rows) {
    const v = state.values[r.key];
    if (r.key.startsWith('op:') || Math.abs(v - identityOf(r.card.slider.op)) > 1e-12) out[r.key] = v;
  }
  return out;
}

function setSimState(which, text) {
  const s = $(`sim-${which}`).querySelector('.state');
  s.hidden = !text;
  s.textContent = text || '';
}

function readout(which, run) {
  const r = $(`sim-${which}`).querySelector('.read');
  r.textContent = run ? run.readout.text : '';
  r.classList.toggle('bad', !!run && run.outcome !== 'success');
}

async function runEpisode({ undo = false, values = null } = {}) {
  const id = ++state.requestId;
  const token = loadToken;
  if (edit) setSimState('edited', 're-running…');
  if (!state.runs.original) setSimState('original', 'running…');
  let r;
  try {
    r = await api('/api/run', { task: state.task, group: state.group, edit: state.edit, seed: state.seed,
      values: values || payloadValues(), request_id: id, undo });
  } catch (err) {
    if (id === state.requestId && token === loadToken) {
      setSimState(edit ? 'edited' : 'original', `run failed: ${err.message}`);
    }
    return null;
  }
  if (r.request_id !== state.requestId || token !== loadToken) return null;   // a newer request owns the view
  state.runs = { original: r.original, edited: r.edited };
  for (const k of ['original', 'edited']) if (views[k] && r[k]) views[k].setColors(r[k].geom_rgba);
  setSimState('original', null);
  setSimState('edited', null);
  readout('original', r.original);
  readout('edited', r.edited);
  $('banner').hidden = undo || !r.unmeasured_combination;
  drawTimeline();
  drawTraces();
  state.step = 0;
  endHold = 0;
  setPlaying(true);
  drawStep();
  return r;
}

function scheduleRun() {
  clearTimeout(debounce);
  if (state.mode === 'real') { simStale = true; showRealNetwork(); return; }   // replayed when Sim is shown again
  if (edit) setSimState('edited', 're-running…');
  state.requestId++;                     // the episode in flight is stale from now on
  debounce = setTimeout(() => runEpisode(), DEBOUNCE_MS);
}

// ------------------------------------------------------------------ playback

function totalSteps() {
  const { original, edited } = state.runs;
  return Math.max(original ? original.steps : 0, edited ? edited.steps : 0);
}

const phaseRun = () => state.runs.edited || state.runs.original;

function segments(phases) {
  const out = [];
  phases.forEach((p, i) => {
    const last = out[out.length - 1];
    if (last && last.phase === p) last.end = i + 1;
    else out.push({ phase: p, start: i, end: i + 1 });
  });
  return out;
}

function drawTimeline() {
  const track = $('track');
  track.querySelectorAll('.phase').forEach((p) => p.remove());
  const run = phaseRun(), n = totalSteps();
  if (!run || !n) return;
  for (const s of segments(run.phase)) {
    const d = el('div', { class: 'phase', text: PHASE_LABEL[s.phase] || s.phase, title: s.phase });
    d.style.left = `${(s.start / n) * 100}%`;
    d.style.width = `${((s.end - s.start) / n) * 100}%`;
    d.style.background = PHASE_COLOR[s.phase] || '#8b97a1';
    track.insertBefore(d, $('head'));
  }
}

function poseAt(run, step) {
  const s = Math.min(step, run.steps - 1), i = Math.floor(s);
  return interpolatePoses(run.poses[i], run.poses[i + 1], s - i);
}

function drawStep() {
  const n = totalSteps();
  if (!n) return;
  for (const k of ['original', 'edited']) {
    const run = state.runs[k];
    if (run && views[k]) views[k].setPose(poseAt(run, state.step));
  }
  const frac = n > 1 ? state.step / (n - 1) : 0;
  $('head').style.left = `${frac * 100}%`;
  for (const r of rows) if (r.now) r.now.style.left = `${frac * 100}%`;
  const i = Math.min(Math.round(state.step), n - 1);
  const run = phaseRun();
  const ph = run && run.phase[Math.min(i, run.steps - 1)];
  $('stepno').textContent = `step ${i + 1} / ${n}${ph ? ` · ${ph}` : ''}`;
}

function setPlaying(p) {
  state.playing = p;
  $('play').textContent = p ? '❚❚' : '▶';
  $('play').setAttribute('aria-label', p ? 'Pause' : 'Play');
  lastFrame = null;
}

function frame(t) {
  const n = totalSteps();
  if (state.playing && n) {
    const dt = lastFrame == null ? 0 : Math.min(0.1, (t - lastFrame) / 1000);
    if (state.step >= n - 1) {
      endHold += dt;
      if (endHold >= END_HOLD_SECONDS) { state.step = 0; endHold = 0; }
    } else {
      state.step = Math.min(n - 1, state.step + dt * STEPS_PER_SECOND * SPEEDS[speedIx]);
    }
    drawStep();
  }
  lastFrame = state.playing ? t : null;
  requestAnimationFrame(frame);
}

function bindTransport() {
  $('play').addEventListener('click', () => {
    if (!state.playing && state.step >= totalSteps() - 1) state.step = 0;
    endHold = 0;
    setPlaying(!state.playing);
  });
  $('speed').addEventListener('click', () => {
    speedIx = (speedIx + 1) % SPEEDS.length;
    $('speed').textContent = `${SPEEDS[speedIx]}×`;
  });
  $('pick-seed').addEventListener('change', (ev) => {
    state.seed = Number(ev.target.value);
    runEpisode();
  });
  const track = $('track');
  let dragging = false;
  const scrub = (ev) => {
    const n = totalSteps();
    if (!n) return;
    const b = track.getBoundingClientRect();
    const f = Math.min(1, Math.max(0, (ev.clientX - b.left) / b.width));
    state.step = f * (n - 1);
    endHold = 0;
    drawStep();
  };
  track.addEventListener('pointerdown', (ev) => {
    dragging = true;
    track.setPointerCapture(ev.pointerId);
    setPlaying(false);
    scrub(ev);
  });
  track.addEventListener('pointermove', (ev) => { if (dragging) scrub(ev); });
  const stop = () => { dragging = false; };
  track.addEventListener('pointerup', stop);
  track.addEventListener('pointercancel', stop);
  document.addEventListener('keydown', (ev) => {
    if (ev.target.closest && ev.target.closest('input, select, button, textarea')) return;
    if (ev.code === 'Space') { ev.preventDefault(); $('play').click(); }
  });
}

// ------------------------------------------------------------------ table

function buildTable() {
  const card = $('table-card'), tbody = $('cards').querySelector('tbody');
  tbody.replaceChildren();
  rows = [];
  state.values = {};
  savedValues = {};
  card.hidden = !edit;
  $('lower').classList.toggle('single', !edit);
  if (!edit) return;
  $('table-title').textContent = `Neurons and directions behind ${state.group}`;

  for (const c of edit.cards) {
    const s = c.slider, key = keyOf(s);
    savedValues[key] = s.value;                    // the edit's value: marked by the tick
    state.values[key] = identityOf(s.op);          // start at the original network: both arms match
    const range = (s.max - s.min) || 1;
    const pct = (v) => `${((v - s.min) / range) * 100}%`;

    const rail = el('div', { class: 'rail' });
    if (s.safe) {
      const band = el('div', { class: 'safe', title: `measured safe: ${endText(s, s.safe[0])} … ${endText(s, s.safe[1])}` });
      band.style.left = pct(Math.max(s.min, s.safe[0]));
      band.style.width = `${((Math.min(s.max, s.safe[1]) - Math.max(s.min, s.safe[0])) / range) * 100}%`;
      rail.append(band);
    }
    const tick = el('div', { class: 'saved', title: `the edit's value: ${valueText(s, s.value)}` });
    tick.style.left = pct(s.value);
    rail.append(tick);
    const input = el('input', { type: 'range', min: String(s.min), max: String(s.max),
      step: String(range / 500), 'aria-label': `Adjust ${c.id}` });
    input.value = String(state.values[key]);
    const v = el('span', { class: 'v' });
    const sl = el('div', { class: 'sl' }, el('div', { class: 'wrap' }, rail, input),
      el('div', { class: 'val' }, el('span', { text: endText(s, s.min) }), v, el('span', { text: endText(s, s.max) })));

    const trace = el('div', { class: 'trace' });
    const svg = svgEl('svg', { viewBox: `0 0 ${TRACE_W} ${TRACE_H}`, preserveAspectRatio: 'none' });
    const now = el('div', { class: 'now' });
    trace.append(svg, now);

    const tr = el('tr', { class: c.is_edit_handle ? 'handle' : '' },
      el('td', { class: 'name', text: c.name || c.id, title: `${c.kind}, layer ${c.layer}` }),
      el('td', { class: 'role', text: c.what_it_does || '—' }),
      el('td', { class: 'rule', text: c.fires_when || '—' }),
      el('td', {}, trace),
      testSetNode(c.test_set),
      el('td', {}, sl));
    tbody.append(tr);

    const row = { card: c, key, input, sl, v, now, svg };
    rows.push(row);
    showValue(row);
    input.addEventListener('input', () => {
      state.values[key] = Number(input.value);
      showValue(row);
      scheduleRun();
    });
    input.addEventListener('change', () => measure());
  }
}

function showValue(row) {
  const val = state.values[row.key], s = row.card.slider;
  row.v.textContent = valueText(s, val);
  const out = outOfSafe(s, val);
  row.sl.classList.toggle('out', out);
  row.sl.title = out ? 'outside the measured safe range' : '';
}

function setValues(values) {
  for (const r of rows) {
    state.values[r.key] = values[r.key];
    r.input.value = String(values[r.key]);
    showValue(r);
  }
  if (state.mode === 'real') showRealNetwork();
}

function drawTraces() {
  const run = state.runs.edited || state.runs.original;
  const n = totalSteps();
  for (const r of rows) {
    r.svg.replaceChildren();
    if (!run || !n) continue;
    const x = (i) => (n > 1 ? (i / (n - 1)) * TRACE_W : 0);
    for (const s of segments(run.phase)) {
      r.svg.append(svgEl('rect', { x: x(s.start), y: 0, width: Math.max(0, x(s.end) - x(s.start)), height: TRACE_H,
        fill: PHASE_TINT[s.phase] || '#f3f5f6' }));
    }
    const a = (run.activity || {})[r.card.id];
    if (!a || !a.length) continue;
    const finite = a.filter((y) => Number.isFinite(y));
    const lo = Math.min(...finite), hi = Math.max(...finite);
    const span = hi - lo > 1e-9 ? hi - lo : 0;
    const pts = a.map((y, i) => {
      const t = span && Number.isFinite(y) ? (y - lo) / span : 0;   // per card, normalized to [0, 1]
      return `${x(i).toFixed(1)},${(TRACE_H - 1.5 - t * (TRACE_H - 3)).toFixed(1)}`;
    });
    r.svg.append(svgEl('polyline', { points: pts.join(' '), fill: 'none', stroke: '#1d2329', 'stroke-width': 1.3,
      'stroke-linejoin': 'round', 'vector-effect': 'non-scaling-stroke' }));
  }
}

// ------------------------------------------------------------------ checklist

const CK_MARK = { passed: '✓', failed: '✗', forced: '!', skipped: '–', pending: '·', running: '›' };
const CK_NOTE = { forced: 'continued past a failed check', failed: 'a check failed', skipped: 'not applicable', pending: 'not done yet',
  running: 'in progress' };

// The one place a checklist is drawn (the side panel here, the live agent view later): steps as from /api/history.
function renderChecklist(container, steps) {
  container.replaceChildren(...steps.map((s) => {
    const summary = [s.summary, s.state === 'passed' ? '' : CK_NOTE[s.state]].filter((t) => t).join('; ');
    const row = el('div', { class: `ck ${s.state}` },
      el('span', { class: 'mark', text: CK_MARK[s.state] || '·', title: s.state }),
      el('span', { class: 'what', text: s.label }));
    if (summary) row.append(el('span', { class: 'sum', text: summary }));
    if (s.approval) row.append(el('span', { class: 'appr',
      text: s.approval === 'user' ? 'approved by you' : 'approval assumed (unattended run)' }));
    return row;
  }));
}

let howToken = 0;
async function loadChecklist() {
  const body = $('how-body'), token = ++howToken;
  body.replaceChildren();
  if (!edit || !state.group) return;
  try {
    const r = await api(`/api/history/${state.task}/${state.group}`);
    if (token === howToken) renderChecklist(body, r.steps);
  } catch (e) {
    if (token === howToken) body.replaceChildren(el('span', { class: 'mut', text: 'No record of the steps for this group.' }));
  }
}

// ------------------------------------------------------------------ panel

function buildPanel() {
  $('panel-empty').hidden = !!edit;
  $('panel-body').hidden = !edit;
  if (!edit) return;
  $('request').textContent = `“${edit.request}”`;
  $('steps').replaceChildren(...edit.explanation.steps.filter((s) => s).map((s, i) =>
    el('div', { class: 'step' }, el('span', { class: 'n', text: String(i + 1) }), el('span', { text: s }))));
  $('in-network').textContent = edit.explanation.in_network || '';
  showSavedMeasure();
  $('notes').replaceChildren(...(edit.notes || []).map((n) => el('p', { text: n })));
  loadChecklist();
}

function showSavedMeasure() {
  const m = $('measured');
  m.classList.remove('pending');
  m.textContent = edit && edit.measured && edit.measured.label
    ? `The edit (sliders at the tick marks), ${edit.measured.label}` : 'not yet measured';
}

// One batch at a time from this page (each is all validation episodes on the server: 30 stacking, 60 sorting): a slider released while a batch
// runs waits for it, and only the latest values are measured next.
let batchBusy = null;
async function measure() {
  if (!edit) return;
  const token = ++batchToken;
  const m = $('measured');
  m.classList.add('pending');
  m.textContent = 'not yet measured… running the validation episodes';
  while (batchBusy) {
    await batchBusy;
    if (token !== batchToken) return;
  }
  let done;
  batchBusy = new Promise((r) => { done = r; });
  try {
    await measureNow(token, m);
  } finally {
    batchBusy = null;
    done();
  }
}

async function measureNow(token, m) {
  const loadTokenAt = loadToken;
  try {
    const { job } = await api('/api/batch', { task: state.task, group: state.group, edit: state.edit,
      values: payloadValues() });
    let j;
    for (;;) {   // waits out a stale job too, so the next one never runs alongside it
      await sleep(1000);
      if (loadTokenAt !== loadToken) return;
      j = await api(`/api/job/${job}`);
      if (j.state !== 'running') break;
    }
    if (token !== batchToken) return;
    m.classList.remove('pending');
    if (j.state !== 'done') { m.textContent = `not measured: ${j.error || 'the batch failed'}`; return; }
    const res = j.result, counts = res.outcomes || {};
    const placed = counts.success || 0;
    const missed = Object.entries(counts).filter(([o]) => o !== 'success').map(([o, k]) => `${k} ${o}`).join(', ');
    const unit = READOUT_UNIT[state.task] || '';
    const where = res.mean_y != null ? `${signed(res.mean, 2)}, ${signed(res.mean_y, 2)}` : signed(res.mean, 2);
    m.textContent = res.mean == null
      ? `this dashboard, edited arm: no episode ended in success (${missed})`
      : `this dashboard, edited arm lands: ${where} ${unit}, mean of ${placed} episodes` +
        (placed < res.n ? ` (${missed} of ${res.n})` : '');
  } catch (err) {
    if (token === batchToken) { m.classList.remove('pending'); m.textContent = `not measured: ${err.message}`; }
  }
}

function status(...nodes) {
  $('status').replaceChildren(...nodes, ...(savedLine && !nodes.includes(savedLine) ? [savedLine] : []));
}

function bindPanel() {
  $('reset').addEventListener('click', () => {
    clearTimeout(debounce);
    batchToken++;
    setValues(savedValues);
    showSavedMeasure();
    status();
    runEpisode();
  });

  $('undo').addEventListener('click', async () => {
    clearTimeout(debounce);
    const before = payloadValues();           // the edit being undone
    const identity = Object.fromEntries(rows.map((r) => [r.key, identityOf(r.card.slider.op)]));
    setValues(identity);
    status(el('p', { class: 'mut', text: 'Removing the edit and checking the weights…' }));
    const r = await runEpisode({ undo: true, values: before });
    if (!r) return;
    const same = r.weights_identical;
    status(el('p', { text: 'Edit removed: the edited arm now runs the original network.' }),
      el('p', {}, 'weights identical to the original: ',
        el('b', { class: same ? 'ok' : 'no', text: same ? 'yes' : 'no' })));
    measure();
  });

  $('save').addEventListener('click', async () => {
    const name = window.prompt('Name for the new model (lowercase letters, digits, - and _):', `${state.edit}_custom`);
    if (name == null) return;
    if (!NAME_RE.test(name)) {
      status(el('p', { class: 'no', text: `"${name}" is not a valid name: use 1-40 lowercase letters, digits, - or _.` }));
      return;
    }
    status(el('p', { class: 'mut', text: `Saving ${name}…` }));
    $('save').disabled = true;
    try {
      const r = await api('/api/save', { task: state.task, group: state.group, edit: state.edit,
        values: payloadValues(), name });
      savedName = name;
      verifyToken++;
      savedStatus = el('span', { class: 'mut', text: r.status });
      savedLine = el('p', { title: r.path }, 'Saved as ', el('span', { class: 'name', text: name }), ' · ', savedStatus);
      status(savedLine);
      $('verify').hidden = false;
      $('verify').disabled = false;
    } catch (err) {
      status(el('p', { class: 'no', text: err.status === 409
        ? `A saved model named "${name}" already exists; nothing was overwritten. Choose another name.`
        : `Not saved: ${err.message}` }));
    } finally {
      $('save').disabled = false;
    }
  });

  $('verify').addEventListener('click', async () => {
    if (!savedName) return;
    const name = savedName, token = ++verifyToken;
    $('verify').disabled = true;
    const line = el('p', { class: 'mut' });
    status(line);
    const t0 = Date.now();
    const tick = () => {
      const s = Math.round((Date.now() - t0) / 1000);
      line.textContent = `Verifying ${name}… ${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')} ` +
        '(the full edit-check; takes minutes)';
    };
    tick();
    try {
      const { job } = await api('/api/verify', { name });
      let j;
      for (;;) {
        await sleep(2000);
        if (token !== verifyToken) return;
        tick();
        j = await api(`/api/job/${job}`);
        if (j.state !== 'running') break;
      }
      if (token !== verifyToken) return;
      const res = j.result || {};
      const nodes = [];
      if (j.state !== 'done') {
        nodes.push(el('p', { class: 'no', text: `Verification could not run: ${j.error}` }));
      } else if (res.status === 'verified' || res.status === 'failed') {
        savedStatus.textContent = res.status;
        savedStatus.className = res.status === 'verified' ? 'ok' : 'no';
        if ((res.failed_checks || []).length) {
          nodes.push(el('p', { class: 'no', text: 'Failed checks:' }));
          nodes.push(el('ul', {}, ...res.failed_checks.map((f) => el('li', { text: f }))));
        }
      } else {
        const last = String(res.log || '').trim().split('\n').pop();
        nodes.push(el('p', { class: 'no', text: `Verification could not run${last ? `: ${last}` : ''}` }));
      }
      status(...nodes);
    } catch (err) {
      if (token === verifyToken) line.textContent = `Verification request failed: ${err.message}`;
    } finally {
      if (token === verifyToken) $('verify').disabled = false;
    }
  });
}

// ------------------------------------------------------------------ Real tab: the physical arm (sorting networks)

let simStale = false;          // sliders moved while the Real tab was shown: the sim arms replay on return
let realTimer = null, realCamTime = null;
const REAL_STATE_CLASS = { idle: '', homing: 'running', running: 'running', opening: 'running', paused: 'waiting', error: 'failed' };
const OUTCOME_TEXT = {
  success: 'released over the bin for its colour', wrong_bin: "released over the other colour's bin",
  dropped: 'released outside both bins', timeout: 'never let go (timed out)', paused: 'paused before release',
  stopped: 'stopped',
};

function setMode(m) {
  state.mode = m;
  for (const [id, on] of [['mode-sim', m === 'sim'], ['mode-real', m === 'real']]) {
    $(id).classList.toggle('on', on);
    $(id).setAttribute('aria-selected', String(on));
  }
  const real = m === 'real';
  document.querySelector('.sims').hidden = real;
  document.querySelector('.transport').hidden = real;
  $('real').hidden = !real;
  if (real) {
    setPlaying(false);
    showRealNetwork();
    pollReal();
  } else {
    clearTimeout(realTimer);
    realTimer = null;
    if (simStale && state.task) { simStale = false; runEpisode(); }
  }
}

function changedRows() {
  return rows.filter((r) => Math.abs(state.values[r.key] - identityOf(r.card.slider.op)) > 1e-12);
}

// Which network the Run button sends to the arm, and any warning about it.
function showRealNetwork() {
  const net = $('real-net');
  net.replaceChildren();
  const atSaved = rows.length && rows.every((r) => Math.abs(state.values[r.key] - savedValues[r.key]) <= 1e-12);
  const changed = changedRows();
  if (!edit || !changed.length) {
    net.append('Runs: ', el('b', { text: 'the original network' }),
      edit ? el('span', { class: 'mut', text: ' (every slider at the original; "Set to the edit" applies it)' }) : '');
  } else if (atSaved) {
    net.append('Runs: the edit ', el('span', { class: 'name', text: state.edit }), ' as saved');
  } else {
    net.append('Runs: ', el('span', { class: 'name', text: state.edit }), ' with the sliders as set ',
      el('span', { class: 'mut', text: `(${changed.map((r) => `${r.card.name || r.card.id} ${valueText(r.card.slider, state.values[r.key])}`).join(', ')})` }));
  }
  const warn = [];
  const out = rows.filter((r) => outOfSafe(r.card.slider, state.values[r.key]));
  if (out.length) warn.push(`Outside the measured safe range: ${out.map((r) => r.card.name || r.card.id).join(', ')}. Check it in Sim first.`);
  if (edit && !atSaved && changed.length > 1) warn.push("This combination hasn't been measured: each safe band was measured with one change alone.");
  $('real-warn').hidden = !warn.length;
  $('real-warn').textContent = warn.join(' ');
}

function fact(dt, dd, cls = '') {
  return el('div', {}, el('dt', { text: dt }), el('dd', { class: cls, text: dd }));
}

function renderReal(s) {
  $('real-port').textContent = s.port || '';
  const tag = $('real-state');
  tag.textContent = s.state;
  tag.className = `state-tag ${REAL_STATE_CLASS[s.state] || ''}`;
  const msg = $('real-msg');
  msg.textContent = s.available ? s.message : `Real arm not available: ${s.why}`;
  msg.classList.toggle('no', !s.available || s.state === 'error');
  const busy = !!s.busy;
  $('real-home').disabled = busy || !s.available;
  $('real-run').disabled = busy || !s.available;
  $('real-open').disabled = busy || !s.available;
  $('real-stop').disabled = !busy;
  if (s.block) {
    $('real-where').textContent = `Put the block in the taped pick-up zone: on the centre line, ` +
      `${s.block.out_cm.toFixed(1)} cm out from the base's front face. Keep hands clear while it moves; Stop freezes it.`;
  }
  const L = s.live;
  $('real-step').textContent = L ? `step ${L.step}` : '';
  $('real-live').replaceChildren(...(L ? [
    fact('Gripper', `${Math.abs(L.grip_L).toFixed(1)} cm ${L.grip_L >= 0 ? 'left' : 'right'}, ${L.grip_out.toFixed(1)} cm out from the base`),
    fact('Height', `${L.grip_z.toFixed(1)} cm`),
    fact('Holding', L.holding ? 'yes' : 'no'),
    fact('Joints (°)', L.joints_deg.map((v) => v.toFixed(0)).join('  ')),
  ] : [fact('—', 'nothing has moved yet', 'mut')]));
  const R = s.result;
  if (R) {
    const items = [fact('Outcome', `${R.colour} block: ${OUTCOME_TEXT[R.outcome] || R.outcome}`, R.outcome === 'success' ? 'ok' : '')];
    if (R.release) {
      items.push(fact(R.outcome === 'paused' ? 'Paused at' : 'Let go at',
        `${Math.abs(R.release.L).toFixed(1)} cm ${R.release.L >= 0 ? 'left' : 'right'}, ${R.release.out_cm.toFixed(1)} cm out from the base`));
      items.push(fact('Height', `${R.release.z_cm.toFixed(1)} cm (grip point)`));
    }
    items.push(fact('Steps', String(R.steps)));
    if (s.network) items.push(fact('Network', s.network.edit ? `${s.network.edit}${Object.keys(s.network.values || {}).length ? ' (sliders as set)' : ''}` : 'original'));
    $('real-result').replaceChildren(...items);
  }
  if (s.camera_time && s.camera_time !== realCamTime) {
    realCamTime = s.camera_time;
    $('real-cam').src = `/api/real/camera.jpg?t=${s.camera_time}`;
    $('real-cam').hidden = false;
    $('real-cam-none').hidden = true;
    $('real-cam-time').textContent = new Date(s.camera_time * 1000).toLocaleTimeString();
  } else if (!s.camera_time && s.camera_error) {
    $('real-cam-none').textContent = s.camera_error;
  }
}

async function pollReal() {
  clearTimeout(realTimer);
  if (state.mode !== 'real' || !viewerShown()) { realTimer = null; return; }
  let s = null;
  try {
    s = await api('/api/real/status');
    renderReal(s);
  } catch (err) {
    $('real-msg').textContent = `server not reachable: ${err.message}`;
  }
  realTimer = setTimeout(pollReal, s && s.busy ? 300 : 1500);
}

async function realAction(path, body) {
  try {
    renderReal(await api(path, body));
  } catch (err) {
    $('real-msg').textContent = err.message;
    $('real-msg').classList.add('no');
  }
  pollReal();
}

function bindReal() {
  $('mode-sim').addEventListener('click', () => setMode('sim'));
  $('mode-real').addEventListener('click', () => setMode('real'));
  $('real-home').addEventListener('click', () => realAction('/api/real/home', {}));
  $('real-open').addEventListener('click', () => realAction('/api/real/open', {}));
  $('real-stop').addEventListener('click', () => realAction('/api/real/stop', {}));
  $('real-run').addEventListener('click', () => realAction('/api/real/run', {
    task: state.task, group: state.group, edit: state.edit, values: payloadValues(),
    color: $('real-color').value, slow: Number($('real-slow').value), pause_before_release: $('real-pause').checked,
  }));
}

// ------------------------------------------------------------------ views: home (saved networks), viewer, New request (agent.js)

const viewerShown = () => !$('main-view').hidden;
const VERDICT = { true: ['passed', 'passed'], false: ['failed', 'failed'], null: ['not checked', 'unchecked'] };

function viewHash(task, group, name) {
  const parts = [task, ...(group && name ? [group, name] : [])].map(encodeURIComponent);
  return `view/${parts.join('/')}`;
}

// The address of what the page shows. push=false replaces the current entry (a corrected or legacy address).
function setAddress(h, push = true) {
  if (location.hash.slice(1) === h) return;
  try { history[push ? 'pushState' : 'replaceState'](null, '', `#${h}`); } catch { /* sandboxed */ }
}

function setTab(which) {
  for (const [id, on] of [['tab-saved', which === 'saved'], ['tab-new', which === 'new']]) {
    $(id).classList.toggle('on', on);
    if (on) $(id).setAttribute('aria-current', 'page'); else $(id).removeAttribute('aria-current');
  }
}

// A short description from the edit's own request text: its first sentence (up to any parenthesis), at most ~60
// characters, cut at a word, with an ellipsis when shortened. Never anything the request does not say.
function shortRequest(text) {
  const t = String(text || '').trim();
  if (!t) return '';
  const m = /^(.+?)(?:[.!?](?=\s|$)|\s\()/.exec(t);
  let s = m ? m[1].trim() : t;
  if (s.length > 60) s = s.slice(0, 61).replace(/\s+\S*$/, '').replace(/[\s,;:–-]+$/, '');
  return s.length < t.replace(/[.!?]$/, '').length ? `${s}…` : s;
}

function renderHome() {
  const list = $('home-list');
  if (!tasks.length) { list.replaceChildren(el('div', { class: 'net-none', text: 'No saved networks.' })); return; }
  list.replaceChildren(...tasks.map((t) => {
    const head = el('div', { class: 'net-head' },
      el('span', { class: 'label', text: t.label }),
      el('span', { class: 'name', text: t.network || 'network file unknown' }));
    if (t.agent_run) head.append(el('span', { class: 'by', text: 'made by the agent', title: `agent run ${t.agent_run}` }));
    const block = el('section', { class: 'net', 'data-task': t.task }, head);
    if (!t.edits.length) {
      head.append(el('span', { class: 'sp' }), el('a', { href: `#${viewHash(t.task)}`, text: 'open original' }));
      block.append(el('div', { class: 'net-none', text: 'no edit yet' }));
      return block;
    }
    block.append(el('div', { class: 'net-edits' }, ...t.edits.map((e) => {
      const [word, cls] = VERDICT[e.passed === true || e.passed === false ? e.passed : null];
      const desc = shortRequest(e.request);
      return el('a', { class: 'erow', href: `#${viewHash(t.task, e.group, e.edit)}`, title: e.request || '' },
        el('span', { class: 'ename', text: e.edit }),
        el('span', { class: desc ? 'edesc' : 'edesc mut', text: desc || 'no request text' }),
        el('span', { class: `verdict ${cls}`, text: word }));
    })));
    return block;
  }));
}

async function refreshTasks() {
  tasks = await api('/api/tasks');
  fillTaskPicker();
  renderHome();
}

// The home screen: one block per saved network. Re-reads /api/tasks so a network the agent just made is listed.
function showHome({ address = true } = {}) {
  clearTimeout(debounce);
  setPlaying(false);                     // returning home pauses the arms
  $('new-request').hidden = true;
  $('main-view').hidden = true;
  $('home').hidden = false;
  setTab('saved');
  $('crumb').replaceChildren();
  if (address) setAddress('saved');
  window.dispatchEvent(new Event('armlens:main'));
  refreshTasks().catch((err) => { if (!tasks.length) $('home-list').textContent = `server not reachable: ${err.message}`; });
}

// The 3D viewer on one network and edit (group/name null: the original network only). The arms load only here.
function showViewer(task, group, name) {
  const wasShown = viewerShown();
  $('new-request').hidden = true;
  $('home').hidden = true;
  $('main-view').hidden = false;
  setTab('saved');
  window.dispatchEvent(new Event('armlens:main'));
  if (state.mode === 'real') pollReal();
  $('pick-task').value = task;
  const same = state.task === task && state.group === (group || null) && state.edit === (name || null) && views.original;
  if (same) {                            // the edit already loaded: show it as it was and play again
    setCrumb();
    fillEditPicker(task, group, name);
    if (!wasShown && state.runs.original) setPlaying(true);
    return;
  }
  loadTask(task, group, name);
}

// Shows the view for an address the page owns (#saved, #view/..., a bare legacy #<task>).
// An empty address, #new-request and #run-<id> belong to agent.js (the page opens on New request).
function route() {
  const h = location.hash.slice(1);
  if (!h || /^(new-request|run-)/.test(h)) {   // agent.js shows that view (the page opens on it); the arms stop meanwhile
    clearTimeout(debounce);
    setPlaying(false);
    return;
  }
  if (h === 'saved') { showHome({ address: false }); return; }
  const m = /^view\/(.+)$/.exec(h);
  const parts = (m ? m[1] : h).split('/').map((x) => { try { return decodeURIComponent(x); } catch { return x; } });
  const t = tasks.find((x) => x.task === parts[0]);
  if (!t) { setAddress('saved', false); showHome({ address: false }); return; }
  let [g, n] = parts.length === 3 ? [parts[1], parts[2]] : [null, null];
  const known = !!g && t.edits.some((e) => e.group === g && e.edit === n);
  if (!known && (g || !m)) [g, n] = firstEdit(t.task);   // an unknown edit, or a legacy #<task>: its first edit
  setAddress(viewHash(t.task, g, n), false);
  showViewer(t.task, g, n);
}

function fillTaskPicker() {
  const sel = $('pick-task'), cur = sel.value;
  sel.replaceChildren(...tasks.map((t) => el('option', { value: t.task, text: t.label })));
  if (tasks.some((t) => t.task === cur)) sel.value = cur;
}

function firstEdit(task) {
  const e = editsOf(task)[0];
  return [e ? e.group : null, e ? e.edit : null];
}

// Back to the saved networks (the home screen). Used by agent.js.
function showMain() { showHome(); }

// From the agent's run view: this saved network and edit, in the viewer. Re-reads /api/tasks first so a
// network the agent just made is listed. Rejects when the server does not list it.
async function openEdit(task, group, name) {
  await refreshTasks();
  const t = tasks.find((x) => x.task === task);
  if (!t) throw new Error(`${task} is not listed under Saved networks yet`);
  const known = t.edits.some((e) => e.group === group && e.edit === name);
  const [g, n] = known ? [group, name] : firstEdit(task);
  setAddress(viewHash(task, g, n));
  showViewer(task, g, n);
}

window.armlens = Object.assign(window.armlens || {}, { renderChecklist, showMain, openEdit, setTab });

// ------------------------------------------------------------------ start

async function main() {
  bindTransport();
  bindPanel();
  bindReal();
  requestAnimationFrame(frame);
  $('pick-task').addEventListener('change', (ev) => {
    const [g, n] = firstEdit(ev.target.value);
    setAddress(viewHash(ev.target.value, g, n));
    showViewer(ev.target.value, g, n);
  });
  $('pick-edit').addEventListener('change', (ev) => {
    const [g, n] = ev.target.value.split('/');
    setAddress(viewHash(state.task, g, n));
    showViewer(state.task, g, n);
  });
  // Links (home rows, the back link, the tabs) and the browser's back/forward change the address.
  window.addEventListener('hashchange', () => { if (tasks.length) route(); });
  try {
    tasks = await api('/api/tasks');
  } catch (err) {
    $('home-list').textContent = `server not reachable: ${err.message}`;
    return;
  }
  fillTaskPicker();
  renderHome();
  route();
}

main();
