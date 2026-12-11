// The New request view: launch Claude Code with the arm-edit-agent skill on a network, follow its run as a checklist,
// answer its approval questions. Loaded after app.js; uses window.armlens (renderChecklist, openEdit, setTab).
// Everything shown comes from the server (/api/agent/...): the run's records, the agent's own messages.

const POLL_MS = 2000;
const ACTIVE = new Set(['starting', 'running', 'waiting']);
const STATE_TEXT = {
  starting: 'starting', running: 'running', waiting: 'waiting for you', done: 'done', stopped: 'stopped',
  failed: 'failed', interrupted: 'interrupted',
};
const QUESTION_TITLE = { group: 'Confirm the behavior group', plan: 'Approve the edit plan' };
const ACTION_KIND = { text: 'message', command: 'command', result: 'result' };

const $ = (id) => document.getElementById(id);
const lens = () => window.armlens || {};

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

async function api(path, body, raw = false) {
  const init = body === undefined ? {} : raw ? { method: 'POST', body }
    : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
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

function setHash(h) {
  try { history.replaceState(null, '', `#${h}`); } catch { /* sandboxed */ }
}

// ------------------------------------------------------------------ time

const parseTime = (t) => { const v = t ? Date.parse(t) : NaN; return Number.isFinite(v) ? v : null; };

function clock(ms) {
  const s = Math.max(0, Math.round(ms / 1000));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  const mm = h ? String(m).padStart(2, '0') : String(m);
  return `${h ? `${h}:` : ''}${mm}:${String(r).padStart(2, '0')}`;
}

function timeOfDay(t) {
  const v = parseTime(t);
  return v == null ? '' : new Date(v).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false });
}

function started(t) {
  const v = parseTime(t);
  if (v == null) return '';
  const d = new Date(v), today = new Date();
  const hm = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
  return d.toDateString() === today.toDateString() ? hm
    : `${d.toLocaleDateString([], { month: 'short', day: 'numeric' })}, ${hm}`;
}

// ------------------------------------------------------------------ module state

let options = null;              // /api/agent/options
let optionsLoading = null;
let lastPrefill = '';            // the environment description last put into an empty "What it does"
let current = null;             // id of the run shown
let view = null;                 // its last /api/agent/<id>
let pollTimer = null, tickTimer = null, pollToken = 0;
let questionKey = null, actionsShown = -1;
let open = false;
let lastState = null, actionInFlight = false;   // the shown run's state at the previous poll: a change clears the message line

const envLabel = (id) => ((options && options.environments.find((e) => e.id === id)) || { label: id }).label;

function stopPolling() {
  pollToken++;
  clearTimeout(pollTimer);
  clearInterval(tickTimer);
  pollTimer = tickTimer = null;
}

const FORM_SUB = [...$('nr-sub').childNodes].map((n) => n.cloneNode(true));   // the form's line, as in index.html

function showView() {
  open = true;
  $('main-view').hidden = true;
  $('home').hidden = true;
  $('new-request').hidden = false;
  $('crumb').replaceChildren();          // the active tab says where you are
  if (lens().setTab) lens().setTab('new');
}

// The heading over the form or the run: one place that names the screen.
function setHeading(title, sub, runMode) {
  $('nr-title').textContent = title;
  $('nr-sub').replaceChildren(...(sub || FORM_SUB.map((n) => n.cloneNode(true))));
  $('nr-new').hidden = !runMode;
}

// ------------------------------------------------------------------ form

function loadOptions() {
  if (!optionsLoading) {
    optionsLoading = api('/api/agent/options').then((o) => { options = o; fillForm(); return o; })
      .catch((err) => { optionsLoading = null; formError(`Could not load the networks: ${err.message}`); throw err; });
  }
  return optionsLoading;
}

function fillForm() {
  const net = $('nr-network');
  const uploaded = [...net.querySelectorAll('option[value^="upload:"]')];   // keep networks uploaded earlier
  const was = net.value;
  net.replaceChildren(...options.networks.map((n) => el('option', { value: `models:${n}`, text: n })), ...uploaded);
  if (was && [...net.options].some((o) => o.value === was)) net.value = was;
  const env = $('nr-environment');
  env.replaceChildren(...options.environments.map((e) => el('option', { value: e.id, text: e.label })));
  prefillDescription();
}

function prefillDescription() {
  const d = $('nr-description');
  const e = options && options.environments.find((x) => x.id === $('nr-environment').value);
  if (!e) return;
  if (!d.value.trim() || d.value === lastPrefill) {
    d.value = e.description || '';
    lastPrefill = d.value;
  }
}

function formError(text) {
  $('nr-error').textContent = text || '';
}

async function upload(file) {
  const state = $('nr-upload-state'), net = $('nr-network'), btn = $('nr-upload-btn');
  state.textContent = `Uploading ${file.name}…`;
  state.hidden = false;
  $('nr-network-hint').hidden = true;
  net.disabled = btn.disabled = true;
  try {
    const fd = new FormData();
    fd.append('file', file);
    const r = await api('/api/agent/upload', fd, true);
    const o = el('option', { value: `upload:${r.upload_id}`, text: `${r.name} (uploaded)` });
    net.append(o);
    net.value = o.value;
    formError('');
  } catch (err) {
    formError(`Upload failed: ${err.message}`);
  } finally {
    state.textContent = '';
    state.hidden = true;
    $('nr-network-hint').hidden = false;
    net.disabled = btn.disabled = false;
  }
}

function networkChoice() {
  const v = $('nr-network').value;
  const i = v.indexOf(':');
  if (i < 0) return null;
  const kind = v.slice(0, i), name = v.slice(i + 1);
  return kind === 'upload' ? { kind, id: name } : { kind, name };
}

async function startRun(ev) {
  ev.preventDefault();
  const network = networkChoice();
  const description = $('nr-description').value.trim();
  const request = $('nr-request').value.trim();
  if (!network) return formError('Choose a network.');
  if (!description) return formError('Say what the network does.');
  if (!request) { $('nr-request').focus(); return formError('Write the edit request.'); }
  formError('');
  const btn = $('nr-start');
  btn.disabled = true;
  btn.textContent = 'Starting…';
  try {
    const { id } = await api('/api/agent/start', { network, description, environment: $('nr-environment').value,
      request, ask: $('nr-ask').checked });
    $('nr-request').value = '';
    await openRun(id);
  } catch (err) {
    formError(err.status === 409 ? `Another run is still working (${err.message}). Stop it or wait for it to end.`
      : `Not started: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Start run';
  }
}

function openForm() {
  stopPolling();
  current = null;
  view = null;
  showView();
  setHash('new-request');
  setHeading('Start an edit', null, false);
  $('nr-form').hidden = false;
  $('run-view').hidden = true;
  loadOptions().catch(() => {}).finally(refreshRuns);
  if (!$('nr-request').value) setTimeout(() => $('nr-request').focus({ preventScroll: true }), 0);
}

// ------------------------------------------------------------------ runs list

async function refreshRuns() {
  let list;
  try { list = await api('/api/agent/runs'); } catch { return; }
  const ul = $('nr-runs');
  ul.replaceChildren(...list.map((r) => {
    const b = el('button', { type: 'button', class: 'run-item', title: r.request || '' },
      el('span', { class: 'run-req', text: r.request || '(no request)' }),
      el('span', { class: 'run-meta' },
        el('span', { class: `run-state ${r.state}`, text: STATE_TEXT[r.state] || r.state }),
        el('span', { class: 'run-env', text: envLabel(r.environment) }),
        el('span', { class: 'run-time', text: started(r.created) })));
    if (r.id === current) b.classList.add('cur');
    b.addEventListener('click', () => openRun(r.id));
    return el('li', {}, b);
  }));
  $('nr-runs-empty').hidden = list.length > 0;
  $('nr-runs-count').textContent = list.length ? String(list.length) : '';
}

// ------------------------------------------------------------------ run view

async function openRun(id) {
  stopPolling();
  if (current !== id) { questionKey = null; actionsShown = -1; }
  current = id;
  showView();
  setHash(`run-${id}`);
  $('nr-form').hidden = true;
  $('run-view').hidden = false;
  setHeading(`Run ${id}`, ['Claude Code with the ', el('span', { class: 'name', text: 'arm-edit-agent' }),
    ' skill. Its steps, questions and actions for this request, updated as it works.'], true);
  $('rv-msg').textContent = '';
  await loadOptions().catch(() => {});   // environment labels for the header
  await poll(pollToken);
}

async function poll(token) {
  clearTimeout(pollTimer);
  let v;
  try {
    v = await api(`/api/agent/${current}`);
  } catch (err) {
    if (token !== pollToken) return;
    if (err.status === 404) {
      $('rv-msg').textContent = `There is no run ${current}.`;
      $('run-view').classList.add('missing');
      return;
    }
    $('rv-msg').textContent = `Could not reach the server: ${err.message}. Retrying…`;
    pollTimer = setTimeout(() => poll(token), POLL_MS);
    return;
  }
  if (token !== pollToken) return;
  $('run-view').classList.remove('missing');
  view = v;
  render(v);
  refreshRuns();
  if (ACTIVE.has(v.state) || v.live) {   // live: a stopped process is still being closed and recorded
    pollTimer = setTimeout(() => poll(token), POLL_MS);
    if (!tickTimer) tickTimer = setInterval(() => view && showElapsed(view), 1000);
  } else {
    clearInterval(tickTimer);
    tickTimer = null;
  }
}

function elapsed(v) {
  const t0 = parseTime(v.created);
  if (t0 == null) return '';
  let t1 = Date.now();
  const segs = v.segments || [];
  const last = segs[segs.length - 1];
  if (!ACTIVE.has(v.state) && last && last.ended) {   // until the last segment's end is recorded, count on
    t1 = Math.max(...segs.map((s) => parseTime(s.ended)).filter((x) => x != null));
  }
  return clock(t1 - t0);
}

function showElapsed(v) {
  $('rv-elapsed').textContent = elapsed(v);
}

function render(v) {
  const stateKey = `${v.id}:${v.state}:${(v.segments || []).length}`;
  if (lastState && stateKey !== lastState && !actionInFlight) $('rv-msg').textContent = '';
  lastState = stateKey;
  $('rv-request').textContent = `“${v.request}”`;
  $('rv-network').textContent = (v.network && v.network.path) || '';
  $('rv-environment').textContent = envLabel(v.environment);
  showElapsed(v);
  const st = $('rv-state');
  st.textContent = STATE_TEXT[v.state] || v.state;
  st.className = `state-tag ${v.state}`;

  const reason = $('rv-reason');
  const why = v.state === 'failed' ? (v.reason || 'The agent ended with an error.')
    : v.state === 'interrupted' ? 'The agent\'s process ended without finishing (the server restarted or the process was closed). Continue resumes the same session.'
      : v.state === 'stopped' ? 'Stopped. Continue resumes the same session.' : '';
  reason.hidden = !why;
  reason.className = `reason ${v.state}`;
  reason.textContent = v.state === 'failed' && v.reason ? `The agent could not go on: ${v.reason}` : why;

  $('rv-stop').hidden = !ACTIVE.has(v.state);
  const ended = v.state === 'done' || v.state === 'failed';   // ended without an edit: Continue resumes it
  $('rv-continue').hidden = !(v.state === 'stopped' || v.state === 'interrupted' || (ended && !v.edit));

  const changed = (v.protection && v.protection.changed) || [];
  $('rv-protect').hidden = !changed.length;
  $('rv-protect-list').replaceChildren(...changed.map((f) => el('li', { class: 'name', text: f })));

  renderSteps(v);
  renderReport(v);
  renderQuestion(v);
  renderEdit(v);
  renderActions(v);
}

function renderSteps(v) {
  const steps = ((v.checklist && v.checklist.steps) || []).map((s) => ({ ...s }));
  if (v.state === 'running') {
    const next = steps.find((s) => s.state !== 'passed' && s.state !== 'skipped' && s.state !== 'forced');
    if (next && next.state === 'pending') next.state = 'running';
  }
  const r = lens().renderChecklist;
  if (r) r($('rv-checklist'), steps);
  $('rv-group').textContent = v.group || '';
}

function renderReport(v) {
  const text = (v.state === 'done' || v.state === 'failed') && v.final_text ? v.final_text : '';
  $('rv-report').hidden = !text;
  const pre = $('rv-report-text');
  if (pre.textContent !== text) { pre.textContent = text; pre.scrollTop = 0; }
}

function renderQuestion(v) {
  const q = v.state === 'waiting' ? v.question : null;
  const card = $('rv-question');
  card.hidden = !q;
  if (!q) { questionKey = null; return; }
  const key = `${v.id}:${(v.segments || []).length}:${q.kind}:${q.text}`;
  if (key === questionKey) return;          // keep a half-written change while polling
  questionKey = key;
  $('rv-q-title').textContent = QUESTION_TITLE[q.kind] || 'The agent is asking';
  $('rv-q-text').textContent = q.text || '';
  $('rv-q-text').scrollTop = 0;
  $('rv-q-input').value = '';
  showChangeBox(false);
  setAnswering(false);
}

function showChangeBox(on) {
  $('rv-q-change').hidden = !on;
  $('rv-q-buttons').hidden = on;
  if (on) $('rv-q-input').focus();
}

function setAnswering(on) {
  for (const id of ['rv-approve', 'rv-change', 'rv-approve-all', 'rv-q-send', 'rv-q-cancel']) $(id).disabled = on;
}

async function answer(action, text = '') {
  if (!current) return;
  if (action === 'change' && !text.trim()) { $('rv-q-input').focus(); return; }
  setAnswering(true);
  $('rv-msg').textContent = '';
  try {
    await api(`/api/agent/${current}/answer`, { action, text });
    $('rv-msg').textContent = action === 'change' ? 'Sent. The agent is revising.' : 'Approved. The agent goes on.';
  } catch (err) {
    $('rv-msg').textContent = err.status === 409 ? `Not sent: ${err.message}.` : `Not sent: ${err.message}`;
    setAnswering(false);
  }
  stopPolling();
  actionInFlight = true;            // the poll right after keeps this message; the next state change clears it
  try { await poll(pollToken); } finally { actionInFlight = false; }
}

function renderEdit(v) {
  const card = $('rv-edit');
  card.hidden = !v.edit;
  if (!v.edit) return;
  $('rv-edit-title').textContent = v.edit.passed === true ? 'The edit exists (edit-check passed).'
    : v.edit.passed === false ? 'The edit exists (edit-check failed).' : 'The edit exists (edit-check not run yet).';
  $('rv-edit-name').replaceChildren(el('span', { class: 'name', text: `${v.edit.group} · ${v.edit.edit}` }));
}

function renderActions(v) {
  const acts = v.actions || [];
  $('rv-actions-count').textContent = acts.length ? `(${acts.length})` : '';
  if (acts.length === actionsShown) return;
  const list = $('rv-actions-list');
  const atEnd = list.scrollHeight - list.scrollTop - list.clientHeight < 8;
  actionsShown = acts.length;
  list.replaceChildren(...acts.map((a) => el('li', { class: `act ${a.kind}` },
    el('span', { class: 'at', text: timeOfDay(a.time) }),
    el('span', { class: 'kind', text: ACTION_KIND[a.kind] || a.kind }),
    el('span', { class: 'txt', text: a.text }))));
  if (!acts.length) list.append(el('li', { class: 'mut', text: 'Nothing yet.' }));
  if (atEnd) list.scrollTop = list.scrollHeight;
}

async function runAction(path, okText) {
  if (!current) return;
  $('rv-msg').textContent = '';
  for (const id of ['rv-stop', 'rv-continue']) $(id).disabled = true;
  try {
    await api(`/api/agent/${current}/${path}`, {});
    $('rv-msg').textContent = okText;
  } catch (err) {
    $('rv-msg').textContent = `Not done: ${err.message}`;
  } finally {
    for (const id of ['rv-stop', 'rv-continue']) $(id).disabled = false;
  }
  stopPolling();
  actionInFlight = true;            // the poll right after keeps this message; the next state change clears it
  try { await poll(pollToken); } finally { actionInFlight = false; }
}

async function openEdit() {
  if (!view || !view.edit) return;
  const { task, group, edit } = view.edit;
  try {
    stopPolling();
    await lens().openEdit(task, group, edit);
    open = false;
  } catch (err) {
    $('rv-msg').textContent = `Could not open the edit: ${err.message}`;
    poll(pollToken);
  }
}

// ------------------------------------------------------------------ wiring

function bind() {
  // The New request tab is a plain #new-request link: the hashchange below opens the form.
  $('nr-new').addEventListener('click', openForm);
  window.addEventListener('armlens:main', () => { stopPolling(); open = false; });

  $('nr-form').addEventListener('submit', startRun);
  $('nr-environment').addEventListener('change', prefillDescription);
  $('nr-upload-btn').addEventListener('click', () => {
    $('nr-upload').value = '';
    $('nr-upload').click();
  });
  $('nr-upload').addEventListener('change', (ev) => {
    const f = ev.target.files && ev.target.files[0];
    if (f) upload(f);
  });

  $('rv-stop').addEventListener('click', () => runAction('stop', ''));
  $('rv-continue').addEventListener('click', () => runAction('continue', ''));
  $('rv-approve').addEventListener('click', () => answer('approve'));
  $('rv-approve-all').addEventListener('click', () => answer('approve_all'));
  $('rv-change').addEventListener('click', () => showChangeBox(true));
  $('rv-q-cancel').addEventListener('click', () => showChangeBox(false));
  $('rv-q-send').addEventListener('click', () => answer('change', $('rv-q-input').value));
  $('rv-q-input').addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter' && (ev.ctrlKey || ev.metaKey)) $('rv-q-send').click();
  });
  $('rv-open-edit').addEventListener('click', openEdit);
}

function route() {
  const h = decodeURIComponent(location.hash.slice(1));
  const m = /^run-([0-9a-f]{6})$/.exec(h);
  if (m) openRun(m[1]);
  else if (h === 'new-request' || h === '') openForm();
}

bind();
route();
window.addEventListener('hashchange', () => {
  const h = location.hash.slice(1);
  if (!h || /^(new-request|run-)/.test(h)) route();
});
