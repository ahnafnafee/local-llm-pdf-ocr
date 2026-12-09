const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const uploadView = document.getElementById('upload-view');
const processView = document.getElementById('process-view');
const resultView = document.getElementById('result-view');
const resetBtn = document.getElementById('reset-btn');
const textPreview = document.getElementById('text-preview');
const textContent = document.getElementById('text-content');
const closePreview = document.getElementById('close-preview');

const startBtn = document.getElementById('start-btn');
const readyRow = document.getElementById('ready-row');
const fileListEl = document.getElementById('file-list');
const elapsedTimeEl = document.getElementById('elapsed-time');
const resultList = document.getElementById('result-list');
const resultTitle = document.getElementById('result-title');
const resultSummary = document.getElementById('result-summary');
let selectedFiles = [];

const themeBtn = document.getElementById('theme-btn');
const moonIcon = document.getElementById('moon-icon');
const sunIcon = document.getElementById('sun-icon');

// Theme Logic
function setTheme(isDark) {
    document.documentElement.setAttribute('data-theme', isDark ? 'dark' : 'light');
    moonIcon.classList.toggle('hidden', isDark);
    sunIcon.classList.toggle('hidden', !isDark);
    localStorage.setItem('theme', isDark ? 'dark' : 'light');
}

themeBtn.addEventListener('click', () => {
    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    setTheme(!isDark);
});

// Init Theme
const savedTheme = localStorage.getItem('theme') || (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
setTheme(savedTheme === 'dark');


// Progress Elements
const progressBar = document.getElementById('progress-bar');
const statusText = document.getElementById('status-text');
const progressCount = document.getElementById('progress-count');
const progressFile = document.getElementById('progress-file');
const subStatus = document.getElementById('sub-status');

// Generate Client ID
const clientId = Math.random().toString(36).substring(7);


// Initialize WebSocket
let ws;

function connectWS() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${protocol}//${window.location.host}/ws/${clientId}`);

    ws.onmessage = (event) => {
        try {
            const data = JSON.parse(event.data);
            if (data.status) {
                updateProgress(data.status, data.percent);
                if (data.stage) setStage(data.stage, data.status);
            }
        } catch (e) {
            console.log("WS content is not JSON:", event.data);
        }
    };

    ws.onclose = () => {
        console.log("WS Disconnected");
    };
}

connectWS();

const progressTrack = document.getElementById('progress-track');
function updateProgress(message, percent) {
    statusText.innerText = message;
    progressBar.style.width = `${percent}%`;
    subStatus.innerText = `${percent}%`;
    if (progressTrack) progressTrack.setAttribute('aria-valuenow', String(percent));
}

// --- stage rows on the processing screen -----------------------------------

const STAGE_ORDER = ['convert', 'detect', 'ocr', 'refine', 'embed'];
// Stages each engine can emit; the others are hidden for that run.
const ENGINE_STAGES = {
    hybrid: STAGE_ORDER,
    grounded: ['ocr', 'embed'],
    text: ['convert', 'ocr', 'embed'],
};
const stageRows = {};
document.querySelectorAll('#stage-list li').forEach(li => {
    stageRows[li.dataset.stage] = {
        li,
        detail: li.querySelector('.stage-detail'),
        defaultDetail: li.querySelector('.stage-detail').textContent,
    };
});

function resetStages() {
    const shown = ENGINE_STAGES[engine] || STAGE_ORDER;
    for (const [name, row] of Object.entries(stageRows)) {
        row.li.classList.remove('done', 'active');
        row.li.classList.toggle('hidden', !shown.includes(name));
        row.detail.textContent = row.defaultDetail;
    }
    processView.dataset.stage = '';
}

function setStage(stage, message) {
    const at = STAGE_ORDER.indexOf(stage);
    if (at < 0) return;
    processView.dataset.stage = stage;
    STAGE_ORDER.forEach((name, i) => {
        const row = stageRows[name];
        if (!row) return;
        if (i < at) {
            if (row.li.classList.contains('active')) { row.li.classList.remove('active'); }
            if (!row.li.classList.contains('hidden')) row.li.classList.add('done');
        } else if (i === at) {
            row.li.classList.remove('done');
            row.li.classList.add('active');
            row.detail.textContent = message;
        }
    });
}

// Elapsed-time stopwatch: ticks during processing, frozen per result row.
let timerInterval = null;
let startTime = 0;

function formatDuration(seconds) {
    if (seconds < 60) return `${seconds.toFixed(1)}s`;
    const m = Math.floor(seconds / 60);
    const s = Math.round(seconds % 60);
    return `${m}m ${String(s).padStart(2, '0')}s`;
}

function startTimer() {
    startTime = performance.now();
    if (elapsedTimeEl) elapsedTimeEl.innerText = '0.0s';
    timerInterval = setInterval(() => {
        if (elapsedTimeEl) {
            elapsedTimeEl.innerText = formatDuration((performance.now() - startTime) / 1000);
        }
    }, 100);
}

function stopTimer() {
    if (timerInterval) { clearInterval(timerInterval); timerInterval = null; }
    return (performance.now() - startTime) / 1000;
}

// ============================================================================
// Configuration surface: engine, model, output, advanced options.
// ============================================================================

const ENGINE_DESC = {
    hybrid: 'Surya finds the regions, the model reads the page, and each line is matched to its box. Empty boxes are read again. Works with any OCR-capable vision model.',
    grounded: 'A grounding model such as Qwen3-VL returns text and coordinates in one call. No Surya, alignment or refine, so pick a grounding-capable model.',
    text: 'Reads each page to plain text with no layout detection or alignment. The fastest path; raise Concurrency to read more pages at once.',
};

const engineGroup = document.getElementById('engine-group');
const engineDesc = document.getElementById('engine-desc');
const formatSelectEl = document.getElementById('format-select');
const formatNote = document.getElementById('format-note');
const modelInput = document.getElementById('model-input');
const modelSelect = document.getElementById('model-select');
const serverSelect = document.getElementById('server-select');
const modelStatus = document.getElementById('model-status');
const modelDot = document.getElementById('model-dot');
const refreshModelsBtn = document.getElementById('refresh-models');
const endpointHost = document.getElementById('endpoint-host');
const advancedToggle = document.getElementById('advanced-toggle');
const advancedPanel = document.getElementById('advanced');

advancedToggle.addEventListener('click', () => {
    const open = advancedToggle.getAttribute('aria-expanded') !== 'true';
    advancedToggle.setAttribute('aria-expanded', String(open));
    advancedPanel.classList.toggle('hidden', !open);
});

// Every persisted control, keyed by the localStorage field name.
const OPT_FIELDS = {
    engine: null, // handled specially (segmented control)
    format: formatSelectEl,
    model: modelInput,
    model_profile: document.getElementById('opt-model-profile'),
    dpi: document.getElementById('opt-dpi'),
    pages: document.getElementById('opt-pages'),
    concurrency: document.getElementById('opt-concurrency'),
    max_image_dim: document.getElementById('opt-max-dim'),
    page_timeout: document.getElementById('opt-page-timeout'),
    page_max_tokens: document.getElementById('opt-page-max-tokens'),
    crop_timeout: document.getElementById('opt-crop-timeout'),
    crop_max_tokens: document.getElementById('opt-crop-max-tokens'),
    verify_model: document.getElementById('opt-verify'),
    refine: document.getElementById('opt-refine'),
    dense_mode: document.getElementById('opt-dense-mode'),
    dense_threshold: document.getElementById('opt-dense-threshold'),
    preprocess: document.getElementById('opt-preprocess'),
    min_box_confidence: document.getElementById('opt-min-conf'),
    html_mode: document.getElementById('opt-html-mode'),
    html_invert_dark: document.getElementById('opt-invert-dark'),
    html_hover_text: document.getElementById('opt-hover-text'),
};

let engine = 'hybrid';

for (const [key, text] of Object.entries(ENGINE_DESC)) {
    const span = document.createElement('span');
    span.dataset.engine = key;
    span.textContent = text;
    engineDesc.appendChild(span);
}

function applyVisibility() {
    document.querySelectorAll('.opt-group[data-engine]').forEach(el => {
        const forEngine = el.dataset.engine;
        el.classList.toggle('hidden', forEngine !== 'all' && forEngine !== engine);
    });
    document.querySelectorAll('.opt-group[data-format]').forEach(el => {
        el.classList.toggle('hidden', formatSelectEl.value !== el.dataset.format);
    });
}

function setEngine(next) {
    engine = next;
    engineGroup.querySelectorAll('button').forEach(b =>
        b.setAttribute('aria-pressed', String(b.dataset.engine === next)));
    engineGroup.style.setProperty('--seg-index', [...engineGroup.querySelectorAll('button')].findIndex(b => b.dataset.engine === next));
    engineDesc.querySelectorAll('span').forEach(s =>
        s.setAttribute('aria-hidden', String(s.dataset.engine !== next)));
    if (next === 'text') {
        formatSelectEl.dataset.prev = formatSelectEl.value === 'txt' ? 'pdf' : formatSelectEl.value;
        formatSelectEl.value = 'txt';
        formatSelectEl.disabled = true;
        formatNote.textContent = 'text-only writes plain .txt';
    } else {
        formatSelectEl.disabled = false;
        formatNote.textContent = '';
        if (formatSelectEl.value === 'txt') formatSelectEl.value = formatSelectEl.dataset.prev || 'pdf';
    }
    applyVisibility();
}

engineGroup.querySelectorAll('button').forEach(btn => {
    btn.addEventListener('click', () => setEngine(btn.dataset.engine));
});
formatSelectEl.addEventListener('change', applyVisibility);

// The effective output format: text engine always dumps .txt.
function currentFormat() {
    return engine === 'text' ? 'txt' : formatSelectEl.value;
}

// --- servers and model discovery ------------------------------------------

const OTHER_MODEL = '__other__';
const SERVER_KEY = 'ocr-server';
let servers = [];
let modelsRequest = 0;

// Replace a select's options while keeping its styled <button> (see index.html).
function setOptions(select, options) {
    select.querySelectorAll('option').forEach(o => o.remove());
    select.append(...options);
}

function shortEndpoint(url) {
    try { return new URL(url).host; } catch (e) { return url; }
}

function setModelStatus(text, ok) {
    modelStatus.textContent = text;
    modelDot.classList.toggle('off', !ok);
}

function selectedServer() {
    return servers.find(s => s.id === serverSelect.value);
}

async function api(path, options = {}) {
    const resp = await fetch(path, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || `Request failed (${resp.status})`);
    return data;
}

async function loadServers() {
    try {
        servers = (await api('/servers')).servers;
    } catch (e) {
        servers = [];
    }
    const wanted = serverSelect.value || localStorage.getItem(SERVER_KEY) || 'env';
    setOptions(serverSelect, servers.map(s => new Option(s.name, s.id)));
    serverSelect.value = servers.some(s => s.id === wanted) ? wanted : 'env';
    renderServerList();
    await loadModels();
}

// The free-text field always holds the chosen model, so persistence and upload read one place.
function syncModelInput() {
    const other = modelSelect.hidden || modelSelect.value === OTHER_MODEL;
    modelInput.hidden = !other;
    if (!other) modelInput.value = modelSelect.value;
}

function renderModels(models, fallback) {
    const current = modelInput.value.trim() || fallback;
    if (!models.length) {
        modelSelect.hidden = true;
        modelInput.value = current;
    } else {
        setOptions(modelSelect, [...models.map(m => new Option(m, m)), new Option('Other model…', OTHER_MODEL)]);
        modelSelect.hidden = false;
        modelSelect.value = models.includes(current) ? current : (current ? OTHER_MODEL : models[0]);
        if (modelSelect.value === OTHER_MODEL) modelInput.value = current;
    }
    syncModelInput();
}

async function loadModels() {
    const server = selectedServer();
    const request = ++modelsRequest;
    const where = server ? `${server.name} · ${shortEndpoint(server.api_base)}` : '';
    if (endpointHost) endpointHost.textContent = server ? server.name : 'not set';
    setModelStatus('Querying server…', true);
    try {
        const data = await api(`/models?server=${encodeURIComponent(serverSelect.value)}`);
        if (request !== modelsRequest) return; // a newer server choice superseded this one
        const models = data.models || [];
        renderModels(models, data.default || '');
        if (models.length) setModelStatus(`${models.length} model(s) · ${where}`, true);
        else setModelStatus(`No models listed · type a name · ${where}`, false);
    } catch (e) {
        if (request !== modelsRequest) return;
        renderModels([], '');
        setModelStatus(`Server unreachable · type a model name · ${where}`, false);
    }
}

serverSelect.addEventListener('change', () => {
    localStorage.setItem(SERVER_KEY, serverSelect.value);
    modelInput.value = ''; // another server lists other models; take its first
    loadModels();
});
modelSelect.addEventListener('change', () => {
    if (modelSelect.value === OTHER_MODEL) modelInput.value = '';
    syncModelInput();
    if (!modelInput.hidden) modelInput.focus();
});
if (refreshModelsBtn) refreshModelsBtn.addEventListener('click', loadModels);

// --- server manager dialog ------------------------------------------------

const serversDialog = document.getElementById('servers-dialog');
const serversList = document.getElementById('servers-list');
const serverForm = document.getElementById('server-form');
const serverFormTitle = document.getElementById('server-form-title');
const srvName = document.getElementById('srv-name');
const srvBase = document.getElementById('srv-base');
const srvKey = document.getElementById('srv-key');
const srvStatus = document.getElementById('srv-status');
const srvCancel = document.getElementById('srv-cancel');
let editingId = null;

function resetServerForm() {
    editingId = null;
    serverForm.reset();
    serverFormTitle.textContent = 'Add a server';
    srvKey.placeholder = 'Optional';
    srvCancel.hidden = true;
    srvStatus.textContent = '';
}

function renderServerList() {
    serversList.replaceChildren(...servers.map(s => {
        const li = document.createElement('li');
        const text = document.createElement('div');
        text.className = 'srv-text';
        const name = document.createElement('div');
        name.className = 'srv-name';
        name.textContent = s.name;
        const url = document.createElement('div');
        url.className = 'srv-meta';
        url.textContent = s.api_base;
        url.title = s.api_base;
        const key = document.createElement('div');
        key.className = 'srv-meta';
        key.textContent = s.has_key ? `Key ${s.key_hint || 'saved'}` : 'No key';
        text.append(name, url, key);
        li.append(text);
        if (s.editable) {
            const edit = document.createElement('button');
            edit.type = 'button';
            edit.className = 'btn btn-quiet btn-small';
            edit.textContent = 'Edit';
            edit.addEventListener('click', () => {
                editingId = s.id;
                serverFormTitle.textContent = `Edit ${s.name}`;
                srvName.value = s.name;
                srvBase.value = s.api_base;
                srvKey.value = '';
                srvKey.placeholder = s.has_key ? `Saved key ${s.key_hint} · leave blank to keep` : 'Optional';
                srvCancel.hidden = false;
                srvStatus.textContent = 'Changing the base URL drops the saved key unless you enter one.';
                srvName.focus();
            });
            const del = document.createElement('button');
            del.type = 'button';
            del.className = 'btn btn-quiet btn-small srv-danger';
            del.textContent = 'Delete';
            del.addEventListener('click', async () => {
                if (!confirm(`Delete ${s.name} and its saved key?`)) return;
                await api(`/servers/${encodeURIComponent(s.id)}`, { method: 'DELETE' });
                if (editingId === s.id) resetServerForm();
                await loadServers();
            });
            li.append(edit, del);
        }
        return li;
    }));
}

document.getElementById('manage-servers').addEventListener('click', () => {
    resetServerForm();
    serversDialog.showModal();
});
document.getElementById('servers-close').addEventListener('click', () => serversDialog.close());
srvCancel.addEventListener('click', resetServerForm);

document.getElementById('srv-test').addEventListener('click', async () => {
    const base = srvBase.value.trim();
    if (!base) { srvStatus.textContent = 'Enter a base URL first.'; return; }
    const saved = editingId && servers.find(s => s.id === editingId);
    // An unchanged URL on a saved server can reuse its stored key; anything else uses only what is typed.
    const useSaved = saved && saved.api_base === base.replace(/\/+$/, '');
    const url = useSaved ? `/models?server=${encodeURIComponent(editingId)}` : `/models?api_base=${encodeURIComponent(base)}`;
    const key = srvKey.value.trim();
    srvStatus.textContent = 'Fetching models…';
    try {
        const data = await api(url, key ? { headers: { 'X-LLM-API-Key': key } } : {});
        const models = data.models || [];
        srvStatus.textContent = models.length
            ? `${models.length} model(s): ${models.slice(0, 6).join(', ')}${models.length > 6 ? ', …' : ''}`
            : 'Reached the server, but it listed no models. Check the URL and key.';
    } catch (e) {
        srvStatus.textContent = `Could not fetch models: ${e.message}`;
    }
});

serverForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const key = srvKey.value.trim();
    const body = { name: srvName.value, api_base: srvBase.value };
    if (key || !editingId) body.api_key = key;
    try {
        const saved = await api(editingId ? `/servers/${encodeURIComponent(editingId)}` : '/servers', {
            method: editingId ? 'PUT' : 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        resetServerForm();
        serverSelect.value = saved.id;
        localStorage.setItem(SERVER_KEY, saved.id);
        modelInput.value = '';
        await loadServers();
    } catch (err) {
        srvStatus.textContent = err.message;
    }
});

// --- persistence ------------------------------------------------------------

const CONFIG_KEY = 'ocr-config';

function saveConfig() {
    const cfg = { engine };
    for (const [name, el] of Object.entries(OPT_FIELDS)) {
        if (!el) continue;
        cfg[name] = el.type === 'checkbox' ? el.checked : el.value;
    }
    try { localStorage.setItem(CONFIG_KEY, JSON.stringify(cfg)); } catch (e) { /* quota */ }
}

function restoreConfig() {
    let cfg;
    try { cfg = JSON.parse(localStorage.getItem(CONFIG_KEY) || '{}'); } catch (e) { cfg = {}; }
    for (const [name, el] of Object.entries(OPT_FIELDS)) {
        if (!el || !(name in cfg)) continue;
        if (el.type === 'checkbox') el.checked = !!cfg[name];
        else el.value = cfg[name];
    }
    setEngine(cfg.engine || 'hybrid');
}

// Text-only overrides the output format, so gray out the dropdown when it's on.
// (Handled inside setEngine; this just wires the initial state.)
restoreConfig();
loadServers();

// Drag & Drop
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
        selectFiles(e.dataTransfer.files);
    }
});

dropZone.addEventListener('click', () => {
    fileInput.click();
});

// The drop zone is a keyboard-reachable button.
dropZone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        fileInput.click();
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) {
        selectFiles(e.target.files);
    }
});

// PDFs and images are both accepted. Type sniffing is unreliable for AVIF /
// TIFF across browsers, so fall back to the extension.
const ALLOWED_EXT = /\.(pdf|jpe?g|png|bmp|webp|tiff?|avif)$/i;
function isAllowedFile(f) {
    return f.type === 'application/pdf'
        || (f.type && f.type.startsWith('image/'))
        || ALLOWED_EXT.test(f.name);
}

const addFilesBtn = document.getElementById('add-files');
const dropMore = document.getElementById('drop-more');
const fileCount = document.getElementById('file-count');
const startHint = document.getElementById('start-hint');

function formatBytes(n) {
    if (n < 1024 * 1024) return `${Math.max(1, Math.round(n / 1024))} KB`;
    return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function fileKind(f) {
    const ext = (f.name.match(/\.([^.]+)$/) || [, ''])[1].toUpperCase();
    return ext === 'JPEG' ? 'JPG' : ext === 'TIFF' ? 'TIF' : (ext || 'FILE').slice(0, 4);
}

const fileKey = f => `${f.name}|${f.size}|${f.lastModified}`;

// textContent keeps filenames inert: they are never parsed as markup.
function renderFileList() {
    fileListEl.replaceChildren();
    for (const f of selectedFiles) {
        const li = document.createElement('li');
        li.className = 'file-row';
        const kind = document.createElement('span');
        kind.className = 'file-kind';
        kind.setAttribute('aria-hidden', 'true');
        kind.textContent = fileKind(f);
        const text = document.createElement('span');
        text.className = 'file-text';
        const name = document.createElement('span');
        name.className = 'file-name';
        name.textContent = f.name;
        name.title = f.name;
        const meta = document.createElement('span');
        meta.className = 'file-meta';
        meta.textContent = `${fileKind(f)} · ${formatBytes(f.size)}`;
        text.append(name, meta);
        const remove = document.createElement('button');
        remove.type = 'button';
        remove.className = 'file-remove';
        remove.setAttribute('aria-label', `Remove ${f.name}`);
        remove.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>';
        remove.addEventListener('click', () => {
            selectedFiles = selectedFiles.filter(x => x !== f);
            refreshSelection();
        });
        li.append(kind, text, remove);
        fileListEl.appendChild(li);
    }
}

function refreshSelection() {
    const n = selectedFiles.length;
    dropZone.classList.toggle('loaded', n > 0);
    readyRow.classList.toggle('hidden', n === 0);
    renderFileList();
    const total = selectedFiles.reduce((sum, f) => sum + f.size, 0);
    fileCount.textContent = n === 1 ? '1 file on the glass' : `${n} files on the glass`;
    startBtn.disabled = n === 0;
    startBtn.textContent = n > 1 ? `Run OCR on ${n} files` : 'Run OCR';
    startHint.textContent = n === 0
        ? 'Add at least one file to start.'
        : n === 1 ? `${formatBytes(total)} ready.` : `${formatBytes(total)} in all. Files run one after another with the same settings.`;
    if (n === 0) fileInput.value = '';
}

// New files are added to the selection; an identical file is not added twice.
function selectFiles(fileList) {
    const files = Array.from(fileList).filter(isAllowedFile);
    if (files.length === 0) {
        alert('Please choose PDF or image file(s).');
        return;
    }
    const seen = new Set(selectedFiles.map(fileKey));
    for (const f of files) if (!seen.has(fileKey(f))) { selectedFiles.push(f); seen.add(fileKey(f)); }
    fileInput.value = '';
    refreshSelection();
}

addFilesBtn.addEventListener('click', () => fileInput.click());
dropMore.addEventListener('click', () => fileInput.click());
dropMore.addEventListener('dragover', (e) => { e.preventDefault(); dropMore.classList.add('dragover'); });
dropMore.addEventListener('dragleave', () => dropMore.classList.remove('dragover'));
dropMore.addEventListener('drop', (e) => {
    e.preventDefault();
    dropMore.classList.remove('dragover');
    if (e.dataTransfer.files.length) selectFiles(e.dataTransfer.files);
});

if (startBtn) {
    startBtn.addEventListener('click', () => {
        if (selectedFiles.length) {
            saveConfig();
            processFiles(selectedFiles);
        }
    });
}

async function processFiles(files) {
    if (!files.length) return;
    uploadView.classList.add('hidden');
    processView.classList.remove('hidden');

    const format = currentFormat();
    const results = [];
    for (let i = 0; i < files.length; i++) {
        progressCount.textContent = files.length > 1 ? `File ${i + 1} of ${files.length}` : 'Processing';
        progressFile.textContent = files[i].name;
        progressFile.title = files[i].name;
        try {
            results.push(await processOne(files[i]));
        } catch (error) {
            console.error(error);
            const secs = stopTimer();
            // Record the failure, with its time, and keep going with the remaining files.
            results.push({ name: files[i].name, error: error.message || 'failed', secs });
        }
    }

    renderResults(results, files.length, format);
    processView.classList.add('hidden');
    resultView.classList.remove('hidden');
}

const FORMAT_SUFFIX = { pdf: '.pdf', html: '.html', md: '.md', txt: '.txt' };

// Process a single file via /process and return its result descriptor.
async function processOne(file) {
    updateProgress('Uploading…', 0);
    resetStages();
    startTimer();

    const format = currentFormat();
    const formatSuffix = FORMAT_SUFFIX[format] || '.pdf';

    const formData = new FormData();
    formData.append('file', file);
    formData.append('client_id', clientId);
    formData.append('engine', engine);
    formData.append('format', format);
    formData.append('model', modelInput.value.trim());
    formData.append('model_profile', OPT_FIELDS.model_profile.value);
    formData.append('server', serverSelect.value);
    formData.append('dpi', OPT_FIELDS.dpi.value || '200');
    formData.append('pages', OPT_FIELDS.pages.value.trim());
    formData.append('concurrency', OPT_FIELDS.concurrency.value || '0');
    formData.append('max_image_dim', OPT_FIELDS.max_image_dim.value || '');
    for (const key of ['page_timeout', 'page_max_tokens', 'crop_timeout', 'crop_max_tokens']) {
        formData.append(key, OPT_FIELDS[key].value.trim());
    }
    formData.append('refine', OPT_FIELDS.refine.checked ? 'true' : 'false');
    formData.append('dense_mode', OPT_FIELDS.dense_mode.value);
    formData.append('dense_threshold', OPT_FIELDS.dense_threshold.value || '60');
    formData.append('preprocess', OPT_FIELDS.preprocess.value);
    formData.append('min_box_confidence', OPT_FIELDS.min_box_confidence.value.trim());
    formData.append('html_mode', OPT_FIELDS.html_mode.value);
    formData.append('html_invert_dark', OPT_FIELDS.html_invert_dark.checked ? 'true' : 'false');
    formData.append('html_hover_text', OPT_FIELDS.html_hover_text.checked ? 'true' : 'false');
    formData.append('verify_model', OPT_FIELDS.verify_model.checked ? 'true' : 'false');

    const response = await fetch('/process', { method: 'POST', body: formData });
    if (!response.ok) {
        let msg = 'Processing failed';
        try { msg = (await response.json()).error || msg; } catch (e) { /* non-JSON error */ }
        throw new Error(msg);
    }

    const blob = await response.blob();
    const secs = stopTimer();
    const url = window.URL.createObjectURL(blob);
    const baseName = file.name.replace(/\.[^.]+$/, '');
    const outName = `OCR_${baseName}${formatSuffix}`;

    // Stash this file's recognized text now: the next file's /process call
    // overwrites the server-side text_{client_id}.json.
    let textMap = null;
    try {
        const textResp = await fetch(`/text/${clientId}?t=${Date.now()}`);
        if (textResp.ok) textMap = await textResp.json();
    } catch (e) { /* text preview is best-effort */ }

    return { name: file.name, outName, url, secs, textMap };
}

// Combine every successful file's recognized text into one Markdown doc:
// format-agnostic (uses the text layer we already fetch), so it works whatever
// output format was chosen.
function buildMergedMarkdown(results) {
    const parts = [];
    for (const r of results) {
        parts.push(`# ${r.name}\n`);
        for (const [page, lines] of Object.entries(r.textMap || {})) {
            parts.push(`## Page ${parseInt(page) + 1}\n`);
            parts.push((lines || []).join('\n') + '\n');
        }
    }
    return parts.join('\n');
}

function downloadBlob(blob, name) {
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = name;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => window.URL.revokeObjectURL(url), 1000);
}

const FORMAT_SHORT = { pdf: 'PDF', html: 'HTML', md: 'Markdown', txt: 'Text' };
const resultFacts = document.getElementById('result-facts');

const pageCount = r => (r.textMap ? Object.keys(r.textMap).length : 0);

function renderResults(results, total, format) {
    const ok = results.filter(r => !r.error);
    const failed = results.length - ok.length;
    resultTitle.innerText = total === 1
        ? (failed ? 'The file failed' : 'Text layer embedded')
        : `${ok.length} of ${total} files done`;
    resultSummary.innerText = failed === 0
        ? (total === 1 ? 'Your file is ready to download.' : 'All files are ready to download.')
        : (ok.length ? `${failed} ${failed === 1 ? 'file' : 'files'} failed. The ${ok.length === 1 ? 'other is' : 'others are'} ready.` : 'Check the error below, then run it again.');

    const pages = ok.reduce((sum, r) => sum + pageCount(r), 0);
    const secs = results.reduce((sum, r) => sum + (r.secs || 0), 0);
    const facts = [[String(pages), pages === 1 ? 'Page read' : 'Pages read'], [FORMAT_SHORT[format] || format, 'Output'], [formatDuration(secs), 'Total time']];
    resultFacts.replaceChildren();
    for (const [value, label] of facts) {
        const stat = document.createElement('div');
        stat.className = 'stat';
        const v = document.createElement('span'); v.className = 'stat-value'; v.textContent = value;
        const l = document.createElement('span'); l.className = 'stat-label'; l.textContent = label;
        stat.append(v, l);
        resultFacts.appendChild(stat);
    }

    resultList.replaceChildren();
    for (const r of results) resultList.appendChild(buildResultRow(r));

    // Offer a single merged download when more than one file has text.
    const actions = document.querySelector('.result-actions');
    const existing = document.getElementById('merged-btn');
    if (existing) existing.remove();
    const withText = ok.filter(r => pageCount(r));
    if (withText.length >= 2) {
        const btn = document.createElement('button');
        btn.id = 'merged-btn';
        btn.type = 'button';
        btn.className = 'btn btn-outline';
        btn.innerText = 'Download all text';
        btn.title = 'One Markdown file with the text of every file';
        btn.onclick = () => downloadBlob(
            new Blob([buildMergedMarkdown(withText)], { type: 'text/markdown' }),
            'OCR_merged.md',
        );
        actions.insertBefore(btn, actions.firstChild);
    }
}

function buildResultRow(r) {
    const row = document.createElement('li');
    row.className = r.error ? 'result-row failed' : 'result-row';

    const mark = document.createElement('span');
    mark.className = 'file-kind';
    mark.setAttribute('aria-hidden', 'true');
    mark.textContent = fileKind({ name: r.error ? r.name : r.outName });

    const text = document.createElement('span');
    text.className = 'result-text';
    const name = document.createElement('span');
    name.className = 'result-name';
    name.textContent = r.error ? r.name : r.outName;
    name.title = name.textContent;
    const meta = document.createElement('span');
    meta.className = 'result-meta';
    const n = pageCount(r);
    meta.textContent = r.error
        ? `Failed: ${r.error}`
        : `${n ? `${n} page${n === 1 ? '' : 's'} · ` : ''}${formatDuration(r.secs)}`;
    text.append(name, meta);
    row.append(mark, text);
    if (r.error) return row;

    const actions = document.createElement('span');
    actions.className = 'result-actions-row';
    if (n) {
        const viewBtn = document.createElement('button');
        viewBtn.type = 'button';
        viewBtn.className = 'btn btn-quiet btn-small';
        viewBtn.innerText = 'View text';
        viewBtn.onclick = () => openTextDrawer(r.textMap, r.name);
        actions.appendChild(viewBtn);
    }
    const dl = document.createElement('a');
    dl.className = 'btn btn-primary btn-small';
    dl.href = r.url;
    dl.download = r.outName;
    dl.innerText = 'Download';
    actions.appendChild(dl);
    row.appendChild(actions);
    return row;
}

const drawerTitle = document.getElementById('drawer-title');
function openTextDrawer(textMap, fileName) {
    if (drawerTitle) { drawerTitle.textContent = fileName ? `Text from ${fileName}` : 'Recognized text'; drawerTitle.title = drawerTitle.textContent; }
    textContent.replaceChildren();
    for (const [page, lines] of Object.entries(textMap)) {
        const block = document.createElement('div');
        block.className = 'page-block';
        const label = document.createElement('span');
        label.className = 'page-label';
        label.innerText = `Page ${parseInt(page) + 1}`;
        block.appendChild(label);
        // textContent assignment keeps OCR output inert;
        // recognized text must never parse as markup.
        block.appendChild(document.createTextNode(lines.join('\n')));
        textContent.appendChild(block);
    }
    textPreview.classList.remove('hidden');
    closePreview.focus();
}

textPreview.addEventListener('click', (e) => { if (e.target === textPreview) textPreview.classList.add('hidden'); });
textPreview.addEventListener('keydown', (e) => { if (e.key === 'Escape') textPreview.classList.add('hidden'); });

// Drawer controls (wired once; the drawer is shared across result rows).
if (closePreview) {
    closePreview.onclick = () => textPreview.classList.add('hidden');
}
const copyBtn = document.getElementById('copy-text-btn');
if (copyBtn) {
    copyBtn.onclick = () => {
        navigator.clipboard.writeText(textContent.innerText).then(() => {
            copyBtn.textContent = 'Copied';
            setTimeout(() => { copyBtn.textContent = 'Copy text'; }, 2000);
        }).catch(err => console.error('Failed to copy text: ', err));
    };
}

resetBtn.addEventListener('click', resetUI);

function resetUI() {
    stopTimer();
    selectedFiles = [];
    refreshSelection();
    if (resultList) resultList.replaceChildren();
    if (elapsedTimeEl) elapsedTimeEl.innerText = '0.0s';
    resultView.classList.add('hidden');
    processView.classList.add('hidden');
    uploadView.classList.remove('hidden');
    updateProgress("Ready", 0);
}
