const apiUrlInput = document.querySelector('#apiUrl');
const apiKeyInput = document.querySelector('#apiKey');
const apiLed = document.querySelector('#apiLed');
const apiState = document.querySelector('#apiState');
const apiHint = document.querySelector('#apiHint');
const checkApiButton = document.querySelector('#checkApiBtn');
const clipFileInput = document.querySelector('#clipFile');
const clipFileInfo = document.querySelector('#clipFileInfo');
const clipUploadProgress = document.querySelector('#clipUploadProgress');
const clipProgress = document.querySelector('#clipProgress');
const clipProgressLabel = document.querySelector('#clipProgressLabel');
const clipProgressPercent = document.querySelector('#clipProgressPercent');
const liveVideo = document.querySelector('#liveVideo');
const liveFrame = document.querySelector('#liveFrame');
const liveOverlay = document.querySelector('#liveOverlay');
const livePlaceholder = document.querySelector('#livePlaceholder');
const liveStatus = document.querySelector('#liveStatus');
const liveTrackList = document.querySelector('#liveTrackList');
const liveTrackCount = document.querySelector('#liveTrackCount');
const clipStatus = document.querySelector('#clipStatus');
const clipResults = document.querySelector('#clipResults');
const searchStatus = document.querySelector('#searchStatus');

let liveStream = null;
let liveSessionId = null;
let liveApiBase = '';
let liveActive = false;
let liveRun = 0;
let liveFailures = 0;
let liveTimer = null;
let annotatedVideoObjectUrl = null;
let selectedLiveTrackId = null;
let liveTrackSignature = '';

const LOCAL_HOSTS = ['localhost', '127.0.0.1', '::1', '[::1]'];

// Storage can be blocked (private mode); the page must still work without it.
function readStore(name) {
  try { return localStorage.getItem(name) || ''; } catch { return ''; }
}
function writeStore(name, value) {
  try { localStorage.setItem(name, value); } catch { /* kept for this visit only */ }
}

// Each key is saved against its API address, so it is never sent to another server.
let savedKeys = {};
try { savedKeys = JSON.parse(readStore('vehicleTraceApiKeys')) || {}; } catch { savedKeys = {}; }

function normalizeBase(value) {
  const parsed = new URL(String(value).trim());
  if (!['http:', 'https:'].includes(parsed.protocol)) throw new Error('Use an HTTP or HTTPS API address.');
  return parsed.toString().replace(/\/+$/, '');
}

const DEFAULT_API_BASE = normalizeBase(window.VEHICLETRACE_CONFIG?.apiUrl || 'https://campus-vision-vehicletrace-emerald-api.onrender.com');
let currentApiBase = DEFAULT_API_BASE;
try { currentApiBase = normalizeBase(readStore('vehicleTraceApiBase') || DEFAULT_API_BASE); } catch { currentApiBase = DEFAULT_API_BASE; }

function addressForDevice() {
  const candidate = normalizeBase(apiUrlInput.value || currentApiBase);
  const parsed = new URL(candidate);
  if (parsed.protocol === 'http:' && !LOCAL_HOSTS.includes(parsed.hostname)) {
    throw new Error('Use HTTPS for remote APIs. Plain HTTP is allowed only for localhost.');
  }
  return candidate;
}

function rememberConnection() {
  const key = apiKeyInput.value.trim();
  const base = addressForDevice();
  currentApiBase = base;
  writeStore('vehicleTraceApiBase', base);
  if (key) savedKeys[base] = key; else delete savedKeys[base];
  writeStore('vehicleTraceApiKeys', JSON.stringify(savedKeys));
}

function restoreKey() {
  try { apiKeyInput.value = savedKeys[normalizeBase(apiUrlInput.value)] || ''; } catch { apiKeyInput.value = ''; }
}

// API address is a per-device setting. Localhost enables Ollama on this computer.
apiUrlInput.value = currentApiBase;
apiUrlInput.readOnly = false;
apiUrlInput.removeAttribute('aria-readonly');
apiKeyInput.value = savedKeys[currentApiBase] || '';

function getApiBase() {
  return addressForDevice();
}

function restoreKey() {
  try { apiKeyInput.value = savedKeys[addressForDevice()] || ''; } catch { apiKeyInput.value = ''; }
}

apiUrlInput.addEventListener('change', () => {
  try {
    currentApiBase = addressForDevice();
    writeStore('vehicleTraceApiBase', currentApiBase);
    restoreKey();
    void connectionChanged('API address changed for this device.');
  } catch (error) {
    setApiStatus(false, 'Invalid API address', error.message);
  }
});

function setApiStatus(online, headline, detail) {
  apiLed.classList.toggle('online', online);
  apiState.textContent = headline;
  apiHint.textContent = detail;
}

function apiFetch(url, options = {}) {
  const headers = new Headers(options.headers || {});
  const apiKey = apiKeyInput.value.trim();
  if (apiKey) headers.set('Authorization', `Bearer ${apiKey}`);
  return fetch(url, { ...options, headers });
}

function uploadClip(base, body, onProgress, onProcessing) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open('POST', `${base}/api/analyze`);
    const apiKey = apiKeyInput.value.trim();
    if (apiKey) request.setRequestHeader('Authorization', `Bearer ${apiKey}`);
    request.upload.addEventListener('progress', event => {
      if (event.lengthComputable) onProgress(event.loaded, event.total);
    });
    request.upload.addEventListener('load', onProcessing, { once: true });
    request.addEventListener('load', () => {
      let data = {};
      try { data = JSON.parse(request.responseText || '{}'); } catch { /* show HTTP status below */ }
      resolve({ ok: request.status >= 200 && request.status < 300, status: request.status, data });
    });
    request.addEventListener('error', () => reject(new Error('Upload connection failed. Check the API address, CORS settings, and internet connection.')));
    request.addEventListener('abort', () => reject(new Error('Video upload was cancelled.')));
    request.send(body);
  });
}

// A sleeping free host can take about a minute to wake, so allow longer than that.
const CHECK_TIMEOUT_MS = 75000;
const HEARTBEAT_MS = 20000;
let apiOnline = false;
let heartbeatTimer = null;
let failedChecks = 0;
let checkInFlight = null;
let checkInFlightId = '';

function scheduleCheck(delay) {
  clearTimeout(heartbeatTimer);
  heartbeatTimer = setTimeout(() => { void checkApi(); }, delay);
}

// Callers share one request, so a slow wake-up is never restarted by the next heartbeat.
function checkApi() {
  const id = `${apiUrlInput.value.trim()}\n${apiKeyInput.value.trim()}`;
  if (checkInFlight && checkInFlightId === id) return checkInFlight;
  checkInFlightId = id;
  const request = runCheck(() => checkInFlight === request).finally(() => {
    if (checkInFlight === request) checkInFlight = null;
  });
  checkInFlight = request;
  return request;
}

async function runCheck(isCurrent) {
  await null; // lets checkApi record this request before any status is shown
  if (!apiUrlInput.value.trim()) {
    apiOnline = false;
    clearTimeout(heartbeatTimer);
    setApiStatus(false, 'Cloud API not configured', 'Deploy the VehicleTrace API and enter its public HTTPS address here.');
    return false;
  }
  let base;
  try {
    base = getApiBase();
  } catch (error) {
    apiOnline = false;
    setApiStatus(false, 'Invalid API address', error.message);
    clearTimeout(heartbeatTimer);
    return false;
  }
  clearTimeout(heartbeatTimer);
  if (!apiOnline) setApiStatus(false, failedChecks ? 'Reconnecting…' : 'Connecting…', `${base} · a sleeping host can take about a minute to wake.`);
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), CHECK_TIMEOUT_MS);
  try {
    const response = await apiFetch(`${base}/api/health`, { signal: controller.signal, cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const health = await response.json();
    if (!isCurrent()) return false;
    const isVehicleTraceApi = health.project === 'VehicleTrace AI'
      && Array.isArray(health.vehicle_classes)
      && ['car', 'motorcycle', 'bus', 'truck'].every(type => health.vehicle_classes.includes(type));
    if (!isVehicleTraceApi) throw new Error('wrong API service');
    if (health.auth_required && !health.auth_ok) throw new Error('API key rejected');
    apiOnline = true;
    failedChecks = 0;
    rememberConnection();
    const modelState = health.model_loaded ? 'YOLO model loaded.' : 'YOLO weights load on first analysis.';
    setApiStatus(true, 'VehicleTrace API connected', `${health.model || 'YOLO'} · ByteTrack · live tracking, video analysis, and vehicle search ready · ${modelState}`);
    void refreshAiStatus(base);
    scheduleCheck(HEARTBEAT_MS);
    return true;
  } catch (error) {
    if (!isCurrent()) return false;
    apiOnline = false;
    failedChecks += 1;
    const localApi = LOCAL_HOSTS.includes(new URL(base).hostname);
    const rejected = error.message === 'API key rejected';
    const detail = rejected
      ? 'The server is reachable but the API key is missing or wrong. Paste the API_ACCESS_TOKEN from the server.'
      : error.message === 'wrong API service'
        ? 'This address responds, but it is not the VehicleTrace vehicle API. Run the matching api/main.py from the merged project.'
      : localApi && !LOCAL_HOSTS.includes(location.hostname)
        ? 'This is a public website, so localhost points to this phone/computer. Enter the public HTTPS URL of the separately hosted FastAPI service.'
        : error.name === 'AbortError'
          ? 'No reply yet. The host may still be waking up. Retrying automatically.'
          : 'The API could not be reached. Retrying automatically. If this continues, check the server, HTTPS and CORS_ORIGINS.';
    setApiStatus(false, rejected ? 'API key needed' : 'Inference API not connected', detail);
    scheduleCheck(rejected ? 30000 : Math.min(30000, 2000 * 2 ** Math.min(failedChecks - 1, 4)));
    return false;
  } finally {
    clearTimeout(timeout);
  }
}

checkApiButton.addEventListener('click', () => { void checkApi(); });
apiKeyInput.addEventListener('change', () => { rememberConnection(); apiOnline = false; void checkApi(); });

async function refreshAiStatus(base = getApiBase()) {
  try {
    const response = await apiFetch(`${base}/api/ai/status`, { cache: 'no-store' });
    if (!response.ok) return;
    const status = await response.json();
    const provider = status.preferred_provider || 'rules';
    const label = provider === 'ollama' ? 'Local Ollama is ready.' : provider === 'gemini' ? 'Gemini is configured; Ollama is unavailable.' : 'Built-in search rules are active; start Ollama for local AI search.';
    apiHint.textContent = `${apiHint.textContent} Search: ${label}`;
  } catch { /* Provider status does not block tracking or search. */ }
}

function setStatus(element, message, state = '') {
  element.textContent = message;
  element.className = `status-line${state ? ` ${state}` : ''}`;
}

function secondsLabel(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
  const total = Math.max(0, Math.floor(Number(value)));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const seconds = total % 60;
  return [hours, minutes, seconds].map(part => String(part).padStart(2, '0')).join(':');
}

function fileSizeLabel(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return 'Unknown file size';
  return bytes >= 1024 * 1024 ? `${(bytes / (1024 * 1024)).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

let clipMetadataUrl = '';
function describeClipFile(file) {
  if (clipMetadataUrl) URL.revokeObjectURL(clipMetadataUrl);
  clipMetadataUrl = '';
  if (!file) {
    clipFileInfo.textContent = 'Select a video to see its file size, duration, and resolution before upload.';
    return;
  }
  const maxBytes = 200 * 1024 * 1024;
  clipFileInfo.textContent = `${file.name} · ${fileSizeLabel(file.size)} · Reading video metadata…`;
  if (file.size > maxBytes) {
    clipFileInfo.textContent = `${file.name} · ${fileSizeLabel(file.size)} · Too large. Choose a clip under 200 MB.`;
    return;
  }
  const source = URL.createObjectURL(file);
  clipMetadataUrl = source;
  const probe = document.createElement('video');
  probe.preload = 'metadata';
  probe.onloadedmetadata = () => {
    if (clipMetadataUrl !== source || clipFileInput.files[0] !== file) return;
    const dimensions = probe.videoWidth && probe.videoHeight ? `${probe.videoWidth}×${probe.videoHeight}` : 'resolution unavailable';
    const duration = Number.isFinite(probe.duration) ? secondsLabel(probe.duration) : 'duration unavailable';
    clipFileInfo.textContent = `${file.name} · ${fileSizeLabel(file.size)} · ${duration} · ${dimensions}. Server analysis will report decoded FPS and frames.`;
    URL.revokeObjectURL(source);
    clipMetadataUrl = '';
  };
  probe.onerror = () => {
    if (clipMetadataUrl !== source || clipFileInput.files[0] !== file) return;
    clipFileInfo.textContent = `${file.name} · ${fileSizeLabel(file.size)} · Browser preview metadata unavailable; the API will try to decode it.`;
    URL.revokeObjectURL(source);
    clipMetadataUrl = '';
  };
  probe.src = source;
}

clipFileInput.addEventListener('change', () => describeClipFile(clipFileInput.files[0]));

function renderTrackCards(container, tracks, emptyMessage = 'No vehicle tracks were found.', { live = false } = {}) {
  container.replaceChildren();
  if (!tracks?.length) {
    container.classList.add('empty-grid');
    const empty = document.createElement('p');
    empty.className = 'empty-state';
    empty.textContent = emptyMessage;
    container.append(empty);
    return;
  }
  container.classList.remove('empty-grid');
  tracks.forEach(track => {
    const card = document.createElement('article');
    card.className = 'track-card';
    const crop = document.createElement('div');
    crop.className = 'track-crop';
    if (typeof track.evidence_crop === 'string' && /^data:image\/jpeg;base64,/.test(track.evidence_crop)) {
      const image = document.createElement('img');
      image.src = track.evidence_crop;
      image.alt = `Evidence crop of ${track.colour || 'unknown-colour'} ${track.vehicle_type || 'vehicle'}`;
      image.loading = 'lazy';
      crop.append(image);
    } else {
      crop.innerHTML = '<span aria-hidden="true">▰</span>';
    }
    const content = document.createElement('div');
    content.className = 'track-content';
    const top = document.createElement('div');
    top.className = 'track-topline';
    const id = document.createElement('b');
    id.textContent = `Track #${track.track_id}`;
    const confidence = document.createElement('span');
    confidence.className = 'confidence';
    confidence.textContent = `${Math.round((Number(track.average_confidence) || 0) * 100)}% score`;
    confidence.title = 'Average YOLO detector confidence score. This is not a verified accuracy percentage.';
    top.append(id, confidence);
    const vehicle = document.createElement('p');
    vehicle.className = 'vehicle-label';
    vehicle.textContent = `${track.colour || 'Unknown colour'} ${track.vehicle_type || 'vehicle'}`;
    if (live) {
      const focus = document.createElement('button');
      focus.type = 'button';
      focus.className = 'track-focus-button';
      focus.textContent = selectedLiveTrackId === Number(track.track_id) ? 'Highlighted on camera' : 'Highlight box on camera';
      focus.setAttribute('aria-pressed', String(selectedLiveTrackId === Number(track.track_id)));
      focus.addEventListener('click', () => {
        selectedLiveTrackId = Number(track.track_id);
        drawDetections(window.latestVehicleFrame || {});
        renderTrackCards(container, tracks, emptyMessage, { live: true });
      });
      content.append(top, vehicle, focus);
    } else {
      content.append(top, vehicle);
    }
    const details = document.createElement('dl');
    [[ 'Track ID', `#${track.track_id}` ], [ 'Vehicle class', track.vehicle_type || 'Unknown' ], [ 'Colour estimate', track.colour || 'Unknown' ], [ 'Camera / zone', track.camera_id || '—' ], [ 'First seen', track.first_seen || secondsLabel(track.first_seconds) ], [ 'Last seen', track.last_seen || secondsLabel(track.last_seconds) ], [ 'Observed span', `${Number(track.observed_span_seconds ?? Math.max(0, (Number(track.last_seconds) || 0) - (Number(track.first_seconds) || 0))).toFixed(2)} s` ], [ 'Frames tracked', String(track.frames_seen ?? '—') ], [ 'Avg. YOLO score', `${Math.round((Number(track.average_confidence) || 0) * 100)}%` ], [ 'Source clip', track.filename || 'Live camera session' ]].forEach(([label, value]) => {
      const row = document.createElement('div');
      const term = document.createElement('dt');
      term.textContent = label;
      const description = document.createElement('dd');
      description.textContent = value;
      row.append(term, description);
      details.append(row);
    });
    const detailDisclosure = document.createElement('details');
    detailDisclosure.className = 'track-details';
    const summary = document.createElement('summary');
    summary.textContent = 'Vehicle details (tap to collapse)';
    detailDisclosure.open = true;
    detailDisclosure.append(summary, details);
    content.append(detailDisclosure);
    const note = document.createElement('p');
    note.className = 'track-details-note';
    note.textContent = 'YOLO score is not a verified accuracy percentage. Colour is approximate; IDs are only valid within this clip or live session.';
    content.append(note);
    card.append(crop, content);
    container.append(card);
  });
}

async function blobFromCanvas(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('Could not capture a camera frame.')), 'image/jpeg', 0.84);
  });
}

function drawDetections(data) {
  window.latestVehicleFrame = data;
  const frameWidth = Number(data.frame_width);
  const frameHeight = Number(data.frame_height);
  const rect = liveFrame.getBoundingClientRect();
  const boxWidth = rect.width;
  const boxHeight = rect.height;
  if (!frameWidth || !frameHeight || !boxWidth || !boxHeight) return;

  // The camera preview uses object-fit:contain. Calculate the exact displayed
  // video rectangle, then map source-frame pixels into the overlay's CSS pixels.
  const scale = Math.min(boxWidth / frameWidth, boxHeight / frameHeight);
  const offsetX = (boxWidth - frameWidth * scale) / 2;
  const offsetY = (boxHeight - frameHeight * scale) / 2;
  const pixelRatio = Math.max(1, Math.min(2, window.devicePixelRatio || 1));

  liveOverlay.style.width = `${boxWidth}px`;
  liveOverlay.style.height = `${boxHeight}px`;
  liveOverlay.width = Math.round(boxWidth * pixelRatio);
  liveOverlay.height = Math.round(boxHeight * pixelRatio);

  const context = liveOverlay.getContext('2d');
  context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  context.clearRect(0, 0, boxWidth, boxHeight);
  context.save();
  context.translate(offsetX, offsetY);
  context.scale(scale, scale);
  context.lineJoin = 'round';
  context.lineCap = 'round';
  context.font = '700 14px system-ui';

  (Array.isArray(data.detections) ? data.detections : []).forEach(item => {
    if (!Array.isArray(item.bbox) || item.bbox.length !== 4) return;
    const [rawX1, rawY1, rawX2, rawY2] = item.bbox.map(Number);
    if (![rawX1, rawY1, rawX2, rawY2].every(Number.isFinite)) return;
    const x1 = Math.max(0, Math.min(frameWidth, rawX1));
    const y1 = Math.max(0, Math.min(frameHeight, rawY1));
    const x2 = Math.max(x1, Math.min(frameWidth, rawX2));
    const y2 = Math.max(y1, Math.min(frameHeight, rawY2));
    if (x2 - x1 < 2 || y2 - y1 < 2) return;

    const hasTrackId = item.track_id !== null && item.track_id !== undefined;
    const isSelected = hasTrackId && Number(item.track_id) === selectedLiveTrackId;
    const label = `${item.vehicle_type || 'Vehicle'}${hasTrackId ? ` #${item.track_id}` : ''}${Number.isFinite(Number(item.confidence)) ? ` · ${Math.round(Number(item.confidence) * 100)}%` : ''}`;
    const lineWidth = isSelected ? 4 : 2.5;
    context.strokeStyle = isSelected ? '#ffd34e' : '#42f5a1';
    context.fillStyle = isSelected ? '#ffd34e' : '#42f5a1';
    context.lineWidth = lineWidth / scale;
    context.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const padding = 6 / scale;
    const labelHeight = 22 / scale;
    const labelWidth = Math.min(frameWidth - x1, context.measureText(label).width + padding * 2);
    const labelTop = Math.max(0, y1 - labelHeight);
    context.fillRect(x1, labelTop, labelWidth, labelHeight);
    context.fillStyle = '#06130c';
    context.font = `700 ${12 / scale}px system-ui`;
    context.fillText(label, x1 + padding, labelTop + 15 / scale, Math.max(1, labelWidth - padding));
    context.font = '700 14px system-ui';
  });
  context.restore();
}

function apiError(response, data, fallback) {
  const error = new Error(data.detail || `${fallback} (${response.status}).`);
  error.status = response.status;
  return error;
}

function endSession(base, sessionId) {
  return apiFetch(`${base}/api/live/sessions/${sessionId}`, { method: 'DELETE', keepalive: true }).catch(() => { /* the server expires idle sessions */ });
}

async function openSession(run) {
  const body = new FormData();
  body.append('camera_id', document.querySelector('#liveCameraId').value.trim() || 'Browser camera');
  setStatus(liveStatus, 'Starting isolated YOLO + ByteTrack session… the first run may download model weights.', 'loading');
  const base = liveApiBase;
  const response = await apiFetch(`${base}/api/live/sessions`, { method: 'POST', body, signal: AbortSignal.timeout(120000) });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw apiError(response, data, 'Could not start session');
  if (!liveActive || run !== liveRun) {
    void endSession(base, data.session_id);
    return false;
  }
  liveSessionId = data.session_id;
  selectedLiveTrackId = null;
  liveTrackSignature = '';
  return true;
}

async function processLiveFrame(run) {
  if (!liveActive || run !== liveRun) return;
  const next = delay => { liveTimer = setTimeout(() => { void processLiveFrame(run); }, delay); };
  try {
    if (!liveSessionId) {
      if (!apiOnline && !await checkApi()) throw new Error('waiting for the API');
      if (!liveActive || run !== liveRun) return;
      if (!await openSession(run)) return;
    }
    if (liveVideo.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !liveVideo.videoWidth) {
      next(300);
      return;
    }
    const scale = Math.min(1, 960 / liveVideo.videoWidth);
    const width = Math.max(1, Math.round(liveVideo.videoWidth * scale));
    const height = Math.max(1, Math.round(liveVideo.videoHeight * scale));
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    canvas.getContext('2d').drawImage(liveVideo, 0, 0, width, height);
    const blob = await blobFromCanvas(canvas);
    const body = new FormData();
    body.append('frame', blob, 'live-frame.jpg');
    const response = await apiFetch(`${liveApiBase}/api/live/sessions/${liveSessionId}/frame`, { method: 'POST', body, signal: AbortSignal.timeout(60000) });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw apiError(response, data, 'Live inference failed');
    if (!liveActive || run !== liveRun) return;
    liveFailures = 0;
    drawDetections(data);
    const trackSignature = (data.tracks || []).map(track => `${track.track_id}:${track.vehicle_type}`).join('|');
    if (trackSignature !== liveTrackSignature) {
      liveTrackSignature = trackSignature;
      renderTrackCards(liveTrackList, data.tracks || [], 'No vehicles detected in this view yet.', { live: true });
    }
    liveTrackCount.textContent = String(data.tracks?.length || 0);
    const detections = data.detections?.length || 0;
    const liveMessage = detections
      ? `${detections} vehicle box${detections === 1 ? '' : 'es'} in latest frame · ${data.tracks?.length || 0} temporary track${data.tracks?.length === 1 ? '' : 's'} saved.`
      : `No vehicle detected in this frame yet · ${data.tracks?.length || 0} temporary track${data.tracks?.length === 1 ? '' : 's'} saved. Keep the vehicle visible and in focus.`;
    setStatus(liveStatus, liveMessage, detections ? 'success' : '');
    document.querySelector('#liveFrameBadge').textContent = 'ANALYZING';
    next(320);
  } catch (error) {
    if (!liveActive || run !== liveRun) return;
    liveFailures += 1;
    if (error.status === 404) liveSessionId = null; // server restarted or session expired
    else if (error.status !== 409) { apiOnline = false; void checkApi(); }
    const reason = error.status === 401 ? 'enter the correct API key above'
      : error.status === 409 ? 'another live session is using the API; it is freed when stopped or idle'
        : error.message;
    setStatus(liveStatus, `Reconnecting automatically: ${reason}. Choose Stop to cancel.`, 'warning');
    document.querySelector('#liveFrameBadge').textContent = 'RECONNECTING';
    next(Math.min(15000, 1000 * 2 ** Math.min(liveFailures - 1, 4)));
  }
}

async function stopLive({ notify = true, message = 'Live camera stopped. Saved sightings remain searchable.' } = {}) {
  liveActive = false;
  liveRun += 1;
  selectedLiveTrackId = null;
  liveTrackSignature = '';
  clearTimeout(liveTimer);
  if (liveStream) liveStream.getTracks().forEach(track => track.stop());
  liveStream = null;
  liveVideo.pause();
  liveVideo.srcObject = null;
  liveFrame.classList.remove('live-frame-active');
  livePlaceholder.hidden = false;
  liveOverlay.getContext('2d').clearRect(0, 0, liveOverlay.width, liveOverlay.height);
  document.querySelector('#startLiveBtn').disabled = false;
  document.querySelector('#stopLiveBtn').disabled = true;
  document.querySelector('#liveFrameBadge').textContent = 'STOPPED';
  const sessionId = liveSessionId;
  const base = liveApiBase;
  liveSessionId = null;
  if (notify && sessionId && base) {
    await endSession(base, sessionId);
  }
  setStatus(liveStatus, message);
}

document.querySelector('#startLiveBtn').addEventListener('click', async () => {
  const startButton = document.querySelector('#startLiveBtn');
  const stopButton = document.querySelector('#stopLiveBtn');
  startButton.disabled = true;
  try {
    if (!liveStream) {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera access needs HTTPS and a browser that supports camera permission. Open this link in Chrome or Safari.');
      setStatus(liveStatus, 'Requesting this device’s camera permission…', 'loading');
      liveStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' }, width: { ideal: 960 }, height: { ideal: 540 } }, audio: false });
      liveVideo.srcObject = liveStream;
      await liveVideo.play();
      liveFrame.classList.add('live-frame-active');
      livePlaceholder.hidden = true;
    }

    liveApiBase = getApiBase();
    rememberConnection();
    liveActive = true;
    liveFailures = 0;
    liveRun += 1;
    stopButton.disabled = false;
    document.querySelector('#liveFrameBadge').textContent = 'CONNECTING';
    setStatus(liveStatus, 'Camera is on. Connecting to the API; tracking starts by itself.', 'loading');
    void processLiveFrame(liveRun);
  } catch (error) {
    liveActive = false;
    liveSessionId = null;
    startButton.disabled = false;
    stopButton.disabled = !liveStream;
    document.querySelector('#liveFrameBadge').textContent = liveStream ? 'PREVIEW' : 'STOPPED';
    const permissionHelp = error.name === 'NotAllowedError'
      ? 'Allow camera access in the browser site settings, then try again.'
      : error.name === 'NotFoundError'
        ? 'This device did not report an available camera.'
        : error.name === 'NotReadableError'
          ? 'The camera may be in use by another app. Close that app and try again.'
          : '';
    const prefix = liveStream ? 'Camera preview is on, but tracking could not start' : 'Could not open the camera';
    setStatus(liveStatus, `${prefix}: ${error.message}. ${permissionHelp}`, 'warning');
  }
});

document.querySelector('#stopLiveBtn').addEventListener('click', () => stopLive());
window.addEventListener('pagehide', () => { void stopLive({ notify: true }); });

document.querySelector('#clipForm').addEventListener('submit', async event => {
  event.preventDefault();
  const file = clipFileInput.files[0];
  if (!file) return setStatus(clipStatus, 'Choose a video clip first.', 'warning');
  if (file.size > 200 * 1024 * 1024) return setStatus(clipStatus, 'This file is over the 200 MB upload limit. Choose a smaller clip.', 'warning');
  const button = document.querySelector('#analyzeBtn');
  button.disabled = true;
  clipResults.hidden = true;
  clipUploadProgress.hidden = false;
  clipProgress.max = 100;
  clipProgress.value = 0;
  clipProgressLabel.textContent = 'Preparing video upload…';
  clipProgressPercent.textContent = '0%';
  try {
    const base = getApiBase();
    if (!await checkApi()) throw new Error('Connect a reachable VehicleTrace API above before analyzing the video.');
    const body = new FormData();
    body.append('file', file);
    body.append('camera_id', document.querySelector('#clipCameraId').value.trim() || 'Unspecified camera');
    body.append('clip_start_time', document.querySelector('#clipStartTime').value);
    body.append('confidence_threshold', document.querySelector('#clipConfidence').value);
    setStatus(clipStatus, `Uploading ${file.name} to the cloud API. After upload, YOLO will analyze each decoded frame and ByteTrack will assign within-clip IDs.`, 'loading');
    clipProgressLabel.textContent = 'Uploading video to the configured API…';
    const result = await uploadClip(base, body, (loaded, total) => {
      const percent = Math.min(100, Math.round((loaded / total) * 100));
      clipProgress.value = percent;
      clipProgressPercent.textContent = `${percent}%`;
      clipProgressLabel.textContent = `Uploading ${file.name}…`;
    }, () => {
      clipProgress.removeAttribute('value');
      clipProgressPercent.textContent = '';
      clipProgressLabel.textContent = 'Upload complete · running YOLO + ByteTrack on the server…';
      setStatus(clipStatus, 'Video uploaded. Server is decoding frames and tracking vehicles; longer clips take more time.', 'loading');
    });
    const data = result.data;
    if (!result.ok) throw new Error(data.detail || `Inference API returned ${result.status}.`);
    const resolution = data.video_width && data.video_height ? `${data.video_width}×${data.video_height}` : 'resolution unavailable';
    document.querySelector('#clipSummary').textContent = `${data.filename} · ${data.unique_clip_tracks} vehicle track${data.unique_clip_tracks === 1 ? '' : 's'} · ${secondsLabel(data.video_duration_seconds)} · ${resolution} · ${data.video_fps} FPS · ${data.frames_processed} decoded frames · YOLO ${Math.round(Number(data.confidence_threshold) * 100)}% threshold · ${data.model} + ${data.tracker}`;
    const annotatedResponse = await apiFetch(new URL(data.annotated_video_url, base).toString());
    if (!annotatedResponse.ok) throw new Error(`Could not load the annotated clip (HTTP ${annotatedResponse.status}).`);
    if (annotatedVideoObjectUrl) URL.revokeObjectURL(annotatedVideoObjectUrl);
    annotatedVideoObjectUrl = URL.createObjectURL(await annotatedResponse.blob());
    document.querySelector('#annotatedVideo').src = annotatedVideoObjectUrl;
    document.querySelector('#annotatedVideo').load();
    document.querySelector('#clipPrivacy').textContent = data.privacy_note;
    renderTrackCards(document.querySelector('#clipTrackList'), data.tracks, 'No vehicle tracks were found in this clip.');
    clipResults.hidden = false;
    setStatus(clipStatus, 'Analysis complete. Sightings were saved to the API search index.', 'success');
    clipProgress.value = 100;
    clipProgressPercent.textContent = '100%';
    clipProgressLabel.textContent = 'Analysis complete';
    await checkApi();
  } catch (error) {
    setStatus(clipStatus, `Could not analyze this clip: ${error.message}. Start the API and check its address/CORS settings.`, 'warning');
    clipUploadProgress.hidden = true;
  } finally {
    button.disabled = false;
  }
});

document.querySelector('#searchForm').addEventListener('submit', async event => {
  event.preventDefault();
  try {
    const base = getApiBase();
    if (!await checkApi()) throw new Error('Connect a reachable VehicleTrace API above before searching.');
    const naturalQuery = document.querySelector('#naturalSearch').value.trim();
    setStatus(searchStatus, naturalQuery ? 'Understanding your vehicle description…' : 'Searching saved vehicle sightings…', 'loading');
    let response;
    if (naturalQuery) {
      response = await apiFetch(`${base}/api/search/natural`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: naturalQuery })
      });
    } else {
      const params = new URLSearchParams();
      const filters = [
        ['vehicle_type', document.querySelector('#searchType').value],
        ['colour', document.querySelector('#searchColour').value],
        ['camera_id', document.querySelector('#searchCamera').value.trim()],
        ['after_seconds', document.querySelector('#searchAfter').value]
      ];
      filters.forEach(([key, value]) => { if (value) params.set(key, value); });
      response = await apiFetch(`${base}/api/tracks?${params.toString()}`);
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `Search returned ${response.status}.`);
    renderTrackCards(document.querySelector('#searchResults'), data.tracks, 'No sightings match this description. Analyze a clip or start live tracking first, then try a simpler description.');
    const provider = data.provider ? ` · interpreted by ${data.provider === 'rules' ? 'built-in fallback' : data.provider === 'ollama' ? 'local Ollama' : data.provider}` : '';
    const applied = data.filters && Object.keys(data.filters).length ? ` · filters: ${Object.entries(data.filters).map(([k,v]) => `${k}: ${v}`).join(', ')}` : '';
    const resultMessage = data.count
      ? `${data.count} matching sighting${data.count === 1 ? '' : 's'} found${provider}${applied}. Review the timestamps, cameras and evidence crops.`
      : `No saved sightings match yet${provider}${applied}. Try a simpler description or analyze a clip first.`;
    setStatus(searchStatus, resultMessage, data.count ? 'success' : '');
  } catch (error) {
    setStatus(searchStatus, `Could not search sightings: ${error.message}. Check the API address and start the service.`, 'warning');
  }
});

async function connectionChanged(message) {
  if (liveActive || liveSessionId) await stopLive({ message });
  apiOnline = false;
  failedChecks = 0;
  await checkApi();
}

// API address is fixed in config.js; only the optional API key can change.

apiKeyInput.addEventListener('change', () => {
  rememberConnection();
  apiOnline = false;
  void checkApi();
});

document.querySelector('#copyLinkBtn').addEventListener('click', async () => {
  let link;
  try {
    const params = new URLSearchParams();
    const key = apiKeyInput.value.trim();
    if (key) params.set('key', key);
    link = `${location.origin}${location.pathname}${key ? '#' + params : ''}`;
  } catch (error) {
    setApiStatus(false, 'Invalid API address', error.message);
    return;
  }
  try {
    await navigator.clipboard.writeText(link);
    apiHint.textContent = 'Device link copied. It contains your API key: share it privately, only with your own devices.';
  } catch {
    window.prompt('Copy this private device link (it contains your API key):', link);
  }
});

document.querySelector('#forgetKeyBtn').addEventListener('click', () => {
  apiKeyInput.value = '';
  rememberConnection();
  void connectionChanged('API key removed from this device.');
});

// API endpoint cannot be overridden by URL fragments or stale local storage.

checkApi();
window.addEventListener('online', () => { void checkApi(); });
window.addEventListener('offline', () => {
  apiOnline = false;
  setApiStatus(false, 'This device is offline', 'It reconnects automatically when the network returns.');
});
window.addEventListener('pageshow', () => { void checkApi(); });
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible') void checkApi();
});
