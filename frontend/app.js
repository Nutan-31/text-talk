// TextTalk frontend logic. Restyle index.html and style.css freely; keep this file's
// API calls and the element ids listed in index.html.

// Same origin by default (python src/api.py serves this page). If you serve the page from
// another port (for example a Vite dev server), set this to "http://127.0.0.1:8000".
const API_BASE = "";

const MAX_RECORD_MS = 12000; // matches the 12 s limit of the Python microphone mode

const els = {
  conversation: document.getElementById("conversation"),
  hint: document.getElementById("empty-hint"),
  form: document.getElementById("text-form"),
  input: document.getElementById("text-input"),
  send: document.getElementById("send-btn"),
  mic: document.getElementById("mic-btn"),
  micLabel: document.querySelector("#mic-btn .mic-label"),
  status: document.getElementById("status"),
  speak: document.getElementById("speak-toggle"),
};

let recorder = null;
let chunks = [];
let stream = null;
let stopTimer = null;
let busy = false;

// ---------- UI helpers (textContent only, so replies can never inject HTML) ----------

function setStatus(text) {
  els.status.textContent = text || "";
}

function setBusy(value) {
  busy = value;
  els.send.disabled = value;
  els.input.disabled = value;
  els.mic.disabled = value && !recorder; // the mic stays clickable while recording to stop it
}

function addMessage(kind, text) {
  if (els.hint) { els.hint.remove(); els.hint = null; }
  const div = document.createElement("div");
  div.className = "msg " + kind;
  const body = document.createElement("div");
  body.className = "msg-text";
  body.textContent = text;
  div.appendChild(body);
  els.conversation.appendChild(div);
  els.conversation.scrollTop = els.conversation.scrollHeight;
  return div;
}

function addBotResult(result) {
  const div = addMessage("bot", result.reply);
  const meta = document.createElement("div");
  meta.className = "meta";
  if (!result.understood) meta.classList.add("unsure-panel");

  const head = document.createElement("div");
  head.className = "insight-head";
  const label = document.createElement("div");
  label.className = "insight-label";
  const dot = document.createElement("span");
  dot.className = "insight-dot";
  const labelText = document.createElement("span");
  labelText.className = "insight-title";
  labelText.textContent = result.understood ? `Intent: ${prettyIntent(result.intent)}` : "Not sure";
  label.appendChild(dot);
  label.appendChild(labelText);
  const confidence = document.createElement("div");
  confidence.className = "confidence-value";
  confidence.textContent = result.understood ? percent(result.confidence) : `${percent(result.confidence)} confidence`;
  head.appendChild(label);
  head.appendChild(confidence);
  meta.appendChild(head);

  const track = document.createElement("div");
  track.className = "confidence-track";
  const fill = document.createElement("div");
  fill.className = "confidence-fill";
  fill.style.width = percent(result.confidence);
  track.appendChild(fill);
  meta.appendChild(track);

  if (result.top3 && result.top3.length) {
    const list = document.createElement("div");
    list.className = "ranked-list";
    result.top3.forEach((item, index) => {
      const li = document.createElement("div");
      li.className = "ranked-row";
      const rank = document.createElement("span");
      rank.className = "rank";
      rank.textContent = String(index + 1).padStart(2, "0");
      const intent = document.createElement("strong");
      intent.textContent = prettyIntent(item.intent);
      const score = document.createElement("span");
      score.className = "rank-percent";
      score.textContent = percent(item.confidence);
      li.appendChild(rank);
      li.appendChild(intent);
      li.appendChild(score);
      list.appendChild(li);
    });
    meta.appendChild(list);
  }
  div.appendChild(meta);
}

function prettyIntent(name) {
  return String(name || "").replace(/_/g, " ").replace(/\?/g, "").trim();
}

function percent(x) {
  return Math.round((Number(x) || 0) * 100) + "%";
}

// ---------- Speech output (browser built-in text-to-speech) ----------

function speak(text) {
  if (!els.speak.checked || !("speechSynthesis" in window) || !text) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = "en-US";
  window.speechSynthesis.speak(utterance);
}

// ---------- API calls ----------

async function readError(response) {
  try {
    const data = await response.json();
    if (data && data.detail) return String(data.detail);
  } catch (_) { /* not JSON */ }
  return `Request failed (${response.status}).`;
}

async function handleResponse(response, userText) {
  if (!response.ok) throw new Error(await readError(response));
  const result = await response.json();
  if (userText === null) {
    // Voice input: show what was heard as the user's message.
    addMessage("user", result.heard || "(nothing heard)");
  }
  addBotResult(result);
  speak(result.reply);
}

async function askText(text) {
  addMessage("user", text);
  const response = await fetch(`${API_BASE}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  await handleResponse(response, text);
}

// Browsers record compressed audio (webm/opus). Converting it to plain 16 kHz mono WAV here
// means the server can read it with no audio decoder library, which is the part that breaks
// on some computers.
async function toWav16k(blob) {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  let decoded;
  try {
    decoded = await ctx.decodeAudioData(await blob.arrayBuffer());
  } finally {
    ctx.close();
  }
  const frames = Math.max(1, Math.ceil(decoded.duration * 16000));
  const offline = new OfflineAudioContext(1, frames, 16000); // 1 channel: stereo is averaged
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start();
  const rendered = await offline.startRendering();
  return encodeWav(rendered.getChannelData(0), 16000);
}

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const text = (offset, s) => { for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i)); };
  text(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, "WAVE");
  text(12, "fmt ");
  view.setUint32(16, 16, true);          // fmt chunk size
  view.setUint16(20, 1, true);           // PCM
  view.setUint16(22, 1, true);           // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);           // bytes per frame
  view.setUint16(34, 16, true);          // bits per sample
  text(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

async function askAudio(blob) {
  const form = new FormData();
  try {
    form.append("audio", await toWav16k(blob), "speech.wav");
  } catch (_) {
    form.append("audio", blob, "speech.webm"); // fall back to the raw recording
  }
  const response = await fetch(`${API_BASE}/ask-audio`, { method: "POST", body: form });
  await handleResponse(response, null);
}

async function run(task) {
  setBusy(true);
  try {
    await task();
    setStatus("");
  } catch (err) {
    addMessage("error", err.message || "Something went wrong.");
    setStatus("");
  } finally {
    setBusy(false);
    if (!recorder) els.input.focus();
  }
}

// ---------- Typed questions ----------

els.form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = els.input.value.trim();
  if (!text || busy) return;
  els.input.value = "";
  setStatus("Thinking...");
  run(() => askText(text));
});

// ---------- Voice questions ----------

function pickMimeType() {
  const options = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
  return options.find((t) => window.MediaRecorder && MediaRecorder.isTypeSupported(t)) || "";
}

function setRecordingUi(on) {
  els.mic.setAttribute("aria-pressed", String(on));
  els.micLabel.textContent = on ? "Stop" : "Speak";
}

async function startRecording() {
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    addMessage("error", "This browser cannot record audio. Use Chrome or Edge, or type your question.");
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    addMessage("error", "Microphone access was blocked. Allow the microphone for this site, or type your question.");
    return;
  }
  chunks = [];
  const mimeType = pickMimeType();
  recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
  recorder.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
  recorder.onstop = onRecordingStopped;
  recorder.start();
  setRecordingUi(true);
  setStatus("Listening... click Stop when you finish.");
  stopTimer = setTimeout(stopRecording, MAX_RECORD_MS);
}

function stopRecording() {
  clearTimeout(stopTimer);
  if (recorder && recorder.state !== "inactive") recorder.stop();
}

function onRecordingStopped() {
  const type = (recorder && recorder.mimeType) || "audio/webm";
  const blob = new Blob(chunks, { type });
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  recorder = null;
  setRecordingUi(false);
  if (!blob.size) {
    setStatus("");
    return;
  }
  setStatus("Transcribing...");
  run(() => askAudio(blob));
}

els.mic.addEventListener("click", () => {
  if (recorder) {
    stopRecording();
  } else if (!busy) {
    window.speechSynthesis && window.speechSynthesis.cancel();
    startRecording();
  }
});
