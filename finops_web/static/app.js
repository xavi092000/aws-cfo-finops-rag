"use strict";

/* ------------------------------------------------------------------ state */
const $ = (id) => document.getElementById(id);
const usd = (n) => new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).format(Number(n) || 0);
const pct = (n) => (Number.isFinite(Number(n)) ? Number(n).toFixed(2) + "%" : "—");
const BLOCK_WEEKS = { A: [1, 2, 3, 4], B: [5, 6, 7, 8], C: [9, 10, 11, 12] };
const MONTH_OPTIONS = [
  ["A", "A · Month 1"], ["B", "B · Month 2"], ["C", "C · Month 3"],
  ["AB", "AB · Months 1–3 (legacy composite)"], ["BC", "BC · Months 2–3 (legacy composite)"],
  ["ABC", "ABC · All months 1–3 (legacy composite)"],
];

const state = {
  mode: "weeks",
  drafts: {
    days: { block: "A", week: 1, days: 1 },
    weeks: { block: "A", weeks: [] },
    months: { monthly_block: "A" },
  },
  validated: null,
  validationSeq: 0,
  validationTimer: null,
  preview: null,
  previewSeq: 0,
  previewLoading: false,
  experience: "guided",
  guidedStep: 1,
  maxStepReached: 1,
  displayName: "",
  token: "",
  report: null,
  groqReady: false,
  voices: {},
  voiceContract: null,
  sid: null,
  sessionEpoch: 0,
  selection: null,
  analysis: null,
  analysisEpoch: 0,
  busy: false,
  asking: false,
  draftDirty: false,
  refreshMode: "manual",
  refreshState: null,
  refreshPollTimer: null,
  operationPreview: null,
  opPreviewLoading: false,
  opExecuting: false,
  live: {enabled: false, configured: false, preview: null, busy: false, job: null},
  narration: { segments: [], activeIndex: -1, activeChart: null },
  playback: { epoch: 0, source: null, active: false, paused: false, fetching: false, suspendedVoice: false, abort: null, url: null, segmentIndex: null, analysisId: null },
  voice: {
    active: false, initing: false, startToken: 0, suspended: false, transcribing: false,
    pending: null, mode: "dictation", vad: null, stream: null, context: null, source: null,
    node: null, gain: null, utterance: 0, abort: null, speaking: false, note: "",
    sessionEpoch: 0,
  },
};

/* ------------------------------------------------------------------ helpers */
function notice(message = "") { $("notice").textContent = message; }
function el(tag, attrs, children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [key, value] of Object.entries(attrs)) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else if (key === "dataset") Object.assign(node.dataset, value);
      else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : String(value));
    }
  }
  const list = Array.isArray(children) ? children : (children === null || children === undefined ? [] : [children]);
  for (const child of list) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}
function language() { return $("language").value === "fr" ? "fr" : "en"; }
function ttsEnabled() { return $("autoplay").checked; }
function ttsAvailable() { return ttsEnabled() && !!state.voices[language()]; }
function draftKey(draft) { return JSON.stringify(draft); }
function currentDraft() {
  if (state.mode === "days") {
    return {
      mode: "days",
      block: $("day-block") ? $("day-block").value : state.drafts.days.block,
      week: $("week") ? Number($("week").value) : state.drafts.days.week,
      days: $("days") ? Number($("days").value) : state.drafts.days.days,
    };
  }
  if (state.mode === "weeks") {
    const weeks = $("week-checks")
      ? Array.from($("week-checks").querySelectorAll("input:checked")).map((i) => Number(i.value)).sort((a, b) => a - b)
      : state.drafts.weeks.weeks;
    return { mode: "weeks", block: $("week-block") ? $("week-block").value : state.drafts.weeks.block, weeks };
  }
  return { mode: "months", monthly_block: $("monthly-block") ? $("monthly-block").value : state.drafts.months.monthly_block };
}
function isValidatedCurrent() {
  return !!state.validated && state.validated.draftKey === draftKey(currentDraft());
}
function previewReady() {
  return !!(state.preview && isValidatedCurrent() && state.preview.key === state.validated.draftKey);
}

async function api(path, { method = "GET", body, raw = false, audio = false, timeout = 0, signal } = {}) {
  const controller = new AbortController();
  let timer = null;
  let timedOut = false;
  const forwardAbort = () => { try { controller.abort(); } catch { /* already aborted */ } };
  if (signal) {
    if (signal.aborted) controller.abort();
    else signal.addEventListener("abort", forwardAbort, { once: true });
  }
  if (timeout > 0) {
    timer = setTimeout(() => { timedOut = true; controller.abort(); }, timeout);
  }
  const headers = {};
  if (state.token) headers.Authorization = "Bearer " + state.token;
  if (body !== undefined && body !== null) headers["Content-Type"] = raw ? "audio/wav" : "application/json";
  try {
    const response = await fetch(path, {
      method, headers, cache: "no-store", signal: controller.signal,
      body: body === undefined || body === null ? undefined : (raw ? body : JSON.stringify(body)),
    });
    if (!response.ok) {
      let payload = null;
      try { payload = await response.json(); } catch { /* non JSON error */ }
      const info = payload && payload.error ? payload.error : null;
      const message = (info && info.message) || (payload && typeof payload.detail === "string" ? payload.detail : null)
        || "Request failed (" + response.status + ")";
      const error = new Error(message);
      error.status = response.status;
      error.code = info && info.code ? info.code : "http_" + response.status;
      error.details = info ? info.details : null;
      throw error;
    }
    return audio ? await response.blob() : await response.json();
  } catch (error) {
    if (error && error.code) throw error;
    if (timedOut) {
      const timeoutError = new Error("Request timed out");
      timeoutError.code = "timeout";
      throw timeoutError;
    }
    if (error && error.name === "AbortError") {
      const aborted = new Error("Request cancelled");
      aborted.code = "aborted";
      throw aborted;
    }
    const network = new Error("Connection unavailable");
    network.code = "network";
    throw network;
  } finally {
    if (timer) clearTimeout(timer);
    if (signal) signal.removeEventListener("abort", forwardAbort);
  }
}

/* ------------------------------------------------------------ presentation */
function updateGreeting() {
  const name = state.displayName.trim();
  $("greeting").textContent = name ? "Welcome, " + name + "." : "";
  $("side-name").textContent = "Local display name: " + (name || "not set");
  $("side-mode").textContent = state.experience === "guided" ? "Guided Mode" : "Expert Mode";
  $("experience-badge").textContent = state.experience === "guided" ? "Guided Mode" : "Expert Mode";
}
function updateRuleNote() {
  const note = $("period-rule-note");
  if (state.mode === "days") {
    const draft = currentDraft();
    const limit = draft.week === 1 ? 4 : 6;
    note.textContent = draft.week === 1
      ? "Week 1 starts Wednesday (holiday shutdown): Monday and Tuesday are closed; choose 1–4 consecutive operational days (Wednesday–Saturday)."
      : "Week " + draft.week + ": choose 1–6 consecutive operational days (Monday–Saturday).";
    const count = $("days");
    if (count) {
      const selected = Math.min(Number(draft.days) || 1, limit);
      count.innerHTML = "";
      for (let i = 1; i <= limit; i += 1) count.append(el("option", { value: i, selected: i === selected, text: i + " day" + (i > 1 ? "s" : "") }));
    }
  } else if (state.mode === "weeks") {
    const draft = currentDraft();
    note.textContent = "Block " + draft.block + " contains weeks " + BLOCK_WEEKS[draft.block].join(", ")
      + ". Choose 1–3 consecutive weeks. " + (draft.weeks.includes(1)
        ? "Reminder: Week 1 includes the holiday shutdown, so Monday and Tuesday are not operational."
        : "Week 1 reminder applies automatically if week 1 is selected.");
  } else {
    const block = currentDraft().monthly_block;
    note.textContent = ["A", "AB", "ABC"].includes(block)
      ? "Monthly block " + block + " includes Week 1: Monday and Tuesday of Week 1 are non-operational due to the holiday shutdown. Composite blocks AB/BC/ABC are legacy-valid and mapped to week ranges for the frozen engine."
      : "Monthly block " + block + " selected. Allowed monthly values are A, B, C, AB, BC and ABC only.";
  }
}
function renderPeriodFields() {
  const box = $("period-fields");
  box.replaceChildren();
  $("modes").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.mode === state.mode));
  if (state.mode === "days") {
    const draft = state.drafts.days;
    const block = el("select", { id: "day-block", "aria-label": "Days block" });
    for (const key of ["A", "B", "C"]) block.append(el("option", { value: key, selected: key === draft.block, text: key + " · weeks " + BLOCK_WEEKS[key][0] + "–" + BLOCK_WEEKS[key][3] }));
    const week = el("select", { id: "week", "aria-label": "Week inside the selected block" });
    const allowed = BLOCK_WEEKS[draft.block] || BLOCK_WEEKS.A;
    const selectedWeek = allowed.includes(draft.week) ? draft.week : allowed[0];
    for (const w of allowed) week.append(el("option", { value: w, selected: w === selectedWeek, text: "Week " + w }));
    const days = el("select", { id: "days", "aria-label": "Consecutive operational days" });
    box.append(
      el("label", { for: "day-block", text: "Block" }), block,
      el("label", { for: "week", text: "Week in block" }), week,
      el("label", { for: "days", text: "Number of consecutive operational days" }), days,
    );
    state.drafts.days.week = selectedWeek;
    updateRuleNote();
    block.addEventListener("change", () => {
      state.drafts.days.block = block.value;
      state.drafts.days.week = BLOCK_WEEKS[block.value][0];
      renderPeriodFields();
      onDraftChanged();
    });
    week.addEventListener("change", () => {
      state.drafts.days.week = Number(week.value);
      state.drafts.days.days = Math.min(state.drafts.days.days, Number(week.value) === 1 ? 4 : 6);
      updateRuleNote();
      if ($("days")) {
        const prior = state.drafts.days.days;
        Array.from($("days").options).forEach((o) => { if (Number(o.value) === prior) $("days").value = String(prior); });
      }
      onDraftChanged();
    });
    if ($("days")) $("days").addEventListener("change", () => {
      state.drafts.days.days = Number($("days").value);
      onDraftChanged();
    });
  } else if (state.mode === "weeks") {
    const draft = state.drafts.weeks;
    const block = el("select", { id: "week-block", "aria-label": "Weeks block" });
    for (const key of ["A", "B", "C"]) block.append(el("option", { value: key, selected: key === draft.block, text: key + " · weeks " + BLOCK_WEEKS[key][0] + "–" + BLOCK_WEEKS[key][3] }));
    const grid = el("div", { class: "week-grid", id: "week-checks", role: "group", "aria-label": "Consecutive weeks in block" });
    const selected = new Set(draft.weeks.filter((w) => BLOCK_WEEKS[draft.block].includes(w)));
    for (const w of BLOCK_WEEKS[draft.block]) {
      const input = el("input", { type: "checkbox", value: w, checked: selected.has(w) });
      input.addEventListener("change", () => {
        const checked = Array.from(grid.querySelectorAll("input:checked")).map((i) => Number(i.value));
        if (checked.length > 3) { input.checked = false; notice("You cannot select more than three weeks."); }
        state.drafts.weeks.weeks = Array.from(grid.querySelectorAll("input:checked")).map((i) => Number(i.value)).sort((a, b) => a - b);
        updateRuleNote();
        onDraftChanged();
      });
      grid.append(el("label", { class: "week-check" }, [input, " Week " + w]));
    }
    box.append(el("label", { for: "week-block", text: "Block" }), block,
      el("label", { text: "Weeks in this block (1–3 consecutive)" }), grid);
    updateRuleNote();
    block.addEventListener("change", () => {
      state.drafts.weeks.block = block.value;
      state.drafts.weeks.weeks = [];
      renderPeriodFields();
      onDraftChanged();
    });
  } else {
    const draft = state.drafts.months;
    const select = el("select", { id: "monthly-block", "aria-label": "Monthly block" });
    for (const [value, label] of MONTH_OPTIONS) select.append(el("option", { value, selected: value === draft.monthly_block, text: label }));
    box.append(el("label", { for: "monthly-block", text: "Monthly block" }), select);
    updateRuleNote();
    select.addEventListener("change", () => { state.drafts.months.monthly_block = select.value; updateRuleNote(); onDraftChanged(); });
  }
}

function setValidation(kind, message) {
  const box = $("selection-validation");
  box.className = "validation " + (kind || "");
  box.textContent = message || "";
}
function clearValidatedForDraft() {
  state.validated = null;
  state.preview = null;
  setValidation("", "");
  $("preview-summary").textContent = "Validate a period to compute the local preview.";
  $("preview-summary").classList.add("muted");
  $("review-selection").textContent = "No validated selection yet.";
  $("apply").disabled = true;
}
function onDraftChanged() {
  clearValidatedForDraft();
  notice("");
  invalidateOperationForParameterChange("");
  if (state.sid) {
    state.draftDirty = true;
    stopAllAudio();
    notice("Selection changed — the displayed analysis is from the previous period. Use Apply period to refresh the session.");
  }
  scheduleValidation();
  sync();
}
function scheduleValidation() {
  clearTimeout(state.validationTimer);
  state.validationTimer = setTimeout(() => { void validateDraft(); }, 180);
}
async function validateDraft() {
  const draft = currentDraft();
  state.drafts[draft.mode] = Object.assign({}, state.drafts[draft.mode], draft);
  const key = draftKey(draft);
  if (draft.mode === "weeks" && (!draft.weeks || draft.weeks.length === 0)) {
    setValidation("", "Choose 1 to 3 consecutive weeks inside block " + draft.block + ".");
    clearValidatedForDraft();
    sync();
    return null;
  }
  const seq = ++state.validationSeq;
  setValidation("pending", "Validating selection…");
  try {
    const out = await api("/ui-api/selection/validate", { method: "POST", body: draft });
    if (seq !== state.validationSeq || key !== draftKey(currentDraft())) return null;
    state.validated = { draftKey: key, selection: out.selection, label: out.label, message: out.message };
    setValidation("ok", out.message);
    $("review-selection").textContent = "Validated selection: " + out.label + " (" + draft.mode + ")";
    sync();
    await loadPreview();
    return state.validated;
  } catch (error) {
    if (seq !== state.validationSeq || key !== draftKey(currentDraft())) return null;
    state.validated = null;
    state.preview = null;
    setValidation("error", error.message || "Invalid selection");
    sync();
    return null;
  }
}
async function loadPreview(force = false) {
  if (!isValidatedCurrent()) return null;
  if (!force && previewReady()) return state.preview;
  const key = state.validated.draftKey;
  const seq = ++state.previewSeq;
  state.previewLoading = true;
  $("preview-summary").className = "preview-summary muted";
  $("preview-summary").textContent = "Loading local preview (CSV only)…";
  sync();
  try {
    const analysis = await api("/ui-api/analysis", { method: "POST", body: state.validated.selection });
    validateAnalysisShape(analysis);
    if (seq !== state.previewSeq || key !== draftKey(currentDraft())) return null;
    state.preview = { key, analysis, selection: state.validated.selection };
    renderPreviewSummary(analysis);
    return state.preview;
  } catch (error) {
    if (seq !== state.previewSeq) return null;
    state.preview = null;
    $("preview-summary").className = "preview-summary error-box";
    $("preview-summary").textContent = "Local preview unavailable: " + (error.message || "error");
    notice("Local preview unavailable: " + (error.message || "error"));
    return null;
  } finally {
    if (seq === state.previewSeq) { state.previewLoading = false; sync(); }
  }
}
function validateAnalysisShape(analysis) {
  if (!analysis || typeof analysis !== "object" || typeof analysis.analysis_id !== "string") throw new Error("Unexpected local analysis format.");
  for (const scope of ["products", "internal"]) {
    const item = analysis.preview && analysis.preview[scope];
    for (const key of ["actual_cost_usd", "allocated_budget_usd", "variance_usd"]) {
      if (!item || !Number.isFinite(item[key])) throw new Error("Local preview has unexpected data.");
    }
  }
  if (!analysis.charts || typeof analysis.charts !== "object" || !analysis.narration || !Array.isArray(analysis.narration.segments)) {
    throw new Error("Local analysis charts or narration are missing.");
  }
}
function renderPreviewSummary(analysis) {
  const box = $("preview-summary");
  box.className = "preview-summary";
  box.replaceChildren();
  const p = analysis.preview;
  box.append(
    el("div", { class: "preview-label" }, [el("strong", { text: analysis.label || p.label || "Selected period" }), el("span", { class: "badge sim", text: "SIMULATION · LOCAL CSV" })]),
    el("p", { class: "muted", text: "Local preview only — no Athena query and no Power BI refresh or filter synchronization." }),
    el("div", { class: "preview-grid" }, [
      el("div", {}, [el("span", { class: "muted", text: "Products actual" }), el("strong", { text: usd(p.products.actual_cost_usd) })]),
      el("div", {}, [el("span", { class: "muted", text: "Internal actual" }), el("strong", { text: usd(p.internal.actual_cost_usd) })]),
      el("div", {}, [el("span", { class: "muted", text: "Total budget" }), el("strong", { text: usd(p.products.allocated_budget_usd + p.internal.allocated_budget_usd) })]),
      el("div", {}, [el("span", { class: "muted", text: "Total variance" }), el("strong", { text: usd(p.products.variance_usd + p.internal.variance_usd) })]),
    ]),
  );
}

/* ------------------------------------------------------- navigation & sync */
function renderStepper() {
  const guided = state.experience === "guided";
  const items = Array.from($("stepper").querySelectorAll("button[data-step-target]"));
  for (const button of items) {
    const step = Number(button.dataset.stepTarget);
    const done = state.maxStepReached >= step && step !== state.guidedStep;
    const active = state.experience === "guided" ? step === state.guidedStep : step === Math.min(state.guidedStep, state.maxStepReached);
    button.classList.toggle("active", guided && step === state.guidedStep);
    button.classList.toggle("done", guided && step < state.guidedStep);
    button.classList.toggle("expert-link", !guided);
    button.disabled = guided && step > state.maxStepReached;
    if (guided && step === state.guidedStep) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
    if (done) button.dataset.done = "true"; else delete button.dataset.done;
    if (active) button.dataset.reached = "true"; else delete button.dataset.reached;
  }
}
function applyVisibility() {
  const guided = state.experience === "guided";
  for (const node of document.querySelectorAll(".guided-only")) node.hidden = !guided;
  const steps = Array.from(document.querySelectorAll(".wizard-step"));
  for (const step of steps) {
    const number = Number(step.dataset.step);
    step.hidden = guided ? number !== state.guidedStep : false;
  }
  $("step-dashboard").hidden = guided ? state.guidedStep !== 4 : false;
  $("conversation").hidden = guided ? state.guidedStep !== 5 : false;
  $("wizard-later-actions").hidden = guided ? state.guidedStep !== 4 : true;
  renderStepper();
  updateGreeting();
}
function goToStep(step) {
  if (state.experience === "guided") {
    const target = Math.max(1, Math.min(5, Number(step) || 1));
    if (target > state.maxStepReached) return;
    if (target !== state.guidedStep) {
      stopAllAudio();
      if (target !== 5) stopVoiceCapture();
    }
    state.guidedStep = target;
  }
  applyVisibility();
  if (state.experience === "expert") {
    const map = { 1: "step-welcome", 2: "step-period", 3: "step-review", 4: "step-dashboard", 5: "conversation" };
    const node = $(map[step]);
    if (node) node.scrollIntoView({ behavior: "smooth", block: "start" });
  }
  sync();
}
function sync() {
  const busy = state.busy;
  const nameOk = !!state.displayName.trim();
  const validated = isValidatedCurrent();
  const session = !!state.sid && !state.draftDirty;
  const voice = state.voice;
  const pb = state.playback;
  $("auth").disabled = busy || voice.initing;
  $("welcome-continue").disabled = busy || !nameOk;
  $("display-name").disabled = busy;
  $("experience-guided").disabled = busy;
  $("experience-expert").disabled = busy;
  $("modes").querySelectorAll("button").forEach((b) => { b.disabled = busy; });
  $("period-fields").querySelectorAll("input,select").forEach((n) => { n.disabled = busy; });
  $("period-back").disabled = busy;
  $("period-continue").disabled = busy || !nameOk || !validated;
  $("review-back").disabled = busy;
  $("preview-reload").disabled = busy || state.previewLoading || !validated;
  $("apply").disabled = busy || state.previewLoading || !nameOk || !previewReady();
  $("dashboard-back").disabled = busy;
  $("dashboard-continue").disabled = busy;
  $("intro-listen").disabled = !ttsAvailable();
  $("intro-stop").disabled = !(pb.source === "intro" && (pb.active || pb.fetching));
  $("language").disabled = false;
  $("autoplay").disabled = false;
  $("mode-dictation").disabled = false;
  $("mode-handsfree").disabled = false;
  const voiceStepOk = state.experience === "expert" || state.guidedStep === 5;
  $("voice-enable").disabled = busy || !state.sid || !state.groqReady || voice.initing || voice.active || state.draftDirty
    || state.playback.active || state.playback.fetching || !voiceStepOk;
  $("voice-disable").disabled = !(voice.active || voice.initing);
  $("voice-cancel").disabled = !(voice.active && (voice.transcribing || !!voice.pending || voice.speaking || !!voice.abort));
  $("voice-enable").title = !state.groqReady ? "Groq transcription is not configured on the server"
    : !state.sid ? "Apply a period first" : state.draftDirty ? "Apply the modified period first"
    : !voiceStepOk ? "Continue to the Ask CFO step to enable the microphone" : "Explicit microphone activation";
  $("question").disabled = !state.sid || state.asking || busy;
  $("send").disabled = !session || busy || state.asking || !$("question").value.trim();
  $("cancel").disabled = !(state.asking && state.sid);
  $("suggestions").querySelectorAll("button").forEach((b) => { b.disabled = !session || busy || state.asking; });
  $("report").disabled = !state.report;
  $("narrate").disabled = !state.sid || busy || state.asking || state.draftDirty;
  $("preview-update").disabled = !state.sid || busy || state.opExecuting || state.opPreviewLoading || state.draftDirty || !state.analysis;
  $("preview-refresh").disabled = !state.sid || busy || state.opExecuting || state.opPreviewLoading || state.draftDirty || !state.analysis;
  $("refresh-stop").disabled = !(state.refreshState && state.refreshState.stop_available) || state.opExecuting;
  $("refresh-manual").disabled = busy || state.opExecuting;
  $("refresh-auto").disabled = busy || state.opExecuting;
  const exec = $("op-execute");
  const confirmBox = $("op-confirm");
  if (exec) exec.disabled = !confirmBox || !confirmBox.checked || state.opExecuting || state.busy;
  if (confirmBox) confirmBox.disabled = state.opExecuting || state.busy;
  const segments = state.narration.segments;
  const hasSegments = segments.length > 0 && state.narration.activeIndex >= 0 && !!state.analysis && !state.draftDirty;
  const narrPlaying = pb.source === "narration" && (pb.active || pb.fetching);
  $("narrate-play").disabled = !hasSegments || !ttsAvailable() || busy || (pb.fetching && pb.source === "narration") || (pb.active && pb.source === "narration" && !pb.paused);
  $("narrate-play").textContent = (pb.active && pb.source === "narration" && pb.paused) ? "▶ Resume segment" : "▶ Read active segment";
  $("narrate-pause").disabled = !(pb.active && pb.source === "narration");
  $("narrate-pause").textContent = (pb.active && pb.source === "narration" && pb.paused) ? "Resume" : "Pause";
  $("narrate-stop").disabled = !narrPlaying && !(pb.fetching && pb.source === "narration");
  $("narrate-next").disabled = !hasSegments || state.narration.activeIndex >= segments.length - 1 || (pb.fetching && pb.source === "narration");
  $("narration-steps").querySelectorAll("button").forEach((b) => { b.disabled = !hasSegments; });
  $("stop-audio").disabled = !(pb.active || pb.fetching);
  document.querySelectorAll(".listen-answer").forEach((button) => {
    button.disabled = !ttsAvailable() || button.dataset.sid !== state.sid;
  });
  syncLive();
  renderStepper();
  updateVoiceState();
}

/* --------------------------------------------------------------- apply flow */
async function applyPeriod() {
  if (state.busy) return;
  if (!state.displayName.trim()) { notice("Enter a local display name first (greeting only, not authentication)."); $("display-name").focus(); return; }
  if (!isValidatedCurrent()) {
    const validated = await validateDraft();
    if (!validated) { notice("Fix the period selection before applying."); return; }
  }
  if (!isValidatedCurrent()) return;
  const selection = state.validated.selection;
  const key = state.validated.draftKey;
  state.busy = true;
  notice("");
  $("op-result").textContent = "";
  stopVoiceCapture("Microphone off — period applied");
  stopAllAudio();
  clearNarration();
  sync();
  const epoch = ++state.analysisEpoch;
  try {
    const analysis = await api("/ui-api/analysis", { method: "POST", body: selection, timeout: 30000 });
    validateAnalysisShape(analysis);
    if (epoch !== state.analysisEpoch) return;
    const created = await api("/v1/sessions", { method: "POST", body: selection, timeout: 30000 });
    if (!created || typeof created.session_id !== "string" || !created.session_id) throw new Error("No session returned by the API.");
    const old = state.sid;
    state.sid = created.session_id;
    state.sessionEpoch += 1;
    state.selection = selection;
    state.analysis = analysis;
    state.preview = { key, analysis, selection };
    state.draftDirty = false;
    clearOperationUI();
    state.refreshState = null;
    renderRefreshState();
    $("side-session").textContent = "Session " + state.sid.slice(0, 8) + " · " + (analysis.label || "selected period");
    const container = $("messages");
    container.replaceChildren();
    const name = state.displayName.trim();
    addMessage("CFO", "Welcome " + name + ". Period applied: " + (analysis.label || "selected period")
      + ". Simulation mode: charts and narration use the local CSV preview, not live Power BI. Ask a question in text or enable the microphone.", { note: "greeting" });
    $("question").value = "";
    $("voice-transcript").textContent = "—";
    renderAnalysis(analysis);
    if (old && old !== state.sid) {
      try { await api("/v1/sessions/" + encodeURIComponent(old), { method: "DELETE", timeout: 15000 }); }
      catch { notice("Previous session could not be closed automatically; it will expire with the server process."); }
    }
    if (epoch !== state.analysisEpoch) return;
    if (state.experience === "guided") {
      state.guidedStep = 4;
      state.maxStepReached = Math.max(state.maxStepReached, 4);
    }
    applyVisibility();
    await fetchRefreshState();
  } catch (error) {
    if (epoch === state.analysisEpoch) notice(error.message || "Could not apply period.");
  } finally {
    if (epoch === state.analysisEpoch) { state.busy = false; sync(); updateVoiceState(); }
  }
}

/* -------------------------------------------------------------- dashboard */
function renderBreakdown(preview) {
  const box = $("breakdown");
  box.replaceChildren();
  box.className = "";
  const head = el("div", { class: "breakrow breakhead" });
  for (const text of ["Dataset", "Actual cost", "Actual", "Budget"]) head.append(el("span", { text, class: text === "Actual" || text === "Budget" ? "amount" : "" }));
  box.append(head);
  const max = Math.max(1, preview.products.actual_cost_usd, preview.internal.actual_cost_usd);
  for (const [name, item] of [["Products", preview.products], ["Internal", preview.internal]]) {
    const row = el("div", { class: "breakrow" });
    const bar = el("div", { class: "bar" });
    bar.style.width = Math.max(0, Math.min(100, 100 * item.actual_cost_usd / max)) + "%";
    row.append(
      el("strong", { text: name }),
      el("div", { class: "bar-bg" }, [bar]),
      el("span", { class: "amount", text: usd(item.actual_cost_usd) }),
      el("span", { class: "amount", text: usd(item.allocated_budget_usd) }),
    );
    box.append(row);
  }
}
function chartBarRow(label, value, max, display, detail) {
  const bar = el("div", { class: "bar chart-bar" });
  const width = max > 0 ? Math.max(0, Math.min(100, Math.abs(value) / max * 100)) : 0;
  bar.style.width = width + "%";
  if (value < 0) bar.classList.add("negative-bar");
  return el("div", { class: "chart-row", title: detail || "" }, [
    el("span", { class: "chart-label", text: label }),
    el("div", { class: "bar-bg chart-track" }, [bar]),
    el("span", { class: "amount", text: display }),
  ]);
}
function renderCharts(analysis) {
  const box = $("charts");
  box.replaceChildren();
  const charts = analysis.charts || {};
  const order = ["product", "service", "trend"];
  let rendered = 0;
  for (const id of order) {
    const chart = charts[id];
    if (!chart) continue;
    rendered += 1;
    const card = el("article", { class: "chart-card", dataset: { chart: id }, role: "group", "aria-label": chart.title });
    const select = el("button", { type: "button", class: "chart-select secondary", dataset: { chartSelect: id }, text: "Select for narration" });
    select.addEventListener("click", (event) => { event.stopPropagation(); selectChart(id); });
    card.append(el("div", { class: "chart-head" }, [
      el("div", {}, [el("h3", { text: chart.title }), el("span", { class: "muted", text: "USD · " + (chart.scope === "internal" ? "Internal dataset" : "Products dataset") + " · local CSV" })]),
      select,
    ]));
    card.addEventListener("click", () => selectChart(id));
    if (!chart.available) {
      card.append(el("p", { class: "empty", text: chart.note || "No data for this selection." }));
    } else if (id === "product") {
      const rows = Array.isArray(chart.rows) ? chart.rows : [];
      const max = Math.max(1, ...rows.map((r) => Math.abs(r.variance_usd || 0)));
      if (!rows.length) card.append(el("p", { class: "empty", text: "No product rows." }));
      for (const row of rows) {
        card.append(chartBarRow(row.label, row.variance_usd, max, usd(row.variance_usd),
          "Actual " + usd(row.actual_cost_usd) + " · Budget " + usd(row.allocated_budget_usd) + " · Variance " + usd(row.variance_usd)));
      }
    } else if (id === "service") {
      const rows = Array.isArray(chart.rows) ? chart.rows : [];
      const max = Math.max(1, ...rows.map((r) => Math.abs(r.actual_cost_usd || 0)));
      if (!rows.length) card.append(el("p", { class: "empty", text: "No service rows." }));
      for (const row of rows) {
        card.append(chartBarRow(row.label, row.actual_cost_usd, max, usd(row.actual_cost_usd),
          "Actual cost " + usd(row.actual_cost_usd)));
      }
    } else {
      const k = chart.kpis || {};
      card.append(el("div", { class: "kpi-grid" }, [
        el("div", {}, [el("span", { class: "muted", text: "Actual" }), el("strong", { text: usd(k.actual_cost_usd) })]),
        el("div", {}, [el("span", { class: "muted", text: "Budget" }), el("strong", { text: usd(k.allocated_budget_usd) })]),
        el("div", {}, [el("span", { class: "muted", text: "Variance" }), el("strong", { text: usd(k.variance_usd) })]),
        el("div", {}, [el("span", { class: "muted", text: "Variance %" }), el("strong", { text: pct(k.variance_pct) })]),
      ]));
      const periods = Array.isArray(chart.periods) ? chart.periods : [];
      const max = Math.max(1, ...periods.flatMap((p) => [Math.abs(p.actual_cost_usd || 0), Math.abs(p.allocated_budget_usd || 0)]));
      for (const period of periods) {
        card.append(el("div", { class: "trend-period" }, [
          el("div", { class: "trend-title", text: period.label }),
          chartBarRow("Actual", period.actual_cost_usd, max, usd(period.actual_cost_usd)),
          chartBarRow("Budget", period.allocated_budget_usd, max, usd(period.allocated_budget_usd)),
        ]));
      }
    }
    box.append(card);
  }
  if (!rendered) box.append(el("div", { class: "empty", text: "No charts available for this selection." }));
  updateChartHighlight();
}
function renderAnalysis(analysis) {
  const p = analysis.preview;
  const totalActual = p.products.actual_cost_usd + p.internal.actual_cost_usd;
  const totalBudget = p.products.allocated_budget_usd + p.internal.allocated_budget_usd;
  const totalVariance = p.products.variance_usd + p.internal.variance_usd;
  $("actual").textContent = usd(totalActual);
  $("budget").textContent = usd(totalBudget);
  $("variance").textContent = usd(totalVariance);
  $("variance").className = totalVariance > 0 ? "positive" : totalVariance < 0 ? "negative" : "";
  const difference = Math.round((totalActual - totalBudget - totalVariance) * 100) / 100;
  const reconciliation = $("variance-reconciliation");
  reconciliation.hidden = Math.abs(difference) < 0.005;
  reconciliation.textContent = reconciliation.hidden ? "" :
    "Source reconciliation: actual minus budget is " + usd(totalActual - totalBudget) +
    ", while recorded variance totals " + usd(totalVariance) +
    " (difference " + usd(difference) + "). Local CSV values preserved; verify source rounding or data quality.";

  $("period-title").textContent = analysis.label || p.label || "Cost overview";
  $("period-subtitle").textContent = "SIMULATION · local CSV preview · not live Power BI";
  renderBreakdown(p);
  renderCharts(analysis);
  renderNarration(analysis);
  $("briefing").hidden = false;
  sync();
}
function renderNarration(analysis) {
  const segments = analysis.narration && Array.isArray(analysis.narration.segments) ? analysis.narration.segments : [];
  state.narration = { segments, activeIndex: -1, activeChart: null };
  $("narration").textContent = analysis.narration && typeof analysis.narration.text === "string" ? analysis.narration.text : "";
  const steps = $("narration-steps");
  steps.replaceChildren();
  segments.forEach((segment, index) => {
    const button = el("button", { type: "button", class: "narrate-step secondary", dataset: { segmentIndex: index },
      text: (index + 1) + ". " + (segment.title || segment.id || "Segment") });
    button.addEventListener("click", () => selectSegment(index));
    steps.append(button);
  });
  const initial = segments.length ? 0 : -1;
  state.narration.activeIndex = initial;
  state.narration.activeChart = initial >= 0 ? (segments[initial].chart || null) : null;
  renderNarrationState("Ready — select Play to read the active segment.");
  updateChartHighlight();
}
function clearNarration() {
  state.narration = { segments: [], activeIndex: -1, activeChart: null };
  $("narration-steps").replaceChildren();
  $("narrate-current").textContent = "";
  $("narration").textContent = "";
  $("narrate-status").textContent = "Existing graph narration text; audio synthesized locally by Piper, no paid call.";
  $("narrate-active").textContent = "";
  $("briefing").hidden = true;
  updateChartHighlight();
}
function updateChartHighlight() {
  document.querySelectorAll(".chart-card").forEach((card) => {
    const active = card.dataset.chart === state.narration.activeChart;
    card.classList.toggle("active", active);
    const button = card.querySelector(".chart-select");
    if (button) button.setAttribute("aria-pressed", active ? "true" : "false");
  });
}
function renderNarrationState(status) {
  const segments = state.narration.segments;
  const index = state.narration.activeIndex;
  if (index < 0 || index >= segments.length) {
    $("narrate-active").textContent = "";
    $("narrate-current").textContent = "";
    $("narrate-status").textContent = status || "Existing graph narration text; audio synthesized locally by Piper, no paid call.";
    sync();
    return;
  }
  const segment = segments[index];
  $("narrate-active").textContent = "Active: " + (index + 1) + "/" + segments.length + " · " + (segment.title || segment.id);
  $("narrate-current").textContent = segment.text || "";
  $("narrate-status").textContent = status || "Ready — " + (segment.title || segment.id);
  $("narration-steps").querySelectorAll("button").forEach((button, i) => {
    button.classList.toggle("active", i === index);
    button.setAttribute("aria-pressed", i === index ? "true" : "false");
  });
  sync();
}
function selectSegment(index, { stopAudio = true } = {}) {
  const segments = state.narration.segments;
  if (index < 0 || index >= segments.length) return;
  if (stopAudio) stopAllAudio();
  state.narration.activeIndex = index;
  const segment = segments[index];
  state.narration.activeChart = segment.chart || null;
  updateChartHighlight();
  renderNarrationState("Ready — " + (segment.title || segment.id));
}
function selectChart(chartId) {
  const index = state.narration.segments.findIndex((segment) => segment.chart === chartId);
  if (index >= 0) { selectSegment(index); return; }
  stopAllAudio();
  state.narration.activeChart = chartId;
  updateChartHighlight();
}

/* -------------------------------------------------------------- playback */
function segmentTitle(index) {
  const segment = state.narration.segments[index];
  return segment ? (segment.title || segment.id || "segment") : "segment";
}
function cleanupPlaybackResource() {
  const pb = state.playback;
  if (pb.url) { try { URL.revokeObjectURL(pb.url); } catch { /* ignore */ } pb.url = null; }
  const audio = $("audio");
  try { audio.pause(); } catch { /* ignore */ }
  audio.removeAttribute("src");
  try { audio.load(); } catch { /* ignore */ }
}
function blankPlayback(epoch) {
  return { epoch, source: null, active: false, paused: false, fetching: false, suspendedVoice: false, abort: null, url: null, segmentIndex: null, analysisId: null, answerSid: null };
}
function stopPlayback(message) {
  const pb = state.playback;
  const had = pb.active || pb.fetching || !!pb.source;
  const wasNarration = pb.source === "narration";
  const segment = pb.segmentIndex;
  const suspended = pb.suspendedVoice;
  if (!had) {
    if (suspended) { pb.suspendedVoice = false; resumeVoiceAfterPlayback(); }
    return;
  }
  if (pb.abort) { try { pb.abort.abort(); } catch { /* ignore */ } }
  pb.epoch += 1;
  cleanupPlaybackResource();
  state.playback = blankPlayback(pb.epoch);
  if (wasNarration) renderNarrationState(message || "Stopped — " + segmentTitle(segment) + ".");
  if (suspended) resumeVoiceAfterPlayback();
  sync();
}
function stopAllAudio() { stopPlayback(); }
function finishPlayback(outcome, message = "") {
  const pb = state.playback;
  if (!pb.source) return;
  const source = pb.source;
  const segment = pb.segmentIndex;
  const suspended = pb.suspendedVoice;
  const epoch = pb.epoch + 1;
  cleanupPlaybackResource();
  state.playback = blankPlayback(epoch);
  if (source === "narration") {
    if (outcome === "ended") renderNarrationState("Finished — " + segmentTitle(segment) + ". Select Next segment for the next chart.");
    else renderNarrationState("Playback stopped — text remains visible.");
  }
  if (outcome === "ended" && source === "answer") notice("Voice playback finished; the answer text remains visible.");
  if (message) notice(message);
  if (suspended) resumeVoiceAfterPlayback();
  sync();
}
async function startPlaybackRequest({ path, method = "POST", body, source, segmentIndex = null, analysisId = null, answerSid = null, errorPrefix }) {
  if (!ttsAvailable()) {
    notice("Voice playback is disabled or the Piper voice is unavailable; text remains visible.");
    return false;
  }
  stopAllAudio();
  const epoch = state.playback.epoch + 1;
  state.playback = Object.assign(blankPlayback(epoch), {
    source, fetching: true, segmentIndex, analysisId, answerSid, suspendedVoice: true,
  });
  state.playback.abort = null;
  suspendVoiceForPlayback();
  if (source === "narration") renderNarrationState("Synthesizing segment locally (Piper)…");
  sync();
  const controller = new AbortController();
  state.playback.abort = controller;
  try {
    const blob = await api(path, { method, body, audio: true, timeout: 20000, signal: controller.signal });
    if (epoch !== state.playback.epoch || state.playback.source !== source) return false;
    state.playback.abort = null;
    if (!(blob instanceof Blob) || !blob.size) throw Object.assign(new Error("Empty audio"), { code: "empty_audio" });
    const url = URL.createObjectURL(blob);
    state.playback.url = url;
    const audio = $("audio");
    audio.preload = "auto";
    audio.src = url;
    try { await audio.play(); }
    catch {
      if (epoch !== state.playback.epoch) return false;
      finishPlayback("error", "Audio playback failed — press Play again or read the text.");
      return false;
    }
    if (epoch !== state.playback.epoch) return false;
    state.playback.fetching = false;
    state.playback.active = true;
    state.playback.paused = false;
    if (source === "narration") renderNarrationState("Reading: " + segmentTitle(segmentIndex));
    else if (source === "intro") notice("Reading the welcome aloud (Piper local)…");
    else notice("Reading the released answer aloud (Piper local)…");
    sync();
    return true;
  } catch (error) {
    if (epoch !== state.playback.epoch) return false;
    if (error && error.code === "analysis_changed") {
      handleNarrationDataChanged();
      return false;
    }
    let message = errorPrefix || "Voice playback unavailable — text remains visible.";
    if (error && error.code === "timeout") message = "Voice synthesis timed out — text remains visible.";
    finishPlayback("error", message);
    return false;
  }
}
async function playNarrationSegment() {
  if (!state.analysis || state.narration.activeIndex < 0 || state.draftDirty) { notice("Apply the selected period before starting narration."); return; }
  const pb = state.playback;
  if (pb.source === "narration" && pb.active) {
    if (pb.paused) {
      try {
        await $("audio").play();
        pb.paused = false;
        renderNarrationState("Reading: " + segmentTitle(state.narration.activeIndex));
      } catch { finishPlayback("error", "Audio playback failed — text remains visible."); }
    }
    return;
  }
  if (state.playback.fetching && state.playback.source === "narration") return;
  if (!ttsAvailable()) { notice("Voice playback is disabled or the Piper voice is unavailable; narration text remains visible."); return; }
  const index = state.narration.activeIndex;
  const segment = state.narration.segments[index];
  if (!segment) return;
  await startPlaybackRequest({
    path: "/ui-api/narration-audio", method: "POST", source: "narration", segmentIndex: index,
    analysisId: state.analysis.analysis_id,
    body: { selection: state.selection, segment_index: index, language: language(), analysis_id: state.analysis.analysis_id },
    errorPrefix: "Narration audio unavailable — text remains visible.",
  });
}
async function toggleNarrationPause() {
  const pb = state.playback;
  if (pb.source !== "narration" || !pb.active) return;
  if (pb.paused) {
    try {
      await $("audio").play();
      pb.paused = false;
      renderNarrationState("Reading: " + segmentTitle(state.narration.activeIndex));
    } catch { finishPlayback("error", "Audio playback failed — text remains visible."); }
  } else {
    $("audio").pause();
    pb.paused = true;
    renderNarrationState("Paused — " + segmentTitle(state.narration.activeIndex));
  }
}
function stopNarrationAudio() {
  if (state.playback.source === "narration") stopPlayback("Stopped — " + segmentTitle(state.playback.segmentIndex) + ".");
}
function nextNarrationSegment() {
  if (state.narration.activeIndex < 0) return;
  const next = state.narration.activeIndex + 1;
  if (next < state.narration.segments.length) selectSegment(next);
}
function playAnswer(answer, sid) {
  if (sid !== state.sid) return;
  if (!ttsAvailable()) { notice("Voice playback is disabled or the Piper voice is unavailable; the answer text remains visible."); return; }
  void startPlaybackRequest({
    path: "/ui-api/speech", method: "POST", source: "answer", answerSid: sid,
    body: { session_id: sid, answer, language: language() },
    errorPrefix: "Answer audio unavailable — the answer text remains visible.",
  });
}
function playIntro() {
  if (!ttsAvailable()) { notice("Voice playback is disabled or the Piper voice is unavailable; the welcome text remains visible."); return; }
  void startPlaybackRequest({
    path: "/ui-api/intro-speech?language=" + encodeURIComponent(language()), method: "GET", source: "intro",
    errorPrefix: "Welcome audio unavailable — the welcome text remains visible.",
  });
}
async function handleNarrationDataChanged() {
  stopPlayback("Data changed — narration stopped.");
  notice("Displayed data changed — narration stopped. Reloading the local preview…");
  await refreshAnalysisFromServer(true);
}
async function refreshAnalysisFromServer(announceChange = false) {
  if (!state.selection || !state.sid || state.draftDirty) return false;
  const sid = state.sid;
  const selection = state.selection;
  try {
    const analysis = await api("/ui-api/analysis", { method: "POST", body: selection, timeout: 30000 });
    validateAnalysisShape(analysis);
    if (sid !== state.sid || state.selection !== selection) return false;
    const before = state.analysis && state.analysis.analysis_id;
    const changed = before !== analysis.analysis_id;
    if (before !== undefined && !changed) {
      if (announceChange) notice("Local briefing is up to date.");
      return true;
    }
    stopAllAudio();
    state.analysis = analysis;
    state.preview = { key: draftKey(currentDraft()), analysis, selection };
    renderAnalysis(analysis);
    notice(announceChange ? "Local data changed — narration stopped and charts refreshed to the new preview." : "Local briefing reloaded.");
    return true;
  } catch (error) {
    notice(error.message || "Could not reload the local preview.");
    return false;
  }
}

/* ------------------------------------------------------------ operations */
function renderRefreshState() {
  const box = $("refresh-state");
  if (!state.sid) { box.textContent = "No analysis session yet."; sync(); return; }
  const rs = state.refreshState;
  if (!rs) { box.textContent = "Simulation refresh state: loading…"; return; }
  const lines = [
    "SIMULATION · refresh status: " + String(rs.status || "unknown") + (rs.active ? " (active)" : ""),
    "Frequency: " + (rs.frequency_label || rs.frequency || "one-shot"),
    "Scope: " + (rs.scope || "one-shot after explicit confirmation"),
    "Last attempt: " + (rs.last_attempt_at || "none"),
    "Started: " + (rs.started_at || "—") + " · Finished: " + (rs.finished_at || "—"),
  ];
  if (rs.trigger_mode) lines.push("Trigger mode: " + rs.trigger_mode);
  if (rs.error) lines.push("Last error: " + rs.error);
  if (rs.automatic_block_reason) {
    lines.push("Automatic refresh guard: blocked (" + rs.automatic_block_reason + ") — switch to Manual and confirm a new preview.");
  } else if (rs.automatic_available === true) {
    lines.push("Automatic refresh guard check: available (still requires explicit confirmation).");
  }
  box.textContent = lines.join("\n");
}
function stopRefreshPolling() {
  if (state.refreshPollTimer) { clearTimeout(state.refreshPollTimer); state.refreshPollTimer = null; }
}
async function fetchRefreshState() {
  stopRefreshPolling();
  if (!state.sid) { state.refreshState = null; renderRefreshState(); sync(); return; }
  const sid = state.sid;
  const epoch = state.sessionEpoch;
  try {
    const data = await api("/ui-api/operations/state?session_id=" + encodeURIComponent(sid), { timeout: 15000 });
    if (sid !== state.sid || epoch !== state.sessionEpoch) return;
    state.refreshState = data;
    renderRefreshState();
    if (data && data.active) {
      state.refreshPollTimer = setTimeout(() => { state.refreshPollTimer = null; void fetchRefreshState(); }, 400);
    }
  } catch (error) {
    if (sid !== state.sid || epoch !== state.sessionEpoch) return;
    $("refresh-state").textContent = "SIMULATION · refresh state unavailable: " + (error.message || "error");
  }
  sync();
}
async function previewOperation(operation) {
  if (!state.sid || state.draftDirty || state.opExecuting || state.opPreviewLoading) return;
  state.opPreviewLoading = true;
  $("op-result").textContent = "";
  notice("");
  sync();
  const sid = state.sid;
  const epoch = state.sessionEpoch;
  try {
    const preview = await api("/ui-api/operations/preview", {
      method: "POST", timeout: 20000,
      body: { session_id: sid, operation, refresh_mode: state.refreshMode },
    });
    if (sid !== state.sid || epoch !== state.sessionEpoch) return;
    state.operationPreview = preview;
    renderOperationPreview(preview);
  } catch (error) {
    if (sid !== state.sid || epoch !== state.sessionEpoch) return;
    state.operationPreview = null;
    renderOperationPreview(null);
    $("op-result").textContent = "Operation preview refused: " + (error.message || "error");
    notice("Operation preview refused: " + (error.message || "error"));
  } finally {
    state.opPreviewLoading = false;
    sync();
  }
}
function renderOperationPreview(preview) {
  const box = $("operation-preview");
  box.replaceChildren();
  if (!preview) { box.hidden = true; return; }
  box.hidden = false;
  const params = JSON.stringify(preview.parameters || {}, null, 2);
  box.append(
    el("div", { class: "op-preview-head" }, [
      el("h3", { text: preview.title || "Simulated operation" }),
      el("span", { class: "badge sim", text: "SIMULATION" }),
    ]),
    el("dl", { class: "op-facts" }, [
      el("dt", { text: "Exact action" }), el("dd", { text: preview.action || "—" }),
      el("dt", { text: "Target" }), el("dd", { text: preview.target || "—" }),
      el("dt", { text: "Scope" }), el("dd", { text: preview.scope || "—" }),
      el("dt", { text: "Expected effect" }), el("dd", { text: preview.expected_effect || "—" }),
      el("dt", { text: "Cost / billable status" }), el("dd", { text: (preview.billable && preview.billable.label) || "Unknown" }),
      el("dt", { text: "Refresh mode" }), el("dd", { text: preview.refresh_mode || state.refreshMode }),
      el("dt", { text: "Parameters" }), el("dd", {}, [el("pre", { text: params })]),
      el("dt", { text: "Preview id" }), el("dd", { text: (preview.preview_id || "") + " · expires " + (preview.expires_at || "") }),
    ]),
  );
  const checks = Array.isArray(preview.checks) ? preview.checks : [];
  box.append(el("h4", { text: "Applicable controls" }));
  const checkList = el("ul", { class: "check-list" });
  for (const check of checks) {
    checkList.append(el("li", { class: "check-" + String(check.status || ""), text: (check.label || check.name) + " — " + (check.status || "") + " — " + (check.detail || "") }));
  }
  box.append(checkList);
  const limits = Array.isArray(preview.limits) ? preview.limits : [];
  if (limits.length) {
    const limitList = el("ul", { class: "limit-list" });
    for (const limit of limits) limitList.append(el("li", { text: limit }));
    box.append(limitList);
  }
  const confirmation = preview.confirmation || {};
  const check = el("input", { type: "checkbox", id: "op-confirm" });
  check.addEventListener("change", () => sync());
  const execute = el("button", { type: "button", id: "op-execute", class: "primary", disabled: true, text: "Execute simulated operation" });
  execute.addEventListener("click", () => { void executeOperation(); });
  const cancel = el("button", { type: "button", id: "op-cancel-preview", class: "quiet", text: "Cancel confirmation" });
  cancel.addEventListener("click", () => { void cancelOperationPreview(); });
  const confirmLabel = el("label", { class: "check confirm-check", for: "op-confirm" }, [check, " " + (confirmation.label || "I explicitly confirm this simulated operation.")]);
  box.append(el("div", { class: "op-confirm-box" }, [confirmLabel, el("div", { class: "op-confirm-actions" }, [execute, cancel])]));
}
async function executeOperation() {
  const preview = state.operationPreview;
  const check = $("op-confirm");
  if (!preview || !check || !check.checked || state.opExecuting || !state.sid) return;
  state.opExecuting = true;
  sync();
  const sid = state.sid;
  const epoch = state.sessionEpoch;
  const operation = preview.operation;
  try {
    const out = await api("/ui-api/operations/execute", {
      method: "POST", timeout: 30000,
      body: { session_id: sid, preview_id: preview.preview_id, confirmation: preview.confirmation ? preview.confirmation.token : "", refresh_mode: state.refreshMode },
    });
    if (sid !== state.sid || epoch !== state.sessionEpoch) return;
    state.operationPreview = null;
    renderOperationPreview(null);
    $("op-result").textContent = "SIMULATION · " + (out.message || "Operation simulated; no real external call.")
      + (out.executed ? " Update executed in simulation only." : " Simulated refresh accepted.");
    notice("Simulation only: " + (operation === "refresh_powerbi" ? "no real Power BI refresh was triggered." : "no real Athena query was executed."));
    if (operation === "refresh_powerbi" && out.state) {
      state.refreshState = out.state;
      renderRefreshState();
    }
    await fetchRefreshState();
  } catch (error) {
    if (sid !== state.sid || epoch !== state.sessionEpoch) return;
    const message = error.message || "Operation refused";
    $("op-result").textContent = "SIMULATION · refused/error (" + (error.code || "error") + "): " + message;
    notice("Operation not executed: " + message);
    if (error.code === "automatic_refresh_blocked") {
      state.refreshMode = "manual";
      if ($("refresh-manual")) $("refresh-manual").checked = true;
      $("op-result").textContent += " — switched to Manual; request a new preview and confirm it explicitly.";
      notice("Automatic simulated refresh blocked by the historical guard; switched to Manual. Request a new preview and confirm explicitly.");
    }
    const resetCodes = ["confirmation_expired", "confirmation_cancelled", "already_executed", "parameters_changed", "preview_not_found", "refresh_running", "confirmation_required", "simulation_backend_error", "automatic_refresh_blocked"];
    if (resetCodes.includes(error.code)) {
      state.operationPreview = null;
      renderOperationPreview(null);
    }
    if (operation === "refresh_powerbi") await fetchRefreshState();
  } finally {
    state.opExecuting = false;
    sync();
  }
}
async function cancelOperationPreview() {
  const preview = state.operationPreview;
  if (!preview || !state.sid || state.opExecuting) return;
  const sid = state.sid;
  const epoch = state.sessionEpoch;
  state.opExecuting = true;
  sync();
  try {
    await api("/ui-api/operations/cancel", { method: "POST", timeout: 15000, body: { session_id: sid, preview_id: preview.preview_id } });
    if (sid !== state.sid || epoch !== state.sessionEpoch) return;
    $("op-result").textContent = "SIMULATION · confirmation cancelled — no operation executed.";
    notice("Confirmation cancelled — no operation executed.");
  } catch (error) {
    if (sid !== state.sid || epoch !== state.sessionEpoch) return;
    $("op-result").textContent = "SIMULATION · cancel error: " + (error.message || "error");
  } finally {
    if (sid === state.sid && epoch === state.sessionEpoch) {
      state.operationPreview = null;
      renderOperationPreview(null);
    }
    state.opExecuting = false;
    sync();
  }
}
function invalidateOperationForParameterChange(reason) {
  const preview = state.operationPreview;
  if (preview && state.sid) {
    api("/ui-api/operations/cancel", { method: "POST", timeout: 15000, body: { session_id: state.sid, preview_id: preview.preview_id } }).catch(() => {});
  }
  if (preview || reason) {
    state.operationPreview = null;
    renderOperationPreview(null);
    if (reason) { $("op-result").textContent = "SIMULATION · " + reason; notice(reason); }
  }
}
function clearOperationUI() {
  stopRefreshPolling();
  state.operationPreview = null;
  state.opExecuting = false;
  renderOperationPreview(null);
  $("op-result").textContent = "";
  $("refresh-state").textContent = "No analysis session yet.";
}
async function stopSimulatedRefresh() {
  if (!state.sid || state.opExecuting) return;
  const sid = state.sid;
  const epoch = state.sessionEpoch;
  try {
    const data = await api("/ui-api/operations/auto-stop", { method: "POST", timeout: 15000, body: { session_id: sid } });
    if (sid !== state.sid || epoch !== state.sessionEpoch) return;
    state.refreshState = data;
    renderRefreshState();
    notice("Simulated refresh stopped. No real refresh was cancelled or running.");
  } catch (error) {
    if (sid === state.sid) notice(error.message || "Could not stop simulated refresh.");
  }
  sync();
}

/* ------------------------------------------------------------------ voice */
const FALLBACK_TRANSPARENCY = [
  "Microphone audio is captured only after an explicit activation; clips stay in browser memory and are sent to the same-origin server for transcription.",
  "The server sends audio to Groq Whisper (api.groq.com) using the server-side GROQ_API_KEY: audio leaves this machine. No key is exposed to the browser.",
  "Piper synthesis runs locally on the server host with a local model; no cloud TTS call is made.",
  "The transcribed question is sent to the configured FinOps harness/provider; answers are filtered by the existing Validation Gates.",
  "Audio clips and transcripts are not logged by this web server; conversation memory is scoped to the isolated session and not stored in a database.",
  "No voice barge-in: listening is suspended while audio plays. Use Stop audio, then speak. Headphones reduce residual echo on speaker setups.",
  "Mic, STT or TTS failures never block text input; transcripts and answers stay visible.",
];
function populateTransparency(voice) {
  const list = $("voice-transparency");
  list.replaceChildren();
  const lines = voice && Array.isArray(voice.transparency) && voice.transparency.length ? voice.transparency : FALLBACK_TRANSPARENCY;
  for (const line of lines) list.append(el("li", { text: line }));
}
function updateVoiceStatus() {
  const piper = ["en", "fr"].map((l) => "Piper " + l.toUpperCase() + (state.voices[l] ? " ready" : " missing")).join(" · ");
  $("voice-status").textContent = (state.groqReady ? "Groq server transcription ready" : "Groq key missing on server — microphone disabled") + " · " + piper;
}
function updateVoiceModeRule() {
  const v = state.voice;
  if (v.mode === "dictation") {
    $("voice-mode-rule").textContent = "Dictation: a finalized utterance fills the editable draft. Review it and click Ask CFO manually — nothing is auto-sent.";
  } else {
    $("voice-mode-rule").textContent = "Hands-free rule: after speech ends and the VAD finalizes the utterance, the transcript is shown and auto-sent ONLY to the conversation after 1 s (Cancel to stop). Never sent to operation confirmations; ignored while busy or while audio plays.";
  }
}
function updateVoiceState(override) {
  const v = state.voice;
  let text;
  if (override) text = override;
  else if (!v.active && !v.initing) text = "Microphone off";
  else if (v.initing) text = "Requesting microphone permission…";
  else if (v.suspended) text = "Paused during audio playback";
  else if (v.transcribing) text = "Transcribing via Groq…";
  else if (v.pending) text = "Utterance finalized — auto-sending to conversation in 1 s (Cancel to stop)";
  else if (state.busy || state.asking) text = "Listening paused — request in progress";
  else if (state.draftDirty) text = "Listening paused — apply the modified period first";
  else if (v.speaking) text = "Speech detected…";
  else text = v.mode === "handsfree" ? "Listening (hands-free)…" : "Listening (dictation)…";
  if (!override && v.note) text += " — " + v.note;
  if ($("voice-state")) $("voice-state").textContent = text;
  if ($("record-state")) {
    $("record-state").textContent = v.active
      ? (v.mode === "handsfree" ? "Hands-free: auto-send to conversation only, never to operation confirmations." : "Dictation: transcript goes to the editable draft; send manually.")
      : "Text input is always available.";
  }
}
function voiceSupported() {
  return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia
    && window.AudioContext && window.AudioWorkletNode && window.FinOpsVAD);
}
function permissionWithTimeout(constraints, ms) {
  return new Promise((resolve, reject) => {
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      const error = new Error("Microphone permission timed out");
      error.name = "PermissionTimeoutError";
      reject(error);
    }, ms);
    navigator.mediaDevices.getUserMedia(constraints).then((stream) => {
      if (settled) { try { stream.getTracks().forEach((t) => t.stop()); } catch { /* ignore */ } return; }
      settled = true;
      clearTimeout(timer);
      resolve(stream);
    }, (error) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(error);
    });
  });
}
function micErrorLabel(error) {
  const name = error && error.name;
  if (name === "NotAllowedError" || name === "SecurityError") return "permission denied";
  if (name === "NotFoundError") return "no microphone found";
  if (name === "NotReadableError") return "microphone busy or unavailable";
  if (name === "PermissionTimeoutError") return "permission prompt timed out";
  return name || "unavailable";
}
async function enableVoice() {
  const v = state.voice;
  if (v.active || v.initing) return;
  if (!state.groqReady) { notice("Groq transcription is not configured on the server; text input remains available."); return; }
  if (!state.sid) { notice("Apply a period before enabling the microphone."); return; }
  if (state.draftDirty) { notice("Apply the modified period before enabling the microphone."); return; }
  if (state.playback.active || state.playback.fetching) { notice("Audio is playing; stop it before enabling the microphone."); return; }
  if (!voiceSupported()) { notice("Microphone capture is unavailable in this browser; text input remains available."); return; }
  const token = ++v.startToken;
  v.initing = true;
  v.note = "";
  updateVoiceState();
  sync();
  let stream = null;
  let context = null;
  try {
    stream = await permissionWithTimeout({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: false } }, 20000);
    if (token !== v.startToken) { stream.getTracks().forEach((t) => t.stop()); return; }
    context = new (window.AudioContext || window.webkitAudioContext)();
    await context.resume();
    if (token !== v.startToken) { stream.getTracks().forEach((t) => t.stop()); await context.close(); return; }
    await context.audioWorklet.addModule("vad-capture.js");
    if (token !== v.startToken) { stream.getTracks().forEach((t) => t.stop()); await context.close(); return; }
    const source = context.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(context, "finops-vad-capture");
    const gain = context.createGain();
    gain.gain.value = 0;
    source.connect(node);
    node.connect(gain);
    gain.connect(context.destination);
    const cfg = (state.voiceContract && state.voiceContract.vad) ? state.voiceContract.vad : {};
    const vad = new FinOpsVAD.EnergyVAD({
      threshold: cfg.threshold, start_frames: cfg.start_frames, end_frames: cfg.end_frames,
      pre_frames: cfg.pre_frames, min_voiced: cfg.min_voiced, max_frames: cfg.max_frames,
    });
    Object.assign(v, {
      active: true, initing: false, suspended: false, transcribing: false, pending: null,
      stream, context, source, node, gain, vad, speaking: false, abort: null, note: "",
      sessionEpoch: state.sessionEpoch, mode: $("mode-handsfree").checked ? "handsfree" : "dictation",
    });
    node.port.onmessage = (event) => {
      if (event.data && event.data.length === 320) handleVadFrame(event.data);
    };
    updateVoiceModeRule();
    updateVoiceState();
    notice("Microphone active. " + (v.mode === "handsfree" ? "Hands-free: finalized utterances auto-send to the conversation only." : "Dictation: transcripts fill the editable draft."));
  } catch (error) {
    if (stream) { try { stream.getTracks().forEach((t) => t.stop()); } catch { /* ignore */ } }
    if (context) { try { await context.close(); } catch { /* ignore */ } }
    if (token !== v.startToken) return;
    v.active = false;
    v.initing = false;
    v.note = "";
    notice("Microphone unavailable (" + micErrorLabel(error) + "). Text input remains available.");
    updateVoiceState("Microphone unavailable (" + micErrorLabel(error) + ")");
  } finally {
    if (token === v.startToken) { v.initing = false; updateVoiceState(); sync(); }
  }
}
function stopVoiceCapture() {
  const v = state.voice;
  v.startToken += 1;
  v.utterance += 1;
  if (v.abort) { try { v.abort.abort(); } catch { /* ignore */ } v.abort = null; }
  if (v.pending && v.pending.timer) clearTimeout(v.pending.timer);
  v.pending = null;
  v.transcribing = false;
  v.speaking = false;
  v.suspended = false;
  v.note = "";
  if (v.node) { try { v.node.port.onmessage = null; } catch { /* ignore */ } }
  if (v.source) { try { v.source.disconnect(); } catch { /* ignore */ } }
  if (v.node) { try { v.node.disconnect(); } catch { /* ignore */ } }
  if (v.gain) { try { v.gain.disconnect(); } catch { /* ignore */ } }
  if (v.stream) { try { v.stream.getTracks().forEach((t) => t.stop()); } catch { /* ignore */ } }
  if (v.context) { try { const closing = v.context.close(); if (closing && closing.catch) closing.catch(() => {}); } catch { /* ignore */ } }
  v.active = false;
  v.initing = false;
  v.stream = null; v.context = null; v.source = null; v.node = null; v.gain = null; v.vad = null;
  updateVoiceState();
  sync();
}
function cancelVoiceUtterance() {
  const v = state.voice;
  if (!v.active && !v.initing) return;
  v.utterance += 1;
  if (v.abort) { try { v.abort.abort(); } catch { /* ignore */ } v.abort = null; }
  if (v.pending && v.pending.timer) clearTimeout(v.pending.timer);
  v.pending = null;
  v.transcribing = false;
  v.speaking = false;
  if (v.vad) v.vad.reset();
  v.note = v.active ? "Utterance cancelled." : "";
  updateVoiceState();
  sync();
}
function resetVoiceVad() {
  const v = state.voice;
  if (v.vad) v.vad.reset();
  v.speaking = false;
}
function handleVadFrame(frame) {
  const v = state.voice;
  if (!v.active || v.suspended || v.transcribing || v.pending || !v.vad) return;
  if (state.busy || state.asking || state.draftDirty || state.playback.active || state.playback.fetching) return;
  const [event, data] = v.vad.feed(frame);
  if (event === "start") {
    v.speaking = true;
    v.note = "";
    updateVoiceState();
    sync();
  } else if (event === "discard") {
    v.speaking = false;
    v.note = "Short or noisy utterance discarded.";
    updateVoiceState();
    sync();
  } else if (event === "end") {
    v.speaking = false;
    if (data) startTranscription(data);
    else { v.note = "Empty utterance discarded."; updateVoiceState(); sync(); }
  }
}
function startTranscription(frames) {
  const v = state.voice;
  if (!v.active || v.suspended) return;
  const token = ++v.utterance;
  const sessionEpoch = state.sessionEpoch;
  const sid = state.sid;
  const controller = new AbortController();
  v.transcribing = true;
  v.abort = controller;
  v.note = "";
  updateVoiceState();
  sync();
  void transcribeUtterance(frames, token, sessionEpoch, sid, controller);
}
async function transcribeUtterance(frames, token, sessionEpoch, sid, controller) {
  const v = state.voice;
  try {
    const wav = FinOpsVAD.encodeWav16(frames, 16000);
    const out = await api("/ui-api/transcribe?language=" + encodeURIComponent(language()), {
      method: "POST", body: wav, raw: true, timeout: 20000, signal: controller.signal,
    });
    if (token !== v.utterance || !v.active || v.suspended || sessionEpoch !== state.sessionEpoch || sid !== state.sid) return;
    const text = out && typeof out.text === "string" ? out.text.trim() : "";
    if (!text) throw Object.assign(new Error("Empty transcription"), { code: "empty_transcript" });
    v.transcribing = false;
    v.abort = null;
    $("voice-transcript").textContent = text;
    if (v.mode === "dictation") {
      $("question").value = text;
      v.note = "Draft updated — review and send manually.";
      notice("Dictation draft ready — review and click Ask CFO.");
      updateVoiceState();
      sync();
    } else {
      v.pending = { token, text, timer: null };
      v.note = "";
      v.pending.timer = setTimeout(() => {
        if (v.pending) v.pending.timer = null;
        finalizeHandsfree(token);
      }, 1000);
      updateVoiceState();
      sync();
    }
  } catch (error) {
    if (token !== v.utterance || !v.active || v.suspended || sessionEpoch !== state.sessionEpoch || sid !== state.sid) return;
    v.transcribing = false;
    v.abort = null;
    if (error.code === "aborted") {
      v.note = "Transcription cancelled.";
      notice("Transcription cancelled — text input remains available.");
    } else if (error.code === "timeout") {
      v.note = "Transcription timed out — text input remains available.";
      notice("Transcription timed out after 20 s — text input remains available.");
    } else if (error.code === "empty_transcript") {
      v.note = "Empty transcription — ignored.";
    } else {
      v.note = "Transcription failed — check server Groq configuration; text input remains available.";
      notice(v.note);
    }
    updateVoiceState();
    sync();
  }
}
function finalizeHandsfree(token) {
  const v = state.voice;
  const pending = v.pending;
  if (!pending || pending.token !== token) return;
  v.pending = null;
  if (!v.active || v.suspended || token !== v.utterance) return;
  const blocked = state.busy || state.asking || state.draftDirty || !state.sid
    || state.playback.active || state.playback.fetching || state.opExecuting;
  if (blocked) {
    v.note = "Utterance ignored (busy or audio active).";
    updateVoiceState();
    sync();
    return;
  }
  const text = pending.text;
  $("question").value = text;
  v.note = "";
  notice("Hands-free utterance sent to the conversation only — never to an operation confirmation.");
  void submitQuestion(text, { source: "handsfree" });
}
function suspendVoiceForPlayback() {
  const v = state.voice;
  if (!v.active || v.suspended) return;
  v.suspended = true;
  v.utterance += 1;
  if (v.abort) { try { v.abort.abort(); } catch { /* ignore */ } v.abort = null; }
  if (v.pending && v.pending.timer) clearTimeout(v.pending.timer);
  v.pending = null;
  v.transcribing = false;
  v.speaking = false;
  v.note = "";
  if (v.vad) v.vad.reset();
  if (v.source && v.node) { try { v.source.disconnect(v.node); } catch { /* ignore */ } }
  updateVoiceState();
  sync();
}
function resumeVoiceAfterPlayback() {
  const v = state.voice;
  if (!v.active) return;
  if (v.suspended) {
    if (v.source && v.node) { try { v.source.connect(v.node); } catch { /* ignore */ } }
    if (v.vad) v.vad.reset();
    v.suspended = false;
    v.speaking = false;
    v.note = "";
    updateVoiceState();
    sync();
  }
}

/* ------------------------------------------------------------- conversation */
function addMessage(role, text, options = {}) {
  const classes = role === "You" ? "user" : role === "Error" ? "error" : role === "System" ? "system" : "";
  const node = el("div", { class: "message " + classes });
  node.append(el("div", { class: "meta", text: role }), document.createTextNode(text));
  if (options && options.answerText) {
    const button = el("button", { type: "button", class: "quiet listen-answer", text: "Listen", dataset: { sid: options.sid || "" } });
    button.addEventListener("click", () => { if (options.sid === state.sid) playAnswer(options.answerText, options.sid); });
    node.append(button);
  }
  $("messages").append(node);
  $("messages").scrollTop = $("messages").scrollHeight;
  sync();
  return node;
}
async function submitQuestion(rawText, { source = "text" } = {}) {
  const text = String(rawText === undefined || rawText === null ? "" : rawText).trim();
  if (!text) return false;
  if (state.busy || state.asking || !state.sid || state.draftDirty) return false;
  stopAllAudio();
  const v = state.voice;
  if (v.pending && v.pending.timer) { clearTimeout(v.pending.timer); v.pending = null; }
  v.note = "";
  resetVoiceVad();
  const sid = state.sid;
  const epoch = state.sessionEpoch;
  state.busy = true;
  state.asking = true;
  $("question").value = "";
  notice("");
  addMessage("You", text);
  updateVoiceState();
  sync();
  let ok = false;
  try {
    const out = await api("/v1/sessions/" + encodeURIComponent(sid) + "/questions", {
      method: "POST", timeout: 60000,
      body: { question: text, followup: true, include_report: false, include_narration: false, include_preview: false },
    });
    if (sid !== state.sid || epoch !== state.sessionEpoch) return false;
    if (!out || out.status !== "released" || typeof out.answer !== "string" || !out.answer.trim()) {
      throw new Error("No validated answer released.");
    }
    addMessage("CFO · " + (out.behavior || "answer"), out.answer, { answerText: out.answer, sid });
    ok = true;
    if (ttsEnabled() && state.voices[language()]) void playAnswer(out.answer, sid);
  } catch (error) {
    if (sid !== state.sid || epoch !== state.sessionEpoch) return false;
    if (error.code === "timeout") {
      api("/v1/sessions/" + encodeURIComponent(sid) + "/cancel", { method: "POST", timeout: 5000 }).catch(() => {});
    }
    if (error.code === "cancelled") {
      addMessage("System", "Request cancelled — no released answer was added. The cancelled turn is not stored as a completed turn.");
    } else {
      addMessage("Error", error.message || "Request failed");
    }
    if (!$("question").value) $("question").value = text;
  } finally {
    if (sid === state.sid && epoch === state.sessionEpoch) {
      state.busy = false;
      state.asking = false;
      updateVoiceState();
      sync();
    }
  }
  return ok;
}
async function cancelActiveRequest() {
  if (!state.sid || !state.asking) return;
  const sid = state.sid;
  try {
    const out = await api("/v1/sessions/" + encodeURIComponent(sid) + "/cancel", { method: "POST", timeout: 15000 });
    notice(out && out.cancelled ? "Cancellation requested." : "No active request to cancel.");
  } catch (error) {
    notice(error.message || "Cancellation failed.");
  }
}

/* ------------------------------------------------------------------- bind */
$("audio").addEventListener("ended", () => {
  if (state.playback.active && state.playback.source) finishPlayback("ended");
});
$("audio").addEventListener("error", () => {
  if (state.playback.active && state.playback.source) finishPlayback("error", "Audio playback failed — text remains visible.");
});
$("display-name").addEventListener("input", () => {
  state.displayName = $("display-name").value.slice(0, 80);
  updateGreeting();
  sync();
});
for (const id of ["experience-guided", "experience-expert"]) {
  $(id).addEventListener("change", () => {
    if ($("experience-expert").checked) state.experience = "expert";
    else state.experience = "guided";
    updateGreeting();
    applyVisibility();
    sync();
  });
}
$("stepper").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-step-target]");
  if (!button || button.disabled) return;
  const step = Number(button.dataset.stepTarget);
  goToStep(step);
  if (state.experience === "guided" && step === 3 && !previewReady() && isValidatedCurrent()) void loadPreview();
});
$("welcome-continue").addEventListener("click", () => {
  if (!state.displayName.trim()) { notice("Enter a local display name first (greeting only, not authentication)."); $("display-name").focus(); return; }
  if (state.experience === "guided") {
    state.guidedStep = 2;
    state.maxStepReached = Math.max(state.maxStepReached, 2);
    applyVisibility();
    sync();
    const first = $("period-fields").querySelector("select, input, button");
    if (first) first.focus();
  }
});
$("period-back").addEventListener("click", () => goToStep(1));
$("period-continue").addEventListener("click", async () => {
  if (!state.displayName.trim()) { notice("Enter a local display name first."); return; }
  if (!isValidatedCurrent()) {
    const validated = await validateDraft();
    if (!validated) { notice("Fix the period selection before continuing."); return; }
  }
  if (state.experience === "guided") {
    state.guidedStep = 3;
    state.maxStepReached = Math.max(state.maxStepReached, 3);
    applyVisibility();
  }
  if (!previewReady()) await loadPreview();
  sync();
});
$("review-back").addEventListener("click", () => goToStep(2));
$("preview-reload").addEventListener("click", () => { void loadPreview(true); });
$("apply").addEventListener("click", () => { void applyPeriod(); });
$("dashboard-back").addEventListener("click", () => goToStep(3));
$("dashboard-continue").addEventListener("click", () => {
  if (!state.sid || state.draftDirty) { notice("Apply the validated period before continuing to Ask CFO."); return; }
  state.maxStepReached = Math.max(state.maxStepReached, 5);
  goToStep(5);
  $("question").focus();
});
$("modes").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-mode]");
  if (!button || state.busy || button.dataset.mode === state.mode) return;
  state.mode = button.dataset.mode;
  renderPeriodFields();
  clearValidatedForDraft();
  onDraftChanged();
});
$("suggestions").addEventListener("click", (event) => {
  if (event.target.tagName === "BUTTON") { $("question").value = event.target.textContent; sync(); $("question").focus(); }
});
$("question").addEventListener("input", () => sync());
$("compose").addEventListener("submit", (event) => {
  event.preventDefault();
  if (state.busy || state.asking || !state.sid) return;
  void submitQuestion($("question").value, { source: "text" });
});
$("cancel").addEventListener("click", () => { void cancelActiveRequest(); });
$("auth").addEventListener("click", async () => {
  const token = prompt("Enter API bearer token, if enabled. Stored only in this tab/session.", state.token);
  if (token === null) return;
  state.token = token.trim();
  notice("");
  await connect();
});
$("language").addEventListener("change", () => {
  stopAllAudio();
  cancelVoiceUtterance();
  updateVoiceStatus();
  sync();
});
$("autoplay").addEventListener("change", () => {
  if (!ttsEnabled()) stopAllAudio();
  sync();
});
for (const id of ["mode-dictation", "mode-handsfree"]) {
  $(id).addEventListener("change", () => {
    state.voice.mode = $("mode-handsfree").checked ? "handsfree" : "dictation";
    cancelVoiceUtterance();
    updateVoiceModeRule();
    updateVoiceState();
    sync();
  });
}
$("voice-enable").addEventListener("click", () => { void enableVoice(); });
$("voice-disable").addEventListener("click", () => stopVoiceCapture());
$("voice-cancel").addEventListener("click", () => cancelVoiceUtterance());
$("intro-listen").addEventListener("click", () => playIntro());
$("intro-stop").addEventListener("click", () => stopAllAudio());
$("narrate-play").addEventListener("click", () => { void playNarrationSegment(); });
$("narrate-pause").addEventListener("click", () => { void toggleNarrationPause(); });
$("narrate-stop").addEventListener("click", () => stopNarrationAudio());
$("narrate-next").addEventListener("click", () => nextNarrationSegment());
$("stop-audio").addEventListener("click", () => stopAllAudio());
$("narrate").addEventListener("click", () => { void refreshAnalysisFromServer(true); });
$("refresh-auto").addEventListener("change", () => {
  state.refreshMode = $("refresh-auto").checked ? "automatic" : "manual";
  if (state.operationPreview) invalidateOperationForParameterChange("Refresh mode changed — previous confirmation invalidated.");
  else { renderRefreshState(); sync(); }
});
$("refresh-manual").addEventListener("change", () => {
  state.refreshMode = $("refresh-auto").checked ? "automatic" : "manual";
  if (state.operationPreview) invalidateOperationForParameterChange("Refresh mode changed — previous confirmation invalidated.");
  else { renderRefreshState(); sync(); }
});
$("preview-update").addEventListener("click", () => { void previewOperation("update_powerbi_views"); });
$("preview-refresh").addEventListener("click", () => { void previewOperation("refresh_powerbi"); });
$("refresh-stop").addEventListener("click", () => { void stopSimulatedRefresh(); });
$("report").addEventListener("click", () => {
  if (!state.report) return;
  try {
    const url = new URL(state.report);
    if (url.protocol === "https:" && url.hostname === "app.powerbi.com") window.open(url.href, "_blank", "noopener,noreferrer");
    else notice("Configured report link is not an https app.powerbi.com URL.");
  } catch { notice("Configured report link is invalid."); }
});
window.addEventListener("beforeunload", () => {
  stopVoiceCapture();
  stopAllAudio();
  stopRefreshPolling();
  clearTimeout(state.validationTimer);
});

/* ---------------------- opt-in actual cloud synchronization ---------------------- */
function liveKey() {
  return JSON.stringify([state.sid, state.selection, state.refreshMode, state.draftDirty]);
}
function discardLive() {
  state.live.preview = null;
  $("live-confirm").checked = false;
  $("live-plan").hidden = true;
}
function syncLive() {
  const l = state.live;
  $("live-panel").hidden = !l.enabled;
  $("live-info").textContent = l.configured
    ? "Cloud configuration present (permissions and data still unverified). The refresh choice above also applies here."
    : "Cloud configuration incomplete; check AWS and Power BI settings.";
  if (l.preview && l.preview.key !== liveKey()) discardLive();
  const blocked = !!l.job && ["running", "accepted", "partial", "unknown"].includes(l.job.status);
  const unavailable = !l.enabled || !l.configured || !state.sid || !state.analysis || state.draftDirty || state.busy || l.busy;
  $("live-preview").disabled = unavailable || blocked;
  $("live-execute").disabled = unavailable || blocked || !l.preview || !$("live-confirm").checked;
  $("live-confirm").disabled = l.busy;
  $("live-cancel").disabled = l.busy;
  $("live-check").disabled = l.busy || !l.job || !["running", "accepted", "unknown"].includes(l.job.status);
}
function showLiveResult(job, sid) {
  state.live.job = Object.assign({}, job, {sid});
  $("live-result").textContent = "REAL · " + job.status + " · " + (job.label || "")
    + " · Athena views confirmed: " + (job.completed_views || []).join(", ")
    + " · " + (job.message || "") + (job.refresh_id ? " · Refresh ID: " + job.refresh_id : "");
}
$("live-preview").addEventListener("click", async () => {
  const l = state.live, key = liveKey(), sid = state.sid;
  discardLive(); l.busy = true; sync();
  try {
    const plan = await api("/ui-api/live/preview", {method:"POST", body:{session_id:sid, refresh_mode:state.refreshMode}, timeout:15000});
    if (key !== liveKey()) return;
    l.preview = {plan, key, sid};
    $("live-description").textContent = plan.label + " · " + plan.mode + " · Service scope: " + plan.service_scope + " · " + plan.warning;
    $("live-sql").textContent = JSON.stringify({athena:plan.athena,powerbi:plan.powerbi}, null, 2)
      + "\n\n" + [...plan.preflight_sql, ...plan.view_sql].join(";\n\n");
    $("live-plan").hidden = false;
  } catch (err) { $("live-result").textContent = err.message; }
  finally { l.busy = false; sync(); }
});
$("live-confirm").addEventListener("change", sync);
$("live-cancel").addEventListener("click", () => { discardLive(); sync(); });
$("live-execute").addEventListener("click", async () => {
  const l = state.live, p = l.preview;
  if (!p || !$("live-confirm").checked || p.key !== liveKey() || l.busy) return;
  l.busy = true; discardLive();
  showLiveResult({id:p.plan.preview_id,status:"running",label:p.plan.label,message:"Waiting for AWS and Power BI. Do not close or retry."}, p.sid);
  sync();
  try {
    const job = await api("/ui-api/live/execute", {method:"POST", body:{session_id:p.sid,preview_id:p.plan.preview_id,confirmation:p.plan.confirmation,refresh_mode:p.plan.mode},timeout:900000});
    showLiveResult(job,p.sid);
  } catch (err) {
    showLiveResult({id:p.plan.preview_id,status:err.status && err.status < 500 ? "failed" : "unknown",label:p.plan.label,message:err.message + " — verify the remote state before retrying."},p.sid);
  } finally { l.busy = false; sync(); }
});
$("live-check").addEventListener("click", async () => {
  const l=state.live, j=l.job;
  if (!j || l.busy) return;
  l.busy=true; sync();
  try {
    const job=await api("/ui-api/live/status", {method:"POST",body:{session_id:j.sid,preview_id:j.id},timeout:90000});
    showLiveResult(job,j.sid);
  } catch(err) {
    $("live-result").textContent = "REAL · Status not verified: " + err.message;
  } finally { l.busy=false; sync(); }
});

/* ------------------------------------------------------------- bootstrap */
async function connect() {
  try {
    let ready = false;
    try { await api("/health/ready", { timeout: 10000 }); ready = true; } catch { /* harness may be disabled */ }
    const config = await api("/ui-api/config", { timeout: 15000 });
    state.live.enabled = !!(config.live_sync && config.live_sync.enabled);
    state.live.configured = !!(config.live_sync && config.live_sync.configured);
    state.report = config.report && config.report.status === "available" ? config.report.url : null;
    state.groqReady = !!config.groq_ready;
    state.voices = config.voices || {};
    state.voiceContract = config.voice || null;
    if (typeof config.intro_text === "string" && config.intro_text.trim()) $("welcome-text").textContent = config.intro_text;
    populateTransparency(config.voice);
    $("health").textContent = ready ? "API connected" : "API connected · harness unavailable";
    $("health").classList.toggle("ready", ready);
    updateVoiceStatus();
    if (config.simulation_notice) { $("sim-badge").title = config.simulation_notice; $("sim-banner").title = config.simulation_notice; }
    if (state.live.enabled) {
      $("sim-badge").textContent = "LOCAL CSV · LIVE SYNC OPT-IN";
      $("sim-banner").textContent = "Local CSV preview and simulated controls. Separate real Athena / Power BI synchronization is enabled and requires explicit confirmation.";
      $("report-note").textContent = "External report link. Report filters and local data are not automatically synchronized.";
    }
  } catch (error) {
    state.live.enabled = false;
    state.live.configured = false;
    state.report = null;
    state.groqReady = false;
    state.voices = {};
    state.voiceContract = null;
    populateTransparency(null);
    $("health").textContent = "Connection / access required";
    $("health").classList.remove("ready");
    $("voice-status").textContent = "Voice services unavailable — text input remains available once the API is reachable.";
    notice(error.message || "Connection failed");
  }
  sync();
}

renderPeriodFields();
updateGreeting();
updateVoiceModeRule();
updateVoiceState();
populateTransparency(null);
applyVisibility();
sync();
void connect();
