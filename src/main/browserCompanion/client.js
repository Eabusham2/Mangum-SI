import { canCapture, recordCapture } from "./capture.js";
import { createLiveCompanion } from "./live.js";
import { createCompanionGallery } from "./gallery.js";
import { createCompanionAccess } from "./access.js";
import { createCompanionVoice } from "./voice.js";

const byId = (id) => document.getElementById(id);
const status = (message) => { byId("status").textContent = message; };
const control = (id) => byId(id).value;
const csrf = { "x-omni-browser": "1" };
const maxEventBytes = 8 * 1024 * 1024, maxPreviewCharacters = 65536, maxHistoryMessages = 200;
let token, turn, warmingSteer, working = false, revision = 0, previousPage, messages = [];
let sessionAbort = new AbortController(), resourceReview, mapCursor;
const stagedFiles = new Map();
const queue = [];
let draftRevision = 0, buildSelections = [];
let agentDraftRequest, forkReviewID;
let capture;

function displayError(error) {
  status(error instanceof Error ? error.message : "Studio could not complete the request.");
}

async function call(path, { method = "GET", json, file, confirmation, packet, mime, signal } = {}) {
  if (!path.startsWith("/v1/")) throw new Error("Invalid companion request.");
  const headers = { ...csrf };
  const currentToken = token;
  if (currentToken) headers.authorization = `Bearer ${currentToken}`;
  let body;
  if (json !== undefined) {
    headers["content-type"] = "application/json";
    body = JSON.stringify(json);
  } else if (packet) {
    headers["content-type"] = mime;
    body = packet;
  } else if (file) {
    headers["content-type"] = file.type || "application/octet-stream";
    headers["x-omni-filename"] = encodeURIComponent(file.name);
    if (confirmation) headers["x-omni-confirm-import"] = "yes";
    body = file;
  }
  const response = await fetch("/companion/api" + path, {
    method, headers, body, signal: signal ?? sessionAbort.signal, credentials: "omit", redirect: "error", cache: "no-store", mode: "same-origin"
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    if (response.status === 401 && currentToken && currentToken === token) disconnect();
    throw new Error(typeof data.error === "string" ? data.error : `Studio returned HTTP ${response.status}.`);
  }
  return response;
}

const get = async (path) => (await call(path)).json();
const post = async (path, json) => (await call(path, { method: "POST", json })).json();
const brainPath = (id = control("brains")) => {
  if (!id) throw new Error("Choose a brain on Studio first.");
  return `/v1/brains/${encodeURIComponent(id)}`;
};

function updateControls() {
  const locked = working || !!turn || !!warmingSteer;
  const voiceActive = voice.isActive();
  byId("brains").disabled = locked || queue.length > 0;
  byId("refresh").disabled = locked;
  for (const id of ["send", "resume", "load", "unload", "export", "backup-mode"])
    byId(id).disabled = locked || !control("brains");
  if (queue.length || voiceActive) byId("send").disabled = true;
  if (voiceActive) byId("resume").disabled = true;
  byId("enqueue").hidden = !turn;
  byId("enqueue").disabled = !canQueueDraft();
  byId("send-queued").hidden = queue.length === 0;
  byId("send-queued").disabled = locked || !control("brains");
  for (const id of ["build", "merge", "import", "learn", "attach", "resources", "create-recovery", "evolution-start", "stage-build"])
    byId(id).querySelector("button").disabled = locked;
  for (const id of ["review-build-files", "review-merge-operations"]) byId(id).disabled = locked;
  for (const id of ["review-resources", "review-accelerators", "list-recovery", "brain-map", "map-more", "evolution-refresh", "nap"])
    byId(id).disabled = locked || !control("brains");
  byId("review-brain-settings").disabled = locked || !control("brains");
  byId("brain-settings").disabled = locked || !control("brains");
  accessControls.refresh(locked);
  byId("agent-refresh").disabled = locked || !control("brains");
  byId("agent-message").querySelector("button").disabled = locked || !control("brains");
  byId("agent-create").querySelector("button").disabled = locked || !forkReviewID;
  byId("stop").disabled = !turn && !warmingSteer;
  byId("pause").disabled = !turn || !!warmingSteer;
  updateSteering();
  byId("earlier").disabled = locked;
  byId("list-reviews").disabled = !control("brains");
  byId("list-questions").disabled = !control("brains");
  for (const kind of ["microphone", "camera", "screen"])
    byId("record-" + kind).disabled = locked || voiceActive || !control("brains") || !!capture || liveInput.isActive() || !canCapture(kind);
  byId("stop-capture").disabled = !capture?.recording || !!capture?.file;
  byId("discard-capture").disabled = !capture || working;
  byId("attach-capture").disabled = locked || !capture?.file;
  liveInput.refresh();
  gallery.refresh();
  voice.refresh();
}

function disconnect() {
  revision++;
  token = undefined;
  sessionAbort.abort();
  sessionAbort = new AbortController();
  turn?.controller.abort();
  warmingSteer?.controller.abort();
  turn = warmingSteer = undefined;
  working = false;
  messages = [];
  stagedFiles.clear();
  queue.length = 0; renderQueue();
  buildSelections = [];
  for (const id of ["build-selections", "merge-operations"]) byId(id).replaceChildren();
  for (const id of ["stage-build", "build", "merge"]) byId(id).reset();
  byId("bpw-field").hidden = true;
  previousPage = undefined;
  byId("brains").replaceChildren();
  byId("parents").replaceChildren();
  byId("history").replaceChildren();
  byId("reply").textContent = "";
  byId("reply").hidden = true;
  byId("best-work").hidden = true;
  byId("steer").reset();
  byId("backup-mode").value = "current";
  byId("message").value = "";
  resetBrainPanels();
  byId("workspace").hidden = true;
  byId("pair-panel").hidden = false;
  status("Disconnected. Request a new code to pair again.");
}

function resetBrainPanels() {
  voice.end();
  void liveInput.end(!!token);
  gallery.reset();
  clearCapture();
  resourceReview = mapCursor = undefined;
  byId("resources").hidden = true;
  clearBrainSettings();
  accessControls.reset();
  byId("map-more").hidden = true;
  for (const id of ["recovery-points", "map-records", "evolution-runs", "tool-reviews", "questions", "accelerators"]) byId(id).replaceChildren();
  for (const id of ["resources", "create-recovery", "evolution-start", "learn", "attach"]) byId(id).reset();
  agentDraftRequest = forkReviewID = undefined;
  byId("agent-note").textContent = "";
  byId("agent-message").reset();
  byId("agent-message").hidden = true;
  byId("agent-create").reset();
  byId("agent-create").hidden = true;
  for (const id of ["agent-forks", "agent-child", "agent-jobs", "agent-helpers"]) byId(id).replaceChildren();
  renderTaskFiles();
}

function renderHistory() {
  byId("history").replaceChildren(...messages.map((message) => {
    const row = document.createElement("li");
    row.dataset.role = message.role === "human" ? "human" : "brain";
    const author = document.createElement("strong");
    author.textContent = message.role === "human" ? "You" : "Brain";
    const content = String(message.content ?? "");
    row.append(author, document.createTextNode("\n" +
      (content.length > maxPreviewCharacters ? "[Earlier text is saved in Studio.]\n" + tail(content) : content)));
    return row;
  }));
  byId("earlier").hidden = previousPage === undefined;
}

async function history(older = false) {
  const id = control("brains"), generation = revision;
  if (!id) {
    messages = [];
    previousPage = undefined;
    renderHistory();
    return;
  }
  const before = older && previousPage !== undefined ? `&beforeSequence=${previousPage}` : "";
  const page = await get(brainPath(id) + "/messages?limit=50" + before);
  if (revision !== generation || control("brains") !== id) return;
  const rows = Array.isArray(page.messages) ? page.messages : [];
  const all = older ? [...rows, ...messages] : rows;
  const unique = [...new Map(all.map((item) => [item.id, item])).values()];
  messages = older ? unique.slice(0, maxHistoryMessages) : unique.slice(-maxHistoryMessages);
  previousPage = page.hasOlder && Number.isSafeInteger(page.nextBeforeSequence) ? page.nextBeforeSequence : undefined;
  renderHistory();
}

async function refresh() {
  const id = control("brains"), generation = revision;
  const { brains } = await get("/v1/brains");
  if (generation !== revision) return;
  const rows = (Array.isArray(brains) ? brains : []).filter((row) => row && typeof row.id === "string");
  const options = (parents) => rows.filter(row => !parents || row.readiness === "ready")
    .map((row) => new Option(row.architectureLabel ? `${row.name} · ${row.architectureLabel}` : row.name, row.id));
  byId("brains").replaceChildren(...options(false));
  byId("parents").replaceChildren(...options(true));
  if (rows.some((row) => row.id === id)) byId("brains").value = id;
  if (id !== control("brains")) resetBrainPanels();
  await history();
  status(rows.length ? "Connected to Studio." : "Connected. Build or import a brain on Studio to start.");
}

async function operation(work) {
  if (working || turn || warmingSteer) return;
  const generation = revision;
  working = true; updateControls();
  try { await work(); } catch (error) { if (generation === revision) displayError(error); }
  finally { if (generation === revision) { working = false; updateControls(); } }
}

function submit(id, work) {
  byId(id).addEventListener("submit", (event) => { event.preventDefault(); void work(); });
}
function click(id, work) {
  byId(id).addEventListener("click", () => { void work(); });
}

submit("pair", () => operation(async () => {
  const code = control("pair-code").trim();
  const data = await post("/v1/pair", { code, deviceName: "Web browser" });
  if (typeof data.token !== "string" || !/^[A-Za-z0-9_-]{43}$/.test(data.token)) throw new Error("Studio did not return a pairing receipt.");
  token = data.token;
  byId("pair").reset();
  byId("pair-panel").hidden = true;
  byId("workspace").hidden = false;
  await refresh();
}));
function logout() {
  const current = token;
  disconnect();
  if (current) void fetch("/companion/api/v1/disconnect", {
    method: "POST", headers: { ...csrf, authorization: `Bearer ${current}` }, credentials: "omit",
    redirect: "error", cache: "no-store", mode: "same-origin", keepalive: true
  }).catch(() => undefined);
}
click("disconnect", logout);
window.addEventListener("pagehide", logout);
click("refresh", () => operation(refresh));
click("earlier", () => operation(() => history(true)));
byId("brains").addEventListener("change", () => void operation(async () => { resetBrainPanels(); await history(); }));
byId("architecture").addEventListener("change", () => { byId("bpw-field").hidden = control("architecture") !== "mini"; });

function showBranchDraft() {
  const chosen = turn?.search?.branches.find(row => String(row.index) === control("branches"));
  byId("branch-draft").textContent = tail(chosen?.text ?? "");
  byId("branch-draft").hidden = !chosen?.text;
}
function tail(text) {
  let start = Math.max(0, text.length - maxPreviewCharacters);
  if (start && text.charCodeAt(start) >= 0xdc00 && text.charCodeAt(start) <= 0xdfff) start++;
  return text.slice(start);
}
byId("branches").addEventListener("change", showBranchDraft);
function showSearch(current, progress) {
  if (progress?.phase !== "best-work" || typeof progress.episodeId !== "string") return;
  const selected = current.search?.id === progress.episodeId ? control("branches") : "";
  const branches = Array.isArray(progress.branches) ? progress.branches.filter(row => Number.isInteger(row.index) && row.index >= 0 && row.index <= 16)
    : current.search?.id === progress.episodeId ? current.search.branches : [];
  current.search = { id: progress.episodeId, active: progress.active === true, branches };
  byId("best-work").hidden = false;
  byId("branch-status").textContent = `Best Work ${progress.completedBranches ?? 0}/${progress.admittedBranches ?? 0}`;
  updateSteering();
  byId("branches").replaceChildren(new Option("All branches", ""), ...branches.map(row => new Option(`Branch ${row.index + 1}`, row.index)));
  byId("branches").value = branches.some(row => String(row.index) === selected) ? selected : "";
  showBranchDraft();
}
function updateSteering() {
  const button = byId("steer-reply");
  button.hidden = !turn;
  const blocked = !turn || turn.spoken || turn.ended || turn.stopOrPauseRequested || !!warmingSteer || turn.steering;
  button.disabled = blocked || !(turn.steerReady || turn.search?.active) || !canQueueDraft();
  byId("steer-button").disabled = blocked || !turn.search?.active;
}
async function steerBestWork(current, text, selected) {
  const search = current?.search;
  if (!current || !search?.active || !text || current.steering || current.ended || current.stopOrPauseRequested || warmingSteer) return false;
  current.steering = true; updateSteering();
  try {
    await post(brainPath(current.brainId) + `/chat/${encodeURIComponent(current.id)}/steer-best-work`, {
      episodeId: search.id, text, ...(selected === "" ? {} : { branchIndex: Number(selected) })
    });
    return turn === current;
  } catch (error) { if (turn === current) displayError(error); }
  finally {
    current.steering = false;
    if (turn === current) updateSteering();
  }
  return false;
}
submit("steer", async () => {
  const text = control("direction").trim();
  if (await steerBestWork(turn, text, control("branches")) && control("direction").trim() === text) byId("direction").value = "";
});
click("steer-reply", async () => {
  const predecessor = turn, input = control("message").trim(), sentDraft = draftRevision;
  if (!predecessor || byId("steer-reply").disabled) return;
  if (predecessor.search?.active) {
    if (await steerBestWork(predecessor, input, "") && sentDraft === draftRevision) {
      byId("message").value = ""; updateControls();
    }
    return;
  }
  const turnId = crypto.randomUUID(), brainId = predecessor.brainId;
  await stream(brainPath(brainId) + "/chat", { turnId, input, replacesTurnId: predecessor.id }, brainId, turnId, undefined, predecessor);
});

function renderQueue() {
  byId("queued-messages").replaceChildren(...queue.map(entry => {
    const row = document.createElement("li"), remove = document.createElement("button");
    row.append(document.createTextNode(entry.input + " "));
    remove.type = "button"; remove.textContent = "Remove from queue";
    remove.disabled = turn?.queued === entry;
    remove.onclick = () => {
      const index = queue.indexOf(entry);
      if (turn?.queued === entry || index < 0) return;
      queue.splice(index, 1); renderQueue(); updateControls();
    };
    row.append(remove); return row;
  }));
}

function sendQueued() {
  const entry = queue[0];
  if (!entry || !token || working || turn || warmingSteer || entry.brainId !== control("brains")) return;
  return stream(brainPath(entry.brainId) + "/chat", { turnId: entry.id, input: entry.input }, entry.brainId, entry.id, entry);
}
function canQueueDraft() {
  return Boolean(turn && !turn.spoken && turn.submittedRevision !== draftRevision && warmingSteer?.submittedRevision !== draftRevision && control("message").trim());
}
byId("message").addEventListener("input", () => {
  draftRevision++;
  byId("enqueue").disabled = !canQueueDraft();
  updateSteering();
});
click("enqueue", () => {
  const input = control("message").trim();
  if (!canQueueDraft()) return;
  queue.push({ id: crypto.randomUUID(), brainId: turn.brainId, input });
  byId("message").value = "";
  renderQueue(); updateControls();
});
click("send-queued", sendQueued);

async function stream(path, body, id, turnId, queued, predecessor, spoken = false) {
  if (!token || working || warmingSteer || (predecessor ? turn !== predecessor : !!turn)) return;
  const current = { brainId: id, id: turnId, controller: new AbortController(),
    queued, spoken, initialDraft: !queued && !spoken && body.input !== undefined ? control("message") : undefined,
    submittedRevision: !queued && !spoken && body.input !== undefined ? draftRevision : undefined };
  const reply = byId("reply");
  const eventEncoding = new TextEncoder();
  const appendPreview = (text, reset = false) => {
    const next = (reset ? "" : reply.textContent) + text;
    reply.textContent = tail(next);
    if (reset || next.length > maxPreviewCharacters) reply.dataset.tail = next.length > maxPreviewCharacters ? "true" : "false";
  };
  const consumeDraft = () => {
    if (queued && queue[0] === queued) { queue.shift(); renderQueue(); }
    if (current.initialDraft === control("message") && current.submittedRevision === draftRevision) byId("message").value = "";
  };
  const beginPreview = () => {
    turn = current;
    byId("best-work").hidden = true; byId("steer").reset();
    reply.dataset.tail = "false";
    reply.hidden = false; reply.textContent = "";
    updateControls(); renderQueue();
  };
  if (predecessor) {
    warmingSteer = current; updateControls();
    status("Steer requested; waiting for the original reply’s safe boundary…");
  } else {
    beginPreview(); status("Waiting for Studio…");
  }
  let lineBuffer = "", terminal = false, accepted = false, streamResult, disposition, filesBound = false, drainQueue = false;
  const apply = (line) => {
    if (!line.trim() || turn !== current && warmingSteer !== current) return;
    if (line.length > maxEventBytes || eventEncoding.encode(line).byteLength > maxEventBytes)
      throw new Error("An individual Studio event is too large to display. Check the saved conversation in Studio.");
    if (terminal) throw new Error("Studio sent data after the reply ended.");
    const frame = JSON.parse(line);
    if (warmingSteer === current) {
      const event = frame.event;
      const starts = frame.type === "stream" && ["chat-input-accepted", "chat-token"].includes(event?.type);
      if (frame.type === "stream" && (event?.brainId !== id || event?.turnId !== turnId) ||
          ["result", "error"].includes(frame.type) && frame.turnId !== turnId) throw new Error("Studio sent a different reply.");
      if (starts || frame.type === "result") {
        warmingSteer = undefined;
        consumeDraft(); beginPreview(); status("Steered reply started.");
      } else if (frame.type === "error") {
        terminal = true; streamResult = frame; return;
      } else return;
    }
    if (frame.type === "stream") {
      const event = frame.event;
      if (event?.brainId !== id || event?.turnId !== turnId) throw new Error("Studio sent a different reply.");
      if (event.type === "chat-token") appendPreview(event.delta || "");
      if (event.type === "chat-input-accepted") accepted = true;
      if (!current.steerReady && ["chat-token", "chat-input-accepted"].includes(event.type)) {
        current.steerReady = true; updateSteering();
      }
      if (event.type === "chat-cognition") showSearch(current, event.progress);
      if (event.type === "chat-action" && event.actionEvent?.state === "approval-required")
        status(event.mobileReviewAvailable === true ? "A tool is waiting for approval." : "Approval needed in Studio.");
      if (event.type === "chat-state" && typeof event.state === "string") {
        status(event.state.replaceAll("-", " "));
        if (["stopped", "suspended", "detached", "no-reply", "steered"].includes(event.state)) disposition = event.state;
      }
    } else if (frame.type === "attachments-bound") {
      if (filesBound || frame.turnId !== turnId || !body.attachmentIds ||
          JSON.stringify(frame.attachmentIds) !== JSON.stringify(body.attachmentIds)) throw new Error("Studio did not bind the selected task files.");
      filesBound = true;
      const ids = new Set(frame.attachmentIds);
      stagedFiles.set(id, (stagedFiles.get(id) ?? []).filter(file => !ids.has(file.id)));
      renderTaskFiles();
    } else if (frame.type === "resumed-prefix") {
      if (frame.turnId !== turnId) throw new Error("Studio sent a different saved reply.");
      appendPreview(frame.text, frame.reset);
    } else if (frame.type === "result" || frame.type === "error") {
      if (frame.turnId !== turnId) throw new Error("Studio sent a different reply.");
      terminal = current.ended = true; updateSteering();
      streamResult = frame;
    }
  };
  try {
    const response = await call(path, { method: "POST", json: body, signal: current.controller.signal });
    if (!response.headers.get("content-type")?.includes("application/x-ndjson") || !response.body)
      throw new Error("Studio did not return a reply stream.");
    const reader = response.body.getReader(), decoder = new TextDecoder();
    try {
      for (;;) {
        const { value, done } = await reader.read();
        lineBuffer += decoder.decode(value, { stream: !done });
        let end;
        while ((end = lineBuffer.indexOf("\n")) !== -1) {
          apply(lineBuffer.slice(0, end));
          lineBuffer = lineBuffer.slice(end + 1);
        }
        if (lineBuffer.length > maxEventBytes) throw new Error("An individual Studio event is too large to display. Check Studio.");
        if (done) { apply(lineBuffer); break; }
      }
    } finally { await reader.cancel().catch(() => undefined); reader.releaseLock(); }
    if (warmingSteer === current) {
      throw new Error(streamResult?.error || "Studio did not accept the Steer. Queued messages were kept.");
    }
    if (turn !== current) return;
    if (!terminal) throw new Error("The connection ended before Studio confirmed the reply.");
    if (streamResult.type === "result" && body.attachmentIds?.length && !filesBound)
      throw new Error("Studio did not confirm binding the selected task files. Check history before retrying.");
    if (accepted || streamResult.type === "result") consumeDraft();
    if (streamResult.type === "error" && !disposition) displayError(new Error(streamResult.error || "The reply failed."));
    if (streamResult.type === "result") {
      await history();
      if (turn !== current) return;
      reply.hidden = true;
      if (!disposition) status("Reply saved on Studio.");
      drainQueue = !warmingSteer && !current.stopOrPauseRequested && (!disposition || disposition === "no-reply");
    }
    if (disposition) status(({ stopped: "Reply stopped on Studio.", suspended: "Reply paused on Studio.",
      detached: "Saved reply detached on Studio.", "no-reply": "Turn completed without a public reply.",
      steered: "Reply yielded to a newer direction." })[disposition]);
    if (spoken && !disposition && !current.stopOrPauseRequested && streamResult.type === "result" &&
        streamResult.brainMessage?.role === "brain" && typeof streamResult.brainMessage.content === "string") {
      return streamResult.brainMessage.content;
    }
  } catch (error) {
    if (warmingSteer === current) displayError(error);
    else if (turn === current) {
      if (accepted) {
        consumeDraft();
        status("This message was accepted. Check history before sending it again.");
      } else displayError(error);
    }
  } finally {
    if (warmingSteer === current) { warmingSteer = undefined; updateControls(); }
    if (turn === current) {
      turn = undefined; byId("steer-button").disabled = true; updateControls(); renderQueue();
      if (drainQueue) void sendQueued();
    }
  }
}

submit("chat", () => {
  const id = control("brains"), input = control("message").trim();
  if (!id || !input || queue.length || voice.isActive()) return;
  const turnId = crypto.randomUUID();
  const attachmentIds = (stagedFiles.get(id) ?? []).map(file => file.id);
  return stream(brainPath(id) + "/chat", { turnId, input, ...(attachmentIds.length ? { attachmentIds } : {}) }, id, turnId);
});
for (const [button, action] of [["stop", "cancel"], ["pause", "pause"]])
  click(button, async () => {
    const own = turn;
    if (action === "cancel" && warmingSteer) {
      warmingSteer.controller.abort(); warmingSteer = undefined; updateControls();
      if (!own) { status("Steer cancelled. Check the saved conversation in Studio."); return; }
    }
    if (!own) return;
    own.stopOrPauseRequested = true;
    updateSteering();
    try {
      const receipt = await call(brainPath(own.brainId) + `/chat/${encodeURIComponent(own.id)}/${action}`, { method: "POST" });
      if (turn !== own) return;
      const body = await receipt.json();
      if (turn !== own) return;
      if (body.cancelled || body.requested) status("Studio accepted the request.");
      else {
        own.stopOrPauseRequested = false; updateSteering();
        status("No change was confirmed. Check the reply status.");
      }
    } catch (error) {
      if (turn === own) { own.stopOrPauseRequested = false; updateSteering(); displayError(error); }
    }
  });
click("resume", async () => {
  if (working || turn || warmingSteer || !token || voice.isActive()) return;
  const id = control("brains");
  let saved;
  await operation(async () => {
    saved = (await get(brainPath(id) + "/resume")).resume;
    if (!saved) throw new Error("No eligible saved reply is available on Studio.");
  });
  if (saved && control("brains") === id) await stream(brainPath(id) + "/resume", saved, id, saved.turnId);
});

for (const action of ["load", "unload"]) click(action, () => operation(async () => {
  const path = brainPath() + "/lifecycle", selected = await get(path);
  if (action === "unload" && !window.confirm("Unload the selected brain on Studio?")) return;
  const result = await post(path, { operation: action, revision: selected.revision });
  status(result.status || `Brain state: ${result.phase}.`);
}));

function showResources(id, result) {
  if (id !== control("brains")) return;
  resourceReview = { id, sha: result.configSha256 };
  byId("ram-mode").value = result.mode;
  byId("ram-percent").value = result.mode === "manual" ? result.percent : 65;
  byId("ram-percent-field").hidden = result.mode !== "manual";
  byId("context-tokens").min = result.minimumContextTokens;
  byId("context-tokens").value = result.contextTokens;
  byId("resources").hidden = false;
}
click("review-resources", () => operation(async () => {
  const id = control("brains");
  showResources(id, await get(brainPath(id) + "/resources"));
}));
byId("ram-mode").addEventListener("change", () => { byId("ram-percent-field").hidden = control("ram-mode") !== "manual"; });
submit("resources", () => operation(async () => {
  const id = control("brains"), mode = control("ram-mode");
  if (resourceReview?.id !== id) throw new Error("Review this brain’s current allocation first.");
  const updated = await post(brainPath(id) + "/resources", { configSha256: resourceReview.sha, mode,
    percent: mode === "auto" ? 0 : Number(control("ram-percent")), contextTokens: Number(control("context-tokens")) });
  showResources(id, updated); status("Allocation updated on Studio.");
}));

function renderAccelerators(id, result) {
  if (id !== control("brains")) return;
  byId("accelerators").replaceChildren(...result.devices.map(device => {
    const form = document.createElement("form"), title = document.createElement("strong");
    title.textContent = `${device.label}${Number.isFinite(device.totalBytes) ? " · " + (device.totalBytes / 1024 ** 3).toFixed(1) + " GiB" : ""}`;
    const field = (name, input) => {
      const label = document.createElement("label"); label.append(document.createTextNode(name), input); return label;
    };
    const enabled = document.createElement("input"); enabled.type = "checkbox"; enabled.checked = device.allocation.enabled;
    const mode = document.createElement("select"); mode.append(new Option("Auto", "auto"), new Option("Manual", "manual"));
    mode.value = device.allocation.mode;
    const percent = document.createElement("input"); percent.type = "number"; percent.min = "1"; percent.max = "100";
    percent.required = true; percent.value = device.allocation.percent;
    const increase = document.createElement("input"); increase.type = "checkbox"; increase.checked = device.allocation.autoIncrease;
    increase.disabled = !result.allowAutomaticIncrease;
    const save = document.createElement("button"); save.type = "submit"; save.textContent = `Apply ${device.label} allocation`;
    form.append(title, field(`Enable ${device.label}`, enabled), field(`${device.label} allocation policy`, mode),
      field(`${device.label} budget (%)`, percent), field("Allow automatic increases", increase), save);
    form.onsubmit = event => {
      event.preventDefault();
      void operation(async () => {
        if (control("brains") !== id || !window.confirm(`Apply this exact allocation for ${device.label} on Studio?`)) return;
        const updated = await post(brainPath(id) + "/accelerators", {
          configSha256: result.configSha256, confirmed: true, allocation: {
            deviceId: device.id, enabled: enabled.checked, mode: mode.value, percent: Number(percent.value), autoIncrease: increase.checked
          }
        });
        resourceReview = undefined; byId("resources").hidden = true;
        renderAccelerators(id, updated); status("Accelerator allocation updated on Studio.");
      });
    };
    if (device.unavailableReason) {
      const detail = document.createElement("p"); detail.textContent = device.unavailableReason; form.append(detail);
    }
    return form;
  }));
  if (!result.devices.length) status("No accelerators were reported by this Studio host.");
}
click("review-accelerators", () => operation(async () => {
  const id = control("brains"); renderAccelerators(id, await get(brainPath(id) + "/accelerators"));
}));

const brainSettingLabels = { onlineLearning: "background learning", activeMode: "Active mode",
  bestWorkEnabled: "Best Work", autoLoad: "Auto-load" };

function clearBrainSettings() {
  byId("brain-settings").hidden = true;
  byId("brain-settings").replaceChildren();
}

function showBrainSettings(id, saved) {
  if (id !== control("brains")) return;
  if (saved?.schemaVersion !== 1 || saved.brainId !== id || typeof saved.configSha256 !== "string" ||
      !/^[a-f0-9]{64}$/.test(saved.configSha256) || Object.keys(brainSettingLabels).some(key => typeof saved[key] !== "boolean") ||
      !Number.isSafeInteger(saved.autoLoadRevision) || saved.autoLoadRevision < 0 ||
      !Number.isSafeInteger(saved.bestWorkExplorationBranches) || saved.bestWorkExplorationBranches < 1 || saved.bestWorkExplorationBranches > 16)
    throw new Error("Studio returned incompatible brain settings.");

  const area = byId("brain-settings");
  const saveSetting = (setting, value, summary) => operation(async () => {
    if (id !== control("brains") || value === saved[setting] || !window.confirm(`${summary} for the selected brain on Studio?`)) return;
    const owner = revision;
    clearBrainSettings();
    const result = await post(brainPath(id) + "/settings", { brainId: id, configSha256: saved.configSha256,
      confirmed: true, setting, value, ...(setting === "autoLoad" ? { autoLoadRevision: saved.autoLoadRevision } : {}) });
    if (owner !== revision || id !== control("brains")) return;
    if (result?.[setting] !== value || setting === "autoLoad" && result.autoLoadRevision !== saved.autoLoadRevision + 1)
      throw new Error("Studio did not confirm that setting. Review it again.");
    if (result.configSha256 !== saved.configSha256) {
      resourceReview = undefined; byId("resources").hidden = true;
      byId("accelerators").replaceChildren();
    }
    showBrainSettings(id, result);
    status("Brain setting saved on Studio.");
  });
  const toggles = Object.entries(brainSettingLabels).map(([setting, label]) => {
    const row = document.createElement("p"), button = document.createElement("button");
    button.type = "button";
    button.textContent = `${saved[setting] ? "Disable" : "Enable"} ${label}`;
    button.onclick = () => void saveSetting(setting, !saved[setting], button.textContent);
    row.append(button);
    return row;
  });
  const form = document.createElement("form"), label = document.createElement("label"), count = document.createElement("input");
  count.type = "number"; count.min = "1"; count.max = "16"; count.required = true; count.value = saved.bestWorkExplorationBranches;
  label.append("Extra Best Work candidates", count);
  const apply = document.createElement("button"); apply.type = "submit"; apply.textContent = "Change extra candidates";
  form.append(label, apply);
  form.onsubmit = event => {
    event.preventDefault();
    void saveSetting("bestWorkExplorationBranches", count.valueAsNumber, `Set extra Best Work candidates to ${count.valueAsNumber}`);
  };
  area.replaceChildren(...toggles, form);
  area.hidden = false;
}

click("review-brain-settings", () => operation(async () => {
  const id = control("brains"), owner = revision;
  clearBrainSettings();
  const saved = await get(brainPath(id) + "/settings");
  if (owner === revision) showBrainSettings(id, saved);
}));

function actionRow(content, label, action) {
  const row = document.createElement("li");
  row.append(document.createTextNode(content + " "));
  if (label && action) {
    const button = document.createElement("button");
    button.type = "button"; button.textContent = label;
    button.addEventListener("click", () => { void operation(action); });
    row.append(button);
  }
  return row;
}

function renderTaskFiles() {
  const selected = control("brains"), path = selected ? brainPath(selected) + "/attachments" : "";
  byId("task-files").replaceChildren(...(stagedFiles.get(selected) ?? []).map(file => actionRow(file.displayName, "Remove", async () => {
    if (selected !== control("brains")) return;
    await call(path + "/" + encodeURIComponent(file.id), { method: "DELETE" });
    stagedFiles.set(selected, (stagedFiles.get(selected) ?? []).filter(item => item.id !== file.id));
    renderTaskFiles();
  })));
}
async function stageTaskFile(file) {
  const id = control("brains"), generation = revision;
  if (!file) return;
  const { attachment } = await (await call(brainPath(id) + "/attachments", { method: "POST", file })).json();
  if (generation !== revision || id !== control("brains")) return;
  if (!attachment || typeof attachment.id !== "string" || attachment.bytes !== file.size)
    throw new Error("Studio did not confirm staging this file.");
  stagedFiles.set(id, [...(stagedFiles.get(id) ?? []), attachment]);
  renderTaskFiles(); status("File attached to the next message only.");
  return true;
}
submit("attach", () => operation(async () => {
  if (await stageTaskFile(byId("attachment-file").files[0])) byId("attach").reset();
}));

function clearCapture() {
  const current = capture; capture = undefined;
  current?.controller.abort();
  for (const id of ["video-preview", "audio-preview"]) {
    const player = byId(id); player.removeAttribute("src"); player.load(); player.hidden = true;
  }
  if (current?.url) URL.revokeObjectURL(current.url);
}
for (const kind of ["microphone", "camera", "screen"]) click("record-" + kind, async () => {
  const id = control("brains");
  if (!token || working || turn || capture || !id || liveInput.isActive() || voice.isActive()) return;
  const current = { id, kind, controller: new AbortController() };
  capture = current; updateControls();
  try {
    current.recording = await recordCapture(kind, current.controller.signal);
    if (capture !== current) return;
    status(`Recording ${kind} on this device.`); updateControls();
    const result = await current.recording.finished;
    if (capture !== current) return;
    if (!result.file) {
      clearCapture(); status(result.error || "Capture discarded."); updateControls(); return;
    }
    current.file = result.file;
    current.url = URL.createObjectURL(result.file);
    const preview = byId(kind === "microphone" ? "audio-preview" : "video-preview");
    preview.src = current.url; preview.hidden = false;
    status("Review the capture before attaching."); updateControls();
  } catch (error) {
    if (capture === current) { clearCapture(); displayError(error); updateControls(); }
  }
});
click("stop-capture", () => capture?.recording?.stop());
click("discard-capture", () => { clearCapture(); status("Capture discarded."); updateControls(); });
click("attach-capture", () => operation(async () => {
  const current = capture;
  if (!current?.file || current.id !== control("brains")) return;
  if (await stageTaskFile(current.file) && capture === current) clearCapture();
}));
document.addEventListener("visibilitychange", () => {
  if (document.hidden && capture && capture.kind !== "screen" && !capture.file) {
    clearCapture(); status("Capture stopped when this tab went into the background."); updateControls();
  }
});

async function listToolReviews() {
  const id = control("brains"), generation = revision, base = brainPath(id);
  const isCurrent = () => id === control("brains") && generation === revision;
  const { reviews } = await get(base + "/tool-reviews");
  if (!isCurrent()) return;
  byId("tool-reviews").replaceChildren(...(reviews ?? []).map(({ turnId, actionEventId }) => {
    const row = document.createElement("li"), detail = document.createElement("pre");
    const open = document.createElement("button");
    open.type = "button"; open.textContent = "Open tool review";
    detail.className = "draft";
    open.onclick = async () => {
      open.disabled = true;
      try {
        const path = base + `/chat/${encodeURIComponent(turnId)}/tool-review/${encodeURIComponent(actionEventId)}`;
        const review = await get(path);
        if (!isCurrent() || review.actionEventId !== actionEventId || !/^[a-f0-9]{64}$/.test(review.reviewId)) return;
        detail.textContent = `${review.toolId} · ${review.action}\n${review.argumentDetails}\n${review.advisory ?? ""}`;
        const decisions = ["approve", "decline"].map(choice => {
          const button = document.createElement("button");
          button.type = "button"; button.textContent = choice === "approve" ? "Approve once" : "Decline";
          button.onclick = async () => {
            if (!isCurrent()) return;
            for (const control of decisions) control.disabled = true;
            try {
              await post(path, { choice, reviewId: review.reviewId });
              if (isCurrent()) { row.remove(); status("Studio recorded the decision."); }
            } catch (error) {
              if (isCurrent()) displayError(error);
            }
          };
          return button;
        });
        row.replaceChildren(detail, ...decisions);
      } catch (error) { if (isCurrent()) displayError(error); open.disabled = false; }
    };
    row.append(open);
    return row;
  }));
  if (!reviews?.length) status("No eligible tool reviews for this session.");
}
click("list-reviews", () => listToolReviews().catch(displayError));

async function listQuestions() {
  const id = control("brains"), generation = revision, path = brainPath(id) + "/questions";
  const isCurrent = () => id === control("brains") && generation === revision;
  const { questions } = await get(path);
  if (!isCurrent()) return;
  byId("questions").replaceChildren(...(questions ?? []).map(question => {
    const row = document.createElement("li"), title = document.createElement("strong");
    title.textContent = question.prompt;
    row.append(title);
    if (question.detail) {
      const detail = document.createElement("p"); detail.textContent = question.detail; row.append(detail);
    }
    const form = document.createElement("form"), inputs = [];
    if (question.mode !== "text") for (const option of question.options ?? []) {
      const label = document.createElement("label"), input = document.createElement("input");
      label.className = "check";
      input.type = question.mode === "multiple" ? "checkbox" : "radio";
      input.name = "answer-option";
      input.value = option.id;
      label.append(input, document.createTextNode(option.label));
      form.append(label); inputs.push(input);
    }
    let written;
    if (question.mode === "text" || question.allowOther) {
      const label = document.createElement("label");
      written = document.createElement("textarea");
      written.maxLength = 16384; written.rows = 2;
      label.append(document.createTextNode(question.mode === "text" ? "Answer" : "Other answer"), written);
      form.append(label);
    }
    const save = document.createElement("button");
    save.type = "submit"; save.textContent = "Save answer"; form.append(save); row.append(form);
    form.onsubmit = async event => {
      event.preventDefault();
      if (!isCurrent() || save.disabled) return;
      const optionIds = inputs.filter(input => input.checked).map(input => input.value);
      const text = written?.value.trim();
      if (text && optionIds.length || !text && (!optionIds.length ||
          optionIds.length < (question.minSelections ?? 1) || optionIds.length > (question.maxSelections ?? inputs.length))) {
        status("Give one valid answer for this question."); return;
      }
      save.disabled = true;
      try {
        const result = await post(path + "/" + encodeURIComponent(question.id) + "/respond", {
          requestSha256: question.requestSha256, response: text ? { text } : { optionIds }
        });
        if (!isCurrent()) return;
        if (result.questionId !== question.id || result.status !== "answered") throw new Error("Studio did not confirm this answer.");
        row.remove(); status("Answer saved on Studio.");
      } catch (error) { if (isCurrent()) { displayError(error); save.disabled = false; } }
    };
    return row;
  }));
  if (!questions?.length) status("No pending questions.");
}
click("list-questions", () => listQuestions().catch(displayError));

async function listRecovery() {
  const id = control("brains"), path = brainPath(id) + "/recovery-points";
  const { points, revision: savedRevision } = await get(path);
  if (id !== control("brains")) return;
  byId("recovery-points").replaceChildren(...(points ?? []).map(point => actionRow(point.label || "Saved recovery point", "Restore", async () => {
    if (control("brains") !== id || !window.confirm("Restore this exact brain recovery point on Studio?")) return;
    await post(path + "/" + encodeURIComponent(point.id) + "/restore", { revision: savedRevision, checksum: point.checksum });
    await history(); await listRecovery(); status("Recovery point restored on Studio.");
  })));
}
click("list-recovery", () => operation(listRecovery));
submit("create-recovery", () => operation(async () => {
  if (!window.confirm("Save a recovery point for the selected brain on Studio?")) return;
  await post(brainPath() + "/recovery-points", { label: control("recovery-label").trim() });
  byId("create-recovery").reset(); await listRecovery(); status("Recovery point saved on Studio.");
}));

async function readMap(more = false) {
  const id = control("brains");
  const page = await get(brainPath(id) + "/map" + (more && mapCursor ? "?cursor=" + encodeURIComponent(mapCursor) : ""));
  if (id !== control("brains")) return;
  byId("map-records").replaceChildren(...(page.records ?? []).map(row => actionRow(`${row.label} — ${row.detail}`)));
  mapCursor = page.nextCursor;
  byId("map-more").hidden = !mapCursor;
  status(page.available ? "Saved Brain Map read on Studio." : page.reason || "No saved map is available.");
}
click("brain-map", () => operation(() => readMap()));
click("map-more", () => operation(() => readMap(true)));

async function listEvolution() {
  const id = control("brains"), path = brainPath(id) + "/evolution";
  const { runs } = await get(path);
  if (id !== control("brains")) return;
  byId("evolution-runs").replaceChildren(...(runs ?? []).map(run => {
    const row = actionRow(`${run.activity === "nap" ? "Nap" : "Improvement run"} · ${run.state} · ${run.evaluationPassed ? "evaluation passed" : "not approved for installation"}`);
    for (const command of (run.actions ?? []).filter(value => ["stop", "install", "rollback"].includes(value))) {
      const button = document.createElement("button");
      button.type = "button"; button.textContent = command[0].toUpperCase() + command.slice(1);
      button.addEventListener("click", () => { void operation(async () => {
        if (control("brains") !== id || !window.confirm(`${button.textContent} this exact run on Studio?`)) return;
        await post(path, { command, confirmed: true, candidateId: run.candidateId, revision: run.revision });
        await listEvolution(); status("Studio confirmed the improvement operation.");
      }); });
      row.append(button);
    }
    return row;
  }));
}
click("evolution-refresh", () => operation(listEvolution));
click("nap", () => operation(async () => {
  if (!window.confirm("Start Nap on Studio with the brain’s saved evaluation configuration?")) return;
  const result = await post(brainPath() + "/evolution", { command: "nap", confirmed: true });
  status(`Nap queued on Studio · ${result.runId}`);
  await listEvolution();
}));
submit("evolution-start", () => operation(async () => {
  const objective = control("evolution-objective").trim(), text = control("evolution-text").trim();
  if (!objective || !window.confirm("Start this improvement run on Studio? It will not install itself.")) return;
  const result = await post(brainPath() + "/evolution", { command: text ? "train" : "replay", objective, confirmed: true, ...(text ? { text } : {}) });
  byId("evolution-start").reset(); status(`Improvement queued on Studio · ${result.runId}`);
  await listEvolution();
}));

submit("learn", () => operation(async () => {
  const file = byId("learn-file").files[0];
  if (!file || !window.confirm("Send this file to the selected brain’s Learn workflow on Studio?")) return;
  status("Studio is processing the file…");
  const receipt = await (await call(brainPath() + "/experience", { method: "POST", file })).json();
  const warnings = (receipt.results ?? []).flatMap(row => row.warnings ?? []);
  byId("learn").reset();
  status(warnings.length ? warnings.join(" ") : "Studio returned the learning receipt.");
}));
submit("import", () => operation(async () => {
  const file = byId("import-file").files[0];
  if (!file || !window.confirm("Import this private brain backup on Studio?")) return;
  await call("/v1/brain-import", { method: "POST", file, confirmation: true });
  byId("import").reset();
  await refresh(); status("Backup imported on Studio.");
}));
click("export", () => operation(async () => {
  const mode = control("backup-mode"), id = control("brains"), generation = revision;
  const description = { current: "current backup", origin: "original backup", "private-archive": "private archive with Recovery Points" }[mode];
  if (!description || !id) return;
  const name = `omni-${mode}.omni`;
  const supportsStreaming = typeof window.showSaveFilePicker === "function";
  if (!window.confirm(`Download the selected brain’s ${description}? It may contain private conversations and learning material.`)) return;
  const file = supportsStreaming ? await window.showSaveFilePicker({
    suggestedName: name, types: [{ description: "Omni brain backup", accept: { "application/octet-stream": [".omni"] } }]
  }) : undefined;
  const current = () => generation === revision && control("brains") === id;
  if (!current()) return;
  const response = await call(brainPath(id) + "/export", { method: "POST", json: { mode, confirmed: true } });
  const size = Number(response.headers.get("content-length"));
  if (!Number.isSafeInteger(size) || size < 1 || !response.body || response.headers.get("content-type") !== "application/octet-stream") {
    await response.body?.cancel();
    throw new Error("Studio did not declare a complete backup.");
  }
  if (file) {
    let output;
    let bytes = 0;
    try {
      output = await file.createWritable();
      await response.body.pipeTo(new WritableStream({
        write(chunk) { bytes += chunk.byteLength; if (!current() || bytes > size) throw new Error("Backup changed or the pairing ended."); return output.write(chunk); }
      }));
      if (!current() || bytes !== size) throw new Error("Studio did not send the full backup to the active companion.");
      await output.close();
    } catch (error) {
      await output?.abort().catch(() => undefined);
      await response.body.cancel().catch(() => undefined);
      throw error;
    }
  } else {
    if (size > 64 * 1024 * 1024) {
      await response.body.cancel();
      throw new Error("Use Studio or a browser with streaming Save As for large backups.");
    }
    const blob = await response.blob();
    if (blob.size !== size) throw new Error("Studio did not send the full backup.");
    if (!current()) return;
    const url = URL.createObjectURL(blob), link = document.createElement("a");
    link.href = url; link.download = name;
    document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  status(file ? "Backup saved." : "Download requested.");
}));
async function listAgentStatus(id = control("brains")) {
  const generation = revision, path = brainPath(id) + "/agents";
  const { schemaVersion, brainId, native, jobs, helpers, canMessage, canReviewMerge, forkReview } = await get(path);
  if (revision !== generation || control("brains") !== id) return;
  if (schemaVersion !== 1 || brainId !== id || !Array.isArray(native) || !Array.isArray(jobs) || !Array.isArray(helpers))
    throw new Error("Studio did not return the selected brain’s agent status.");
  const names = new Map(native.map(fork => [fork.id, fork.name]));
  const selected = control("agent-child");
  byId("agent-child").replaceChildren(new Option("Choose a native fork", ""), ...native.map(fork => new Option(fork.name, fork.id)));
  if (names.has(selected)) byId("agent-child").value = selected;
  byId("agent-message").hidden = !canMessage || !native.length;
  forkReviewID = canMessage === true && typeof forkReview?.id === "string" ? forkReview.id : undefined;
  byId("agent-create").hidden = !forkReviewID;
  byId("agent-note").textContent = !native.length && !helpers.length ? "No saved agents for this brain."
    : !canMessage && native.length ? "Fork tasks are disabled for this brain on Studio." : "";
  byId("agent-forks").replaceChildren(...native.map(fork => {
    const pending = jobs.some(job => job.childId === fork.id && job.kind === "merge" &&
      ["queued", "previewing", "applying", "interrupted"].includes(job.state));
    return actionRow(`${fork.name} · ${fork.state}`, `Review merge for ${fork.name}`, canReviewMerge === true && !pending
      ? () => reviewNativeMerge(id, generation, fork.id) : undefined);
  }));
  const stop = (command, field, rowID, label) => async () => {
    if (generation !== revision || control("brains") !== id || !window.confirm(`Stop ${label} on Studio?`)) return;
    const reply = await post(path, { command, [field]: rowID, confirmed: true });
    const row = command === "stop-helper" ? reply.helper : reply.job;
    if (generation !== revision || control("brains") !== id) return;
    if (reply.schemaVersion !== 1 || reply.brainId !== id || row?.id !== rowID ||
        (command === "stop-native-message" && row.kind !== "message") ||
        (command === "stop-native-merge" && row.kind !== "merge"))
      throw new Error("Studio did not confirm the selected agent operation.");
    status(["sending", "previewing"].includes(row.state) ? "Stop requested. Refresh for the final job status." : `Studio reported: ${row.state}.`);
    await listAgentStatus(id);
  };
  byId("agent-jobs").replaceChildren(...jobs.map(job => {
    const name = names.get(job.childId) ?? job.childId;
    const merge = job.kind === "merge", description = `${merge ? "Learned-state merge" : "Fork task"} · ${name} · ${job.state} · ${job.id.slice(0, 8)}`;
    const action = merge ? "Stop merge" : "Stop task";
    return actionRow(description, action, job.canStop === true
      ? stop(merge ? "stop-native-merge" : "stop-native-message", "jobId", job.id, `${merge ? "merge from" : "task on"} “${name}”`) : undefined);
  }));
  byId("agent-helpers").replaceChildren(...helpers.map(helper => {
    const name = `${helper.channel === "reviewer" ? "Reviewer" : "Assistant"} helper ${helper.id.replace(/^external-/, "").slice(0, 8)}`;
    return actionRow(`${name} · ${helper.state}`, "Stop helper", helper.canStop === true
      ? stop("stop-helper", "helperId", helper.id, name) : undefined);
  }));
}
async function reviewNativeMerge(id, generation, childId) {
  const current = () => generation === revision && control("brains") === id;
  if (!current()) return;
  const path = brainPath(id) + "/agents";
  status("Preparing the exact learned-state merge review on Studio…");
  const reply = await post(path, { command: "review-native-merge", confirmed: true, childId });
  if (!current()) return;
  const review = reply.review;
  if (reply.schemaVersion !== 1 || reply.brainId !== id || review?.parentId !== id || review?.childId !== childId ||
      typeof review.id !== "string" || review.sourceRetained !== true || review.weightsAveraged !== false)
    throw new Error("Studio did not return an exact review for this fork.");
  if (review.canApply !== true) {
    status(review.conflicts > 0 ? "Studio found merge conflicts. Review them on Studio; no merge was queued."
      : "Studio found no transferable learned state. No merge was queued.");
    return;
  }
  const scope = typeof review.learnedMiniRoles === "number" ? `${review.learnedMiniRoles} learned Mini roles.`
    : `${review.newConcepts} concepts, ${review.newIdeas} ideas, ${review.newSynapses} synapses, ${review.newEvidence} evidence records, ${review.newFiles} files and ${review.retainedContextAdded} retained context tokens.`;
  if (!window.confirm(`Merge learned state from “${review.sourceName}” into “${review.targetName}” on Studio?\n\n${scope}\nThe fork is kept. Weights are not averaged. Once applying starts, Stop is unavailable.`)) {
    status("Reviewed merge not queued."); return;
  }
  const accepted = await post(path, { command: "confirm-native-merge", confirmed: true, childId, reviewId: review.id });
  if (!current()) return;
  if (accepted.schemaVersion !== 1 || accepted.brainId !== id || accepted.job?.kind !== "merge" || accepted.job?.childId !== childId)
    throw new Error("Studio did not acknowledge this exact merge request. Refresh before making another.");
  status(`Merge: ${accepted.job.state} on Studio.`);
  await listAgentStatus(id);
}
click("agent-refresh", () => operation(listAgentStatus));
submit("agent-create", () => operation(async () => {
  const id = control("brains"), generation = revision, name = control("agent-fork-name").trim(), reviewId = forkReviewID;
  if (!reviewId || !name || name.length > 120) throw new Error("Refresh agent status and enter a fork name of up to 120 characters.");
  const parent = byId("brains").selectedOptions[0]?.textContent;
  if (!window.confirm(`Create the saved fork “${name}” from “${parent}” on Studio? It will not load or start a task.`)) return;
  forkReviewID = undefined;
  byId("agent-create").hidden = true;
  status("Saving the native fork on Studio…");
  const reply = await post(brainPath(id) + "/agents", { command: "create-native-fork", confirmed: true, reviewId, name });
  if (generation !== revision || control("brains") !== id) return;
  if (reply.schemaVersion !== 1 || reply.brainId !== id || reply.fork?.parentId !== id || reply.fork?.name !== name ||
      typeof reply.fork?.id !== "string" || reply.fork.id === id)
    throw new Error("Studio did not confirm the selected saved fork. Refresh agent status before making another.");
  byId("agent-create").reset();
  status(`Saved “${name}” on Studio without loading it.`);
  try { await listAgentStatus(id); }
  catch { if (generation === revision && control("brains") === id) status(`Saved “${name}” on Studio. Refresh agent status to see it.`); }
}));
submit("agent-message", () => operation(async () => {
  const id = control("brains"), generation = revision, childId = control("agent-child"), text = control("agent-text").trim();
  if (!childId || !text || text.includes("\0") || new TextEncoder().encode(text).byteLength > 4096)
    throw new Error("Enter nonempty task instructions of up to 4096 UTF-8 bytes.");
  const target = byId("agent-child").selectedOptions[0]?.textContent;
  if (!window.confirm(`Queue a task on “${target}” on Studio? This can load and run the fork when resources are ready. It will not merge learned state.\n\n${text}`)) return;
  if (agentDraftRequest?.childId !== childId || agentDraftRequest.text !== text)
    agentDraftRequest = { childId, text, requestId: crypto.randomUUID() };
  const reply = await post(brainPath(id) + "/agents", { command: "message-native", confirmed: true, ...agentDraftRequest });
  if (generation !== revision || control("brains") !== id) return;
  if (reply.schemaVersion !== 1 || reply.brainId !== id || reply.job?.childId !== childId || reply.job?.kind !== "message")
    throw new Error("Studio did not confirm the selected native fork.");
  agentDraftRequest = undefined;
  byId("agent-text").value = "";
  status(`Fork task: ${reply.job.state} on Studio.`);
  await listAgentStatus(id);
}));

function renderBuildSelections() {
  byId("build-selections").replaceChildren(...buildSelections.map(file => actionRow(file.name, "Remove", async () => {
    await call("/v1/build-material/" + encodeURIComponent(file.id), { method: "DELETE" });
    buildSelections = buildSelections.filter(row => row.id !== file.id);
    renderBuildSelections();
  })));
}
click("review-build-files", () => operation(async () => {
  const generation = revision, result = await get("/v1/build-material");
  if (generation !== revision) return;
  buildSelections = result.selections ?? []; renderBuildSelections();
}));
submit("stage-build", () => operation(async () => {
  const generation = revision;
  for (const file of byId("build-files").files) {
    if (generation !== revision) return;
    const { selection } = await (await call("/v1/build-material", { method: "POST", file })).json();
    if (generation !== revision) return;
    if (!selection || typeof selection.id !== "string" || selection.bytes !== file.size)
      throw new Error("Studio did not confirm the exact Build file.");
    buildSelections.push(selection); renderBuildSelections();
  }
  byId("stage-build").reset();
  status("Initial learning files staged on Studio.");
}));
submit("build", () => operation(async () => {
  const name = control("build-name").trim(), architecture = control("architecture");
  if (!name || !window.confirm(`Build “${name}” on Studio?`)) return;
  const body = { name, architecture, personalized: byId("personalized").checked, confirmed: true };
  if (architecture === "mini") body.miniBpw = control("mini-bpw");
  if (buildSelections.length) body.selectionIds = buildSelections.map(file => file.id);
  status("Studio is building the brain…");
  const result = await post("/v1/build", body);
  buildSelections = []; renderBuildSelections();
  byId("build").reset(); byId("bpw-field").hidden = true;
  await refresh(); status(`${result.name} is ready on Studio.`);
}));
submit("merge", () => operation(async () => {
  const name = control("merge-name").trim(), parentIds = [...byId("parents").selectedOptions].map(row => row.value);
  if (parentIds.length < 2) throw new Error("Choose at least two compatible parents.");
  if (!name || !window.confirm(`Merge ${parentIds.length} parents on Studio? Originals are kept.`)) return;
  status("Studio is merging the selected brains…");
  const result = await post("/v1/merge", { name, parentIds, confirmed: true });
  await refresh();
  status(result.error || (result.state === "complete" ? "Merged brain is ready on Studio." : `Merge ${result.state}. See the saved operation on Studio.`));
}));
async function listMerges() {
  const generation = revision, { operations } = await get("/v1/merge-operations");
  if (generation !== revision) return;
  byId("merge-operations").replaceChildren(...(operations ?? []).map(entry => {
    const row = document.createElement("li"), label = document.createElement("span");
    label.textContent = `${entry.name} · ${entry.state}`;
    row.append(label);
    const commands = entry.state === "paused" ? ["resume", "cancel"]
      : ["complete", "failed", "cancelled"].includes(entry.state) ? [] : ["pause", "cancel"];
    for (const command of commands) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = ({ resume: "Resume", pause: "Pause", cancel: "Stop" })[command];
      button.onclick = () => { void operation(async () => {
        if (generation !== revision || !window.confirm(`${button.textContent} this exact saved merge on Studio?`)) return;
        await post("/v1/merge-operations/" + encodeURIComponent(entry.operationId), { command, confirmed: true });
        await listMerges(); status("Studio confirmed the merge operation.");
      }); };
      row.append(button);
    }
    return row;
  }));
}
click("review-merge-operations", () => operation(listMerges));
const accessControls = createCompanionAccess({ get, post, context: () => token && control("brains") ? { brainId: control("brains"), revision } : undefined,
  operation, status });
const liveInput = createLiveCompanion({ call, selectedBrain: () => control("brains"),
  launchAllowed: () => !!token && !working && !turn && !capture && !voice.isActive(), changed: updateControls });
const gallery = createCompanionGallery({ call, selectedBrain: () => control("brains"), available: () => !!token && !!control("brains") });
const voice = createCompanionVoice({
  context: () => token && control("brains") ? { brainId: control("brains"), revision } : undefined,
  canStart: () => !!token && !!control("brains") && !working && !turn && !warmingSteer && !capture && !liveInput.isActive() && !queue.length,
  canSubmit: () => !!token && !working && !turn && !warmingSteer && !queue.length,
  send: (id, input) => {
    const turnId = crypto.randomUUID();
    return stream(brainPath(id) + "/chat", { turnId, input }, id, turnId, undefined, undefined, true);
  },
  interrupt: async id => {
    const own = turn;
    if (!own?.spoken || own.brainId !== id || own.ended || own.stopOrPauseRequested) return false;
    own.stopOrPauseRequested = true;
    try {
      const response = await call(brainPath(id) + `/chat/${encodeURIComponent(own.id)}/cancel`, { method: "POST" });
      return (await response.json()).cancelled > 0;
    } finally { if (turn === own) updateSteering(); }
  },
  checkPairing: async signal => { if ((await (await call("/v1/session", { signal })).json()).schemaVersion !== 1) throw new Error("Invalid pairing acknowledgement."); },
  changed: updateControls
});
updateControls();
