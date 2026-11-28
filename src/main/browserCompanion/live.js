const sources = ["camera", "screen", "microphone"];
const byId = id => document.getElementById(id);

function available(source) {
  if (!window.isSecureContext) return false;
  if (source === "screen") return typeof navigator.mediaDevices?.getDisplayMedia === "function";
  return typeof navigator.mediaDevices?.getUserMedia === "function" &&
    (source !== "microphone" || typeof AudioContext === "function" && typeof AudioWorkletNode === "function");
}

export function createLiveCompanion({ call, selectedBrain, launchAllowed, changed }) {
  let active, ending = false;
  const video = byId("live-input-video");
  const status = text => { byId("live-input-status").textContent = text; };
  const route = entry => `/v1/brains/${encodeURIComponent(entry.brainId)}/live-observation`;

  function refresh() {
    for (const source of sources)
      byId("start-live-" + source).disabled = !!active || ending || !launchAllowed() || !available(source);
    byId("stop-live").disabled = !active;
  }

  async function end(notifyStudio, explanation) {
    const entry = active;
    if (!entry) return;
    active = undefined; ending = true;
    // With an admitted session, let the explicit DELETE own retirement.
    // Aborting an in-flight frame first could race it with host-side Cancel.
    if (!entry.session || !notifyStudio) entry.controller.abort();
    clearInterval(entry.timer);
    clearTimeout(entry.watchdog);
    for (const track of entry.stream?.getTracks() ?? []) track.stop();
    if (entry.worklet) {
      entry.worklet.port.onmessage = null;
      entry.worklet.disconnect();
    }
    entry.input?.disconnect();
    if (entry.audio) void entry.audio.close().catch(() => undefined);
    video.srcObject = null; video.hidden = true;
    changed(); refresh();
    try {
      if (entry.session && notifyStudio) {
        const response = await call(route(entry) + "/" + encodeURIComponent(entry.session.sessionId), {
          method: "DELETE", signal: AbortSignal.timeout(8000)
        });
        const { state } = await response.json();
        if (!["stopped", "cancelled"].includes(state)) throw new Error("Studio did not confirm Stop.");
        status(explanation || "Live observation ended on Studio.");
      } else {
        status(explanation || "Local capture ended.");
      }
    } catch {
      status(explanation || "Local capture ended. Studio did not confirm Stop; an idle session expires automatically.");
    } finally { entry.controller.abort(); ending = false; changed(); refresh(); }
  }

  function requireLiveTraffic(entry) {
    clearTimeout(entry.watchdog);
    entry.watchdog = setTimeout(() => {
      if (active === entry) void end(true, "Live capture stopped because Studio did not confirm further frames.");
    }, 17_000);
  }

  async function send(entry, packet, mime) {
    if (active !== entry || !entry.session || entry.sending || !packet?.size) return;
    if (packet.size > entry.session.maxPacketBytes) {
      await end(true, "The live frame exceeds Studio’s negotiated byte budget."); return;
    }
    entry.sending = true;
    try {
      const response = await call(route(entry) + "/" + encodeURIComponent(entry.session.sessionId) + "/frames", {
        method: "POST", packet, mime, signal: AbortSignal.any([entry.controller.signal, AbortSignal.timeout(12000)])
      });
      const result = await response.json();
      if (active !== entry) return;
      requireLiveTraffic(entry);
      if (result.accepted === true) status(`Live ${entry.source} · ${result.packetsAccepted} accepted frames · working memory only`);
      else if (result.reason === "backpressure") status("Studio is busy; waiting for the next live frame.");
      else await end(true, "Studio did not accept the live observation frame.");
    } catch (error) {
      if (active === entry) await end(true, error instanceof Error ? error.message : "Live observation stopped.");
    } finally { entry.sending = false; }
  }

  function visualPump(entry) {
    const canvas = document.createElement("canvas");
    canvas.width = entry.session.width; canvas.height = entry.session.height;
    const drawing = canvas.getContext("2d", { alpha: false });
    if (!drawing) throw new Error("Canvas frames are unavailable in this browser.");
    let encoding = false;
    const draw = () => {
      if (active !== entry || encoding || entry.sending || video.readyState < 2) return;
      encoding = true;
      try {
        drawing.drawImage(video, 0, 0, canvas.width, canvas.height);
        canvas.toBlob(blob => {
          encoding = false;
          if (!blob) { if (active === entry) void end(true, "The browser could not encode the live frame."); return; }
          void send(entry, blob, "image/png");
        }, "image/png");
      } catch { void end(true, "The browser could not read the selected source."); }
    };
    entry.timer = setInterval(draw, 1000 / entry.session.fps);
    draw();
  }

  async function audioPump(entry) {
    const audio = entry.audio;
    const windowSize = Math.min(4096, Math.floor(entry.session.maxPacketBytes / 4), Math.floor(audio.sampleRate / 3));
    if (windowSize < 128 || !audio.audioWorklet) throw new Error("Studio could not admit an audio window for this session.");
    await audio.audioWorklet.addModule("/companion/live-audio.js");
    if (active !== entry) return;
    entry.input = audio.createMediaStreamSource(entry.stream);
    entry.worklet = new AudioWorkletNode(audio, "studio-live-observation", {
      processorOptions: { windowSize }, channelCount: 1, channelCountMode: "explicit",
      numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1]
    });
    entry.worklet.addEventListener("processorerror", () => {
      if (active === entry) void end(true, "Live microphone processing stopped.");
    }, { once: true });
    entry.worklet.port.onmessage = async ({ data }) => {
      if (active !== entry) return;
      await send(entry, new Blob([data], { type: "audio/pcm-f32le" }), "audio/pcm-f32le");
      if (active === entry) entry.worklet.port.postMessage("ready");
    };
    entry.input.connect(entry.worklet);
    // The processor outputs silence; the destination keeps capture scheduling active.
    entry.worklet.connect(audio.destination);
  }

  async function start(source) {
    const brainId = selectedBrain();
    if (active || ending || !brainId || !launchAllowed() || !available(source)) return;
    const entry = { brainId, source, controller: new AbortController() };
    active = entry;
    changed(); refresh();
    status("Waiting for your device permission…");
    try {
      const microphone = source === "microphone";
      if (microphone) {
        entry.audio = new AudioContext();
        await entry.audio.resume();
      }
      const stream = source === "screen" ? await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false })
        : await navigator.mediaDevices.getUserMedia(microphone ? { audio: true, video: false } : { video: true, audio: false });
      if (active !== entry) { for (const track of stream.getTracks()) track.stop(); return; }
      entry.stream = stream;
      requireLiveTraffic(entry);
      const tracks = stream.getTracks();
      if (tracks.length !== 1 || tracks[0].kind !== (microphone ? "audio" : "video")) throw new Error("The browser did not grant the selected source.");
      tracks[0].addEventListener("ended", () => { if (active === entry) void end(true); }, { once: true });
      const body = { source, confirmed: true };
      if (microphone) body.sampleRate = entry.audio.sampleRate;
      else {
        video.srcObject = stream; video.hidden = false;
        await video.play();
        if (!video.videoWidth || !video.videoHeight) throw new Error("The selected source did not expose its frame size.");
        const scale = Math.min(1, 320 / video.videoWidth, 180 / video.videoHeight);
        body.width = Math.max(1, Math.floor(video.videoWidth * scale));
        body.height = Math.max(1, Math.floor(video.videoHeight * scale)); body.fps = 1;
      }
      if (active !== entry) return;
      const granted = await (await call(route(entry), { method: "POST", json: body,
        signal: AbortSignal.any([entry.controller.signal, AbortSignal.timeout(12000)]) })).json();
      if (active !== entry) return;
      if (granted.brainId !== brainId || granted.source !== source || granted.retention !== "working" ||
          typeof granted.sessionId !== "string" || !Number.isSafeInteger(granted.maxPacketBytes) || granted.maxPacketBytes < 1)
        throw new Error("Studio did not grant the exact selected working observation.");
      entry.session = granted;
      requireLiveTraffic(entry);
      status(`Live ${source} sent to Studio’s working memory.`);
      if (microphone) await audioPump(entry); else visualPump(entry);
    } catch (error) {
      if (active === entry) await end(true, error instanceof Error ? error.message : "Could not start live observation.");
    }
  }

  for (const source of sources) byId("start-live-" + source).onclick = () => { void start(source); };
  byId("stop-live").onclick = () => { void end(true); };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && active && active.source !== "screen") void end(true, "Live device capture stopped in the background.");
  });
  return { refresh, end, isActive: () => !!active || ending };
}
