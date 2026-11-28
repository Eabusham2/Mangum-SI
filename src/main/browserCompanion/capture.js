const supportedTypes = {
  microphone: ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg;codecs=opus"],
  camera: ["video/webm", "video/mp4"],
  screen: ["video/webm", "video/mp4"]
};
const types = new Map([
  ["audio/webm", "weba"], ["audio/mp4", "m4a"], ["audio/ogg", "ogg"],
  ["video/webm", "webm"], ["video/mp4", "mp4"]
]);
// A bounded local review clip, never an automatic upload or neural token cap.
const maxCaptureBytes = 32 * 1024 * 1024, maxCaptureMs = 60_000;

export function canCapture(kind) {
  const devices = navigator.mediaDevices;
  const method = kind === "screen" ? "getDisplayMedia" : "getUserMedia";
  return Boolean(supportedTypes[kind] && window.isSecureContext && typeof globalThis.MediaRecorder === "function" &&
    typeof devices?.[method] === "function" && supportedTypes[kind].some(type => MediaRecorder.isTypeSupported(type)));
}

export async function recordCapture(kind, signal) {
  if (!canCapture(kind)) throw new Error("This browser does not offer that capture on this Studio address.");
  signal.throwIfAborted();
  const media = kind === "screen" ? await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false })
    : await navigator.mediaDevices.getUserMedia(kind === "microphone" ? { audio: true, video: false } : { video: true, audio: false });
  const tracks = media.getTracks();
  const release = () => { for (const track of tracks) track.stop(); };
  let recorder;
  try {
    signal.throwIfAborted();
    const primary = kind === "microphone" ? media.getAudioTracks() : media.getVideoTracks();
    if (primary.length !== 1 || tracks.length !== 1) throw new Error("The browser did not return the selected capture device.");
    recorder = new MediaRecorder(media, { mimeType: supportedTypes[kind].find(type => MediaRecorder.isTypeSupported(type)) });
  } catch (error) { release(); throw error; }

  let resolve, settled = false, bytes = 0, stopTimer, durationTimer;
  const chunks = [];
  const finished = new Promise(done => { resolve = done; });
  const close = (result) => {
    if (settled) return;
    settled = true;
    clearTimeout(durationTimer); clearTimeout(stopTimer);
    signal.removeEventListener("abort", cancel);
    release();
    chunks.length = 0;
    resolve(result);
  };
  const cancel = () => {
    close({ cancelled: true });
    try { if (recorder.state !== "inactive") recorder.stop(); } catch { /* The capture tracks are already closed. */ }
  };
  const stop = () => {
    if (settled || recorder.state === "inactive") return;
    try {
      recorder.stop();
      stopTimer = setTimeout(() => close({ error: "The browser did not finish recording the clip." }), 3000);
    } catch (error) { close({ error: error.message || "The browser could not stop the capture." }); }
  };
  recorder.addEventListener("dataavailable", ({ data }) => {
    if (!data.size || settled) return;
    if (bytes + data.size > maxCaptureBytes) {
      close({ error: "The capture exceeded its local preview size. Record a shorter clip." });
      try { if (recorder.state !== "inactive") recorder.stop(); } catch { /* The capture tracks are already closed. */ }
      return;
    }
    bytes += data.size; chunks.push(data);
  });
  recorder.addEventListener("error", () => close({ error: "Capture failed. Nothing was attached." }));
  recorder.addEventListener("stop", () => {
    if (settled) return;
    const mime = recorder.mimeType.split(";")[0].toLowerCase(), ext = types.get(mime);
    if (!ext || !bytes) { close({ error: "The browser did not record a usable clip." }); return; }
    close({ file: new File(chunks, kind + "." + ext, { type: mime }) });
  });
  tracks[0].addEventListener("ended", stop, { once: true });
  signal.addEventListener("abort", cancel, { once: true });
  try {
    recorder.start(300);
    durationTimer = setTimeout(stop, maxCaptureMs);
  } catch (error) { close({ error: error.message || "The browser could not start recording." }); }
  return { finished, stop };
}
