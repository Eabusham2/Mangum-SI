const samplePeriodMs = 32;
const startupQuietMs = 192;
const sustainedWindows = 5;
const rearmQuietWindows = 3;

export function browserAcousticEnvironment() {
  return { AudioContext: globalThis.AudioContext ?? globalThis.webkitAudioContext,
    getUserMedia: navigator.mediaDevices?.getUserMedia?.bind(navigator.mediaDevices),
    now: () => performance.now(),
    startTimer: run => { const timer = setInterval(run, samplePeriodMs); return () => clearInterval(timer); } };
}

const echoVerified = track => {
  try {
    const echo = track.getSettings().echoCancellation;
    return track.readyState === "live" && (echo === true || echo === "all");
  } catch { return false; }
};

// Samples stay local; a qualified on-device recognizer may also read the
// already echo-cancelled track during opt-in playback interruption.
export function createAcousticBargeIn({ AudioContext, getUserMedia, now, startTimer }, onInterrupt, onUnavailable = () => {}) {
  let audio, source, analyser, silent, track, stopTimer, closed = false, starting = false;

  function disarm() {
    stopTimer?.(); stopTimer = undefined;
    if (track) track.enabled = false;
  }

  function close() {
    if (closed) return;
    closed = true; disarm();
    track?.stop(); track = undefined;
    for (const node of [source, analyser, silent]) node?.disconnect();
    if (audio) void audio.close().catch(() => undefined);
    source = analyser = silent = audio = undefined;
  }

  async function prepare() {
    if (starting || closed || typeof AudioContext !== "function" || typeof getUserMedia !== "function") return false;
    starting = true;
    try {
      const context = audio = new AudioContext();
      // Request while the user gesture is live, but don't wait for one API
      // before asking the other. A stopped session releases a late grant.
      const resuming = context.state === "suspended" ? context.resume().catch(() => undefined) : Promise.resolve();
      const stream = await getUserMedia({ audio: { echoCancellation: { exact: true }, noiseSuppression: true, autoGainControl: false }, video: false });
      const tracks = stream.getTracks(), selected = stream.getAudioTracks()[0];
      if (closed || tracks.length !== 1 || !selected || !echoVerified(selected)) {
        tracks.forEach(candidate => candidate.stop()); close(); return false;
      }
      track = selected; track.enabled = false;
      await resuming;
      if (closed || context.state !== "running") { close(); return false; }
      source = context.createMediaStreamSource(stream);
      analyser = context.createAnalyser(); analyser.fftSize = 1024;
      silent = context.createGain(); silent.gain.value = 0;
      source.connect(analyser); analyser.connect(silent); silent.connect(context.destination);
      return true;
    } catch { close(); return false; }
  }

  function arm(keepTrackForRecognition = false, waitForQuiet = false) {
    if (closed || !analyser || !track || !echoVerified(track)) return false;
    disarm(); track.enabled = true;
    const start = now(), samples = new Float32Array(analyser.fftSize);
    let floor = 0.01, loud = 0, firstLoud = 0, capturedSpeech = false, quiet = 0;
    stopTimer = startTimer(() => {
      if (!track || !echoVerified(track) || audio?.state !== "running") {
        disarm(); onUnavailable(); return;
      }
      if (capturedSpeech) return; // Keep checking the live route until recognition is retired.
      try { analyser.getFloatTimeDomainData(samples); }
      catch { disarm(); onUnavailable(); return; }
      let sum = 0, squares = 0;
      for (const value of samples) { sum += value; squares += value * value; }
      const mean = sum / samples.length, rms = Math.sqrt(Math.max(0, squares / samples.length - mean * mean));
      const time = now();
      if (!Number.isFinite(rms) || time - start < startupQuietMs) { loud = 0; return; }
      if (rms < Math.max(0.055, floor * 4)) {
        floor = 0.9 * floor + 0.1 * rms;
        loud = 0;
        if (waitForQuiet && ++quiet >= rearmQuietWindows) waitForQuiet = false;
        return;
      }
      if (waitForQuiet) { quiet = 0; return; }
      if (loud++ === 0) firstLoud = time;
      if (loud >= sustainedWindows && time - firstLoud >= 115) {
        if (keepTrackForRecognition) capturedSpeech = true;
        else disarm();
        onInterrupt();
      }
    });
    return true;
  }

  return { prepare, arm, disarm, close,
    liveAudioTrack: () => !closed && track?.enabled && echoVerified(track) && audio?.state === "running" ? track : undefined };
}
