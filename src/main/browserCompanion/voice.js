import { browserAcousticEnvironment, createAcousticBargeIn } from "./voiceBargeIn.js";

// The browser supplies speech recognition and playback. Only the final text
// goes to the trusted Studio chat route; this does not use a neural audio lane.
export function createCompanionVoice({ context, canStart, canSubmit, send, interrupt, checkPairing, changed }) {
  const byId = id => document.getElementById(id);
  const Recognition = globalThis.SpeechRecognition ?? globalThis.webkitSpeechRecognition;
  const synthesis = globalThis.speechSynthesis, Utterance = globalThis.SpeechSynthesisUtterance;
  const supported = window.isSecureContext && typeof Recognition === "function" &&
    typeof synthesis?.speak === "function" && typeof synthesis?.cancel === "function" && typeof Utterance === "function";
  const acoustic = browserAcousticEnvironment();
  const interruptSupported = supported && typeof acoustic.getUserMedia === "function" && typeof acoustic.AudioContext === "function";
  let session;
  const current = owner => {
    const scope = context();
    return session === owner && !document.hidden && scope?.brainId === owner.scope.brainId && scope?.revision === owner.scope.revision;
  };
  const show = message => { byId("voice-conversation-status").textContent = message; };
  const refresh = () => {
    byId("start-voice-conversation").disabled = !supported || !canStart();
    byId("start-voice-conversation").hidden = !!session;
    byId("end-voice-conversation").hidden = !session;
    byId("interrupt-voice-playback").hidden = session?.phase !== "speaking";
    byId("continue-voice-conversation").hidden = session?.phase !== "ready";
    byId("hands-free-voice").disabled = !!session || !interruptSupported;
    if (!supported) show("Voice conversation is unavailable in this browser. Text chat is still available.");
  };
  function setPhase(owner, phase, message) {
    owner.phase = phase;
    show(message); changed();
  }
  function closeRecognition(owner) {
    clearTimeout(owner.listenTimer);
    const recognition = owner.recognition;
    owner.recognition = undefined;
    if (!recognition) return;
    recognition.onresult = recognition.onerror = recognition.onend = null;
    try { recognition.abort(); } catch { /* The browser may have already stopped. */ }
  }
  function closeSpeech(owner, cancel) {
    owner.probe?.disarm();
    const utterance = owner.utterance;
    owner.utterance = undefined;
    if (!utterance) return;
    utterance.onstart = utterance.onend = utterance.onerror = null;
    if (cancel) synthesis.cancel();
  }
  function end(message = "Voice conversation ended.") {
    const owner = session;
    if (!owner) return;
    session = undefined;
    owner.controller.abort(); clearInterval(owner.heartbeat);
    clearTimeout(owner.handoff); clearTimeout(owner.setupTimer);
    closeRecognition(owner); closeSpeech(owner, true);
    owner.probe?.close();
    show(message); changed();
  }
  function listenAfterInterrupt(owner) {
    setPhase(owner, "handoff", "Interrupted. Opening recognition…");
    owner.handoff = setTimeout(() => listen(owner), 140);
  }
  async function speakReply(owner, input) {
    if (!current(owner)) return;
    if (!canSubmit()) { setPhase(owner, "ready", "Studio is busy. Choose Listen again when ready."); return; }
    setPhase(owner, "waiting", "Waiting for the selected brain’s reply…");
    owner.interruptionRequested = false;
    try {
      const pending = send(owner.scope.brainId, input);
      owner.probe?.arm();
      const reply = await pending;
      if (!current(owner)) return;
      owner.probe?.disarm();
      if (owner.interruptionRequested) { listenAfterInterrupt(owner); return; }
      if (!reply?.trim()) {
        setPhase(owner, "ready", "No completed reply to speak. Check chat, or choose Listen again.");
        return;
      }
      const utterance = new Utterance(reply);
      owner.utterance = utterance;
      utterance.onstart = () => {
        if (!current(owner) || owner.utterance !== utterance) return;
        if (owner.probe?.arm()) show("Speaking. Say something to interrupt, then speak when Listening appears.");
      };
      utterance.onend = () => {
        if (!current(owner) || owner.utterance !== utterance) return;
        closeSpeech(owner, false); listen(owner);
      };
      utterance.onerror = () => {
        if (current(owner) && owner.utterance === utterance) end("The browser could not speak the reply. The text stays in chat.");
      };
      setPhase(owner, "speaking", "Speaking the reply. The microphone is off.");
      synthesis.speak(utterance);
    } catch {
      if (current(owner)) {
        if (owner.interruptionRequested) listenAfterInterrupt(owner);
        else end("The voice turn could not be completed. Check the saved conversation before repeating it.");
      }
    }
  }
  function listen(owner) {
    if (!current(owner) || owner.recognition || owner.utterance) return;
    try {
      const recognition = new Recognition();
      owner.recognition = recognition;
      recognition.lang = navigator.language || "en-US";
      recognition.continuous = false;
      recognition.interimResults = false;
      recognition.maxAlternatives = 1;
      const listening = () => current(owner) && owner.recognition === recognition;
      const ready = () => {
        if (!listening()) return;
        closeRecognition(owner);
        setPhase(owner, "ready", "No speech heard. Choose Listen again.");
      };
      recognition.onresult = event => {
        if (!listening()) return;
        const words = [];
        for (let i = event.resultIndex ?? 0; i < event.results.length; i++) {
          const result = event.results[i], text = result?.[0]?.transcript;
          if (result?.isFinal && typeof text === "string" && text.trim()) words.push(text.trim());
        }
        if (!words.length) return;
        closeRecognition(owner);
        void speakReply(owner, words.join(" "));
      };
      recognition.onend = ready;
      recognition.onerror = event => {
        if (!listening()) return;
        if (event.error === "no-speech") ready();
        else end("The browser’s speech service could not listen. Check its microphone permission and try again.");
      };
      setPhase(owner, "listening", "Listening on this device…");
      owner.listenTimer = setTimeout(ready, 16_000);
      recognition.start();
    } catch {
      if (current(owner)) end("The browser could not start its speech service. Text chat is still available.");
    }
  }
  byId("start-voice-conversation").addEventListener("click", () => {
    const scope = context();
    if (!supported || session || !scope || !canStart()) return;
    const handsFree = interruptSupported && byId("hands-free-voice").checked;
    if (!window.confirm("Start a voice conversation with this brain? Your browser’s speech service may process the microphone audio online. Omni sends finalized text to Studio and speaks its replies on this device." +
        (handsFree ? " Hands-free interrupt also checks the microphone locally while the brain replies or the browser speaks; the check sends no clip or transcript." : ""))) return;
    if (!canStart() || document.hidden) return;
    const owner = session = { scope, controller: new AbortController(), heartbeatPending: false };
    owner.heartbeat = setInterval(async () => {
      if (!current(owner) || owner.heartbeatPending) return;
      owner.heartbeatPending = true;
      try {
        await checkPairing(AbortSignal.any([owner.controller.signal, AbortSignal.timeout(4000)]));
      } catch {
        if (current(owner)) end("Voice stopped because the Studio pairing could not be confirmed.");
      } finally { owner.heartbeatPending = false; }
    }, 4000);
    if (!handsFree) { listen(owner); return; }
    setPhase(owner, "opening", "Preparing the hands-free microphone…");
    const probe = owner.probe = createAcousticBargeIn(acoustic, () => {
      if (!current(owner)) return;
      if (owner.phase === "speaking") {
        closeSpeech(owner, true); listenAfterInterrupt(owner);
      } else if (owner.phase === "waiting") {
        owner.interruptionRequested = true;
        setPhase(owner, "interrupting", "Interrupting the current Studio reply…");
        void interrupt(owner.scope.brainId).then(accepted => {
          if (!accepted && current(owner) && owner.phase === "interrupting") show("Waiting for the current Studio reply to finish before listening again…");
        }).catch(() => {
          if (current(owner) && owner.phase === "interrupting") show("Could not confirm Stop. Waiting for Studio to settle the current reply…");
        });
      }
    }, () => {
      if (current(owner) && owner.phase === "speaking") show("Speaking. Hands-free interrupt is unavailable; you can interrupt playback manually.");
    });
    const finishSetup = ready => {
      if (!current(owner) || owner.phase !== "opening") return;
      clearTimeout(owner.setupTimer);
      if (!ready) { probe.close(); owner.probe = undefined; }
      listen(owner);
      if (!ready && current(owner) && owner.phase === "listening") show("Listening. Hands-free interrupt is unavailable on this audio device.");
    };
    owner.setupTimer = setTimeout(() => finishSetup(false), 15_000);
    void probe.prepare().then(finishSetup);
  });
  byId("interrupt-voice-playback").addEventListener("click", () => {
    if (session?.phase !== "speaking") return;
    closeSpeech(session, true); listen(session);
  });
  byId("continue-voice-conversation").addEventListener("click", () => { if (session?.phase === "ready") listen(session); });
  byId("end-voice-conversation").addEventListener("click", () => end());
  document.addEventListener("visibilitychange", () => { if (document.hidden) end("Voice stopped when this tab left the foreground."); });
  return { isActive: () => !!session, end, refresh };
}
