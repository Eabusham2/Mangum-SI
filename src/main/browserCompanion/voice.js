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
  const localSetupSupported = supported && typeof Recognition.available === "function" && typeof Recognition.install === "function";
  const language = () => navigator.language || "en-US";
  const localSpeechOptions = lang => ({ langs: [lang], processLocally: true });
  let session, localSetup, preparedLanguage;
  const current = owner => {
    const scope = context();
    return session === owner && !document.hidden && scope?.brainId === owner.scope.brainId && scope?.revision === owner.scope.revision;
  };
  const setupCurrent = (owner, scope = context()) => localSetup === owner && scope?.brainId === owner.scope.brainId &&
    scope?.revision === owner.scope.revision && owner.lang === language();
  const mayShowLocalSetup = scope => localSetupSupported && !!scope && !session && !document.hidden;
  const refreshLocalSetup = () => {
    const scope = context(), visible = mayShowLocalSetup(scope), ready = preparedLanguage === language();
    if (localSetup && !setupCurrent(localSetup, scope)) localSetup = undefined;
    const button = byId("prepare-local-speech"), status = byId("local-speech-setup-status");
    button.hidden = !visible || ready;
    button.disabled = !visible || !canStart() || localSetup?.state === "installing";
    const message = ready ? "On-device speech is ready." : localSetup?.state === "installing" ? "Setting up on-device speech…"
      : localSetup?.state === "failed" ? "The browser couldn’t set up on-device speech. You can still take turns." : "";
    status.hidden = !visible || !message;
    status.textContent = visible ? message : "";
  };
  const show = message => { byId("voice-conversation-status").textContent = message; };
  const refresh = () => {
    byId("start-voice-conversation").disabled = !supported || !canStart();
    byId("start-voice-conversation").hidden = !!session;
    byId("end-voice-conversation").hidden = !session;
    byId("interrupt-voice-playback").hidden = session?.phase !== "speaking";
    byId("continue-voice-conversation").hidden = session?.phase !== "ready";
    byId("hands-free-voice").disabled = !!session || !interruptSupported;
    refreshLocalSetup();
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
    clearTimeout(owner.duplexTail);
    clearTimeout(owner.delivery?.captureTail);
    owner.duplexTail = undefined;
    if (owner.duplexListening) closeRecognition(owner);
    owner.duplexListening = owner.duplexVoiced = false;
    owner.probe?.disarm();
    const utterance = owner.utterance;
    owner.utterance = undefined;
    if (!utterance) return;
    utterance.onstart = utterance.onend = utterance.onerror = null;
    if (cancel) synthesis.cancel();
  }
  function end(message = "Voice conversation ended.", stopPendingTurn = false) {
    const owner = session;
    if (!owner) return;
    const stop = stopPendingTurn && current(owner) && owner.delivery && !owner.delivery.settled && !owner.delivery.interrupted;
    session = undefined;
    owner.controller.abort(); clearInterval(owner.heartbeat);
    clearTimeout(owner.handoff); clearTimeout(owner.setupTimer);
    closeRecognition(owner); closeSpeech(owner, true);
    owner.probe?.close();
    // Only an explicit End asks Studio to stop. Scope changes and pairing
    // failures retire the microphone locally without sending a new action.
    if (stop) void interrupt(owner.scope.brainId).catch(() => undefined);
    show(stop ? "Voice conversation ended. Check chat for the reply’s stop status." : message); changed();
  }
  function localSpeechUnavailable(owner) {
    if (!current(owner)) return;
    if (preparedLanguage === owner.lang) preparedLanguage = undefined;
    end("On-device speech is unavailable. Set it up again or use text chat.");
  }
  function listenAfterInterrupt(owner) {
    setPhase(owner, "handoff", "Interrupted. Opening recognition…");
    owner.handoff = setTimeout(() => listen(owner), 140);
  }
  function finishSpeech(owner) {
    closeSpeech(owner, false);
    listen(owner);
  }
  function finishInterruptedDelivery(owner, delivery, expired = false) {
    if (!current(owner) || owner.delivery !== delivery || !delivery.settled) return;
    if (delivery.mayContinue && !delivery.captured && owner.duplexListening && !expired) {
      show("Finishing your local transcript…");
      delivery.captureTail ??= setTimeout(() => finishInterruptedDelivery(owner, delivery, true), 2500);
      return;
    }
    closeSpeech(owner, false);
    owner.delivery = undefined;
    if (!delivery.mayContinue) {
      setPhase(owner, "ready", "Studio did not confirm the previous turn ended safely. Check chat before speaking again.");
    } else if (delivery.captured) {
      void speakReply(owner, delivery.captured);
    } else {
      listenAfterInterrupt(owner);
    }
  }
  function startDuplex(owner, delivery, afterEcho = false) {
    if (owner.localDuplex !== true || !owner.probe?.arm(true, afterEcho)) return false;
    const track = owner.probe.liveAudioTrack();
    if (track?.kind !== "audio") { owner.probe.disarm(); return false; }
    try {
      const recognition = new Recognition();
      if (!("processLocally" in recognition)) { owner.probe.disarm(); return false; }
      recognition.processLocally = true;
      recognition.lang = owner.lang;
      recognition.continuous = true;
      recognition.interimResults = false;
      owner.recognition = recognition;
      owner.duplexListening = true;
      owner.duplexVoiced = false;
      let rejectedEcho = afterEcho;
      const active = () => current(owner) && owner.delivery === delivery && owner.recognition === recognition;
      const fallback = canRetry => {
        if (!active()) return;
        if (owner.duplexTail !== undefined) { finishSpeech(owner); return; }
        const heard = owner.duplexVoiced;
        closeRecognition(owner);
        owner.duplexListening = owner.duplexVoiced = false;
        if (owner.phase !== "speaking") {
          owner.probe.disarm();
          if (delivery.interrupted) finishInterruptedDelivery(owner, delivery, true);
          else if (owner.phase === "waiting") owner.probe.arm();
        } else if (heard) { closeSpeech(owner, true); listenAfterInterrupt(owner); }
        else if (!(canRetry && rejectedEcho && !afterEcho && startDuplex(owner, delivery, true)))
          owner.probe?.arm(false, rejectedEcho);
      };
      recognition.onend = () => fallback(true);
      recognition.onerror = event => {
        if (active() && owner.localOnly && event?.error === "language-not-supported") localSpeechUnavailable(owner);
        else fallback(false);
      };
      recognition.onresult = event => {
        if (!active() || owner.probe.liveAudioTrack() !== track) return;
        const text = finalSpeech(event);
        if (!text) return;
        if (owner.phase !== "speaking") {
          if (!owner.duplexVoiced || !delivery.interrupted || delivery.captured) return;
          delivery.captured = text;
          closeSpeech(owner, false);
          finishInterruptedDelivery(owner, delivery);
          return;
        }
        const utterance = owner.utterance;
        if (!utterance) return;
        const wordSequence = value => (value.toLocaleLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []).join(" ");
        const words = wordSequence(text);
        if (!words) return;
        if (` ${wordSequence(utterance.text)} `.includes(` ${words} `)) {
          // The cue already belonged to playback. A final/onend sequence
          // cannot reuse it as a new acoustic interrupt.
          rejectedEcho = true;
          owner.duplexVoiced = false;
          if (owner.probe.arm(true, true)) show("Speaking. Waiting for fresh speech.");
          else fallback(false);
          return;
        }
        if (!owner.duplexVoiced) return;
        closeSpeech(owner, true);
        void speakReply(owner, text);
      };
      recognition.start(track);
      if (owner.phase === "speaking")
        show(afterEcho ? "Speaking. Waiting for fresh speech." : "Speaking. Recognizing your next message on this device.");
      return true;
    } catch {
      closeRecognition(owner);
      owner.duplexListening = owner.duplexVoiced = false;
      owner.probe.disarm();
      return false;
    }
  }
  function finalSpeech(event) {
    const words = [];
    for (let i = event.resultIndex ?? 0; i < event.results.length; i++) {
      const result = event.results[i], text = result?.[0]?.transcript;
      if (result?.isFinal && typeof text === "string" && text.trim()) words.push(text.trim());
    }
    return words.join(" ");
  }
  async function speakReply(owner, input) {
    if (!current(owner)) return;
    if (!canSubmit()) { setPhase(owner, "ready", "Studio is busy. Choose Listen again when ready."); return; }
    setPhase(owner, "waiting", "Waiting for the selected brain’s reply…");
    const delivery = owner.delivery = { interrupted: false, settled: false, mayContinue: false, captured: "", captureTail: undefined };
    try {
      const pending = send(owner.scope.brainId, input);
      if (!startDuplex(owner, delivery)) owner.probe?.arm();
      const outcome = await pending;
      if (!current(owner) || owner.delivery !== delivery) return;
      delivery.settled = true;
      delivery.mayContinue = outcome?.mayContinue === true;
      if (delivery.interrupted) { finishInterruptedDelivery(owner, delivery); return; }
      if (!owner.duplexListening) owner.probe?.disarm();
      const reply = outcome?.text;
      if (!reply?.trim()) {
        closeSpeech(owner, false);
        setPhase(owner, "ready", "No completed reply to speak. Check chat, or choose Listen again.");
        return;
      }
      const utterance = new Utterance(reply);
      owner.utterance = utterance;
      utterance.onstart = () => {
        if (!current(owner) || owner.utterance !== utterance) return;
        if (owner.duplexListening) show("Speaking. Recognizing your next message on this device.");
        else if (!startDuplex(owner, delivery) && owner.probe?.arm()) show("Speaking. Say something to interrupt, then speak when Listening appears.");
      };
      utterance.onend = () => {
        if (!current(owner) || owner.utterance !== utterance) return;
        if (owner.duplexListening && owner.duplexVoiced) {
          owner.duplexTail = setTimeout(() => { if (current(owner) && owner.utterance === utterance) finishSpeech(owner); }, 2500);
        } else finishSpeech(owner);
      };
      utterance.onerror = () => {
        if (current(owner) && owner.utterance === utterance) end("The browser could not speak the reply. The text stays in chat.");
      };
      setPhase(owner, "speaking", owner.duplexListening ? "Speaking the reply with local recognition." : "Speaking the reply. The microphone is off.");
      synthesis.speak(utterance);
    } catch {
      if (current(owner) && owner.delivery === delivery) {
        if (delivery.interrupted) { delivery.settled = true; finishInterruptedDelivery(owner, delivery, true); }
        else end("The voice turn could not be completed. Check the saved conversation before repeating it.");
      }
    }
  }
  function listen(owner) {
    if (!current(owner) || owner.recognition || owner.utterance) return;
    try {
      const recognition = new Recognition();
      owner.recognition = recognition;
      if (owner.localOnly) {
        // Setup authorized local speech only, including this ordinary turn or
        // a return from playback. An unavailable pack must not go online.
        if (!("processLocally" in recognition)) { localSpeechUnavailable(owner); return; }
        recognition.processLocally = true;
      }
      recognition.lang = owner.lang;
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
        const text = finalSpeech(event);
        if (!text) return;
        closeRecognition(owner);
        void speakReply(owner, text);
      };
      recognition.onend = ready;
      recognition.onerror = event => {
        if (!listening()) return;
        if (event.error === "no-speech") ready();
        else if (owner.localOnly && event.error === "language-not-supported") localSpeechUnavailable(owner);
        else end("The browser’s speech service could not listen. Check its microphone permission and try again.");
      };
      setPhase(owner, "listening", owner.localOnly ? "Listening on this device…" : "Listening…");
      owner.listenTimer = setTimeout(ready, 16_000);
      recognition.start();
    } catch {
      if (current(owner)) {
        if (owner.localOnly) localSpeechUnavailable(owner);
        else end("The browser could not start its speech service. Text chat is still available.");
      }
    }
  }
  byId("hands-free-voice").addEventListener("change", refreshLocalSetup);
  byId("prepare-local-speech").addEventListener("click", event => {
    const scope = context(), lang = language();
    if (!event.isTrusted || !mayShowLocalSetup(scope) || !canStart() || preparedLanguage === lang ||
        localSetup?.state === "installing") return;
    const owner = localSetup = { scope, lang, state: "installing" }, options = localSpeechOptions(lang);
    const finish = ready => {
      if (!setupCurrent(owner)) return;
      if (ready) { preparedLanguage = lang; localSetup = undefined; }
      else owner.state = "failed";
      refreshLocalSetup();
    };
    try {
      // Invoke directly in the click: the browser may require this gesture to
      // authorize a download. No availability await or microphone starts it.
      const installing = Recognition.install(options);
      refreshLocalSetup();
      void Promise.resolve(installing).then(installed => installed === true && setupCurrent(owner)
        ? Recognition.available(options) : undefined).then(status => finish(status === "available"), () => finish(false));
    } catch { finish(false); }
  });
  byId("start-voice-conversation").addEventListener("click", () => {
    const scope = context();
    if (!supported || session || !scope || !canStart()) return;
    const handsFree = interruptSupported && byId("hands-free-voice").checked;
    const lang = language(), localOnly = preparedLanguage === lang;
    const privacy = localOnly ? "Speech recognition runs on this device; if the language pack is unavailable, voice stops."
      : "Your browser’s speech service may process the microphone audio online.";
    if (!window.confirm("Start a voice conversation with this brain? " + privacy + " Omni sends finalized text to Studio and speaks its replies on this device." +
        (handsFree ? " Hands-free interrupt checks the microphone while the brain replies or the browser speaks. When local speech recognition and echo cancellation are available, a finished interruption can enter chat; no clip is sent to Studio." : ""))) return;
    if (!canStart() || document.hidden || language() !== lang) return;
    const owner = session = { scope, lang, localOnly, localDuplex: localOnly, controller: new AbortController(), heartbeatPending: false };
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
    if (!localOnly && typeof Recognition.available === "function") {
      void Promise.resolve().then(() => Recognition.available(localSpeechOptions(owner.lang))).then(status => {
        if (!current(owner)) return;
        owner.localDuplex = status === "available";
        if (!owner.localDuplex && preparedLanguage === owner.lang) preparedLanguage = undefined;
      }).catch(() => { if (current(owner) && preparedLanguage === owner.lang) preparedLanguage = undefined; });
    }
    setPhase(owner, "opening", "Preparing the hands-free microphone…");
    const probe = owner.probe = createAcousticBargeIn(acoustic, () => {
      if (!current(owner)) return;
      if (owner.phase === "speaking") {
        if (owner.duplexListening) {
          owner.duplexVoiced = true;
          show("Recognizing your next message on this device…");
          return;
        }
        closeSpeech(owner, true); listenAfterInterrupt(owner);
      } else if (owner.phase === "waiting") {
        const delivery = owner.delivery;
        if (!delivery || delivery.settled || delivery.interrupted) return;
        delivery.interrupted = true;
        owner.duplexVoiced = owner.duplexListening;
        setPhase(owner, "interrupting", "Interrupting the current Studio reply…");
        void interrupt(owner.scope.brainId).then(accepted => {
          if (!accepted && current(owner) && owner.delivery === delivery && !delivery.settled)
            show("Waiting for Studio to confirm the current reply has ended…");
        }).catch(() => {
          if (current(owner) && owner.delivery === delivery && !delivery.settled)
            show("Could not confirm Stop. Waiting for Studio to settle the current reply…");
        });
      }
    }, () => {
      if (owner.duplexListening) closeRecognition(owner);
      owner.duplexListening = owner.duplexVoiced = false;
      if (current(owner) && owner.phase === "interrupting" && owner.delivery)
        finishInterruptedDelivery(owner, owner.delivery, true);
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
  byId("end-voice-conversation").addEventListener("click", () => end(undefined, true));
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) end("Voice stopped when this tab left the foreground.");
    refreshLocalSetup();
  });
  return { isActive: () => !!session, end, refresh };
}
