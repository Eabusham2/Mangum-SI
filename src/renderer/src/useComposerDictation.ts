import { useEffect, useRef, useState } from "react";
import type { DictationShortcut } from "../../shared/dictation";
import { matchesDictationShortcut } from "../../shared/dictation";
import type { LiveVoiceRecognitionAdapter } from "../../shared/liveVoice";
import { createBrowserRecognitionAdapter } from "./browserLiveVoice";
import { DictationController, type DictationState } from "./dictationController";

export function appendDictation(draft: string, transcript: string): string {
  return transcript ? `${draft}${draft && !/\s$/.test(draft) ? " " : ""}${transcript}` : draft;
}

function otherEditor(target: EventTarget | null): boolean {
  return target instanceof Element && Boolean(target.closest(
    '[role="dialog"], [data-dictation-shortcut-capture], input, select, [contenteditable="true"], textarea:not([data-chat-dictation-input])'
  ));
}

/** Owns only a transcript draft. No audio/chat/voice-call adapter is invoked. */
export function useComposerDictation(options: {
  owner: string;
  enabled: boolean;
  focused?: boolean;
  shortcut: DictationShortcut | null;
  input: string;
  onInput(text: string): void;
  onSend(text: string): void;
  onError(message: string): void;
  recognition?: LiveVoiceRecognitionAdapter;
}) {
  const latest = useRef(options); latest.current = options;
  const [state, setState] = useState<DictationState>();
  const controller = useRef<DictationController | undefined>(undefined);
  const draft = useRef<{ owner: string; base: string; expected: string } | undefined>(undefined);
  const held = useRef<string | undefined>(undefined);
  const pendingSend = useRef<{ owner: string; text: string } | undefined>(undefined);
  const beginRef = useRef<(mode: "draft" | "send") => boolean>(() => false);

  useEffect(() => {
    const owner = options.owner;
    const owns = () => latest.current.owner === owner && latest.current.enabled;
    const apply = (transcript: string): string | undefined => {
      const session = draft.current;
      if (!owns() || !session || session.owner !== owner || latest.current.input !== session.expected) return;
      const text = appendDictation(session.base, transcript);
      session.expected = text;
      // Keep callbacks arriving before React's next render on the same draft.
      latest.current = { ...latest.current, input: text };
      latest.current.onInput(text);
      return text;
    };
    const instance = new DictationController({
      recognition: options.recognition ?? createBrowserRecognitionAdapter(),
      onUpdate: next => {
        if (latest.current.owner !== owner) return;
        setState(next);
        if (next.phase !== "idle") apply(next.transcript);
        if (next.error) latest.current.onError(next.error);
      },
      onComplete: (transcript, mode) => {
        const text = apply(transcript);
        draft.current = undefined;
        if (text !== undefined && transcript.trim() && mode === "send" && latest.current.focused !== false) {
          if (held.current) { pendingSend.current = { owner, text }; setState(instance.snapshot()); }
          else latest.current.onSend(text);
        }
      }
    });
    controller.current = instance;
    setState(instance.snapshot());
    beginRef.current = mode => {
      if (!owns() || instance.snapshot().phase !== "idle") return false;
      pendingSend.current = undefined;
      draft.current = { owner, base: latest.current.input, expected: latest.current.input };
      instance.start(mode);
      return instance.snapshot().phase !== "idle";
    };
    return () => {
      beginRef.current = () => false; held.current = undefined;
      draft.current = undefined; pendingSend.current = undefined; instance.dispose();
      if (controller.current === instance) controller.current = undefined;
    };
  }, [options.owner, options.recognition]);

  useEffect(() => {
    if (!options.enabled || options.focused === false) {
      held.current = undefined; draft.current = undefined; pendingSend.current = undefined; controller.current?.cancel();
      setState(controller.current?.snapshot());
    }
  }, [options.enabled, options.focused]);
  const shortcutIdentity = JSON.stringify(options.shortcut);
  useEffect(() => {
    held.current = undefined; draft.current = undefined; pendingSend.current = undefined; controller.current?.cancel();
    setState(controller.current?.snapshot());
  }, [shortcutIdentity]);

  useEffect(() => {
    if (!options.enabled) return;
    const cancel = () => {
      if (!held.current && !pendingSend.current && !draft.current && controller.current?.snapshot().phase === "idle") return;
      held.current = undefined; draft.current = undefined; pendingSend.current = undefined; controller.current?.cancel();
      setState(controller.current?.snapshot());
    };
    const down = (event: globalThis.KeyboardEvent) => {
      if (held.current === event.code) { event.preventDefault(); event.stopPropagation(); return; }
      if (event.key === "Escape" && (held.current || pendingSend.current || controller.current && controller.current.snapshot().phase !== "idle")) { cancel(); return; }
      if (!latest.current.enabled || latest.current.focused === false || event.defaultPrevented || event.isComposing || event.repeat ||
          held.current || otherEditor(event.target) || !matchesDictationShortcut(event, latest.current.shortcut)) return;
      if (controller.current?.snapshot().phase !== "idle") return;
      event.preventDefault(); event.stopPropagation();
      held.current = event.code;
      beginRef.current("send");
    };
    const up = (event: globalThis.KeyboardEvent) => {
      if (event.code !== held.current) return;
      event.preventDefault(); event.stopPropagation(); held.current = undefined;
      const pending = pendingSend.current; pendingSend.current = undefined;
      if (pending) setState(controller.current?.snapshot());
      if (pending && latest.current.enabled && latest.current.focused !== false && latest.current.owner === pending.owner && latest.current.input === pending.text) {
        latest.current.onSend(pending.text);
        return;
      }
      controller.current?.stop();
    };
    const visibility = () => { if (document.visibilityState === "hidden") cancel(); };
    const focus = (event: FocusEvent) => { if (otherEditor(event.target)) cancel(); };
    // Capture before Enter/steering shortcuts; only the configured chord is consumed.
    window.addEventListener("keydown", down, true); window.addEventListener("keyup", up, true);
    window.addEventListener("blur", cancel); document.addEventListener("visibilitychange", visibility);
    document.addEventListener("focusin", focus);
    return () => {
      window.removeEventListener("keydown", down, true); window.removeEventListener("keyup", up, true);
      window.removeEventListener("blur", cancel); document.removeEventListener("visibilitychange", visibility);
      document.removeEventListener("focusin", focus);
    };
  }, [options.enabled]);

  return {
    state, waitingForRelease: Boolean(pendingSend.current), active: Boolean(state && state.phase !== "idle" || pendingSend.current),
    start: () => beginRef.current("draft"),
    stop: () => {
      if (pendingSend.current) {
        held.current = undefined; pendingSend.current = undefined; controller.current?.cancel();
        setState(controller.current?.snapshot());
      }
      else controller.current?.stop();
    },
    cancel: () => {
      held.current = undefined; draft.current = undefined; pendingSend.current = undefined; controller.current?.cancel();
      setState(controller.current?.snapshot());
    }
  };
}
