import { createContext, useEffect, useState } from "react";
import { DEFAULT_BUSY_COMPOSER_ACTION, type BusyComposerAction } from "../../shared/appSettings";
import { composerBusyAction } from "./chatTurnPresentation";
import { Icon } from "./icons";

export const BusyComposerActionContext = createContext<BusyComposerAction>(DEFAULT_BUSY_COMPOSER_ACTION);

export function ComposerSubmitControl({
  active, stopping, hasText, paused = false, transition, busyAction = DEFAULT_BUSY_COMPOSER_ACTION,
  canSend, canSteer, onSend, onSteer, onPause, onResume, voiceMode = false, onVoiceMode
}: {
  active: boolean;
  stopping: boolean;
  hasText: boolean;
  paused?: boolean;
  transition?: "pausing" | "resuming";
  busyAction?: BusyComposerAction;
  canSend: boolean;
  canSteer: boolean;
  onSend: () => void;
  onSteer: () => void;
  onPause?: () => void;
  onResume?: () => void;
  /** Caller proves idle empty text AND no attachments; never infer it from canSend. */
  voiceMode?: boolean;
  onVoiceMode?: () => void;
}) {
  const [modifier, setModifier] = useState(false);
  useEffect(() => {
    const update = (event: Pick<KeyboardEvent, "ctrlKey" | "metaKey">) => setModifier(event.ctrlKey || event.metaKey);
    const clear = () => setModifier(false);
    window.addEventListener("keydown", update);
    window.addEventListener("keyup", update);
    window.addEventListener("pointermove", update, { passive: true });
    window.addEventListener("pointerdown", update, { passive: true });
    window.addEventListener("click", update, { passive: true });
    window.addEventListener("blur", clear);
    return () => {
      window.removeEventListener("keydown", update);
      window.removeEventListener("keyup", update);
      window.removeEventListener("pointermove", update);
      window.removeEventListener("pointerdown", update);
      window.removeEventListener("click", update);
      window.removeEventListener("blur", clear);
    };
  }, []);
  const steering = active && composerBusyAction(busyAction, modifier, canSteer) === "steer";
  const voice = !active && !hasText && voiceMode && Boolean(onVoiceMode);
  const pause = active && !hasText && Boolean(onPause);
  const resume = !active && !hasText && paused;
  const submit = (!active || hasText) && (!resume || voice);
  const modifierHint = canSteer ? ` · hold Ctrl or ⌘ to ${steering ? "queue" : "steer"}` : "";
  const label = active ? steering ? "Steer" : "Queue" : voice ? "Voice" : "Send";
  return (
    <div className="composer__turn-choices" role="group" aria-label="Message controls">
      {pause || resume ? (
        <button className="composer__pause-choice" type="button" onClick={pause ? onPause : onResume}
          disabled={stopping || Boolean(transition) || !(pause ? onPause : onResume)}
          aria-label={pause ? "Pause current reply" : "Resume paused reply"}
          title={pause ? "Pause the reply at its next safe checkpoint" : "Continue the saved reply"}>
          <Icon name={transition ? "pulse" : pause ? "pause-square" : "play"} size={17} />
        </button>
      ) : null}
      {submit ? <button className="send-button composer__submit" type="button"
        aria-label={steering ? "Steer current turn" : active ? "Queue message" : voice ? "Start voice chat" : "Send message"}
        title={active ? `${steering ? "Guide the current reply" : "Queue message"}${modifierHint}` : voice ? "Start voice chat" : "Send message"}
        disabled={(!voice && !canSend) || stopping || Boolean(transition)}
        onClick={(event) => voice ? onVoiceMode?.() : active && composerBusyAction(busyAction, event.ctrlKey || event.metaKey, canSteer) === "steer" ? onSteer() : onSend()}>
        <Icon name={steering ? "steer" : active ? "chat" : voice ? "wave" : "send"} size={17} />
        <span>{label}</span>
      </button> : null}
    </div>
  );
}
