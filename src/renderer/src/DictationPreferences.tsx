import { createContext, useContext, useState, type KeyboardEvent } from "react";
import { checkedDictationShortcut, DEFAULT_DICTATION_PREFERENCES, formatDictationShortcut,
  type DictationPreferences } from "../../shared/dictation";

export const DictationPreferencesContext = createContext({
  preferences: DEFAULT_DICTATION_PREFERENCES,
  onChange: (_next: DictationPreferences): void => undefined
});

/** The shortcut is captured only here; it is never registered as an OS hotkey. */
export function DictationShortcutSetting() {
  const { preferences, onChange } = useContext(DictationPreferencesContext);
  const [capturing, setCapturing] = useState(false);
  const [error, setError] = useState("");
  const capture = (event: KeyboardEvent<HTMLButtonElement>): void => {
    if (!capturing) return;
    event.preventDefault(); event.stopPropagation();
    if (event.key === "Escape") { setCapturing(false); setError(""); return; }
    if (["Control", "Alt", "Shift", "Meta"].includes(event.key)) return;
    try {
      const shortcut = checkedDictationShortcut({ code: event.code, ctrl: event.ctrlKey,
        alt: event.altKey, shift: event.shiftKey, meta: event.metaKey });
      onChange({ shortcut }); setCapturing(false); setError("");
    } catch {
      setError("Use Ctrl, Option/Alt or Command with a key. Choose an unused shortcut.");
    }
  };
  return <fieldset className="appearance-fieldset dictation-shortcut-setting">
    <legend>Speak to AI</legend>
    <div className="dictation-shortcut-setting__controls">
      <button type="button" aria-label="Set hold-to-talk shortcut" aria-pressed={capturing}
        data-dictation-shortcut-capture="true" onKeyDown={capture}
        onBlur={() => { setCapturing(false); setError(""); }}
        onClick={() => { setCapturing(true); setError(""); }}>
        {capturing ? "Press shortcut…" : formatDictationShortcut(preferences.shortcut, navigator.platform)}
      </button>
      {preferences.shortcut ? <button type="button" onClick={() => {
        onChange({ shortcut: null }); setCapturing(false); setError("");
      }}>Clear</button> : null}
    </div>
    <small>Hold in Omni chat, speak, then release to send text.</small>
    {error ? <small role="alert">{error}</small> : null}
  </fieldset>;
}
