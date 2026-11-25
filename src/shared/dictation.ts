/** Physical, focused-window hold shortcut; not an operating-system hotkey. */
export interface DictationShortcut {
  code: string;
  ctrl: boolean;
  alt: boolean;
  shift: boolean;
  meta: boolean;
}
export interface DictationPreferences { shortcut: DictationShortcut | null }
export interface DictationKeyEvent {
  code: string;
  ctrlKey: boolean;
  altKey: boolean;
  shiftKey: boolean;
  metaKey: boolean;
}
export const DEFAULT_DICTATION_PREFERENCES: Readonly<DictationPreferences> = Object.freeze({ shortcut: null });
const KEY_CODES = [
  ...Array.from({ length: 26 }, (_, index) => `Key${String.fromCharCode(65 + index)}`),
  ...Array.from({ length: 10 }, (_, index) => `Digit${index}`),
  ...Array.from({ length: 24 }, (_, index) => `F${index + 1}`),
  "Space", "Backquote", "Minus", "Equal", "BracketLeft", "BracketRight", "Backslash", "Semicolon", "Quote", "Comma", "Period", "Slash",
  "IntlBackslash", "IntlRo", "IntlYen"
];
const codes = new Set(KEY_CODES);
function record(value: unknown, keys: readonly string[], label: string): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value) || ![Object.prototype, null].includes(Object.getPrototypeOf(value)) ||
      Reflect.ownKeys(value).some(key => typeof key !== "string" || !keys.includes(key))) throw new Error(`Invalid ${label}.`);
  return value as Record<string, unknown>;
}
export function checkedDictationShortcut(value: unknown): DictationShortcut | null {
  if (value === null) return null;
  const row = record(value, ["code", "ctrl", "alt", "shift", "meta"], "dictation shortcut");
  if (typeof row.code !== "string" || !codes.has(row.code) ||
      [row.ctrl, row.alt, row.shift, row.meta].some(value => typeof value !== "boolean") ||
      !(row.ctrl || row.alt || row.meta)) throw new Error("Dictation needs a physical key with Control, Alt or Command/Meta; ordinary typing keys cannot be used alone.");
  if ((row.ctrl || row.meta) && ["KeyQ", "KeyW", "KeyR", "F4"].includes(row.code) ||
      row.alt && row.code === "F4" || row.meta && row.code === "Space")
    throw new Error("Choose a dictation shortcut other than a system quit, close, reload or launcher shortcut.");
  return { code: row.code, ctrl: row.ctrl as boolean, alt: row.alt as boolean, shift: row.shift as boolean, meta: row.meta as boolean };
}
export function checkedDictationPreferences(value: unknown): DictationPreferences {
  const row = record(value, ["shortcut"], "dictation preferences");
  if (!Object.hasOwn(row, "shortcut")) throw new Error("Choose a dictation shortcut or explicitly leave it unassigned.");
  return { shortcut: checkedDictationShortcut(row.shortcut) };
}
export function matchesDictationShortcut(event: DictationKeyEvent, shortcut: DictationShortcut | null): boolean {
  return Boolean(shortcut && event.code === shortcut.code && event.ctrlKey === shortcut.ctrl && event.altKey === shortcut.alt &&
    event.shiftKey === shortcut.shift && event.metaKey === shortcut.meta);
}
export function formatDictationShortcut(shortcut: DictationShortcut | null, platform = ""): string {
  if (!shortcut) return "Not assigned";
  const mac = /mac|darwin|ios/i.test(platform), labels: string[] = [];
  if (shortcut.ctrl) labels.push(mac ? "⌃" : "Ctrl");
  if (shortcut.alt) labels.push(mac ? "⌥" : "Alt");
  if (shortcut.shift) labels.push(mac ? "⇧" : "Shift");
  if (shortcut.meta) labels.push(mac ? "⌘" : "Meta");
  const names: Record<string, string> = { Backquote: "`", Minus: "-", Equal: "=", BracketLeft: "[", BracketRight: "]", Backslash: "\\",
    Semicolon: ";", Quote: "'", Comma: ",", Period: ".", Slash: "/" };
  labels.push(names[shortcut.code] ?? shortcut.code.replace(/^(Key|Digit)/, ""));
  return labels.join(mac ? "" : " + ");
}
/** Discovery schema; checkedDictationShortcut also rejects reserved OS chords. */
export function dictationPreferencesSchema(): Record<string, unknown> {
  return { type: "object", additionalProperties: false, required: ["shortcut"], properties: {
    shortcut: { anyOf: [{ type: "null" }, { type: "object", additionalProperties: false,
      required: ["code", "ctrl", "alt", "shift", "meta"], properties: {
        code: { enum: [...KEY_CODES] }, ctrl: { type: "boolean" }, alt: { type: "boolean" }, shift: { type: "boolean" }, meta: { type: "boolean" }
      }, anyOf: [{ properties: { ctrl: { const: true } } }, { properties: { alt: { const: true } } }, { properties: { meta: { const: true } } }] }] }
  } };
}
