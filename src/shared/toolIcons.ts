/** Local monochrome glyph names shared by the renderer and authored tools. */
export const TOOL_ICON_NAMES = [
  "activity", "agents", "archive", "arrow", "brain", "chat", "check", "chevron", "close", "clock", "code", "copy",
  "database", "download", "expand", "eye", "file", "fork", "image", "info", "library", "maximize", "memory",
  "microphone", "minimize", "more", "pause", "pencil", "play", "plus", "pulse", "search", "send", "settings",
  "sparkles", "terminal", "trace", "upload", "video", "volume", "warning", "wave"
] as const;
export type ToolIconName = typeof TOOL_ICON_NAMES[number];
export type ToolIcon = { kind: "builtin"; name: ToolIconName } | { kind: "svg"; paths: string[] };

const NAMES = new Set<string>(TOOL_ICON_NAMES);
const COMMAND = /^[MmLlHhVvCcSsQqTtAaZz]$/;
const COUNTS: Record<string, number> = { M: 2, L: 2, H: 1, V: 1, C: 6, S: 4, Q: 4, T: 2, A: 7, Z: 0 };
const MAX_VALUE = 4096;
const invalid = () => new Error("Tool icons require a known built-in name or bounded inert SVG path data in a 24×24 view box.");

function pathData(value: unknown): string {
  if (typeof value !== "string" || !value.trim() || value.length > 4096) throw invalid();
  const path = value.trim().replace(/\s+/gu, " ");
  if (!/^[MmLlHhVvCcSsQqTtAaZz0-9eE+., \-]+$/.test(path) || path.startsWith(",") || path.endsWith(",")
      || /,\s*,|[MmLlHhVvCcSsQqTtAaZz]\s*,|,\s*[MmLlHhVvCcSsQqTtAaZz]/.test(path)) throw invalid();
  const token = /([MmLlHhVvCcSsQqTtAaZz])|([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)/g;
  const tokens: Array<string | number> = [];
  let end = 0, match: RegExpExecArray | null;
  while ((match = token.exec(path)) !== null) {
    if (!/^[ ,]*$/.test(path.slice(end, match.index))) throw invalid();
    if (match[1]) tokens.push(match[1]);
    else {
      const number = Number(match[2]);
      if (!Number.isFinite(number) || Math.abs(number) > MAX_VALUE) throw invalid();
      tokens.push(number);
    }
    end = token.lastIndex;
  }
  if (!/^[ ,]*$/.test(path.slice(end)) || typeof tokens[0] !== "string" || tokens[0].toUpperCase() !== "M") throw invalid();
  let x = 0, y = 0, startX = 0, startY = 0, cursor = 0;
  const checked = (a: number, b: number): [number, number] => {
    if (![a, b].every(number => Number.isFinite(number) && Math.abs(number) <= MAX_VALUE)) throw invalid();
    return [a, b];
  };
  while (cursor < tokens.length) {
    const command = tokens[cursor++];
    if (typeof command !== "string" || !COMMAND.test(command)) throw invalid();
    const upper = command.toUpperCase(), relative = command !== upper, count = COUNTS[upper]!;
    const values: number[] = [];
    while (cursor < tokens.length && typeof tokens[cursor] === "number") values.push(tokens[cursor++] as number);
    if (count === 0) {
      if (values.length) throw invalid();
      x = startX; y = startY; continue;
    }
    if (!values.length || values.length % count !== 0) throw invalid();
    for (let offset = 0; offset < values.length; offset += count) {
      const points = values.slice(offset, offset + count);
      const point = (at: number) => checked(points[at]! + (relative ? x : 0), points[at + 1]! + (relative ? y : 0));
      if (upper === "H") [x, y] = checked(points[0]! + (relative ? x : 0), y);
      else if (upper === "V") [x, y] = checked(x, points[0]! + (relative ? y : 0));
      else if (upper === "A") {
        if (points[0]! < 0 || points[1]! < 0 || ![0, 1].includes(points[3]!) || ![0, 1].includes(points[4]!)) throw invalid();
        [x, y] = point(5);
      } else {
        for (let at = 0; at < points.length; at += 2) point(at);
        [x, y] = point(points.length - 2);
        if (upper === "M" && offset === 0) { startX = x; startY = y; }
      }
    }
  }
  return path;
}

/** Strict, portable data validation. No markup, URL, attributes or code exists. */
export function normalizeToolIcon(value: unknown): ToolIcon {
  if (!value || typeof value !== "object" || Array.isArray(value) ||
      ![Object.prototype, null].includes(Object.getPrototypeOf(value))) throw invalid();
  const row = value as Record<string, unknown>;
  if (row.kind === "builtin") {
    if (Reflect.ownKeys(row).some(key => key !== "kind" && key !== "name") || typeof row.name !== "string" || !NAMES.has(row.name)) throw invalid();
    return { kind: "builtin", name: row.name as ToolIconName };
  }
  if (row.kind !== "svg" || Reflect.ownKeys(row).some(key => key !== "kind" && key !== "paths") ||
      !Array.isArray(row.paths) || row.paths.length < 1 || row.paths.length > 16) throw invalid();
  const paths = Array.from(row.paths, pathData);
  if (paths.reduce((size, path) => size + path.length, 0) > 16 * 1024) throw invalid();
  return { kind: "svg", paths };
}

/** Discovery schema teaches authoring; Main still performs the full parser check. */
export function toolIconSchema(): Record<string, unknown> {
  return { anyOf: [
    { type: "object", additionalProperties: false, required: ["kind", "name"],
      properties: { kind: { const: "builtin" }, name: { type: "string", enum: [...TOOL_ICON_NAMES] } } },
    { type: "object", additionalProperties: false, required: ["kind", "paths"],
      properties: { kind: { const: "svg" }, paths: { type: "array", minItems: 1, maxItems: 16,
        items: { type: "string", minLength: 1, maxLength: 4096, pattern: "^[MmLlHhVvCcSsQqTtAaZz0-9eE+., -]+$" } } } }
  ], description: "Presentation-only icon: choose a built-in name or inert SVG path data in a fixed 24x24 monochrome view box. No SVG/HTML markup, URLs, attributes or code. Main checks command arity, finite bounded coordinates and 16KiB total paths." };
}
