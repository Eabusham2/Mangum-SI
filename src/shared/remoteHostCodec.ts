/** JSON transport for existing structured IPC values, including capture bytes. */
export interface RemoteHostCodecLimits {
  maximumDecodedBytes?: number; maximumDepth?: number; maximumNodes?: number; maximumTextBytes?: number;
}
const KEY = "$omniRemote";
const BAD_KEYS = new Set(["__proto__", "prototype", "constructor"]);
function transform(value: unknown, decode: boolean, options: RemoteHostCodecLimits): unknown {
  const maximumBytes = options.maximumDecodedBytes ?? 16 * 1024 * 1024;
  const maximumDepth = options.maximumDepth ?? 64, maximumNodes = options.maximumNodes ?? 200_000;
  const maximumText = options.maximumTextBytes ?? 32 * 1024 * 1024;
  let bytes = 0, nodes = 0, text = 0;
  const fail = (): never => { throw new Error("Remote structured data is invalid or exceeds its transport allowance."); };
  const countText = (item: string) => { text += new TextEncoder().encode(item).byteLength; if (text > maximumText) fail(); };
  const key = (item: unknown): string => { if (typeof item !== "string" || BAD_KEYS.has(item) || item.includes("\0")) return fail(); countText(item); return item; };
  function visit(item: unknown, depth: number): unknown {
    if (++nodes > maximumNodes || depth > maximumDepth) return fail();
    if (item === undefined) return decode ? undefined : { [KEY]: "undefined-v1" };
    if (item === null || typeof item === "boolean") return item;
    if (typeof item === "number") { if (!Number.isFinite(item)) return fail(); return item; }
    if (typeof item === "string") { countText(item); return item; }
    if (!decode && (item instanceof Uint8Array || item instanceof ArrayBuffer)) {
      const view = item instanceof Uint8Array ? item : new Uint8Array(item);
      bytes += view.byteLength; if (bytes > maximumBytes) return fail();
      return { [KEY]: "bytes-v1", base64: Buffer.from(view.buffer, view.byteOffset, view.byteLength).toString("base64") };
    }
    if (Array.isArray(item)) return item.map(part => visit(part, depth + 1));
    if (!item || typeof item !== "object" || ![Object.prototype, null].includes(Object.getPrototypeOf(item))) return fail();
    const row = item as Record<string, unknown>;
    if (decode && Object.hasOwn(row, KEY)) {
      if (row[KEY] === "bytes-v1" && Object.keys(row).length === 2 && Object.hasOwn(row, "base64") && typeof row.base64 === "string") {
        const base64 = row.base64;
        if (base64.length % 4 || !/^[A-Za-z0-9+/]*={0,2}$/.test(base64) || base64.length / 4 * 3 > maximumBytes - bytes + 2) return fail();
        const decoded = Buffer.from(base64, "base64");
        if (decoded.toString("base64") !== base64) return fail();
        bytes += decoded.byteLength; if (bytes > maximumBytes) return fail();
        return new Uint8Array(decoded);
      }
      if (row[KEY] === "undefined-v1" && Object.keys(row).length === 1) return undefined;
      if (row[KEY] !== "object-v1" || Object.keys(row).length !== 2 || !Object.hasOwn(row, "entries") || !Array.isArray(row.entries)) return fail();
      const result: Record<string, unknown> = {}, seen = new Set<string>();
      for (const entry of row.entries) {
        if (!Array.isArray(entry) || entry.length !== 2) return fail();
        const name = key(entry[0]);
        if (seen.has(name)) return fail();
        seen.add(name); result[name] = visit(entry[1], depth + 1);
      }
      return result;
    }
    const entries = Object.entries(row).map(([name, part]) => [key(name), visit(part, depth + 1)] as [string, unknown]);
    if (!decode && Object.hasOwn(row, KEY)) return { [KEY]: "object-v1", entries };
    return Object.fromEntries(entries);
  }
  return visit(value, 0);
}
export const encodeRemoteHostValue = (value: unknown, options: RemoteHostCodecLimits = {}): unknown => transform(value, false, options);
export const decodeRemoteHostValue = (value: unknown, options: RemoteHostCodecLimits = {}): unknown => transform(value, true, options);
