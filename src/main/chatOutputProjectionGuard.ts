import { createHash } from "node:crypto";
import { chatResultCopyForecast } from "./chatOutputCustody";

/** Process-local mutation guard only, not a portable source/commit proof.
 * Traversal is O(depth) scratch; strings are hashed in bounded UTF16 chunks
 * without JSON.stringify/full-text copies or an aggregate property list. */
function fingerprint(value: unknown, maximumFrames = Number.POSITIVE_INFINITY, headerOwners?: Readonly<Pick<ReadonlySet<object>, "has">>): string {
  const hash = createHash("sha256"), ancestors = new Set<object>();
  const text = (value: string) => {
    hash.update(`${value.length}:`);
    for (let offset = 0; offset < value.length; offset += 16384) hash.update(value.slice(offset, offset + 16384), "utf16le");
  };
  function* entries(owner: object): Generator<unknown> {
    for (const key in owner) {
      if (!Object.prototype.hasOwnProperty.call(owner, key)) continue;
      const field = Object.getOwnPropertyDescriptor(owner, key)!;
      if (!field.enumerable) continue;
      if (!("value" in field)) throw new Error("Chat projection source cannot invoke a getter.");
      if (headerOwners?.has(owner) && (key === "config" || key === "name" || key === "updatedAt")) continue;
      hash.update("key"); text(key); yield field.value;
    }
  }
  const stack: Array<{ iterator: Iterator<unknown>; owner?: object }> = [{ iterator: [value][Symbol.iterator]() }];
  while (stack.length) {
    if (stack.length > maximumFrames) throw new Error("Chat integrity scan exceeds its actual held read workspace; its source is retained.");
    const frame = stack[stack.length - 1]!, next = frame.iterator.next();
    if (next.done) { hash.update("end"); if (frame.owner) ancestors.delete(frame.owner); stack.pop(); continue; }
    const child = next.value;
    if (typeof child === "string") { hash.update("string"); text(child); continue; }
    if (child === null || child === undefined || typeof child === "boolean" || typeof child === "number" && Number.isFinite(child)) {
      hash.update(typeof child + ":" + (Object.is(child, -0) ? "-0" : String(child)) + ";"); continue;
    }
    if (typeof child !== "object" || ![Object.prototype, null, Array.prototype].includes(Object.getPrototypeOf(child)) || ancestors.has(child))
      throw new Error("Chat projection requires its actual acyclic closed data graph.");
    hash.update(Array.isArray(child) ? `array:${child.length};` : "object;"); ancestors.add(child);
    stack.push({ iterator: entries(child), owner: child });
  }
  return hash.digest("hex");
}

/** A bounded integrity scan, not metadata snapshot/copy admission. The caller
 * must prove the actual still-held read workspace before and after each scan. */
export function captureBoundedChatOutputProjection(value: unknown, workspaceBytes: number,
  requireWorkspace: () => void, headerOwners?: Readonly<Pick<ReadonlySet<object>, "has">>): { readonly signature: string; require(): void } {
  if (!Number.isSafeInteger(workspaceBytes) || workspaceBytes < 131072 + 2048)
    throw new Error("Chat integrity scan awaits its actual bounded held read workspace.");
  const frames = Math.floor((workspaceBytes - 131072) / 1024);
  requireWorkspace(); const signature = fingerprint(value, frames, headerOwners); requireWorkspace();
  return Object.freeze({ signature, require() {
    requireWorkspace();
    if (fingerprint(value, frames, headerOwners) !== signature) throw new Error("Actual chat projection source changed across its allocation callback.");
    requireWorkspace();
  } });
}

export function captureChatOutputProjection(value: unknown): { readonly forecastBytes: number; require(): void } {
  const forecastBytes = chatResultCopyForecast(value), signature = fingerprint(value);
  return Object.freeze({ forecastBytes, require() {
    if (fingerprint(value) !== signature) throw new Error("Actual chat projection source changed across its allocation callback.");
  } });
}
