import { createHash } from "node:crypto";
import { constants } from "node:fs";
import { lstat, mkdir, open, realpath, unlink } from "node:fs/promises";
import { basename, join } from "node:path";
import type { ToolInvocation, ToolPermissionLevel } from "../shared/types";

export interface NativeToolEffectOwner { brainId: string; chatTurnId: string; nativeActionId: string }
export interface NativeToolIntentBinding extends NativeToolEffectOwner {
  format: "omni-main-native-tool-intent";
  version: 1;
  actionEventId: string;
  invocationSha256: string;
}
export interface NativeToolIntentClaim {
  format: "omni-main-native-tool-intent-claim";
  version: 1;
  executionId: string;
  intentSha256: string;
}
export interface UnresolvedNativeToolIntent {
  readonly binding: NativeToolIntentBinding;
  readonly executionId: string;
  readonly intentSha256: string;
  readonly startedAt: string;
}
const safeId = (value: unknown): value is string => typeof value === "string" && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value);
const sha = (text: string): string => createHash("sha256").update(text, "utf8").digest("hex");
const originalIntentReceipts = new WeakMap<ToolInvocation, Map<string, Readonly<{ path: string; sha256: string }>>>();
const unresolvedIntentReads = new WeakSet<UnresolvedNativeToolIntent>();

export function requireReadUnresolvedNativeToolIntent(intent: UnresolvedNativeToolIntent): void {
  if (!unresolvedIntentReads.has(intent)) throw new Error("Native recovery needs the actual previously authorized Main intent.");
}

/** Original immutable bytes only, not effect permission. A JSON-equivalent
 * invocation/id/path cannot recreate the actual writer's weak identity. */
export function originalAuthorizedToolIntentReceipt(invocation: ToolInvocation, executionId: string,
  path: string): Readonly<{ path: string; sha256: string }> {
  const receipt = originalIntentReceipts.get(invocation)?.get(executionId);
  if (!receipt || receipt.path !== path) throw new Error("Tool intent has no original privately retained persisted-byte receipt.");
  return receipt;
}

/** Stable operational identity only; neither a permission nor a learned ID. */
export function nativeToolExecutionIdentity(owner: NativeToolEffectOwner): string {
  if (!safeId(owner.brainId) || !safeId(owner.chatTurnId) || !/^[a-f0-9]{32}$/.test(owner.nativeActionId)) throw new Error("Native effect owner is invalid.");
  const value = sha(JSON.stringify(["omni-main-native-effect-1", owner.brainId, owner.chatTurnId, owner.nativeActionId])).slice(0, 32);
  return `${value.slice(0, 8)}-${value.slice(8, 12)}-8${value.slice(13, 16)}-${(8 + (parseInt(value[16]!, 16) % 4)).toString(16)}${value.slice(17, 20)}-${value.slice(20)}`;
}

export function nativeToolInvocationSha256(invocation: ToolInvocation): string {
  const canonical = (value: unknown): string => Array.isArray(value) ? `[${value.map(canonical).join(",")}]`
    : value && typeof value === "object" ? `{${Object.keys(value).filter(key => (value as Record<string, unknown>)[key] !== undefined)
      .sort().map(key => `${JSON.stringify(key)}:${canonical((value as Record<string, unknown>)[key])}`).join(",")}}` : JSON.stringify(value);
  return sha(canonical({ brainId: invocation.brainId, toolId: invocation.toolId, action: invocation.action, arguments: invocation.arguments }));
}

export function checkedNativeToolIntentBinding(value: unknown): NativeToolIntentBinding {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Native tool intent binding is invalid.");
  const row = value as Record<string, unknown>;
  if (Object.keys(row).sort().join(",") !== "actionEventId,brainId,chatTurnId,format,invocationSha256,nativeActionId,version" ||
      row.format !== "omni-main-native-tool-intent" || row.version !== 1 || !safeId(row.brainId) || !safeId(row.chatTurnId) ||
      !safeId(row.actionEventId) || typeof row.nativeActionId !== "string" || !/^[a-f0-9]{32}$/.test(row.nativeActionId) ||
      typeof row.invocationSha256 !== "string" || !/^[a-f0-9]{64}$/.test(row.invocationSha256)) throw new Error("Native tool intent binding is invalid.");
  return Object.freeze({ ...row }) as unknown as NativeToolIntentBinding;
}

export function checkedNativeToolIntentClaim(value: unknown): NativeToolIntentClaim {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Native tool intent claim is invalid.");
  const row = value as Record<string, unknown>;
  if (Object.keys(row).sort().join(",") !== "executionId,format,intentSha256,version" ||
      row.format !== "omni-main-native-tool-intent-claim" || row.version !== 1 ||
      typeof row.executionId !== "string" || !/^[a-f0-9-]{36}$/i.test(row.executionId) ||
      typeof row.intentSha256 !== "string" || !/^[a-f0-9]{64}$/.test(row.intentSha256)) throw new Error("Native tool intent claim is invalid.");
  return Object.freeze({ ...row }) as unknown as NativeToolIntentClaim;
}

async function readOwnedIntent(path: string, admit: (bytes: number) => Promise<void>): Promise<Buffer | undefined> {
  let file;
  try { file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW); }
  catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined; throw error; }
  try {
    const before = await file.stat({ bigint: true });
    if (!before.isFile() || before.size < 1n || before.size > 1048576n) throw new Error("Native intent receipt is not bounded regular metadata.");
    const same = (value: typeof before): boolean => value.isFile() && !value.isSymbolicLink() &&
      value.dev === before.dev && value.ino === before.ino && value.size === before.size &&
      value.mtimeNs === before.mtimeNs && value.ctimeNs === before.ctimeNs;
    if (!same(await lstat(path, { bigint: true }))) throw new Error("Native intent changed before its metadata admission.");
    await admit(Number(before.size) * 12 + 4096);
    if (!same(await file.stat({ bigint: true })) || !same(await lstat(path, { bigint: true })))
      throw new Error("Native intent changed during metadata admission.");
    // The callback may grow the file. Never let readFile allocate a new,
    // unadmitted extent; one bounded sentinel detects growth while reading.
    const bounded = Buffer.alloc(Number(before.size) + 1); let offset = 0;
    while (offset < bounded.length) {
      const result = await file.read(bounded, offset, bounded.length - offset, offset);
      if (!result.bytesRead) break;
      offset += result.bytesRead;
    }
    const after = await file.stat({ bigint: true });
    if (offset !== Number(before.size) || !same(after) || !same(await lstat(path, { bigint: true }))) {
      throw new Error("Native intent changed during recovery.");
    }
    return bounded.subarray(0, offset);
  } finally { await file.close(); }
}

/** Read the real original intent, not effect permission or proof of execution. */
export async function readUnresolvedNativeToolIntent(brainDirectory: string, invocation: ToolInvocation,
  owner: NativeToolEffectOwner, admit: (bytes: number) => Promise<void>): Promise<UnresolvedNativeToolIntent | undefined> {
  if (owner.brainId !== invocation.brainId) throw new Error("Native intent lookup belongs to another brain.");
  const id = nativeToolExecutionIdentity(owner), root = await realpath(brainDirectory);
  if (basename(root) !== owner.brainId || (await lstat(brainDirectory)).isSymbolicLink()) throw new Error("Native intent brain owner is unsafe.");
  let directory = root;
  for (const name of ["engine", "operational-tool-intents"]) {
    directory = join(directory, name);
    const info = await lstat(directory).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; });
    if (!info) return;
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Native intent directory is unsafe.");
  }
  const raw = await readOwnedIntent(join(directory, `${id}.json`), admit);
  if (raw === undefined) return;
  const receipt = JSON.parse(raw.toString("utf8")) as Record<string, unknown>, binding = checkedNativeToolIntentBinding(receipt.nativeEffect);
  const claim = checkedNativeToolIntentClaim(receipt.nativeClaim);
  if (receipt.format !== "omni-authorized-tool-intent" || receipt.formatVersion !== 1 || receipt.id !== id ||
      receipt.brainId !== owner.brainId || receipt.state !== "authorized-before-side-effects" ||
      binding.brainId !== owner.brainId || binding.chatTurnId !== owner.chatTurnId || binding.nativeActionId !== owner.nativeActionId) {
    throw new Error("Native intent lost its exact original owner; the effect will not be repeated.");
  }
  if (claim.executionId === id) throw new Error("Native intent claim cannot masquerade as its execution.");
  const original = await readOwnedIntent(join(directory, `${claim.executionId}.json`), admit);
  if (original === undefined || sha(original.toString("utf8")) !== claim.intentSha256) throw new Error("Native intent claim lost its exact original authorized intent; the effect will not be repeated.");
  const actual = JSON.parse(original.toString("utf8")) as Record<string, unknown>;
  const actualBinding = checkedNativeToolIntentBinding(actual.nativeEffect);
  if (actual.id !== claim.executionId || actual.nativeClaim !== undefined || actual.brainId !== owner.brainId ||
      actual.format !== receipt.format || actual.formatVersion !== receipt.formatVersion || actual.state !== receipt.state ||
      actual.toolId !== invocation.toolId || actual.action !== invocation.action || typeof actual.startedAt !== "string" ||
      Object.entries(binding).some(([key, value]) => (actualBinding as unknown as Record<string, unknown>)[key] !== value)) {
    throw new Error("Native intent claim differs from its actual execution; the effect will not be repeated.");
  }
  if (binding.invocationSha256 !== nativeToolInvocationSha256(invocation)) throw new Error("An unresolved native effect changed its operands; it will not be repeated.");
  const intent = Object.freeze({ binding, executionId: claim.executionId, intentSha256: claim.intentSha256, startedAt: actual.startedAt });
  unresolvedIntentReads.add(intent);
  return intent;
}

export function unresolvedNativeToolIntentError(): Error {
  return new Error("This native effect has a durable authorized intent but no confirmed terminal outcome. Its execution is uncertain and will not be dispatched again.");
}

/** No terminal outcome is not proof that a previously authorized effect never ran. */
export async function requireNoUnresolvedNativeToolIntent(brainDirectory: string, invocation: ToolInvocation,
  owner: NativeToolEffectOwner, admit: (bytes: number) => Promise<void>): Promise<void> {
  if (await readUnresolvedNativeToolIntent(brainDirectory, invocation, owner, admit)) throw unresolvedNativeToolIntentError();
}

/** Immutable operational intent, independent of the live neural checkpoint. */
export async function persistAuthorizedToolIntent(
  brainDirectory: string,
  invocation: ToolInvocation,
  identity: {
    id: string;
    requestId: string;
    startedAt: string;
    permission: ToolPermissionLevel;
    permissionRevision: string;
    nativeEffect?: NativeToolIntentBinding;
    resolvedPlugin?: {
      pluginId: string;
      contentSha256: string;
      toolId: string;
      action: string;
      argumentSha256: string;
    };
  }
): Promise<string> {
  if (!/^[a-f0-9-]{36}$/i.test(identity.id)) throw new Error("Tool intent identity is invalid.");
  if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(identity.requestId)) throw new Error("Tool intent request ownership is invalid.");
  if (!["ask", "auto", "full"].includes(identity.permission)) throw new Error("Disabled tools cannot publish authorized intent.");
  const owned = await lstat(brainDirectory);
  if (!owned.isDirectory() || owned.isSymbolicLink()) throw new Error("Tool intent brain owner must be a real directory.");
  const root = await realpath(brainDirectory);
  if (basename(root) !== invocation.brainId) throw new Error("Tool intent directory does not match its brain owner.");
  let directory = root;
  for (const name of ["engine", "operational-tool-intents"]) {
    directory = join(directory, name);
    await mkdir(directory).catch((error: NodeJS.ErrnoException) => { if (error.code !== "EEXIST") throw error; });
    const info = await lstat(directory);
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Tool intent directory must be an owned real directory.");
  }
  const argumentsJson = JSON.stringify(invocation.arguments);
  const nativeEffect = identity.nativeEffect === undefined ? undefined : checkedNativeToolIntentBinding(identity.nativeEffect);
  if (nativeEffect && (nativeEffect.brainId !== invocation.brainId || nativeEffect.invocationSha256 !== nativeToolInvocationSha256(invocation) ||
      nativeToolExecutionIdentity(nativeEffect) === identity.id)) throw new Error("Native tool intent differs from its actual main-owned execution.");
  if (identity.resolvedPlugin &&
    (!/^[a-z0-9][a-z0-9.-]{0,127}$/.test(identity.resolvedPlugin.pluginId) ||
      !/^[a-f0-9]{64}$/.test(identity.resolvedPlugin.contentSha256) ||
      !/^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,255}$/.test(identity.resolvedPlugin.toolId) ||
      !/^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}$/.test(identity.resolvedPlugin.action) ||
      !/^[a-f0-9]{64}$/.test(identity.resolvedPlugin.argumentSha256))) {
    throw new Error("Resolved plugin tool intent is invalid.");
  }
  const receipt = {
    format: "omni-authorized-tool-intent", formatVersion: 1,
    state: "authorized-before-side-effects", id: identity.id,
    brainId: invocation.brainId, requestId: identity.requestId,
    toolId: invocation.toolId, action: invocation.action,
    startedAt: identity.startedAt,
    permission: identity.permission, permissionRevision: identity.permissionRevision,
    ...(nativeEffect ? { nativeEffect } : {}),
    ...(identity.resolvedPlugin ? { resolvedPlugin: identity.resolvedPlugin } : {}),
    ...(typeof invocation.arguments.neuralActionId === "string" && /^[a-f0-9]{32}$/i.test(invocation.arguments.neuralActionId)
      ? { neuralActionId: invocation.arguments.neuralActionId } : {}),
    ...(typeof invocation.arguments.chatTurnId === "string" && /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(invocation.arguments.chatTurnId)
      ? { chatTurnId: invocation.arguments.chatTurnId } : {}),
    argumentKeys: Object.keys(invocation.arguments).sort(),
    argumentSha256: createHash("sha256").update(argumentsJson).digest("hex"),
    rawArgumentValuesRetained: false
  };
  const path = join(directory, `${identity.id}.json`);
  const encoded = `${JSON.stringify(receipt)}\n`;
  const write = async (target: string, body: string): Promise<void> => {
    const handle = await open(target, "wx", 0o600);
    try { await handle.writeFile(body, "utf8"); await handle.sync(); }
    catch (error) { await handle.close(); await unlink(target).catch(() => undefined); throw error; }
    await handle.close();
  };
  await write(path, encoded);
  // Capture at the actual original file fsync, before any later claim write,
  // directory-sync or caller return ACK can fail/reenter. This data receipt
  // alone never means that dispatch started or that the native claim exists.
  let originals = originalIntentReceipts.get(invocation);
  if (!originals) { originals = new Map(); originalIntentReceipts.set(invocation, originals); }
  originals.set(identity.id, Object.freeze({ path, sha256: sha(encoded) }));
  if (nativeEffect) {
    const claim = { ...receipt, id: nativeToolExecutionIdentity(nativeEffect), nativeClaim: {
      format: "omni-main-native-tool-intent-claim", version: 1, executionId: identity.id, intentSha256: sha(encoded)
    } };
    // The original random execution/audit ID stays unchanged. A second inert,
    // independently named receipt claims the native action exactly once before
    // dispatch, using the existing portable journal format/path allowlist.
    await write(join(directory, `${claim.id}.json`), `${JSON.stringify(claim)}\n`);
  }
  // File sync is mandatory. Directory sync is additionally supported on
  // POSIX; Windows cannot open directory handles through Node's fs API.
  if (process.platform !== "win32") {
    const parent = await open(directory, "r");
    try { await parent.sync(); } finally { await parent.close(); }
  }
  return path;
}

/** Finish only the ORIGINAL plain journal write after its fsynced-byte receipt
 * exists. Never rewrites an intent, creates a new execution or settles the
 * separate native-effect claim protocol. This is not dispatch permission.
 */
export async function finishOriginalAuthorizedPlainToolIntent(brainDirectory: string, invocation: ToolInvocation,
  executionId: string, path: string, admit: (bytes: number) => Promise<void>): Promise<void> {
  const original = originalAuthorizedToolIntentReceipt(invocation, executionId, path);
  const named = await lstat(brainDirectory), root = await realpath(brainDirectory);
  if (!named.isDirectory() || named.isSymbolicLink() || basename(root) !== invocation.brainId ||
      path !== join(root, "engine", "operational-tool-intents", `${executionId}.json`)) throw new Error("Original journal completion changed its actual brain directory.");
  let directory = root;
  for (const part of ["engine", "operational-tool-intents"]) {
    directory = join(directory, part); const info = await lstat(directory);
    if (!info.isDirectory() || info.isSymbolicLink() || await realpath(directory) !== directory)
      throw new Error("Original journal completion cannot follow a replaced directory.");
  }
  const raw = await readOwnedIntent(path, admit);
  if (!raw || sha(raw.toString("utf8")) !== original.sha256) throw new Error("Original journal completion lost its actual persisted bytes.");
  const row = JSON.parse(raw.toString("utf8")) as Record<string, unknown>;
  if (row.nativeEffect !== undefined || row.nativeClaim !== undefined || row.id !== executionId || row.brainId !== invocation.brainId ||
      row.toolId !== invocation.toolId || row.action !== invocation.action || row.state !== "authorized-before-side-effects" ||
      row.argumentSha256 !== sha(JSON.stringify(invocation.arguments))) throw new Error("Original plain journal completion cannot replace native claims or changed operands.");
  if (process.platform !== "win32") {
    const parent = await open(directory, constants.O_RDONLY | constants.O_NOFOLLOW);
    try { await parent.sync(); } finally { await parent.close(); }
  }
  const after = await readOwnedIntent(path, admit);
  if (!after || sha(after.toString("utf8")) !== original.sha256) throw new Error("Original journal bytes changed while completing directory sync.");
}
