/** Passive retained-operation data. None of these readers issue a live Scope,
 * process/RAM grant, approval, native consumption receipt or dispatch retry. */
import { createHash } from "node:crypto";
import { constants } from "node:fs";
import { lstat, open, opendir, realpath } from "node:fs/promises";
import { isAbsolute, join, relative as pathRelative, resolve, sep } from "node:path";
import { requireDiskWrite } from "./diskSpace";
import { readAgentOperationRecord, type AgentOperationRecord, type AgentOperationRequest,
  AGENT_OPERATION_METADATA_BYTES } from "./agentOperationJournal";
import { admitWholeBrainCatalogMemory, readWholeBrainCatalogMetadata,
  type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

const UUID = "[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}";
export { AGENT_OPERATION_DATA_REQUIRED_FEATURE } from "../shared/agentOperationData";
const SHA = "[a-f0-9]{64}", ORDINAL = "(?:0|[1-9][0-9]*)";
const operationPath = new RegExp(`^agent-operations/(${UUID})/(?:objective-(${SHA})\\.utf8|request-(${SHA})\\.json|(?:dispatch|packets)/${ORDINAL}-(${SHA})\\.json|association-(${SHA})\\.json)$`);
const packetPath = new RegExp(`^agent-observations/(${UUID})/${ORDINAL}-(${SHA})\\.jsonl$`);
const identity = (value: { dev: bigint; ino: bigint; size: bigint; mtimeNs: bigint; ctimeNs: bigint }) =>
  [value.dev, value.ino, value.size, value.mtimeNs, value.ctimeNs].join(":");
export interface AgentOperationArchiveReadOptions extends WholeBrainCatalogReadOptions { rootDirectory: string }
async function archiveAnchor(directory: string) {
  const named = resolve(directory), before = await lstat(named, { bigint: true });
  if (!before.isDirectory() || before.isSymbolicLink()) throw new Error("Agent archive root must be a plain selected directory.");
  const root = await realpath(named);
  const same = (value: typeof before) => value.isDirectory() && !value.isSymbolicLink() && value.dev === before.dev && value.ino === before.ino;
  const requireCurrent = async () => {
    if (!same(await lstat(named, { bigint: true })) || !same(await lstat(root, { bigint: true })))
      throw new Error("Agent archive changed its actual selected root.");
  };
  await requireCurrent(); return { named, root, requireCurrent };
}
type ArchiveAnchor = Awaited<ReturnType<typeof archiveAnchor>>;
async function pinnedPath(anchor: ArchiveAnchor, input: string) {
  await anchor.requireCurrent();
  const absolute = resolve(input);
  const within = (root: string) => {
    const relative = pathRelative(root, absolute);
    return relative && !isAbsolute(relative) && relative !== ".." && !relative.startsWith(`..${sep}`) ? relative : undefined;
  };
  const relative = within(anchor.root) ?? within(anchor.named);
  if (!relative) throw new Error("Agent archive file escaped its selected physical root.");
  const components = relative.split(sep), directories: Array<{ path: string; dev: bigint; ino: bigint }> = [];
  let directory = anchor.root;
  for (const part of components.slice(0, -1)) {
    directory = join(directory, part); const stat = await lstat(directory, { bigint: true });
    if (!stat.isDirectory() || stat.isSymbolicLink()) throw new Error("Agent archive contains a symlink or non-directory ancestor.");
    directories.push({ path: directory, dev: stat.dev, ino: stat.ino });
  }
  const path = join(anchor.root, ...components);
  const requireCurrent = async () => {
    await anchor.requireCurrent();
    for (const held of directories) {
      const stat = await lstat(held.path, { bigint: true });
      if (!stat.isDirectory() || stat.isSymbolicLink() || stat.dev !== held.dev || stat.ino !== held.ino)
        throw new Error("Agent archive changed an owned no-follow ancestor.");
    }
  };
  await requireCurrent(); return { path, requireCurrent };
}
export function safeAgentOperationPath(relative: string): boolean { return operationPath.test(relative) || packetPath.test(relative); }
export interface AgentOperationAssociation {
  readonly format: "omni-agent-operation-association"; readonly version: 1;
  readonly operationId: string; readonly requestSha256: string;
  readonly originBrainId: string; readonly destinationBrainId: string;
  readonly disposition: "unresolved-data-only";
}
function checkedAssociation(value: unknown): AgentOperationAssociation {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Agent association is not data.");
  const row = value as Record<string, unknown>;
  if (Object.keys(row).sort().join(",") !== "destinationBrainId,disposition,format,operationId,originBrainId,requestSha256,version" ||
      row.format !== "omni-agent-operation-association" || row.version !== 1 || row.disposition !== "unresolved-data-only" ||
      typeof row.operationId !== "string" || !new RegExp(`^${UUID}$`).test(row.operationId) ||
      typeof row.requestSha256 !== "string" || !new RegExp(`^${SHA}$`).test(row.requestSha256) ||
      ![row.originBrainId, row.destinationBrainId].every(id => typeof id === "string" && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(id)))
    throw new Error("Agent association has unsafe or executable metadata.");
  return Object.freeze({ ...row }) as unknown as AgentOperationAssociation;
}

/** A bounded, no-follow payload hash. Arbitrarily large objectives and legacy
 * packets are never decoded or copied into a whole JavaScript string here. */
async function checkedFile(path: string, expectedSha: string, options: WholeBrainCatalogReadOptions,
  expectedBytes: number | undefined, anchor: ArchiveAnchor): Promise<number> {
  const pinned = await pinnedPath(anchor, path);
  const before = await lstat(pinned.path, { bigint: true });
  if (!before.isFile() || before.isSymbolicLink() || before.size < 1n || before.size > BigInt(Number.MAX_SAFE_INTEGER) ||
      expectedBytes !== undefined && before.size !== BigInt(expectedBytes)) throw new Error("Retained agent payload has invalid size/type.");
  await admitWholeBrainCatalogMemory(options, 196608, "retained agent payload hash");
  await pinned.requireCurrent();
  const file = await open(pinned.path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  try {
    if (identity(await file.stat({ bigint: true })) !== identity(before)) throw new Error("Retained agent payload changed before reading.");
    const scratch = Buffer.alloc(65536), hash = createHash("sha256"); let offset = 0;
    while (offset < Number(before.size)) {
      options.signal?.throwIfAborted();
      const result = await file.read(scratch, 0, Math.min(scratch.length, Number(before.size) - offset), offset);
      if (!result.bytesRead) throw new Error("Retained agent payload ended before its admitted extent.");
      hash.update(scratch.subarray(0, result.bytesRead)); offset += result.bytesRead;
    }
    await pinned.requireCurrent();
    if (identity(await file.stat({ bigint: true })) !== identity(before) || identity(await lstat(pinned.path, { bigint: true })) !== identity(before) ||
        hash.digest("hex") !== expectedSha) throw new Error("Retained agent payload changed or failed its exact checksum.");
    return offset;
  } finally { await file.close(); }
}

export interface AgentOperationArchiveValidation {
  readonly requests: ReadonlyMap<string, { record: AgentOperationRequest; sha256: string }>;
  readonly associations: readonly AgentOperationAssociation[];
}
/** External intent paths retain their existing archive namespace. Their hashes
 * are part of the request closure, not an excuse to duplicate or rekey them. */
export async function validateSavedAgentOperationFiles(files: ReadonlyMap<string, string>,
  externalIntents: ReadonlyMap<string, string>, options: AgentOperationArchiveReadOptions): Promise<AgentOperationArchiveValidation> {
  const anchor = await archiveAnchor(options.rootDirectory);
  const requests = new Map<string, { record: AgentOperationRequest; sha256: string }>();
  const records: Array<{ record: AgentOperationRecord; sha256: string; relative: string }> = [];
  const associations: AgentOperationAssociation[] = [], payloads = new Map<string, number>();
  const semantics = new Set<string>();
  for (const [relative, path] of files) {
    options.signal?.throwIfAborted();
    if (!safeAgentOperationPath(relative)) throw new Error("Unsafe retained agent archive path.");
    const match = operationPath.exec(relative), packet = packetPath.exec(relative);
    const digest = packet?.[2] ?? match?.slice(2).find(Boolean);
    if (!digest) throw new Error("Retained agent path has no exact content digest.");
    await admitWholeBrainCatalogMemory(options, 1024, "retained agent file index");
    if (packet || relative.endsWith(".utf8")) {
      payloads.set(relative, await checkedFile(path, digest, options, undefined, anchor)); continue;
    }
    const pinned = await pinnedPath(anchor, path);
    if (/\/association-/.test(relative)) {
      const stat = await lstat(pinned.path);
      if (stat.size > AGENT_OPERATION_METADATA_BYTES) throw new Error("Agent association exceeds bounded metadata.");
      const metadata = await readWholeBrainCatalogMetadata(pinned.path, { ...options, admit: async (bytes, purpose) => {
        await options.admit?.(bytes, purpose); await pinned.requireCurrent();
      } }, { bytes: stat.size, sha256: digest });
      await pinned.requireCurrent();
      const association = checkedAssociation(metadata.value);
      if (association.operationId !== match![1]) throw new Error("Agent association belongs to another operation path.");
      associations.push(association); continue;
    }
    const checked = await readAgentOperationRecord(pinned.path, async bytes => {
      await admitWholeBrainCatalogMemory(options, bytes, "retained agent record"); await pinned.requireCurrent();
    });
    await pinned.requireCurrent();
    const record = checked.record;
    if (checked.sha256 !== digest || record.operationId !== match![1]) throw new Error("Agent record differs from its immutable path.");
    const kind = record.format === "omni-agent-operation-request" ? "request" :
      record.format === "omni-agent-operation-dispatch-intent" ? "dispatch" : "packets";
    const leaf = kind === "request" ? `request-${digest}.json` : `${kind}/${"ordinal" in record ? record.ordinal : -1}-${digest}.json`;
    if (relative !== `agent-operations/${record.operationId}/${leaf}`) throw new Error("Agent record kind/ordinal differs from its path.");
    const semantic = `${record.operationId}:${kind}:${"ordinal" in record ? record.ordinal : -1}`;
    if (semantics.has(semantic)) throw new Error("Conflicting retained agent records for one original semantic slot.");
    semantics.add(semantic); records.push({ record, sha256: digest, relative });
    if (record.format === "omni-agent-operation-request") requests.set(record.operationId, { record, sha256: digest });
  }
  const dispatches = new Map(records.flatMap(({ record }) => record.format === "omni-agent-operation-dispatch-intent"
    ? [[`${record.operationId}:${record.ordinal}`, record] as const] : []));
  for (const { record } of records) {
    const request = requests.get(record.operationId);
    if (!request) throw new Error("Retained agent record is missing its original request.");
    if (record.format === "omni-agent-operation-request") {
      if (payloads.get(record.objective.path) !== record.objective.bytes) throw new Error("Agent objective closure is missing or has another extent.");
      const intent = externalIntents.get(record.intent.path);
      if (!intent) throw new Error("Retained agent request is missing its exact operational intent.");
      await checkedFile(intent, record.intent.sha256, options, undefined, anchor);
    } else {
      if (record.requestSha256 !== request.sha256 || record.ordinal >= request.record.requestedWorkers)
        throw new Error("Agent ordinal belongs to another request or exceeds its original plan.");
      if (record.format === "omni-agent-operation-dispatch-intent") {
        if (record.objectiveSha256 !== request.record.objective.sha256) throw new Error("Agent dispatch changed its original objective.");
      } else {
        const dispatch = dispatches.get(`${record.operationId}:${record.ordinal}`);
        if (!dispatch || dispatch.childBrainId !== record.childBrainId || dispatch.childTurnId !== record.childTurnId ||
            payloads.get(record.packet.path) !== record.packet.bytes) throw new Error("Agent packet lacks its exact dispatch/payload closure.");
      }
    }
  }
  for (const association of associations) {
    const request = requests.get(association.operationId);
    if (!request || association.requestSha256 !== request.sha256 || association.originBrainId !== request.record.originBrainId)
      throw new Error("Agent destination association changed its original inert request.");
  }
  return { requests, associations };
}

async function collectAgentOperationArchive(engine: string, options: WholeBrainCatalogReadOptions): Promise<{
  files: Map<string, string>; validation: AgentOperationArchiveValidation }> {
  const anchor = await archiveAnchor(engine);
  const files = new Map<string, string>(), intents = new Map<string, string>();
  async function walk(relative: string): Promise<void> {
    const path = join(anchor.root, ...relative.split("/"));
    await anchor.requireCurrent();
    let info;
    try { info = await lstat(path); } catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return; throw error; }
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Unsafe retained agent directory.");
    for await (const entry of await opendir(path)) {
      options.signal?.throwIfAborted();
      const child = `${relative}/${entry.name}`;
      if (entry.isSymbolicLink()) throw new Error("Retained agent data contains a symlink.");
      if (entry.isDirectory()) {
        if (!new RegExp(`^(?:agent-(?:operations|observations)/${UUID}|agent-operations/${UUID}/(?:dispatch|packets))$`).test(child))
          throw new Error("Unknown retained agent directory.");
        await walk(child);
      } else {
        if (!entry.isFile() || !safeAgentOperationPath(child)) throw new Error("Unknown retained agent file.");
        await admitWholeBrainCatalogMemory(options, 1024, "retained agent path index"); files.set(child, join(anchor.root, ...child.split("/")));
      }
    }
  }
  await walk("agent-operations"); await walk("agent-observations");
  for (const [relative, path] of files) if (/\/request-/.test(relative)) {
    const pinned = await pinnedPath(anchor, path);
    const { record } = await readAgentOperationRecord(pinned.path, async bytes => {
      await admitWholeBrainCatalogMemory(options, bytes, "retained agent request"); await pinned.requireCurrent();
    });
    await pinned.requireCurrent();
    if (record.format === "omni-agent-operation-request") intents.set(record.intent.path, join(anchor.root, ...record.intent.path.split("/")));
  }
  const validation = await validateSavedAgentOperationFiles(files, intents, { ...options, rootDirectory: anchor.root });
  await anchor.requireCurrent();
  return { files, validation };
}

export async function savedAgentOperationFiles(engine: string, options: WholeBrainCatalogReadOptions = {}): Promise<Map<string, string>> {
  return (await collectAgentOperationArchive(engine, options)).files;
}

/** Called only for an unpublished import/clone destination. Original request,
 * packet, intent and runtime-provenance bytes remain immutable. This small new
 * file is explicitly unresolved DATA; it cannot recreate execution ownership. */
export async function associateSavedAgentOperations(engine: string, destinationBrainId: string,
  options: WholeBrainCatalogReadOptions = {}): Promise<Map<string, string>> {
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(destinationBrainId)) throw new Error("Invalid agent data destination identity.");
  const { files, validation } = await collectAgentOperationArchive(engine, options);
  const anchor = await archiveAnchor(engine);
  for (const [operationId, request] of validation.requests) {
    await admitWholeBrainCatalogMemory(options, 65536, "agent destination association");
    const association = checkedAssociation({ format: "omni-agent-operation-association", version: 1, operationId,
      requestSha256: request.sha256, originBrainId: request.record.originBrainId, destinationBrainId,
      disposition: "unresolved-data-only" });
    const raw = Buffer.from(`${JSON.stringify(association)}\n`, "utf8"), digest = createHash("sha256").update(raw).digest("hex");
    const relative = `agent-operations/${operationId}/association-${digest}.json`;
    const pinned = await pinnedPath(anchor, join(anchor.root, ...relative.split("/"))), path = pinned.path;
    await requireDiskWrite(engine, { operationWriteBytes: raw.length + 4096 });
    await pinned.requireCurrent();
    let file;
    try { file = await open(path, constants.O_CREAT | constants.O_EXCL | constants.O_WRONLY | (constants.O_NOFOLLOW ?? 0), 0o600); }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
      await checkedFile(path, digest, options, raw.length, anchor); files.set(relative, path); continue;
    }
    try { await file.writeFile(raw); await file.sync(); }
    finally { await file.close(); }
    // A failed write remains an unpublished destination failure, not authority
    // to overwrite an uncertain existing file or alter the immutable origin.
    await checkedFile(path, digest, options, raw.length, anchor); files.set(relative, path);
  }
  return files;
}
