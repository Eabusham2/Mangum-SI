/** Metadata-only identity association for an actual copied Basic MSS source.
 * This is provenance DATA, never a factory, Source grant or new learned store.
 * Original birth DATA and every tensor/replay blob remain byte-identical.
 */
import { createHash } from "node:crypto";
import { constants } from "node:fs";
import { lstat, open, realpath } from "node:fs/promises";
import { join } from "node:path";
import { readWholeBrainCatalogMetadata, basicCatalogDataDigest, wholeBrainCatalogBinding,
  type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { canonicalNativeJsonMember, omitNativeJsonObjectMember, rewriteNativeJsonValues } from "./nativeJsonValues";
import { writeMutableFileIsolated } from "./mutableFileIsolation";

type Row = Record<string, unknown>;
const SHA = /^[a-f0-9]{64}$/, ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const FORMAT = "omni-basic-native-identity-transport", BIRTH = "omni-basic-native-birth-identity";
const digest = (value: string | Uint8Array): string => createHash("sha256").update(value).digest("hex");
const row = (value: unknown): Row => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid Basic identity provenance DATA.");
  return value as Row;
};
function keys(value: Row, names: readonly string[]): void {
  if (Object.keys(value).sort().join(",") !== [...names].sort().join(",")) throw new Error("Unknown Basic identity provenance fields.");
}
const same = (a: unknown, b: unknown) => basicCatalogDataDigest(a) === basicCatalogDataDigest(b);
const stamp = (value: { dev: bigint; ino: bigint; size: bigint; mtimeNs: bigint; ctimeNs: bigint }) =>
  [value.dev, value.ino, value.size, value.mtimeNs, value.ctimeNs].join(":");
function pointer(value: unknown): Row {
  const p = row(value);
  keys(p, ["format", "formatVersion", "activeGeneration", "contentSha256", "generationManifest", "generationManifestSha256", "replayCount"]);
  if (p.format !== "omni-mutable-state" || p.formatVersion !== 1 || typeof p.activeGeneration !== "string" || !SHA.test(p.activeGeneration) ||
      p.contentSha256 !== p.activeGeneration || p.generationManifest !== `generations/${p.activeGeneration}/manifest.json` ||
      typeof p.generationManifestSha256 !== "string" || !SHA.test(p.generationManifestSha256) ||
      !Number.isSafeInteger(p.replayCount) || Number(p.replayCount) < 0) throw new Error("Basic transport has another selected MSS pointer.");
  return p;
}
function link(value: unknown): Row {
  const r = row(value); keys(r, ["sourceId", "targetId", "sourceRoot", "sourceState", "targetState"]);
  const source = row(r.sourceRoot); keys(source, ["path", "bytes", "sha256"]);
  if (typeof r.sourceId !== "string" || !ID.test(r.sourceId) || typeof r.targetId !== "string" || !ID.test(r.targetId) || r.sourceId === r.targetId ||
      typeof source.sha256 !== "string" || !SHA.test(source.sha256) || source.path !== `state/basic-identity/${source.sha256}.json` ||
      !Number.isSafeInteger(source.bytes) || Number(source.bytes) < 2) throw new Error("Basic identity transport escaped its immutable provenance namespace.");
  pointer(r.sourceState); pointer(r.targetState); return r;
}
export function basicIdentityLinks(metadata: unknown): readonly Row[] {
  const m = row(metadata), birth = row(m.basicBirth);
  if (m.basicBirthIdentity === undefined) {
    if (birth.sourceId !== m.brain_id || m.basicIdentityTransport !== undefined) throw new Error("Ancestral Basic birth needs its exact verified identity chain.");
    return [];
  }
  const identity = row(m.basicBirthIdentity); keys(identity, ["format", "version", "birthSourceId", "currentSourceId", "links"]);
  if (identity.format !== BIRTH || identity.version !== 1 || identity.birthSourceId !== birth.sourceId || identity.currentSourceId !== m.brain_id ||
      !Array.isArray(identity.links) || identity.links.length < 1) throw new Error("Basic birth identity has another original/current association.");
  let current = identity.birthSourceId; const seen = new Set([current]);
  for (const value of identity.links) {
    const entry = link(value);
    if (entry.sourceId !== current || seen.has(entry.targetId)) throw new Error("Basic identity chain is cyclic or skipped its actual predecessor.");
    seen.add(entry.targetId); current = entry.targetId;
  }
  if (current !== m.brain_id) throw new Error("Basic birth identity does not end at this actual saved host.");
  if (m.basicIdentityTransport !== undefined) {
    const transport = row(m.basicIdentityTransport); keys(transport, ["format", "version", "link"]);
    if (transport.format !== FORMAT || transport.version !== 1 || !same(transport.link, identity.links.at(-1)) ||
        !same(row(transport.link).targetState, m.mutable_state)) throw new Error("Basic current transport does not select its actual target MSS pointer.");
  }
  return identity.links as Row[];
}
function identityGeneration(raw: string, target: string): string {
  const replacements = new Map<string, string>([
    [["brainId"], target], [["metadata", "basicNativeDomain", "sourceId"], target],
    [["metadata", "basicNativeDomain", "learningHead", "sourceId"], target], [["metadata", "basicLearning", "sourceId"], target]
  ].map(([path, value]) => [JSON.stringify(path), JSON.stringify(value)]));
  const replaced = rewriteNativeJsonValues(raw, replacements), body = omitNativeJsonObjectMember(replaced, "contentSha256");
  const sha = digest(canonicalNativeJsonMember(`{"body":${body}}`, "body"));
  return rewriteNativeJsonValues(replaced, new Map([[JSON.stringify(["contentSha256"]), JSON.stringify(sha)]]));
}
function member(text: string, name: string, value: unknown): string {
  const parsed = row(JSON.parse(text)), encoded = JSON.stringify(value);
  if (Object.hasOwn(parsed, name)) return rewriteNativeJsonValues(text, new Map([[JSON.stringify([name]), encoded]]));
  rewriteNativeJsonValues(text, new Map());
  const end = text.lastIndexOf("}");
  return text.slice(0, end) + (Object.keys(parsed).length ? "," : "") + JSON.stringify(name) + ":" + encoded + text.slice(end);
}
function checkGeneration(raw: string, value: unknown, selected: Row): Row {
  const g = row(value), body = omitNativeJsonObjectMember(raw, "contentSha256");
  if (digest(raw) !== selected.generationManifestSha256 || g.contentSha256 !== selected.activeGeneration ||
      digest(canonicalNativeJsonMember(`{"body":${body}}`, "body")) !== selected.activeGeneration) throw new Error("Basic identity provenance MSS hash changed.");
  return g;
}
export interface BasicIdentityProof {
  readonly files: ReadonlyMap<string, string>;
  readonly fileHashes: ReadonlyMap<string, string>;
  readonly catalogBindings: readonly Row[];
  readonly roleSourceIds: Readonly<Record<string, readonly string[]>>;
}
export interface BasicIdentityOptions extends BasicIdentityReadOptions { checkDisk?: (bytes: number) => Promise<void> }
export interface BasicIdentityReadOptions extends WholeBrainCatalogReadOptions { resolvePath?: (relative: string) => string }
/** Read the real retained Root/generation files, not a copied=true flag. The
 * actual restore/RCC source separately holds and verifies CURRENT role FDs. */
export async function readBasicIdentityTransport(engine: string, metadata: unknown, generation: unknown,
  options: BasicIdentityReadOptions = {}): Promise<BasicIdentityProof> {
  const m = row(metadata), selected = row(generation), links = basicIdentityLinks(m), files = new Map<string, string>(), fileHashes = new Map<string, string>(), catalogBindings: Row[] = [];
  const filePath = (relative: string): string => options.resolvePath?.(relative) ?? join(engine, ...relative.split("/"));
  const roles = Object.fromEntries(["core", "plasticity", "optimizer"].map(role => [role, [String(m.brain_id)]]));
  for (let index = 0; index < links.length; index++) {
    const entry = links[index]!, source = row(entry.sourceRoot), sourceState = pointer(entry.sourceState), targetState = pointer(entry.targetState);
    const rootPath = filePath(String(source.path));
    const original = await readWholeBrainCatalogMetadata(rootPath, options, { bytes: Number(source.bytes), sha256: String(source.sha256) });
    const before = row(original.value), prior = basicIdentityLinks(before);
    if (before.brain_id !== entry.sourceId || !same(before.mutable_state, sourceState) || !same(before.basicBirth, m.basicBirth) ||
        !same(prior, links.slice(0, index))) throw new Error("Basic identity source Root is not this exact ancestral prefix.");
    const sources = await readWholeBrainCatalogMetadata(filePath("state/" + String(sourceState.generationManifest)), options,
      { bytes: (await lstat(filePath("state/" + String(sourceState.generationManifest)))).size, sha256: String(sourceState.generationManifestSha256) });
    const targets = await readWholeBrainCatalogMetadata(filePath("state/" + String(targetState.generationManifest)), options,
      { bytes: (await lstat(filePath("state/" + String(targetState.generationManifest)))).size, sha256: String(targetState.generationManifestSha256) });
    const old = checkGeneration(sources.raw.toString("utf8"), sources.value, sourceState), next = checkGeneration(targets.raw.toString("utf8"), targets.value, targetState);
    if (old.brainId !== entry.sourceId || next.brainId !== entry.targetId || identityGeneration(sources.raw.toString("utf8"), String(entry.targetId)) !== targets.raw.toString("utf8") ||
        !same(row(old.metadata).basicNativeDomain, before.basicNativeDomain) || !same(row(old.metadata).basicLearning, before.basicLearning) ||
        !same(row(old.metadata).basicBirth, m.basicBirth))
      throw new Error("Basic identity transport changed more than its exact metadata identity association.");
    files.set(String(source.path), rootPath);
    fileHashes.set(String(source.path), String(source.sha256));
    for (const p of [sourceState, targetState]) {
      files.set("state/" + String(p.generationManifest), filePath("state/" + String(p.generationManifest)));
      fileHashes.set("state/" + String(p.generationManifest), String(p.generationManifestSha256));
    }
    if (index === links.length - 1 && m.basicIdentityTransport !== undefined) {
      const sourceBinding = wholeBrainCatalogBinding(before), targetBinding = wholeBrainCatalogBinding(m);
      const expected = { ...sourceBinding, brainId: m.brain_id, coreGeneration: targetState.activeGeneration,
        substrateGeneration: targetState.activeGeneration, basicSource: { ...row(sourceBinding.basicSource), sourceId: m.brain_id,
          stateGeneration: targetState.activeGeneration, domainSha256: basicCatalogDataDigest(m.basicNativeDomain) } };
      if (!same(expected, targetBinding)) throw new Error("Basic current transport changed a nonidentity catalog/host binding.");
      catalogBindings.push(sourceBinding);
    }
    for (const role of Object.keys(roles)) if (same(row(next.roles)[role], row(selected.roles)[role])) roles[role]!.push(String(entry.sourceId), String(entry.targetId));
    if (index === links.length - 1 && m.basicIdentityTransport !== undefined &&
        (!same(next.roles, selected.roles) || !same(row(next.metadata).basicNativeDomain, m.basicNativeDomain) || !same(next.replay, selected.replay)))
      throw new Error("Current Basic transport is not its exact copied role/head/replay frontier.");
  }
  return { files, fileHashes, catalogBindings, roleSourceIds: roles };
}

/** Called only on the repository's unpublished copied engine. Source and
 * destination role FDs are checked before/after metadata writes; no payload
 * is decoded/repacked and no original engine or immutable origin is changed. */
export async function rebindBasicCopiedIdentity(sourceEngine: string, targetEngine: string, sourceRaw: Buffer,
  targetId: string, targetName: string | undefined, options: BasicIdentityOptions = {}): Promise<string> {
  const source = row(JSON.parse(sourceRaw.toString("utf8"))), sourceId = String(source.brain_id);
  if (!ID.test(targetId)) throw new Error("Basic copied identity has an invalid actual destination host ID.");
  if (targetId === sourceId) return sourceRaw.toString("utf8");
  rewriteNativeJsonValues(sourceRaw.toString("utf8"), new Map());
  const sourceFile = (relative: string): string => options.resolvePath?.(relative) ?? join(sourceEngine, ...relative.split("/"));
  const sourcePath = sourceFile("brain.json");
  const actual = await readWholeBrainCatalogMetadata(sourcePath, options, { bytes: sourceRaw.length, sha256: digest(sourceRaw) });
  const selected = pointer(source.mutable_state), path = "state/" + String(selected.generationManifest);
  const original = await readWholeBrainCatalogMetadata(sourceFile(path), options), old = checkGeneration(original.raw.toString("utf8"), original.value, selected);
  const ancestry = await readBasicIdentityTransport(sourceEngine, source, old, options);
  const targetRaw = identityGeneration(original.raw.toString("utf8"), targetId), next = row(JSON.parse(targetRaw)), nextPointer = { ...selected,
    activeGeneration: next.contentSha256, contentSha256: next.contentSha256,
    generationManifest: `generations/${next.contentSha256}/manifest.json`, generationManifestSha256: digest(targetRaw) };
  const sourceDescriptor = { path: `state/basic-identity/${digest(actual.raw)}.json`, bytes: actual.raw.length, sha256: digest(actual.raw) };
  const entry = { sourceId, targetId, sourceRoot: sourceDescriptor, sourceState: selected, targetState: nextPointer };
  const links = [...basicIdentityLinks(source), entry];
  const held: Array<{ path: string; handle: Awaited<ReturnType<typeof open>>; identity: string; real: string }> = [];
  const hold = async (file: string, sha: string, bytes?: number): Promise<void> => {
    const before = await lstat(file, { bigint: true }), real = await realpath(file);
    if (!before.isFile() || before.isSymbolicLink() || bytes !== undefined && before.size !== BigInt(bytes)) throw new Error("Basic identity copy has another actual file extent.");
    const handle = await open(file, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
    held.push({ path: file, handle, identity: stamp(before), real });
    if (stamp(await handle.stat({ bigint: true })) !== stamp(before)) throw new Error("Basic identity file changed before read custody.");
    const hash = createHash("sha256");
    for await (const data of handle.createReadStream({ autoClose: false, start: 0, end: Number(before.size) - 1, highWaterMark: 32768, signal: options.signal })) hash.update(data);
    if (hash.digest("hex") !== sha) throw new Error("Basic identity copy changed an actual role/provenance byte.");
  };
  const requireCurrent = async (): Promise<void> => {
    for (const file of held) if (stamp(await file.handle.stat({ bigint: true })) !== file.identity ||
        stamp(await lstat(file.path, { bigint: true })) !== file.identity || await realpath(file.path) !== file.real) throw new Error("Basic copied identity lost its original source/destination FD custody.");
  };
  const put = async (relative: string, contents: Buffer): Promise<void> => {
    const destination = join(targetEngine, relative);
    const info = await lstat(destination).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; });
    if (relative !== "state/manifest.json" && info) {
      await readWholeBrainCatalogMetadata(destination, options, { bytes: contents.length, sha256: digest(contents) });
      await requireCurrent(); return;
    }
    await options.checkDisk?.(contents.length); await requireCurrent();
    await writeMutableFileIsolated(destination, contents); await requireCurrent();
  };
  try {
    await hold(sourcePath, digest(sourceRaw), sourceRaw.length); await hold(sourceFile(path), String(selected.generationManifestSha256));
    for (const value of Object.values(row(old.roles))) {
      const spec = row(value);
      if (typeof spec.sha256 !== "string" || !SHA.test(spec.sha256) || spec.path !== `blobs/${spec.sha256}.safetensors`) throw new Error("Basic identity role path differs from its exact original hash.");
      for (const file of new Set([sourceFile("state/" + String(spec.path)), join(targetEngine, "state", String(spec.path))])) await hold(file, spec.sha256, Number(spec.bytes));
    }
    for (const [relative, sourceFile] of ancestry.files) {
      const bytes = (await readWholeBrainCatalogMetadata(sourceFile, options)).raw;
      await requireCurrent(); await put(relative, bytes);
    }
    await requireCurrent();
    for (const [relative, contents] of [[sourceDescriptor.path, sourceRaw], [path, original.raw],
      ["state/" + String(nextPointer.generationManifest), Buffer.from(targetRaw)], ["state/manifest.json", Buffer.from(JSON.stringify(nextPointer))]] as const) {
      await put(relative, contents);
    }
    const changes = new Map<string, string>([[JSON.stringify(["brain_id"]), JSON.stringify(targetId)],
      [JSON.stringify(["basicNativeDomain"]), canonicalNativeJsonMember(targetRaw, ["metadata", "basicNativeDomain"])],
      [JSON.stringify(["basicLearning"]), canonicalNativeJsonMember(targetRaw, ["metadata", "basicLearning"])],
      [JSON.stringify(["mutable_state"]), JSON.stringify(nextPointer)]]);
    if (targetName !== undefined) for (const field of [["name"], ["config", "name"]]) changes.set(JSON.stringify(field), JSON.stringify(targetName));
    let result = rewriteNativeJsonValues(sourceRaw.toString("utf8"), changes);
    result = member(result, "basicBirthIdentity", { format: BIRTH, version: 1, birthSourceId: row(source.basicBirth).sourceId, currentSourceId: targetId, links });
    result = member(result, "basicIdentityTransport", { format: FORMAT, version: 1, link: entry });
    const { resolvePath: _sourceOnlyResolver, ...targetOptions } = options;
    await readBasicIdentityTransport(targetEngine, JSON.parse(result), next, targetOptions); await requireCurrent();
    return result;
  } finally { for (const file of held.reverse()) await file.handle.close(); }
}
