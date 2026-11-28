import { lstat, open, realpath } from "node:fs/promises";
import { basename, join, resolve } from "node:path";
import { canonicalBasicData } from "./basicNativeArchitecture";
import type { MiniConnectedLearnedRole, SavedMiniConnectedLearnedSelection, SavedMiniConnectedRootStamp } from "./miniConnectedRuntimePlan";
import { readWholeBrainCatalogMetadata, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

const FILE = ".connected-mini-fork-base.json";
const FORMAT = "omni-local-mini-connected-fork-base";
const digest = /^[a-f0-9]{64}$/;

function record(value: unknown, keys: readonly string[]): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value) || Object.keys(value).length !== keys.length ||
      !keys.every(key => Object.hasOwn(value, key))) throw new Error("Malformed Connected Mini fork baseline.");
  return value as Record<string, unknown>;
}

function seal(value: unknown): string {
  if (typeof value !== "string" || !digest.test(value)) throw new Error("Connected Mini fork baseline lost a native checksum.");
  return value;
}

function stamp(value: unknown, id: string): SavedMiniConnectedRootStamp {
  const fields = record(value, ["brainId", "architectureSha256", "rootSha256", "linkBankSha256", "regions"]);
  if (fields.brainId !== id || !Array.isArray(fields.regions) || fields.regions.length < 2)
    throw new Error("Connected Mini fork baseline belongs to a different native owner.");
  return { brainId: id, architectureSha256: seal(fields.architectureSha256), rootSha256: seal(fields.rootSha256),
    linkBankSha256: seal(fields.linkBankSha256), regions: fields.regions.map((value, index) => {
      const role = record(value, ["index", "parentRootSha256", "coreSha256"]);
      if (role.index !== index) throw new Error("Connected Mini fork baseline changed its regional order.");
      return { index, parentRootSha256: seal(role.parentRootSha256), coreSha256: role.coreSha256 === null ? null : seal(role.coreSha256) };
    }) };
}

type LearnedSeal = Pick<MiniConnectedLearnedRole, "payloadSha256" | "parameterSha256">;
interface CommonLearnedBase { linkBank: LearnedSeal; regionalCores: LearnedSeal[] }

const learnedSeal = (role: LearnedSeal): LearnedSeal => ({ payloadSha256: seal(role.payloadSha256), parameterSha256: seal(role.parameterSha256) });

function learnedBase(value: unknown, count: number): CommonLearnedBase {
  const fields = record(value, ["linkBank", "regionalCores"]);
  const parse = (value: unknown): LearnedSeal => {
    const role = record(value, ["payloadSha256", "parameterSha256"]);
    return { payloadSha256: seal(role.payloadSha256), parameterSha256: seal(role.parameterSha256) };
  };
  if (!Array.isArray(fields.regionalCores) || fields.regionalCores.length !== count)
    throw new Error("Connected Mini learned fork baseline lost a regional core.");
  return { linkBank: parse(fields.linkBank), regionalCores: fields.regionalCores.map(parse) };
}

function requireSameLayout(born: SavedMiniConnectedRootStamp, live: SavedMiniConnectedLearnedSelection) {
  if (live.brainId !== born.brainId || live.descriptor.sha256 !== born.architectureSha256 || live.regions.length !== born.regions.length ||
      born.regions.some((role, index) => live.regions[index]?.index !== role.index || live.regions[index]?.parentRootSha256 !== role.parentRootSha256))
    throw new Error("Connected Mini learned return needs the same forked native layout and retained ancestors.");
}

function fromSelectedRoot(born: SavedMiniConnectedRootStamp, exact: SavedMiniConnectedLearnedSelection): CommonLearnedBase {
  requireSameLayout(born, exact);
  if (exact.selectedRootSha256 !== born.rootSha256 || exact.linkBank.sha256 !== born.linkBankSha256 ||
      born.regions.some((role, index) => role.coreSha256 !== (exact.regions[index]!.source === "overlay" ? exact.regions[index]!.core.sha256 : null)))
    throw new Error("Connected Mini learned fork baseline differs from its exact physical Root selection.");
  return { linkBank: learnedSeal(exact.linkBank), regionalCores: exact.regions.map(role => learnedSeal(role.core)) };
}

async function ownedDirectory(directory: string, childId: string) {
  const info = await lstat(directory, { bigint: true });
  if (!info.isDirectory() || basename(directory) !== childId || await realpath(directory) !== resolve(directory))
    throw new Error("Connected Mini fork baseline needs the actual installed child directory.");
  return info;
}

function baseline(parent: SavedMiniConnectedRootStamp, child: SavedMiniConnectedRootStamp, learned?: CommonLearnedBase, fromChildId?: string) {
  if (parent.brainId === child.brainId || parent.regions.length !== child.regions.length ||
      (!fromChildId && parent.regions.some((role, index) => Boolean(role.coreSha256) !== Boolean(child.regions[index]?.coreSha256))) ||
      (fromChildId && (!learned || fromChildId === parent.brainId || fromChildId === child.brainId)))
    throw new Error("Connected Mini fork baseline does not describe the same selection before and after rebinding.");
  return { format: FORMAT, parent, child, ...(learned ? { learned } : {}), ...(fromChildId ? { fromChildId } : {}) };
}

/** Installation-local evidence only. Write while the child is unpublished and clone custody owns its directory. */
export async function writeMiniConnectedForkBaseline(directory: string, parent: SavedMiniConnectedRootStamp, child: SavedMiniConnectedRootStamp,
  checkDisk: (bytes: number) => Promise<void>, selections: readonly [SavedMiniConnectedLearnedSelection, SavedMiniConnectedLearnedSelection],
  inherited?: Awaited<ReturnType<typeof readMiniConnectedForkBaseline>>) {
  const sourceLearned = fromSelectedRoot(parent, selections[0]);
  if (canonicalBasicData(sourceLearned) !== canonicalBasicData(fromSelectedRoot(child, selections[1])) ||
      canonicalBasicData(selections[0].expertGrowth ?? null) !== canonicalBasicData(selections[1].expertGrowth ?? null) ||
      canonicalBasicData(selections[0].depthGrowth ?? null) !== canonicalBasicData(selections[1].depthGrowth ?? null))
    throw new Error("Connected Mini Fork rekey changed its learned bytes or regional expert lineage.");
  if (inherited) requireSameLayout(inherited.child, selections[0]);
  const controller = inherited?.parent ?? stamp(parent, parent.brainId);
  const raw = canonicalBasicData(baseline(controller, stamp(child, child.brainId), inherited ? inherited.learned : sourceLearned,
    inherited ? parent.brainId : undefined));
  const owner = await ownedDirectory(directory, child.brainId);
  await checkDisk(Buffer.byteLength(raw));
  const current = await ownedDirectory(directory, child.brainId);
  if (current.dev !== owner.dev || current.ino !== owner.ino || current.birthtimeNs !== owner.birthtimeNs)
    throw new Error("Connected Mini fork baseline destination changed before publication.");
  const file = await open(join(directory, FILE), "wx", 0o600);
  try { await file.writeFile(raw); await file.sync(); } finally { await file.close(); }
}

/** A physical baseline is not proof that differently rekeyed native payloads are equal. */
export async function readMiniConnectedForkBaseline(directory: string, parentId: string, childId: string,
  options: WholeBrainCatalogReadOptions = {}) {
  const owner = await ownedDirectory(directory, childId), path = join(directory, FILE);
  const file = await lstat(path, { bigint: true });
  if (!file.isFile() || file.dev !== owner.dev || file.nlink !== 1n) throw new Error("Connected Mini fork baseline is not an owned file.");
  const { raw, value } = await readWholeBrainCatalogMetadata(path, options);
  const after = await lstat(path, { bigint: true }), current = await ownedDirectory(directory, childId);
  if (after.dev !== file.dev || after.ino !== file.ino || after.ctimeNs !== file.ctimeNs || current.dev !== owner.dev ||
      current.ino !== owner.ino || current.birthtimeNs !== owner.birthtimeNs)
    throw new Error("Connected Mini fork baseline changed during its admitted read.");
  const hasLearned = Boolean(value && typeof value === "object" && Object.hasOwn(value, "learned"));
  const hasSource = Boolean(value && typeof value === "object" && Object.hasOwn(value, "fromChildId"));
  const fields = record(value, ["format", "parent", "child", ...(hasLearned ? ["learned"] : []), ...(hasSource ? ["fromChildId"] : [])]);
  if (hasSource && (typeof fields.fromChildId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(fields.fromChildId)))
    throw new Error("Connected Mini fork baseline lost its prior local child.");
  const parent = stamp(fields.parent, parentId), child = stamp(fields.child, childId);
  const receipt = baseline(parent, child, hasLearned ? learnedBase(fields.learned, parent.regions.length) : undefined,
    typeof fields.fromChildId === "string" ? fields.fromChildId : undefined);
  if (fields.format !== FORMAT || raw.toString("utf8") !== canonicalBasicData(receipt)) throw new Error("Invalid Connected Mini fork baseline format.");
  return receipt;
}

/** No weight arithmetic: select only whole roles the child learned and the
 * parent left untouched; if both changed a role, refuse it without losing either.
 * A changed root or data-only control revision is not evidence of learning. */
export function planMiniConnectedForkLearnedDelta(receipt: Awaited<ReturnType<typeof readMiniConnectedForkBaseline>>,
  parent: SavedMiniConnectedLearnedSelection, child: SavedMiniConnectedLearnedSelection) {
  requireSameLayout(receipt.parent, parent);
  requireSameLayout(receipt.child, child);
  const base = receipt.learned;
  if (!base) throw new Error("Connected Mini learned return needs normalized evidence from the original Fork.");
  // Equal packed bytes do not identify a birth. Never report a shared slot
  // as resolved if the two authorized histories give it different evidence,
  // or if one evidence ID has been attached to two different slots.
  const bySlot = new Map<string, string>(), byEvidence = new Map<string, string>();
  for (const birth of parent.expertGrowth?.births ?? []) {
    const slot = `${birth.regionIndex}:${birth.expertIndex}`;
    bySlot.set(slot, birth.evidenceSha256);
    byEvidence.set(birth.evidenceSha256, slot);
  }
  for (const birth of child.expertGrowth?.births ?? []) {
    const slot = `${birth.regionIndex}:${birth.expertIndex}`, evidence = bySlot.get(slot), originalSlot = byEvidence.get(birth.evidenceSha256);
    if (evidence !== undefined && evidence !== birth.evidenceSha256 || originalSlot !== undefined && originalSlot !== slot)
      throw new Error(`Connected Mini learned return has conflicting expert lineage in region ${birth.regionIndex + 1}. Both brains were preserved.`);
  }
  const choose = (name: string, from: MiniConnectedLearnedRole, existing: MiniConnectedLearnedRole, original: LearnedSeal) => {
    if (from.parameterSha256 === original.parameterSha256 || from.payloadSha256 === existing.payloadSha256) return undefined;
    if (existing.payloadSha256 !== original.payloadSha256)
      throw new Error(`Connected Mini learned return conflicts with a parent change in ${name}. Both brains were preserved.`);
    return from;
  };
  const linkBank = choose("the link bank", child.linkBank, parent.linkBank, base.linkBank);
  const regionalCores = child.regions.flatMap(({ index, core }) => {
    const changed = choose(`region ${index + 1}`, core, parent.regions[index]!.core, base.regionalCores[index]!);
    return changed ? [{ index, core: changed }] : [];
  });
  return { parentRootSha256: parent.selectedRootSha256, childRootSha256: child.selectedRootSha256,
    ...(linkBank ? { linkBank } : {}), regionalCores };
}
