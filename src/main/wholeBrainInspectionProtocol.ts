import type { CortexPage } from "../shared/cortexInspection";
import type { SubstratePage } from "../shared/types";
import type { WholeBrainCatalogRecord, WholeBrainInspectionPage, WholeBrainInspectionQuery, WholeBrainSnapshotFence } from "../shared/wholeBrainInspection";
import { checkedUltraQualifiedIdentity } from "../shared/ultraQualifiedIdentity";
import { checkMiniCatalogOwnerRecord, checkedBasicCatalogSourceBinding, checkedMiniCatalogSourceBinding,
  checkedUltraCatalogSourceBinding } from "./wholeBrainCatalogPortability";
import { ultraAsciiJson } from "../shared/ultraQualifiedIdentity";
import { createHash } from "node:crypto";

type Row = Record<string, unknown>;
const SHA = /^[a-f0-9]{64}$/;
function object(value: unknown): Row { if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid whole-brain source object"); return value as Row; }
function text(value: unknown): asserts value is string { if (typeof value !== "string" || !value || value.includes("\0")) throw new Error("Invalid whole-brain source identity"); }
function label(value: unknown): void { if (typeof value !== "string" || value.includes("\0")) throw new Error("Invalid whole-brain source text"); }
function count(value: unknown): asserts value is number { if (!Number.isSafeInteger(value) || (value as number) < 0) throw new Error("Invalid whole-brain source count"); }
function finite(value: unknown): void { if (typeof value !== "number" || !Number.isFinite(value)) throw new Error("Invalid whole-brain source measurement"); }
function array(value: unknown): asserts value is unknown[] { if (!Array.isArray(value)) throw new Error("Invalid whole-brain source array"); }
function strings(value: unknown): void { array(value); value.forEach(text); }
function sha(value: unknown, nullable = false): void { if (nullable && value === null) return; if (typeof value !== "string" || SHA.exec(value)?.[0] !== value) throw new Error("Invalid whole-brain generation hash"); }
function isFalse(value: unknown): void { if (value !== false) throw new Error("Whole-brain source invents unsupported observation"); }
function sign(value: unknown): void { if (value !== -1 && value !== 0 && value !== 1) throw new Error("Invalid actual ternary sign"); }
function bool(value: unknown): void { if (typeof value !== "boolean") throw new Error("Invalid whole-brain source flag"); }
function fields(row: Row, names: readonly string[], check: (value: unknown) => void): void { for (const name of names) check(row[name]); }
function optional(row: Row, names: readonly string[], check: (value: unknown) => void): void { for (const name of names) if (row[name] !== undefined) check(row[name]); }
const ULTRA_ROLES = ["I", "II", "III", "IV", "V", "VI"];
const BASIC_ENCODING = "omni-basic-radix3-g128-f16";
const BASIC_MEMORY_FIELDS = ["memoryModulePath", "structureKey", "sourceGeneration"] as const;
function basicMemoryNamespace(row: Row): void {
  fields(row, ["memoryModulePath", "structureKey"], text); sha(row.sourceGeneration);
  if (!/^[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*$/.test(String(row.memoryModulePath))
    || !/^basic\.(?:memory\.structure|connected_memory\.[A-Za-z0-9._-]+\.structure)$/.test(String(row.structureKey)))
    throw new Error("Basic memory view escaped its actual current-MSS namespace");
}
function basicGraphAddress(kind: "owner" | "bridge", brainId: string, value: string | string[]): string {
  return kind + "-" + createHash("sha256").update(JSON.stringify([kind, brainId, value]), "utf8").digest("hex");
}
function basicSparseIdentity(item: Row, brainId: string, contact: boolean): void {
  basicMemoryNamespace(item); text(item.originalId);
  const expected = basicGraphAddress(contact ? "bridge" : "owner", brainId, contact
    ? ["basic-memory-contact", String(item.memoryModulePath), item.originalId]
    : item.memoryModulePath + "/neurons/" + item.originalId);
  if (item.id !== expected || item[contact ? "catalogBridgeId" : "catalogOwnerId"] !== expected)
    throw new Error("Basic sparse endpoint differs from its actual catalog identity");
  if (contact) {
    fields(item, ["originalSourceId", "originalTargetId"], text);
    for (const [actual, original] of [["sourceId", "originalSourceId"], ["targetId", "originalTargetId"]])
      if (item[actual!] !== basicGraphAddress("owner", brainId, item.memoryModulePath + "/neurons/" + item[original!]))
        throw new Error("Basic contact lost its original memory endpoint namespace");
  }
}
function basicBytes(logicalCount: number): { codeBits: number; codeBytes: number; scaleBytes: number } {
  count(logicalCount);
  const complete = Math.floor(logicalCount / 128), tail = logicalCount % 128;
  const bits = complete * 203 + (tail ? (3n ** BigInt(tail) - 1n).toString(2).length : 0);
  count(bits);
  return { codeBits: bits, codeBytes: Math.ceil(bits / 8), scaleBytes: Math.ceil(logicalCount / 128) * 2 };
}
function basicField(value: unknown): void {
  const row = object(value); text(row.field); array(row.shape); row.shape.forEach(count);
  array(row.logicalShape); row.logicalShape.forEach(count);
  fields(row, ["logicalCount", "groups", "codeBits", "codeBytes", "scaleBytes"], count);
  const bytes = basicBytes(row.logicalCount as number);
  const bias = String(row.field).startsWith("_basic_bias_");
  const codes = row.field === "_basic_codes" || row.field === "_basic_bias_codes";
  if ((!codes && row.field !== "_basic_scales_le" && row.field !== "_basic_bias_scales_le") || row.storageDtype !== "U8" || row.encoding !== BASIC_ENCODING ||
      row.part !== (codes ? "radix3-codes" : "scales-f16le") || row.shape.length !== 1 || row.shape[0] !== (codes ? bytes.codeBytes : bytes.scaleBytes) ||
      row.logicalShape.length !== (bias ? 1 : 2) || (row.logicalShape as number[]).reduce((a, b) => a * b, 1) !== row.logicalCount ||
      row.groups !== Math.ceil(Number(row.logicalCount) / 128) || row.codeBytes !== bytes.codeBytes || row.scaleBytes !== bytes.scaleBytes || row.codeBits !== bytes.codeBits) {
    throw new Error("Invalid actual Basic radix3/FP16 canonical field");
  }
}
function nativeBinding(value: unknown, core: unknown, memory: unknown): void {
  const binding = checkedUltraCatalogSourceBinding(value);
  for (const name of ["neural", "memory"]) {
    const pointer = object(binding[name]); fields(pointer, ["owner", "generation"], text); count(pointer.revision); sha(pointer.manifestSha256);
    if (pointer.format !== "omni-ultra-state-pointer" || pointer.version !== 1 || !/^gen-[a-f0-9]{32}$/.test(String(pointer.generation)) ||
        Object.keys(pointer).sort().join(",") !== "format,generation,manifestSha256,owner,revision,version" || pointer.manifestSha256 !== (name === "neural" ? core : memory)) throw new Error("Ultra source differs from exact child manifest");
  }
}
function memoryPointer(bindingValue: unknown, region: unknown): Row {
  const binding = object(bindingValue);
  if (binding.version === 1) { if (region !== undefined) throw new Error("Single-source memory cannot invent a connected region"); return object(binding.memory); }
  if (typeof region !== "string" || !region) throw new Error("Connected memory field omitted its actual qualified region");
  if (region === binding.rootMemoryRegionId) return object(binding.memory);
  const source = (binding.currentMemories as Row[]).find(value => value.regionId === region);
  if (!source) throw new Error("Memory field is outside actual recursive CURRENT sources");
  return object(source.memory);
}
function qualifiedMemory(row: Row): void {
  if (row.memoryRegionId === undefined) return;
  fields(row, ["memoryRegionId", "nativeMemoryOwnerId", "originalNativeVectorOwnerId", "nativeVectorId"], text);
  if (row.nativeOwnerId !== ultraAsciiJson([row.memoryRegionId, row.originalNativeVectorOwnerId])) throw new Error("Invalid exact qualified memory vector owner");
}
function nativeRegionView(lineage: Row): void {
  strings(lineage.nativeConnectedRegionPath); const path = lineage.nativeConnectedRegionPath as string[];
  if (!path.length) throw new Error("NativeRegion view omitted its actual regional address");
  let scope = path[path.length - 1]!;
  for (let index = path.length - 2; index >= 0; index -= 1) scope = ultraAsciiJson([path[index]!, scope]);
  if (lineage.nativeRegionId !== scope) throw new Error("NativeRegion view differs from its actual qualified scope");
  text(lineage.nativeRegionParentId); sha(lineage.sourceGenerationSha256);
  for (const name of ["dModel", "ideaDimensions", "vsaDimensions"]) { count(lineage[name]); if (lineage[name] === 0) throw new Error("NativeRegion geometry must be positive"); }
}

export function checkedWholeBrainInspectionQuery(value: unknown = {}): WholeBrainInspectionQuery {
  const row = object(value), allowed = ["entity", "cursor", "pageSize", "regionId", "ownerId", "catalogFacet", "cortex", "substrate"];
  if (Object.keys(row).some(key => !allowed.includes(key))) throw new Error("Whole-brain query accepts no source paths or topology authority");
  if (row.entity !== undefined && !["catalog", "cortex", "substrate"].includes(String(row.entity))) throw new Error("Invalid whole-brain facet");
  optional(row, ["cursor", "regionId", "ownerId"], text);
  if (row.catalogFacet !== undefined && !["overview", "all", "members", "owner"].includes(String(row.catalogFacet))) throw new Error("Invalid whole-brain catalog filter");
  if (row.pageSize !== undefined) { count(row.pageSize); if (row.pageSize < 1 || row.pageSize > 256) throw new Error("Whole-brain pages use 1–256 records; all records remain pageable"); }
  for (const name of ["cortex", "substrate"]) if (row[name] !== undefined) {
    const query = object(row[name]), keys = name === "cortex" ? ["entity", "moduleId", "group", "search", "row", "offset"] : ["entity", "connectedTo", "region", "search", "zoom", "membersOf", "sourceRegion", "targetRegion", "activationBand"];
    if (Object.keys(query).some(key => !keys.includes(key))) throw new Error("Whole-brain paging owns the delegated source cursor and range");
    optional(query, ["entity", "moduleId", "group", "search", "connectedTo", "region", "membersOf", "sourceRegion", "targetRegion"], label);
    optional(query, ["row", "offset"], count); optional(query, ["zoom"], finite);
    if (query.activationBand !== undefined && !["quiet", "medium", "high"].includes(String(query.activationBand))) throw new Error("Invalid exact activation-band filter");
  }
  const entity = row.entity ?? "catalog";
  if ((entity !== "catalog" && (row.catalogFacet !== undefined || row.ownerId !== undefined)) ||
      (entity !== "cortex" && row.cortex !== undefined) || (entity !== "substrate" && row.substrate !== undefined)) {
    throw new Error("Whole-brain facet controls must match the requested source entity");
  }
  return structuredClone(row) as WholeBrainInspectionQuery;
}

function catalogRecord(value: unknown): WholeBrainCatalogRecord {
  const row = object(value); fields(row, ["id", "kind", "evidence"], text);
  switch (row.kind) {
    case "region": {
      fields(row, ["label", "regionKind"], text); if (row.parentRegionId !== null) text(row.parentRegionId);
      if (!["whole-brain", "registered-role", "connected-parent", "ultra-cortical-role", "ultra-connected-region", "ultra-native-region", "basic-memory", "basic-router"].includes(String(row.regionKind))) throw new Error("Invalid whole-brain region kind");
      const lineage = object(row.lineage); optional(lineage, ["brainId", "registeredRoot", "regionId", "parentId"], text); optional(lineage, ["generationSha256"], sha);
      if (row.nativeRegionPath !== undefined) strings(row.nativeRegionPath);
      if (row.regionKind === "basic-memory" || row.regionKind === "basic-router") {
        text(row.modulePath); sha(row.sourceGeneration);
        if (row.sourceKind !== "basic-unified-mss" || row.evidence !== (row.regionKind === "basic-memory"
          ? "actual-basic-memory-structure" : "actual-basic-router-population")) throw new Error("Basic graph region lacks its actual same-MSS source");
      } else if (row.regionKind === "ultra-cortical-role") {
        text(lineage.nativeControlOwnerId);
        if (!ULTRA_ROLES.includes(String(lineage.circuitRole)) || row.evidence !== "actual-ultra-cortical-role" || row.nativeRegionPath !== undefined) throw new Error("Invalid actual Ultra cortical role");
      } else if (row.regionKind === "ultra-connected-region") {
        text(lineage.nativeRegionId); strings(lineage.parentIds); fields(lineage, ["completeSha256", "runtimeSha256", "connectedOwnershipSha256"], sha);
        if (row.evidence !== "actual-ultra-connected-ownership" || row.nativeRegionPath !== undefined) throw new Error("Invalid exact Ultra component ownership");
        if (lineage.nativeConnectedRegionPath !== undefined) nativeRegionView(lineage);
      } else if (row.regionKind === "ultra-native-region") {
        text(lineage.nativeRegionId); sha(lineage.connectedOwnershipSha256); nativeRegionView(lineage);
        if (row.evidence !== "actual-ultra-NativeRegion-view" || row.nativeRegionPath !== undefined) throw new Error("Invalid actual Ultra NativeRegion view");
      } else if (!["actual-brain-owner", "actual-trainable-role-reference", "actual-NativeRegion-identity"].includes(String(row.evidence))) throw new Error("Invalid whole-brain region evidence"); break;
    }
    case "owner":
      fields(row, ["canonicalAlias", "className"], text); array(row.packedFields);
      for (const value of row.packedFields) { const item = object(value); text(item.field); array(item.shape); item.shape.forEach(count); }
      if (row.evidence === "actual-ultra-store2-owner") { text(row.nativeOwnerId); checkedUltraQualifiedIdentity(row); qualifiedMemory(row); }
      else if (row.sourceKind === "basic-unified-mss") { sha(row.sourceGeneration); row.packedFields.forEach(basicField);
        if (row.evidence !== "actual-registered-object") throw new Error("Invalid actual Basic registered-owner evidence"); }
      else if (row.evidence !== "actual-registered-object") throw new Error("Invalid registered-owner evidence");
      if (row.canonicalAllocation !== undefined || row.storageOwnerId !== undefined || row.storageOwnerIds !== undefined) {
        isFalse(row.canonicalAllocation); text(row.storageOwnerId);
        if (row.sourceKind !== "basic-unified-mss" || row.packedFields.length !== 0 || row.storageOwnerId === row.id)
          throw new Error("Basic endpoint view cannot claim another canonical allocation");
        if (row.className === "BasicMemoryNeuron") {
          fields(row, ["originalId", "memoryModulePath", "structureKey"], text); fields(row, ["logicalStart", "logicalCount"], count);
          if (row.logicalCount === 0 || row.storageOwnerIds !== undefined) throw new Error("Basic memory endpoint lost its actual vector row");
        } else if (row.className === "BasicSpikingNeuron") {
          text(row.routerModulePath); count(row.neuronIndex); strings(row.storageOwnerIds);
          const owners = row.storageOwnerIds as string[];
          if (owners.length !== 2 || owners[0] !== row.storageOwnerId
            || owners[0] === owners[1]) throw new Error("Basic router endpoint lost its two actual projection owners");
        } else throw new Error("Unknown actual Basic derived endpoint type");
      }
      break;
    case "alias":
      fields(row, ["alias", "ownerId"], text); if (row.evidence !== "same-actual-registered-object") throw new Error("Invalid shared alias evidence"); break;
    case "membership":
      fields(row, ["regionId", "ownerId"], text); if (row.evidence !== "actual-registered-containment-not-semantic-neuron-overlap") throw new Error("Invalid membership evidence"); break;
    case "bridge":
      fields(row, ["sourceRegionId", "targetRegionId", "ownerId"], text);
      if (row.exchange === "basic-memory-contact" || row.exchange === "basic-router-contact") {
        sign(row.plainTrit); sha(row.sourceGeneration); count(row.logicalStart);
        if (row.sourceKind !== "basic-unified-mss" || row.endpointKind !== "owner" || row.logicalCount !== 1
          || row.evidence !== "actual-basic-plain-contact") throw new Error("Basic contact lacks its actual same-MSS allocated lane");
        if (row.exchange === "basic-memory-contact") fields(row, ["originalId", "memoryModulePath", "structureKey"], text);
        else { text(row.routerModulePath); fields(row, ["sourceNeuron", "targetNeuron"], count);
          if (row.plainTrit === 0) throw new Error("Dormant Basic router padding cannot claim an active contact"); }
      } else if (row.endpointKind !== undefined || row.plainTrit !== undefined) {
        throw new Error("Only a real Basic contact can use owner endpoints or stored trits");
      } else if (row.exchange === "ultra-role-projection") { if (row.evidence !== "actual-ultra-cortical-role-projection") throw new Error("Invalid actual Ultra cortical projection"); }
      else if (row.exchange === "ultra-region-projection") {
        fields(row, ["nativeProjectionOwnerId", "nativeProjectionSlot"], text); sha(row.sourceManifestSha256); strings(row.nativeConnectedRegionPath);
        let address: unknown; try { address = JSON.parse(String(row.nativeProjectionOwnerId)); } catch { throw new Error("Invalid qualified Ultra exchange owner"); }
        if (!Array.isArray(address) || address.length !== 2 || address.some(value => typeof value !== "string" || !value) || ultraAsciiJson(address) !== row.nativeProjectionOwnerId ||
            !/^r\d+_to_r\d+$/.test(String(row.nativeProjectionSlot)) || !["workspace", "cortical", "argument"].includes(String(row.nativeExchangeKind)) || row.evidence !== "actual-ultra-RegionExchange-view") throw new Error("Invalid actual Ultra regional projection");
      }
      else if (!["workspace_exchange", "cortical_exchange", "argument_transition_exchange"].includes(String(row.exchange)) || row.evidence !== "actual-RegionExchange-registration") throw new Error("Invalid registered bridge");
      isFalse(row.learnedNonzeroObserved); isFalse(row.firingObserved); break;
    case "inspection":
      fields(row, ["ownerId", "moduleId"], text);
      if (row.role === "ultra-neural" || row.role === "ultra-memory") {
        text(row.nativeOwnerId); sha(row.sourceManifestSha256);
        checkedUltraQualifiedIdentity(row);
        qualifiedMemory(row);
        if (!["projection", "recurrence", "cortical-control", "memory-vector"].includes(String(row.sourceKind)) || !["weight", "bias", "control"].includes(String(row.field)) ||
            (row.field === "control") !== (row.sourceKind === "cortical-control") || row.tensorKey !== undefined || row.evidence !== "actual-ultra-store2-owner") throw new Error("Invalid exact native26 owner binding");
        if (row.role === "ultra-memory") { text(row.nativeVectorId); if (row.sourceKind !== "memory-vector" || row.field !== "weight" || row.sourceComponent !== "memory") throw new Error("Memory vector field lacks its actual memory source"); }
        else if (row.sourceKind === "memory-vector" || row.sourceComponent !== "neural") throw new Error("Native neural field differs from its actual child source");
      } else if (row.sourceKind === "basic-unified-mss") {
        text(row.tensorKey); sha(row.sourceGeneration);
        if (row.field === "basic-memory-structure") {
          text(row.memoryModulePath);
          if (row.role !== "plasticity" || !/^basic\.(?:memory\.structure|connected_memory\.[A-Za-z0-9._-]+\.structure)$/.test(row.tensorKey))
            throw new Error("Basic memory topology is not its actual saved structure namespace");
        } else if (!["core", "plasticity"].includes(String(row.role)) || !["weight-radix3-codes", "weight-scales-f16le", "bias-radix3-codes", "bias-scales-f16le"].includes(String(row.field)))
          throw new Error("Invalid exact Basic code/scale inspection field");
        if (
            row.moduleId !== row.tensorKey || row.evidence !== "actual-save-role-and-registered-buffer-key") throw new Error("Invalid exact Basic code/scale inspection binding");
      } else { text(row.tensorKey);
        if (!["core", "plasticity"].includes(String(row.role)) || !["weight", "bias"].includes(String(row.field)) || row.moduleId !== row.tensorKey || row.evidence !== "actual-save-role-and-registered-buffer-key") throw new Error("Invalid exact owner inspection binding"); } break;
    default: throw new Error("Unknown whole-brain source record kind");
  }
  return structuredClone(row) as unknown as WholeBrainCatalogRecord;
}

function corticalModule(value: unknown): void {
  const row = object(value); fields(row, ["id", "module", "group", "layout", "shapeEvidence"], text);
  fields(row, ["rows", "packedColumns", "packedBytes"], count);
  if (row.columns !== null) count(row.columns); if (row.logicalParameters !== null) count(row.logicalParameters);
  if (row.logicalShape !== null) { array(row.logicalShape); row.logicalShape.forEach(count); }
  if (row.role === "ultra-neural" || row.role === "ultra-memory") {
    text(row.nativeOwnerId); sha(row.sourceManifestSha256);
    checkedUltraQualifiedIdentity(row);
    qualifiedMemory(row);
    if (!["projection", "recurrence", "cortical-control", "memory-vector"].includes(String(row.sourceKind)) || !["weight", "bias", "control"].includes(String(row.field))) throw new Error("Invalid native cortical owner role");
    if (row.role === "ultra-memory") { text(row.nativeVectorId); count(row.updateCount); if (row.sourceKind !== "memory-vector" || row.sourceComponent !== "memory" || row.field !== "weight") throw new Error("Invalid actual memory vector parameter field"); }
    else if (row.sourceComponent !== "neural" || row.sourceKind === "memory-vector") throw new Error("Invalid actual neural parameter source");
    if (row.field === "control") {
      text(row.controlFamily); count(row.controlValues);
      if (row.sourceKind !== "cortical-control" || row.encoding !== "signed26-neuron-control" || !ULTRA_ROLES.includes(String(row.circuitRole)) || row.strengthLevels !== null || row.storageKind !== "neuron-control") throw new Error("Neuron controls cannot masquerade as synapses");
    } else if (row.sourceKind === "cortical-control" || row.encoding !== "sign2-strength5-resistance4" || row.strengthLevels !== 26) throw new Error("Ultra contacts require exact native26 encoding");
  } else if (row.encoding === BASIC_ENCODING) {
    fields(row, ["codeBytes", "scaleBytes", "allocatedRows", "allocatedColumns", "allocatedLogicalParameters"], count);
    const bytes = basicBytes(row.allocatedLogicalParameters as number);
    if (row.role !== "core" || !["weight", "bias"].includes(String(row.field)) || row.storageKind !== "basic-projection" ||
        row.packedColumns !== 0 || row.codeBytes !== bytes.codeBytes || row.scaleBytes !== bytes.scaleBytes || row.packedBytes !== bytes.codeBytes + bytes.scaleBytes ||
        Number(row.allocatedRows) * Number(row.allocatedColumns) !== row.allocatedLogicalParameters || row.logicalParameters !== Number(row.rows) * Number(row.columns) ||
        Number(row.rows) > Number(row.allocatedRows) || Number(row.columns) > Number(row.allocatedColumns) || row.strengthLevels !== undefined ||
        row.sourceKind !== undefined && !["memory-vector", "memory-contact"].includes(String(row.sourceKind))) throw new Error("Invalid Basic logical matrix/used-tile geometry");
    if (row.rowAddressing !== undefined) {
      basicMemoryNamespace(row);
      const vector = row.sourceKind === "memory-vector", offsets = vector ? row.usedRowOffsets : row.usedColumnOffsets;
      array(offsets); offsets.forEach(count);
      const limit = Number(vector ? row.allocatedRows : row.allocatedColumns), used = Number(vector ? row.rows : row.columns);
      const ordinals = vector ? row.logicalRowOrdinals : row.logicalContactOrdinals;
      array(ordinals); ordinals.forEach(count);
      if (row.rowAddressing !== "stored-used-address-order" || !["memory-vector", "memory-contact"].includes(String(row.sourceKind))
        || limit !== (vector ? 64 : 128) || offsets.length !== used || ordinals.length !== used
        || offsets.some((value, index) => Number(value) >= limit || index > 0 && Number(value) <= Number(offsets[index - 1]))
        || vector && row.usedColumnOffsets !== undefined || !vector && (row.usedRowOffsets !== undefined || row.rows !== 1))
        throw new Error("Basic used-tile addressing includes padding or reordered physical offsets");
    } else if (BASIC_MEMORY_FIELDS.some(key => row[key] !== undefined) || row.usedRowOffsets !== undefined || row.usedColumnOffsets !== undefined)
      throw new Error("Basic memory address fields lack their actual used-address convention");
  } else if (!["core", "plasticity"].includes(String(row.role)) || !["weight", "bias"].includes(String(row.field))) throw new Error("Invalid cortical owner role");
  isFalse(row.activationObserved); if (row.activation !== null) throw new Error("Committed cortical module has no live activation");
  optional(row, ["connectionStateBytes", "structuralBytes"], count); optional(row, ["activityOwner"], text);
  if (row.parameterSemantics !== undefined) {
    if (row.encoding !== BASIC_ENCODING || !["rms-gain-offset", "scalar-digit", "bias"].includes(String(row.parameterSemantics))) throw new Error("Invalid Basic actual composite parameter meaning");
    text(row.registeredView);
  }
}

function cortex(value: unknown, brainId: string): CortexPage {
  const row = object(value); if (row.brainId !== brainId || !["committed-packed-native-cortex", "committed-ultra-store2-cortex", "committed-basic-native-cortex"].includes(String(row.source))) throw new Error("Cortical source owner differs");
  const native = row.source === "committed-ultra-store2-cortex";
  const basic = row.source === "committed-basic-native-cortex";
  sha(row.revision); fields(row, ["total", "offset", "returned", "moduleCount", "packedBytes", "logicalParameters"], count); bool(row.hasMore);
  bool(row.logicalInventoryComplete); strings(row.groups); array(row.records);
  if (row.selectedModule !== null) { corticalModule(row.selectedModule); if (["ultra-neural", "ultra-memory"].includes(String(object(row.selectedModule).role)) !== native) throw new Error("Selected cortical field differs from source encoding"); }
  if (row.selectedModule !== null && (object(row.selectedModule).encoding === BASIC_ENCODING) !== basic) throw new Error("Basic cortical source has another selected encoding");
  const activity = object(row.activity); isFalse(activity.observed); text(activity.reason);
  for (const value of row.records) {
    const item = object(value);
    if (row.entity === "modules") { corticalModule(item); if (["ultra-neural", "ultra-memory"].includes(String(item.role)) !== native) throw new Error("Cortical module does not match source encoding");
      if ((item.encoding === BASIC_ENCODING) !== basic) throw new Error("Basic cortical module has another encoding"); }
    else if (row.entity === "rows") { count(item.row); if (item.columns !== null) count(item.columns); isFalse(item.activationObserved); }
    else if (row.entity === "elements") { fields(item, ["row", "column"], count); isFalse(item.activationObserved);
      if (item.encoding === "signed26-neuron-control") {
        const selected = object(row.selectedModule);
        if (!native || selected.field !== "control" || !Number.isInteger(item.code) || Math.abs(item.code as number) > 26 || !Number.isInteger(item.remainder) || Math.abs(item.remainder as number) > 4095 ||
            item.value !== undefined || item.strength !== undefined || item.resistance !== undefined || item.controlFamily !== selected.controlFamily || item.circuitRole !== selected.circuitRole) throw new Error("Invalid actual Ultra neuron control code");
      } else sign(item.value); }
    else if (row.entity === "links") {
      text(item.moduleId); fields(item, ["sourceIndex", "targetIndex"], count);
      if (!["tensor-column", "constant-one"].includes(String(item.sourceAxis)) || !["tensor-row", "output-row"].includes(String(item.targetAxis))) throw new Error("Invalid exact tensor axis");
      text(item.relationship); isFalse(item.semanticExplanationVerified); optional(item, ["value"], sign);
    } else if (row.entity === "boundaries") { fields(item, ["position", "tokenId", "embeddingRow", "languageHeadRow"], count); text(item.kind); isFalse(item.firingObserved); }
    else throw new Error("Invalid cortical facet");
    optional(item, ["strength", "resistance", "sharedScale", "effectiveContribution", "effectiveGain"], finite); optional(item, ["isRepeatedContact"], bool); optional(item, ["ordinal", "slot"], count);
    optional(item, ["sourceNeuronId", "targetNeuronId", "nativeContactId", "nativeVectorId"], text);
    optional(item, ["originalNativeVectorId", "originalNativeContactId", "originalSourceNeuronId", "originalTargetNeuronId"], text);
    optional(item, ["physicalRow", "physicalColumn", "physicalLane", "sourceOffset"], count);
    if (item.catalogBridgeId !== undefined) {
      const selected = object(row.selectedModule);
      if (!basic || selected.sourceKind !== "memory-contact") throw new Error("Only actual Basic memory contacts share catalog bridge identities");
      basicMemoryNamespace(selected);
      fields(item, ["originalNativeContactId", "originalSourceNeuronId", "originalTargetNeuronId"], text);
      if (item.catalogBridgeId !== item.nativeContactId || item.nativeContactId !== basicGraphAddress("bridge", brainId,
        ["basic-memory-contact", String(selected.memoryModulePath), String(item.originalNativeContactId)]))
        throw new Error("Basic cortical contact differs from its actual catalog identity");
      for (const [actual, original] of [["sourceNeuronId", "originalSourceNeuronId"], ["targetNeuronId", "originalTargetNeuronId"]])
        if (item[actual!] !== basicGraphAddress("owner", brainId, selected.memoryModulePath + "/neurons/" + item[original!]))
          throw new Error("Basic cortical contact changed its original endpoint namespace");
    }
    if (basic && row.entity !== "modules" && row.entity !== "boundaries") {
      const selected = object(row.selectedModule);
      if (selected.rowAddressing === "stored-used-address-order") {
        const vector = selected.sourceKind === "memory-vector", logicalRow = row.entity === "links" ? item.targetIndex : item.row;
        count(logicalRow);
        const physicalRow = vector ? (selected.usedRowOffsets as number[])[logicalRow] : logicalRow;
        if (physicalRow === undefined || (vector || row.entity !== "rows") && item.physicalRow !== physicalRow)
          throw new Error("Basic row is not its actual used physical address");
        if (vector) {
          const mapped = row.entity === "rows" ? item : selected;
          if (mapped.logicalRow !== (selected.logicalRowOrdinals as number[])[logicalRow])
            throw new Error("Basic vector lost its original structural row ordinal");
          if (row.entity === "rows" && item.sourceOffset !== physicalRow * Number(selected.allocatedColumns))
            throw new Error("Basic vector row lost its actual canonical trit offset");
        }
        if (row.entity !== "rows") {
          const column = row.entity === "links" ? item.sourceIndex : item.column; count(column);
          const physicalColumn = vector ? column : (selected.usedColumnOffsets as number[])[column];
          if (physicalColumn === undefined || item.physicalColumn !== physicalColumn
            || item.sourceOffset !== physicalRow * Number(selected.allocatedColumns) + physicalColumn)
            throw new Error("Basic contact is not its actual used canonical trit offset");
          if (!vector && item.physicalLane !== Number(selected.memoryTile) * 128 + physicalColumn)
            throw new Error("Basic contact lost its actual sparse lane");
          if (!vector && item.ordinal !== (selected.logicalContactOrdinals as number[])[column])
            throw new Error("Basic contact lost its original structural contact ordinal");
        }
      } else if (["physicalRow", "physicalColumn", "physicalLane", "sourceOffset"].some(key => item[key] !== undefined))
        throw new Error("Physical offsets require an actual Basic used-tile mapping");
    }
    if (basic && (row.entity === "elements" || row.entity === "links") && (!(Number(item.sharedScale) > 0) ||
        item.strength !== undefined || item.resistance !== undefined || item.strengthLevels !== undefined || item.isRepeatedContact !== false ||
        item.effectiveContribution !== Number(item.value) * Number(item.sharedScale))) throw new Error("Basic contact is not its plain trit times shared FP16 scale");
    if (basic && item.effectiveGain !== undefined && (object(row.selectedModule).parameterSemantics !== "rms-gain-offset" || item.effectiveGain !== 1 + Number(item.effectiveContribution))) throw new Error("Basic RMS offset differs from its actual identity-plus-offset gain");
    if (native && (row.entity === "links" || row.entity === "elements") && item.encoding !== "signed26-neuron-control") {
      if (!Number.isInteger(item.strength) || (item.strength as number) < 1 || (item.strength as number) > 26 || item.strengthLevels !== 26 || !Number.isInteger(item.resistance) || (item.resistance as number) < 0 || (item.resistance as number) > 15 || item.effectiveContribution !== Number(item.value) * Number(item.strength)) throw new Error("Invalid selected Ultra sign2/strength5/resistance4 contact");
    }
  }
  if (row.memoryEndpoints !== undefined) {
    if (!basic) throw new Error("Only an exact Basic used-tile viewport can attach original sparse endpoints");
    const endpoints = object(row.memoryEndpoints); substrate(endpoints, brainId);
    if (endpoints.revision !== row.revision || endpoints.source !== "committed-basic-native-substrate") throw new Error("Basic cortical endpoints have another committed source");
    const neurons = new Set((endpoints.neurons as Row[]).map(item => item.id));
    if (object(row.selectedModule).nativeVectorId !== undefined && !neurons.has(object(row.selectedModule).nativeVectorId))
      throw new Error("Basic selected vector omitted its actual sparse endpoint");
    for (const value of row.records) { const item = object(value);
      for (const field of ["sourceNeuronId", "targetNeuronId", "nativeVectorId"]) if (item[field] !== undefined && !neurons.has(item[field])) throw new Error("Basic cortical row/contact omitted its actual sparse endpoint"); }
    array(endpoints.sparseAliases);
    for (const value of endpoints.sparseAliases) { const item = object(value); fields(item, ["assemblyId", "neuronId"], text);
      if (item.evidence !== "actual-shared-Basic-vector-row" || item.assemblyId !== item.neuronId || !neurons.has(item.neuronId) ||
          !(endpoints.assemblies as Row[]).some(row => row.id === item.assemblyId)) throw new Error("Invalid Basic cortical shared vector alias"); }
  }
  if (row.returned !== row.records.length) throw new Error("Cortical returned count differs");
  return structuredClone(row) as unknown as CortexPage;
}

function substrate(value: unknown, brainId: string): SubstratePage {
  const row = object(value); if (row.brainId !== brainId) throw new Error("Substrate source owner differs");
  const basic = row.source === "committed-basic-native-substrate";
  sha(row.revision); text(row.queriedAt); finite(row.zoom); count(row.matched); bool(row.hasMore);
  const totals = object(row.totals); fields(totals, ["neurons", "assemblies", "synapses"], count);
  for (const kind of ["neurons", "assemblies", "synapses", "clusters", "clusterAnchors"] as const) {
    const values = row[kind] ?? (kind === "clusterAnchors" ? [] : undefined);
    array(values); for (const value of values) {
      const item = object(value); text(item.id);
      if (basic && ["neurons", "assemblies", "synapses"].includes(kind)
        && [...BASIC_MEMORY_FIELDS, "catalogOwnerId", "catalogBridgeId"].some(key => item[key] !== undefined))
        basicSparseIdentity(item, brainId, kind === "synapses");
      if (kind === "neurons") { fields(item, ["label", "region"], label); fields(item, ["activation", "importance", "uncertainty"], finite); count(item.exposures); strings(item.aliases); }
      else if (kind === "assemblies") { label(item.label); if (item.region !== "assembly") throw new Error("Invalid assembly identity");
        strings(item.neuronIds); strings(item.childAssemblyIds); text(item.kind); label(item.source); fields(item, ["confidence", "importance"], finite); count(item.rehearsals); bool(item.retainsSourceText); optional(item, ["relationshipsPaged", "activationObserved"], bool); optional(item, ["neuronCount", "childAssemblyCount"], count); }
      else if (kind === "synapses") { fields(item, ["sourceId", "targetId", "kind"], text); sign(item.effectiveWeight);
        if (basic) { finite(item.sharedScale); finite(item.effectiveContribution);
          if (item.encoding !== BASIC_ENCODING || !(Number(item.sharedScale) > 0) || item.connectionStrength !== undefined || item.resistance !== undefined ||
              ["eligibility", "plasticity", "stability"].some(field => item[field] !== undefined) || item.effectiveContribution !== Number(item.effectiveWeight) * Number(item.sharedScale)) throw new Error("Invalid plain Basic sparse contact");
        } else fields(item, ["eligibility", "plasticity", "stability"], finite);
        count(item.uses); optional(item, ["connectionStrength", "effectiveContribution"], finite); }
      else { text(item.label); if (!["region", "activation-band", "pathway"].includes(String(item.kind))) throw new Error("Invalid aggregate kind");
        fields(item, ["count", "activeCount"], count); fields(item, ["meanActivation", "maxActivation"], finite); const weights = object(item.effectiveWeights); fields(weights, ["negative", "zero", "positive"], count);
        if ((item.activeCount as number) > (item.count as number)) throw new Error("Aggregate activity exceeds actual count");
        if (item.kind === "pathway") { fields(item, ["sourceRegion", "targetRegion"], text);
          if ((weights.negative as number) + (weights.zero as number) + (weights.positive as number) !== item.count) throw new Error("Aggregate sign counts differ from contact count");
        } else text(item.region);
        if (item.kind === "activation-band" && !["quiet", "medium", "high"].includes(String(item.activationBand))) throw new Error("Aggregate activation group omitted its actual band");
        if (kind === "clusterAnchors" && item.kind !== "region") throw new Error("Aggregate endpoint anchor must be an actual region total"); }
    }
  }
  if (row.membershipPage !== undefined) {
    const membership = object(row.membershipPage); text(membership.assemblyId);
    fields(membership, ["total", "offset", "returned"], count); array(membership.members);
    if (membership.returned !== membership.members.length || (membership.offset as number) + (membership.returned as number) > (membership.total as number) || row.matched !== membership.total) throw new Error("Assembly member coverage differs");
    const known = new Set<string>(); let previousKind = "", previousOrdinal = -1;
    for (const value of membership.members) { const member = object(value); fields(member, ["assemblyId", "memberId"], text); count(member.ordinal);
      if (member.assemblyId !== membership.assemblyId || !["neuron", "assembly"].includes(String(member.memberKind))) throw new Error("Assembly member identity differs");
      const memberKey = `${member.memberKind}:${member.ordinal}`;
      if (known.has(memberKey) || previousKind === "assembly" && member.memberKind === "neuron" || previousKind === member.memberKind && (member.ordinal as number) <= previousOrdinal) throw new Error("Assembly member ordinals are not the actual ordered page");
      known.add(memberKey); previousKind = member.memberKind as string; previousOrdinal = member.ordinal;
      const parent = (row.assemblies as Array<Row>).find(item => item.id === membership.assemblyId);
      if (!parent || !(parent[member.memberKind === "neuron" ? "neuronIds" : "childAssemblyIds"] as unknown[]).includes(member.memberId)) throw new Error("Assembly member page has no actual parent relationship");
      const neuronCount = parent.neuronCount, childCount = parent.childAssemblyCount;
      count(neuronCount); count(childCount);
      if (neuronCount + childCount !== membership.total || member.ordinal >= (member.memberKind === "neuron" ? neuronCount : childCount)) throw new Error("Assembly member ordinal exceeds its actual source array");
    }
  }
  if (row.pathwayFilter !== undefined) fields(object(row.pathwayFilter), ["sourceRegion", "targetRegion"], text);
  if (row.activationBand !== undefined && !["quiet", "medium", "high"].includes(String(row.activationBand))) throw new Error("Invalid source activation band");
  return structuredClone(row) as unknown as SubstratePage;
}

function samePath(left: readonly string[], right: readonly string[]): boolean {
  return left.length === right.length && left.every((value, index) => value === right[index]);
}

export function checkedWholeBrainInspectionPage(
  value: unknown,
  brainId: string,
  requestedQuery: WholeBrainInspectionQuery
): WholeBrainInspectionPage {
  const row = object(value);
  const requestedEntity = requestedQuery.entity ?? "catalog";
  if (row.format !== "omni-whole-brain-inspection" || row.version !== 1 || row.brainId !== brainId || row.entity !== requestedEntity) throw new Error("Invalid whole-brain page identity");
  const snapshot = object(row.snapshot); if (snapshot.brainId !== brainId) throw new Error("Whole-brain snapshot owner differs");
  fields(snapshot, ["metadataSha256", "coreGeneration", "substrateGeneration", "attentionOverlaySha256"], sha);
  fields(snapshot, ["connectedDescriptorSha256", "connectedGraphStatesSha256", "catalogSha256"], value => sha(value, true));
  if (snapshot.nativeSource !== undefined) nativeBinding(snapshot.nativeSource, snapshot.coreGeneration, snapshot.substrateGeneration);
  if (snapshot.basicSource !== undefined) {
    const basic = checkedBasicCatalogSourceBinding(snapshot.basicSource);
    if (snapshot.nativeSource !== undefined || basic.stateGeneration !== snapshot.coreGeneration || basic.stateGeneration !== snapshot.substrateGeneration) throw new Error("Basic graph requires one exact unified MSS generation");
  }
  const mini = snapshot.miniSource === undefined ? undefined : checkedMiniCatalogSourceBinding(snapshot.miniSource);
  if (mini && (snapshot.nativeSource !== undefined || snapshot.basicSource !== undefined ||
      snapshot.coreGeneration !== mini.generationSha256 || snapshot.substrateGeneration !== mini.generationSha256 ||
      snapshot.connectedDescriptorSha256 !== null || snapshot.connectedGraphStatesSha256 !== null))
    throw new Error("Mini catalog requires one exact solo native MSS generation.");
  if (mini && requestedEntity !== "catalog") throw new Error("Mini catalog does not grant legacy tensor or sparse inspection.");
  const scope = object(row.scope); fields(scope, ["id", "sourceBrainId"], text); strings(scope.nativeRegionPath);
  const catalog = object(row.catalog); bool(catalog.available); text(catalog.reason); fields(catalog, ["records", "shards"], count);
  array(row.records); const records = row.records.map(catalogRecord);
  array(row.anchors); const anchors = row.anchors.map(catalogRecord);
  for (const record of [...records, ...anchors]) {
    checkMiniCatalogOwnerRecord(record as unknown as Row, mini?.generationSha256);
    if (mini && (record.kind === "bridge" || record.kind === "inspection" ||
        record.kind === "region" && !["whole-brain", "registered-role"].includes(record.regionKind)))
      throw new Error("Mini solo catalog does not grant connected or legacy tensor authority.");
    if ((record.kind === "inspection" || record.kind === "owner" || record.kind === "region" || record.kind === "bridge") && record.sourceKind === "basic-unified-mss" &&
        (snapshot.basicSource === undefined || record.sourceGeneration !== snapshot.coreGeneration)) throw new Error("Basic owner/binding differs from selected unified MSS");
    const nativeRecord = record.kind === "inspection" && ["ultra-neural", "ultra-memory"].includes(record.role) || record.kind === "region" && ["ultra-cortical-role", "ultra-connected-region", "ultra-native-region"].includes(record.regionKind) || record.kind === "owner" && record.evidence === "actual-ultra-store2-owner" || record.kind === "bridge" && ["ultra-role-projection", "ultra-region-projection"].includes(record.exchange);
    if (nativeRecord && snapshot.nativeSource === undefined) throw new Error("Native catalog records lack an exact native source binding");
    if (record.kind === "bridge" && record.exchange === "ultra-region-projection" && record.sourceManifestSha256 !== snapshot.coreGeneration) throw new Error("Native exchange is not bound to the selected neural manifest");
    if (record.kind === "inspection" && ["ultra-neural", "ultra-memory"].includes(record.role)) {
      const source = record.sourceComponent === "memory" ? memoryPointer(snapshot.nativeSource, record.memoryRegionId) : object(object(snapshot.nativeSource).neural);
      if (source.manifestSha256 !== record.sourceManifestSha256 || record.nativeMemoryOwnerId !== undefined && source.owner !== record.nativeMemoryOwnerId) throw new Error("Native inspection field is not bound to the selected child manifest");
    }
  }
  if (requestedEntity !== "catalog" && records.length) throw new Error("Delegated whole-brain facets cannot inject catalog records");
  const hasCortex = row.cortex !== null, hasSubstrate = row.substrate !== null;
  if (hasCortex !== (requestedEntity === "cortex") || hasSubstrate !== (requestedEntity === "substrate")) {
    throw new Error("Whole-brain response payload does not match its requested facet");
  }
  const selectedRegion = requestedQuery.regionId === undefined ? undefined : [...records, ...anchors]
    .find((record): record is Extract<WholeBrainCatalogRecord, { kind: "region" }> =>
      record.kind === "region" && record.id === requestedQuery.regionId);
  if (requestedQuery.regionId !== undefined && !selectedRegion) {
    throw new Error("Whole-brain response omitted its exact selected region anchor");
  }
  if (requestedQuery.ownerId !== undefined && ![...records, ...anchors].some(record =>
    record.kind === "owner" && record.id === requestedQuery.ownerId)) {
    throw new Error("Whole-brain response omitted its exact selected owner anchor");
  }
  const regionPath = selectedRegion?.nativeRegionPath ?? [];
  if (requestedEntity === "substrate" && regionPath.length) {
    if (scope.id !== selectedRegion!.id || selectedRegion!.regionKind !== "connected-parent" ||
        selectedRegion!.lineage.parentId !== scope.sourceBrainId || !samePath(scope.nativeRegionPath as string[], regionPath)) {
      throw new Error("Connected substrate scope differs from its actual selected region lineage");
    }
  } else if (scope.id !== "root" || scope.sourceBrainId !== brainId ||
      !samePath(scope.nativeRegionPath as string[], requestedEntity === "catalog" ? regionPath : [])) {
    throw new Error("Whole-brain root scope differs from its requested owner and region");
  }
  if (requestedQuery.regionId === undefined && (scope.id !== "root" || scope.sourceBrainId !== brainId || (scope.nativeRegionPath as string[]).length)) {
    throw new Error("Unscoped whole-brain response claims a foreign region");
  }
  bool(row.hasMore); if (row.nextCursor !== null) text(row.nextCursor);
  if (row.hasMore !== (row.nextCursor !== null)) throw new Error("Whole-brain cursor/coverage disagree");
  const evidence = object(row.evidence);
  if (evidence.topology !== "registered-ownership-and-explicit-regional-bridges" || evidence.snapshotConsistent !== true) throw new Error("Whole-brain topology evidence differs");
  fields(evidence, ["semanticAxisMapping", "tokenNeuronEquivalence", "liveActivityJoined"], isFalse); strings(evidence.unavailable);
  const sparseAliases = row.sparseAliases ?? []; array(sparseAliases);
  const checkedCortex = row.cortex === null ? null : cortex(row.cortex, scope.sourceBrainId as string);
  if (checkedCortex && (checkedCortex.source === "committed-ultra-store2-cortex") !== (snapshot.nativeSource !== undefined)) throw new Error("Cortex encoding differs from current snapshot source");
  if (checkedCortex && (checkedCortex.source === "committed-basic-native-cortex") !== (snapshot.basicSource !== undefined)) throw new Error("Basic cortex encoding differs from selected MSS binding");
  if (checkedCortex?.source === "committed-basic-native-cortex") {
    const modules = checkedCortex.entity === "modules" ? checkedCortex.records : checkedCortex.selectedModule ? [checkedCortex.selectedModule] : [];
    for (const value of modules) {
      const module = value as unknown as Row;
      if (module.sourceGeneration !== undefined && module.sourceGeneration !== snapshot.coreGeneration)
        throw new Error("Basic used memory tile differs from the selected unified MSS");
    }
    if (checkedCortex.memoryEndpoints) for (const name of ["neurons", "assemblies", "synapses"] as const)
      for (const value of checkedCortex.memoryEndpoints[name]) {
        const item = value as unknown as Row;
        if (snapshot.connectedDescriptorSha256 !== null) basicSparseIdentity(item, brainId, name === "synapses");
        if (item.sourceGeneration !== undefined && item.sourceGeneration !== snapshot.coreGeneration)
          throw new Error("Basic cortical endpoint differs from selected unified MSS");
      }
    if (snapshot.connectedDescriptorSha256 !== null && checkedCortex.selectedModule?.sourceKind === "memory-vector") {
      const selected = checkedCortex.selectedModule;
      const vectors = checkedCortex.entity === "rows" ? checkedCortex.records
        : ["links", "elements"].includes(checkedCortex.entity) ? [selected] : [];
      for (const value of vectors) {
        const item = value as unknown as Row; fields(item, ["originalNativeVectorId", "nativeVectorId"], text);
        if (item.nativeVectorId !== basicGraphAddress("owner", brainId, selected.memoryModulePath + "/neurons/" + item.originalNativeVectorId))
          throw new Error("Basic vector lost its original catalog endpoint identity");
      }
    }
  }
  if (checkedCortex?.source === "committed-ultra-store2-cortex") {
    const modules = checkedCortex.entity === "modules" ? checkedCortex.records : checkedCortex.selectedModule ? [checkedCortex.selectedModule] : [];
    for (const module of modules as import("../shared/cortexInspection").CortexModule[]) {
      const source = module.sourceComponent === "memory" ? memoryPointer(snapshot.nativeSource, module.memoryRegionId) : object(object(snapshot.nativeSource).neural);
      if (source.manifestSha256 !== module.sourceManifestSha256 || module.nativeMemoryOwnerId !== undefined && source.owner !== module.nativeMemoryOwnerId) throw new Error("Native parameter field differs from its exact selected child manifest");
    }
  }
  const checkedSubstrate = row.substrate === null ? null : substrate(row.substrate, scope.sourceBrainId as string);
  if (checkedSubstrate && snapshot.basicSource !== undefined) {
    const basic = object(row.substrate), integrity = object(basic.integrity);
    if (basic.source !== "committed-basic-native-substrate" || integrity.generationManifestVerified !== true || integrity.selectedRangesVerified !== true || integrity.wholeRolePayloadScanned !== false) throw new Error("Basic sparse memory lacks its selected original stream proof boundary");
    for (const name of ["neurons", "assemblies", "synapses"] as const) for (const value of checkedSubstrate[name]) {
      const item = value as unknown as Row;
      if (snapshot.connectedDescriptorSha256 !== null) basicSparseIdentity(item, brainId, name === "synapses");
      if (item.sourceGeneration !== undefined && item.sourceGeneration !== snapshot.coreGeneration)
        throw new Error("Basic sparse endpoint differs from selected unified MSS");
    }
  }
  if (checkedSubstrate && snapshot.nativeSource !== undefined) {
    const native = object(row.substrate);
    if (native.source !== "committed-ultra-store2-substrate" || object(native.integrity).generationManifestVerified !== true || object(native.integrity).selectedRangesVerified !== true || object(native.integrity).wholeRolePayloadScanned !== false) throw new Error("Ultra substrate lacks its exact selected-range proof boundary");
    for (const contact of native.synapses as Row[]) {
      if (!Number.isInteger(contact.connectionStrength) || (contact.connectionStrength as number) < 1 || (contact.connectionStrength as number) > 26 || contact.strengthLevels !== 26 || !Number.isInteger(contact.resistance) || (contact.resistance as number) < 0 || (contact.resistance as number) > 15 || contact.effectiveContribution !== Number(contact.effectiveWeight) * Number(contact.connectionStrength)) throw new Error("Invalid exact native26 substrate contact");
    }
    if (object(snapshot.nativeSource).version === 2) for (const name of ["neurons", "assemblies", "synapses"]) for (const record of native[name] as Row[]) {
      fields(record, ["originalId", "memoryRegionId"], text); sha(record.sourceManifestSha256);
      if (memoryPointer(snapshot.nativeSource, record.memoryRegionId).manifestSha256 !== record.sourceManifestSha256) throw new Error("Memory record differs from its actual qualified CURRENT source");
    }
  }
  if (requestedQuery.cortex?.entity !== undefined && checkedCortex?.entity !== requestedQuery.cortex.entity) throw new Error("Cortical source facet differs from the explicit request");
  if (requestedQuery.cortex?.moduleId !== undefined && checkedCortex?.selectedModule?.id !== requestedQuery.cortex.moduleId) throw new Error("Cortical selected matrix differs from the explicit request");
  if (requestedQuery.substrate?.entity !== undefined && checkedSubstrate?.entity !== requestedQuery.substrate.entity) throw new Error("Sparse source facet differs from the explicit request");
  if (requestedQuery.substrate?.membersOf !== undefined && checkedSubstrate?.membershipPage?.assemblyId !== requestedQuery.substrate.membersOf) throw new Error("Assembly member source differs from the explicit request");
  if (requestedQuery.substrate?.sourceRegion !== undefined || requestedQuery.substrate?.targetRegion !== undefined) {
    const filter = checkedSubstrate?.pathwayFilter;
    if (!checkedSubstrate || !filter || filter.sourceRegion !== requestedQuery.substrate.sourceRegion || filter.targetRegion !== requestedQuery.substrate.targetRegion) throw new Error("Exact ordered pathway filter differs from the explicit request");
    for (const contact of checkedSubstrate.synapses) {
      if (checkedSubstrate.neurons.find(neuron => neuron.id === contact.sourceId)?.region !== filter.sourceRegion ||
          checkedSubstrate.neurons.find(neuron => neuron.id === contact.targetId)?.region !== filter.targetRegion) throw new Error("Exact pathway contact has a different actual endpoint region");
    }
  }
  if (requestedQuery.substrate?.activationBand !== undefined) {
    const band = requestedQuery.substrate.activationBand;
    if (checkedSubstrate?.activationBand !== band || checkedSubstrate.neurons.some(neuron => (neuron.activation >= .66 ? "high" : neuron.activation >= .2 ? "medium" : "quiet") !== band)) throw new Error("Exact activation-band source differs from the explicit request");
  }
  for (const value of sparseAliases) { const alias = object(value); fields(alias, ["assemblyId", "neuronId"], text);
    if (alias.evidence !== (snapshot.basicSource === undefined ? "actual-assembly_neuron_id" : "actual-shared-Basic-vector-row") || alias.assemblyId !== alias.neuronId ||
        !checkedSubstrate?.neurons.some(neuron => neuron.id === alias.neuronId) ||
        !checkedSubstrate.assemblies.some(assembly => assembly.id === alias.assemblyId)) throw new Error("Invalid native shared assembly/neuron alias"); }
  return { format: "omni-whole-brain-inspection", version: 1, brainId, snapshot: structuredClone(snapshot) as unknown as WholeBrainSnapshotFence,
    entity: row.entity as WholeBrainInspectionPage["entity"], scope: structuredClone(scope) as unknown as WholeBrainInspectionPage["scope"],
    catalog: structuredClone(catalog) as unknown as WholeBrainInspectionPage["catalog"], records, anchors,
    sparseAliases: structuredClone(sparseAliases) as WholeBrainInspectionPage["sparseAliases"], hasMore: row.hasMore as boolean, nextCursor: row.nextCursor as string | null,
    cortex: checkedCortex,
    substrate: checkedSubstrate,
    evidence: structuredClone(evidence) as unknown as WholeBrainInspectionPage["evidence"] };
}
