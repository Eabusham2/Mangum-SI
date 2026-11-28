/** Logical connection edits; never arbitrary code, tensor filenames or packed bytes. */
export interface WeightConnectionValue {
  sign: -1 | 0 | 1;
  /** Absent for Basic. Standard supports 1–16; Ultra supports 1–26. */
  strength?: number;
  /** Absent for Basic; the native owner validates its resistance state. */
  resistance?: number;
}

/** Native evidence, not a permission grant. The MAC is checked by its live owner. */
export interface WeightInspectionReceipt {
  format: "omni-weight-inspection-receipt";
  version: 1;
  brainId: string;
  ownerEpoch: string;
  baseParameterChecksum: string;
  target: string;
  component: "weight" | "bias";
  family: "basic-ternary" | "standard-16" | "ultra-26";
  shape: [number, number];
  offset: number;
  count: number;
  valuesSha256: string;
  mac: string;
}

export interface WeightPatch {
  format: "omni-weight-patch";
  version: 1;
  brainId: string;
  baseParameterChecksum: string;
  /** Rebase only unchanged inspected pages onto the current fully evaluated parent. */
  inspectionReceipts?: WeightInspectionReceipt[];
  edits: Array<{
    target: string;
    component: "weight" | "bias";
    offset: number;
    values: WeightConnectionValue[];
  }>;
}

const MINI_FACTORS = ["rowScale", "columnScale", "latentScale", "leftSign", "rightSign", "bias"] as const;
const MINI_FACTOR_TARGET = /^mini\.(?:region\.(?:0|[1-9][0-9]{0,4})\.)?decoder\.[A-Za-z0-9_][A-Za-z0-9_.]{0,243}$/;
export interface MiniFactorPatch {
  format: "omni-mini-factor-patch";
  version: 1;
  brainId: string;
  baseParameterChecksum: string;
  target: string;
  edits: Array<{ factorPath: 0 | 1 | null; factor: (typeof MINI_FACTORS)[number]; factorIndex: number; expectedValue: number; value: number }>;
}
export type NativeWeightPatch = WeightPatch | MiniFactorPatch;

export interface WeightInspectionRequest {
  target?: string;
  component?: "weight" | "bias";
  offset?: number;
  count?: number;
  /** Pin successive pages to the same learned state; changes require a fresh inspection. */
  baseParameterChecksum?: string;
}

/** Exact schemas shared by neural argument learning and host validation. */
export function weightSpaceActionSchemas(miniFactors = false): Record<string, Record<string, unknown>> {
  const closed = (properties: Record<string, unknown>, required: string[] = []) => ({ type: "object", additionalProperties: false, properties, required });
  const text = { type: "string", minLength: 1 };
  const sha = { type: "string", pattern: "^[a-f0-9]{64}$" };
  const component = { type: "string", enum: ["weight", "bias"] };
  const receipt = closed({ format: { type: "string", const: "omni-weight-inspection-receipt" },
    version: { type: "integer", const: 1 }, brainId: text, ownerEpoch: text, baseParameterChecksum: sha,
    target: text, component, family: { type: "string", enum: ["basic-ternary", "standard-16", "ultra-26"] },
    shape: { type: "array", minItems: 2, maxItems: 2, items: { type: "integer", minimum: 1 } },
    offset: { type: "integer", minimum: 0 }, count: { type: "integer", minimum: 1, maximum: 4096 },
    valuesSha256: sha, mac: sha
  }, ["format", "version", "brainId", "ownerEpoch", "baseParameterChecksum", "target", "component", "family", "shape", "offset", "count", "valuesSha256", "mac"]);
  const patch = closed({
    format: { const: "omni-weight-patch", type: "string" }, version: { const: 1, type: "integer" },
    brainId: { type: "string", pattern: "^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$" }, baseParameterChecksum: sha,
    inspectionReceipts: { type: "array", minItems: 1, items: receipt },
    edits: { type: "array", minItems: 1, items: closed({ target: text, component,
      offset: { type: "integer", minimum: 0 }, values: { type: "array", minItems: 1, items: closed({
        sign: { type: "integer", enum: [-1, 0, 1] }, strength: { type: "integer", minimum: 1, maximum: 26 },
        resistance: { type: "integer", minimum: 0, maximum: 15 }
      }, ["sign"]) }
    }, ["target", "component", "offset", "values"]) }
  }, ["format", "version", "brainId", "baseParameterChecksum", "edits"]);
  const factorPatch = closed({
    format: { type: "string", const: "omni-mini-factor-patch" }, version: { type: "integer", const: 1 },
    brainId: { type: "string", pattern: "^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$" }, baseParameterChecksum: sha,
    target: { type: "string", pattern: MINI_FACTOR_TARGET.source },
    edits: { type: "array", minItems: 1, maxItems: 64, items: closed({
      factorPath: { enum: [0, 1, null] }, factor: { type: "string", enum: MINI_FACTORS },
      factorIndex: { type: "integer", minimum: 0 }, expectedValue: { type: "number", minimum: -65504, maximum: 65504 },
      value: { type: "number", minimum: -65504, maximum: 65504 }
    }, ["factorPath", "factor", "factorIndex", "expectedValue", "value"]) }
  }, ["format", "version", "brainId", "baseParameterChecksum", "target", "edits"]);
  return {
    inspect: closed({ target: text, component, offset: { type: "integer", minimum: 0 }, count: { type: "integer", minimum: 1, maximum: 4096 }, baseParameterChecksum: sha }),
    propose: closed({ objective: text, weightPatch: miniFactors ? factorPatch : patch }, ["objective", "weightPatch"]),
    assist: closed({ objective: text, channel: { type: "string", enum: ["assistant", "reviewer"] } }, ["objective"]),
    unlearn: closed({ target: text }, ["target"]),
    "unlearn-status": closed({ jobId: text }, ["jobId"]),
    "unlearn-stop": closed({ jobId: text }, ["jobId"]),
    "native-status": closed({ jobId: text }, ["jobId"]),
    "native-stop": closed({ jobId: text }, ["jobId"])
  };
}

function object(value: unknown, fields: readonly string[], label: string): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value) ||
      ![Object.prototype, null].includes(Object.getPrototypeOf(value)) ||
      Object.keys(value).some(key => !fields.includes(key))) throw new Error(`Invalid ${label} fields.`);
  return value as Record<string, unknown>;
}
function integer(value: unknown, minimum: number, label: string): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < minimum) throw new Error(`Invalid ${label}.`);
  return value;
}
function target(value: unknown): string {
  if (typeof value !== "string" || !value || value.trim() !== value || /[\u0000-\u001f\u007f]/.test(value)) throw new Error("Invalid weight target.");
  return value;
}
function checksum(value: unknown): string {
  if (typeof value !== "string" || !/^[a-f0-9]{64}$/.test(value)) throw new Error("An exact weight-state checksum is required.");
  return value;
}

export function validateWeightInspectionReceipt(value: unknown, brainId?: string): WeightInspectionReceipt {
  const row = object(value, ["format", "version", "brainId", "ownerEpoch", "baseParameterChecksum", "target", "component", "family", "shape", "offset", "count", "valuesSha256", "mac"], "weight inspection receipt");
  if (row.format !== "omni-weight-inspection-receipt" || row.version !== 1 ||
      typeof row.brainId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(row.brainId) ||
      brainId !== undefined && row.brainId !== brainId ||
      row.component !== "weight" && row.component !== "bias" ||
      !["basic-ternary", "standard-16", "ultra-26"].includes(String(row.family))) throw new Error("Invalid native weight inspection receipt owner or format.");
  const ownerEpoch = target(row.ownerEpoch), name = target(row.target);
  if (!Array.isArray(row.shape) || row.shape.length !== 2) throw new Error("A weight inspection receipt needs its exact matrix shape.");
  const shape: [number, number] = [integer(row.shape[0], 1, "receipt rows"), integer(row.shape[1], 1, "receipt columns")];
  const offset = integer(row.offset, 0, "receipt offset"), count = integer(row.count, 1, "receipt count");
  if (count > 4096 || !Number.isSafeInteger(offset + count) || offset + count > shape[0] * shape[1]) throw new Error("Weight inspection receipt range is invalid.");
  return { format: "omni-weight-inspection-receipt", version: 1, brainId: row.brainId, ownerEpoch,
    baseParameterChecksum: checksum(row.baseParameterChecksum), target: name, component: row.component,
    family: row.family as WeightInspectionReceipt["family"], shape, offset, count,
    valuesSha256: checksum(row.valuesSha256), mac: checksum(row.mac) };
}

/** Transport validation. Native format/shape/resource checks remain authoritative. */
export function validateWeightPatch(value: unknown, brainId?: string): WeightPatch {
  const row = object(value, ["format", "version", "brainId", "baseParameterChecksum", "edits", "inspectionReceipts"], "weight patch");
  if (row.format !== "omni-weight-patch" || row.version !== 1 ||
      typeof row.brainId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(row.brainId) ||
      brainId !== undefined && row.brainId !== brainId) throw new Error("Weight patch belongs to another brain or format.");
  if (!Array.isArray(row.edits) || !row.edits.length) throw new Error("A weight patch requires explicit connection edits.");
  const ranges = new Map<string, Array<[number, number]>>();
  const edits: WeightPatch["edits"] = row.edits.map(raw => {
    const edit = object(raw, ["target", "component", "offset", "values"], "weight edit");
    const name = target(edit.target);
    if (edit.component !== "weight" && edit.component !== "bias") throw new Error("Select weight or bias connections.");
    const component: "weight" | "bias" = edit.component;
    const offset = integer(edit.offset, 0, "weight offset");
    if (!Array.isArray(edit.values) || !edit.values.length || !Number.isSafeInteger(offset + edit.values.length)) throw new Error("Weight edits require a valid nonempty range.");
    const values = edit.values.map(rawValue => {
      const connection = object(rawValue, ["sign", "strength", "resistance"], "connection value");
      if (connection.sign !== -1 && connection.sign !== 0 && connection.sign !== 1) throw new Error("Connection sign must be -1, 0 or 1.");
      const result: WeightConnectionValue = { sign: connection.sign };
      if (Object.hasOwn(connection, "strength")) {
        result.strength = integer(connection.strength, 1, "connection strength");
        if (result.strength > 26) throw new Error("Connection strength exceeds the native format.");
      }
      if (Object.hasOwn(connection, "resistance")) {
        result.resistance = integer(connection.resistance, 0, "connection resistance");
        if (result.resistance > 15) throw new Error("Connection resistance exceeds the native format.");
      }
      return result;
    });
    const key = JSON.stringify([name, component]);
    const previous = ranges.get(key) ?? [];
    previous.push([offset, offset + values.length]); ranges.set(key, previous);
    return { target: name, component, offset, values };
  });
  for (const entries of ranges.values()) {
    entries.sort((left, right) => left[0] - right[0]);
    for (let index = 1; index < entries.length; index++) {
      if (entries[index]![0] < entries[index - 1]![1]) throw new Error("Weight patch has overlapping connection edits.");
    }
  }
  const baseParameterChecksum = checksum(row.baseParameterChecksum);
  let inspectionReceipts: WeightInspectionReceipt[] | undefined;
  if (Object.hasOwn(row, "inspectionReceipts")) {
    if (!Array.isArray(row.inspectionReceipts) || !row.inspectionReceipts.length) throw new Error("Provide actual nonempty native inspection receipts.");
    inspectionReceipts = row.inspectionReceipts.map(receipt => validateWeightInspectionReceipt(receipt, row.brainId as string));
    if (inspectionReceipts[0]!.baseParameterChecksum !== baseParameterChecksum ||
        inspectionReceipts.some(receipt => receipt.ownerEpoch !== inspectionReceipts![0]!.ownerEpoch)) throw new Error("Weight inspection receipts do not match the original observed state/owner epoch.");
  }
  return { format: "omni-weight-patch", version: 1, brainId: row.brainId,
    baseParameterChecksum, edits, ...(inspectionReceipts ? { inspectionReceipts } : {}) };
}

/** LittleBit coefficients are not logical ternary contacts or edit receipts. */
export function validateNativeWeightPatch(value: unknown, brainId?: string): NativeWeightPatch {
  if (!(value && typeof value === "object" && Object.hasOwn(value, "format") &&
    (value as { format: unknown }).format === "omni-mini-factor-patch")) return validateWeightPatch(value, brainId);
  const row = object(value, ["format", "version", "brainId", "baseParameterChecksum", "target", "edits"], "Mini factor patch");
  const selected = target(row.target), owner = target(row.brainId);
  if (row.version !== 1 || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(owner) || brainId !== undefined && owner !== brainId ||
      !MINI_FACTOR_TARGET.test(selected) || selected.includes("..") || !Array.isArray(row.edits) || row.edits.length < 1 || row.edits.length > 64)
    throw new Error("Select one Mini cortical projection and 1–64 factor edits for the original brain.");
  const seen = new Set<string>();
  const edits: MiniFactorPatch["edits"] = row.edits.map(raw => {
    const edit = object(raw, ["factorPath", "factor", "factorIndex", "expectedValue", "value"], "Mini factor edit");
    const { factorPath, factor } = edit;
    if (typeof factor !== "string" || !(MINI_FACTORS as readonly string[]).includes(factor) ||
        (factor === "bias" ? factorPath !== null : factorPath !== 0 && factorPath !== 1))
      throw new Error("Select an exact Mini factor and its original factor path.");
    const index = integer(edit.factorIndex, 0, "Mini factor offset"), key = JSON.stringify([factorPath, factor, index]);
    if (seen.has(key)) throw new Error("A Mini patch cannot edit the same factor coefficient twice.");
    seen.add(key);
    const coefficient = (value: unknown): number => {
      if (typeof value !== "number" || !Number.isFinite(value) || Math.abs(value) > 65504)
        throw new Error("Mini coefficients must be finite binary16 numbers.");
      if (factor === "leftSign" || factor === "rightSign") {
        if (value !== -1 && value !== 1) throw new Error("Mini factor signs are exactly -1 or +1.");
      } else if (value !== 0 && !Number.isInteger(value / (2 ** Math.max(-24, Math.floor(Math.log2(Math.abs(value))) - 10)))) {
        throw new Error("Mini scales and biases must be exactly representable in binary16.");
      }
      return value;
    };
    const expectedValue = coefficient(edit.expectedValue), value = coefficient(edit.value);
    if (expectedValue === value) throw new Error("Each Mini factor edit must replace the actual observed value.");
    return { factorPath: factorPath as 0 | 1 | null, factor: factor as MiniFactorPatch["edits"][number]["factor"],
      factorIndex: index, expectedValue, value };
  });
  return { format: "omni-mini-factor-patch", version: 1, brainId: owner, baseParameterChecksum: checksum(row.baseParameterChecksum), target: selected, edits };
}

export function validateWeightInspection(value: unknown): WeightInspectionRequest {
  const row = object(value, ["target", "component", "offset", "count", "baseParameterChecksum"], "weight inspection");
  const result: WeightInspectionRequest = {};
  if (Object.hasOwn(row, "target")) result.target = target(row.target);
  if (Object.hasOwn(row, "component")) {
    if (!result.target || row.component !== "weight" && row.component !== "bias") throw new Error("Connection component requires a selected target.");
    result.component = row.component;
  }
  if (Object.hasOwn(row, "offset")) result.offset = integer(row.offset, 0, "inspection offset");
  if (Object.hasOwn(row, "count")) {
    result.count = integer(row.count, 1, "inspection page size");
    if (result.count > 4096) throw new Error("Inspect at most 4096 connections per page; use nextOffset for more.");
  }
  if (Object.hasOwn(row, "baseParameterChecksum")) result.baseParameterChecksum = checksum(row.baseParameterChecksum);
  return result;
}
