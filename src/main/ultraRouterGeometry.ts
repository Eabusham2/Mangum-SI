/** Closed construction-only native router journal; no UI-authoritative counts. */
import { Buffer } from "node:buffer";

type Row = Record<string, unknown>;
export interface UltraRouterGeometryRecord {
  readonly ordinal: number;
  readonly neuronsBefore: number;
  readonly neuronsAfter: number;
  readonly regionEndsBefore: readonly number[];
  readonly regionSizes: readonly number[];
  readonly rngBefore: string;
  readonly rngAfter: string;
}
export interface UltraRouterGeometry {
  readonly format: "omni-ultra-native-router-geometry";
  readonly version: 1;
  readonly domainOwner: string;
  readonly targetPaths: readonly string[];
  readonly inputOwnerId: string;
  readonly outputOwnerId: string;
  readonly recurrenceOwnerId: string;
  readonly baseNeurons: number;
  readonly baseRegionEnds: readonly number[];
  readonly neurons: number;
  readonly regionEnds: readonly number[];
  readonly records: readonly UltraRouterGeometryRecord[];
}

function exact(value: unknown, keys: readonly string[]): Row {
  if (!value || typeof value !== "object" || Array.isArray(value) || Object.keys(value).length !== keys.length ||
    keys.some(key => !Object.hasOwn(value, key))) throw new Error("Ultra router geometry has another closed schema.");
  return value as Row;
}
function integer(value: unknown, minimum = 0): number {
  if (!Number.isSafeInteger(value) || (value as number) < minimum) throw new Error("Ultra router geometry requires bounded exact integers.");
  return value as number;
}
function text(value: unknown): string {
  if (typeof value !== "string" || !value || Buffer.byteLength(value) > 4096 || value.includes("\0")) {
    throw new Error("Ultra router geometry owner is invalid.");
  }
  return value;
}
function ends(value: unknown, neurons: number): readonly number[] {
  if (!Array.isArray(value) || !value.length) throw new Error("Ultra router geometry needs ordered region endpoints.");
  let previous = 0;
  for (const item of value) {
    const endpoint = integer(item, 1);
    if (endpoint <= previous || endpoint > neurons) throw new Error("Ultra router endpoints are unordered or outside their actual geometry.");
    previous = endpoint;
  }
  if (previous !== neurons) throw new Error("Ultra router endpoints do not cover every actual neuron.");
  return value;
}
function random(value: unknown): string {
  if (typeof value !== "string" || value.length < 2 || value.length > 2 * 65536 || value.length % 2 || !/^[0-9a-f]+$/.test(value)) {
    throw new Error("Ultra router geometry lost its bounded private RNG frontier.");
  }
  return value;
}
function same(left: readonly number[], right: readonly number[]): boolean {
  return left.length === right.length && left.every((value, index) => value === right[index]);
}

/** Structural validation only. The caller still needs an issued verified
 * metadata/source capability and actual neural-owner geometry comparison. */
export function validateUltraRouterGeometry(value: unknown, initialNeurons?: number): UltraRouterGeometry {
  const source = exact(value, ["format", "version", "domainOwner", "targetPaths", "inputOwnerId", "outputOwnerId", "recurrenceOwnerId",
    "baseNeurons", "baseRegionEnds", "neurons", "regionEnds", "records"]);
  if (source.format !== "omni-ultra-native-router-geometry" || source.version !== 1) throw new Error("Ultra router geometry version differs.");
  for (const key of ["domainOwner", "inputOwnerId", "outputOwnerId", "recurrenceOwnerId"]) text(source[key]);
  if (!Array.isArray(source.targetPaths) || !source.targetPaths.length ||
    source.targetPaths.some(path => typeof path !== "string" || path.length > 4096 ||
      path !== "" && !/^[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*$/.test(path)) ||
    new Set(source.targetPaths).size !== source.targetPaths.length) throw new Error("Ultra router geometry paths are invalid.");
  const base = integer(source.baseNeurons, 1), current = integer(source.neurons, 1);
  if (initialNeurons !== undefined && base !== integer(initialNeurons, 1)) throw new Error("Ultra router journal must retain its actual original construction geometry.");
  let count = base, endpoints = ends(source.baseRegionEnds, base);
  if (!Array.isArray(source.records) || !source.records.length) throw new Error("Ultra router growth has no actual construction history.");
  source.records.forEach((entry, ordinal) => {
    const record = exact(entry, ["ordinal", "neuronsBefore", "neuronsAfter", "regionEndsBefore", "regionSizes", "rngBefore", "rngAfter"]);
    if (integer(record.ordinal) !== ordinal || integer(record.neuronsBefore, 1) !== count ||
      !same(ends(record.regionEndsBefore, count), endpoints)) throw new Error("Ultra router geometry construction frontier is discontinuous.");
    const after = integer(record.neuronsAfter, 1);
    if (after <= count || !Array.isArray(record.regionSizes) || !record.regionSizes.length) throw new Error("Ultra router appended regions are invalid.");
    const next = [...endpoints];
    for (const part of record.regionSizes) {
      const size = integer(part, 1);
      if (!Number.isSafeInteger(count + size)) throw new Error("Ultra router additions exceed exact geometry.");
      count += size; next.push(count);
    }
    if (count !== after) throw new Error("Ultra router region sizes do not cover the exact addition.");
    random(record.rngBefore); random(record.rngAfter); endpoints = next;
  });
  if (count !== current || !same(ends(source.regionEnds, current), endpoints)) throw new Error("Ultra router journal does not reach its actual current shape.");
  return value as UltraRouterGeometry;
}
