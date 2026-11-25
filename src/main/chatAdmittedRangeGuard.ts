import { Buffer as NativeBuffer } from "node:buffer";
import { isProxy, isSharedArrayBuffer, isUint8Array } from "node:util/types";
import { tryCanonicalChatRootSpans } from "./canonicalJsonRanges";

const { getOwnPropertyDescriptor: own, getPrototypeOf: proto, hasOwn } = Object;
const apply = Reflect.apply, bufferPrototype = NativeBuffer.prototype, uint8Prototype = Uint8Array.prototype;
const array = Array, json = JSON, number = Number, objectPrototype = Object.prototype;
const safeInteger = number.isSafeInteger;
const iteratorKey: typeof Symbol.iterator = Symbol.iterator;
const instanceKey: typeof Symbol.hasInstance = Symbol.hasInstance;
const typedArrays = proto(uint8Prototype) as object;
const typedFields = ["length", "buffer", "byteOffset", "byteLength"] as const;
const typedGetters = typedFields.map(key => own(typedArrays, key)?.get);
const crypto = process.getBuiltinModule?.("node:crypto") as typeof import("node:crypto") | undefined;
const hashFactory = crypto?.Hash, hashPrototype = hashFactory?.prototype;
const defaultBufferSlot = own(globalThis, "Buffer");
const subarray = bufferPrototype.subarray, stringify = bufferPrototype.toString;
const parse = JSON.parse, isArray = Array.isArray, isBuffer = NativeBuffer.isBuffer;
const includes = Array.prototype.includes, iterator = Array.prototype[iteratorKey];
const createHash = crypto?.createHash, update = hashPrototype?.update, digest = hashPrototype?.digest;
const knownRuntime = process.versions.node === "24.18.0" && process.versions.electron === "43.2.0";

function dataObject(value: unknown, fields: readonly string[]): value is Record<string, unknown> {
  if (!value || typeof value !== "object" || isProxy(value)) return false;
  const parent = proto(value);
  if (parent !== null && parent !== objectPrototype) return false;
  for (const key of fields) {
    const field = own(value, key);
    if (field ? !hasOwn(field, "value") : parent !== null && own(parent, key) !== undefined) return false;
  }
  return true;
}

function sealedOperations(body: Buffer): boolean {
  if (!knownRuntime || !crypto || !hashPrototype || isProxy(body) || !isUint8Array(body) ||
      proto(body) !== bufferPrototype || proto(bufferPrototype) !== uint8Prototype ||
      proto(uint8Prototype) !== typedArrays ||
      own(objectPrototype, "value") || own(objectPrototype, "get") || own(objectPrototype, "set")) return false;
  const current = own(globalThis, "Buffer");
  if (!current || current.get !== defaultBufferSlot?.get || current.set !== defaultBufferSlot?.set ||
      current.value !== defaultBufferSlot?.value || own(NativeBuffer, "isBuffer")?.value !== isBuffer || own(NativeBuffer, instanceKey) ||
      own(globalThis, "JSON")?.value !== json || own(globalThis, "Array")?.value !== array ||
      own(globalThis, "Number")?.value !== number || own(number, "isSafeInteger")?.value !== safeInteger ||
      own(json, "parse")?.value !== parse || own(array, "isArray")?.value !== isArray ||
      own(array.prototype, "includes")?.value !== includes || own(array.prototype, iteratorKey)?.value !== iterator ||
      own(crypto, "createHash")?.value !== createHash || own(crypto, "Hash")?.value !== hashFactory ||
      own(hashPrototype, "update")?.value !== update || own(hashPrototype, "digest")?.value !== digest ||
      own(body, "subarray") || own(bufferPrototype, "subarray")?.value !== subarray ||
      own(bufferPrototype, "toString")?.value !== stringify) return false;
  for (let i = 0; i < typedFields.length; i++) {
    const field = typedFields[i]!;
    if (own(body, field) || own(bufferPrototype, field) || own(uint8Prototype, field) ||
        !typedGetters[i] || own(typedArrays, field)?.get !== typedGetters[i]) return false;
  }
  return !isSharedArrayBuffer(apply(typedGetters[1]!, body, []));
}

export function admittedChatRootSpans(body: Buffer, value: unknown, receipt: unknown, proof: object) {
  if (!sealedOperations(body)) return;
  const ledger: unknown = own(proof, "ledger")?.value, target: unknown = own(proof, "target")?.value;
  if (!isArray(ledger) || isProxy(ledger) || proto(ledger) !== array.prototype || own(ledger, iteratorKey) ||
      ledger.length !== 3 || !dataObject(value, ["turnReceipt", "brainId", "turnCommitted", "suspended", "humanMessage", "message", "trace"]) ||
      !dataObject(receipt, ["turnId", "inputSha256"]) || !dataObject(target, ["turnReceiptSha256", "brainId", "turnId", "inputSha256", "executionId"])) return;
  for (let i = 0; i < 3; i++) {
    const binding: unknown = own(ledger, i)?.value;
    if (!dataObject(binding, ["field", "identifier", "sha256"])) return;
    const field = binding.field;
    if ((field !== "humanMessage" && field !== "message" && field !== "trace") ||
        !dataObject(value[field], ["id", "turn_id", "turnId"])) return;
  }
  return tryCanonicalChatRootSpans(body);
}
