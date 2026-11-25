import { createHash } from "node:crypto";
import { mkdtemp, open, rm } from "node:fs/promises";
import { join } from "node:path";
import type { ImportUrlRequest } from "../shared/types";
import type { BrainStorageOperationHooks } from "./brainStorageOperations";
import { requireDiskWrite } from "./diskSpace";

interface DownloadDependencies {
  root: string;
  fetch(url: URL, init: RequestInit): Promise<Response>;
  validateFinalUrl(url: URL): Promise<unknown>;
  operation?: BrainStorageOperationHooks;
}

/** Stream only to a private spool. The caller still validates the native bundle before publication. */
export async function downloadNativeBrainBundle(request: ImportUrlRequest, deps: DownloadDependencies): Promise<{
  path: string; finalUrl: URL; temporaryDirectory: string;
}> {
  if (!request || typeof request.url !== "string") throw new Error("Enter a native .omni bundle URL.");
  const url = new URL(request.url), expected = request.expectedSha256?.trim().toLowerCase();
  if (url.protocol !== "https:" && url.protocol !== "http:") throw new Error("Use an HTTP or HTTPS bundle URL.");
  if (url.username || url.password) throw new Error("Use a bundle URL without embedded credentials.");
  if (expected && !/^[a-f0-9]{64}$/.test(expected)) throw new Error("Expected SHA-256 must be 64 hexadecimal characters.");
  const controller = new AbortController();
  const abort = (): void => controller.abort(deps.operation?.signal.reason);
  deps.operation?.signal.addEventListener("abort", abort, { once: true });
  if (deps.operation?.signal.aborted) abort();
  let idleTimer: ReturnType<typeof setTimeout> | undefined, temporaryDirectory: string | undefined;
  let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
  let responseBody: ReadableStream<Uint8Array> | null | undefined;
  const clearIdle = (): void => { if (idleTimer) clearTimeout(idleTimer); idleTimer = undefined; };
  const startIdle = (): void => { clearIdle(); idleTimer = setTimeout(() => controller.abort(new Error("Bundle download stalled.")), 120_000); idleTimer.unref?.(); };
  const cancelReader = (): void => { void (reader ? reader.cancel(controller.signal.reason) : responseBody?.cancel(controller.signal.reason))?.catch(() => undefined); };
  controller.signal.addEventListener("abort", cancelReader);
  const checkpoint = async (phase: string, label: string, bytes: number, total: number): Promise<void> => {
    clearIdle(); controller.signal.throwIfAborted();
    await deps.operation?.checkpoint({ phase, label, filesCompleted: 0, filesTotal: 1,
      logicalBytesCompleted: bytes, logicalBytesTotal: total, physicalBytesAdded: bytes, sharedBytes: 0 });
    controller.signal.throwIfAborted();
  };
  const disk = async (directory: string, bytes: number): Promise<void> => {
    clearIdle(); controller.signal.throwIfAborted();
    if (deps.operation) await deps.operation.checkDisk(directory, bytes);
    else await requireDiskWrite(directory, { operationWriteBytes: bytes });
    controller.signal.throwIfAborted();
  };
  try {
    await checkpoint("connecting", "Connecting to native brain bundle", 0, 0);
    startIdle();
    const response = await deps.fetch(url, { signal: controller.signal, headers: { Accept: "application/octet-stream, application/zip;q=0.9" } });
    responseBody = response.body;
    clearIdle(); controller.signal.throwIfAborted();
    if (!response.ok) { await response.body?.cancel().catch(() => undefined); throw new Error(`Bundle download failed with HTTP ${response.status}.`); }
    const finalUrl = new URL(response.url || url); await deps.validateFinalUrl(finalUrl); controller.signal.throwIfAborted();
    // Fetch decodes Content-Encoding; only an identity body's length is a byte-total for the saved file.
    const declared = /^(?:identity)?$/i.test(response.headers.get("content-encoding") ?? "")
      ? Number(response.headers.get("content-length") ?? 0) : 0;
    if (!Number.isSafeInteger(declared) || declared < 0) throw new Error("Bundle download length is invalid.");
    await disk(deps.root, declared);
    temporaryDirectory = await mkdtemp(join(deps.root, ".catalog-download-"));
    const path = join(temporaryDirectory, "checkpoint.omni"), output = await open(path, "wx", 0o600);
    const hash = createHash("sha256"); let total = 0, lastProgress = 0, admittedEnd = 0;
    try {
      reader = response.body?.getReader();
      await checkpoint("downloading", "Downloading native brain bundle", 0, declared);
      while (reader) {
        startIdle(); const { done, value } = await reader.read(); clearIdle(); controller.signal.throwIfAborted();
        if (done) break;
        if (!value?.byteLength) continue;
        if (!Number.isSafeInteger(total + value.byteLength)) throw new Error("Bundle download exceeds safe byte accounting.");
        if (total + value.byteLength > admittedEnd) {
          const admittedBytes = Math.max(value.byteLength, declared ? Math.min(declared - total, 4 * 1024 * 1024) : 4 * 1024 * 1024);
          await disk(temporaryDirectory, admittedBytes);
          admittedEnd = total + admittedBytes;
        }
        let written = 0;
        while (written < value.byteLength) {
          controller.signal.throwIfAborted(); const result = await output.write(value, written, value.byteLength - written, total + written);
          if (!result.bytesWritten) throw new Error("Bundle file write made no progress."); written += result.bytesWritten;
        }
        hash.update(value); total += value.byteLength;
        if (performance.now() - lastProgress >= 100) {
          await checkpoint("downloading", "Downloading native brain bundle", total, declared); lastProgress = performance.now();
        }
      }
      await output.sync();
    } finally { reader?.releaseLock(); reader = undefined; await output.close(); }
    await checkpoint("verifying-download", expected ? "Checking downloaded bundle checksum" : "Download complete; validating native archive", total, total);
    if (declared && declared !== total) throw new Error("Bundle download ended at a different byte length than declared.");
    const actual = hash.digest("hex");
    if (expected && actual !== expected) throw new Error("Catalog bundle checksum verification failed.");
    return { path, finalUrl, temporaryDirectory };
  } catch (error) {
    controller.abort(error); cancelReader(); if (temporaryDirectory) await rm(temporaryDirectory, { recursive: true, force: true }); throw error;
  } finally {
    clearIdle(); controller.signal.removeEventListener("abort", cancelReader); deps.operation?.signal.removeEventListener("abort", abort);
  }
}
