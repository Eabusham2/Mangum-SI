import { createReadStream } from "node:fs";
import { createHash } from "node:crypto";
import { lstat, readFile, readdir } from "node:fs/promises";
import { join } from "node:path";
import { freemem } from "node:os";
import { getHeapStatistics } from "node:v8";

const id = "[a-f0-9]{32}";
const baseline = new RegExp(`^evolution-baselines/${id}(?:\\.json|\\.safetensors|\\.trained\\.json|\\.evaluation\\.json|\\.nap\\.json|\\.practice\\.json|\\.paired-(?:baseline|candidate)\\.jsonl)$`);
const candidate = new RegExp(`^candidates/${id}/(?:candidate\\.json|geometry-migration\\.json|(?:stable|geometry-insertion|model/engine)/[A-Za-z0-9._/-]+|nap/private/(?:teacher|dream)-${id}/(?:original|working)/[A-Za-z0-9._/-]+)$`);
const practiceRoot = `candidates/${id}/practice`, attemptId = `(?:discovery|rewrite|holdout)-${id}`;
const workspaceDirectory = "[a-z][a-z0-9_-]{0,31}";
const practiceTree = new RegExp(`^${practiceRoot}(?:/|$)`);
const practiceDirectory = new RegExp(`^${practiceRoot}(?:/${attemptId}(?:/(?:events|workspace((?:/${workspaceDirectory}){0,2})))?)?$`);
const practiceAttempt = new RegExp(`^${practiceRoot}/${attemptId}/(?:contract\\.json|outcome\\.json|events/[0-9]{8}\\.json|workspace/((?:${workspaceDirectory}/){0,2}[a-z][a-z0-9_-]{0,46}\\.[a-z0-9]{1,12}))$`);
const reservedPracticePart = /^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/;

function safePracticeDirectory(relative: string): boolean {
  const match = practiceDirectory.exec(relative);
  return match !== null && !match[1]?.split("/").some(part => reservedPracticePart.test(part));
}

/** Saved lineage only. No imported record authorizes execution or promotion. */
export function safeEvolutionContinuationPath(relative: string): boolean {
  const practice = practiceAttempt.exec(relative), workspace = practice?.[1];
  return !relative.split("/").some(part => !part || part === "." || part === "..") &&
    (baseline.test(relative) || candidate.test(relative) || practice !== null && (workspace === undefined || workspace.length <= 128 &&
      (!workspace.includes("/") || !workspace.split("/").some(part => reservedPracticePart.test(part))))) &&
    !/\.(?:exe|dll|com|bat|cmd|ps1|msi|scr|js|py|pyc|so|dylib)$/i.test(relative);
}

async function metadata(path: string): Promise<Record<string, unknown>> {
  const info = await lstat(path);
  if (!info.isFile() || info.isSymbolicLink()) throw new Error("Evolution metadata is not a regular owned file.");
  const need = info.size * 12, reserve = 64 * 1024 * 1024;
  // Main-process admission is cooperative, not an invented second RAM lease.
  if (getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed - reserve < need || freemem() - reserve < need) {
    throw new Error("Saved evolution metadata awaits physical transfer RAM.");
  }
  const value = JSON.parse(await readFile(path, "utf8")) as Record<string, unknown>;
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Saved evolution metadata must be an explicit object.");
  return value;
}
async function fileHash(path: string): Promise<string> {
  const info = await lstat(path);
  if (!info.isFile() || info.isSymbolicLink()) throw new Error("Evolution continuation hash needs a regular owned file.");
  const hash = createHash("sha256");
  for await (const bytes of createReadStream(path, { highWaterMark: 64 * 1024 })) hash.update(bytes);
  return hash.digest("hex");
}

async function validateNapBinding(files: ReadonlyMap<string, string>, record: Record<string, unknown>, candidateId: string): Promise<void> {
  if (!Object.hasOwn(record, "napTrainingProofSha256")) return;
  const source = files.get(`evolution-baselines/${candidateId}.nap.json`);
  if (typeof record.napTrainingProofSha256 !== "string" || !/^[a-f0-9]{64}$/.test(record.napTrainingProofSha256) ||
      !source || await fileHash(source) !== record.napTrainingProofSha256) {
    throw new Error("Saved Nap training measurement is unavailable or changed.");
  }
}
async function validatePracticeBinding(files: ReadonlyMap<string, string>, record: Record<string, unknown>, candidateId: string): Promise<void> {
  if (!Object.hasOwn(record, "practiceTrainingProofSha256")) return;
  const source = files.get(`evolution-baselines/${candidateId}.practice.json`);
  if (typeof record.practiceTrainingProofSha256 !== "string" || !/^[a-f0-9]{64}$/.test(record.practiceTrainingProofSha256) ||
      !source || await fileHash(source) !== record.practiceTrainingProofSha256) {
    throw new Error("Saved autonomous practice training measurement is unavailable or changed.");
  }
}

export async function validateEvolutionContinuationFiles(files: ReadonlyMap<string, string>): Promise<void> {
  for (const [relative, path] of files) {
    if (!safeEvolutionContinuationPath(relative)) throw new Error("Unsafe saved evolution continuation path.");
    const info = await lstat(path);
    if (!info.isFile() || info.isSymbolicLink()) throw new Error("Evolution continuation contains a filesystem link or nonfile.");
    if (relative.endsWith("/candidate.json") && !practiceAttempt.test(relative)) {
      const record = await metadata(path);
      if (record.kind !== "neural-evolution" || record.id !== relative.split("/")[1]) throw new Error("Saved native candidate identity is invalid.");
      await validateNapBinding(files, record, record.id as string);
      await validatePracticeBinding(files, record, record.id as string);
    } else if (relative.startsWith("evolution-baselines/") && relative.endsWith(".json")) {
      const record = await metadata(path);
      const candidateId = relative.split("/")[1]!.slice(0, 32);
      if (record.candidateId !== candidateId) throw new Error("Saved evolution baseline/measurement identity is invalid.");
      await validateNapBinding(files, record, candidateId);
      await validatePracticeBinding(files, record, candidateId);
      if (relative === `evolution-baselines/${candidateId}.nap.json` &&
          (record.format !== "omni-nap-training-measurement" || record.version !== 1 ||
           !record.proof || typeof record.proof !== "object" || Array.isArray(record.proof))) {
        throw new Error("Saved Nap training measurement format is invalid.");
      }
      if (relative === `evolution-baselines/${candidateId}.practice.json` &&
          (record.format !== "omni-autonomous-practice-training-measurement" || record.version !== 1 ||
           !record.proof || typeof record.proof !== "object" || Array.isArray(record.proof))) {
        throw new Error("Saved autonomous practice training measurement format is invalid.");
      }
      if (relative === `evolution-baselines/${candidateId}.json`) {
        const tensors = files.get(`evolution-baselines/${candidateId}.safetensors`);
        if (!tensors || await fileHash(tensors) !== record.anchorTensorSha256) throw new Error("Saved evolution baseline tensor binding is invalid.");
      }
      const holdout = record.geometryHoldouts as { pairedScores?: { path?: unknown; sha256?: unknown } } | undefined;
      if (holdout?.pairedScores) {
        const scores = holdout.pairedScores;
        const target = typeof scores.path === "string" ? `evolution-baselines/${scores.path}` : "";
        const source = files.get(target);
        if (!/^evolution-baselines\/[a-f0-9]{32}\.paired-(?:baseline|candidate)\.jsonl$/.test(target) ||
            !target.startsWith(`evolution-baselines/${candidateId}.`) || !source || await fileHash(source) !== scores.sha256) {
          throw new Error("Saved geometry paired observations are unavailable or changed.");
        }
      }
    }
  }
}

export async function savedEvolutionContinuationFiles(engineDirectory: string): Promise<Map<string, string>> {
  const files = new Map<string, string>();
  async function visit(path: string, prefix: string): Promise<void> {
    const detail = await lstat(path).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; });
    if (!detail) return;
    if (!detail.isDirectory() || detail.isSymbolicLink()) throw new Error("Evolution continuation root is unsafe.");
    for (const entry of (await readdir(path, { withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name))) {
      const relative = `${prefix}/${entry.name}`, source = join(path, entry.name);
      if (entry.isSymbolicLink()) throw new Error("Evolution continuation contains a filesystem link.");
      if (entry.isDirectory()) {
        if (prefix === "evolution-baselines" || prefix === "candidates" && !/^[a-f0-9]{32}$/.test(entry.name) ||
            practiceTree.test(relative) && !safePracticeDirectory(relative)) throw new Error("Evolution continuation directory is invalid.");
        await visit(source, relative);
      } else if (entry.isFile()) {
        if (/(?:-wal|-shm|-journal)$/.test(entry.name)) {
          if ((await lstat(source)).size) throw new Error("Saved evolution state is not quiescent; live SQLite sidecar cannot be omitted.");
          continue;
        }
        if ((entry.name.endsWith(".tmp") || entry.name.endsWith(".omni-next")) && !practiceAttempt.test(relative)) continue;
        if (!safeEvolutionContinuationPath(relative)) throw new Error("Evolution continuation file is invalid.");
        files.set(relative, source);
      } else throw new Error("Evolution continuation is not a regular saved file.");
    }
  }
  for (const root of ["evolution-baselines", "candidates"]) await visit(join(engineDirectory, root), root);
  await validateEvolutionContinuationFiles(files);
  return files;
}

export async function savedEvolutionArchive(brainDirectory: string): Promise<string | undefined> {
  const directory = join(brainDirectory, "evolution");
  const info = await lstat(directory).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; });
  if (!info) return undefined;
  if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Saved evolution archive directory is unsafe.");
  const path = join(directory, "archive.json");
  if (!await lstat(path).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; })) return undefined;
  await validateSavedEvolutionArchive(path);
  return path;
}
export async function validateSavedEvolutionArchive(path: string): Promise<void> {
  const archive = await metadata(path);
  if (archive.schemaVersion !== 1 || !Array.isArray(archive.runs) || !Array.isArray(archive.candidates)) throw new Error("Saved main evolution archive is invalid.");
}
