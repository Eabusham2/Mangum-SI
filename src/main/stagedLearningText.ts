import { constants } from "node:fs";
import { lstat, mkdir, open, rm } from "node:fs/promises";
import { join, resolve } from "node:path";
import { randomUUID } from "node:crypto";
import type { BuildResourceSelection } from "../shared/types";
import type { BuildResourceSelectionStore } from "./buildResourceSelections";
import type { UserProfileResourceAdmission } from "./userProfileService";

const ID = /^learning-text-[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/;
const CHUNK = 64 * 1024;
const missing = (error: unknown) => (error as NodeJS.ErrnoException).code === "ENOENT";

/** Ordinary, detachable learning data. This never changes About you or starts
 * a brain; the same opaque selection can enter initial learning or Learn. */
export class StagedLearningTextService {
  private readonly root: string;
  constructor(private readonly options: {
    directory: string;
    selections: Pick<BuildResourceSelectionStore, "get" | "put" | "deleteSelected">;
    resources: UserProfileResourceAdmission;
  }) { this.root = resolve(options.directory); }
  owns(id: string): boolean { return ID.test(id); }
  private async directory(): Promise<void> {
    await mkdir(this.root, { recursive: true, mode: 0o700 });
    const info = await lstat(this.root);
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Pasted learning material needs an app-owned directory.");
  }
  async stage(value: unknown): Promise<BuildResourceSelection> {
    if (typeof value !== "string" || !value.trim() || value.includes("\0")) throw new Error("Enter text to learn.");
    for (const point of value) if (point.length === 1 && point.charCodeAt(0) >= 0xd800 && point.charCodeAt(0) <= 0xdfff)
      throw new Error("Learning text contains invalid Unicode.");
    const work = async (): Promise<BuildResourceSelection> => {
      const bytes = Buffer.byteLength(value, "utf8");
      await this.options.resources.admitMemory?.(value.length * 2 + CHUNK * 4 + 8192, "stage pasted learning text", value.length * 2);
      await this.options.resources.checkWrite?.(bytes + 4096);
      await this.directory();
      const id = `learning-text-${randomUUID()}`, path = join(this.root, `${id}.txt`);
      let created = false;
      try {
        const output = await open(path, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0), 0o600);
        created = true;
        try {
          for (let start = 0; start < value.length;) {
            let end = Math.min(value.length, start + CHUNK);
            if (end < value.length && value.charCodeAt(end - 1) >= 0xd800 && value.charCodeAt(end - 1) <= 0xdbff) end--;
            await output.writeFile(value.slice(start, end), "utf8"); start = end;
          }
          await output.sync();
        } finally { await output.close(); }
        const now = new Date().toISOString();
        const selection: BuildResourceSelection = { id, kind: "files", label: "Pasted text", itemCount: 1, fileCount: 1, bytes };
        await this.options.selections.put({ ...selection, paths: [path], createdAt: now, updatedAt: now, state: "selected" });
        return selection;
      } catch (error) {
        const selection = await this.options.selections.get(id).catch(() => undefined);
        if (selection && selection.state !== "selected") throw error;
        if (selection) await this.options.selections.deleteSelected(id);
        if (created) await rm(path, { force: true });
        throw error;
      }
    };
    return this.options.resources.run ? this.options.resources.run(work) : work();
  }
  async discard(id: string): Promise<boolean> {
    if (!this.owns(id)) throw new Error("This is not an app-owned pasted learning source.");
    const selection = await this.options.selections.get(id);
    if (!selection) return false;
    const path = join(this.root, `${id}.txt`);
    if (selection.kind !== "files" || selection.paths.length !== 1 || selection.paths[0] !== path)
      throw new Error("Pasted learning source ownership changed.");
    await this.directory();
    const info = await lstat(path).catch(error => { if (missing(error)) return undefined; throw error; });
    if (info && (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1)) throw new Error("Pasted learning source is not an owned file.");
    if (!await this.options.selections.deleteSelected(id)) return false;
    await rm(path, { force: true });
    return true;
  }
}
