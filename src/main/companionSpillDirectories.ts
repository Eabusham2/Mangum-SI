import { createHash, randomUUID } from "node:crypto";
import { opendir, realpath, stat } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, dirname, isAbsolute, join } from "node:path";

type Authority = { signal: AbortSignal; assertCurrent(): void };
type Selection = { brainId: string; deviceId: string; configSha256: string; path: string;
  source: string; pathSha256: string; expiresAt: number; authority: Authority };

/** Directory names only. A browse receipt is not a drive grant or file access. */
export class CompanionSpillDirectories {
  private readonly selections = new Map<string, Selection>();
  private async identity(path: string): Promise<{ path: string; source: string }> {
    if (!isAbsolute(path) || path.includes("\0")) throw new Error("Choose an absolute folder on the Studio host.");
    const canonical = await realpath(path), source = await stat(canonical);
    if (!source.isDirectory()) throw new Error("Choose a folder, not a file.");
    return { path: canonical, source: `${source.dev}:${source.ino}:${source.birthtimeMs}` };
  }
  async browse(input: { brainId: string; deviceId: string; configSha256: string; path?: string; offset?: number }, authority: Authority) {
    authority.signal.throwIfAborted(); authority.assertCurrent();
    const now = Date.now();
    for (const [id, row] of this.selections) if (row.expiresAt <= now || row.authority.signal.aborted) this.selections.delete(id);
    const selected = await this.identity(input.path || homedir()), offset = input.offset ?? 0;
    if (!Number.isSafeInteger(offset) || offset < 0) throw new Error("Choose a current directory page.");
    const entries: { name: string; path: string }[] = [];
    let index = 0, nextOffset: number | undefined;
    const directory = await opendir(selected.path);
    for await (const row of directory) {
      authority.signal.throwIfAborted(); authority.assertCurrent();
      if (!row.isDirectory()) continue;
      if (index++ < offset) continue;
      if (entries.length === 128) { nextOffset = index - 1; break; }
      entries.push({ name: row.name, path: join(selected.path, row.name) });
    }
    authority.signal.throwIfAborted(); authority.assertCurrent();
    const current = await this.identity(selected.path);
    if (current.path !== selected.path || current.source !== selected.source) throw new Error("That host folder changed. Browse again.");
    const id = randomUUID(), pathSha256 = createHash("sha256").update(JSON.stringify(selected)).digest("hex");
    this.selections.set(id, { ...input, ...selected, pathSha256, expiresAt: now + 10 * 60_000, authority });
    return { schemaVersion: 1, brainId: input.brainId, configSha256: input.configSha256, path: selected.path,
      ...(dirname(selected.path) !== selected.path ? { parent: dirname(selected.path) } : {}), entries,
      ...(nextOffset === undefined ? {} : { nextOffset }), review: { id, pathSha256 }, label: basename(selected.path) || selected.path };
  }
  async consume(brainId: string, deviceId: string, configSha256: string, reviews: unknown, assertCurrent: () => Promise<void>) {
    if (!Array.isArray(reviews) || !reviews.length) throw new Error("Browse and select at least one host folder first.");
    const selected: { id: string; row: Selection }[] = [], paths = new Set<string>();
    for (const value of reviews) {
      if (!value || typeof value !== "object" || Array.isArray(value) || Object.keys(value).sort().join(",") !== "pathSha256,reviewId")
        throw new Error("Confirm only the exact host-folder reviews.");
      const { reviewId, pathSha256 } = value as Record<string, unknown>;
      const row = typeof reviewId === "string" ? this.selections.get(reviewId) : undefined;
      if (!row || row.brainId !== brainId || row.deviceId !== deviceId || row.configSha256 !== configSha256 ||
          row.pathSha256 !== pathSha256 || row.expiresAt <= Date.now() || paths.has(row.path))
        throw new Error("A host-folder review changed or expired. Browse it again.");
      row.authority.signal.throwIfAborted(); row.authority.assertCurrent(); await assertCurrent();
      const current = await this.identity(row.path);
      if (current.path !== row.path || current.source !== row.source) throw new Error("The selected host folder changed. Browse it again.");
      selected.push({ id: reviewId as string, row }); paths.add(row.path);
    }
    await assertCurrent();
    for (const { id, row } of selected) { row.authority.signal.throwIfAborted(); row.authority.assertCurrent(); this.selections.delete(id); }
    return { paths: [...paths], assertCurrent: async () => {
      for (const { row } of selected) {
        row.authority.signal.throwIfAborted(); row.authority.assertCurrent();
        if (row.expiresAt <= Date.now()) throw new Error("The host-folder review expired before authorization.");
        const current = await this.identity(row.path);
        if (current.path !== row.path || current.source !== row.source) throw new Error("The selected host folder changed before authorization.");
      }
    } };
  }
}
