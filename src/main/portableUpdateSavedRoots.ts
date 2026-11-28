import { lstat, readdir, realpath } from "node:fs/promises";
import { isAbsolute, join } from "node:path";
import type { BrainDocument } from "../shared/types";

interface SavedRootCatalog {
  root: string;
  get(id: string, hydrateActivity: false): Promise<Pick<BrainDocument, "id" | "config">>;
}

const brainDirectoryName = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/u;

async function inventory(root: string) {
  const base = await lstat(root, { bigint: true });
  if (!base.isDirectory() || base.isSymbolicLink()) throw new Error("Saved catalog is not an owned directory.");
  const entries = await readdir(root, { withFileTypes: true });
  const ids: string[] = [], identities = [`${base.dev}:${base.ino}`];
  for (const entry of entries.sort((a, b) => a.name.localeCompare(b.name))) {
    if (!brainDirectoryName.test(entry.name) || !entry.isDirectory() && !entry.isSymbolicLink()) continue;
    const actual = await lstat(join(root, entry.name), { bigint: true });
    if (!actual.isDirectory() || actual.isSymbolicLink()) throw new Error("A saved catalog directory changed or was redirected.");
    ids.push(entry.name); identities.push(`${entry.name}:${actual.dev}:${actual.ino}`);
  }
  return { ids, identity: JSON.stringify(identities) };
}

/** The ordinary Library list skips unreadable records for display. Updating
 * the runtime cannot use that lossy view to decide what is safe to replace. */
export async function portableUpdateSavedRoots(catalog: SavedRootCatalog): Promise<string[]> {
  try {
    const original = await inventory(catalog.root);
    const roots = new Set<string>();
    for (const id of original.ids) {
      const brain = await catalog.get(id, false);
      if (brain.id !== id || !brain.config) throw new Error("A saved configuration did not match its catalog identity.");
      const paths = brain.config.deviceResources?.storageDirectories;
      if (paths === undefined) continue;
      if (!Array.isArray(paths)) throw new Error("A saved storage selection is not verifiable.");
      for (const path of paths) {
        if (typeof path !== "string" || !isAbsolute(path) || path.includes("\0")) throw new Error("Invalid saved storage root.");
        const resolved = await realpath(path);
        if (!(await lstat(resolved)).isDirectory()) throw new Error("A saved storage root is not a directory.");
        roots.add(resolved);
      }
    }
    if ((await inventory(catalog.root)).identity !== original.identity) throw new Error("The saved catalog changed during review.");
    return [...roots].sort();
  } catch (cause) {
    throw new Error("Studio could not verify all saved storage roots before this in-place update. Reconnect configured storage or create an updated portable copy instead.", { cause });
  }
}
