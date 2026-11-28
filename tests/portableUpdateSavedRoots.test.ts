import { mkdir, mkdtemp, realpath, rm, symlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it, vi } from "vitest";
import { portableUpdateSavedRoots } from "../src/main/portableUpdateSavedRoots";
import { DEFAULT_CONFIG } from "../src/shared/types";
import { DEFAULT_DEVICE_RESOURCE_SETTINGS } from "../src/shared/deviceResources";

function document(id: string, roots: string[]) {
  return { id, config: { ...DEFAULT_CONFIG, deviceResources: { ...DEFAULT_DEVICE_RESOURCE_SETTINGS, storageDirectories: roots } } };
}

it("protects the exact canonical storage paths for every saved brain, even if spill is disabled", async () => {
  const area = await mkdtemp(join(tmpdir(), "omni-portable-protected-roots-"));
  const root = join(area, "brains"), data = join(area, "saved-spill"), other = join(area, "other-spill");
  try {
    await Promise.all([mkdir(join(root, "brain-a"), { recursive: true }), mkdir(join(root, "brain-b"), { recursive: true }),
      mkdir(join(root, ".internal"), { recursive: true }), mkdir(data), mkdir(other)]);
    const get = vi.fn(async (id: string) => document(id, id === "brain-a" ? [data] : [data, other]));
    expect(await portableUpdateSavedRoots({ root, get })).toEqual([await realpath(other), await realpath(data)].sort());
    expect(get.mock.calls).toEqual([["brain-a", false], ["brain-b", false]]);
  } finally { await rm(area, { recursive: true, force: true }); }
});

it("refuses an unverifiable saved document, hidden redirected owner, or changing catalog", async () => {
  const area = await mkdtemp(join(tmpdir(), "omni-portable-uncertain-roots-"));
  const root = join(area, "brains");
  try {
    await mkdir(join(root, "brain-a"), { recursive: true });
    await expect(portableUpdateSavedRoots({ root, get: async () => { throw new Error("inert unreadable brain"); } })).rejects.toThrow(/saved storage roots/);
    await expect(portableUpdateSavedRoots({ root, get: async id => document(id, [join(area, "unavailable")]) })).rejects.toThrow(/saved storage roots/);
    await expect(portableUpdateSavedRoots({ root, get: async id => { await mkdir(join(root, "brain-b")); return document(id, []); } })).rejects.toThrow(/saved storage roots/);
    const get = vi.fn(async (id: string) => document(id, []));
    await symlink(join(root, "brain-a"), join(root, "redirected-brain"), "dir");
    await expect(portableUpdateSavedRoots({ root, get })).rejects.toThrow(/saved storage roots/);
    expect(get).not.toHaveBeenCalled();
  } finally { await rm(area, { recursive: true, force: true }); }
});
