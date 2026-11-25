import { mkdir, mkdtemp, readFile, realpath, rm, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { describe, expect, it, vi } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { PersistentCacheAuthStore } from "../src/main/persistentCacheAuthStore";
import { DEFAULT_CONFIG } from "../src/shared/types";

describe("Fail-closed private cache retirement before exact host removal", () => {
  for (const operation of ["trash", "permanent", "beta"] as const) {
    it(`rotates the private epoch before ${operation}, and refuses removal when revocation fails`, async () => {
      const folder = await realpath(await mkdtemp(join(tmpdir(), "omni-cache-remove-")));
      const auth = new PersistentCacheAuthStore(join(folder, "private"));
      let denied = true;
      let repository: BrainRepository;
      const before = vi.fn(async (brainId: string) => {
        expect((await stat(repository.brainDirectory(brainId))).isDirectory()).toBe(true);
        if (denied) throw new Error("private epoch revocation unavailable");
        await auth.revoke(brainId);
      });
      repository = new BrainRepository(join(folder, "brains"), undefined, { beforeRemoveBrain: before });
      try {
        await repository.initialize();
        const brain = operation === "beta" ? { id: "managed-beta", name: "Old beta" }
          : await repository.create({ ...DEFAULT_CONFIG, name: "Metadata-only removal fixture" });
        const directory = repository.brainDirectory(brain.id);
        if (operation === "beta") {
          await mkdir(directory, { recursive: true });
          await writeFile(join(directory, "brain.json"), JSON.stringify({ schemaVersion: 1, id: brain.id, name: brain.name }));
        }
        const bootstrap = await auth.bootstrap(brain.id);
        const old = await readFile(bootstrap.epochPath, "utf8");
        const remove = () => operation === "trash" ? repository.remove(brain.id) : operation === "beta"
          ? repository.deleteManagedBetaBrains([brain.id], true)
          : repository.permanentlyDeleteInstance({ brainId: brain.id, acknowledgedIrreversible: true,
            typedName: brain.name, finalConfirmation: `PERMANENTLY DELETE ${brain.name}` });
        await expect(remove()).rejects.toThrow("private epoch revocation unavailable");
        expect((await stat(directory)).isDirectory()).toBe(true);
        expect(await readFile(bootstrap.epochPath, "utf8")).toBe(old);
        denied = false;
        await remove();
        expect(await readFile(bootstrap.epochPath, "utf8")).not.toBe(old);
        await expect(stat(directory)).rejects.toMatchObject({ code: "ENOENT" });
        expect(before).toHaveBeenCalledTimes(2);
      } finally { await rm(folder, { recursive: true, force: true }); }
    });
  }

  it("does not revoke an identity before the existing irreversible confirmation succeeds", async () => {
    const folder = await realpath(await mkdtemp(join(tmpdir(), "omni-cache-confirm-"))), before = vi.fn(async () => undefined);
    try {
      const repository = new BrainRepository(join(folder, "brains"), undefined, { beforeRemoveBrain: before });
      const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Keep until confirmed" });
      await expect(repository.permanentlyDeleteInstance({ brainId: brain.id, acknowledgedIrreversible: true,
        typedName: "wrong name", finalConfirmation: `PERMANENTLY DELETE ${brain.name}` })).rejects.toThrow(/typed instance name/);
      expect(before).not.toHaveBeenCalled();
    } finally { await rm(folder, { recursive: true, force: true }); }
  });
});
