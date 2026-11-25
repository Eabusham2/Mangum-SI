/** Real Repository FIFO/ticket mechanics with inert issued-selection stand-ins.
 * File/learned-state authentication is deliberately not claimed by this test. */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { BrainRepository, type NativeEvolutionInstallationWriter } from "../src/main/brainRepository";
import { withBrainWrite } from "../src/main/brainWriteCoordinator";
import type { VerifiedNativeEvolutionSelection } from "../src/main/ultraNativeEvolution";

const selected = vi.hoisted(() => new WeakMap<object, { brainDirectory: string }>());
vi.mock("../src/main/ultraNativeEvolution", async importOriginal => ({
  ...await importOriginal<typeof import("../src/main/ultraNativeEvolution")>(),
  nativeEvolutionSelectionCustody: (value: object) => {
    const entry = selected.get(value); if (!entry) throw new Error("Unissued fixture selection"); return entry;
  }
}));
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(yes => { resolve = yes; }); return { promise, resolve }; }
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-native-install-writer-")); roots.push(root);
  const repository = new BrainRepository(root), selection = Object.freeze({ brainId: "fixture", candidateId: "a".repeat(32), operation: "promote" as const });
  selected.set(selection, { brainDirectory: repository.brainDirectory("fixture") });
  return { repository, selection };
}

it("holds one actual FIFO across snapshot/suspend/restore/ACK/reload; another writer cannot lose a host update", async () => {
  const f = await fixture(), entered = deferred<void>(), resume = deferred<void>(), log: string[] = [];
  let ledger = "before", sampled = "";
  const installation = f.repository.withNativeEvolutionInstallation(f.selection, "install-fifo", async writer => {
    for (const phase of ["snapshot", "suspend", "restore", "ack", "reload"]) {
      await f.repository.runNativeEvolutionWriter(writer, "fixture", async () => {
        log.push(phase);
        if (phase === "snapshot") { sampled = ledger; entered.resolve(); await resume.promise; }
        if (phase === "restore") ledger = sampled;
      });
    }
  });
  await entered.promise;
  const other = withBrainWrite(f.repository, "fixture", async () => { log.push("other"); ledger = "later real update"; });
  await new Promise<void>(resolve => setImmediate(resolve)); expect(log).toEqual(["snapshot"]);
  resume.resolve(); await installation; await other;
  expect(log).toEqual(["snapshot", "suspend", "restore", "ack", "reload", "other"]);
  expect(ledger).toBe("later real update");
});

it("refuses forged, escaped, foreign and reentrant capabilities rather than bypassing the normal writer", async () => {
  const f = await fixture(), available = deferred<NativeEvolutionInstallationWriter>(), attackFinished = deferred<void>();
  // This continuation is created outside the install's AsyncLocalStorage.
  const unrelated = (async () => {
    const writer = await available.promise;
    await expect(f.repository.runNativeEvolutionWriter(writer, "fixture", async () => undefined)).rejects.toThrow(/same-async-scope/);
    attackFinished.resolve();
  })();
  let escaped!: NativeEvolutionInstallationWriter;
  await f.repository.withNativeEvolutionInstallation(f.selection, "install-capability", async writer => {
    escaped = writer; available.resolve(writer); await attackFinished.promise;
    await expect(f.repository.runNativeEvolutionWriter({ ...writer }, "fixture", async () => undefined)).rejects.toThrow(/same-async-scope/);
    await expect(f.repository.runNativeEvolutionWriter(writer, "foreign", async () => undefined)).rejects.toThrow(/same-async-scope/);
    await f.repository.runNativeEvolutionWriter(writer, "fixture", async () => {
      await expect(f.repository.runNativeEvolutionWriter(writer, "fixture", async () => undefined)).rejects.toThrow(/cannot reenter/);
      await expect(f.repository.withNativeEvolutionInstallation(f.selection, "nested", async () => undefined)).rejects.toThrow(/another replacement writer/);
    });
  });
  await unrelated;
  await expect(f.repository.runNativeEvolutionWriter(escaped, "fixture", async () => undefined)).rejects.toThrow(/same-async-scope/);
  await expect(f.repository.withNativeEvolutionInstallation({ ...f.selection } as VerifiedNativeEvolutionSelection,
    "forged", async () => undefined)).rejects.toThrow(/Unissued fixture/);
});

it("retains FIFO while an unawaited owned transfer settles, including exceptional scope exit", async () => {
  const f = await fixture(), entered = deferred<void>(), finish = deferred<void>(), log: string[] = [];
  const installation = f.repository.withNativeEvolutionInstallation(f.selection, "install-cleanup", async writer => {
    void f.repository.runNativeEvolutionWriter(writer, "fixture", async () => { entered.resolve(); await finish.promise; log.push("retired"); });
    await entered.promise; throw new Error("outer failed");
  });
  const observed = expect(installation).rejects.toThrow("outer failed");
  await entered.promise;
  const other = withBrainWrite(f.repository, "fixture", async () => { log.push("other"); });
  await new Promise<void>(resolve => setImmediate(resolve)); expect(log).toEqual([]);
  finish.resolve(); await observed; await other; expect(log).toEqual(["retired", "other"]);
});

it("never issues a ticket to an aborted install waiting behind an existing writer", async () => {
  const f = await fixture(), entered = deferred<void>(), release = deferred<void>(), body = vi.fn(async () => undefined);
  const existing = withBrainWrite(f.repository, "fixture", async () => { entered.resolve(); await release.promise; }); await entered.promise;
  const control = new AbortController(), installation = f.repository.withNativeEvolutionInstallation(f.selection, "install-aborted", body, control.signal);
  const observed = expect(installation).rejects.toThrow("explicit Stop"); control.abort(new Error("explicit Stop"));
  await observed; expect(body).not.toHaveBeenCalled(); release.resolve(); await existing;
});
