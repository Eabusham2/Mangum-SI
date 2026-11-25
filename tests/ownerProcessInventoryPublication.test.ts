/** Inert SQLite + stdlib reader interop; no OS census or neural/runtime launch. */
import { execFileSync } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it } from "vitest";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";

const cleanups: Array<() => Promise<void> | void> = [];
afterEach(async () => { for (const cleanup of cleanups.splice(0).reverse()) await cleanup(); });
async function fixture() {
  const folder = await mkdtemp(join(tmpdir(), "omni-owner-pid-metadata-"));
  cleanups.push(() => rm(folder, { recursive: true, force: true }));
  const path = join(folder, "resource.sqlite3"), registry = new SharedResourceRegistry(path);
  cleanups.push(() => registry.close());
  registry.observeSaved("a", 1000);
  return { path, registry };
}
function publication(sequence = 1) {
  return { sampledAtMs: 100, collectionSequence: sequence, rootPid: process.pid, rootBirthToken: "darwin:100:1",
    owners: [{ brainId: "a", processes: [{ pid: process.pid + 10000, birthToken: "darwin:101:2" }] }, { brainId: "prepared-merge", processes: [] }] };
}
const readPython = String.raw`
import importlib.util,json,sys
from pathlib import Path
engine=Path(sys.argv[1]);sys.path.insert(0,str(engine))
spec=importlib.util.spec_from_file_location("_pure_custody_reader",engine/"omni_core"/"owner_process_inventory.py")
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
value=module.read_owner_process_inventory(path=sys.argv[2],session=sys.argv[3],actor=sys.argv[4],root_pid=int(sys.argv[5]))
print(json.dumps({"sequence":value.sequence,"actor":value.actor,"root":value.root_pid,"owners":value.owners,"neuralImported":"torch" in sys.modules}))
`;

describe("main-issued process custody metadata", () => {
  it("publishes the exact schema consumed by the actual pure Python reader without granting RAM", async () => {
    const { registry, path } = await fixture();
    registry.publishOwnerProcessInventory(publication());
    const output = execFileSync("python3", ["-c", readPython, join(process.cwd(), "engine"), path,
      registry.inventorySession, "prepared-merge", String(process.pid)], { encoding: "utf8", timeout: 5000 });
    expect(JSON.parse(output)).toEqual({ sequence: 1, actor: "prepared-merge", root: process.pid,
      owners: { a: { [process.pid + 10000]: "darwin:101:2" }, "prepared-merge": {} }, neuralImported: false });
    const db = new DatabaseSync(path); cleanups.push(() => db.close());
    expect(db.prepare("SELECT owner,ram FROM owners ORDER BY owner").all()).toEqual([{ owner: "a", ram: null }]);
    expect(registry.status().globalRamCeilingBytes).toBeNull();
  });
  it("accepts an unknown empty prepared target but rejects any PID claim before its saved owner exists", async () => {
    const { registry, path } = await fixture();
    registry.publishOwnerProcessInventory(publication());
    const next = publication(2); next.owners[1]!.processes.push({ pid: process.pid + 20000, birthToken: "darwin:102:3" });
    expect(() => registry.publishOwnerProcessInventory(next)).toThrow(/saved resource owner/);
    const db = new DatabaseSync(path); cleanups.push(() => db.close());
    expect(db.prepare("SELECT collection_sequence FROM managed_process_sessions").get()).toEqual({ collection_sequence: 1 });
    expect(db.prepare("SELECT owner FROM owners WHERE owner='prepared-merge'").get()).toBeUndefined();
  });
  it("preserves exact current main session/root birth and rejects stale, repeated or cross-owner PIDs", async () => {
    const { registry, path } = await fixture();
    registry.publishOwnerProcessInventory(publication(2));
    expect(registry.publishOwnerProcessInventory(publication(2)).collectionSequence).toBe(2);
    expect(() => registry.publishOwnerProcessInventory(publication(1))).toThrow(/superseded/);
    const changed = publication(2); changed.sampledAtMs++;
    expect(() => registry.publishOwnerProcessInventory(changed)).toThrow(/changed/);
    const root = publication(3); root.rootBirthToken = "darwin:999:1";
    expect(() => registry.publishOwnerProcessInventory(root)).toThrow(/incarnation/);
    const duplicate = publication(3); duplicate.owners[1]!.processes.push({ ...duplicate.owners[0]!.processes[0]! });
    expect(() => registry.publishOwnerProcessInventory(duplicate)).toThrow(/two brains/);
    const db = new DatabaseSync(path); cleanups.push(() => db.close());
    expect(db.prepare("SELECT collection_sequence FROM managed_process_sessions").get()).toEqual({ collection_sequence: 2 });
  });
});
