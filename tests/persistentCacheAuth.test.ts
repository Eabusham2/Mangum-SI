import { mkdtemp, realpath, readFile, rm, chmod, writeFile, lstat } from "node:fs/promises";
import { join, resolve } from "node:path";
import { tmpdir } from "node:os";
import { spawnSync } from "node:child_process";
import { describe, expect, it, vi } from "vitest";
import { PersistentCacheAuthStore } from "../src/main/persistentCacheAuthStore";
import { EngineSupervisor } from "../src/main/engineSupervisor";

async function temporaryRoot(): Promise<string> { return realpath(await mkdtemp(join(tmpdir(), "omni-private-cache-auth-"))); }

const python = [process.env.OMNI_PYTHON, "python3", "python"].filter((value): value is string => Boolean(value)).find(command =>
  spawnSync(command, ["-c", "import sys;raise SystemExit(sys.version_info < (3,10))"], { encoding: "utf8" }).status === 0);

const metadataWorker = String.raw`
import sys,os,json,types,hashlib
sys.path.insert(0,${JSON.stringify(resolve("engine"))})
from cache_auth_bootstrap import capture_owned_cache_auth_bootstrap,bootstrap_owner
bootstrap=capture_owned_cache_auth_bootstrap()
package=types.ModuleType("metadata_auth_child")
package.__path__=[${JSON.stringify(resolve("engine/omni_core"))}]
sys.modules[package.__name__]=package
from metadata_auth_child import persistent_cache_auth as auth,checkpoint_cache_anchor as anchors
class Lease:
 def release(self): pass
class Policy:
 def reserve_ram(self,*args): return Lease()
class Decoder:
 def _generation_signature(self,*args,**kwargs): return ("metadata-only-verified-epoch",0)
class Brain:
 def __init__(self):
  self.brain_id="brain-a";self.resource_policy=Policy();self.decoder=Decoder()
  self.mutable_state_manifest={"activeGeneration":"verified-generation-1","sha256":"a"*64}
  self.memory=types.SimpleNamespace(persistence_manifest={"sha256":"b"*64})
  self.ultra_state_manifest=None;self._connected_graph_states=None
class Worker:
 worker_role="neural"
 def __init__(self,brain): self.brains={brain.brain_id:brain}
brain=Brain();worker=Worker(brain)
anchors.note_verified_checkpoint_load(brain)
auth.register_cache_auth_worker(worker,bootstrap);auth.bind_cache_auth_brain(worker,brain)
anchor=anchors.current_checkpoint_anchor(brain)
claims={name:hashlib.sha256(name.encode()).hexdigest() for name in auth._DIGESTS}
claims.update(sourceSha256=auth.persistent_cache_source_sha256(brain,anchor),cut=32)
for line in sys.stdin:
 request=json.loads(line);method=request["method"]
 if method=="probe_sign": result=auth.sign_persistent_cache(brain,anchor,claims)
 elif method=="probe_verify": result=auth.verify_persistent_cache(brain,anchor,claims,request["params"].get("proof"))
 elif method=="probe_revoke": result=auth.revoke_persistent_cache(brain)
 else: result={"bootstrapOwner":bootstrap_owner(bootstrap),"torchImported":"torch" in sys.modules,"fdCleared":"OMNI_PERSISTENT_CACHE_AUTH_FD" not in os.environ}
 print(json.dumps({"jsonrpc":"2.0","id":request["id"],"result":result}),flush=True)
 if method=="shutdown": break
`;

type Probe = {
  spawnCandidate(candidate: { command: string; prefix: string[] }, source: undefined, direct: boolean): Promise<void>;
  rawRequest(method: string, params: Record<string, unknown>, timeout: number): Promise<unknown>;
};
async function startProbe(root: string, role: "neural" | "inspection" = "neural"): Promise<EngineSupervisor> {
  if (!python) throw new Error("Metadata-only Python runtime unavailable.");
  const engine = new EngineSupervisor({ appPath: process.cwd(), persistentCacheAuthRoot: root,
    memoryOwnerMode: "brain-worker-family", memoryOwnerBrainId: "brain-a", memoryOwnerSession: "00000000-0000-0000-0000-000000000001" }, role);
  await (engine as unknown as Probe).spawnCandidate({ command: python, prefix: ["-u", "-c", metadataWorker] }, undefined, true);
  return engine;
}

describe("Installation-private persistent cache authentication", () => {
  it("keeps keys private across store reconstruction and rotates only the independent epoch", async () => {
    const folder = await temporaryRoot(), root = join(folder, "private");
    try {
      const store = new PersistentCacheAuthStore(root), first = await store.bootstrap("brain-a");
      expect(first?.secret?.length).toBe(44);
      const next = await new PersistentCacheAuthStore(root).bootstrap("brain-a");
      expect(next?.keyId).toBe(first?.keyId);
      expect(next?.authorityPath).toBe(join(root, "brain-a.key.json"));
      const epoch = JSON.parse(await readFile(first!.epochPath, "utf8")) as { epoch: string };
      expect(await store.revoke("brain-a")).toBe(true);
      const changed = JSON.parse(await readFile(first!.epochPath, "utf8")) as { epoch: string };
      expect(changed.epoch).not.toBe(epoch.epoch);
      expect((await store.bootstrap("brain-a"))?.keyId).toBe(first?.keyId);
      if (process.platform !== "win32") {
        expect((await lstat(root)).mode & 0o077).toBe(0);
        expect((await lstat(first!.authorityPath)).mode & 0o077).toBe(0);
      }
    } finally { await rm(folder, { recursive: true, force: true }); }
  });

  it("corrupt or inaccessible keys permit only private revocation and never revive the old epoch", async () => {
    const folder = await temporaryRoot(), root = join(folder, "private");
    try {
      const store = new PersistentCacheAuthStore(root), first = await store.bootstrap("brain-a");
      const key = await readFile(first!.authorityPath, "utf8"), epoch = await readFile(first!.epochPath, "utf8");
      await writeFile(first!.authorityPath, "{}", { mode: 0o600 });
      const unavailable = await store.bootstrap("brain-a");
      expect(unavailable?.keyId).toBeNull(); expect(unavailable?.secret).toBeNull();
      expect(unavailable?.epochPath).toBe(first?.epochPath);
      expect(await store.revoke("brain-a")).toBe(true);
      await writeFile(first!.authorityPath, key, { mode: 0o600 });
      expect(await readFile(first!.epochPath, "utf8")).not.toBe(epoch);
      expect((await store.bootstrap("brain-a"))?.keyId).toBe(first?.keyId);
    } finally { await rm(folder, { recursive: true, force: true }); }
  });

  it("bounds metadata under existing admission and does not hide revocation failure", async () => {
    const folder = await temporaryRoot(), root = join(folder, "private"), admit = vi.fn(async () => undefined);
    try {
      const store = new PersistentCacheAuthStore(root, admit);
      await store.bootstrap("brain-a");
      expect(admit).toHaveBeenCalledWith("brain-a", 32768);
      admit.mockRejectedValue(new Error("existing metadata allocation unavailable"));
      expect((await store.bootstrap("brain-a"))?.secret).toBeNull();
      await expect(store.revoke("brain-a")).rejects.toThrow("existing metadata allocation unavailable");
      await expect(store.revoke("../foreign")).rejects.toThrow("Invalid private cache authority owner");
    } finally { await rm(folder, { recursive: true, force: true }); }
  });

  it("packages exact bootstrap/signer source and captures the private pipe before SDK or neural imports", async () => {
    const worker = await readFile(resolve("engine/worker.py"), "utf8");
    expect(worker.indexOf("_PERSISTENT_CACHE_BOOTSTRAP = capture_owned_cache_auth_bootstrap()")).toBeLessThan(worker.indexOf("from accelerator_bootstrap import"));
    expect(worker.indexOf("--managed-memory-inventory")).toBeLessThan(worker.indexOf("_PERSISTENT_CACHE_BOOTSTRAP ="));
    expect(worker).toContain("register_cache_auth_worker(self, _PERSISTENT_CACHE_BOOTSTRAP)");
    const posix = await readFile(resolve("scripts/build-engine-posix.sh"), "utf8");
    const windows = await readFile(resolve("scripts/build-engine.ps1"), "utf8");
    expect(posix).toContain("engine/cache_auth_bootstrap.py:.");
    expect(posix).toContain("engine/omni_core/persistent_cache_auth.py:omni_core");
    expect(posix).toContain("engine/omni_core/authenticated_prefix_index.py:omni_core");
    expect(windows).toContain("engine\\cache_auth_bootstrap.py');.");
    expect(windows).toContain("engine\\omni_core\\persistent_cache_auth.py');omni_core");
    expect(windows).toContain("engine\\omni_core\\authenticated_prefix_index.py');omni_core");
  });

  it.skipIf(process.platform === "win32")("does not trust a publicly accessible authority file", async () => {
    const folder = await temporaryRoot(), root = join(folder, "private");
    try {
      const store = new PersistentCacheAuthStore(root), first = await store.bootstrap("brain-a");
      await chmod(first!.authorityPath, 0o644);
      expect((await store.bootstrap("brain-a"))?.secret).toBeNull();
      expect(await store.revoke("brain-a")).toBe(true);
    } finally { await rm(folder, { recursive: true, force: true }); }
  });

  it.skipIf(!python)("uses actual trusted fd3 to verify across two cold metadata-only Python processes", async () => {
    const folder = await temporaryRoot(), root = join(folder, "private");
    let first: EngineSupervisor | undefined, second: EngineSupervisor | undefined;
    try {
      first = await startProbe(root);
      const probe = first as unknown as Probe;
      expect(await probe.rawRequest("health", {}, 10000)).toEqual({ bootstrapOwner: "brain-a", torchImported: false, fdCleared: true });
      const proof = await probe.rawRequest("probe_sign", {}, 10000) as Record<string, unknown>;
      expect(proof?.format).toBe("omni-device-private-prefix-proof");
      expect(proof).not.toHaveProperty("secret"); expect(proof).not.toHaveProperty("authorityPath");
      await first.stop(); first = undefined;
      second = await startProbe(root);
      const next = second as unknown as Probe;
      expect(await next.rawRequest("probe_verify", { proof }, 10000)).toBe(true);
      expect(await next.rawRequest("probe_revoke", {}, 10000)).toBe(true);
      expect(await next.rawRequest("probe_verify", { proof }, 10000)).toBe(false);
    } finally { await first?.stop(); await second?.stop(); await rm(folder, { recursive: true, force: true }); }
  }, 30000);

  it.skipIf(!python)("clears inherited fd selection and withholds authority from inspection workers", async () => {
    const folder = await temporaryRoot(), root = join(folder, "private");
    const previous = process.env.OMNI_PERSISTENT_CACHE_AUTH_FD;
    process.env.OMNI_PERSISTENT_CACHE_AUTH_FD = "99";
    let engine: EngineSupervisor | undefined;
    try {
      engine = await startProbe(root, "inspection");
      const reply = await (engine as unknown as Probe).rawRequest("health", {}, 10000);
      expect(reply).toEqual({ bootstrapOwner: null, torchImported: false, fdCleared: false });
      expect(await (engine as unknown as Probe).rawRequest("probe_sign", {}, 10000)).toBeNull();
    } finally {
      if (previous === undefined) delete process.env.OMNI_PERSISTENT_CACHE_AUTH_FD;
      else process.env.OMNI_PERSISTENT_CACHE_AUTH_FD = previous;
      await engine?.stop(); await rm(folder, { recursive: true, force: true });
    }
  }, 30000);

  it.skipIf(!python)("revokes through a real unavailable-key launch before recovery can reuse an old proof", async () => {
    const folder = await temporaryRoot(), root = join(folder, "private");
    let engine: EngineSupervisor | undefined;
    try {
      engine = await startProbe(root);
      const proof = await (engine as unknown as Probe).rawRequest("probe_sign", {}, 10000);
      await engine.stop(); engine = undefined;
      const keyPath = join(root, "brain-a.key.json"), original = await readFile(keyPath, "utf8");
      await writeFile(keyPath, "{}", { mode: 0o600 });
      engine = await startProbe(root);
      expect(await (engine as unknown as Probe).rawRequest("probe_sign", {}, 10000)).toBeNull();
      expect(await (engine as unknown as Probe).rawRequest("probe_revoke", {}, 10000)).toBe(true);
      await engine.stop(); engine = undefined;
      await writeFile(keyPath, original, { mode: 0o600 });
      engine = await startProbe(root);
      expect(await (engine as unknown as Probe).rawRequest("probe_verify", { proof }, 10000)).toBe(false);
    } finally { await engine?.stop(); await rm(folder, { recursive: true, force: true }); }
  }, 30000);
});
