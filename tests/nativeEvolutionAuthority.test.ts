/** Exact main authority/lifecycle protocol only. No worker/model/learning. */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import type { HostActionOriginAuthority } from "../src/shared/hostActionAuthority";
import type { NativeInstanceStatus } from "../src/shared/instanceLifecycleApi";
import { InstanceLifecycleController, type InstanceRuntimeReplacement } from "../src/main/instanceLifecycleController";
import { nativeEvolutionJobRetained, registerNativeEvolutionAuthority, transferNativeEvolutionAuthority } from "../src/main/nativeEvolutionAuthority";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-native-install-authority-")); roots.push(root);
  const issuer = {}, job = {}, source = new AbortController(); let current = true, loaded = true;
  let native: NativeInstanceStatus = { brainId: "fixture", learnedRuntimeResident: false, minimumContextTokens: 0, reconnect: [] };
  const suspend = vi.fn(async () => { native = { ...native, learnedRuntimeResident: false, unloaded: true }; return structuredClone(native); });
  const lifecycle = new InstanceLifecycleController(root, { inspect: async () => structuredClone(native),
    fit: async () => ({ brainId: "fixture", checkedAt: "fixture", allowed: true, minimumContextTokens: 0, blockers: [] }),
    load: async () => { native.learnedRuntimeResident = true; }, suspend });
  await lifecycle.load("fixture");
  const check = vi.fn(async () => { source.signal.throwIfAborted(); if (!current) throw new Error("Original policy/origin revoked"); });
  const requireLoaded = vi.fn(async () => { if (!loaded) throw new Error("Original loaded boundary absent"); });
  const authority: HostActionOriginAuthority = { revision: "exact-policy-and-origin", signal: source.signal,
    assertCurrent: async () => { await check(); await requireLoaded(); } };
  const unregister = registerNativeEvolutionAuthority(authority, { issuer, job, brainId: "fixture", isCurrent: () => true,
    requireCurrent: check, requireLoaded });
  const token = await lifecycle.beginRuntimeReplacement("fixture", "install-exact");
  return { issuer, job, source, lifecycle, authority, token, suspend, requireLoaded, unregister,
    setCurrent: (value: boolean) => { current = value; }, setLoaded: (value: boolean) => { loaded = value; } };
}

it("transfers only the exact job across its actual suspend ACK while policy/origin remain live", async () => {
  const f = await fixture(), transfer = await transferNativeEvolutionAuthority(f.authority, f.lifecycle, f.token);
  expect(nativeEvolutionJobRetained(f.issuer, f.job, "fixture", f.token)).toBe(false);
  f.suspend.mockImplementationOnce(async () => {
    expect(f.lifecycle.runtimeReplacementPhase(f.token)).toBe("suspending");
    f.setLoaded(false); await transfer.assertCurrent();
    expect(nativeEvolutionJobRetained(f.issuer, f.job, "fixture", f.token)).toBe(true);
    expect(nativeEvolutionJobRetained({}, f.job, "fixture", f.token)).toBe(false);
    expect(nativeEvolutionJobRetained(f.issuer, {}, "fixture", f.token)).toBe(false);
    expect(nativeEvolutionJobRetained(f.issuer, f.job, "fixture", JSON.parse(JSON.stringify(f.token)))).toBe(false);
    const result = { brainId: "fixture", learnedRuntimeResident: false, unloaded: true, minimumContextTokens: 0, reconnect: [] };
    f.lifecycle.acknowledgeReplacementRelease(f.token, result); return result;
  });
  await f.lifecycle.suspendRuntimeReplacement(f.token); await transfer.assertCurrent();
  f.setCurrent(false); await expect(transfer.assertCurrent()).rejects.toThrow(/policy\/origin revoked/);
  f.setCurrent(true); f.source.abort(new Error("Explicit Stop"));
  await expect(transfer.assertCurrent()).rejects.toThrow("Explicit Stop");
  expect(nativeEvolutionJobRetained(f.issuer, f.job, "fixture", f.token)).toBe(false);
  transfer.close(); f.unregister(); f.lifecycle.endRuntimeReplacement(f.token);
});

it("does not exempt a missing loaded boundary before suspension or revive external lifecycle intent", async () => {
  const f = await fixture(), transfer = await transferNativeEvolutionAuthority(f.authority, f.lifecycle, f.token);
  f.setLoaded(false); await expect(transfer.assertCurrent()).rejects.toThrow(/loaded boundary absent/);
  f.setLoaded(true); f.lifecycle.invalidateRuntimeReplacement("fixture");
  await expect(transfer.assertCurrent()).rejects.toThrow(/stopped or changed/);
  expect(nativeEvolutionJobRetained(f.issuer, f.job, "fixture", f.token)).toBe(false);
  transfer.close(); f.unregister(); f.lifecycle.endRuntimeReplacement(f.token);
});

it("refuses unissued/substituted/retired job scopes and duplicate transfer claims", async () => {
  const f = await fixture();
  await expect(transferNativeEvolutionAuthority({ ...f.authority }, f.lifecycle, f.token)).rejects.toThrow(/exact live/);
  await expect(transferNativeEvolutionAuthority(f.authority, f.lifecycle,
    { ...f.token } as InstanceRuntimeReplacement)).rejects.toThrow(/stopped or changed/);
  const transfer = await transferNativeEvolutionAuthority(f.authority, f.lifecycle, f.token);
  await expect(transferNativeEvolutionAuthority(f.authority, f.lifecycle, f.token)).rejects.toThrow(/exact live/);
  f.unregister(); await expect(transfer.assertCurrent()).rejects.toThrow(/custody changed/);
  transfer.close(); await expect(transfer.assertCurrent()).rejects.toThrow(/retired/);
  f.lifecycle.endRuntimeReplacement(f.token);
});
