/** Lifecycle/transport protocol only: no worker, brain, model or learning. */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { InstanceLifecycleController, type InstanceRuntimeReplacement } from "../src/main/instanceLifecycleController";
import type { NativeInstanceStatus } from "../src/shared/instanceLifecycleApi";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-native-install-lifecycle-")); roots.push(root);
  let native: NativeInstanceStatus = { brainId: "fixture", learnedRuntimeResident: false, minimumContextTokens: 0, reconnect: [] };
  let token: InstanceRuntimeReplacement | undefined;
  const load = vi.fn(async () => { native.learnedRuntimeResident = true; });
  const suspend = vi.fn(async () => {
    native = { ...native, learnedRuntimeResident: false, unloaded: true };
    if (token) controller.acknowledgeReplacementRelease(token, native);
    controller.workerClosed("fixture");
    return structuredClone(native);
  });
  const controller = new InstanceLifecycleController(root, { inspect: async () => structuredClone(native), load, suspend,
    fit: async () => ({ brainId: "fixture", checkedAt: "fixture", allowed: true, minimumContextTokens: 0, blockers: [] }) });
  return { controller, load, suspend, setToken: (value: InstanceRuntimeReplacement | undefined) => { token = value; } };
}

it("correlates real suspend ACK and reloads only the same previously admitted owner once", async () => {
  const f = await fixture(); await f.controller.load("fixture");
  const token = await f.controller.beginRuntimeReplacement("fixture", "install-one"); f.setToken(token);
  await f.controller.status("fixture"); await f.controller.status("fixture");
  f.controller.requireRuntimeReplacement(token); // status revisions are not intent.
  expect(f.controller.runtimeReplacementWasLoaded(token)).toBe(true);
  await f.controller.suspendRuntimeReplacement(token);
  expect(await f.controller.reloadRuntimeReplacement(token)).toMatchObject({ phase: "loaded", learnedRuntimeResident: true });
  expect(f.load).toHaveBeenCalledTimes(2); expect(f.suspend).toHaveBeenCalledOnce();
  await expect(f.controller.reloadRuntimeReplacement(token)).rejects.toThrow(/already consumed/);
  f.controller.endRuntimeReplacement(token);
  expect(() => f.controller.requireRuntimeReplacement(token)).toThrow(/stopped or changed/);
});

it("keeps an originally unloaded source unloaded without inventing a suspend ACK", async () => {
  const f = await fixture();
  const token = await f.controller.beginRuntimeReplacement("fixture", "install-unloaded");
  expect(f.controller.runtimeReplacementWasLoaded(token)).toBe(false);
  await f.controller.suspendRuntimeReplacement(token);
  expect(await f.controller.reloadRuntimeReplacement(token)).toMatchObject({ phase: "unloaded", learnedRuntimeResident: false });
  expect(f.load).not.toHaveBeenCalled(); expect(f.suspend).not.toHaveBeenCalled();
  f.controller.endRuntimeReplacement(token);
});

it("cannot convert serialized data, a stale operation or another brain into lifecycle authority", async () => {
  const f = await fixture(), token = await f.controller.beginRuntimeReplacement("fixture", "install-custody");
  expect(() => f.controller.requireRuntimeReplacement(JSON.parse(JSON.stringify(token)))).toThrow(/stopped or changed/);
  await expect(f.controller.load("foreign", undefined, token)).rejects.toThrow(/Foreign/);
  f.controller.invalidateRuntimeReplacement("fixture");
  await expect(f.controller.reloadRuntimeReplacement(token)).rejects.toThrow(/stopped or changed/);
  expect(f.load).not.toHaveBeenCalled(); f.controller.endRuntimeReplacement(token);
});

it("an explicit Unload coalescing with install suspension still invalidates restart intent", async () => {
  const f = await fixture(); await f.controller.load("fixture");
  const token = await f.controller.beginRuntimeReplacement("fixture", "install-race");
  let release!: () => void;
  f.suspend.mockImplementationOnce(async () => {
    await new Promise<void>(resolve => { release = resolve; });
    const result = { brainId: "fixture", learnedRuntimeResident: false, minimumContextTokens: 0, reconnect: [], unloaded: true };
    expect(() => f.controller.acknowledgeReplacementRelease(token, result)).toThrow(/stopped or changed/);
    return result;
  });
  const replacing = f.controller.suspendRuntimeReplacement(token);
  await vi.waitFor(() => expect(release).toBeTypeOf("function"));
  const userUnload = f.controller.unload("fixture"); release();
  await expect(replacing).rejects.toThrow(/stopped or changed/); await userUnload;
  await expect(f.controller.reloadRuntimeReplacement(token)).rejects.toThrow(/stopped or changed/);
  expect(f.load).toHaveBeenCalledOnce(); f.controller.endRuntimeReplacement(token);
});

it("unexpected worker release invalidates replacement instead of manufacturing an ACK", async () => {
  const f = await fixture(); await f.controller.load("fixture");
  const token = await f.controller.beginRuntimeReplacement("fixture", "install-worker-race");
  f.controller.workerClosed("fixture");
  expect(() => f.controller.requireRuntimeReplacement(token)).toThrow(/stopped or changed/);
  await expect(f.controller.reloadRuntimeReplacement(token)).rejects.toThrow(/stopped or changed/);
  expect(f.load).toHaveBeenCalledOnce(); f.controller.endRuntimeReplacement(token);
});
