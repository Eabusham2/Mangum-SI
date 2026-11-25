import { expect, it, vi } from "vitest";
import { detachBuildSource } from "../src/renderer/src/buildSourceRemoval";
it("does not hide an attached source until native detachment succeeds", async () => {
  let finish!: (value: boolean) => void;
  const discard = vi.fn(() => new Promise<boolean>(resolve => { finish = resolve; })), removed = vi.fn();
  const pending = detachBuildSource({ id: "owned-source", kind: "files" }, discard, removed);
  expect(removed).not.toHaveBeenCalled(); finish(true); await pending;
  expect(discard).toHaveBeenCalledExactlyOnceWith("owned-source"); expect(removed).toHaveBeenCalledExactlyOnceWith("owned-source");
});
it("keeps refused claimed sources visible and preserves the failure for the UI", async () => {
  const removed = vi.fn();
  await expect(detachBuildSource({ id: "claimed", kind: "files" }, async () => { throw new Error("Already claimed by training"); }, removed)).rejects.toThrow("Already claimed");
  expect(removed).not.toHaveBeenCalled();
});
it("removes an already-absent selection, and keeps web/demo removal local", async () => {
  const removed = vi.fn(), discard = vi.fn(async () => false);
  await detachBuildSource({ id: "absent", kind: "files" }, discard, removed);
  await detachBuildSource({ id: "site", kind: "web" }, discard, removed);
  await detachBuildSource({ id: "demo", kind: "files" }, undefined, removed);
  expect(discard).toHaveBeenCalledOnce(); expect(removed.mock.calls.flat()).toEqual(["absent", "site", "demo"]);
});
