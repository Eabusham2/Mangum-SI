import { expect, it } from "vitest";
import { RendererRequestOwner } from "../src/renderer/src/rendererRequestOwner";
it("retires old reads/mutations on API change, replacement request and unmount, including remount of the same API", () => {
  const first = {}, second = {}, owner = new RendererRequestOwner<object>();
  const oldRead = owner.activate(first); expect(oldRead()).toBe(true);
  const save = owner.next(first); expect(oldRead()).toBe(false); expect(save()).toBe(true);
  owner.retire(first); const nextApi = owner.activate(second); expect(save()).toBe(false); expect(nextApi()).toBe(true);
  owner.retire(second); expect(nextApi()).toBe(false); const remount = owner.activate(second); expect(nextApi()).toBe(false); expect(remount()).toBe(true);
});
