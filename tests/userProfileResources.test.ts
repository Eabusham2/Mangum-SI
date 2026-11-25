import { describe, expect, it, vi } from "vitest";
import { UserProfileResources } from "../src/main/userProfileResources";
import { requireCatalogMemoryHeadroom } from "../src/main/catalogMemoryAdmission";

describe("resource-based user facts without content quotas", () => {
  it("uses only new working-set growth, rechecks changed RCC and permits larger work after allocation increases", async () => {
    let selectedCeilingBytes = 16 * 1024 * 1024;
    const measured = vi.fn(async (bytes: number) => requireCatalogMemoryHeadroom(bytes, {
      residentBytes: 8 * 1024 * 1024, selectedCeilingBytes, freeBytes: 1024 ** 3, heapAvailableBytes: 1024 ** 3
    }));
    const disk = vi.fn(async () => undefined), resources = new UserProfileResources(measured, disk);
    await resources.run(() => resources.admitMemory(24 * 1024 * 1024, "retained text plus new copy", 20 * 1024 * 1024));
    expect(measured).toHaveBeenLastCalledWith(4 * 1024 * 1024);
    await expect(resources.run(() => resources.checkTextTransfer(5_000_000))).rejects.toThrow(/paused/);
    selectedCeilingBytes = 128 * 1024 * 1024;
    await expect(resources.run(() => resources.checkTextTransfer(5_000_000))).resolves.toBeUndefined();
    await resources.checkWrite(12 * 1024 * 1024);
    expect(disk).toHaveBeenCalledWith(12 * 1024 * 1024);
  });

  it("serializes whole profile/import operations, allows owned reentry and recovers after refusal", async () => {
    const resources = new UserProfileResources(async () => undefined, async () => undefined);
    let finish!: () => void;
    const order: string[] = [];
    const first = resources.run(async () => {
      order.push("first");
      await resources.run(async () => { order.push("nested"); });
      await new Promise<void>(resolve => { finish = resolve; });
      throw new Error("RCC pressure");
    });
    const handled = first.catch(error => error.message);
    const second = resources.run(async () => { order.push("second"); });
    await Promise.resolve(); await Promise.resolve(); await Promise.resolve();
    expect(order).toEqual(["first", "nested"]);
    finish(); await expect(handled).resolves.toBe("RCC pressure"); await second;
    expect(order).toEqual(["first", "nested", "second"]);
    for (const textUnits of [-1, Infinity, Number.MAX_SAFE_INTEGER])
      await expect(resources.checkTextTransfer(textUnits)).rejects.toThrow(/RCC/);
  });

  it("uses measured host resources when no brain allocation exists, rather than a made-up profile ceiling", async () => {
    const resources = new UserProfileResources(async bytes => requireCatalogMemoryHeadroom(bytes, {
      residentBytes: 256 * 1024 * 1024, selectedCeilingBytes: null, freeBytes: 1024 ** 3, heapAvailableBytes: 1024 ** 3
    }), async () => undefined);
    await expect(resources.checkTextTransfer(10_000_000)).resolves.toBeUndefined();
  });
});
