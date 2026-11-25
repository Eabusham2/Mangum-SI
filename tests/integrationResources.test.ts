import { describe, expect, it, vi } from "vitest";
import { IntegrationResources } from "../src/main/integrationResources";

function fixture() {
  const release = vi.fn(async () => undefined), admitTransfer = vi.fn(async (_brainId: string, _bytes: number) => ({ release }));
  return { release, admitTransfer, guard: new IntegrationResources({ admitTransfer }) };
}
describe("owned integration transfer admission (no real devices or providers)", () => {
  it("holds only peak working reservations until the real call finishes", async () => {
    const f = fixture();
    await f.guard.run("one", new AbortController().signal, async () => {
      await f.guard.admit("one", 100, "page"); await f.guard.admit("one", 100, "next page");
      await f.guard.admit("one", 250, "larger response");
      expect(f.admitTransfer.mock.calls.map(call => call[1])).toEqual([100, 0, 150]);
      expect(f.release).toHaveBeenCalledTimes(1);
    });
    expect(f.release).toHaveBeenCalledTimes(3);
  });
  it("releases owned memory on failed provider work and refuses late/unowned requests", async () => {
    const f = fixture(); let late: (() => Promise<void>) | undefined;
    await expect(f.guard.run("one", new AbortController().signal, async () => {
      await f.guard.admit("one", 20, "actual bytes"); late = () => f.guard.admit("one", 30, "late");
      throw new Error("actual provider failure");
    })).rejects.toThrow("actual provider failure");
    expect(f.release).toHaveBeenCalledOnce();
    await expect(late!()).rejects.toThrow(/owner/);
    await expect(f.guard.admit("one", 10, "outside")).rejects.toThrow(/owner/);
  });
  it("keeps simultaneous owners separate and rejects cross-owner or nested admission", async () => {
    const f = fixture();
    await Promise.all(["one", "two"].map(id => f.guard.run(id, new AbortController().signal, async () => {
      await f.guard.admit(id, 50, "bytes");
      await expect(f.guard.admit(id === "one" ? "two" : "one", 10, "foreign")).rejects.toThrow(/matching/);
      await expect(f.guard.run(id, new AbortController().signal, async () => undefined)).rejects.toThrow(/existing owned/);
    })));
    expect(f.admitTransfer).toHaveBeenCalledTimes(2); expect(f.release).toHaveBeenCalledTimes(2);
  });
  it("cancellation before allocation causes no transfer reservation", async () => {
    const f = fixture(), controller = new AbortController(); controller.abort();
    await expect(f.guard.run("one", controller.signal, async () => f.guard.admit("one", 20, "no bytes"))).rejects.toThrow();
    expect(f.admitTransfer).not.toHaveBeenCalled();
  });
});
