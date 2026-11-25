import { mkdtemp, mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { basename, join } from "node:path";
import { tmpdir } from "node:os";
import { afterEach, describe, expect, it, vi } from "vitest";
import { prepareDatasetEntries } from "../src/main/datasetPreparationPool";
import { DatasetManifestStore } from "../src/main/dataIngestion";
import * as diskSpace from "../src/main/diskSpace";

vi.mock("node:os", async original => ({ ...await original<typeof import("node:os")>(), freemem: () => 512 * 1024 ** 2 }));
const roots: string[] = [];
afterEach(async () => { vi.restoreAllMocks(); for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const nextTick = () => new Promise<void>(resolve => setImmediate(resolve));
async function* sequence(count: number) { for (let i = 0; i < count; i++) yield i; }
async function collect<T>(source: AsyncIterable<T>): Promise<T[]> { const rows: T[] = []; for await (const row of source) rows.push(row); return rows; }

describe("bounded non-neural dataset preparation", () => {
  it("overlaps readers but writes in exact discovery order with bounded lookahead", async () => {
    const started: number[] = [], finished: number[] = []; let releaseFirst!: () => void;
    const first = new Promise<void>(resolve => { releaseFirst = resolve; });
    const work = collect(prepareDatasetEntries(sequence(6), async (value, index) => {
      expect(index).toBe(value); started.push(value);
      if (value === 0) await first;
      finished.push(value); return value;
    }));
    await nextTick();
    expect(started).toEqual([0, 1]); expect(finished).toEqual([1]);
    releaseFirst(); expect(await work).toEqual([0, 1, 2, 3, 4, 5]);
  });
  it("shares the reader ceiling across independent manifests", async () => {
    let active = 0, maximum = 0;
    const reader = async (value: number) => { active++; maximum = Math.max(maximum, active); await nextTick(); active--; return value; };
    await Promise.all([collect(prepareDatasetEntries(sequence(4), reader)), collect(prepareDatasetEntries(sequence(4), reader))]);
    expect(maximum).toBe(2); expect(active).toBe(0);
  });
  it("joins every cancelled reader before returning control for scratch cleanup", async () => {
    const controller = new AbortController(); const active = new Set<number>(); const cleaned: number[] = [];
    const work = collect(prepareDatasetEntries(sequence(4), async (value, _index, signal) => {
      active.add(value);
      try { await new Promise<void>((_resolve, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true })); }
      finally { await nextTick(); active.delete(value); cleaned.push(value); }
      return value;
    }, controller.signal));
    await nextTick(); controller.abort(new Error("owned Stop"));
    await expect(work).rejects.toThrow("owned Stop");
    expect(active.size).toBe(0); expect(cleaned.sort()).toEqual([0, 1]);
    expect(await collect(prepareDatasetEntries(sequence(1), async value => value))).toEqual([0]);
  });
  it("a failed later reader cancels and joins an earlier reader", async () => {
    let earlierClosed = false;
    const work = collect(prepareDatasetEntries(sequence(3), async (value, _index, signal) => {
      if (value === 1) throw new Error("reader failure");
      try { await new Promise<void>((_resolve, reject) => {
        if (signal.aborted) reject(signal.reason);
        else signal.addEventListener("abort", () => reject(signal.reason), { once: true });
      }); } finally { earlierClosed = true; }
      return value;
    }));
    await expect(work).rejects.toThrow("reader failure"); expect(earlierClosed).toBe(true);
  });
  it("closing the consumer does not leave a background reader", async () => {
    let closed = false;
    const iterator = prepareDatasetEntries(sequence(3), async (value, _index, signal) => {
      if (value === 0) return value;
      try { await new Promise<void>((_resolve, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true })); }
      finally { closed = true; }
      return value;
    });
    await iterator.next(); await iterator.return(undefined); expect(closed).toBe(true);
  });
  it("the real manifest path prepares concurrently and preserves hashes, order and indices", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-prepare-only-")); roots.push(root);
    const source = join(root, "selected"); await mkdir(source);
    await writeFile(join(source, "a.blob"), "alpha content"); await writeFile(join(source, "b.blob"), "beta content");
    const entered: string[] = []; let releaseA!: () => void;
    const gate = new Promise<void>(resolve => { releaseA = resolve; });
    const store = new DatasetManifestStore(() => join(root, "metadata-only"), { resolvePluginTrainingFormat: async (_brain, path) => {
      entered.push(path); if (path.endsWith("a.blob")) await gate; else releaseA(); return undefined;
    } });
    const manifest = await store.create("synthetic-owner", [source]);
    expect(entered).toHaveLength(2); expect(manifest.discoveredFiles).toBe(2);
    const entries = (await readFile(join(root, "metadata-only", "datasets", manifest.id, "entries.ndjson"), "utf8")).trim().split("\n").map(line => JSON.parse(line));
    expect(entries.map(entry => [entry.index, entry.relativePath])).toEqual([[0, "a.blob"], [1, "b.blob"]]);
    expect(entries.every(entry => /^[a-f0-9]{64}$/.test(entry.contentSha256))).toBe(true);
    const repeated = await store.create("synthetic-owner", [source]); expect(repeated.manifestHash).toBe(manifest.manifestHash);
  });
  it("the real manifest path snapshots Acceleration and publishes the same ordered manifest when off", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-prepare-serial-")); roots.push(root);
    const source = join(root, "selected"); await mkdir(source);
    await writeFile(join(source, "a.blob"), "alpha"); await writeFile(join(source, "b.blob"), "beta");
    let enabled = false, active = 0, maximum = 0;
    const order: string[] = [];
    const readAccelerationEnabled = vi.fn(async () => enabled);
    const store = new DatasetManifestStore(() => join(root, "metadata-only"), { readAccelerationEnabled,
      resolvePluginTrainingFormat: async (_brain, path) => {
        active++; maximum = Math.max(maximum, active); order.push(path);
        await nextTick(); active--; return undefined;
      }
    });
    const serial = await store.create("synthetic-owner", [source]);
    expect(maximum).toBe(1); expect(order.map(path => basename(path))).toEqual(["a.blob", "b.blob"]);
    enabled = true;
    const parallel = await store.create("synthetic-owner", [source]);
    expect(serial.manifestHash).toBe(parallel.manifestHash);
    expect(readAccelerationEnabled).toHaveBeenCalledTimes(2);
  });
  it("the actual manifest path removes cancelled scratch only after all preparations settle", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-prepare-stop-")); roots.push(root);
    const source = join(root, "selected"); await mkdir(source);
    await writeFile(join(source, "one.bin"), "one"); await writeFile(join(source, "two.bin"), "two");
    const controller = new AbortController();
    const store = new DatasetManifestStore(() => join(root, "metadata-only"));
    await expect(store.create("synthetic-owner", [source], { signal: controller.signal,
      onProgress: value => { if (value.phase === "hashing") controller.abort(); }
    })).rejects.toMatchObject({ name: "AbortError" });
    expect(await readdir(join(root, "metadata-only", "datasets"))).toEqual([]);
  });
  it("SQLite preparation preserves an actual scratch-space refusal without rejecting input as bad data", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-prepare-reserve-")); roots.push(root);
    const source = join(root, "source.sqlite"); await writeFile(source, "no database is opened in this refusal check");
    const report = diskSpace.calculateDiskSpaceReport({ diskTotalBytes: 256 * 1024 ** 3,
      diskFreeBytes: 65535, components: { operationWriteBytes: 65536 } });
    expect(report.mandatoryReserveBytes).toBe(0);
    expect(report.paused).toBe(true);
    expect(report.projectedRemainingBytes).toBe(0);
    const reserve = vi.spyOn(diskSpace, "requireDiskWrite").mockRejectedValue(new diskSpace.DiskReservePauseError(report));
    const store = new DatasetManifestStore(() => join(root, "metadata-only"));
    await expect(store.create("synthetic-owner", [source])).rejects.toMatchObject({ name: "DiskReservePauseError" });
    expect(reserve).toHaveBeenCalledWith(expect.any(String), { operationWriteBytes: 65536 });
    expect(await readdir(join(root, "metadata-only", "datasets"))).toEqual([]);
  });
});
