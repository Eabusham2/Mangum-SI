import { expect, it } from "vitest";
import { adaptiveDiskReserve, calculateDiskSpaceReport, DiskReservePauseError,
  MANDATORY_FREE_DISK_BYTES, requireDiskWrite } from "../src/main/diskSpace";

const GIB = 1024 ** 3;

it("uses no implicit reserve on any platform or operation size", () => {
  expect(MANDATORY_FREE_DISK_BYTES).toBe(0);
  for (const platform of ["darwin", "win32", "linux", "android", "ios"])
    expect(adaptiveDiskReserve({ platform, diskTotalBytes: 500 * GIB, diskFreeBytes: GIB,
      operationWriteBytes: 100 * GIB })).toBe(0);
  expect(adaptiveDiskReserve({ diskTotalBytes: 0 })).toBe(0);
});

it("allows physical exact fits without conflating oversized writes with a zero remainder", () => {
  const input = { diskTotalBytes: 10 * GIB, diskFreeBytes: GIB };
  expect(calculateDiskSpaceReport({ ...input, components: { operationWriteBytes: GIB } }))
    .toMatchObject({ mandatoryReserveBytes: 0, projectedRemainingBytes: 0, projectedAboveReserveBytes: 0, paused: false });
  expect(calculateDiskSpaceReport({ ...input, components: { operationWriteBytes: GIB + 1 } }))
    .toMatchObject({ mandatoryReserveBytes: 0, projectedRemainingBytes: 0, paused: true });
  expect(calculateDiskSpaceReport({ diskTotalBytes: 10 * GIB, diskFreeBytes: 0 }))
    .toMatchObject({ projectedRemainingBytes: 0, mandatoryReserveBytes: 0, paused: false });
  expect(calculateDiskSpaceReport({ diskTotalBytes: 10 * GIB, diskFreeBytes: 0, components: { operationWriteBytes: 1 } }).paused).toBe(true);
});

it("honors a smaller explicit reserve exactly rather than raising it to twenty GiB", () => {
  expect(adaptiveDiskReserve({ diskTotalBytes: 100 * GIB, userMinimumReserveBytes: 512 })).toBe(512);
  expect(adaptiveDiskReserve({ diskTotalBytes: GIB, userMinimumReserveBytes: 24 * GIB })).toBe(24 * GIB);
  const input = { diskTotalBytes: 1000, diskFreeBytes: 100, mandatoryReserveBytes: 12 };
  expect(calculateDiskSpaceReport({ ...input, components: { operationWriteBytes: 88 } }))
    .toMatchObject({ mandatoryReserveBytes: 12, projectedRemainingBytes: 12, projectedAboveReserveBytes: 0, paused: false });
  expect(calculateDiskSpaceReport({ ...input, components: { operationWriteBytes: 89 } }).paused).toBe(true);
  expect(calculateDiskSpaceReport({ ...input, mandatoryReserveBytes: 101 }).paused).toBe(true);
});

it("accounts for every physical component but not referenced dataset bytes and does not saturate the sum into a false fit", () => {
  const report = calculateDiskSpaceReport({ diskTotalBytes: 1000, diskFreeBytes: 100,
    components: { selectedDatasetBytes: 1000, modelBytes: 10, checkpointBytes: 20,
      maximumWorkingMemorySpillBytes: 30, futureGrowthBytes: 15, operationWriteBytes: 25 } });
  expect(report).toMatchObject({ selectedDatasetBytes: 1000, projectedRemainingBytes: 0, paused: false });
  const over = calculateDiskSpaceReport({ diskTotalBytes: Number.MAX_SAFE_INTEGER, diskFreeBytes: Number.MAX_SAFE_INTEGER,
    components: { modelBytes: Number.MAX_SAFE_INTEGER, operationWriteBytes: 1 } });
  expect(over).toMatchObject({ projectedRemainingBytes: 0, paused: true });
});

it("requires actual available write space and only a caller's explicitly supplied reserve", async () => {
  const read = async () => ({ diskTotalBytes: 1000, diskFreeBytes: 100 });
  await expect(requireDiskWrite("/unused-read-is-injected", { operationWriteBytes: 100 }, { read }))
    .resolves.toMatchObject({ mandatoryReserveBytes: 0, projectedRemainingBytes: 0, paused: false });
  await expect(requireDiskWrite("/unused-read-is-injected", { operationWriteBytes: 101 }, { read }))
    .rejects.toThrow("projected physical writes");
  await expect(requireDiskWrite("/unused-read-is-injected", { operationWriteBytes: 88 }, { read, userMinimumReserveBytes: 12 }))
    .resolves.toMatchObject({ mandatoryReserveBytes: 12, projectedRemainingBytes: 12 });
  let failure: unknown;
  try { await requireDiskWrite("/unused-read-is-injected", { operationWriteBytes: 89 }, { read, userMinimumReserveBytes: 12 }); }
  catch (error) { failure = error; }
  expect(failure).toBeInstanceOf(DiskReservePauseError);
  expect((failure as Error).message).toContain("your 12-byte reserve");
});
