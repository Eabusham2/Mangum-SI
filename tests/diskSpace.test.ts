import { describe, expect, it } from "vitest";
import {
  DiskReservePauseError,
  MANDATORY_FREE_DISK_BYTES,
  adaptiveDiskReserve,
  calculateDiskSpaceReport,
  requireDiskWrite
} from "../src/main/diskSpace";

const GIB = 1024 ** 3;

describe("global disk space-left contract", () => {
  it("reports every component without charging referenced source bytes twice", () => {
    const report = calculateDiskSpaceReport({
      measuredAt: "2026-09-07T00:00:00.000Z",
      diskTotalBytes: 500 * GIB,
      diskFreeBytes: 200 * GIB,
      mandatoryReserveBytes: 20 * GIB,
      components: {
        selectedDatasetBytes: 80 * GIB,
        modelBytes: 2 * GIB,
        checkpointBytes: 3 * GIB,
        maximumWorkingMemorySpillBytes: 4 * GIB,
        futureGrowthBytes: 5 * GIB,
        operationWriteBytes: 6 * GIB
      }
    });

    expect(report).toMatchObject({
      schemaVersion: 1,
      diskTotalBytes: 500 * GIB,
      diskFreeBytes: 200 * GIB,
      mandatoryReserveBytes: 20 * GIB,
      selectedDatasetBytes: 80 * GIB,
      modelBytes: 2 * GIB,
      checkpointBytes: 3 * GIB,
      maximumWorkingMemorySpillBytes: 4 * GIB,
      futureGrowthBytes: 5 * GIB,
      operationWriteBytes: 6 * GIB,
      projectedRemainingBytes: 180 * GIB,
      projectedAboveReserveBytes: 160 * GIB,
      paused: false
    });
  });

  it("allows the exact explicitly requested reserve and refuses a deficit", () => {
    const exact = calculateDiskSpaceReport({
      diskTotalBytes: 100 * GIB,
      diskFreeBytes: 25 * GIB,
      mandatoryReserveBytes: 20 * GIB,
      components: { operationWriteBytes: 5 * GIB }
    });
    const below = calculateDiskSpaceReport({
      diskTotalBytes: 100 * GIB,
      diskFreeBytes: 25 * GIB - 1,
      mandatoryReserveBytes: 20 * GIB,
      components: { operationWriteBytes: 5 * GIB }
    });

    expect(exact.projectedRemainingBytes).toBe(20 * GIB);
    expect(exact.paused).toBe(false);
    expect(below.paused).toBe(true);
  });

  it("returns the measured projection or a typed retryable pause", async () => {
    const read = async () => ({
      diskTotalBytes: 100 * GIB,
      diskFreeBytes: 30 * GIB
    });
    await expect(
      requireDiskWrite("/unused-in-injected-test", {
        operationWriteBytes: GIB
      }, { read, now: () => new Date("2026-09-07T00:00:00.000Z") })
    ).resolves.toMatchObject({
      projectedRemainingBytes: 29 * GIB,
      paused: false
    });
    await expect(
      requireDiskWrite("/unused-in-injected-test", {
        operationWriteBytes: 31 * GIB
      }, { read })
    ).rejects.toBeInstanceOf(DiskReservePauseError);
  });

  it("imposes no leftover-space minimum based on the RAM or device platform", () => {
    expect(adaptiveDiskReserve({
      platform: "linux",
      diskTotalBytes: 16 * GIB
    })).toBe(MANDATORY_FREE_DISK_BYTES);
    expect(adaptiveDiskReserve({
      platform: "android",
      diskTotalBytes: 16 * GIB
    })).toBe(MANDATORY_FREE_DISK_BYTES);
    expect(adaptiveDiskReserve({
      platform: "ios",
      diskTotalBytes: 256 * GIB
    })).toBe(MANDATORY_FREE_DISK_BYTES);
    expect(adaptiveDiskReserve({
      platform: "darwin",
      diskTotalBytes: 500 * GIB
    })).toBe(MANDATORY_FREE_DISK_BYTES);
    expect(adaptiveDiskReserve({
      platform: "linux",
      diskTotalBytes: 16 * GIB,
      operationWriteBytes: 4 * GIB
    })).toBe(MANDATORY_FREE_DISK_BYTES);
  });

  it("honors explicit user reserves without introducing a hidden minimum", () => {
    expect(adaptiveDiskReserve({ diskTotalBytes: 0 })).toBe(MANDATORY_FREE_DISK_BYTES);
    expect(adaptiveDiskReserve({
      diskTotalBytes: 16 * GIB,
      userMinimumReserveBytes: 24 * GIB
    })).toBe(24 * GIB);
    const report = calculateDiskSpaceReport({
      diskTotalBytes: 16 * GIB,
      diskFreeBytes: 15 * GIB,
      mandatoryReserveBytes: GIB
    });
    expect(report.mandatoryReserveBytes).toBe(GIB);
    expect(report.paused).toBe(false);
  });
});
