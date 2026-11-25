import { statfs } from "node:fs/promises";
import { resolve } from "node:path";
import type { DiskSpaceTelemetry } from "../shared/types";

/** Compatibility export: no mandatory leftover-space floor is imposed. */
export const MANDATORY_FREE_DISK_BYTES = 0;

export interface DiskSpaceComponents {
  selectedDatasetBytes?: number;
  modelBytes?: number;
  checkpointBytes?: number;
  maximumWorkingMemorySpillBytes?: number;
  futureGrowthBytes?: number;
  operationWriteBytes?: number;
}

export interface DiskSpaceMeasurement {
  diskTotalBytes: number;
  diskFreeBytes: number;
}

export interface DiskReservePolicyInput {
  platform?: string;
  diskTotalBytes: number;
  diskFreeBytes?: number;
  operationWriteBytes?: number;
  userMinimumReserveBytes?: number;
}

export type DiskSpaceReader = (path: string) => Promise<DiskSpaceMeasurement>;

function safeBytes(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0
    ? Math.min(Number.MAX_SAFE_INTEGER, Math.floor(value))
    : 0;
}

/**
 * Storage uses the actual projected physical writes plus an explicitly chosen
 * user reserve, if any. Platform size, an operation's size and the RAM reserve
 * must not silently introduce a different leftover-space requirement.
 */
export function adaptiveDiskReserve(input: DiskReservePolicyInput): number {
  return safeBytes(input.userMinimumReserveBytes);
}

/**
 * Project physical writes without double-counting selected sources that
 * already occupy the measured volume. The source size remains visible in the
 * report because it still describes the workload being trained.
 */
export function calculateDiskSpaceReport(input: {
  measuredAt?: string;
  diskTotalBytes: number;
  diskFreeBytes: number;
  mandatoryReserveBytes?: number;
  components?: DiskSpaceComponents;
}): DiskSpaceTelemetry {
  const diskTotalBytes = safeBytes(input.diskTotalBytes);
  const diskFreeBytes = Math.min(
    diskTotalBytes || Number.MAX_SAFE_INTEGER,
    safeBytes(input.diskFreeBytes)
  );
  const mandatoryReserveBytes = input.mandatoryReserveBytes === undefined
    ? adaptiveDiskReserve({
        diskTotalBytes,
        diskFreeBytes,
        operationWriteBytes: input.components?.operationWriteBytes
      })
    : safeBytes(input.mandatoryReserveBytes);
  const selectedDatasetBytes = safeBytes(
    input.components?.selectedDatasetBytes
  );
  const modelBytes = safeBytes(input.components?.modelBytes);
  const checkpointBytes = safeBytes(input.components?.checkpointBytes);
  const maximumWorkingMemorySpillBytes = safeBytes(
    input.components?.maximumWorkingMemorySpillBytes
  );
  const futureGrowthBytes = safeBytes(
    input.components?.futureGrowthBytes
  );
  const operationWriteBytes = safeBytes(
    input.components?.operationWriteBytes
  );
  const projectedPhysicalWriteBytes = [
    modelBytes,
    checkpointBytes,
    maximumWorkingMemorySpillBytes,
    futureGrowthBytes,
    operationWriteBytes
  ].reduce((sum, value) => sum + BigInt(value), 0n);
  const remaining = BigInt(diskFreeBytes) - projectedPhysicalWriteBytes;
  const projectedRemainingBytes = remaining > 0n ? Number(remaining) : 0;
  const projectedAboveReserveBytes = Math.max(
    0,
    projectedRemainingBytes - mandatoryReserveBytes
  );
  const measuredAt = input.measuredAt ?? new Date().toISOString();
  if (!Number.isFinite(Date.parse(measuredAt))) {
    throw new Error("Disk-space measurement timestamp is invalid.");
  }
  return {
    schemaVersion: 1,
    measuredAt: new Date(measuredAt).toISOString(),
    diskTotalBytes,
    diskFreeBytes,
    mandatoryReserveBytes,
    selectedDatasetBytes,
    modelBytes,
    checkpointBytes,
    maximumWorkingMemorySpillBytes,
    futureGrowthBytes,
    operationWriteBytes,
    projectedRemainingBytes,
    projectedAboveReserveBytes,
    // Compare the actual requirement, not the display's zero-clamped remainder:
    // exact fits are valid, but an oversized write must never look like a fit.
    paused: projectedPhysicalWriteBytes + BigInt(mandatoryReserveBytes) > BigInt(diskFreeBytes)
  };
}

export const readDiskSpace: DiskSpaceReader = async (path) => {
  const reading = await statfs(resolve(path));
  return {
    diskTotalBytes: safeBytes(reading.blocks * reading.bsize),
    diskFreeBytes: safeBytes(reading.bavail * reading.bsize)
  };
};

export class DiskReservePauseError extends Error {
  readonly diskSpace: DiskSpaceTelemetry;

  constructor(diskSpace: DiskSpaceTelemetry) {
    super(
      diskSpace.mandatoryReserveBytes > 0
        ? `There is not enough free disk space for this operation while preserving your ${diskSpace.mandatoryReserveBytes.toLocaleString()}-byte reserve.`
        : "There is not enough free disk space for this operation's projected physical writes."
    );
    this.name = "DiskReservePauseError";
    this.diskSpace = diskSpace;
  }
}

export async function requireDiskWrite(
  path: string,
  components: DiskSpaceComponents,
  dependencies: {
    read?: DiskSpaceReader;
    now?: () => Date;
    platform?: string;
    userMinimumReserveBytes?: number;
  } = {}
): Promise<DiskSpaceTelemetry> {
  const measurement = await (dependencies.read ?? readDiskSpace)(path);
  const diskSpace = calculateDiskSpaceReport({
    measuredAt: (dependencies.now?.() ?? new Date()).toISOString(),
    ...measurement,
    mandatoryReserveBytes: adaptiveDiskReserve({
      platform: dependencies.platform,
      ...measurement,
      operationWriteBytes: components.operationWriteBytes,
      userMinimumReserveBytes: dependencies.userMinimumReserveBytes
    }),
    components
  });
  if (diskSpace.paused) throw new DiskReservePauseError(diskSpace);
  return diskSpace;
}
