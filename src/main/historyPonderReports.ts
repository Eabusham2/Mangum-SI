import { createHash } from "node:crypto";
import { validatePonderSelfReport, type PonderSelfReport } from "../shared/ponderSelfReport";

/** Read only text already published by the model, never infer private thought. */
export function publishedPonderHistoryFields(value: unknown): { ponderSelfReports?: PonderSelfReport[] } {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const stored = value as Record<string, unknown>;
  const native = stored.ponder_self_reports;
  const projected = stored.ponderSelfReports;
  if (native === undefined && projected === undefined) return {};
  const read = (reports: unknown): PonderSelfReport[] => {
    if (!Array.isArray(reports)) throw new Error("Stored Ponder history is invalid.");
    return reports.map(report => validatePonderSelfReport(report,
      text => createHash("sha256").update(text, "utf8").digest("hex")));
  };
  const reports = read(projected ?? native);
  if (projected !== undefined && native !== undefined) {
    const nativeReports = read(native);
    const canonical = (items: PonderSelfReport[]) => JSON.stringify(items.map(item =>
      Object.fromEntries(Object.entries(item).sort(([left], [right]) => left.localeCompare(right)))));
    if (canonical(reports) !== canonical(nativeReports)) throw new Error("Stored Ponder history projections disagree.");
  }
  return { ponderSelfReports: reports };
}
