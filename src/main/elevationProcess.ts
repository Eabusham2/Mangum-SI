import { spawn } from "node:child_process";

export const ELEVATION_OUTPUT_LIMIT = 1024 * 1024;
export interface ElevationProcessRequest {
  executable: string;
  arguments: string[];
  cwd: string;
  timeoutMs: number;
}
export interface ElevationProcessResult {
  exitCode: number | null;
  stdout: string;
  stderr: string;
  truncated: boolean;
  launched: boolean;
  interrupted?: "cancelled" | "timed-out";
  errorCode?: string;
  error?: string;
}
export type ElevationProcessRunner = (
  request: ElevationProcessRequest,
  signal: AbortSignal,
  onLaunch: () => void
) => Promise<ElevationProcessResult>;

/**
 * Runs only the ordinary-user OS consent launcher. Killing that launcher is NOT
 * proof of killing the privileged process; the service retains an uncertain
 * effect instead of retrying or claiming that Stop rolled it back.
 */
export const runElevationProcess: ElevationProcessRunner = async (request, signal, onLaunch) => {
  if (signal.aborted) return { exitCode: null, stdout: "", stderr: "", truncated: false, launched: false, interrupted: "cancelled" };
  return new Promise((resolve) => {
    const child = spawn(request.executable, request.arguments, {
      cwd: request.cwd,
      shell: false,
      windowsHide: true,
      stdio: ["ignore", "pipe", "pipe"]
    });
    let stdout: Buffer = Buffer.alloc(0), stderr: Buffer = Buffer.alloc(0), truncated = false, launched = false, settled = false;
    let interrupted: ElevationProcessResult["interrupted"];
    let stopTimer: NodeJS.Timeout | undefined;
    const append = (current: Buffer, data: Buffer): Buffer => {
      const available = ELEVATION_OUTPUT_LIMIT - current.byteLength;
      if (data.byteLength > available) truncated = true;
      return available > 0 ? Buffer.concat([current, data.subarray(0, available)]) : current;
    };
    child.stdout.on("data", (data: Buffer) => { stdout = append(stdout, data); });
    child.stderr.on("data", (data: Buffer) => { stderr = append(stderr, data); });
    const finish = (extra: Partial<ElevationProcessResult> = {}): void => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (stopTimer) clearTimeout(stopTimer);
      signal.removeEventListener("abort", cancel);
      resolve({ exitCode: child.exitCode, stdout: stdout.toString("utf8"), stderr: stderr.toString("utf8"), truncated, launched,
        ...(interrupted ? { interrupted } : {}), ...extra });
    };
    const stop = (reason: NonNullable<ElevationProcessResult["interrupted"]>): void => {
      if (settled || interrupted) return;
      interrupted = reason;
      // Do not elevate again to terminate a child, taskkill an unrelated tree,
      // or assert that an OS dialog/elevated command was successfully stopped.
      try { child.kill(); } catch { /* Current-user termination may be denied. */ }
      stopTimer = setTimeout(() => finish(), 100);
      stopTimer.unref();
    };
    const cancel = (): void => stop("cancelled");
    const timer = setTimeout(() => stop("timed-out"), request.timeoutMs);
    child.once("spawn", () => { launched = true; onLaunch(); });
    child.once("error", (error: NodeJS.ErrnoException) => finish({ errorCode: error.code, error: error.message }));
    child.once("close", (exitCode) => finish({ exitCode }));
    signal.addEventListener("abort", cancel, { once: true });
    if (signal.aborted) cancel();
  });
};
