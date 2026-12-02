import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { stableWindowsReleaseMode } from "../scripts/windows-arm64-release-mode.mjs";

it("builds the unregistered ARM64 worker natively and validates both manual bundle inputs", () => {
  expect(stableWindowsReleaseMode("push", "", "")).toMatchObject({ useNative: false, windowsMatrix: { include: [
    { arch: "x64", python_arch: "x64", worker_arch: "x64" }, { arch: "arm64", python_arch: "arm64", worker_arch: "arm64" }
  ] } });
  const pin = "a".repeat(64);
  expect(stableWindowsReleaseMode("workflow_dispatch", "256", pin)).toMatchObject({ useNative: true, runId: "256", pin,
    windowsMatrix: { include: [{ arch: "x64", worker_arch: "x64" }] } });
  for (const [event, run, sha] of [
    ["push", "256", pin], ["workflow_dispatch", "256", ""], ["workflow_dispatch", "", pin],
    ["workflow_dispatch", "9007199254740992", pin], ["workflow_dispatch", "256\nextra=1", pin],
    ["workflow_dispatch", "256", pin.toUpperCase()]
  ] as const) expect(() => stableWindowsReleaseMode(event, run, sha)).toThrow(/native ARM64/i);
});

it("prefers a registered native package only for the exact verified stable tag and commit", () => {
  const tag = "v2.1.0", commit = "b".repeat(40), pin = "c".repeat(64);
  const selection = { tag, commit, registration: [tag, commit, "54321", pin].join(":") };
  for (const event of ["push", "workflow_dispatch"]) {
    expect(stableWindowsReleaseMode(event, "", "", selection)).toMatchObject({
      useNative: true, runId: "54321", pin, windowsMatrix: { include: [{ arch: "x64" }] }
    });
  }
  expect(stableWindowsReleaseMode("push", "", "", { ...selection, tag: "v2.2.0" })).toMatchObject({ useNative: false,
    windowsMatrix: { include: [{ arch: "x64", worker_arch: "x64" }, { arch: "arm64", worker_arch: "arm64" }] } });
  expect(() => stableWindowsReleaseMode("push", "", "", { ...selection, commit: "d".repeat(40) })).toThrow(/exact verified commit/);
  expect(() => stableWindowsReleaseMode("push", "", "", { ...selection, registration: selection.registration + "\n" }))
    .toThrow(/registration/);
  expect(() => stableWindowsReleaseMode("push", "", "", { ...selection, registration: selection.registration.replace("54321", "9007199254740992") }))
    .toThrow(/registration/);
  expect(stableWindowsReleaseMode("workflow_dispatch", "8", "e".repeat(64), selection)).toMatchObject({ runId: "8" });
  expect(() => stableWindowsReleaseMode("workflow_dispatch", "8", "", selection)).toThrow(/manual dispatch/);
});

it("writes the exact registered mode to the GitHub output file without publishing anything", () => {
  const directory = mkdtempSync(join(tmpdir(), "omni-registered-windows-mode-"));
  try {
    const output = join(directory, "outputs"), tag = "v2.1.0", commit = "a".repeat(40), pin = "b".repeat(64);
    const processResult = spawnSync(process.execPath, ["scripts/windows-arm64-release-mode.mjs"], {
      encoding: "utf8", timeout: 3000, env: { ...process.env, GITHUB_OUTPUT: output, GITHUB_EVENT_NAME: "push",
        NATIVE_ARM64_RUN_ID: "", NATIVE_ARM64_APPROVAL_SHA256: "", VERIFIED_RELEASE_TAG: tag, VERIFIED_RELEASE_COMMIT: commit,
        NATIVE_ARM64_RELEASE_REGISTRATION: [tag, commit, "21", pin].join(":") }
    });
    expect(processResult.stderr).toBe("");
    expect(processResult.status).toBe(0);
    expect(readFileSync(output, "utf8").split("\n").slice(0, 3)).toEqual([
      "use_native_arm64=true", "native_arm64_run_id=21", "native_arm64_approval_sha256=" + pin
    ]);
  } finally {
    rmSync(directory, { recursive: true, force: true });
  }
});
