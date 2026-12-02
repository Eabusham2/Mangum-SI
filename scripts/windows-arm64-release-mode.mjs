import { appendFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";

const windowsX64 = Object.freeze({ arch: "x64", runner: "windows-2022", node_arch: "x64",
  python_arch: "x64", worker_arch: "x64", package_script: "package:win" });
const windowsArm64 = Object.freeze({ arch: "arm64", runner: "windows-11-arm", node_arch: "arm64",
  python_arch: "arm64", worker_arch: "arm64", package_script: "package:win:arm64" });

const exactly = (pattern, value) => typeof value === "string" && pattern.exec(value)?.[0] === value;
const validRun = value => exactly(/^[1-9][0-9]{0,15}$/u, value) && Number.isSafeInteger(Number(value));
const validPin = value => exactly(/^[a-f0-9]{64}$/u, value);
// useNative selects the optional reviewed-artifact intake, not the worker ABI.
// With no registered bundle, both packages are built natively from this source.
const sourceBuild = () => ({ useNative: false, runId: "", pin: "", windowsMatrix: { include: [windowsX64, windowsArm64] } });
const native = (runId, pin) => ({ useNative: true, runId, pin, windowsMatrix: { include: [windowsX64] } });

export function stableWindowsReleaseMode(event, runId, pin, { tag, commit, registration = "" } = {}) {
  if (runId !== "" || pin !== "") {
    if (event !== "workflow_dispatch" || !validRun(runId) || !validPin(pin))
      throw new Error("Native ARM64 release requires a manual dispatch with a same-repository numeric run ID and independent lowercase approval SHA-256.");
    return native(runId, pin);
  }
  if (registration === "") return sourceBuild();
  const match = typeof registration === "string" &&
    /^(v[0-9]+\.[0-9]+\.[0-9]+):([a-f0-9]{40}):([1-9][0-9]{0,15}):([a-f0-9]{64})$/u.exec(registration);
  if (!match || match[0] !== registration || !validRun(match[3]))
    throw new Error("Invalid native ARM64 release registration; expected tag, commit, run ID and independently reviewed receipt SHA-256.");
  if ((event !== "push" && event !== "workflow_dispatch") || !exactly(/^v[0-9]+\.[0-9]+\.[0-9]+$/u, tag) ||
      !exactly(/^[a-f0-9]{40}$/u, commit))
    throw new Error("Native ARM64 registration requires a verified stable tag and source commit.");
  if (tag !== match[1]) return sourceBuild();
  if (commit !== match[2]) throw new Error("Native ARM64 registration is not bound to this tag's exact verified commit.");
  return native(match[3], match[4]);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const env = process.env;
  const mode = stableWindowsReleaseMode(env.GITHUB_EVENT_NAME, env.NATIVE_ARM64_RUN_ID ?? "", env.NATIVE_ARM64_APPROVAL_SHA256 ?? "", {
    tag: env.VERIFIED_RELEASE_TAG, commit: env.VERIFIED_RELEASE_COMMIT, registration: env.NATIVE_ARM64_RELEASE_REGISTRATION
  });
  if (!env.GITHUB_OUTPUT) throw new Error("Windows release selection requires its workflow output file.");
  await appendFile(env.GITHUB_OUTPUT, [
    "use_native_arm64=" + mode.useNative,
    "native_arm64_run_id=" + mode.runId,
    "native_arm64_approval_sha256=" + mode.pin,
    "windows_matrix=" + JSON.stringify(mode.windowsMatrix), ""
  ].join("\n"));
}
