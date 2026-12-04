// Native source-package preflight. It reads source/stage identity only.
const { execFileSync } = require("node:child_process");
const { lstatSync, realpathSync } = require("node:fs");
const { isAbsolute, resolve } = require("node:path");

function checkNativeSourceBuild({ env, root }) {
  const commit = env.OMNI_NATIVE_ARM64_SOURCE_COMMIT;
  if (env.OMNI_WINDOWS_ARM64_SOURCE_BUILD !== "1" || !/^[a-f0-9]{40}$/u.test(commit ?? "") ||
      env.OMNI_NATIVE_ARM64_SIGNED_COMMIT || env.OMNI_MINI_CUDA_SIDECAR_STAGE ||
      (env.OMNI_RELEASE_COMMIT && env.OMNI_RELEASE_COMMIT !== commit))
    throw new Error("Native ARM64 source packaging requires its exact checked-out source commit and native stages.");
  for (const name of ["OMNI_NATIVE_ARM64_WORKER_RECEIPT", "OMNI_NATIVE_ARM64_DEPENDENCY_LOCK", "OMNI_NATIVE_ARM64_CUDA_SIDECAR_STAGE"]) {
    const selected = env[name];
    if (!selected || !isAbsolute(selected) || realpathSync(selected) !== resolve(selected) ||
        !(name.endsWith("STAGE") ? lstatSync(selected).isDirectory() : lstatSync(selected).isFile()))
      throw new Error("Native ARM64 source packaging requires original, unlinked worker and CUDA stages.");
  }
  const gitEnvironment = Object.fromEntries(Object.entries(process.env).filter(([key]) => !/^GIT_/iu.test(key)));
  gitEnvironment.GIT_OPTIONAL_LOCKS = "0";
  const git = (...args) => execFileSync("git", ["-C", root, "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false", ...args], {
    encoding: "utf8", env: gitEnvironment, timeout: 10_000, maxBuffer: 8 * 1024 * 1024, stdio: ["ignore", "pipe", "pipe"]
  }).trim();
  if (git("rev-parse", "--verify", "HEAD^{commit}") !== commit ||
      git("ls-files", "-v", "-z").split("\0").some(row => /^[a-zS] /u.test(row)))
    throw new Error("Native ARM64 source packaging requires the exact source commit without masked paths.");
  if (env.GITHUB_ACTIONS === "true" || env.OMNI_RELEASE_COMMIT) {
    const dirty = git("status", "--porcelain=v1", "--untracked-files=normal");
    if (dirty) throw new Error("Native ARM64 release packaging requires a clean source checkout.\n" + dirty);
  }
  return commit;
}

module.exports.checkNativeSourceBuild = checkNativeSourceBuild;
if (require.main === module) {
  try {
    process.stdout.write(checkNativeSourceBuild({ env: process.env, root: resolve(__dirname, "../..") }));
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
