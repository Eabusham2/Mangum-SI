// Local signed input validation only. No signing, installation or publication.
const { execFileSync } = require("node:child_process");
const { lstatSync, realpathSync } = require("node:fs");
const { isAbsolute, resolve } = require("node:path");

function checkSignedQualification({ env, root, requireCertificate }) {
  const commit = env.OMNI_NATIVE_ARM64_SIGNED_COMMIT;
  if (env.GITHUB_ACTIONS === "true" || env.OMNI_RELEASE_COMMIT)
    throw new Error("Signed native ARM64 qualification is a local lane, not a release job.");
  if (!/^[a-f0-9]{40}$/u.test(commit ?? ""))
    throw new Error("Signed native ARM64 qualification requires the exact lowercase Git commit.");
  const stage = env.OMNI_NATIVE_ARM64_CUDA_SIDECAR_STAGE;
  if (!stage || !isAbsolute(stage))
    throw new Error("Signed native ARM64 qualification requires the original native CUDA stage.");
  const stagePath = resolve(stage);
  if (!lstatSync(stagePath).isDirectory() || realpathSync(stagePath) !== stagePath)
    throw new Error("Select the original native CUDA stage, not a linked directory.");
  if (requireCertificate && !(env.WIN_CSC_LINK || env.CSC_LINK)?.trim())
    throw new Error("Signed native ARM64 qualification requires an explicit Windows signing certificate.");
  const gitEnvironment = Object.fromEntries(Object.entries(process.env).filter(([key]) => !/^GIT_/iu.test(key)));
  gitEnvironment.GIT_OPTIONAL_LOCKS = "0";
  const git = (...args) => execFileSync("git", ["-C", root, "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false", ...args], {
    encoding: "utf8", env: gitEnvironment, timeout: 10_000, maxBuffer: 8 * 1024 * 1024, stdio: ["ignore", "pipe", "pipe"]
  }).trim();
  if (git("rev-parse", "--verify", "HEAD^{commit}") !== commit)
    throw new Error("Signed native ARM64 qualification must use the selected checked-out commit.");
  if (git("ls-files", "-v", "-z").split("\0").some(row => /^[a-zS] /u.test(row)))
    throw new Error("Signed native ARM64 qualification rejects masked paths (assume-unchanged or skip-worktree).");
  if (git("status", "--porcelain=v1", "--untracked-files=normal"))
    throw new Error("Signed native ARM64 qualification requires a clean checkout of the selected commit.");
  return commit;
}

module.exports.checkSignedQualification = checkSignedQualification;
if (require.main === module) {
  try {
    const mode = process.argv[2];
    if (process.argv.length !== 3 || !["package", "smoke"].includes(mode)) throw new Error("Select the package or smoke preflight.");
    process.stdout.write(checkSignedQualification({ env: process.env, root: resolve(__dirname, "../.."), requireCertificate: mode === "package" }));
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
