// Use the normal Electron targets and resources with a sealed worker for a
// local Windows ARM64 qualification run. Signing is a separate explicit mode.
const { execFileSync } = require("node:child_process");
const { lstatSync } = require("node:fs");
const { dirname, join, resolve } = require("node:path");
const { Arch } = require("builder-util");
const afterPack = require("./portable-runtime-after-pack.cjs");
const { build } = require("../package.json");
const { checkSignedQualification } = require("../tests/checks/windows-arm64-signed-qualification.cjs");
const { checkNativeSourceBuild } = require("../tests/checks/windows-arm64-source-build.cjs");

function candidateResources(base, candidate) {
  for (const [to, from] of [["engine", "engine"], ["engine-runtime", "engine-dist/omni-engine"]]) {
    const matches = base.filter(resource => resource.to === to);
    if (matches.length !== 1 || matches[0].from !== from) throw new Error(`The normal Windows ${to} resource mapping changed.`);
  }
  return base.map(resource => ["engine", "engine-runtime"].includes(resource.to) ? { ...resource, from: candidate[resource.to] } : resource);
}

function signedQualificationResources(base, candidate) {
  const resources = candidateResources(base, candidate);
  const sealed = resource => ["engine", "engine-runtime"].includes(resource.to);
  return { normal: resources.filter(resource => !sealed(resource)), sealed: resources.filter(sealed) };
}

async function copySealedQualificationResources(resources, sealed) {
  for (const destination of ["engine", "engine-runtime"]) {
    try {
      lstatSync(join(resources, destination));
      throw new Error("The sealed " + destination + " package directory already exists.");
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
    }
  }
  // Use the pinned builder's exact resource filters but no copy transformer:
  // it would Authenticode-sign every .exe, altering the sealed worker.
  const { copyFiles, getFileMatchers } = require("app-builder-lib/out/fileMatcher.js");
  await copyFiles(getFileMatchers({ extraResources: sealed }, "extraResources", resources, {
    defaultSrc: resolve(__dirname, ".."), macroExpander: value => value, customBuildOptions: {}, globalOutDir: dirname(resources)
  }));
}

module.exports = function windowsArm64QualificationConfig() {
  const env = process.env;
  const sourceBuild = env.OMNI_WINDOWS_ARM64_SOURCE_BUILD === "1";
  if (process.platform !== "win32" || process.arch !== "arm64") throw new Error("Native worker qualification requires Windows ARM64 Node.js.");
  if ((!sourceBuild && (env.GITHUB_ACTIONS === "true" || env.OMNI_RELEASE_COMMIT)) || env.OMNI_MINI_CUDA_SIDECAR_STAGE ||
    (env.OMNI_ENGINE_BUILD_PROFILE && env.OMNI_ENGINE_BUILD_PROFILE !== "default")) {
    throw new Error("Native worker qualification cannot use hosted release or x64 CUDA stage inputs.");
  }
  const signedInputs = { env, root: resolve(__dirname, ".."), requireCertificate: true };
  const sourceCommit = sourceBuild ? checkNativeSourceBuild(signedInputs) : undefined;
  const signedCommit = env.OMNI_NATIVE_ARM64_SIGNED_COMMIT ? checkSignedQualification(signedInputs) : undefined;
  if (!sourceBuild && !signedCommit && ["WIN_CSC_LINK", "WIN_CSC_KEY_PASSWORD", "CSC_LINK", "CSC_KEY_PASSWORD"].some(name => env[name]))
    throw new Error("Unsigned native ARM64 qualification cannot use signing credentials.");
  const receipt = env.OMNI_NATIVE_ARM64_WORKER_RECEIPT;
  const sha = env.OMNI_NATIVE_ARM64_WORKER_RECEIPT_SHA256;
  if (!receipt || !/^[a-f0-9]{64}$/u.test(sha ?? "")) throw new Error("Select the exact native worker receipt and its original SHA-256.");
  const interpreter = env.OMNI_BUILD_PYTHON || "python";
  const nativeCudaStage = env.OMNI_NATIVE_ARM64_CUDA_SIDECAR_STAGE;
  const verification = ["-I", join(__dirname, "build-windows-arm64-frozen-candidate.py"), "--verify-package-candidate", resolve(receipt), "--receipt-sha256", sha];
  const verify = (extra = []) => JSON.parse(execFileSync(interpreter, [...verification, ...extra], {
    encoding: "utf8", stdio: ["ignore", "pipe", "inherit"], timeout: 120_000
  }));
  const candidate = verify();
  const output = sourceBuild ? resolve(__dirname, "..", build.directories.output)
    : signedCommit ? join(dirname(candidate.output), "desktop-native-arm64-signed-qualification") : candidate.output;
  const resources = sourceBuild || signedCommit ? signedQualificationResources(build.extraResources, candidate)
    : { normal: candidateResources(build.extraResources, candidate) };
  try {
    if (!sourceBuild) {
      lstatSync(output);
      throw new Error("Choose a native candidate stage without existing desktop qualification output.");
    }
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }

  return {
    ...build,
    directories: { ...build.directories, output },
    extraResources: resources.normal,
    publish: null,
    forceCodeSigning: signedCommit !== undefined || sourceBuild && Boolean((env.WIN_CSC_LINK || env.CSC_LINK)?.trim()),
    win: sourceBuild || signedCommit ? { ...build.win, signExecutable: true }
      : { ...build.win, signExecutable: false, artifactName: "${productName}-${version}-Windows-${arch}-native-candidate.${ext}" },
    afterPack: async context => {
      if (context.electronPlatformName !== "win32" || Arch[context.arch] !== "arm64") throw new Error("Native worker candidate requires its ARM64 Windows desktop target.");
      const packagedResources = join(context.appOutDir, "resources");
      if (sourceBuild || signedCommit) {
        if (sourceBuild ? checkNativeSourceBuild(signedInputs) !== sourceCommit : checkSignedQualification(signedInputs) !== signedCommit)
          throw new Error("Native ARM64 source changed during packaging.");
        await copySealedQualificationResources(packagedResources, resources.sealed);
      }
      if (nativeCudaStage) execFileSync(interpreter, ["-I", join(__dirname, "build-mini-cuda-kernel.py"),
        "--stage-desktop-package", packagedResources, "--staged-directory", resolve(nativeCudaStage), "--desktop-arch", "arm64"],
        { stdio: "inherit", timeout: 60_000 });
      verify(["--resources", packagedResources, ...(nativeCudaStage ? ["--native-cuda-stage", resolve(nativeCudaStage)] : [])]);
      execFileSync(interpreter, ["-I", join(__dirname, "../tests/checks", "verify-mini-vulkan-package.py"), "--resources", packagedResources,
        "--platform", "windows", "--worker-arch", "arm64"], { stdio: "inherit", timeout: 30_000 });
      await afterPack(context, "arm64", sourceCommit ?? signedCommit);
    }
  };
};
module.exports.candidateResources = candidateResources;
module.exports.signedQualificationResources = signedQualificationResources;
module.exports.copySealedQualificationResources = copySealedQualificationResources;
