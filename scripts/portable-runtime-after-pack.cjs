// electron-builder afterPack: generated before signing and archive creation.
// It records actual packaged bytes; it never invokes the native worker.
const { Arch } = require("builder-util");
const { miniCudaDesktopStage } = require("./mini-cuda-desktop-target.cjs");

module.exports = async function portableRuntimeAfterPack(context, expectedWindowsWorker = "x64", signedNativeSourceCommit) {
  if (signedNativeSourceCommit !== undefined && (context.electronPlatformName !== "win32" || expectedWindowsWorker !== "arm64" ||
      !/^[a-f0-9]{40}$/u.test(signedNativeSourceCommit) ||
      (process.env.OMNI_RELEASE_COMMIT && process.env.OMNI_RELEASE_COMMIT !== signedNativeSourceCommit)))
    throw new Error("Invalid native Windows source commitment.");
  const sidecar = miniCudaDesktopStage(context.electronPlatformName, Arch[context.arch]);
  if (sidecar) {
    const { execFileSync } = require("node:child_process");
    const { join } = require("node:path");
    execFileSync(process.env.OMNI_BUILD_PYTHON || (process.platform === "win32" ? "python" : "python3"), [
      join(__dirname, "build-mini-cuda-kernel.py"), "--stage-desktop-package",
      join(context.appOutDir, "resources"), "--staged-directory", sidecar, "--desktop-arch", Arch[context.arch]
    ], { stdio: "inherit" });
  }
  if (process.env.GITHUB_ACTIONS === "true" && ["linux", "win32"].includes(context.electronPlatformName)) {
    const { execFileSync } = require("node:child_process");
    const { join } = require("node:path");
    const windows = context.electronPlatformName === "win32";
    execFileSync(process.env.OMNI_BUILD_PYTHON || (windows ? "python" : "python3"), [
      join(__dirname, "../tests/checks", "verify-mini-vulkan-package.py"), "--resources", join(context.appOutDir, "resources"),
      "--platform", windows ? "windows" : "linux", "--worker-arch", windows ? expectedWindowsWorker : Arch[context.arch]
    ], { stdio: "inherit" });
  }
  const platform = context.electronPlatformName;
  if (!["darwin", "linux", "win32"].includes(platform)) return;
  const { pathToFileURL } = require("node:url");
  const { join } = require("node:path");
  const { writeWindowsPortableRuntimeReceipt, writePosixPortableRuntimeReceipt } = await import(pathToFileURL(join(__dirname, "portable-runtime-receipt.mjs")).href);
  const directory = platform === "darwin" ? join(context.appOutDir, `${context.packager.appInfo.productFilename}.app`) : context.appOutDir;
  if (platform === "darwin") {
    const { finalizeAppNativeKernels } = require("./mac-native-kernel-sign.cjs");
    const { execFileSync } = require("node:child_process");
    const { mkdirSync } = require("node:fs");
    const arch = { x64: "x86_64", arm64: "arm64" }[Arch[context.arch]];
    if (!arch) throw new Error("The macOS portable exchange helper needs the exact native package architecture.");
    const tools = join(directory, "Contents", "Resources", "tools");
    mkdirSync(tools, { recursive: true });
    execFileSync("/usr/bin/xcrun", ["--sdk", "macosx", "clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
      "-arch", arch, "-mmacosx-version-min=11.0", join(__dirname, "portable-mac-exchange.c"),
      "-o", join(tools, "omni-portable-exchange")], { stdio: "inherit" });
    await finalizeAppNativeKernels(directory);
  }
  const options = { directory, architecture: Arch[context.arch], version: context.packager.appInfo.version,
    sourceCommit: signedNativeSourceCommit ?? (process.env.OMNI_RELEASE_COMMIT || (platform === "win32" ? null : process.env.GITHUB_SHA || null)) };
  if (platform === "win32") await writeWindowsPortableRuntimeReceipt({ ...options, expectedWorkerArchitecture: expectedWindowsWorker });
  else await writePosixPortableRuntimeReceipt({ ...options, platform });
};
