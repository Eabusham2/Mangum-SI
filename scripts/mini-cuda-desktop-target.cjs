function supportsMiniCudaDesktopSidecar(platform, arch) {
  return ["linux", "win32"].includes(platform) && ["x64", "arm64"].includes(arch);
}

function miniCudaDesktopStage(platform, arch) {
  const stage = process.env.OMNI_MINI_CUDA_SIDECAR_STAGE;
  const native = process.env.OMNI_NATIVE_ARM64_CUDA_SIDECAR_STAGE;
  if (native) {
    if (stage || platform !== "win32" || arch !== "arm64" || process.platform !== "win32" || process.arch !== "arm64")
      throw new Error("Native Windows ARM64 CUDA staging requires its matching package and no x64 CUDA stage.");
    // The sealed native-worker builder stages and verifies this separately.
    return undefined;
  }
  const supported = supportsMiniCudaDesktopSidecar(platform, arch);
  if (!stage) {
    if (supported && process.env.GITHUB_ACTIONS === "true") {
      throw new Error(`The ${platform}-${arch} CI package needs its compiled Mini CUDA sidecar stage.`);
    }
    return undefined;
  }
  if (!supported || process.platform !== platform || process.arch !== arch) {
    throw new Error("The Mini CUDA sidecar needs a matching native Linux or Windows desktop shell and the verified worker ABI.");
  }
  return stage;
}

module.exports = { miniCudaDesktopStage, supportsMiniCudaDesktopSidecar };
