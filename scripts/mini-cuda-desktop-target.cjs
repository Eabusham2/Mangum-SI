function supportsMiniCudaDesktopSidecar(platform, arch) {
  return ["linux", "win32"].includes(platform) && ["x64", "arm64"].includes(arch);
}

function miniCudaDesktopStage(platform, arch) {
  const stage = process.env.OMNI_MINI_CUDA_SIDECAR_STAGE;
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
