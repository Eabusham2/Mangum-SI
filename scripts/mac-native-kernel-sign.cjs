// Keep the standard electron-builder signer, including its identity, retry,
// entitlements, hardened-runtime and subsequent notarization behavior.
const { lstat, realpath } = require("node:fs/promises");
const { realpathSync } = require("node:fs");
const { join, resolve, relative, isAbsolute } = require("node:path");
const { execFile, execFileSync } = require("node:child_process");
const { promisify } = require("node:util");

const executeFile = promisify(execFile);
const basicLibraries = ["omni_basic_radix3_kernel.dylib", "omni_basic_radix3_tables_kernel.dylib",
  "omni_basic_radix3_gains_kernel.dylib", "omni_basic_radix3_convolution_kernel.dylib"];
const visionLibrary = "omni_basic_radix3_convolution_vision_kernel.dylib";
const visionManifest = "basic-convolution-vision-manifest.json";
const basicCpuWorkerLibrary = "omni_basic_radix3_workers_kernel.dylib";
const basicCpuWorkerManifest = "basic-cpu-workers-manifest.json";
const miniLittleBitLibrary = "omni_mini_littlebit_kernel.dylib";
const miniLittleBitManifest = "mini-littlebit-manifest.json";
const swigluLibrary = "omni_standard_cpu_swiglu.dylib";
const swigluManifest = "standard-cpu-swiglu-manifest.json";

function contained(root, path) {
  const value = relative(root, path);
  return value === "" || (!value.startsWith("..") && !isAbsolute(value));
}

function checkedFinalization(stdout) {
  const report = JSON.parse(String(stdout));
  if (!Array.isArray(report.nativeKernels) || report.nativeKernels.length !== 2 ||
      report.nativeKernels.some(value => value.compiledPayloadUnchanged !== true ||
        !/^[a-f0-9]{64}$/.test(value.sha256 || ""))) {
    throw new Error("macOS native kernel finalization did not verify both compiled payloads");
  }
  if (!Array.isArray(report.ultraNativeKernels) || report.ultraNativeKernels.length !== 2 ||
      report.ultraNativeKernels.some(value => value.compiledPayloadUnchanged !== true ||
        !/^[a-f0-9]{64}$/.test(value.sha256 || ""))) {
    throw new Error("macOS Ultra kernel finalization did not verify both separate ABI2 payloads");
  }
  if (!Array.isArray(report.basicNativeKernels) || report.basicNativeKernels.length !== 4 ||
      report.basicNativeKernels.some((entry, index) => entry?.abi !== 3 + index ||
        !Array.isArray(entry.copies) || entry.copies.length !== 2 || entry.copies.some(value =>
          value?.compiledPayloadUnchanged !== true || !/^[a-f0-9]{64}$/.test(value?.sha256 || "")))) {
    throw new Error("macOS Basic finalization did not verify both copies of ABI3/4/5/6");
  }
  const vision = report.basicVisionForward;
  if (!vision || typeof vision.available !== "boolean" || !Array.isArray(vision.copies) ||
      vision.copies.length !== (vision.available ? 2 : 0) ||
      vision.copies.some(value => value?.architecture !== "arm64" || value.compiledPayloadUnchanged !== true ||
        !/^[a-f0-9]{64}$/.test(value.sha256 || "") || !/^[a-f0-9]{64}$/.test(value.sourceSha256 || ""))) {
    throw new Error("macOS Basic vision finalization did not verify its optional compiler pair");
  }
  const basicCpuWorkers = report.basicCpuWorkers;
  if (!basicCpuWorkers || typeof basicCpuWorkers.available !== "boolean" || !Array.isArray(basicCpuWorkers.copies) ||
      basicCpuWorkers.copies.length !== (basicCpuWorkers.available ? 2 : 0) ||
      basicCpuWorkers.copies.some(value => value?.architecture !== "arm64" || value.compiledPayloadUnchanged !== true ||
        !/^[a-f0-9]{64}$/.test(value.sha256 || "") || !/^[a-f0-9]{64}$/.test(value.sourceSha256 || "") ||
        !/^[a-f0-9]{64}$/.test(value.stockSourceSha256 || ""))) {
    throw new Error("macOS Basic CPU worker finalization did not verify its optional compiler pair and both sources");
  }
  const miniLittleBit = report.miniLittleBitKernels;
  if (!Array.isArray(miniLittleBit) || miniLittleBit.length !== 2 || miniLittleBit.some(value =>
    !["arm64", "x86_64"].includes(value?.architecture) || value.architecture !== miniLittleBit[0]?.architecture ||
    value.compiledPayloadUnchanged !== true || !/^[a-f0-9]{64}$/.test(value.sha256 || "") ||
    !/^[a-f0-9]{64}$/.test(value.sourceSha256 || "") || value.sourceSha256 !== miniLittleBit[0]?.sourceSha256)) {
    throw new Error("macOS Mini LittleBit finalization did not verify both compiler copies");
  }
  const swiglu = report.standardCpuSwiGLU;
  if (swiglu && (typeof swiglu.available !== "boolean" || !Array.isArray(swiglu.copies) ||
      swiglu.copies.length !== (swiglu.available ? 2 : 0) ||
      swiglu.copies.some(value => value?.architecture !== "arm64" || value.compiledPayloadUnchanged !== true ||
        !/^[a-f0-9]{64}$/.test(value.sha256 || "") || !/^[a-f0-9]{64}$/.test(value.sourceSha256 || "")))) {
    throw new Error("macOS Standard CPU SwiGLU finalization did not verify its optional compiler pair");
  }
  return report;
}

async function finalizeAppNativeKernels(app, execute = executeFile) {
  const result = await execute(process.env.OMNI_BUILD_PYTHON || "python3", ["-I",
    join(__dirname, "finalize-native-kernel-manifest.py"), "--app-root", resolve(app)],
  { timeout: 30_000, maxBuffer: 64 * 1024, windowsHide: true });
  return checkedFinalization(result.stdout);
}

function finalizeAppNativeKernelsSync(app, execute = execFileSync) {
  const output = execute(process.env.OMNI_BUILD_PYTHON || "python3", ["-I",
    join(__dirname, "finalize-native-kernel-manifest.py"), "--app-root", resolve(app)],
  { timeout: 30_000, maxBuffer: 64 * 1024, windowsHide: true, encoding: "utf8" });
  return checkedFinalization(output);
}

async function createNativeKernelSignOptions(options, { resolveReal = realpath, resolveFile = realpathSync,
  inspectFile = lstat, finalize = finalizeAppNativeKernelsSync } = {}) {
  if (options.platform !== "darwin" || typeof options.app !== "string" || !options.app.endsWith(".app")) {
    throw new Error("Native kernel signing requires its exact macOS app root");
  }
  const root = await resolveReal(resolve(options.app));
  const resources = join(root, "Contents", "Resources");
  const moduleRoots = [join(resources, "engine", "omni_core"),
    join(resources, "engine-runtime", "_internal", "omni_core")];
  async function completePair(library, manifest, name) {
    const paths = moduleRoots.flatMap(module => [join(module, "native", library), join(module, "native", manifest)]);
    const present = await Promise.all(paths.map(async path => {
      try {
        if (!(await inspectFile(path)).isFile()) throw new Error(`${name} signing needs regular compiler pairs`);
        return true;
      } catch (error) {
        if (error?.code === "ENOENT") return false;
        throw error;
      }
    }));
    const all = present.every(Boolean);
    if (!all && present.some(Boolean)) throw new Error(`${name} signing requires both complete copies`);
    return all;
  }
  const hasVision = await completePair(visionLibrary, visionManifest, "Basic vision");
  const hasSwiGLU = await completePair(swigluLibrary, swigluManifest, "Standard CPU SwiGLU");
  const hasBasicCpuWorkers = await completePair(basicCpuWorkerLibrary, basicCpuWorkerManifest, "Basic CPU worker");
  if (!(await completePair(miniLittleBitLibrary, miniLittleBitManifest, "Mini LittleBit"))) {
    throw new Error("Mini LittleBit signing requires both complete copies");
  }
  const miniCopies = await Promise.all(moduleRoots.map(module => resolveReal(join(module, "native", miniLittleBitLibrary))));
  if (new Set(miniCopies).size !== moduleRoots.length) throw new Error("Mini LittleBit signing requires distinct library paths");
  const libraries = await Promise.all(["omni_packed_kernel.dylib", "omni_ultra_packed_kernel.dylib", ...basicLibraries,
    ...(hasVision ? [visionLibrary] : []), ...(hasSwiGLU ? [swigluLibrary] : []), ...(hasBasicCpuWorkers ? [basicCpuWorkerLibrary] : [])]
    .flatMap(library => moduleRoots.map(module => resolveReal(join(module, "native", library)))));
  libraries.push(...miniCopies);
  if (libraries.some(path => !contained(root, path))) throw new Error("Native kernel signer encountered a foreign library root");
  const signedChildren = new Set();
  let rootSeen = false;
  const original = options.optionsForFile;
  return {
    options: { ...options, optionsForFile: file => {
      // The pinned osx-sign API consumes this return synchronously. A Promise
      // would discard per-file entitlements and race the outer codesign seal.
      const path = resolveFile(resolve(file));
      if (!contained(root, path) || rootSeen) throw new Error("Unexpected native kernel signing root or callback order");
      const perFile = original ? original(file) : null;
      if (perFile && typeof perFile.then === "function") throw new Error("Native signing needs synchronous per-file options");
      if (path === root) {
        // The pinned standard signer invokes this callback after successfully
        // signing every child, and before codesign seals the outer Resources.
        if (libraries.some(library => !signedChildren.has(library))) {
          throw new Error("Native kernel manifests cannot precede nested library signing");
        }
        const result = finalize(root);
        if (result && typeof result.then === "function") throw new Error("Native kernel finalization must finish synchronously before the outer seal");
        if (result?.basicVisionForward && result.basicVisionForward.available !== hasVision) {
          throw new Error("Basic vision signing and compiler pair finalization disagree");
        }
        if ((result?.basicCpuWorkers?.available ?? false) !== hasBasicCpuWorkers) {
          throw new Error("Basic CPU worker signing and compiler pair finalization disagree");
        }
        if ((result?.standardCpuSwiGLU?.available ?? false) !== hasSwiGLU) {
          throw new Error("Standard CPU SwiGLU signing and compiler pair finalization disagree");
        }
        rootSeen = true;
      } else if (libraries.includes(path)) {
        signedChildren.add(path);
      }
      return perFile;
    } },
    assertCompleted() {
      if (!rootSeen) throw new Error("The standard signer did not seal the expected native app root");
    }
  };
}

module.exports = async function signMacApp(options) {
  const { signAsync } = await import("@electron/osx-sign");
  const { retry } = require("builder-util");
  // Same pinned retry policy as electron-builder, with fresh callback custody
  // on each attempt rather than mistaking a retry for post-root child signing.
  await retry(async () => {
    const wrapped = await createNativeKernelSignOptions(options);
    await signAsync(wrapped.options);
    wrapped.assertCompleted();
  }, { retries: 3, interval: 5000, backoff: 5000 });
};
module.exports.createNativeKernelSignOptions = createNativeKernelSignOptions;
module.exports.finalizeAppNativeKernels = finalizeAppNativeKernels;
module.exports.finalizeAppNativeKernelsSync = finalizeAppNativeKernelsSync;
