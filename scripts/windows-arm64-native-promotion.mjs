// Offline custody join. It verifies exact release inputs and an independently
// approved review record; it does not run Authenticode, codecs or a GPU test.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { lstat, readFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";

const SHA256 = /^[a-f0-9]{64}$/u;
const THUMBPRINT = /^[a-f0-9]{40}$/iu;
const CUDA_SOURCES = ["mini_littlebit_cuda_arithmetic.h", "mini_littlebit_cuda_f64.cu", "mini_littlebit_cuda_windows_budget.h"];
const NATIVE_PAYLOAD_SEALS = ["workerExecutableSha256", "pythonDllSha256", "payloadInventorySha256"];
const CODEC_OBSERVATION_FIELDS = ["hostArchitecture", "workerExecutableSha256", "runtimeId", "binarySha256",
  "installedApplicationTested", "win32EncodedAudioRoundtrip", "h264Mp4Roundtrip"];
const CUDA_OBSERVATION_FIELDS = ["hostArchitecture", "workerExecutableSha256", "device", "physicalDeviceTested", "driverVersion",
  "computeCapability", "binaryPeMachine", "sourceSha256", "binarySha256", "operation", "cpuOutputSha256",
  "cudaOutputSha256", "fallbackObserved", "samples", "cpuMedianMs", "cudaMedianMs"];
const take = (value, fields) => Object.fromEntries(fields.map(key => [key, value?.[key]]));
export const NATIVE_WINDOWS_ARM64_SMOKE_SCOPE = "native-windows-arm64-signed-package-smoke";
export const NATIVE_WINDOWS_ARM64_SOURCE_SMOKE_SCOPE = "native-windows-arm64-source-package-smoke";

export function parseWindowsPackageSmoke(bytes) {
  // Windows PowerShell can prefix UTF-8 JSON with a BOM. The parse view
  // strips it; approval and artifact custody still hash the original bytes.
  return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
}

function requireValue(condition, message) {
  if (!condition) throw new Error(message);
}

function sha256(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

function digest(value) {
  return typeof value === "string" && SHA256.test(value);
}

async function readEvidence(path, label) {
  const metadata = await lstat(path);
  requireValue(metadata.isFile() && metadata.size > 0 && metadata.size <= 65536,
    `Native Windows ARM64 ${label} must be a small regular file.`);
  return readFile(path);
}

async function sealedEvidence(path, expectedSha256, label) {
  const bytes = await readEvidence(path, label);
  requireValue(sha256(bytes) === expectedSha256, `Native Windows ARM64 ${label} SHA-256 does not match its approval pin.`);
  return bytes;
}

export async function loadWindowsArm64Promotion({ path, receiptSha256, sourceCommit, appVersion }) {
  requireValue(typeof path === "string" && path.length > 0 && digest(receiptSha256),
    "Native Windows ARM64 promotion requires a receipt path and independently pinned lowercase SHA-256.");
  const receiptPath = resolve(path);
  const receipt = JSON.parse((await sealedEvidence(receiptPath, receiptSha256, "promotion receipt")).toString("utf8"));
  requireValue(receipt?.format === "omni-windows-arm64-release-promotion" && receipt.version === 1 &&
    receipt.sourceCommit === sourceCommit && receipt.appVersion === appVersion && digest(receipt.packageSmokeSha256),
    "Expected a stable native ARM64 promotion receipt for the exact release version and source commit.");
  return { receipt, receiptSha256, evidenceRoot: dirname(receiptPath) };
}

async function verifyDependencyClosure(evidenceRoot, dependencies, sourceFile, inlineEvidence) {
  const selected = async (name, hash, label, inline) => {
    if (!inlineEvidence) return sealedEvidence(join(evidenceRoot, name), hash, label);
    requireValue(typeof inline === "string" && Buffer.byteLength(inline) > 0 && Buffer.byteLength(inline) <= 65536,
      `Native source build requires its exact ${label} bytes.`);
    const bytes = Buffer.from(inline, "utf8");
    requireValue(sha256(bytes) === hash, `Native source build ${label} differs from its sealed digest.`);
    return bytes;
  };
  const [qualifiedBytes, runtimeLock, builder, buildLock, upstreamLock] = await Promise.all([
    selected("dependency-qualification.json", dependencies.dependencyReceiptSha256, "dependency qualification receipt", inlineEvidence?.dependencyReceipt),
    selected("windows-arm64-candidate-resolved.lock", dependencies.runtimeWheelLockSha256, "resolved native dependency lock", inlineEvidence?.runtimeWheelLock),
    sourceFile("scripts/build-windows-arm64-dependency-candidate.py"), sourceFile("engine/locks/windows-arm64-candidate-arrow-tools.lock"),
    sourceFile("engine/locks/windows-arm64-candidate-upstream.lock")
  ]);
  const qualified = JSON.parse(qualifiedBytes.toString("utf8"));
  const builderText = builder.toString("utf8");
  const arrowVersion = /^ARROW_VERSION = "(\d+\.\d+\.\d+)"$/mu.exec(builderText)?.[1];
  const arrowSource = /^ARROW_SHA512 = "([a-f0-9]{128})"$/mu.exec(builderText)?.[1];
  const wheelHash = qualified?.pyarrow?.sha256;
  const pinnedWheelCount = upstreamLock.toString("utf8").match(/^[a-z0-9-]+==[^ ]+ --hash=sha256:[a-f0-9]{64}$/gmu)?.length;
  requireValue(qualified?.scope === "native-windows-arm64-dependency-candidate" && qualified.python === "3.11.9" &&
    qualified.releaseQualified === false && qualified.dependencyRoundtripsPassed === true && qualified.encodedWin32AudioFixturePassed === true &&
    qualified.builderSourceSha256 === sha256(builder) && qualified.buildWheelLockSha256 === sha256(buildLock) &&
    qualified.runtimeWheelLockSha256 === dependencies.runtimeWheelLockSha256 && qualified.runtimeWheelCount === pinnedWheelCount + 1 &&
    arrowVersion && arrowSource && qualified.pyarrow?.version === arrowVersion && qualified.pyarrow.apacheSourceSha512 === arrowSource &&
    qualified.pyarrow.file === `repaired-wheel/pyarrow-${arrowVersion}-cp311-cp311-win_arm64.whl` && digest(wheelHash) &&
    runtimeLock.equals(Buffer.concat([upstreamLock, Buffer.from(`\npyarrow==${arrowVersion} --hash=sha256:${wheelHash}\n`)])),
    "Native promotion requires the exact checked-in native dependency closure plus the reviewed source-built ARM64 PyArrow wheel pin.");
}

/** Ordinary same-source release custody; no independent device-performance attestation. */
export async function verifyWindowsArm64SourceBuild({ windows, sourceRoot }) {
  const dependencies = windows.nativeSourceBuild;
  const payload = windows.nsis?.nativeWorker;
  requireValue(windows.scope === NATIVE_WINDOWS_ARM64_SOURCE_SMOKE_SCOPE && windows.architecture === "arm64" &&
    /^[a-f0-9]{40}$/u.test(windows.sourceCommit ?? "") && dependencies &&
    [dependencies.dependencyReceiptSha256, dependencies.runtimeWheelLockSha256, ...NATIVE_PAYLOAD_SEALS.map(key => payload?.[key])].every(digest),
    "Native source release requires its exact source, dependency and sealed worker identities.");
  requireValue([windows.zip?.nativeWorker, windows.nsis?.nativeWorker].every(runtime =>
    runtime?.workerPeMachine === "arm64" && runtime?.pythonPeMachine === "arm64" &&
    runtime?.workerArchitecture === "arm64" && runtime?.nativeFormatLibrariesPeVerified === true && runtime?.payloadBytesVerified === true &&
    digest(runtime.workerReceiptSha256) && runtime.workerReceiptSha256 === payload.workerReceiptSha256 &&
    NATIVE_PAYLOAD_SEALS.every(key => runtime[key] === payload[key])),
    "Native source release requires identical, verified ARM64 worker payloads in ZIP and NSIS.");
  if (windows.signing?.fullySigned) {
    const signatures = [windows.zip?.desktopSignature, windows.nsis?.desktopSignature, windows.nsis?.installerSignature];
    const signer = signatures[0]?.signerThumbprint;
    requireValue(typeof signer === "string" && THUMBPRINT.test(signer) && signatures.every(signature =>
      signature?.valid === true && signature.status === "Valid" && signature.signerThumbprint?.toLowerCase() === signer.toLowerCase() &&
      typeof signature.timestampSubject === "string" && signature.timestampSubject.trim()),
      "Signed native source packages require the same timestamped Authenticode signer on both app copies and the installer.");
  }
  const sourceFile = relative => execFileSync("git", ["show", `${windows.sourceCommit}:${relative}`], {
    cwd: sourceRoot, env: { ...process.env, GIT_NO_LAZY_FETCH: "1" }, timeout: 5000, maxBuffer: 1024 ** 2, stdio: ["ignore", "pipe", "pipe"]
  });
  await verifyDependencyClosure(undefined, dependencies, sourceFile, dependencies);
  const cudaSource = await checkedInCudaSource(sourceFile);
  requireValue([windows.zip?.miniCudaSidecar, windows.nsis?.miniCudaSidecar].every(sidecar =>
    sidecar?.workerArchitecture === "arm64" && sidecar.manifest?.sourceSha256 === cudaSource),
    "Native source release requires the matching native CUDA sidecar from its checked-in sources.");
  return { workerExecutableSha256: payload.workerExecutableSha256,
    runtimeWheelLockSha256: dependencies.runtimeWheelLockSha256,
    cudaSidecarSha256: windows.nsis.miniCudaSidecar.manifest.sha256 };
}

async function checkedInWindowsArm64Codec(sourceFile) {
  const [policy, manifest] = await Promise.all(["ffmpeg-runtime-policy.json", "ffmpeg-runtime-manifest.json"].map(async name =>
    JSON.parse((await sourceFile(`licenses/${name}`)).toString("utf8"))));
  const provisioning = policy.executable?.automaticProvisioning;
  const selected = manifest.artifacts?.filter(artifact => artifact.target === "win32-arm64");
  requireValue(policy.executable?.bundled === false && provisioning?.status === "ready-pinned" &&
    provisioning.manifestContentSha256 === sha256(JSON.stringify(manifest)) && selected?.length === 1 &&
    digest(selected[0].binary?.sha256) && selected[0].provenance?.completeCorrespondingSourceReviewed === true &&
    selected[0].provenance?.allLinkedNonSystemLibrariesReviewed === true && selected[0].provenance?.distributionLicenseReviewed === true,
    "Native Windows promotion needs the exact checked-in pinned ARM64 codec and reviewed external source material.");
  return selected[0];
}

async function checkedInCudaSource(sourceFile) {
  const hash = createHash("sha256");
  for (const name of CUDA_SOURCES) {
    hash.update(`${name}\0`, "ascii");
    hash.update(await sourceFile(`engine/omni_core/kernels/${name}`));
  }
  return hash.digest("hex");
}

export async function verifyWindowsArm64Promotion(input) {
  requireValue(input.promotion?.receipt?.format === "omni-windows-arm64-release-promotion",
    "Expected a stable native ARM64 promotion receipt, not a review draft.");
  return verifyWindowsArm64Evidence(input, true);
}

/** A worksheet only. The stable loader will reject its format even if pinned. */
export async function createWindowsArm64PromotionDraft({ windows, smokeBytes, sourceRoot, sourceCommit, appVersion, evidenceRoot }) {
  const [dependency, lock] = await Promise.all([
    readEvidence(join(evidenceRoot, "dependency-qualification.json"), "dependency qualification receipt"),
    readEvidence(join(evidenceRoot, "windows-arm64-candidate-resolved.lock"), "resolved native dependency lock"),
  ]);
  const receipt = { format: "omni-windows-arm64-release-promotion-draft", version: 1, appVersion, sourceCommit,
    packageSmokeSha256: sha256(smokeBytes), signerThumbprint: windows.nsis?.installerSignature?.signerThumbprint,
    dependencies: { ...take(windows.nsis?.nativeWorker, NATIVE_PAYLOAD_SEALS), dependencyReceiptSha256: sha256(dependency),
      runtimeWheelLockSha256: sha256(lock), redistributionReviewed: false, reviewReference: null },
    codecs: take(windows.nativeCodecQualification, CODEC_OBSERVATION_FIELDS),
    cuda: take(windows.nativeCudaQualification, CUDA_OBSERVATION_FIELDS) };
  await verifyWindowsArm64Evidence({ promotion: { receipt, evidenceRoot }, windows, smokeBytes, sourceRoot }, false);
  return receipt;
}

async function verifyWindowsArm64Evidence({ promotion, windows, smokeBytes, sourceRoot }, reviewed) {
  const { receipt, receiptSha256, evidenceRoot } = promotion;
  requireValue(sha256(smokeBytes) === receipt.packageSmokeSha256,
    "Native promotion is not bound to the exact Windows ARM64 package smoke receipt.");
  requireValue(windows.scope === NATIVE_WINDOWS_ARM64_SMOKE_SCOPE &&
    windows.sourceCommit === receipt.sourceCommit && windows.architecture === "arm64",
    "Native promotion needs the exact signed native ARM64 package smoke, not a generic or candidate report.");
  requireValue(windows.releaseQualified !== false && windows.signing?.expectedSigned === true &&
    windows.signing?.fullySigned === true && windows.signing?.state === "signed" &&
    windows.nsis?.desktopLaunch === true && windows.nsis?.desktopShellLaunched === true && windows.nsis?.silentInstall === true,
    "Native promotion needs signed, installed ARM64 shell smoke, not the unsigned candidate run.");
  const signatures = [windows.zip?.desktopSignature, windows.nsis?.desktopSignature, windows.nsis?.installerSignature];
  requireValue(typeof receipt.signerThumbprint === "string" && THUMBPRINT.test(receipt.signerThumbprint) &&
    signatures.every(signature => signature?.valid === true && signature?.status === "Valid" &&
      typeof signature.signerThumbprint === "string" && signature.signerThumbprint.toLowerCase() === receipt.signerThumbprint.toLowerCase() &&
      typeof signature.timestampSubject === "string" && signature.timestampSubject.trim().length > 0),
    "Native promotion needs three timestamped signatures with the same valid Authenticode signer.");

  const { dependencies, codecs, cuda } = receipt;
  requireValue(dependencies && (!reviewed || dependencies.redistributionReviewed === true &&
    typeof dependencies.reviewReference === "string" && dependencies.reviewReference.trim()) &&
    [dependencies.runtimeWheelLockSha256, dependencies.dependencyReceiptSha256, ...NATIVE_PAYLOAD_SEALS.map(key => dependencies[key])].every(digest),
    "Native promotion needs reviewed hash-locked native dependencies tied to the exact frozen worker.");
  requireValue([windows.zip?.nativeWorker, windows.nsis?.nativeWorker].every(runtime =>
    runtime?.workerPeMachine === "arm64" && runtime?.pythonPeMachine === "arm64" && runtime?.nativeFormatLibrariesPeVerified === true &&
    NATIVE_PAYLOAD_SEALS.every(key => runtime[key] === dependencies[key])),
    "Native promotion needs the same sealed native runtime in ZIP and silent NSIS install.");

  // Resolve these release pins from the verified commit object, never a
  // modified working copy or the evidence bundle itself.
  const sourceFile = relative => execFileSync("git", ["show", `${receipt.sourceCommit}:${relative}`], {
    cwd: sourceRoot, env: { ...process.env, GIT_NO_LAZY_FETCH: "1" }, timeout: 5000, maxBuffer: 1024 ** 2, stdio: ["ignore", "pipe", "pipe"]
  });
  await verifyDependencyClosure(evidenceRoot, dependencies, sourceFile);
  const [codec, cudaSource] = await Promise.all([checkedInWindowsArm64Codec(sourceFile), checkedInCudaSource(sourceFile)]);
  requireValue(codecs?.hostArchitecture === "arm64" && codecs.workerExecutableSha256 === dependencies.workerExecutableSha256 &&
    codecs.installedApplicationTested === true && codecs.win32EncodedAudioRoundtrip === true && codecs.h264Mp4Roundtrip === true &&
    codecs.runtimeId === codec.id && codecs.binarySha256 === codec.binary.sha256,
    "Native promotion needs installed ARM64 audio/video tests using the exact pinned ARM64 codec.");
  {
    const observed = windows.nativeCodecQualification;
    requireValue(observed?.format === "omni-windows-arm64-installed-codec-probe" && observed.version === 1 &&
      observed.hostArchitecture === "arm64" && observed.workerExecutableSha256 === codecs.workerExecutableSha256 &&
      observed.runtimeId === codecs.runtimeId && observed.binarySha256 === codecs.binarySha256 &&
      observed.installedApplicationTested === true && observed.win32EncodedAudioRoundtrip === true &&
      observed.h264Mp4Roundtrip === true && observed.decodedVideoFrames === 4 &&
      Number.isSafeInteger(observed.decodedAudioSamples) && observed.decodedAudioSamples >= 12_000 && observed.decodedAudioSamples <= 18_000,
      "Local signed native ARM64 qualification needs its exact installed codec probe evidence from the package smoke.");
  }

  requireValue(cuda?.hostArchitecture === "arm64" && cuda.workerExecutableSha256 === dependencies.workerExecutableSha256 &&
    cuda.physicalDeviceTested === true && cuda.device === "rtx-spark" && typeof cuda.driverVersion === "string" && cuda.driverVersion.trim() &&
    cuda.computeCapability === "12.1" && cuda.binaryPeMachine === "arm64" && cuda.sourceSha256 === cudaSource &&
    digest(cuda.binarySha256) && [windows.zip?.miniCudaSidecar, windows.nsis?.miniCudaSidecar].every(sidecar =>
      sidecar?.manifest?.sha256 === cuda.binarySha256 && sidecar?.manifest?.sourceSha256 === cudaSource) &&
    cuda.operation === "mini-littlebit-ordered-f64" && digest(cuda.cpuOutputSha256) && cuda.cudaOutputSha256 === cuda.cpuOutputSha256 &&
    Number.isSafeInteger(cuda.samples) && cuda.samples >= 3 && Number.isFinite(cuda.cpuMedianMs) &&
    Number.isFinite(cuda.cudaMedianMs) && cuda.cudaMedianMs > 0 && cuda.cpuMedianMs > cuda.cudaMedianMs && cuda.fallbackObserved === false,
    "Native promotion needs physical RTX Spark exactness and timing for the exact packaged ARM64 sidecar.");
  {
    const observed = windows.nativeCudaQualification;
    requireValue(observed?.format === "omni-windows-arm64-installed-cuda-probe" && observed.version === 1 &&
      windows.cudaDeviceTested === true && observed.installedApplicationTested === true &&
      observed.timingScope === "warmed-tile-with-host-transfers" && CUDA_OBSERVATION_FIELDS.every(key => observed[key] === cuda[key]),
      "Local signed native ARM64 qualification needs matching installed CUDA probe evidence from the package smoke.");
  }

  return { receiptSha256, workerExecutableSha256: dependencies.workerExecutableSha256,
    runtimeWheelLockSha256: dependencies.runtimeWheelLockSha256, codecRuntimeId: codec.id,
    cudaSidecarSha256: cuda.binarySha256, cudaDeviceQualificationRecorded: true };
}
