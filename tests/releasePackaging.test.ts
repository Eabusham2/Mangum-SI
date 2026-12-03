import { createHash } from "node:crypto";
import { execFileSync, spawnSync } from "node:child_process";
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  readdirSync,
  rmSync,
  truncateSync,
  writeFileSync
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { zipSync } from "fflate";
import { afterEach, describe, expect, it } from "vitest";

const repository = resolve(".");
const packageDocument = JSON.parse(
  readFileSync(join(repository, "package.json"), "utf8")
) as {
  version: string;
  build: { productName: string };
};
const temporaryDirectories: string[] = [];
const commitProbe = spawnSync(
  "git",
  ["rev-parse", "--verify", "HEAD^{commit}"],
  { cwd: repository, encoding: "utf8" }
);
if (commitProbe.status !== 0 || !/^[a-f0-9]{40}$/u.test(commitProbe.stdout.trim())) {
  throw new Error(commitProbe.stderr || "Could not resolve the release fixture commit.");
}
const sourceCommit = commitProbe.stdout.trim();

function publicName(name: string): string {
  return name.replace(/\s+/gu, ".");
}

function linuxArtifactArchitecture(
  architecture: "x64" | "arm64",
  extension: "AppImage" | "deb" | "tar.gz"
): string {
  if (architecture !== "x64") return architecture;
  if (extension === "AppImage") return "x86_64";
  if (extension === "deb") return "amd64";
  return architecture;
}

function hash(bytes: Buffer | string): string {
  return createHash("sha256").update(bytes).digest("hex");
}

const ffmpegPolicySha256 = hash(
  readFileSync(join(repository, "licenses/ffmpeg-runtime-policy.json"))
);
const legalFileCount = 3 + readdirSync(join(repository, "licenses")).length;

function packagedCompliance(
  kind: "desktop-artifact-compliance" | "mobile-artifact-compliance",
  platform?: "android" | "ios"
): Record<string, unknown> {
  return {
    schemaVersion: 1,
    kind,
    ...(platform ? { platform } : {}),
    legalFilesVerified: legalFileCount,
    ffmpegExecutableBundled: false,
    ffmpegPolicySha256
  };
}

function legalArchive(prefix: string): Record<string, Uint8Array> {
  const entries: Record<string, Uint8Array> = {};
  for (const name of ["LICENSE.md", "COMMERCIAL_LICENSE.md", "THIRD_PARTY_NOTICES.md"]) {
    entries[`${prefix}${name}`] = readFileSync(join(repository, name));
  }
  for (const name of readdirSync(join(repository, "licenses"))) {
    entries[`${prefix}licenses/${name}`] = readFileSync(
      join(repository, "licenses", name)
    );
  }
  return entries;
}

function workerSmoke(): Record<string, unknown> {
  return {
    engineVersion: packageDocument.version,
    protocolVersion: 1,
    healthOnly: true,
    persistedBrain: false,
    safeTensorCheckpoint: false,
    sqliteEventLog: false
  };
}

function miniCudaSidecar(platform: "win32" | "linux", arch: "x64" | "arm64" = "x64") {
  const workerArchitecture = platform === "win32" ? "x64" : arch;
  const spark = platform === "win32" && arch === "arm64", toolkitVersion = spark ? "13.4" : "12.8";
  return {
    built: true, verified: true, sourceAndFrozenCopiesVerified: true, deviceQualificationPerformed: false,
    nvidiaLicenseSha256: "d".repeat(64), desktopArchitecture: arch, workerArchitecture, toolkitVersion,
    manifest: { format: "omni-mini-cuda-f64-kernel", backend: "cuda", abi: 1,
      platform, architecture: workerArchitecture === "arm64" ? "aarch64" : platform === "win32" ? "amd64" : "x86_64",
      sm: spark ? "121" : null, compiler: `Cuda compilation tools, release ${toolkitVersion}, V${toolkitVersion}.${spark ? 92 : 93}`,
      file: `omni_mini_littlebit_cuda_f64.${platform === "win32" ? "dll" : "so"}`,
      sha256: "a".repeat(64), sourceSha256: "b".repeat(64), deviceQualificationPerformed: false }
  };
}

const broadcastFixture = { format: "omni-ios-broadcast-package", version: 1, hostBundleId: "ai.omniagi.companion",
  extensionBundleId: "ai.omniagi.companion.screenbroadcast", appGroup: "group.ai.omniagi.companion.screenbroadcast",
  embedded: true, signedDeviceTested: false };

function iosFixtureArchive(includeBroadcast: boolean, extensionGroup: string): Uint8Array {
  const app = "Payload/Omni AGI Companion.app", extension = `${app}/PlugIns/OmniScreenBroadcast.appex`;
  const plist = (body: string) => Buffer.from(`<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict>${body}</dict></plist>`);
  const field = (key: string, value: string) => `<key>${key}</key><string>${value}</string>`;
  const host = plist(field("CFBundleIdentifier", broadcastFixture.hostBundleId) + field("OmniBroadcastAppGroup", broadcastFixture.appGroup));
  const upload = plist(field("CFBundleIdentifier", broadcastFixture.extensionBundleId) +
    field("CFBundleExecutable", "OmniScreenBroadcast") + field("OmniBroadcastAppGroup", extensionGroup) +
    "<key>NSExtension</key><dict>" + field("NSExtensionPointIdentifier", "com.apple.broadcast-services-upload") +
    field("NSExtensionPrincipalClass", "OmniScreenBroadcast.SampleHandler") +
    field("RPBroadcastProcessMode", "RPBroadcastProcessModeSampleBuffer") + "</dict>");
  return zipSync({ [`${app}/Info.plist`]: host, ...(includeBroadcast ? {
    [`${extension}/Info.plist`]: upload, [`${extension}/OmniScreenBroadcast`]: Buffer.from("cffaedfe" + "00".repeat(28), "hex")
  } : {}) });
}

function writeReleaseFixture({ includeIosBroadcast = true, extensionGroup = broadcastFixture.appGroup } = {}): string {
  const directory = mkdtempSync(join(tmpdir(), "omni-release-verifier-"));
  temporaryDirectories.push(directory);
  const product = packageDocument.build.productName;
  const version = packageDocument.version;
  const artifact = (name: string, bytes = Buffer.from(`fixture:${name}`)): { name: string; bytes: number; sha256: string } => {
    writeFileSync(join(directory, name), bytes);
    return { name, bytes: bytes.length, sha256: hash(bytes) };
  };

  for (const arch of ["x64", "arm64"] as const) {
    const portableRuntime = { portableProtocol: 1, appVersion: version, sourceCommit,
      desktopArchitecture: arch, workerArchitecture: "x64", runtimeReceiptVerified: true,
      selectedInstanceTested: false, destinationReservationTested: false, neuralAcceptanceTested: false };
    const windowsExe = artifact(`${product}-${version}-Windows-${arch}.exe`);
    const windowsZip = artifact(`${product}-${version}-Windows-${arch}.zip`);
    const macDmg = artifact(`${product}-${version}-macOS-${arch}.dmg`);
    const macZip = artifact(`${product}-${version}-macOS-${arch}.zip`);
    const linuxAppImage = artifact(
      `${product}-${version}-Linux-${linuxArtifactArchitecture(arch, "AppImage")}.AppImage`
    );
    const linuxDeb = artifact(
      `${product}-${version}-Linux-${linuxArtifactArchitecture(arch, "deb")}.deb`
    );
    const linuxTar = artifact(
      `${product}-${version}-Linux-${linuxArtifactArchitecture(arch, "tar.gz")}.tar.gz`
    );

    writeFileSync(
      join(directory, `windows-package-smoke-${arch}.json`),
      JSON.stringify({
        sourceCommit,
        architecture: arch,
        zip: {
          ...windowsZip,
          compliance: packagedCompliance("desktop-artifact-compliance"),
          packagedWorkerArchitecture: "x64",
          desktopArchitecture: arch,
          desktopSignature: { valid: false },
          portableRuntime,
          miniCudaSidecar: miniCudaSidecar("win32", arch),
          rpcSmoke: workerSmoke()
        },
        nsis: {
          ...windowsExe,
          compliance: packagedCompliance("desktop-artifact-compliance"),
          packagedWorkerArchitecture: "x64",
          desktopArchitecture: arch,
          silentInstall: true,
          desktopShellLaunched: true,
          neuralAcceptanceTested: false,
          installerSignature: { valid: false },
          desktopSignature: { valid: false },
          portableRuntime,
          miniCudaSidecar: miniCudaSidecar("win32", arch),
          rpcSmoke: workerSmoke()
        },
        signing: {
          expectedSigned: false,
          fullySigned: false,
          state: "unsigned-signed-ready"
        }
      })
    );
    writeFileSync(
      join(directory, `mac-package-smoke-${arch}.json`),
      JSON.stringify({
        sourceCommit,
        architecture: arch,
        platform: "mac",
        artifacts: [macDmg, macZip],
        verifiedArchive: macZip.name,
        portableRuntime: { ...portableRuntime, runtimeLayout: "portable-posix-native-v1", platform: "darwin", workerArchitecture: arch },
        artifactCompliance: {
          [macDmg.name]: packagedCompliance("desktop-artifact-compliance"),
          [macZip.name]: packagedCompliance("desktop-artifact-compliance")
        },
        desktopShellLaunched: true,
        neuralAcceptanceTested: false,
        formatValidation: {
          dmg: { verified: true },
          zip: { extracted: true }
        },
        workerSmoke: workerSmoke(),
        signing: {
          expectedSigned: false,
          expectedNotarized: false,
          signatureValid: false,
          certificateSigned: false,
          notarized: false,
          state: "unsigned-signed-ready"
        }
      })
    );
    writeFileSync(
      join(directory, `linux-package-smoke-${arch}.json`),
      JSON.stringify({
        sourceCommit,
        architecture: arch,
        platform: "linux",
        artifacts: [linuxAppImage, linuxDeb, linuxTar],
        verifiedArchive: linuxTar.name,
        portableRuntime: { ...portableRuntime, runtimeLayout: "portable-posix-native-v1", platform: "linux", workerArchitecture: arch },
        artifactCompliance: {
          [linuxAppImage.name]: packagedCompliance("desktop-artifact-compliance"),
          [linuxDeb.name]: packagedCompliance("desktop-artifact-compliance"),
          [linuxTar.name]: packagedCompliance("desktop-artifact-compliance")
        },
        artifactMiniCudaSidecar: {
          [linuxAppImage.name]: miniCudaSidecar("linux", arch),
          [linuxDeb.name]: miniCudaSidecar("linux", arch),
          [linuxTar.name]: miniCudaSidecar("linux", arch)
        },
        desktopShellLaunched: true,
        neuralAcceptanceTested: false,
        formatValidation: {
          "tar.gz": { extracted: true },
          deb: {
            extracted: true,
            architecture: arch === "arm64" ? "arm64" : "amd64"
          },
          AppImage: { extracted: true }
        },
        workerSmoke: workerSmoke(),
        signing: {
          expectedSigned: false,
          expectedNotarized: false,
          state: "not-applicable"
        }
      })
    );
  }
  const androidDebug = artifact(
    `Omni-AGI-Companion-${version}-Android-debug-signed.apk`
  );
  const androidRelease = artifact(
    `Omni-AGI-Companion-${version}-Android-release-unsigned.apk`
  );
  writeFileSync(
    join(directory, "android-package-smoke.json"),
    JSON.stringify({
      schemaVersion: 1,
      sourceCommit,
      platform: "android",
      version,
      sameBrainGateway: {
        protocolVersion: 1,
        emulatorTested: true,
        streamedChat: true,
        attachmentStreaming: true
      },
      artifacts: {
        debug: {
          ...androidDebug,
          compliance: packagedCompliance("mobile-artifact-compliance", "android"),
          variant: "debug",
          installable: true,
          zipAligned: true,
          signing: { state: "debug-signed", verified: true }
        },
        release: {
          ...androidRelease,
          compliance: packagedCompliance("mobile-artifact-compliance", "android"),
          variant: "release",
          installable: false,
          zipAligned: true,
          signing: { state: "unsigned-signed-ready", verified: true }
        }
      }
    })
  );
  const ios = artifact(`Omni-AGI-Companion-${version}-iOS-unsigned.ipa`, Buffer.from(iosFixtureArchive(includeIosBroadcast, extensionGroup)));
  writeFileSync(
    join(directory, "ios-package-smoke.json"),
    JSON.stringify({
      schemaVersion: 1,
      sourceCommit,
      platform: "ios",
      version,
      sameBrainGateway: {
        protocolVersion: 1,
        emulatorTested: true,
        streamedChat: true,
        attachmentStreaming: true
      },
      artifact: {
        ...ios,
        broadcastExtension: broadcastFixture,
        compliance: packagedCompliance("mobile-artifact-compliance", "ios"),
        variant: "release",
        installable: false,
        signing: { state: "unsigned-signed-ready", verified: true }
      }
    })
  );
  return directory;
}

function verify(directory: string, ...options: string[]): string {
  const result = spawnSync(
    process.execPath,
    [
      join(repository, "tests/checks/verify-release-artifacts.mjs"),
      "--directory",
      directory,
      "--source-commit",
      sourceCommit,
      ...options
    ],
    { cwd: repository, encoding: "utf8" }
  );
  if (result.status !== 0) {
    throw new Error(result.stderr || result.stdout || `Verifier exited ${String(result.status)}.`);
  }
  return result.stdout;
}

function nativePromotionFixture(editSmoke?: (row: any) => void, editPromotion?: (row: any) => void, smokeBom = false) {
  const directory = writeReleaseFixture();
  const approvalRoot = mkdtempSync(join(tmpdir(), "omni-native-promotion-fixture-"));
  temporaryDirectories.push(approvalRoot);
  const smokePath = join(directory, "windows-package-smoke-arm64.json");
  const smoke = JSON.parse(readFileSync(smokePath, "utf8"));
  const signature = { valid: true, status: "Valid", signerThumbprint: "A".repeat(40), timestampSubject: "Inert fixture timestamp" };
  const nativeWorker = { workerExecutableSha256: "b".repeat(64), pythonDllSha256: "c".repeat(64),
    payloadInventorySha256: "d".repeat(64), workerPeMachine: "arm64", pythonPeMachine: "arm64", nativeFormatLibrariesPeVerified: true };
  const kernelDirectory = join(repository, "engine", "omni_core", "kernels");
  const sourceDigest = createHash("sha256");
  for (const name of ["mini_littlebit_cuda_arithmetic.h", "mini_littlebit_cuda_f64.cu", "mini_littlebit_cuda_windows_budget.h"]) {
    sourceDigest.update(`${name}\0`, "ascii"); sourceDigest.update(readFileSync(join(kernelDirectory, name)));
  }
  const cudaSource = sourceDigest.digest("hex");
  for (const layout of [smoke.zip, smoke.nsis]) {
    layout.packagedWorkerArchitecture = "arm64";
    layout.portableRuntime.workerArchitecture = "arm64";
    layout.desktopSignature = signature;
    layout.nativeWorker = nativeWorker;
    layout.miniCudaSidecar.workerArchitecture = "arm64";
    layout.miniCudaSidecar.manifest.architecture = "arm64";
    layout.miniCudaSidecar.manifest.sourceSha256 = cudaSource;
  }
  smoke.nsis.installerSignature = signature;
  smoke.nsis.desktopLaunch = true;
  smoke.signing = { expectedSigned: true, fullySigned: true, state: "signed" };
  const codec = JSON.parse(readFileSync(join(repository, "licenses", "ffmpeg-runtime-manifest.json"), "utf8")).artifacts.find((row: { target: string }) => row.target === "win32-arm64");
  smoke.scope = "native-windows-arm64-signed-package-smoke";
  smoke.nativeCodecQualification = { format: "omni-windows-arm64-installed-codec-probe", version: 1,
    hostArchitecture: "arm64", workerExecutableSha256: nativeWorker.workerExecutableSha256,
    runtimeId: codec.id, binarySha256: codec.binary.sha256, installedApplicationTested: true,
    win32EncodedAudioRoundtrip: true, h264Mp4Roundtrip: true, decodedAudioSamples: 16_384, decodedVideoFrames: 4 };
  smoke.cudaDeviceTested = true;
  const sidecar = smoke.nsis.miniCudaSidecar.manifest;
  smoke.nativeCudaQualification = { format: "omni-windows-arm64-installed-cuda-probe", version: 1,
    hostArchitecture: "arm64", workerExecutableSha256: nativeWorker.workerExecutableSha256,
    device: "rtx-spark", physicalDeviceTested: true, driverVersion: "777.77", computeCapability: "12.1",
    binaryPeMachine: "arm64", binarySha256: sidecar.sha256, sourceSha256: sidecar.sourceSha256,
    operation: "mini-littlebit-ordered-f64", timingScope: "warmed-tile-with-host-transfers",
    cpuOutputSha256: "1".repeat(64), cudaOutputSha256: "1".repeat(64), fallbackObserved: false, samples: 5,
    cpuMedianMs: 4.5, cudaMedianMs: 3.0, installedApplicationTested: true };
  if (editSmoke) editSmoke(smoke);
  writeFileSync(smokePath, (smokeBom ? "\uFEFF" : "") + JSON.stringify(smoke));
  const lockRoot = join(repository, "engine", "locks");
  const upstreamLock = readFileSync(join(lockRoot, "windows-arm64-candidate-upstream.lock"), "utf8");
  const arrowWheelHash = "e".repeat(64);
  const runtimeLock = `${upstreamLock}\npyarrow==26.0.1 --hash=sha256:${arrowWheelHash}\n`;
  const lockPath = join(approvalRoot, "windows-arm64-candidate-resolved.lock");
  writeFileSync(lockPath, runtimeLock);
  const dependencyPath = join(approvalRoot, "dependency-qualification.json");
  writeFileSync(dependencyPath, JSON.stringify({
    scope: "native-windows-arm64-dependency-candidate", python: "3.11.9", releaseQualified: false,
    dependencyRoundtripsPassed: true, encodedWin32AudioFixturePassed: true,
    // Promotion verifies the recorded commit, not a builder with uncommitted path edits.
    builderSourceSha256: hash(execFileSync("git", ["show", `${sourceCommit}:scripts/build-windows-arm64-dependency-candidate.py`], { cwd: repository })),
    buildWheelLockSha256: hash(readFileSync(join(lockRoot, "windows-arm64-candidate-arrow-tools.lock"))),
    runtimeWheelLockSha256: hash(runtimeLock), runtimeWheelCount: 33,
    pyarrow: { version: "26.0.1", file: "repaired-wheel/pyarrow-26.0.1-cp311-cp311-win_arm64.whl", sha256: arrowWheelHash,
      apacheSourceSha512: "2ee7efc6ae5b1a2d2c4f2daa52110d16d2e64c02f27f341b462459341528bdcdc796c043c4834baa80dbcb4bac0219d1c705741485973e9207656124f83e74dd" }
  }));
  const approval = {
    format: "omni-windows-arm64-release-promotion", version: 1, appVersion: packageDocument.version, sourceCommit,
    packageSmokeSha256: hash(readFileSync(smokePath)), signerThumbprint: "a".repeat(40),
    dependencies: { runtimeWheelLockSha256: hash(runtimeLock), dependencyReceiptSha256: hash(readFileSync(dependencyPath)), redistributionReviewed: true,
      reviewReference: "inert-test-dependency-review", workerExecutableSha256: nativeWorker.workerExecutableSha256,
      pythonDllSha256: nativeWorker.pythonDllSha256, payloadInventorySha256: nativeWorker.payloadInventorySha256 },
    codecs: { hostArchitecture: "arm64", workerExecutableSha256: nativeWorker.workerExecutableSha256,
      runtimeId: codec.id, binarySha256: codec.binary.sha256, installedApplicationTested: true,
      win32EncodedAudioRoundtrip: true, h264Mp4Roundtrip: true },
    cuda: { hostArchitecture: "arm64", workerExecutableSha256: nativeWorker.workerExecutableSha256, device: "rtx-spark",
      physicalDeviceTested: true, driverVersion: "777.77", computeCapability: "12.1", binaryPeMachine: "arm64",
      binarySha256: smoke.zip.miniCudaSidecar.manifest.sha256, sourceSha256: cudaSource, operation: "mini-littlebit-ordered-f64",
      cpuOutputSha256: "1".repeat(64), cudaOutputSha256: "1".repeat(64), fallbackObserved: false,
      samples: 5, cpuMedianMs: 4.5, cudaMedianMs: 3.0 }
  };
  if (editPromotion) editPromotion(approval);
  const approvalPath = join(approvalRoot, "windows-arm64-release-promotion.json");
  writeFileSync(approvalPath, JSON.stringify(approval));
  const approvalSha = hash(readFileSync(approvalPath));
  return { directory, approvalPath, approvalSha, smokePath, lockPath, dependencyPath,
    options: ["--windows-arm64-native-promotion", approvalPath, "--windows-arm64-native-promotion-sha256", approvalSha] };
}

afterEach(() => {
  while (temporaryDirectories.length > 0) {
    rmSync(temporaryDirectories.pop() as string, { recursive: true, force: true });
  }
});

describe("stable release artifact gate", () => {
  it.each(["mac", "linux"])("requires the extracted %s portable archive receipt without claiming instance or neural acceptance", platform => {
    const directory = writeReleaseFixture();
    const path = join(directory, `${platform}-package-smoke-arm64.json`);
    const smoke = JSON.parse(readFileSync(path, "utf8"));
    delete smoke.portableRuntime;
    writeFileSync(path, JSON.stringify(smoke));
    expect(() => verify(directory)).toThrow(/commit-bound portable runtime evidence/u);
  });
  it("rejects health evidence from a stale worker even when artifact hashes match", () => {
    const directory = writeReleaseFixture();
    const path = join(directory, "linux-package-smoke-x64.json");
    const smoke = JSON.parse(readFileSync(path, "utf8"));
    smoke.workerSmoke.engineVersion = "0.0.0";
    writeFileSync(path, JSON.stringify(smoke));
    expect(() => verify(directory)).toThrow(/worker version 0\.0\.0 does not match release/);
  });

  it("records hash-bound mobile packages only for exact ZIP signatures", () => {
    const directory = mkdtempSync(join(tmpdir(), "omni-mobile-recorder-"));
    temporaryDirectories.push(directory);
    const version = packageDocument.version;
    const debugName = `Omni-AGI-Companion-${version}-Android-debug-signed.apk`;
    const releaseName = `Omni-AGI-Companion-${version}-Android-release-unsigned.apk`;
    const debugPath = join(directory, debugName);
    const releasePath = join(directory, releaseName);
    const outputPath = join(directory, "android-package-smoke.json");
    writeFileSync(
      debugPath,
      Buffer.from(zipSync(legalArchive("assets/legal/")))
    );
    writeFileSync(
      releasePath,
      Buffer.from(zipSync(legalArchive("assets/legal/")))
    );

    const recorded = spawnSync(
      process.execPath,
      [
        join(repository, "scripts/record-mobile-release.mjs"),
        "--platform",
        "android",
        "--output",
        outputPath,
        "--source-commit",
        sourceCommit,
        "--debug-artifact",
        debugPath,
        "--release-artifact",
        releasePath,
        "--emulator-tested",
        "1",
        "--same-brain-chat-tested",
        "1",
        "--attachment-stream-tested",
        "1",
        "--debug-signature-verified",
        "1",
        "--release-unsigned-verified",
        "1",
        "--zipalign-verified",
        "1"
      ],
      { cwd: repository, encoding: "utf8" }
    );
    expect(recorded.status, recorded.stderr).toBe(0);
    const evidence = JSON.parse(readFileSync(outputPath, "utf8")) as {
      sourceCommit: string;
      artifacts: {
        debug: {
          sha256: string;
          bytes: number;
          compliance: { legalFilesVerified: number; ffmpegPolicySha256: string };
        };
        release: {
          sha256: string;
          bytes: number;
          compliance: { legalFilesVerified: number; ffmpegPolicySha256: string };
        };
      };
    };
    expect(evidence.sourceCommit).toBe(sourceCommit);
    expect(evidence.artifacts.debug).toMatchObject({
      bytes: readFileSync(debugPath).byteLength,
      sha256: hash(readFileSync(debugPath))
    });
    expect(evidence.artifacts.release).toMatchObject({
      bytes: readFileSync(releasePath).byteLength,
      sha256: hash(readFileSync(releasePath))
    });
    expect(evidence.artifacts.debug.compliance).toMatchObject({
      legalFilesVerified: legalFileCount,
      ffmpegPolicySha256
    });
    expect(evidence.artifacts.release.compliance).toMatchObject({
      legalFilesVerified: legalFileCount,
      ffmpegPolicySha256
    });

    const mismatchedCommit = spawnSync(
      process.execPath,
      [
        join(repository, "scripts/record-mobile-release.mjs"),
        "--platform",
        "android",
        "--output",
        join(directory, "wrong-commit-smoke.json"),
        "--source-commit",
        "b".repeat(40),
        "--debug-artifact",
        debugPath,
        "--release-artifact",
        releasePath,
        "--emulator-tested",
        "1",
        "--same-brain-chat-tested",
        "1",
        "--attachment-stream-tested",
        "1",
        "--debug-signature-verified",
        "1",
        "--release-unsigned-verified",
        "1",
        "--zipalign-verified",
        "1"
      ],
      { cwd: repository, encoding: "utf8" }
    );
    expect(mismatchedCommit.status).not.toBe(0);
    expect(mismatchedCommit.stderr).toContain(
      "does not match verified commit"
    );

    const malformedName = `Omni-AGI-Companion-${version}-iOS-unsigned.ipa`;
    const malformedPath = join(directory, malformedName);
    writeFileSync(malformedPath, Buffer.from([0x50, 0x4b, 0x03, 0x58, 1, 2, 3, 4]));
    const rejected = spawnSync(
      process.execPath,
      [
        join(repository, "scripts/record-mobile-release.mjs"),
        "--platform",
        "ios",
        "--output",
        join(directory, "ios-package-smoke.json"),
        "--source-commit",
        sourceCommit,
        "--artifact",
        malformedPath,
        "--emulator-tested",
        "1",
        "--same-brain-chat-tested",
        "1",
        "--attachment-stream-tested",
        "1",
        "--unsigned-verified",
        "1"
      ],
      { cwd: repository, encoding: "utf8" }
    );
    expect(rejected.status).not.toBe(0);
    expect(rejected.stderr).toContain("is not a ZIP-based APK/IPA container");
  });

  it("accepts one complete hash-bound cross-platform artifact set", () => {
    const directory = writeReleaseFixture();
    expect(verify(directory)).toContain("Verified 25 release files");
    const manifest = JSON.parse(
      readFileSync(join(directory, "RELEASE-MANIFEST.json"), "utf8")
    ) as {
      sourceCommit: string;
      ffmpegPolicySha256: string;
      packagedCompliance: {
        artifactReports: number;
        minimumLegalFilesVerified: number;
        ffmpegExecutableBundled: boolean;
        ffmpegPolicySha256: string;
      };
      artifactCount: number;
      artifacts: Array<{ name: string }>;
      platformStatus: Record<string, unknown>;
    };
    expect(manifest.sourceCommit).toBe(sourceCommit);
    expect(manifest.ffmpegPolicySha256).toBe(ffmpegPolicySha256);
    expect(manifest.packagedCompliance).toEqual({
      schemaVersion: 1,
      artifactReports: 17,
      minimumLegalFilesVerified: legalFileCount,
      ffmpegExecutableBundled: false,
      ffmpegPolicySha256
    });
    expect(manifest.artifactCount).toBe(25);
    expect(manifest.platformStatus).toHaveProperty("windows.arm64.workerArchitecture", "x64");
    expect(manifest.platformStatus).toHaveProperty(
      "android.releaseSigning",
      "unsigned-signed-ready"
    );
    expect(manifest.platformStatus).toHaveProperty("iOS.signing", "unsigned-signed-ready");
    expect(manifest.artifacts.map((artifact) => artifact.name)).not.toEqual(
      expect.arrayContaining([expect.stringContaining(" ")])
    );
    const checksums = readFileSync(join(directory, "SHA256SUMS.txt"), "utf8")
      .trim()
      .split("\n");
    expect(checksums).toHaveLength(25);
    const checksumNames = checksums.map((line) => line.replace(/^[a-f0-9]{64}  /u, ""));
    expect(checksumNames).toEqual(manifest.artifacts.map((artifact) => artifact.name));
    expect(checksumNames.every((name) => !name.includes(" "))).toBe(true);
    for (const [index, name] of checksumNames.entries()) {
      expect(hash(readFileSync(join(directory, name)))).toBe(checksums[index]?.slice(0, 64));
    }
    expect(verify(directory)).toContain("Verified 25 release files");
    expect(
      existsSync(
        join(
          directory,
          publicName(
            `${packageDocument.build.productName}-${packageDocument.version}-Windows-x64.exe`
          )
        )
      )
    ).toBe(true);
    expect(
      existsSync(
        join(
          directory,
          `${packageDocument.build.productName}-${packageDocument.version}-Windows-x64.exe`
        )
      )
    ).toBe(false);
  });

  it("refuses matching iOS archive hashes when the advertised broadcast extension is absent", () => {
    const directory = writeReleaseFixture({ includeIosBroadcast: false });
    expect(() => verify(directory)).toThrow(/broadcast/i);
    expect(existsSync(join(directory, "RELEASE-MANIFEST.json"))).toBe(false);
  });

  it("refuses a mismatched iOS app group or an unearned signed-device claim", () => {
    const wrongGroup = writeReleaseFixture({ extensionGroup: "group.other.companion.screenbroadcast" });
    expect(() => verify(wrongGroup)).toThrow(/shared app group/i);
    const directory = writeReleaseFixture(), evidencePath = join(directory, "ios-package-smoke.json");
    const evidence = JSON.parse(readFileSync(evidencePath, "utf8"));
    evidence.artifact.broadcastExtension.signedDeviceTested = true;
    writeFileSync(evidencePath, JSON.stringify(evidence));
    expect(() => verify(directory)).toThrow(/without claiming a signed-device test/i);
  });

  it("selects the signed native ARM64 release set only with a pinned approval for its exact smoke and runtime", () => {
    const fixture = nativePromotionFixture();
    expect(() => verify(fixture.directory)).toThrow(/Windows arm64 .*unsupported worker architecture/);
    expect(verify(fixture.directory, ...fixture.options)).toContain("Verified 25 release files");
    const manifest = JSON.parse(readFileSync(join(fixture.directory, "RELEASE-MANIFEST.json"), "utf8"));
    expect(manifest.platformStatus.windows.arm64).toMatchObject({ workerArchitecture: "arm64", signing: "signed",
      nativePromotion: { receiptSha256: fixture.approvalSha, workerExecutableSha256: "b".repeat(64), cudaDeviceQualificationRecorded: true } });
    expect(manifest.platformStatus.windows.x64.workerArchitecture).toBe("x64");
  });

  it("refuses a reviewed native receipt attached to generic smoke without the installed native scope", () => {
    const fixture = nativePromotionFixture(smoke => { delete smoke.scope; });
    expect(() => verify(fixture.directory, ...fixture.options)).toThrow(/signed native ARM64 package smoke/i);
    expect(existsSync(join(fixture.directory, "RELEASE-MANIFEST.json"))).toBe(false);
  });

  it("requires independent approval custody, exact native smoke bytes, and the actual qualified package artifacts", () => {
    const fixture = nativePromotionFixture();
    expect(() => verify(fixture.directory, fixture.options[0]!, fixture.approvalPath)).toThrow(/independently pinned.*SHA-256/);
    expect(() => verify(fixture.directory, ...fixture.options.slice(0, 3), "0".repeat(64))).toThrow(/promotion receipt SHA-256/);
    const smoke = readFileSync(fixture.smokePath, "utf8");
    writeFileSync(fixture.smokePath, smoke + "\n");
    expect(() => verify(fixture.directory, ...fixture.options)).toThrow(/exact Windows ARM64 package smoke/);
    writeFileSync(fixture.smokePath, smoke);
    const zip = publicName(`${packageDocument.build.productName}-${packageDocument.version}-Windows-arm64.zip`);
    writeFileSync(join(fixture.directory, zip), "changed runtime ZIP bytes");
    expect(() => verify(fixture.directory, ...fixture.options)).toThrow(/Windows arm64 ZIP evidence hash does not match/);
    expect(existsSync(join(fixture.directory, "RELEASE-MANIFEST.json"))).toBe(false);
  });

  it("requires matching installed codec and CUDA probes in local signed qualification smoke", () => {
    const missing = nativePromotionFixture(smoke => { delete smoke.nativeCodecQualification; });
    expect(() => verify(missing.directory, ...missing.options)).toThrow(/installed codec probe/);
    const noCuda = nativePromotionFixture(smoke => { delete smoke.nativeCudaQualification; });
    expect(() => verify(noCuda.directory, ...noCuda.options)).toThrow(/installed CUDA probe/);
    const present = nativePromotionFixture(undefined, undefined, true);
    const staged = mkdtempSync(join(tmpdir(), "omni-staged-native-approval-"));
    temporaryDirectories.push(staged);
    const stagedRelease = join(staged, "release"), stagedReview = join(staged, "review");
    mkdirSync(stagedRelease);
    mkdirSync(stagedReview);
    const installer = packageDocument.build.productName + "-" + packageDocument.version + "-Windows-arm64.exe";
    const portable = packageDocument.build.productName + "-" + packageDocument.version + "-Windows-arm64.zip";
    for (const name of [installer, portable, "windows-package-smoke-arm64.json"]) {
      copyFileSync(join(present.directory, name), join(stagedRelease, name));
    }
    for (const path of [present.approvalPath, present.lockPath, present.dependencyPath]) {
      copyFileSync(path, join(stagedReview, basename(path)));
    }
    const checkIntake = () => spawnSync(process.execPath,
      ["tests/checks/verify-native-windows-arm64-release-intake.mjs", staged, sourceCommit, present.approvalSha],
      { cwd: repository, encoding: "utf8", timeout: 5000 });
    const approved = checkIntake();
    expect(approved.stderr).toBe("");
    expect(approved.status).toBe(0);
    const original = readFileSync(join(stagedRelease, portable));
    original.writeUInt8(original.readUInt8(0) ^ 0x01, 0);
    writeFileSync(join(stagedRelease, portable), original);
    expect(checkIntake().stderr).toMatch(/package artifact bytes changed/);
    expect(() => verify(present.directory, ...present.options)).not.toThrow();
  });

  it("derives an unapproved native ARM64 review draft from exact installed evidence and packages", () => {
    const fixture = nativePromotionFixture(undefined, undefined, true);
    const draft = () => spawnSync(process.execPath, ["tests/checks/verify-native-windows-arm64-release-intake.mjs", "--draft",
      fixture.directory, dirname(fixture.approvalPath), sourceCommit], { cwd: repository, encoding: "utf8", timeout: 5000 });
    const result = draft();
    expect(result.stderr).toBe("");
    expect(result.status).toBe(0);
    const review = JSON.parse(result.stdout);
    const installed = JSON.parse(readFileSync(fixture.smokePath, "utf8").replace(/^\uFEFF/u, ""));
    expect(review).toMatchObject({
      format: "omni-windows-arm64-release-promotion-draft", version: 1, sourceCommit, appVersion: packageDocument.version,
      packageSmokeSha256: hash(readFileSync(fixture.smokePath)), signerThumbprint: "A".repeat(40),
      dependencies: { redistributionReviewed: false, reviewReference: null,
        dependencyReceiptSha256: hash(readFileSync(fixture.dependencyPath)),
        runtimeWheelLockSha256: hash(readFileSync(fixture.lockPath)) },
      codecs: { runtimeId: installed.nativeCodecQualification.runtimeId, binarySha256: installed.nativeCodecQualification.binarySha256 },
      cuda: { cpuMedianMs: 4.5, cudaMedianMs: 3, binarySha256: installed.nativeCudaQualification.binarySha256 },
    });
    const draftPath = join(dirname(fixture.approvalPath), "unapproved-draft.json");
    writeFileSync(draftPath, result.stdout);
    expect(() => verify(fixture.directory, "--windows-arm64-native-promotion", draftPath,
      "--windows-arm64-native-promotion-sha256", hash(result.stdout))).toThrow(/stable native ARM64 promotion/);
    const portable = join(fixture.directory, installed.zip.name);
    const wrongBytes = readFileSync(portable);
    wrongBytes.writeUInt8(wrongBytes.readUInt8(0) ^ 0xf0, 0);
    writeFileSync(portable, wrongBytes);
    const rejected = draft();
    expect(rejected.status).not.toBe(0);
    expect(rejected.stdout).toBe("");
    expect(rejected.stderr).toMatch(/package artifact bytes changed/);
  });

  it("binds both Windows smoke artifact sizes for native intake", () => {
    const producer = readFileSync(join(repository, "tests", "checks", "smoke-windows-package.ps1"), "utf8")
      .split("$PackageEvidence = @{")[1] ?? "";
    const fixture = nativePromotionFixture();
    const smoke = JSON.parse(readFileSync(fixture.smokePath, "utf8"));
    for (const [layout, file] of [["zip", "Zip"], ["nsis", "Installer"]] as const) {
      const emitted = new RegExp(`^    ${layout} = @\\{[\\s\\S]*?^    \\}`, "mu").exec(producer)?.[0] ?? "";
      expect(emitted, `${layout} smoke records the byte length of its artifact`).toMatch(
        new RegExp(`^\\s+bytes = \\(Get-Item -LiteralPath \\$${file}\\.FullName\\)\\.Length\\r?$`, "mu")
      );
      const record = { ...smoke[layout] };
      delete record.bytes;
      writeFileSync(fixture.smokePath, JSON.stringify({ ...smoke, [layout]: record }));
      const draft = spawnSync(process.execPath,
        ["tests/checks/verify-native-windows-arm64-release-intake.mjs", "--draft", fixture.directory, dirname(fixture.approvalPath), sourceCommit],
        { cwd: repository, encoding: "utf8", timeout: 5000 });
      expect(draft.status).not.toBe(0);
      expect(draft.stderr).toMatch(/package artifact name or file identity differs from its signed smoke/);
    }
  });

  it("requires the actual dependency receipt and refuses another wheel closure even when its digest was supplied", () => {
    const fixture = nativePromotionFixture();
    const approval = JSON.parse(readFileSync(fixture.approvalPath, "utf8"));
    const dependency = JSON.parse(readFileSync(fixture.dependencyPath, "utf8"));
    const foreignLock = readFileSync(fixture.lockPath, "utf8").replace(/torch==[^ ]+/u, "torch==2.11.0");
    writeFileSync(fixture.lockPath, foreignLock);
    expect(() => verify(fixture.directory, ...fixture.options)).toThrow(/resolved native dependency lock SHA-256/);
    dependency.runtimeWheelLockSha256 = hash(foreignLock);
    writeFileSync(fixture.dependencyPath, JSON.stringify(dependency));
    approval.dependencies.runtimeWheelLockSha256 = hash(foreignLock);
    approval.dependencies.dependencyReceiptSha256 = hash(readFileSync(fixture.dependencyPath));
    writeFileSync(fixture.approvalPath, JSON.stringify(approval));
    expect(() => verify(fixture.directory, ...fixture.options.slice(0, 3), hash(readFileSync(fixture.approvalPath))))
      .toThrow(/exact checked-in native dependency closure/);
  });

  it.each([
    ["not the same signed installation", (smoke: any) => { smoke.nsis.installerSignature = { ...smoke.nsis.installerSignature, signerThumbprint: "F".repeat(40) }; }, undefined, /same valid Authenticode signer/],
    ["different frozen worker", (smoke: any) => { smoke.nsis.nativeWorker = { ...smoke.nsis.nativeWorker, pythonDllSha256: "0".repeat(64) }; }, undefined, /same sealed native runtime/],
    ["unreviewed dependency closure", undefined, (approval: any) => { approval.dependencies.redistributionReviewed = false; }, /reviewed hash-locked native dependencies/],
    ["candidate-only receipt", undefined, (approval: any) => { approval.format = "native-windows-arm64-desktop-candidate"; }, /stable native ARM64 promotion/],
    ["different media runtime", undefined, (approval: any) => { approval.codecs.binarySha256 = "0".repeat(64); }, /pinned ARM64 codec/],
    ["emulated CUDA binary", (smoke: any) => { smoke.nsis.miniCudaSidecar.manifest.architecture = "amd64"; }, undefined, /Mini CUDA sidecar evidence/],
    ["GPU result changed", undefined, (approval: any) => { approval.cuda.cudaOutputSha256 = "0".repeat(64); }, /physical RTX Spark exactness and timing/],
    ["GPU slower than CPU", undefined, (approval: any) => { approval.cuda.cudaMedianMs = 12; }, /physical RTX Spark exactness and timing/]
  ] as const)("does not promote ARM64 with %s", (_name, editSmoke, editApproval, error) => {
    const fixture = nativePromotionFixture(editSmoke, editApproval);
    expect(() => verify(fixture.directory, ...fixture.options)).toThrow(error);
    expect(existsSync(join(fixture.directory, "RELEASE-MANIFEST.json"))).toBe(false);
  });

  it("rejects release evidence with a missing or foreign portable runtime commit", () => {
    for (const kind of ["zip", "nsis"] as const) {
      const directory = writeReleaseFixture();
      const path = join(directory, "windows-package-smoke-arm64.json");
      const smoke = JSON.parse(readFileSync(path, "utf8"));
      smoke[kind].portableRuntime.sourceCommit = kind === "zip" ? null : "b".repeat(40);
      writeFileSync(path, JSON.stringify(smoke));
      expect(() => verify(directory)).toThrow(/commit-bound portable runtime evidence/u);
    }
  });

  it("rejects a packaged/public filename collision before writing metadata", () => {
    const directory = writeReleaseFixture();
    const packaged = `${packageDocument.build.productName}-${packageDocument.version}-Windows-x64.exe`;
    copyFileSync(join(directory, packaged), join(directory, publicName(packaged)));
    expect(() => verify(directory)).toThrow(/both packaged and public names/);
  });

  it("rejects an extra file that the publisher would otherwise upload", () => {
    const directory = writeReleaseFixture();
    writeFileSync(join(directory, "unverified.bin"), "not reviewed");
    expect(() => verify(directory)).toThrow(/unverified files: unverified\.bin/);
  });

  it("rejects a package changed after its smoke record was produced", () => {
    const directory = writeReleaseFixture();
    const target = join(
      directory,
      `${packageDocument.build.productName}-${packageDocument.version}-Linux-arm64.AppImage`
    );
    writeFileSync(target, "tampered");
    expect(() => verify(directory)).toThrow(/hash does not match/);
  });

  // The fixture is sparse on POSIX; don't allocate a real 2 GiB file on NTFS.
  it.skipIf(process.platform === "win32")("rejects a 2 GiB asset before reading it or trusting its smoke receipt", () => {
    const directory = writeReleaseFixture();
    const target = `${packageDocument.build.productName}-${packageDocument.version}-Windows-x64.zip`;
    truncateSync(join(directory, target), 2 ** 31);
    expect(() => verify(directory)).toThrow(/Windows-x64\.zip .*under 2 GiB/);
    expect(existsSync(join(directory, "SHA256SUMS.txt"))).toBe(false);
  });

  it("rejects x64 package formats that omit the staged Mini CUDA sidecar evidence", () => {
    const windowsDirectory = writeReleaseFixture();
    const windowsEvidence = join(windowsDirectory, "windows-package-smoke-x64.json");
    const windows = JSON.parse(readFileSync(windowsEvidence, "utf8"));
    delete windows.nsis.miniCudaSidecar;
    writeFileSync(windowsEvidence, JSON.stringify(windows));
    expect(() => verify(windowsDirectory)).toThrow(/Windows x64 .*Mini CUDA sidecar evidence/);

    const linuxDirectory = writeReleaseFixture();
    const linuxEvidence = join(linuxDirectory, "linux-package-smoke-x64.json");
    const linux = JSON.parse(readFileSync(linuxEvidence, "utf8"));
    const archive = Object.keys(linux.artifactMiniCudaSidecar).find(name => name.endsWith(".tar.gz"))!;
    linux.artifactMiniCudaSidecar[archive].manifest.sha256 = "c".repeat(64);
    writeFileSync(linuxEvidence, JSON.stringify(linux));
    expect(() => verify(linuxDirectory)).toThrow(/Linux x64 .*Mini CUDA sidecar evidence/);
  });

  it("requires a Mini CUDA sidecar in every Linux ARM64 distribution format", () => {
    const directory = writeReleaseFixture();
    const path = join(directory, "linux-package-smoke-arm64.json");
    const linux = JSON.parse(readFileSync(path, "utf8"));
    const archive = linux.artifacts.find(({ name }: { name: string }) => name.endsWith(".tar.gz"));
    delete linux.artifactMiniCudaSidecar[archive.name];
    writeFileSync(path, JSON.stringify(linux));
    expect(() => verify(directory)).toThrow(/Linux arm64 .*Mini CUDA sidecar evidence/);
  });

  it("requires Mini CUDA sidecar evidence for the Windows ARM64 shell's x64 worker", () => {
    const directory = writeReleaseFixture();
    const path = join(directory, "windows-package-smoke-arm64.json");
    const windows = JSON.parse(readFileSync(path, "utf8"));
    delete windows.nsis.miniCudaSidecar;
    writeFileSync(path, JSON.stringify(windows));
    expect(() => verify(directory)).toThrow(/Windows arm64 .*Mini CUDA sidecar evidence/);
  });

  it.each([
    ["platform-native ARM64", { architecture: "arm64" }],
    ["ordinary x64 CUDA 12.8", { compiler: "Cuda compilation tools, release 12.8, V12.8.93", sm: null }],
  ])("rejects a %s sidecar substituted for the Windows ARM64 worker's Spark build", (_label, foreignManifest) => {
    const directory = writeReleaseFixture();
    const path = join(directory, "windows-package-smoke-arm64.json");
    const windows = JSON.parse(readFileSync(path, "utf8"));
    for (const report of [windows.zip.miniCudaSidecar, windows.nsis.miniCudaSidecar]) {
      Object.assign(report.manifest, foreignManifest);
    }
    writeFileSync(path, JSON.stringify(windows));
    expect(() => verify(directory)).toThrow(/Windows arm64 .*Mini CUDA sidecar evidence/);
  });

  it("rejects Linux x64 Mini CUDA receipts substituted into Linux ARM64 packages", () => {
    const directory = writeReleaseFixture();
    const path = join(directory, "linux-package-smoke-arm64.json");
    const linux = JSON.parse(readFileSync(path, "utf8"));
    for (const name of Object.keys(linux.artifactMiniCudaSidecar)) {
      linux.artifactMiniCudaSidecar[name] = miniCudaSidecar("linux", "x64");
    }
    writeFileSync(path, JSON.stringify(linux));
    expect(() => verify(directory)).toThrow(/Linux arm64 .*Mini CUDA sidecar evidence/);
  });

  it("rejects mobile artifacts without verified emulator and signing evidence", () => {
    const directory = writeReleaseFixture();
    const evidencePath = join(directory, "android-package-smoke.json");
    const evidence = JSON.parse(readFileSync(evidencePath, "utf8")) as {
      sameBrainGateway: { emulatorTested: boolean };
      artifacts: { release: { signing: { verified: boolean } } };
    };
    evidence.sameBrainGateway.emulatorTested = false;
    evidence.artifacts.release.signing.verified = false;
    writeFileSync(evidencePath, JSON.stringify(evidence));
    expect(() => verify(directory)).toThrow(/same-brain emulator/);
  });

  it("rejects incomplete legal evidence or a bundled FFmpeg executable", () => {
    const incompleteDirectory = writeReleaseFixture();
    const incompletePath = join(
      incompleteDirectory,
      "windows-package-smoke-x64.json"
    );
    const incomplete = JSON.parse(readFileSync(incompletePath, "utf8")) as {
      zip: { compliance: { legalFilesVerified: number } };
    };
    incomplete.zip.compliance.legalFilesVerified = 9;
    writeFileSync(incompletePath, JSON.stringify(incomplete));
    expect(() => verify(incompleteDirectory)).toThrow(
      /lacks valid packaged legal and FFmpeg compliance evidence/
    );

    const bundledDirectory = writeReleaseFixture();
    const bundledPath = join(bundledDirectory, "ios-package-smoke.json");
    const bundled = JSON.parse(readFileSync(bundledPath, "utf8")) as {
      artifact: { compliance: { ffmpegExecutableBundled: boolean } };
    };
    bundled.artifact.compliance.ffmpegExecutableBundled = true;
    writeFileSync(bundledPath, JSON.stringify(bundled));
    expect(() => verify(bundledDirectory)).toThrow(
      /lacks valid packaged legal and FFmpeg compliance evidence/
    );
  });

  it("rejects artifacts verified against different FFmpeg policies", () => {
    const directory = writeReleaseFixture();
    const evidencePath = join(directory, "linux-package-smoke-arm64.json");
    const evidence = JSON.parse(readFileSync(evidencePath, "utf8")) as {
      artifactCompliance: Record<string, { ffmpegPolicySha256: string }>;
    };
    const first = Object.values(evidence.artifactCompliance)[0];
    if (!first) throw new Error("Missing fixture compliance record.");
    first.ffmpegPolicySha256 = "b".repeat(64);
    writeFileSync(evidencePath, JSON.stringify(evidence));
    expect(() => verify(directory)).toThrow(/one identical nonempty FFmpeg policy hash/);
  });

  it("rejects a smoke record produced from any commit except the verified release commit", () => {
    const directory = writeReleaseFixture();
    const evidencePath = join(directory, "mac-package-smoke-arm64.json");
    const evidence = JSON.parse(readFileSync(evidencePath, "utf8")) as {
      sourceCommit: string;
    };
    evidence.sourceCommit = "b".repeat(40);
    writeFileSync(evidencePath, JSON.stringify(evidence));
    expect(() => verify(directory)).toThrow(/not bound to verified source commit/);
  });

  it("binds every stable release checkout and evidence command to the verified commit", () => {
    const workflow = readFileSync(
      join(repository, ".github/workflows/release.yml"),
      "utf8"
    );
    expect(workflow).toContain("commit: ${{ steps.release.outputs.commit }}");
    expect(workflow).toContain('echo "commit=$VERIFIED_COMMIT" >> "$GITHUB_OUTPUT"');
    const jobs = [...workflow.split("\njobs:\n")[1]!.matchAll(
      /^  ([a-z][\w-]*):\n([\s\S]*?)(?=^  [a-z][\w-]*:\n|(?![\s\S]))/gmu
    )].filter(([, name]) => name !== "verify");
    expect(jobs.length).toBeGreaterThan(0);
    for (const [, name, body] of jobs) {
      const checkouts = [...body!.matchAll(/- uses: actions\/checkout@[^\n]+\n([\s\S]*?)(?=\n      - |(?![\s\S]))/gu)];
      expect(checkouts.length, `${name} needs its verified release source`).toBeGreaterThan(0);
      for (const [, checkout] of checkouts) {
        expect(checkout, `${name} checkout must use the verified commit`).toContain("ref: ${{ needs.verify.outputs.commit }}");
      }
    }
    expect(workflow).not.toContain("ref: ${{ needs.verify.outputs.tag }}");
    expect(workflow.match(/(?:SourceCommit|source-commit)/gu)?.length ?? 0).toBeGreaterThanOrEqual(5);
    expect(workflow).toContain("OMNI_RELEASE_COMMIT: ${{ needs.verify.outputs.commit }}");
    expect(workflow).toContain("RELEASE_COMMIT: ${{ needs.verify.outputs.commit }}");
    expect(workflow).toContain(
      'test "$(git rev-parse --verify "$RELEASE_TAG^{commit}")" = "$RELEASE_COMMIT"'
    );
  });
});
