import { execFileSync } from "node:child_process";
import { access, readFile } from "node:fs/promises";
import { verifyReleaseTagBinding } from "../../scripts/release-tag-state.mjs";
import { packageReleaseTag, stableReleaseVersion } from "../../scripts/release-version-policy.mjs";
import { stableWindowsReleaseMode } from "../../scripts/windows-arm64-release-mode.mjs";
import { portableProductFromPackage } from "../../src/main/portableRuntimeNative.mjs";

function option(name) {
  const inline = process.argv.find((entry) => entry.startsWith(`${name}=`));
  if (inline) return inline.slice(name.length + 1);
  const index = process.argv.indexOf(name);
  return index >= 0 ? process.argv[index + 1] : undefined;
}

function requireValue(condition, message) {
  if (!condition) throw new Error(message);
}

const packageDocument = JSON.parse(await readFile("package.json", "utf8"));
const productIdentity = portableProductFromPackage(packageDocument);
const packageLock = JSON.parse(await readFile("package-lock.json", "utf8"));
const expectedTag = packageReleaseTag(packageDocument);
const { androidVersionCode } = stableReleaseVersion(packageDocument.version);
const requestedTag = option("--tag") ?? process.env.OMNI_RELEASE_TAG;

requireValue(
  packageLock.version === packageDocument.version &&
    packageLock.packages?.[""]?.version === packageDocument.version,
  "package-lock.json root versions must match package.json."
);
if (requestedTag) {
  requireValue(
    requestedTag === expectedTag,
    `Release tag ${requestedTag} must exactly match package version ${expectedTag}.`
  );
  verifyReleaseTagBinding(requestedTag);
}
requireValue(packageDocument.build?.asar === true, "Release packages must enable ASAR.");
requireValue(
  packageDocument.name === productIdentity.packageName && packageDocument.build?.appId === productIdentity.appId &&
    packageDocument.build?.productName === productIdentity.productName &&
    packageDocument.build?.linux?.executableName === productIdentity.linuxExe &&
    packageDocument.build?.nsis?.shortcutName === productIdentity.productName,
  "Release package, appId, productName, Linux executable and Windows shortcut must match the recognized product identity."
);
requireValue(
  packageDocument.build?.mac?.hardenedRuntime === true &&
    packageDocument.build?.mac?.notarize === false &&
    packageDocument.build?.mac?.entitlements === "build/entitlements.mac.plist" &&
    packageDocument.build?.mac?.entitlementsInherit === "build/entitlements.mac.plist",
  "macOS must be hardened and use the checked-in entitlements; wrappers opt into notarization."
);
requireValue(
  packageDocument.build?.dmg?.sign === false,
  "The DMG container must remain unsigned; the app bundle is the signed/notarized payload."
);

for (const [platform, expectedTargets] of Object.entries({
  win: ["nsis", "zip"],
  mac: ["dmg", "zip"],
  linux: ["AppImage", "deb", "tar.gz"]
})) {
  const targets = packageDocument.build?.[platform]?.target;
  requireValue(
    Array.isArray(targets) && expectedTargets.every((target) => targets.includes(target)),
    `${platform} packaging must include ${expectedTargets.join(", ")}.`
  );
  const platformLabel = { win: "Windows", mac: "macOS", linux: "Linux" }[platform];
  requireValue(packageDocument.build?.[platform]?.artifactName ===
    `\${productName}-\${version}-${platformLabel}-\${arch}.\${ext}`,
    `${platform} artifact names must derive from the recognized product, version and native architecture.`);
}
for (const script of [
  "package:win",
  "package:win:arm64",
  "package:mac:x64",
  "package:mac:arm64",
  "package:linux:x64",
  "package:linux:arm64",
  "package:android:debug",
  "test:android",
  "package:ios:unsigned",
  "package:ios:signed",
  "test:ios"
]) {
  requireValue(typeof packageDocument.scripts?.[script] === "string", `Missing ${script}.`);
}
requireValue(
  packageDocument.build?.extraResources?.some(
    (resource) =>
      resource.from === "engine-dist/omni-engine" &&
      resource.to === "engine-runtime"
  ),
  "Every package must include the self-contained engine runtime."
);
for (const resource of packageDocument.build?.extraResources ?? []) {
  requireValue(typeof resource.from === "string", "extraResources entries need a source path.");
  if (resource.from === "engine-dist/omni-engine") continue;
  try {
    await access(resource.from);
  } catch {
    throw new Error(`Release resource ${resource.from} does not exist.`);
  }
}

const androidBuild = await readFile("mobile/android/app/build.gradle.kts", "utf8");
requireValue(
  androidBuild.includes(`versionCode = ${androidVersionCode}`) &&
    androidBuild.includes(`versionName = "${packageDocument.version}"`),
  `Android versionCode/versionName must match ${packageDocument.version}.`
);

const iosProject = await readFile(
  "mobile/ios/OmniCompanion.xcodeproj/project.pbxproj",
  "utf8"
);
const iosConfigurations = [...iosProject.matchAll(/^\s*[A-F0-9]{24} \/\* (Debug|Release) \*\/ = \{isa = XCBuildConfiguration; buildSettings = \{([^\n]*)\}; name = \1; \};$/gmu)];
for (const [target, bundle] of [["OmniCompanion", "$(OMNI_IOS_BUNDLE_ID)"], ["OmniScreenBroadcast", "$(OMNI_IOS_BUNDLE_ID).screenbroadcast"]]) {
  const configurations = iosConfigurations.filter(match => match[2].includes(`PRODUCT_BUNDLE_IDENTIFIER = "${bundle}";`));
  requireValue(configurations.length === 2 && new Set(configurations.map(match => match[1])).size === 2,
    `The ${target} iOS target must have one verified Debug and Release configuration.`);
  for (const [_, name, settings] of configurations) {
    requireValue(settings.match(/\bMARKETING_VERSION = ([^;]+);/u)?.[1] === packageDocument.version,
      `${target} ${name} must use MARKETING_VERSION ${packageDocument.version}.`);
    requireValue(settings.match(/\bCURRENT_PROJECT_VERSION = ([^;]+);/u)?.[1] === String(androidVersionCode),
      `${target} ${name} must use build number ${androidVersionCode} for ${packageDocument.version}.`);
  }
  const iosInfo = await readFile(`mobile/ios/${target}/Info.plist`, "utf8");
  requireValue(iosInfo.includes("<string>$(MARKETING_VERSION)</string>") &&
    iosInfo.includes("<string>$(CURRENT_PROJECT_VERSION)</string>"),
    `The ${target} bundle must source both versions from its verified project settings.`);
}

const enginePackage = await readFile("engine/omni_core/__init__.py", "utf8");
requireValue(
  enginePackage.includes(`__version__ = "${packageDocument.version}"`),
  `The packaged engine version must match ${packageDocument.version}.`
);
const mcpClient = await readFile("src/main/mcpClient.ts", "utf8");
// Mangum intentionally shares Omni's compatible MCP/CLI wire identity. These
// protocol-facing names are not desktop executable or GitHub asset names.
requireValue(
  mcpClient.includes(
    `clientInfo: { name: "Omni AGI Studio", version: "${packageDocument.version}" }`
  ),
  `The MCP client version must match ${packageDocument.version}.`
);
const mcpApps = await readFile("src/main/mcpApps.ts", "utf8");
requireValue(
  mcpApps.includes(
    `hostInfo: { name: "Omni AGI Studio", version: "${packageDocument.version}" }`
  ),
  `The MCP App host version must match ${packageDocument.version}.`
);
const cliModelClient = await readFile("src/main/cliModelClient.ts", "utf8");
requireValue(
  cliModelClient.includes(
    `clientInfo: { name: "omni_agi_studio", title: "Omni AGI Studio", version: "${packageDocument.version}" }`
  ),
  `The private CLI client version must match ${packageDocument.version}.`
);
const engineRequirements = await readFile("engine/requirements.txt", "utf8");
for (const constraint of [
  'torch==2.2.2; platform_system == "Darwin" and platform_machine == "x86_64"',
  'torch==2.10.0; platform_system == "Darwin" and platform_machine == "arm64"',
  'torch==2.10.0; platform_system != "Darwin"',
  'numpy==1.26.4; platform_system == "Darwin" and platform_machine == "x86_64"',
  'numpy==2.2.6; platform_system != "Darwin" or platform_machine != "x86_64"',
  'pyarrow==17.0.0; platform_system == "Darwin" and platform_machine == "x86_64"',
  'pyarrow==22.0.0; platform_system != "Darwin" or platform_machine != "x86_64"'
]) {
  requireValue(
    engineRequirements.includes(constraint),
    `Engine requirements are missing the native runtime constraint ${constraint}.`
  );
}
const lockPython =
  process.env.OMNI_BUILD_PYTHON ?? (process.platform === "win32" ? "python" : "python3");
try {
  execFileSync(lockPython, ["scripts/install-engine-lock.py", "--verify-locks"], {
    cwd: process.cwd(),
    stdio: "pipe"
  });
} catch (error) {
  const detail = error instanceof Error ? error.message : String(error);
  throw new Error(`Engine release dependency locks failed verification: ${detail}`);
}

const packagedComplianceVerifier = await readFile(
  "tests/checks/verify-packaged-compliance.mjs",
  "utf8"
);
const releaseArtifactVerifier = await readFile(
  "tests/checks/verify-release-artifacts.mjs",
  "utf8"
);
const posixPackageSmoke = await readFile(
  "tests/checks/smoke-posix-package.mjs",
  "utf8"
);
const windowsPackageSmoke = await readFile(
  "tests/checks/smoke-windows-package.ps1",
  "utf8"
);
const mobileReleaseRecorder = await readFile(
  "scripts/record-mobile-release.mjs",
  "utf8"
);
for (const fragment of [
  "export async function verifyDesktopCompliance",
  "export async function verifyMobileCompliance",
  'kind: "desktop-artifact-compliance"',
  'kind: "mobile-artifact-compliance"',
  "ffmpegExecutableBundled: false",
  "ffmpegPolicySha256"
]) {
  requireValue(
    packagedComplianceVerifier.includes(fragment),
    `Packaged compliance verifier is missing ${fragment}.`
  );
}
requireValue(
  posixPackageSmoke.includes("verifyDesktopCompliance") &&
    windowsPackageSmoke.includes("verify-packaged-compliance.mjs") &&
    mobileReleaseRecorder.includes("verifyMobileCompliance") &&
    releaseArtifactVerifier.includes("complianceReports.length === 17") &&
    releaseArtifactVerifier.includes("legalFilesVerified >= 10") &&
    releaseArtifactVerifier.includes("ffmpegExecutableBundled === false") &&
    releaseArtifactVerifier.includes("ffmpegPolicySha256"),
  "Every final desktop/mobile artifact must carry verified legal and FFmpeg compliance evidence."
);

const workflowPaths = [
  ".github/workflows/windows.yml",
  ".github/workflows/macos.yml",
  ".github/workflows/linux.yml",
  ".github/workflows/android.yml",
  ".github/workflows/ios.yml",
  ".github/workflows/release.yml"
];
const workflows = new Map();
for (const path of workflowPaths) {
  workflows.set(path, await readFile(path, "utf8"));
}

function workflowJob(path, jobName) {
  const source = workflows.get(path);
  const lines = source.split(/\r?\n/u);
  const start = lines.findIndex((line) => line === `  ${jobName}:`);
  requireValue(start >= 0, `${path} is missing the ${jobName} job.`);
  let end = start + 1;
  while (end < lines.length && !/^  [a-zA-Z0-9_-]+:\s*$/u.test(lines[end])) end += 1;
  return lines.slice(start, end).join("\n");
}

function workflowStep(path, jobName, stepName) {
  const job = workflowJob(path, jobName);
  const lines = job.split(/\r?\n/u);
  const marker = `      - name: ${stepName}`;
  const start = lines.findIndex((line) => line === marker);
  requireValue(start >= 0, `${path} ${jobName} is missing the ${stepName} step.`);
  let end = start + 1;
  while (end < lines.length && !lines[end].startsWith("      - ")) end += 1;
  return lines.slice(start, end).join("\n");
}

function architectureEntry(path, jobName, architecture) {
  const job = workflowJob(path, jobName);
  const lines = job.split(/\r?\n/u);
  const marker = `          - arch: ${architecture}`;
  const start = lines.findIndex((line) => line === marker);
  requireValue(start >= 0, `${path} ${jobName} is missing its ${architecture} matrix entry.`);
  let end = start + 1;
  while (
    end < lines.length &&
    lines[end] !== "    steps:" &&
    !lines[end].startsWith("          - arch: ")
  ) {
    end += 1;
  }
  return lines.slice(start, end).join("\n");
}

function requireArchitecture(path, jobName, architecture, fields) {
  const entry = architectureEntry(path, jobName, architecture);
  for (const [field, value] of Object.entries(fields)) {
    requireValue(
      entry.includes(`            ${field}: ${value}`),
      `${path} ${jobName} ${architecture} must set ${field}: ${value}.`
    );
  }
}

for (const [path, source] of workflows) {
  const nodeSetups = (source.match(/uses:\s+actions\/setup-node@/g) ?? []).length;
  requireValue(
    nodeSetups > 0 && (source.match(/^\s*node-version:\s+24\.18\.0\s*$/gm) ?? []).length === nodeSetups,
    `${path} must test and package with Node24.18.0, matching the shipped SQLite runtime.`
  );
  const remoteActions = [
    ...source.matchAll(/uses:\s+[a-zA-Z0-9_.-]+\/[a-zA-Z0-9_.-]+@([^\s#]+)/g)
  ];
  requireValue(remoteActions.length > 0, `${path} does not use the expected remote actions.`);
  for (const match of remoteActions) {
    requireValue(
      /^[a-f0-9]{40}$/.test(match[1]),
      `${path} must pin ${match[0]} to a full commit SHA.`
    );
  }
  const uploadCount = (source.match(/uses:\s+actions\/upload-artifact@/g) ?? []).length;
  const noRecompressionCount = (source.match(/compression-level:\s+0/g) ?? []).length;
  requireValue(
    uploadCount === noRecompressionCount,
    `${path} must disable redundant compression for every pre-compressed package upload.`
  );
}
for (const [path, runner] of [
  [".github/workflows/windows.yml", "windows-2022"],
  [".github/workflows/windows.yml", "windows-11-arm"],
  [".github/workflows/macos.yml", "macos-15-intel"],
  [".github/workflows/macos.yml", "macos-15"],
  [".github/workflows/linux.yml", "ubuntu-24.04"],
  [".github/workflows/linux.yml", "ubuntu-24.04-arm"]
]) {
  requireValue(workflows.get(path).includes(`runner: ${runner}`), `${path} is missing ${runner}.`);
}
for (const [path, runner] of [
  [".github/workflows/android.yml", "ubuntu-24.04"],
  [".github/workflows/ios.yml", "macos-15"]
]) {
  requireValue(
    workflows.get(path).includes(`runs-on: ${runner}`),
    `${path} is missing ${runner}.`
  );
}

for (const [path, jobName] of [
  [".github/workflows/android.yml", "apk-and-emulator"],
  [".github/workflows/release.yml", "android"]
]) {
  const job = workflowJob(path, jobName);
  for (const requiredFragment of [
    "actions/setup-node@",
    "node-version: 24.18.0",
    "actions/setup-java@",
    'java-version: "17"',
    "verify-signature: true",
    "mobile/android/gradle.properties",
    "android-actions/setup-android@",
    'cmdline-tools-version: "14742923"',
    'packages: ""',
    '"platforms;android-35"',
    '"build-tools;35.0.0"',
    '"system-images;android-35;google_apis;x86_64"',
    ":app:testDebugUnitTest",
    ":app:assembleDebug",
    ":app:assembleRelease",
    ":app:connectedDebugAndroidTest",
    "record-mobile-release.mjs"
  ]) {
    requireValue(
      job.includes(requiredFragment),
      `${path} ${jobName} is missing reproducible Android gate ${requiredFragment}.`
    );
  }
}

for (const [path, jobName] of [
  [".github/workflows/ios.yml", "ipa-and-simulator"],
  [".github/workflows/release.yml", "ios"]
]) {
  const job = workflowJob(path, jobName);
  for (const requiredFragment of [
    "DEVELOPER_DIR: /Applications/Xcode_16.4.app/Contents/Developer",
    `test "$(xcodebuild -version | sed -n '1p')" = "Xcode 16.4"`,
    "com.apple.CoreSimulator.SimRuntime.iOS-18-5",
    "xcrun simctl bootstatus",
    "npm run test:ios",
    "npm run package:ios:unsigned",
    "codesign --verify --deep --strict",
    "record-mobile-release.mjs"
  ]) {
    requireValue(
      job.includes(requiredFragment),
      `${path} ${jobName} is missing reproducible iOS gate ${requiredFragment}.`
    );
  }
}

for (const [path, jobName] of [
  [".github/workflows/windows.yml", "test-and-package"],
  [".github/workflows/release.yml", "windows"]
]) {
  const architectures = {
    x64: { runner: "windows-2022", node_arch: "x64", python_arch: "x64", worker_arch: "x64" },
    arm64: { runner: "windows-11-arm", node_arch: "arm64", python_arch: "arm64", worker_arch: "arm64" }
  };
  if (jobName === "windows") {
    const entries = stableWindowsReleaseMode("push", "", "").windowsMatrix.include;
    requireValue(entries.length === 2 && Object.entries(architectures).every(([arch, expected]) =>
      entries.some(entry => entry.arch === arch && Object.entries(expected).every(([key, value]) => entry[key] === value))
    ) && workflowJob(path, jobName).includes("matrix: ${{ fromJSON(needs.verify.outputs.windows_matrix) }}"),
    "Stable tag releases must build both Windows packages with their native worker ABI.");
  } else {
    for (const [arch, expected] of Object.entries(architectures)) requireArchitecture(path, jobName, arch, expected);
  }
  requireValue(
    workflowJob(path, jobName).includes('-ExpectedWorkerArch "${{ matrix.worker_arch }}"'),
    `${path} ${jobName} must smoke the declared Windows worker architecture.`
  );
}

for (const [path, jobName, entries] of [
  [
    ".github/workflows/macos.yml",
    "test-and-package",
    [
      ["x64", { runner: "macos-15-intel", node_arch: "x64", python_arch: "x64" }],
      ["arm64", { runner: "macos-15", node_arch: "arm64", python_arch: "arm64" }]
    ]
  ],
  [
    ".github/workflows/release.yml",
    "macos",
    [
      ["x64", { runner: "macos-15-intel", node_arch: "x64", python_arch: "x64" }],
      ["arm64", { runner: "macos-15", node_arch: "arm64", python_arch: "arm64" }]
    ]
  ],
  [
    ".github/workflows/linux.yml",
    "test-and-package",
    [
      ["x64", { runner: "ubuntu-24.04", node_arch: "x64", python_arch: "x64" }],
      ["arm64", { runner: "ubuntu-24.04-arm", node_arch: "arm64", python_arch: "arm64" }]
    ]
  ],
  [
    ".github/workflows/release.yml",
    "linux",
    [
      ["x64", { runner: "ubuntu-24.04", node_arch: "x64", python_arch: "x64" }],
      ["arm64", { runner: "ubuntu-24.04-arm", node_arch: "arm64", python_arch: "arm64" }]
    ]
  ]
]) {
  for (const [architecture, fields] of entries) {
    requireArchitecture(path, jobName, architecture, fields);
  }
}

for (const [path, jobName, windows] of [
  [".github/workflows/windows.yml", "test-and-package", true], [".github/workflows/release.yml", "windows", true],
  [".github/workflows/linux.yml", "test-and-package", false], [".github/workflows/release.yml", "linux", false]
]) {
  const staging = workflowStep(path, jobName, "Build direct Mini CUDA worker sidecar");
  const guard = staging.match(/^\s*if: (.+)$/mu)?.[1];
  requireValue(staging.includes("uses: ./.github/actions/stage-mini-cuda-sidecar") &&
    !staging.includes("profile:") &&
    (windows ? guard === "matrix.arch == 'x64'" : guard === undefined),
    `${path} ${jobName} must compile the standard Mini CUDA sidecar on ${windows ? "its Windows x64 lane" : "both native architectures"}.`);
  const vulkan = workflowStep(path, jobName, "Prepare Mini Vulkan build inputs");
  requireValue(!/^\s*if:/mu.test(vulkan) && vulkan.includes(windows ? "scripts/stage-mini-vulkan-sdk.py" : "libvulkan-dev libvulkan1 glslang-tools"),
    `${path} ${jobName} must prepare Mini Vulkan build inputs on both worker targets.`);
}

for (const [path, jobName] of [
  [".github/workflows/windows.yml", "test-and-package"], [".github/workflows/release.yml", "windows"]
]) {
  const consumer = workflowJob(path, jobName);
  const prepare = workflowStep(path, jobName, "Prepare native Windows ARM64 runtime and CUDA sidecar");
  const runtime = workflowStep(path, jobName, "Install hash-locked CPU brain runtime");
  requireValue(prepare.includes("if: matrix.worker_arch == 'arm64'") &&
    prepare.includes("python -I scripts/prepare-windows-arm64-runtime.py") &&
    prepare.includes("if ($LASTEXITCODE -ne 0)") && runtime.includes("if: matrix.worker_arch == 'x64'") &&
    !consumer.includes("mini-cuda-worker-for-windows-arm64") && !consumer.includes("windows-arm64-cuda-sidecar"),
  `${path} ${jobName} must prepare its native ARM64 worker and matching CUDA sidecar in the same source job.`);
}

const desktopPythonContracts = [
  {
    path: ".github/workflows/windows.yml",
    jobName: "test-and-package",
    pythonVersion: "3.11.9",
    lockedSteps: [
      "Build self-contained brain worker",
      "Package unsigned signed-ready Windows installer and archive"
    ]
  },
  {
    path: ".github/workflows/macos.yml",
    jobName: "test-and-package",
    pythonVersion: "3.11.9",
    lockedSteps: ["Package native macOS application"]
  },
  {
    path: ".github/workflows/linux.yml",
    jobName: "test-and-package",
    pythonVersion: "3.11.16",
    lockedSteps: ["Package native Linux application"]
  },
  {
    path: ".github/workflows/release.yml",
    jobName: "windows",
    pythonVersion: "3.11.9",
    lockedSteps: ["Package Windows"]
  },
  {
    path: ".github/workflows/release.yml",
    jobName: "macos",
    pythonVersion: "3.11.9",
    lockedSteps: ["Package, sign, and notarize macOS when credentials exist"]
  },
  {
    path: ".github/workflows/release.yml",
    jobName: "linux",
    pythonVersion: "3.11.16",
    lockedSteps: ["Package Linux"]
  }
];
for (const { path, jobName, pythonVersion, lockedSteps } of desktopPythonContracts) {
  const job = workflowJob(path, jobName);
  requireValue(
    job.includes(`python-version: "${pythonVersion}"`) &&
      (job.match(/python-version:/gu) ?? []).length === 1,
    `${path} ${jobName} must use exact CPython ${pythonVersion}.`
  );
  for (const dependencyPath of [
    "engine/requirements.txt",
    "engine/requirements-build.txt",
    "engine/locks/*.lock"
  ]) {
    requireValue(
      job.includes(dependencyPath),
      `${path} ${jobName} pip cache must include ${dependencyPath}.`
    );
  }
  requireValue(
    job.includes("cache-dependency-path: |") &&
      (job.match(/python scripts\/install-engine-lock\.py/gu) ?? []).length === 1,
    `${path} ${jobName} must install exactly one target-selected hash lock.`
  );
  requireValue(
    !job.includes("python -m pip install -r engine/requirements.txt") &&
      !job.includes("--index-url https://download.pytorch.org") &&
      !job.includes("matrix.torch_version") &&
      !job.includes("matrix.numpy_constraint"),
    `${path} ${jobName} must not retain the superseded ad-hoc Torch requirements install.`
  );
  for (const stepName of lockedSteps) {
    requireValue(
      workflowStep(path, jobName, stepName).includes(
        'OMNI_SKIP_BUILD_DEPENDENCY_INSTALL: "1"'
      ),
      `${path} ${jobName} ${stepName} must verify, not mutate, the installed lock.`
    );
  }
}
for (const [path, jobName] of [
  [".github/workflows/windows.yml", "test-and-package"],
  [".github/workflows/macos.yml", "test-and-package"],
  [".github/workflows/linux.yml", "test-and-package"],
  [".github/workflows/release.yml", "windows"],
  [".github/workflows/release.yml", "macos"],
  [".github/workflows/release.yml", "linux"]
]) {
  const job = workflowJob(path, jobName);
  requireValue(
    job.includes("python -m pip check") &&
      job.includes("torch.empty(1)"),
    `${path} ${jobName} must validate the installed native Torch runtime.`
  );
  requireValue(
    job.includes("python -m compileall -q engine") &&
      job.includes("npm run test:node:ci") &&
      !job.includes("test:python:portable") &&
      !job.includes("test_distributed_torchrun") &&
      !job.includes("--desktop-e2e"),
    `${path} ${jobName} must use code-only Python checks, not train a brain in CI.`
  );
}

const stableRelease = workflows.get(".github/workflows/release.yml");
const continuousWindows = workflows.get(".github/workflows/windows.yml");
for (const fragment of [
  "OMNI_RELEASE_APPLE_API_KEY_P8",
  "omni-notary-api-key.p8",
  "base64.b64decode",
  'export APPLE_API_KEY="$OMNI_NOTARY_KEY_FILE"',
  "destination.chmod(0o600)",
  "unset OMNI_RELEASE_APPLE_API_KEY_P8"
]) {
  requireValue(
    stableRelease.includes(fragment),
    `Stable macOS release is missing private API-key materialization gate ${fragment}.`
  );
}
requireValue(
  !stableRelease.includes(
    'export APPLE_API_KEY="$OMNI_RELEASE_APPLE_API_KEY"'
  ),
  "Stable macOS release must not pass secret contents as the notarytool key path."
);
requireValue(
  !continuousWindows.includes("secrets.") &&
    continuousWindows.includes('OMNI_EXPECT_SIGNED: "0"'),
  "Continuous Windows CI must remain unsigned and must not receive release signing secrets."
);
requireValue(
  workflowJob(".github/workflows/release.yml", "windows").includes(
    "secrets.WINDOWS_CSC_LINK"
  ),
  "Only the verified stable-release Windows job may consume signing credentials."
);
for (const path of workflowPaths.filter((path) => path !== ".github/workflows/release.yml")) {
  requireValue(
    workflows.get(path).includes('branches: ["main"'),
    `${path} must validate pushes to main.`
  );
  requireValue(
    !workflows.get(path).includes("secrets."),
    `${path} is continuous CI and must not receive release credentials.`
  );
}
for (const fragment of [
  'tags: ["v*.*.*"]',
  "git fetch --no-tags origin +refs/heads/main:refs/remotes/origin/main",
  "commit: ${{ steps.release.outputs.commit }}",
  'VERIFIED_COMMIT="$(git rev-parse --verify "HEAD^{commit}")"',
  'git rev-parse --verify "$REQUESTED_TAG^{commit}"',
  'git merge-base --is-ancestor "$VERIFIED_COMMIT" origin/main',
  'test "$(git rev-parse --verify "$RELEASE_TAG^{commit}")" = "$RELEASE_COMMIT"'
]) {
  requireValue(
    stableRelease.includes(fragment),
    `Stable release is missing tag/main gate ${fragment}.`
  );
}
const commitBoundCheckouts = (
  stableRelease.match(/ref: \$\{\{ needs\.verify\.outputs\.commit \}\}/gu) ?? []
).length;
requireValue(
  commitBoundCheckouts === 7 &&
    !stableRelease.includes("ref: ${{ needs.verify.outputs.tag }}") &&
    stableRelease.includes("--source-commit") &&
    stableRelease.includes("OMNI_RELEASE_COMMIT: ${{ needs.verify.outputs.commit }}"),
  "Every release build, evidence record, and publish step must bind to the verified commit SHA."
);
for (const jobName of ["android", "ios"]) {
  const job = workflowJob(".github/workflows/release.yml", jobName);
  requireValue(
    job.includes("needs: verify") && job.includes("record-mobile-release.mjs"),
    `Stable release ${jobName} must consume the verified tag and produce hash-bound evidence.`
  );
}
requireValue(
  workflowJob(".github/workflows/release.yml", "android").includes(
    ":app:connectedDebugAndroidTest"
  ) &&
    workflowJob(".github/workflows/release.yml", "android").includes(
      ":app:assembleRelease"
    ),
  "Stable Android release must emulator-test the client and build a release APK."
);
requireValue(
  workflowJob(".github/workflows/release.yml", "ios").includes("npm run test:ios") &&
    workflowJob(".github/workflows/release.yml", "ios").includes(
      "npm run package:ios:unsigned"
    ),
  "Stable iOS release must simulator-test the client and build an unsigned signing-ready IPA."
);
const stablePublish = workflowJob(".github/workflows/release.yml", "publish");
const nativeIntake = workflowJob(".github/workflows/release.yml", "native-arm64-intake");
const windowsMode = workflowStep(".github/workflows/release.yml", "verify", "Select Windows release mode");
requireValue(
  windowsMode.includes("NATIVE_ARM64_RELEASE_REGISTRATION: ${{ vars.OMNI_WINDOWS_ARM64_RELEASE_REGISTRATION }}") &&
    windowsMode.includes("VERIFIED_RELEASE_TAG: ${{ steps.release.outputs.tag }}") &&
    windowsMode.includes("VERIFIED_RELEASE_COMMIT: ${{ steps.release.outputs.commit }}") &&
    windowsMode.trimEnd().endsWith("run: node scripts/windows-arm64-release-mode.mjs"),
  "Windows release registration must be treated as data and bound to the verified tag and commit."
);
requireValue(
  stablePublish.includes("needs: [verify, windows, macos, linux, android, ios, native-arm64-intake]") &&
    ["verify", "windows", "macos", "linux", "android", "ios"].every(job =>
      stablePublish.includes("needs." + job + ".result == 'success'")) &&
    stablePublish.includes("use_native_arm64 == 'true' && needs.native-arm64-intake.result == 'success'") &&
    stablePublish.includes("use_native_arm64 == 'false' && needs.native-arm64-intake.result == 'skipped'"),
  "Stable publishing must wait for every desktop and mobile release gate."
);
requireValue(
  nativeIntake.includes("if: needs.verify.outputs.use_native_arm64 == 'true'") &&
    nativeIntake.includes("actions: read") && nativeIntake.includes("contents: read") &&
    !nativeIntake.includes(": write") && nativeIntake.includes("persist-credentials: false") &&
    nativeIntake.includes("repository: ${{ github.repository }}") &&
    nativeIntake.includes("run-id: ${{ needs.verify.outputs.native_arm64_run_id }}") &&
    nativeIntake.includes("path: ${{ runner.temp }}/omni-raw-native-arm64") &&
    nativeIntake.includes("skip-decompress: true") && nativeIntake.includes("digest-mismatch: error") &&
    nativeIntake.includes("extract-native-windows-arm64-release.py") &&
    nativeIntake.includes("verify-native-windows-arm64-release-intake.mjs") &&
    stablePublish.includes("name: omni-native-windows-arm64-reviewed-evidence") &&
    !stablePublish.includes("run-id:") &&
    stablePublish.includes("APPROVAL_SHA: ${{ needs.verify.outputs.native_arm64_approval_sha256 }}") &&
    stablePublish.includes('--windows-arm64-native-promotion-sha256 "$APPROVAL_SHA"'),
  "Only read-only intake may download cross-run native evidence; publishing must independently check the receipt pin."
);

requireValue(
  stableRelease.includes("contents: write") && stableRelease.includes("verify-release-artifacts.mjs"),
  "Stable publishing must have a scoped write permission and use the artifact verifier."
);

for (const [path, job] of [
  [".github/workflows/windows.yml", "test-and-package"],
  [".github/workflows/macos.yml", "test-and-package"],
  [".github/workflows/linux.yml", "test-and-package"],
  ...["windows", "macos", "linux"].map(job => [".github/workflows/release.yml", job])
]) {
  requireValue(workflowJob(path, job).includes("run: npm run test:python:ci:contracts"),
    `${path} ${job} must run bounded Python source contracts, not full neural test discovery.`);
}
for (const [path, job] of [
  [".github/workflows/windows.yml", "test-and-package"],
  [".github/workflows/release.yml", "windows"]
]) {
  const gate = workflowStep(path, job, "Test native Windows encoded audio without a brain");
  requireValue(gate.includes("run: python -I tests/checks/run-windows-live-audio-tests.py") &&
    !/^\s+(?:if|continue-on-error):/mu.test(gate),
    `${path} ${job} must require the real Win32 encoded-audio gate for every Windows worker.`);
}
const publishJob = workflowJob(".github/workflows/release.yml", "publish");
requireValue(publishJob.includes("persist-credentials: false") && publishJob.includes("GIT_CONFIG_COUNT=1") &&
  publishJob.includes('omni_release_expected_origin="${GITHUB_SERVER_URL%/}/$GITHUB_REPOSITORY"') &&
  publishJob.includes("pattern: omni-release-*") && !stableRelease.includes("omni-v1-"),
  "Publishing must use nonpersistent current-repository authentication and version-neutral artifact custody.");
requireValue(publishJob.includes('RELEASE_PRODUCT="$(node -p "require(\'./package.json\').build.productName")"') &&
  publishJob.includes('--title "$RELEASE_PRODUCT $RELEASE_TAG"'),
  "Published release titles must use the verified checkout's product identity.");

process.stdout.write(
  `${JSON.stringify(
    {
      name: packageDocument.build.productName,
      version: packageDocument.version,
      tag: expectedTag,
      formats: {
        windows: packageDocument.build.win.target,
        macOS: packageDocument.build.mac.target,
        linux: packageDocument.build.linux.target,
        android: ["debug-signed.apk", "release-unsigned.apk"],
        iOS: ["unsigned.ipa"]
      },
      signedReady: {
        windows: true,
        macOS: true,
        macOSNotarization: true,
        androidRelease: true,
        iOS: true
      },
      pinnedActions: true,
      verified: true
    },
    null,
    2
  )}\n`
);
