import { createHash } from "node:crypto";
import { constants, createReadStream } from "node:fs";
import { lstat, mkdir, open, readFile, writeFile } from "node:fs/promises";
import { dirname, join, normalize } from "node:path";
import { createRequire } from "node:module";
import { POSIX_PORTABLE_LAYOUT, portableProductFromPackage, posixPortableArchitecture, posixPortablePaths } from "../src/main/portableRuntimeNative.mjs";
const require = createRequire(import.meta.url);
function packagedProduct(path) {
  const { extractFile } = require("@electron/asar");
  return portableProductFromPackage(JSON.parse(extractFile(path, "package.json", false).toString("utf8")));
}
function verifyCompiledPortableProtocol(path, additionalFragments = []) {
  // Inspect actual packaged bytes, never execute their JavaScript. This is a
  // stale-build guard, not behavioral or signed attestation.
  const { extractFile } = require("@electron/asar");
  const packaged = JSON.parse(extractFile(path, "package.json", false).toString("utf8"));
  if (packaged.main !== "out/main/index.js") throw new Error("Portable runtime has an unexpected main entry.");
  // package.json entry points use '/', but @electron/asar traverses its
  // directory header with the current host's path separator on Windows.
  const main = extractFile(path, normalize(packaged.main), false).toString("utf8");
  for (const fragment of ["omni-portable-launcher", "omni-portable-workspace", "portable-destination.json", "portable-adoption", ...additionalFragments]) {
    if (!main.includes(fragment)) throw new Error("The packaged desktop main is stale and lacks the portable workspace protocol. Rebuild before packaging.");
  }
  return { version: packaged.version, runtimeTransitionProtocol: main.includes("omni-portable-runtime-transition") ? 1 : undefined };
}

async function peArchitecture(path) {
  const info = await lstat(path);
  if (!info.isFile() || info.isSymbolicLink()) throw new Error("Portable runtime PE must be a regular file.");
  const handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  try {
    const dos = Buffer.alloc(64); if ((await handle.read(dos, 0, 64, 0)).bytesRead !== 64 || dos.readUInt16LE() !== 0x5a4d) throw new Error("Invalid portable runtime DOS header.");
    const offset = dos.readUInt32LE(0x3c); if (offset > info.size - 6) throw new Error("Invalid portable runtime PE offset.");
    const header = Buffer.alloc(6); if ((await handle.read(header, 0, 6, offset)).bytesRead !== 6 || header.readUInt32LE() !== 0x4550) throw new Error("Invalid portable runtime PE signature.");
    const value = header.readUInt16LE(4); if (value === 0x8664) return "x64"; if (value === 0xaa64) return "arm64"; throw new Error("Unsupported portable Windows architecture.");
  } finally { await handle.close(); }
}
export async function writeWindowsPortableRuntimeReceipt({ directory, architecture, version, sourceCommit = null, expectedWorkerArchitecture }) {
  if (!["x64", "arm64"].includes(architecture) || !/^\d+\.\d+\.\d+$/.test(version) || sourceCommit !== null && !/^[a-f0-9]{40}$/.test(sourceCommit)) throw new Error("Invalid portable runtime build identity.");
  const path = join(directory, "resources", "app.asar"), info = await lstat(path);
  if (!info.isFile() || info.isSymbolicLink()) throw new Error("Portable runtime requires a regular packaged app.asar.");
  const product = packagedProduct(path);
  const desktop = await peArchitecture(join(directory, product.windowsExe));
  if (desktop !== architecture) throw new Error("Portable runtime desktop architecture differs from its package.");
  const workerArchitecture = await peArchitecture(join(directory, "resources", "engine-runtime", "omni-engine.exe"));
  if (expectedWorkerArchitecture !== undefined && workerArchitecture !== expectedWorkerArchitecture) {
    throw new Error(`Windows package expected ${expectedWorkerArchitecture} worker but found ${workerArchitecture}.`);
  }
  if (verifyCompiledPortableProtocol(path).version !== version) throw new Error("Packaged portable main version differs from the package build.");
  const digest = createHash("sha256"); for await (const chunk of createReadStream(path)) digest.update(chunk);
  const receipt = { format: "omni-portable-runtime", version: 1, portableProtocol: 1, appVersion: version, sourceCommit,
    platform: "win32", architecture, workerArchitecture, executable: product.windowsExe,
    appAsar: { path: "resources/app.asar", bytes: info.size, sha256: digest.digest("hex") } };
  await writeFile(join(directory, "resources", "portable-runtime.json"), `${JSON.stringify(receipt)}\n`, { flag: "wx", mode: 0o600 });
  return receipt;
}
export async function verifyWindowsPortableRuntimeReceipt({ directory, version, sourceCommit }) {
  const path = join(directory, "resources", "portable-runtime.json"), info = await lstat(path);
  if (!info.isFile() || info.isSymbolicLink() || info.size > 4096) throw new Error("Portable runtime receipt must be a small regular file.");
  const receipt = JSON.parse(await readFile(path, "utf8"));
  if (receipt.format !== "omni-portable-runtime" || receipt.version !== 1 || receipt.portableProtocol !== 1 || receipt.platform !== "win32" || !["Omni AGI Studio.exe", "Mangum SI.exe"].includes(receipt.executable) || !["x64", "arm64"].includes(receipt.architecture) || !["x64", "arm64"].includes(receipt.workerArchitecture) || version !== undefined && receipt.appVersion !== version || receipt.appAsar?.path !== "resources/app.asar") throw new Error("Unsupported portable runtime receipt.");
  if (receipt.sourceCommit !== null && (typeof receipt.sourceCommit !== "string" || !/^[a-f0-9]{40}$/.test(receipt.sourceCommit)) || sourceCommit !== undefined && (!/^[a-f0-9]{40}$/.test(sourceCommit) || receipt.sourceCommit !== sourceCommit)) throw new Error("Portable runtime source commit differs from the verified package commit.");
  const asar = join(directory, "resources", "app.asar"), asarInfo = await lstat(asar), digest = createHash("sha256");
  if (!asarInfo.isFile() || asarInfo.isSymbolicLink() || asarInfo.size !== receipt.appAsar.bytes) throw new Error("Portable runtime ASAR size differs from its receipt.");
  for await (const chunk of createReadStream(asar)) digest.update(chunk);
  if (digest.digest("hex") !== receipt.appAsar.sha256 || verifyCompiledPortableProtocol(asar).version !== receipt.appVersion) throw new Error("Portable runtime ASAR differs from its sealed receipt.");
  if (receipt.executable !== packagedProduct(asar).windowsExe) throw new Error("Portable runtime receipt changes its packaged product identity.");
  if (await peArchitecture(join(directory, receipt.executable)) !== receipt.architecture || await peArchitecture(join(directory, "resources", "engine-runtime", "omni-engine.exe")) !== receipt.workerArchitecture) throw new Error("Portable runtime PE architecture differs from its receipt.");
  return { portableProtocol: 1, appVersion: receipt.appVersion, sourceCommit: receipt.sourceCommit, desktopArchitecture: receipt.architecture, workerArchitecture: receipt.workerArchitecture,
    runtimeReceiptVerified: true, selectedInstanceTested: false, destinationReservationTested: false, neuralAcceptanceTested: false };
}

async function inspectPosixPortableRuntime({ directory, platform, architecture, version }) {
  const { resources } = posixPortablePaths(platform);
  const product = packagedProduct(join(directory, resources, "app.asar"));
  const { executable } = posixPortablePaths(platform, product.productName);
  if (!["x64", "arm64"].includes(architecture) || !/^\d+\.\d+\.\d+$/.test(version)) throw new Error("Invalid POSIX portable build identity.");
  const worker = `${resources}/engine-runtime/omni-engine`;
  const workerArchitecture = await posixPortableArchitecture(join(directory, worker), platform);
  if (await posixPortableArchitecture(join(directory, executable), platform) !== architecture || workerArchitecture !== architecture) {
    throw new Error("Portable runtime native architecture differs from its package.");
  }
  const appAsar = `${resources}/app.asar`, path = join(directory, appAsar), info = await lstat(path);
  if (!info.isFile() || info.isSymbolicLink()) throw new Error("Portable runtime requires a regular packaged ASAR.");
  const compiled = verifyCompiledPortableProtocol(path, [POSIX_PORTABLE_LAYOUT]);
  if (compiled.version !== version) throw new Error("Packaged portable ASAR version differs from the package build.");
  if (platform === "darwin" && compiled.runtimeTransitionProtocol === 1) {
    const helper = join(directory, resources, "tools", "omni-portable-exchange");
    const helperArchitecture = await posixPortableArchitecture(helper, platform).catch(() => undefined);
    if (helperArchitecture !== architecture) throw new Error("The macOS portable exchange helper is missing or has the wrong native architecture.");
  }
  const digest = createHash("sha256"); for await (const chunk of createReadStream(path)) digest.update(chunk);
  return { executable, workerArchitecture, runtimeTransitionProtocol: compiled.runtimeTransitionProtocol,
    appAsar: { path: appAsar, bytes: info.size, sha256: digest.digest("hex") } };
}

export async function writePosixPortableRuntimeReceipt({ directory, platform, architecture, version, sourceCommit = null }) {
  if (sourceCommit !== null && !/^[a-f0-9]{40}$/.test(sourceCommit)) throw new Error("Invalid POSIX portable runtime source commit.");
  const { executable, workerArchitecture, appAsar, runtimeTransitionProtocol } = await inspectPosixPortableRuntime({ directory, platform, architecture, version });
  const path = join(directory, posixPortablePaths(platform).receipt);
  const receipt = { format: "omni-portable-runtime", version: 1, portableProtocol: 1, runtimeLayout: POSIX_PORTABLE_LAYOUT,
    appVersion: version, sourceCommit, platform, architecture, workerArchitecture, executable, appAsar,
    ...(runtimeTransitionProtocol === 1 ? { runtimeTransitionProtocol } : {}) };
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path, `${JSON.stringify(receipt)}\n`, { flag: "wx", mode: 0o644 });
  return receipt;
}

export async function verifyPosixPortableRuntimeReceipt({ directory, platform, architecture, version, sourceCommit }) {
  const { resources, receipt } = posixPortablePaths(platform);
  const path = join(directory, receipt), info = await lstat(path);
  if (!info.isFile() || info.isSymbolicLink() || info.size > 4096) throw new Error("Portable runtime receipt must be a small regular file.");
  const row = JSON.parse(await readFile(path, "utf8"));
  if (row.format !== "omni-portable-runtime" || row.version !== 1 || row.portableProtocol !== 1 || row.runtimeLayout !== POSIX_PORTABLE_LAYOUT ||
      row.platform !== platform || ![posixPortablePaths(platform).executable, posixPortablePaths(platform, "Mangum SI").executable].includes(row.executable) || row.architecture !== architecture || row.appVersion !== version ||
      row.appAsar?.path !== `${resources}/app.asar`) throw new Error("Unsupported POSIX portable runtime receipt.");
  if ((row.sourceCommit !== null && !/^[a-f0-9]{40}$/.test(row.sourceCommit)) ||
      (sourceCommit !== undefined && row.sourceCommit !== sourceCommit)) throw new Error("Portable runtime source commit differs from the verified package commit.");
  const asarInfo = await lstat(join(directory, row.appAsar.path));
  if (!asarInfo.isFile() || asarInfo.isSymbolicLink() || asarInfo.size !== row.appAsar.bytes) throw new Error("Portable runtime ASAR size differs from its receipt.");
  const actual = await inspectPosixPortableRuntime({ directory, platform, architecture, version });
  if (actual.executable !== row.executable) throw new Error("Portable runtime receipt changes its packaged product identity.");
  if (actual.workerArchitecture !== row.workerArchitecture) throw new Error("Portable runtime worker architecture differs from its receipt.");
  if (actual.runtimeTransitionProtocol !== row.runtimeTransitionProtocol) throw new Error("Portable runtime recovery protocol differs from its packaged code.");
  if (actual.appAsar.sha256 !== row.appAsar.sha256) throw new Error("Portable runtime ASAR differs from its sealed receipt.");
  return { portableProtocol: 1, runtimeLayout: POSIX_PORTABLE_LAYOUT, platform, appVersion: version, sourceCommit: row.sourceCommit,
    desktopArchitecture: architecture, workerArchitecture: row.workerArchitecture,
    runtimeReceiptVerified: true, selectedInstanceTested: false, destinationReservationTested: false, neuralAcceptanceTested: false };
}
