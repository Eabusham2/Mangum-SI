"use strict";

const { execFile, spawn } = require("node:child_process");
const { createHash, randomUUID } = require("node:crypto");
const { constants, createReadStream } = require("node:fs");
const fs = require("node:fs/promises");
const { homedir, userInfo } = require("node:os");
const { basename, dirname, isAbsolute, join, relative, resolve, sep } = require("node:path");
const { setTimeout: delay } = require("node:timers/promises");
const { promisify } = require("node:util");
const { createGunzip } = require("node:zlib");

const exec = promisify(execFile);
const STAGE = ".omni-desktop-update-";
const STABLE = /^[1-9]\d{0,8}\.(?:0|[1-9]\d{0,8})\.(?:0|[1-9]\d{0,8})$/u;
const PORTABLE_CONTROL = ".omni-portable-runtime";
const PORTABLE_TX = "transaction-";
const PORTABLE_UUID = /^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/u;
const SHA256 = /^[a-f0-9]{64}$/u;
const PORTABLE_RECEIPT_BYTES = 4096;
const PORTABLE_EXCLUDED = new Set(["data", "portable", "omni-portable.json", "portable-workspace.json", PORTABLE_CONTROL]);
const MAX_BYTES = 8n * 1024n ** 3n;
const LINUX_TOP = new Set(["LICENSE", "LICENSE.electron.txt", "LICENSES.chromium.html", "chrome-sandbox", "chrome_crashpad_handler",
  "chrome_100_percent.pak", "chrome_200_percent.pak", "icudtl.dat", "libEGL.so", "libGLESv2.so", "libffmpeg.so", "libvk_swiftshader.so",
  "libvulkan.so.1", "locales", "resources", "resources.pak", "snapshot_blob.bin", "v8_context_snapshot.bin", "vk_swiftshader_icd.json"]);
const LINUX_RESOURCES = new Set(["app.asar", "app.asar.unpacked", "app-update.yml", "catalog", "engine", "engine-runtime", "licenses", "tools", "desktop-update-posix.cjs", "desktop-update"]);

function fail(message) { throw new Error(message); }
// The detached helper cannot import the application after its bundle moves.
// Keep the same two exact recognized identities as portableProductIdentity;
// never accept arbitrary executable, bundle or application identifier inputs.
function updateProduct(productName = "Omni AGI Studio") {
  if (productName !== "Omni AGI Studio" && productName !== "Mangum SI") fail("Unsupported desktop update product identity.");
  return { productName, linuxExe: productName === "Mangum SI" ? "mangum-si" : "omni-agi-studio",
    appId: productName === "Mangum SI" ? "si.mangum.studio" : "ai.omniagi.studio",
    releasePattern: productName === "Mangum SI" ? "Mangum[ .]SI" : "Omni[ .]AGI[ .]Studio" };
}
const uid = () => process.getuid?.();
const lstat = path => fs.lstat(path, { bigint: true });
const id = ({ dev, ino, size, ctimeNs, mtimeNs }) => [dev, ino, size, ctimeNs, mtimeNs].map(String).join(":");
const directoryId = ({ dev, ino }) => `${dev}:${ino}`;
const candidatePath = (stage, mode) => join(stage, mode === "mac" ? "candidate.app" : "candidate");

function inside(parent, child) {
  const rel = relative(parent, child);
  return rel !== "" && rel !== ".." && !rel.startsWith(`..${sep}`) && !isAbsolute(rel);
}

async function canonical(path) {
  if (typeof path !== "string" || !isAbsolute(path) || /[\x00-\x1f\x7f]/u.test(path)) fail("An exact absolute desktop update path is required.");
  return join(await fs.realpath(dirname(path)), basename(path));
}

async function checkPath(path, kind, options = {}) {
  const stat = await lstat(path);
  if (stat.isSymbolicLink() || (kind === "dir" ? !stat.isDirectory() : !stat.isFile())) {
    fail(`Expected a real ${kind === "dir" ? "directory" : "regular file"}, not a link or special file.`);
  }
  if (options.owned && (Number(stat.uid) !== uid() || (stat.mode & 0o022n) !== 0n)) fail("The installation must be owned by your account and not writable by other users.");
  if ((stat.mode & 0o6000n) !== 0n) fail("The package has unsupported elevated file permissions.");
  if (options.executable && (stat.mode & 0o100n) === 0n) fail("The desktop application file is not executable.");
  if (options.singleLink && stat.nlink !== 1n) fail("The current AppImage must not be hard-linked.");
  return stat;
}

function checkMode(mode, platform) {
  if (uid() === undefined || (mode === "mac" ? platform !== "darwin" :
      !["linux-appimage", "linux-portable"].includes(mode) || platform !== "linux")) fail("This desktop update method is not available on this platform.");
}

function checkVersionArch(version, arch) {
  if (typeof version !== "string" || !STABLE.test(version) || !["x64", "arm64"].includes(arch)) fail("Unsupported desktop update version or architecture.");
}

async function readExact(file, position, length) {
  const bytes = Buffer.alloc(length);
  const { bytesRead } = await file.read(bytes, 0, length, position);
  if (bytesRead !== length) fail("The package is truncated or has an invalid file header.");
  return bytes;
}

async function checkElf(path, arch, appImage = false) {
  const file = await fs.open(path, constants.O_RDONLY | constants.O_NOFOLLOW);
  try {
    const bytes = await readExact(file, 0, 64);
    if (!bytes.subarray(0, 7).equals(Buffer.from([127, 69, 76, 70, 2, 1, 1])) ||
        bytes.readUInt16LE(18) !== (arch === "arm64" ? 183 : 62) ||
        (appImage && !bytes.subarray(8, 11).equals(Buffer.from([65, 73, 2])))) {
      fail("The file is not the expected Linux package format and architecture.");
    }
    if (appImage) {
      // Type-2 AppImage syntax: the SquashFS begins immediately after the
      // section table or last ELF section, whichever ends later.
      const fileSize = (await file.stat({ bigint: true })).size;
      const firstSection = bytes.readBigUInt64LE(40), sections = BigInt(bytes.readUInt16LE(60));
      const sectionEnd = firstSection + sections * 64n;
      if (bytes.readUInt16LE(58) !== 64 || !sections || firstSection < 64n || sectionEnd + 96n > fileSize || fileSize > MAX_BYTES) fail("Invalid AppImage filesystem payload offset.");
      const last = await readExact(file, Number(sectionEnd - 64n), 64);
      const lastEnd = last.readBigUInt64LE(24) + last.readBigUInt64LE(32);
      const payload = lastEnd > sectionEnd ? lastEnd : sectionEnd;
      if (payload + 96n > fileSize) fail("The AppImage filesystem payload is missing.");
      const squashfs = await readExact(file, Number(payload), 96);
      const block = squashfs.readUInt32LE(12), used = squashfs.readBigUInt64LE(40);
      if (squashfs.toString("ascii", 0, 4) !== "hsqs" || squashfs.readUInt16LE(28) !== 4 ||
          block < 4096 || block > 1024 * 1024 || (block & (block - 1)) !== 0 || used < 96n || payload + used > fileSize) {
        fail("The AppImage lacks a complete type-2 SquashFS payload.");
      }
    }
  } finally { await file.close(); }
}

function cleanEnvironment() {
  const env = { ...process.env };
  for (const key of ["ELECTRON_RUN_AS_NODE", "ELECTRON_NO_ASAR", "NODE_OPTIONS", "NODE_PATH", "LD_PRELOAD", "LD_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH", "APPIMAGE", "APPDIR", "APPIMAGE_EXTRACT_AND_RUN", "OWD", "ARGV0"]) delete env[key];
  return env;
}

async function runNative(executable, args, { scratch, signal, maxBuffer = 1024 * 1024 } = {}) {
  const env = cleanEnvironment();
  // Avoid ambient command configuration and unbounded native process output.
  delete env.TAR_OPTIONS; delete env.ZIPINFO; delete env.UNZIP; delete env.ZIPINFOOPT; delete env.UNZIPOPT;
  env.LC_ALL = "C";
  if (scratch) env.TMPDIR = scratch;
  return exec(executable, args, { env, cwd: scratch || "/", maxBuffer, timeout: 180_000, signal });
}

async function stageAppImage(input, host, archive, stage, target) {
  await checkElf(archive, input.arch, true);
  await checkElf(target, input.arch, true);
  const incoming = join(stage, "candidate");
  await fs.copyFile(archive, incoming, constants.COPYFILE_EXCL);
  await fs.chmod(incoming, Number((await lstat(target)).mode & 0o755n));
  await checkElf(incoming, input.arch, true);
}

async function checkTree(root) {
  const rootStat = await checkPath(root, "dir", { owned: true });
  const dirs = [root];
  let count = 0;
  while (dirs.length) {
    const dir = dirs.pop();
    for (const name of await fs.readdir(dir)) {
      if (++count > 100_000) fail("The package contains too many entries.");
      const path = join(dir, name), info = await lstat(path);
      if (info.isSymbolicLink()) {
        const link = await fs.readlink(path);
        if (isAbsolute(link) || !inside(root, resolve(dir, link)) || !inside(root, await fs.realpath(path))) fail("A package link escapes its application folder.");
      } else {
        if (info.dev !== rootStat.dev || info.uid !== rootStat.uid || (info.mode & 0o6022n) !== 0n || !info.isFile() && !info.isDirectory()) {
          fail("The package contains a shared, unsafe or special file.");
        }
        if (info.isDirectory()) dirs.push(path);
      }
    }
  }
}

async function macBundleIdentity(bundle, run, productName) {
  const product = updateProduct(productName);
  const info = join(bundle, "Contents", "Info.plist"), executable = join(bundle, "Contents", "MacOS", product.productName);
  await checkPath(info, "file"); await checkPath(executable, "file", { executable: true });
  if (!(inside(bundle, await fs.realpath(info))) || !(inside(bundle, await fs.realpath(executable)))) fail("The macOS bundle redirects its executable or identity outside itself.");
  const from = async field => (await run("/usr/bin/plutil", ["-extract", field, "raw", "-o", "-", info])).stdout.trim();
  const [identifier, appExecutable, version] = await Promise.all([from("CFBundleIdentifier"), from("CFBundleExecutable"), from("CFBundleShortVersionString")]);
  if (identifier !== product.appId || appExecutable !== product.productName) fail("The macOS bundle does not match the selected desktop product identity.");
  return { executable, version };
}

async function macSigningTeam(bundle, run, installed = false, productName) {
  const product = updateProduct(productName);
  let result;
  try { result = await run("/usr/bin/codesign", ["--display", "--verbose=4", bundle]); }
  catch (error) {
    if (installed && /not signed at all/u.test(String(error.stderr))) return null;
    throw error;
  }
  const display = `${result.stdout}\n${result.stderr}`;
  const identifier = /^Identifier=(.*)$/mu.exec(display)?.[1];
  const team = /^TeamIdentifier=([A-Z0-9]{10})$/mu.exec(display)?.[1] ?? null;
  if ((!installed || team) && identifier !== product.appId) fail("The macOS code signature does not identify the selected desktop product.");
  if (installed && team) await run("/usr/bin/codesign", ["--verify", "--strict", bundle]);
  return team;
}

async function checkMacCandidate(candidate, input, host, installedTeam) {
  const run = host.run ?? runNative;
  const { executable, version } = await macBundleIdentity(candidate, run, input.productName);
  if (version !== input.version) fail("The staged macOS bundle version differs from the update version.");
  await run("/usr/bin/lipo", ["-verify_arch", input.arch === "x64" ? "x86_64" : "arm64", executable]);
  await run("/usr/bin/codesign", ["--verify", "--deep", "--strict", candidate]);
  const team = await macSigningTeam(candidate, run, false, input.productName);
  if (!team || (installedTeam && team !== installedTeam)) fail("The staged macOS bundle lacks the expected Apple signing team. Install it manually after verifying the publisher.");
  try {
    const status = await run("/usr/sbin/spctl", ["--status"]);
    if (!/^assessments enabled\s*$/mu.test(`${status.stdout}\n${status.stderr}`)) fail("Gatekeeper assessment is not enabled.");
    const result = await run("/usr/sbin/spctl", ["--assess", "--type", "execute", "--verbose=4", candidate]);
    if (!/^source=Notarized Developer ID\s*$/mu.test(`${result.stdout}\n${result.stderr}`)) fail("Gatekeeper did not identify a notarized Developer ID application.");
  } catch (error) { throw new Error("Gatekeeper did not accept a notarized macOS update. Use the manual installation instructions.", { cause: error }); }
}

async function stageMac(input, host, archive, stage, target) {
  const run = host.run ?? runNative, product = updateProduct(input.productName);
  await macBundleIdentity(target, run, product.productName);
  const team = await macSigningTeam(target, run, true, product.productName);
  const { stdout } = await run("/usr/bin/zipinfo", ["-t", archive], { signal: input.signal });
  const expanded = /\b([0-9]+) bytes uncompressed\b/u.exec(stdout)?.[1];
  if (!expanded) fail("The macOS archive does not report a bounded extracted size.");
  await checkSpace(stage, BigInt(expanded));
  const extracted = join(stage, "extracted");
  await fs.mkdir(extracted, { mode: 0o700 });
  // ditto preserves the signed Apple bundle structure. Constrain all extractor
  // writes to the disposable stage, even for malformed archive paths/links.
  const profile = '(version 1)(allow default)(deny file-write*)(allow file-write* (subpath (param "OMNI_UPDATE_ROOT")))';
  await run("/usr/bin/sandbox-exec", ["-D", `OMNI_UPDATE_ROOT=${stage}`, "-p", profile, "/usr/bin/ditto", "-x", "-k", archive, extracted], { scratch: stage, signal: input.signal });
  const entries = await fs.readdir(extracted);
  const bundle = join(extracted, `${product.productName}.app`);
  if (!entries.includes(`${product.productName}.app`) || entries.some(name => ![`${product.productName}.app`, "__MACOSX"].includes(name))) fail("The macOS archive must contain just one application bundle for the selected desktop product.");
  const candidate = candidatePath(stage, "mac");
  await checkTree(bundle);
  await checkMacCandidate(bundle, input, host, team);
  await fs.rename(bundle, candidate);
  await fs.rm(extracted, { recursive: true, force: true });
  return { team };
}

async function asarIdentity(path) {
  const stat = await checkPath(path, "file");
  const file = await fs.open(path, constants.O_RDONLY | constants.O_NOFOLLOW);
  try {
    const prelude = await readExact(file, 0, 16);
    const pickle = prelude.readUInt32LE(4), length = prelude.readUInt32LE(12);
    if (prelude.readUInt32LE(0) !== 4 || pickle < 8 || length > 16 * 1024 * 1024 || length > pickle - 8 ||
        prelude.readUInt32LE(8) + 4 !== pickle || BigInt(8 + pickle) >= stat.size) fail("The Linux application ASAR header is invalid.");
    const header = JSON.parse((await readExact(file, 16, length)).toString("utf8"));
    const info = header?.files?.["package.json"];
    if (!info || typeof info.offset !== "string" || !/^\d{1,12}$/u.test(info.offset) ||
        !Number.isSafeInteger(info.size) || info.size < 2 || info.size > 128 * 1024 || info.unpacked) fail("The Linux archive does not contain an embedded package identity.");
    const start = 8 + pickle + Number(info.offset);
    if (BigInt(start + info.size) > stat.size) fail("The Linux archive package identity is truncated.");
    return JSON.parse((await readExact(file, start, info.size)).toString("utf8"));
  } finally { await file.close(); }
}

async function checkLinuxProduct(target, arch, version, forPortableCopy = false, productName) {
  const product = updateProduct(productName), resources = join(target, "resources"), executable = join(target, product.linuxExe);
  await checkPath(resources, "dir", { owned: true });
  if ((await fs.readdir(target)).some(name => name !== product.linuxExe && !LINUX_TOP.has(name) && !(forPortableCopy && name === "version")) ||
      (await fs.readdir(resources)).some(name => !LINUX_RESOURCES.has(name) && !(product.productName === "Mangum SI" && name === "mangum-icon.svg") &&
        !(forPortableCopy && ["apparmor-profile", "package-type"].includes(name)))) {
    fail("The Linux application folder contains unexpected files; only a dedicated release folder can be used.");
  }
  await checkPath(executable, "file", { executable: true });
  await checkElf(executable, arch);
  const identity = await asarIdentity(join(resources, "app.asar"));
  if (identity.name !== product.linuxExe || !STABLE.test(identity.version) || (version !== undefined && identity.version !== version) ||
      identity.build !== undefined && (identity.build?.productName !== product.productName || identity.build?.appId !== product.appId)) fail("The Linux archive package identity or version does not match the desktop update.");
}

const decoder = new TextDecoder("utf-8", { fatal: true });
const tarString = bytes => decoder.decode(bytes.subarray(0, bytes.indexOf(0) < 0 ? bytes.length : bytes.indexOf(0)));

function tarOctal(bytes) {
  const value = bytes.toString("ascii").replace(/\0/g, " ").trim();
  if (!/^[0-7]+$/u.test(value)) fail("The Linux tar.gz contains an unsupported numeric header.");
  const number = Number.parseInt(value, 8);
  if (!Number.isSafeInteger(number)) fail("The Linux tar.gz contains an oversized numeric header.");
  return number;
}

function paxFields(bytes) {
  const fields = Object.create(null);
  let position = 0;
  while (position < bytes.length) {
    const space = bytes.indexOf(32, position);
    const width = space < 0 ? "" : bytes.toString("ascii", position, space);
    if (!/^[1-9]\d{0,5}$/u.test(width)) fail("The Linux tar.gz has malformed extended metadata.");
    const end = position + Number(width);
    if (end > bytes.length || end <= space + 2 || bytes[end - 1] !== 10) fail("The Linux tar.gz has malformed extended metadata.");
    const entry = decoder.decode(bytes.subarray(space + 1, end - 1));
    const index = entry.indexOf("=");
    if (index < 1) fail("The Linux tar.gz has malformed extended metadata.");
    const key = entry.slice(0, index);
    if (["path", "linkpath", "size"].includes(key)) fields[key] = entry.slice(index + 1);
    if (key.startsWith("GNU.sparse.")) fail("Sparse archive entries are not supported for a desktop update.");
    position = end;
  }
  return fields;
}

function tarArchivePath(path, expectedRoot) {
  if (path.startsWith("/") || /[\\\x00-\x1f\x7f]/u.test(path) || path.length > 4000) fail("Unsafe archive path in Linux tar.gz.");
  const parts = path.split("/").filter(part => part !== "." && part !== "");
  if (parts.shift() !== expectedRoot || parts.includes("..")) fail("The Linux archive path is outside the one expected release folder.");
  return parts.join("/");
}

async function unpackLinuxArchive(archive, candidate, expectedRoot, signal, metadata) {
  let budget = MAX_BYTES;
  if (!metadata) {
    await fs.mkdir(candidate, { mode: 0o755 });
    const { bsize, bavail } = await fs.statfs(candidate, { bigint: true });
    if (bsize * bavail < budget) budget = bsize * bavail;
  }
  const source = metadata ? metadata.file.createReadStream({ autoClose: false, signal })
    : createReadStream(archive, { flags: constants.O_RDONLY | constants.O_NOFOLLOW, signal });
  const inflated = createGunzip();
  source.on("error", error => inflated.destroy(error));
  source.pipe(inflated);
  const chunks = inflated[Symbol.asyncIterator]();
  let buffer = Buffer.alloc(0), expanded = 0n;
  async function take(bytes, retain = true) {
    signal?.throwIfAborted();
    const result = retain ? Buffer.allocUnsafe(bytes) : undefined;
    for (let done = 0; done < bytes;) {
      if (!buffer.length) {
        const next = await chunks.next();
        if (next.done) fail("The Linux tar.gz ended before its closing blocks.");
        buffer = next.value;
      }
      const count = Math.min(bytes - done, buffer.length);
      if (result) buffer.copy(result, done, 0, count);
      buffer = buffer.subarray(count);
      done += count;
    }
    return result;
  }
  const entries = new Set(), links = [];
  let extended = null, count = 0, receipt;
  try {
    for (;;) {
      const header = await take(512);
      if (header.every(byte => byte === 0)) {
        if (extended || (await take(512)).some(byte => byte !== 0)) fail("The Linux tar.gz is missing a complete ending.");
        let trailing = buffer.length;
        if (buffer.some(byte => byte !== 0)) fail("The Linux tar.gz has data after its ending.");
        for (let entry = await chunks.next(); !entry.done; entry = await chunks.next()) {
          signal?.throwIfAborted();
          trailing += entry.value.length;
          if (trailing > 1024 * 1024 || entry.value.some(byte => byte !== 0)) fail("The Linux tar.gz has unexpected trailing data.");
        }
        break;
      }
      if (++count > 100_000 || tarString(header.subarray(257, 263)).trim() !== "ustar") fail("The Linux tar.gz layout is unsupported.");
      let checksum = 0;
      for (let i = 0; i < 512; i++) checksum += i >= 148 && i < 156 ? 32 : header[i];
      if (checksum !== tarOctal(header.subarray(148, 156))) fail("Invalid Linux tar.gz header checksum.");
      const type = String.fromCharCode(header[156] || 48);
      let size = tarOctal(header.subarray(124, 136));
      if (type === "x") {
        if (extended || size > 64 * 1024) fail("The Linux tar.gz has oversized or repeated extended metadata.");
        extended = paxFields(await take(size));
        await take((512 - size % 512) % 512);
        continue;
      }
      if (extended?.size !== undefined) {
        if (!/^\d{1,10}$/u.test(extended.size)) fail("The Linux tar.gz has an invalid extended size.");
        size = Number(extended.size);
      }
      expanded += BigInt(size);
      if (expanded > budget) fail("The Linux package exceeds the staging space available for this update.");
      const prefix = tarString(header.subarray(345, 500));
      const name = tarArchivePath(extended?.path ?? `${prefix ? `${prefix}/` : ""}${tarString(header.subarray(0, 100))}`, expectedRoot);
      const destination = name ? join(candidate, name) : candidate;
      const permission = tarOctal(header.subarray(100, 108));
      const link = extended?.linkpath ?? tarString(header.subarray(157, 257));
      extended = null;
      if (entries.has(name) || !name && type !== "5" || (type !== "0" && size !== 0) || (permission & 0o6000)) fail("The Linux tar.gz contains duplicate, special or elevated entries.");
      entries.add(name);
      if (metadata && (name === metadata.name ? type !== "0" || size > PORTABLE_RECEIPT_BYTES
        : metadata.name.startsWith(`${name}/`) && type !== "5")) return;
      if (type === "5") {
        if (!metadata) await fs.mkdir(destination, { recursive: true, mode: 0o755 });
      }
      else if (type === "0") {
        if (metadata) {
          const contents = await take(size, name === metadata.name);
          if (contents) receipt = contents;
        } else {
          await fs.mkdir(dirname(destination), { recursive: true, mode: 0o755 });
          const file = await fs.open(destination, "wx", 0o600 | (permission & 0o155));
          try {
            for (let remaining = size; remaining > 0;) {
              const bytes = await take(Math.min(remaining, 1024 * 1024));
              for (let offset = 0; offset < bytes.length;) {
                const { bytesWritten } = await file.write(bytes, offset, bytes.length - offset);
                if (bytesWritten <= 0) fail("A staged Linux file could not be written completely.");
                offset += bytesWritten;
              }
              remaining -= bytes.length;
            }
          } finally { await file.close(); }
        }
        await take((512 - size % 512) % 512, false);
      } else if (type === "2" || type === "1") {
        if (!link || isAbsolute(link) || /[\\\x00-\x1f\x7f]/u.test(link) ||
            (type === "2" && !inside(candidate, resolve(dirname(destination), link)))) fail("The Linux archive contains an escaping package link.");
        links.push({ destination, target: type === "1" ? join(candidate, tarArchivePath(link, expectedRoot)) : link, hard: type === "1" });
      } else fail("The Linux tar.gz contains an unsupported special entry.");
    }
    if (metadata) return receipt;
    // No archive-created symlink exists during any file write. Hardlinks can
    // only refer to the already-extracted regular files in this private tree.
    for (const link of links.filter(entry => entry.hard)) {
      signal?.throwIfAborted();
      await checkPath(link.target, "file");
      await fs.mkdir(dirname(link.destination), { recursive: true, mode: 0o755 });
      await fs.link(link.target, link.destination);
    }
    for (const link of links.filter(entry => !entry.hard)) {
      signal?.throwIfAborted();
      await fs.mkdir(dirname(link.destination), { recursive: true, mode: 0o755 });
      await fs.symlink(link.target, link.destination);
    }
  } finally { source.destroy(); inflated.destroy(); }
}

async function stageLinuxPayload(input, archive, stage, forPortableCopy = false) {
  const product = updateProduct(input.productName), folder = `${product.productName}-${input.version}-Linux-${input.arch}`;
  const candidate = join(stage, "candidate");
  await unpackLinuxArchive(archive, candidate, folder, input.signal);
  await checkTree(candidate);
  await checkLinuxProduct(candidate, input.arch, input.version, forPortableCopy, product.productName);
}

async function stageLinux(input, host, archive, stage, target) {
  await checkLinuxProduct(target, input.arch, undefined, false, input.productName);
  await checkTree(target);
  await stageLinuxPayload(input, archive, stage);
}

async function checkLinuxManagedPath(target, host) {
  let root = await fs.realpath(host.home ?? homedir());
  if (!inside(root, target)) {
    const supplied = host.removableRoots;
    const username = supplied ? "" : userInfo().username;
    const prefixes = [`/media/${username}`, `/run/media/${username}`, "/mnt"];
    const proposed = supplied ?? prefixes.filter(prefix => inside(prefix, target))
      .map(prefix => join(prefix, relative(prefix, target).split(sep)[0]));
    if (!proposed.length) return false;
    const mounts = supplied ? null : new Set((await fs.readFile("/proc/self/mountinfo", "utf8")).split("\n").map(line =>
      (line.split(" ")[4] ?? "").replace(/\\([0-7]{3})/gu, (_all, value) => String.fromCharCode(Number.parseInt(value, 8)))));
    root = "";
    for (const path of proposed) {
      const real = await fs.realpath(path).catch(() => "");
      if (real && inside(real, target) && (!mounts || mounts.has(real))) { root = real; break; }
    }
    if (!root) return false;
  }
  // Only replace a user-owned entry below a trusted home or a genuine mount.
  // Shared mount access or a mutable ancestor can redirect sibling renames.
  for (let path = dirname(target);;) {
    const info = await checkPath(path, "dir");
    if ((info.mode & 0o022n) !== 0n || Number(info.uid) !== uid() && info.uid !== 0n) fail("The desktop package path is shared or writable by other users.");
    if (path === root) return true;
    path = dirname(path);
  }
}

async function installTarget(input, host) {
  const product = updateProduct(input.productName);
  const executable = await canonical(input.executable);
  const executableStat = await checkPath(executable, "file", { executable: true });
  if (input.mode === "linux-appimage") {
    const dir = host.appDir ?? process.env.APPDIR;
    const mounted = dir ? await fs.realpath(dir) : "";
    if (!mounted || !/^(?:\.mount_.+|appimage_extracted_[a-f0-9]{32})$/u.test(basename(mounted)) ||
        basename(executable) !== product.linuxExe || !inside(mounted, executable)) fail("The running executable is not in the current AppImage mount.");
    const target = await canonical(input.appImage);
    const suffix = input.arch === "x64" ? "x86_64" : "arm64";
    if (!new RegExp(`^${product.releasePattern}-[0-9]+\\.[0-9]+\\.[0-9]+-Linux-${suffix}\\.AppImage$`, "u").test(basename(target)) || !await checkLinuxManagedPath(target, host)) {
      fail("This AppImage is not an identified, user-managed release file for this product; update it manually.");
    }
    return { target, executable, executableStat };
  }
  if (input.mode === "mac") {
    const target = dirname(dirname(dirname(executable)));
    if (!basename(target).endsWith(".app") || executable !== join(target, "Contents", "MacOS", product.productName) || target.startsWith("/Volumes/") || target.includes("/AppTranslocation/")) {
      fail("Open the installed desktop app, not a mounted, translocated or different-product copy, to apply an update.");
    }
    return { target, executable, executableStat };
  }
  const target = dirname(executable);
  const portableName = new RegExp(`^${product.releasePattern}-[0-9]+\\.[0-9]+\\.[0-9]+-Linux-(?:x64|arm64)$`, "u");
  if (!portableName.test(basename(target)) || basename(executable) !== product.linuxExe || !await checkLinuxManagedPath(target, host)) {
    fail("Only a dedicated, user-managed tar.gz release folder for this desktop product can be replaced here; use your package manager or update manually.");
  }
  return { target, executable, executableStat };
}

async function checkSpace(path, bytes) {
  if (bytes <= 0n || bytes > MAX_BYTES) fail("The desktop package is empty or too large for in-app installation.");
  const { bavail, bsize } = await fs.statfs(path, { bigint: true });
  if (bavail * bsize < bytes) fail("There is not enough free space beside the running application to stage this update.");
}

async function verifiedPortableArchive(input, host) {
  updateProduct(input.productName);
  if (input.mode !== "mac" && input.mode !== "linux-portable") fail("This is not a portable desktop update package.");
  checkMode(input.mode, host.platform ?? process.platform);
  checkVersionArch(input.version, input.arch);
  input.signal?.throwIfAborted();
  const archive = await canonical(input.archive), parent = dirname(archive);
  const archiveStat = await checkPath(archive, "file", { owned: true, singleLink: true });
  const parentStat = await checkPath(parent, "dir", { owned: true });
  if (id(archiveStat) !== input.archiveIdentity || (parentStat.mode & 0o777n) !== 0o700n) {
    fail("The package is not the verified download in private staging.");
  }
  return { archive, parent, archiveStat, parentStat };
}

async function readMacRecoveryReceipt(archive, signal, productName) {
  const name = `${updateProduct(productName).productName}.app/Contents/Resources/portable-runtime.json`;
  const options = { signal, maxBuffer: PORTABLE_RECEIPT_BYTES * 2 };
  // Ask for the fixed path, not an archive-controlled glob. Require one
  // regular entry with a bounded size; stdout extraction writes no files.
  const listing = (await runNative("/usr/bin/zipinfo", ["-l", archive, name], options)).stdout.trimEnd();
  const size = Number(/^-[rwxstST?-]{9}\s+\S+\s+\S+\s+(\d{1,5})\s/u.exec(listing)?.[1]);
  if (listing.includes("\n") || !listing.endsWith(` ${name}`) || !(size > 0 && size <= PORTABLE_RECEIPT_BYTES)) return;
  const { stdout } = await runNative("/usr/bin/unzip", ["-p", archive, name], options);
  if (Buffer.byteLength(stdout) === size) return stdout;
}

async function inspectPortableRuntimeRecovery(input, host = {}) {
  const product = updateProduct(input.productName);
  const { archive, parent, archiveStat, parentStat } = await verifiedPortableArchive(input, host);
  const file = await fs.open(archive, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  const mac = input.mode === "mac", resources = mac ? "Contents/Resources" : "resources";
  try {
    if (id(await file.stat({ bigint: true })) !== input.archiveIdentity) fail("The package is not the verified download in private staging.");
    try {
      const receipt = mac ? await readMacRecoveryReceipt(archive, input.signal, product.productName)
        : await unpackLinuxArchive(archive, join(parent, "candidate"), `${product.productName}-${input.version}-Linux-${input.arch}`, input.signal,
          { file, name: "resources/tools/portable-runtime.json" });
      input.signal?.throwIfAborted();
      const row = JSON.parse(typeof receipt === "string" ? receipt : decoder.decode(receipt));
      return row?.format === "omni-portable-runtime" && row.version === 1 && row.portableProtocol === 1 &&
        row.runtimeLayout === "portable-posix-native-v1" && row.runtimeTransitionProtocol === 1 && row.platform === (mac ? "darwin" : "linux") &&
        row.appVersion === input.version && typeof input.sourceCommit === "string" && /^[a-f0-9]{40}$/u.exec(input.sourceCommit)?.[0] === input.sourceCommit &&
        row.sourceCommit === input.sourceCommit && row.architecture === input.arch && row.workerArchitecture === input.arch &&
        row.executable === (mac ? `Contents/MacOS/${product.productName}` : product.linuxExe) && row.appAsar?.path === `${resources}/app.asar` &&
        Number.isSafeInteger(row.appAsar.bytes) && row.appAsar.bytes > 0 &&
        typeof row.appAsar.sha256 === "string" && SHA256.exec(row.appAsar.sha256)?.[0] === row.appAsar.sha256;
    } catch (error) {
      input.signal?.throwIfAborted();
      return false;
    }
  } finally {
    try {
      if (id(await lstat(archive)) !== id(archiveStat) || directoryId(await lstat(parent)) !== directoryId(parentStat)) {
        fail("The download changed while its portable recovery capability was inspected.");
      }
    } finally { await file.close(); }
  }
}

// Extraction only. A marked workspace owns its seal and saved files; the
// updater never renames that workspace or arms the detached swap helper.
async function stagePortableWorkspaceRuntime(input, host = {}) {
  const product = updateProduct(input.productName);
  const { archive, parent, archiveStat, parentStat } = await verifiedPortableArchive(input, host);
  await checkSpace(parent, archiveStat.size);
  const stage = await fs.mkdtemp(join(parent, STAGE));
  const stageId = directoryId(await lstat(stage));
  try {
    if (directoryId(await checkPath(parent, "dir", { owned: true })) !== directoryId(parentStat)) fail("The update download folder changed.");
    if (input.mode === "mac") {
      const executable = await canonical(input.executable), installed = dirname(dirname(dirname(executable)));
      if (executable !== join(installed, "Contents", "MacOS", product.productName)) fail("The running macOS bundle could not be identified.");
      await stageMac(input, host, archive, stage, installed);
    } else await stageLinuxPayload(input, archive, stage, true);
    input.signal?.throwIfAborted();
    if (id(await lstat(archive)) !== id(archiveStat)) fail("The download changed while the portable runtime was extracted.");
    const directory = candidatePath(stage, input.mode);
    await checkPath(directory, "dir", { owned: true });
    return { directory, discard: () => removeStage(stage, stageId) };
  } catch (error) {
    await removeStage(stage, stageId).catch(() => {});
    throw error;
  }
}

async function preparePosixUpdate(input, host = {}) {
  const product = updateProduct(input.productName);
  checkMode(input.mode, host.platform ?? process.platform);
  checkVersionArch(input.version, input.arch);
  if (!Number.isSafeInteger(input.parentPid) || input.parentPid <= 1) fail("The original application process could not be identified.");
  const { target, executable, executableStat } = await installTarget(input, host);
  const isImage = input.mode === "linux-appimage", parent = dirname(target);
  const original = await checkPath(target, isImage ? "file" : "dir", { owned: true, executable: isImage, singleLink: isImage });
  const parentStat = await checkPath(parent, "dir");
  if (parentStat.dev !== original.dev) fail("The update cannot safely replace an application that is itself a mountpoint.");
  await fs.access(parent, constants.W_OK | constants.X_OK);
  await fs.access(target, constants.W_OK | (isImage ? constants.R_OK : constants.X_OK));
  const archive = await canonical(input.archive);
  const archiveStat = await checkPath(archive, "file");
  if ((archiveStat.dev === original.dev && archiveStat.ino === original.ino) || inside(target, archive)) fail("The download must be separate from the current installation.");
  await checkSpace(parent, archiveStat.size);
  const helperPath = await canonical(input.helperPath);
  await checkPath(helperPath, "file");
  const stage = await fs.mkdtemp(join(parent, STAGE));
  const stageStat = await lstat(stage);
  try {
    if (stageStat.dev !== original.dev || Number(stageStat.uid) !== uid() || (stageStat.mode & 0o777n) !== 0o700n) fail("Could not reserve a private stage on the same filesystem.");
    const checks = input.mode === "linux-appimage" ? await stageAppImage(input, host, archive, stage, target) :
      input.mode === "mac" ? await stageMac(input, host, archive, stage, target) :
        await stageLinux(input, host, archive, stage, target);
    if (id(await lstat(archive)) !== id(archiveStat) || id(await lstat(target)) !== id(original) ||
        id(await lstat(executable)) !== id(executableStat)) fail("The download or current application changed while the update was prepared.");
    const candidate = await checkPath(candidatePath(stage, input.mode), isImage ? "file" : "dir", { owned: true, executable: isImage });
    const plan = { mode: input.mode, target, parentId: directoryId(parentStat), originalId: id(original), candidateId: id(candidate), stageId: directoryId(stageStat),
      executable, executableId: id(executableStat), parentPid: input.parentPid, version: input.version, arch: input.arch,
      productName: product.productName, checks: checks ?? null };
    await fs.copyFile(helperPath, join(stage, "helper.cjs"), constants.COPYFILE_EXCL);
    await fs.chmod(join(stage, "helper.cjs"), 0o600);
    await fs.writeFile(join(stage, "plan.json"), JSON.stringify(plan), { flag: "wx", mode: 0o600 });
  } catch (error) {
    await removeStage(stage, directoryId(stageStat)).catch(() => {});
    throw error;
  }
  let state = "prepared";
  return {
    async launch() {
      if (state !== "prepared") fail("The prepared desktop update has already been used or discarded.");
      state = "launching";
      try { await armHelper(executable, stage); state = "launched"; }
      catch (error) { state = "prepared"; throw error; }
    },
    async discard() {
      if (state !== "prepared") return;
      state = "discarded";
      await removeStage(stage, directoryId(stageStat));
    }
  };
}

async function removeStage(path, expected) {
  const stat = await checkPath(path, "dir", { owned: true });
  if (directoryId(stat) !== expected || !basename(path).startsWith(STAGE)) fail("The staging directory changed; no files were removed.");
  await fs.rm(path, { recursive: true, force: true });
}

function armHelper(executable, stage, kind) {
  return new Promise((accept, reject) => {
    const env = { ...cleanEnvironment(), ELECTRON_RUN_AS_NODE: "1" };
    if (process.platform === "linux") env.LD_LIBRARY_PATH = dirname(executable);
    const child = spawn(executable, [join(stage, "helper.cjs"), stage, ...(kind ? [kind] : [])], { cwd: stage, detached: true,
      stdio: ["ignore", "ignore", "ignore", "ipc"], env });
    const timer = setTimeout(() => failure(new Error("The detached desktop update helper did not start.")), 8000);
    function failure(error) { clearTimeout(timer); child.kill(); reject(error); }
    child.on("error", failure);
    child.once("exit", () => failure(new Error("The detached desktop update helper exited before it was ready.")));
    child.once("message", message => {
      if (message !== "omni-posix-update-ready") return failure(new Error("The detached desktop update helper could not validate the staged installation."));
      clearTimeout(timer);
      child.removeAllListeners("exit");
      child.disconnect();
      child.unref();
      accept();
    });
  });
}

async function waitForExit(pid) {
  const deadline = Date.now() + 180_000;
  while (Date.now() < deadline) {
    try { process.kill(pid, 0); }
    catch (error) { if (error.code === "ESRCH") return; if (error.code !== "EPERM") throw error; }
    await delay(150);
  }
  fail("Update cancelled: the original desktop process did not exit normally.");
}

async function relaunch(path, mode, portableUpdateRestored = false, productName) {
  const product = updateProduct(productName);
  const notice = portableUpdateRestored === true ? ["--omni-portable-update-restored"] : [];
  if (mode === "mac") {
    await runNative("/usr/bin/open", ["-n", "-a", path, ...(notice.length ? ["--args", ...notice] : [])]);
    return;
  }
  const original = mode === "linux-appimage" ? path : join(path, product.linuxExe);
  await new Promise((accept, reject) => {
    const child = spawn(original, notice, { cwd: dirname(path), env: cleanEnvironment(), detached: true, stdio: "ignore" });
    child.once("error", reject);
    // Once the new process starts it may have written user data. No silent
    // downgrade is safe, even if that process subsequently fails to start UI.
    child.once("spawn", () => { child.unref(); accept(); });
  });
}

async function readPlan(stage, host) {
  const stat = await checkPath(stage, "dir", { owned: true });
  if ((stat.mode & 0o777n) !== 0o700n || !basename(stage).startsWith(STAGE)) fail("The desktop update stage is not private.");
  const manifest = join(stage, "plan.json");
  const info = await checkPath(manifest, "file", { owned: true, singleLink: true });
  if (info.size > 16_384n) fail("Invalid desktop update plan size.");
  const plan = JSON.parse(await fs.readFile(manifest, "utf8"));
  updateProduct(plan.productName);
  checkMode(plan.mode, host.platform ?? process.platform);
  checkVersionArch(plan.version, plan.arch);
  if (plan.stageId !== directoryId(stat) || !Number.isSafeInteger(plan.parentPid) || plan.parentPid <= 1 ||
      typeof plan.target !== "string" || dirname(plan.target) !== dirname(stage) || plan.target === stage ||
      typeof plan.originalId !== "string" || typeof plan.candidateId !== "string" || typeof plan.executableId !== "string") {
    fail("The desktop update stage does not own this installation.");
  }
  return plan;
}

async function report(stage, state, error) {
  await fs.writeFile(join(stage, "result.json"), `${JSON.stringify({ state, ...(error ? { error: String(error.message ?? error) } : {}) })}\n`, { mode: 0o600, flag: "wx" }).catch(() => {});
}

async function syncPath(path) {
  const handle = await fs.open(path, constants.O_RDONLY | constants.O_NOFOLLOW);
  try { await handle.sync(); } finally { await handle.close(); }
}

async function durablePortableWrite(path, bytes) {
  const file = await fs.open(path, "wx", 0o600);
  try { await file.writeFile(bytes); await file.sync(); } finally { await file.close(); }
}

async function digestFile(path, sync = false) {
  const before = await checkPath(path, "file"), file = await fs.open(path, constants.O_RDONLY | constants.O_NOFOLLOW);
  try {
    if (id(await file.stat({ bigint: true })) !== id(before)) fail("A sealed portable file changed before opening.");
    const hash = createHash("sha256");
    for await (const bytes of file.createReadStream({ autoClose: false })) hash.update(bytes);
    if (id(await file.stat({ bigint: true })) !== id(before) || id(await lstat(path)) !== id(before)) fail("A sealed portable file changed during verification.");
    if (sync) await file.sync();
    return { sha256: hash.digest("hex"), bytes: Number(before.size), mode: Number(before.mode & 0o777n) };
  } finally { await file.close(); }
}

async function verifyPortableSeal(directory, seal, platform, sync = false, legacy = false, productName) {
  const product = updateProduct(productName), files = seal?.runtime?.files, prefix = platform === "darwin" ? `${product.productName}.app/` : "";
  if (!Array.isArray(files) || !files.length || files.length > 100_000 || seal.runtime.platform !== platform ||
      seal.runtime.executable !== (platform === "darwin" ? `${prefix}Contents/MacOS/${product.productName}` : product.linuxExe) ||
      !SHA256.test(seal.receiptSha256)) fail("Invalid portable file receipt.");
  const expected = new Map();
  for (const file of files) {
    const name = typeof file.path === "string" && file.path.startsWith(prefix) ? file.path.slice(prefix.length) : "";
    if (!name || name.startsWith("/") || name.includes("\\") || name.split("/").some(part => !part || part === "." || part === "..") ||
        expected.has(name) || legacy && PORTABLE_EXCLUDED.has(name.split("/")[0]) ||
        !Number.isSafeInteger(file.bytes) || file.bytes < 0 || !SHA256.test(file.sha256)) fail("Invalid portable file descriptor.");
    expected.set(name, file);
  }
  const runtimeReceipt = platform === "darwin" ? "Contents/Resources/portable-runtime.json" : "resources/tools/portable-runtime.json";
  if (expected.get(runtimeReceipt)?.sha256 !== seal.receiptSha256) fail("The release receipt is absent from the sealed inventory.");
  const visit = async (path, base) => {
    await checkPath(path, "dir", { owned: true });
    for (const leaf of await fs.readdir(path)) {
      if (!base && legacy && PORTABLE_EXCLUDED.has(leaf)) continue;
      const relativePath = base ? `${base}/${leaf}` : leaf, child = join(path, leaf);
      const info = await lstat(child);
      if (info.isDirectory()) { await visit(child, relativePath); continue; }
      const wanted = expected.get(relativePath);
      if (!wanted) fail("The portable runtime contains an unsealed file.");
      if (info.isSymbolicLink()) {
        const link = await fs.readlink(child);
        if (wanted.kind !== "symlink" || isAbsolute(link) || !inside(directory, await fs.realpath(child)) ||
            Buffer.byteLength(link) !== wanted.bytes || createHash("sha256").update(link).digest("hex") !== wanted.sha256) fail("A portable runtime link changed before publication.");
      } else {
        const got = await digestFile(child, sync);
        if (wanted.kind !== undefined || got.sha256 !== wanted.sha256 || got.bytes !== wanted.bytes || got.mode !== wanted.mode) fail("A portable runtime file changed before publication.");
      }
      expected.delete(relativePath);
    }
    if (sync) await syncPath(path);
  };
  await visit(directory, "");
  if (expected.size) fail("A portable runtime file is missing before publication.");
}

function portableRuntimeLocations(root, platform, seal, incoming, productName) {
  const product = updateProduct(productName);
  if (platform === "darwin") return join(root, incoming ?? `${product.productName}.app`);
  if (seal.slot === null) return root;
  if (typeof seal.slot !== "string" || !seal.slot.startsWith("slot-") || !PORTABLE_UUID.test(seal.slot.slice(5))) fail("Invalid portable runtime slot.");
  return join(root, PORTABLE_CONTROL, seal.slot);
}

function linuxLauncherForSlot(slot, productName) {
  const product = updateProduct(productName);
  if (typeof slot !== "string" || !slot.startsWith("slot-") || !PORTABLE_UUID.test(slot.slice(5))) fail("Invalid portable launcher slot.");
  return '#!/bin/sh\nset -eu\nlauncher=$(/usr/bin/readlink -f -- "$0")\n' +
    'exec "${launcher%/*}/' + PORTABLE_CONTROL + '/' + slot + '/' + product.linuxExe + '" "$@"\n';
}

async function portableWriter(control, workspaceId) {
  const path = join(control, "writer.json");
  const before = await lstat(path).catch(error => error.code === "ENOENT" ? null : Promise.reject(error));
  if (before) {
    if (!before.isFile() || before.size > 4096n || before.uid !== BigInt(uid()) || (before.mode & 0o077n) !== 0n) fail("Unsafe portable update lock.");
    const lock = JSON.parse(await fs.readFile(path, "utf8"));
    if (lock.workspaceId !== workspaceId || !Number.isSafeInteger(lock.pid) || lock.pid <= 1) fail("Invalid portable update lock.");
    try { process.kill(lock.pid, 0); fail("An existing portable update is already running."); }
    catch (error) { if (error.code !== "ESRCH") throw error; }
    if (id(await lstat(path)) !== id(before)) fail("The portable update lock changed.");
    await fs.unlink(path);
  }
  const pending = join(control, `.writer-${randomUUID()}.next`);
  await durablePortableWrite(pending, JSON.stringify({ pid: process.pid, workspaceId }));
  // Exclusive publish without making incomplete JSON visible at the boot lock
  // path. If we crash just after link, both names own the same complete inode.
  try { await fs.link(pending, path); } finally { await fs.unlink(pending).catch(() => {}); }
  const identity = id(await lstat(path));
  await syncPath(control);
  return async () => {
    if (id(await lstat(path)) !== identity) fail("The portable update no longer owns its writer lock.");
    await fs.unlink(path);
    await syncPath(control);
  };
}

async function preparePortableRuntimeExchange(input, host = {}) {
  const product = updateProduct(input.productName), { transition } = input, root = await canonical(input.root), platform = transition.platform;
  checkMode(platform === "darwin" ? "mac" : "linux-portable", host.platform ?? process.platform);
  const control = join(root, PORTABLE_CONTROL), rootStat = await checkPath(root, "dir", { owned: true });
  const controlStat = await checkPath(control, "dir", { owned: true });
  if (controlStat.dev !== rootStat.dev || (controlStat.mode & 0o777n) !== 0o700n ||
      !PORTABLE_UUID.test(transition.workspaceId) || !SHA256.test(transition.manifestSha256) ||
      !Number.isSafeInteger(input.parentPid) || input.parentPid <= 1 ||
      platform === "darwin" && !/^\.omni-next-[a-f0-9-]+\.app$/u.test(input.incoming)) fail("The portable update does not own this workspace.");
  const candidate = portableRuntimeLocations(root, platform, transition.replacement, input.incoming, product.productName);
  const candidateStat = await checkPath(candidate, "dir", { owned: true });
  const active = platform === "darwin" ? join(root, `${product.productName}.app`) : join(root, product.linuxExe);
  const activeStat = await checkPath(active, platform === "darwin" ? "dir" : "file", { owned: true });
  if (candidateStat.dev !== rootStat.dev || activeStat.dev !== rootStat.dev) fail("Portable in-place updates require one filesystem.");
  const stage = await fs.mkdtemp(join(control, PORTABLE_TX)), owner = directoryId(await lstat(stage));
  const remove = async () => { if (directoryId(await checkPath(stage, "dir", { owned: true })) === owner) await fs.rm(stage, { recursive: true, force: true }); };
  try {
    if (platform === "darwin") {
      await checkPath(input.nativeExchange, "file", { executable: true });
      await fs.copyFile(input.nativeExchange, join(stage, "exchange"), constants.COPYFILE_EXCL);
      await fs.chmod(join(stage, "exchange"), 0o700);
    } else {
      await checkPath("/usr/bin/readlink", "file", { executable: true });
      if (input.launcher !== linuxLauncherForSlot(transition.replacement.slot, product.productName)) fail("The portable launcher is not bound to the verified slot.");
      await durablePortableWrite(join(stage, "launcher.next"), input.launcher);
      await fs.chmod(join(stage, "launcher.next"), 0o755);
      await syncPath(join(stage, "launcher.next"));
      await fs.copyFile(active, join(stage, "launcher.previous"), constants.COPYFILE_EXCL);
      await syncPath(join(stage, "launcher.previous"));
    }
    const deviceRoot = await canonical(input.deviceDataRoot), device = await checkPath(deviceRoot, "dir", { owned: true });
    if (deviceRoot === root || inside(root, deviceRoot) || inside(deviceRoot, root) || !SHA256.test(input.locationSha256) ||
        basename(deviceRoot) !== input.locationSha256 || basename(dirname(deviceRoot)) !== transition.workspaceId ||
        basename(dirname(dirname(deviceRoot))) !== "portable-devices") fail("The portable update authority does not belong to this device location.");
    const plan = { platform, productName: product.productName, root, rootId: directoryId(rootStat), stageId: owner, activeId: directoryId(activeStat),
      candidateId: directoryId(candidateStat), incoming: input.incoming ?? null, parentPid: input.parentPid, transition,
      deviceRoot, deviceId: directoryId(device), locationSha256: input.locationSha256, previousJournalSha256: input.previousJournalSha256 ?? null,
      nextLauncherId: platform === "linux" ? directoryId(await lstat(join(stage, "launcher.next"))) : null,
      previousLauncher: platform === "linux" ? await digestFile(join(stage, "launcher.previous")) : null };
    await durablePortableWrite(join(stage, "plan.json"), JSON.stringify(plan));
    await fs.copyFile(input.helperPath, join(stage, "helper.cjs"), constants.COPYFILE_EXCL);
  } catch (error) { await remove().catch(() => {}); throw error; }
  let launched = false;
  return {
    async launch() { await armHelper(input.executable, stage, "portable"); launched = true; },
    async discard() { if (!launched) await remove(); }
  };
}

async function authorizePortableTransition(control, plan, text) {
  const { deviceRoot, transition, locationSha256, previousJournalSha256 } = plan;
  if (deviceRoot === plan.root || inside(plan.root, deviceRoot) || inside(deviceRoot, plan.root) ||
      basename(deviceRoot) !== locationSha256 || basename(dirname(deviceRoot)) !== transition.workspaceId ||
      basename(dirname(dirname(deviceRoot))) !== "portable-devices" ||
      directoryId(await checkPath(deviceRoot, "dir", { owned: true })) !== plan.deviceId) fail("The portable update device authority changed.");
  const path = join(deviceRoot, "portable-runtime-authority.json");
  if (previousJournalSha256 !== null) {
    const previous = await digestFile(join(control, "transition.json"));
    const oldInfo = await checkPath(path, "file", { owned: true, singleLink: true });
    if (oldInfo.size > 4096n || previous.sha256 !== previousJournalSha256) fail("The previous portable runtime authority changed.");
    const old = JSON.parse(await fs.readFile(path, "utf8"));
    if (old.format !== "omni-portable-runtime-authority" || old.workspaceId !== transition.workspaceId ||
        old.manifestSha256 !== transition.manifestSha256 || old.locationSha256 !== locationSha256 ||
        !Array.isArray(old.transitionSha256s) || !old.transitionSha256s.includes(previousJournalSha256)) fail("The previous portable runtime is no longer authorized.");
  }
  const authority = { format: "omni-portable-runtime-authority", version: 1, workspaceId: transition.workspaceId,
    manifestSha256: transition.manifestSha256, locationSha256, transitionSha256s: [
      ...(previousJournalSha256 ? [previousJournalSha256] : []), createHash("sha256").update(text).digest("hex")
    ] };
  const next = join(deviceRoot, `.runtime-authority-${randomUUID()}.next`);
  await durablePortableWrite(next, JSON.stringify(authority));
  await fs.rename(next, path);
  await syncPath(deviceRoot);
}

async function runPortableRuntimeExchange(path, host = {}) {
  const stage = await canonical(path), control = dirname(stage), root = dirname(control);
  const stageStat = await checkPath(stage, "dir", { owned: true });
  const info = await checkPath(join(stage, "plan.json"), "file", { owned: true, singleLink: true });
  if (!basename(stage).startsWith(PORTABLE_TX) || basename(control) !== PORTABLE_CONTROL || info.size > 32n * 1024n * 1024n) fail("Invalid private portable update staging.");
  const plan = JSON.parse(await fs.readFile(join(stage, "plan.json"), "utf8")), transition = plan.transition, platform = transition.platform;
  const product = updateProduct(plan.productName);
  checkMode(platform === "darwin" ? "mac" : "linux-portable", host.platform ?? process.platform);
  if (root !== plan.root || plan.stageId !== directoryId(stageStat) || !PORTABLE_UUID.test(transition.workspaceId) ||
      !SHA256.test(transition.manifestSha256) || platform === "darwin" && !/^\.omni-next-[a-f0-9-]+\.app$/u.test(plan.incoming)) fail("Invalid portable update handoff identity.");
  const releaseWriter = await portableWriter(control, transition.workspaceId);
  const active = platform === "darwin" ? join(root, `${product.productName}.app`) : join(root, product.linuxExe);
  const oldRuntime = portableRuntimeLocations(root, platform, transition.previous, undefined, product.productName);
  const incoming = portableRuntimeLocations(root, platform, transition.replacement, plan.incoming, product.productName);
  const start = host.relaunch ?? ((path, mode, restored) => relaunch(path, mode, restored, product.productName)), mode = platform === "darwin" ? "mac" : "linux-portable";
  const exchange = (oldInode, newInode) => (host.run ?? runNative)(join(stage, "exchange"),
    [root, basename(active), basename(incoming), ...plan.rootId.split(":"), oldInode, newInode]);
  const activeId = () => lstat(active).then(directoryId);
  const replacementId = platform === "darwin" ? plan.candidateId : plan.nextLauncherId;
  const verifyOriginal = async expectedActiveId => {
    if (directoryId(await checkPath(root, "dir", { owned: true })) !== plan.rootId ||
        await activeId() !== expectedActiveId) fail("The exact original portable launch target could not be proved.");
    const markerPath = join(root, "omni-portable.json");
    const markerInfo = await checkPath(markerPath, "file", { owned: true, singleLink: true });
    if (markerInfo.size > 4096n) fail("The portable cargo marker changed.");
    const marker = JSON.parse(await fs.readFile(markerPath, "utf8"));
    if (marker.id !== transition.workspaceId || marker.manifestSha256 !== transition.manifestSha256 ||
        (await digestFile(join(root, "portable-workspace.json"))).sha256 !== transition.manifestSha256) fail("The portable cargo seal changed before launch.");
    await verifyPortableSeal(oldRuntime, transition.previous, platform, false, platform === "linux" && transition.previous.slot === null, product.productName);
    if (platform === "linux" && JSON.stringify(await digestFile(active)) !== JSON.stringify(plan.previousLauncher)) {
      fail("The original portable launcher bytes changed.");
    }
  };
  const verifyOriginalAuthority = async () => {
    if (!transition.previous.release) return; // The original cargo manifest is this generation's authority.
    const journal = (await digestFile(join(control, "transition.json"))).sha256;
    if (journal !== plan.previousJournalSha256 && journal !== createHash("sha256").update(JSON.stringify(transition)).digest("hex")) {
      fail("The recovered portable runtime no longer has its exact transition journal.");
    }
    const authorityPath = join(plan.deviceRoot, "portable-runtime-authority.json");
    const authorityInfo = await checkPath(authorityPath, "file", { owned: true, singleLink: true });
    if (directoryId(await checkPath(plan.deviceRoot, "dir", { owned: true })) !== plan.deviceId ||
        authorityInfo.size > 4096n || (authorityInfo.mode & 0o077n) !== 0n) fail("The portable runtime authority changed during recovery.");
    const authority = JSON.parse(await fs.readFile(authorityPath, "utf8"));
    if (authority.format !== "omni-portable-runtime-authority" || authority.version !== 1 || authority.workspaceId !== transition.workspaceId ||
        authority.manifestSha256 !== transition.manifestSha256 || authority.locationSha256 !== plan.locationSha256 ||
        !Array.isArray(authority.transitionSha256s) || !authority.transitionSha256s.includes(journal)) fail("The original portable runtime is not authorized for relaunch.");
  };
  let publication = false, parentExited = false, failed = false, failure, reopenOriginal = false;
  try {
    await host.ready?.();
    await (host.waitForExit ?? waitForExit)(plan.parentPid);
    parentExited = true;
    if (directoryId(await lstat(incoming)) !== plan.candidateId) fail("The portable workspace changed after staging.");
    await verifyOriginal(plan.activeId);
    await verifyPortableSeal(incoming, transition.replacement, platform, true, false, product.productName);
    if (platform === "linux") {
      const candidateLauncher = await digestFile(join(stage, "launcher.next"), true);
      if (candidateLauncher.sha256 !== createHash("sha256").update(linuxLauncherForSlot(transition.replacement.slot, product.productName)).digest("hex") ||
          candidateLauncher.mode !== 0o755 || directoryId(await lstat(join(stage, "launcher.next"))) !== plan.nextLauncherId) {
        fail("The portable launcher changed before publication.");
      }
    }
    const journal = join(stage, "transition.next"), text = JSON.stringify(transition);
    await durablePortableWrite(journal, text);
    // Admit both journal hashes before the workspace journal can change,
    // so a crash between volumes still has an independently authorized boot.
    await authorizePortableTransition(control, plan, text);
    await fs.rename(journal, join(control, "transition.json"));
    await syncPath(control);
    await syncPath(root);
    publication = true;
    if (platform === "darwin") await exchange(plan.activeId.split(":")[1], plan.candidateId.split(":")[1]);
    else await (host.rename ?? fs.rename)(join(stage, "launcher.next"), active);
    if (await activeId() !== replacementId) fail("The portable launch target did not switch.");
    await syncPath(root);
  } catch (error) {
    failed = true; failure = error;
    if (parentExited) {
      try {
        let originalId = plan.activeId;
        // A failed caller may already have switched the target. Restore only
        // the recognized replacement, while new boots are still fenced.
        if (publication && await activeId() === replacementId) {
          if (platform === "darwin" && directoryId(await lstat(incoming)) === plan.activeId) {
            await exchange(plan.candidateId.split(":")[1], plan.activeId.split(":")[1]);
          } else if (platform === "linux" && JSON.stringify(await digestFile(join(stage, "launcher.previous"))) === JSON.stringify(plan.previousLauncher)) {
            originalId = directoryId(await lstat(join(stage, "launcher.previous")));
            await fs.rename(join(stage, "launcher.previous"), active);
          } else fail("The exact previous launch target could not be proved.");
          await syncPath(root);
        }
        await verifyOriginal(originalId);
        await verifyOriginalAuthority();
        reopenOriginal = true;
      } catch (rollbackError) { await report(stage, "sealed-recovery-required", rollbackError); }
    }
  } finally {
    try { await releaseWriter(); }
    catch (error) { await report(stage, "writer-release-failed", error); throw error; }
  }
  // No rollback after releasing the writer: the new runtime may write data.
  if (failed) {
    if (reopenOriginal) {
      try {
        await start(platform === "darwin" ? active : root, mode, true);
        await report(stage, "original-relaunch-requested", failure);
      } catch (error) { await report(stage, "original-relaunch-failed", error); }
    } else await report(stage, "not-installed", failure);
    throw failure;
  }
  await start(platform === "darwin" ? active : root, mode);
  await report(stage, "relaunch-requested");
}

async function runPosixUpdate(path, host = {}) {
  const stage = await canonical(path), plan = await readPlan(stage, host);
  const product = updateProduct(plan.productName);
  const lock = await fs.open(join(stage, "running"), "wx", 0o600);
  await lock.close();
  const { target, mode, parentPid, arch } = plan, isImage = mode === "linux-appimage";
  const candidate = candidatePath(stage, mode), previous = join(stage, "previous");
  let backup, replaced = false, replacementId;
  const start = host.relaunch ?? ((path, mode) => relaunch(path, mode, false, product.productName));
  try {
    await host.ready?.();
    await (host.waitForExit ?? waitForExit)(parentPid);
    await readPlan(stage, host);
    const candidateStat = await lstat(candidate);
    if (directoryId(await lstat(dirname(target))) !== plan.parentId || id(await lstat(target)) !== plan.originalId ||
        id(candidateStat) !== plan.candidateId || (!isImage && id(await lstat(plan.executable)) !== plan.executableId)) {
      fail("The staged package or installed application changed; the original was not replaced.");
    }
    if (isImage) await checkElf(candidate, arch, true);
    else if (mode === "mac") await checkMacCandidate(candidate, plan, host, plan.checks?.team);
    else await checkLinuxProduct(candidate, arch, plan.version, false, product.productName);
    // A hard-link keeps the old AppImage while the single rename atomically
    // switches the public path. Nonempty bundles and hardlink-free removable
    // filesystems require a recoverable rename pair instead.
    if (isImage) {
      try { await (host.link ?? fs.link)(target, previous); backup = "link"; }
      catch (error) { if (!["ENOTSUP", "EOPNOTSUPP", "EPERM"].includes(error.code)) throw error; }
    }
    if (!backup) { await fs.rename(target, previous); backup = "move"; }
    await fs.rename(candidate, target);
    replaced = true;
    replacementId = directoryId(candidateStat);
    await start(target, mode);
    await report(stage, "relaunch-requested");
  } catch (error) {
    if (backup) {
      try {
        const targetNow = await lstat(target).catch(fault => { if (fault.code !== "ENOENT") throw fault; });
        if (replaced && (!targetNow || directoryId(targetNow) !== replacementId) || !replaced && backup === "move" && targetNow) {
          fail("The installation path changed during rollback; its recovery copy has been kept.");
        }
        if (isImage && (replaced || backup === "move")) await fs.rename(previous, target);
        if (!isImage) {
          if (replaced) await fs.rename(target, candidate);
          await fs.rename(previous, target);
        }
        await start(target, mode).catch(() => {});
      } catch (rollbackError) {
        await report(stage, "rollback-required", rollbackError);
        throw new Error("The desktop update did not complete; the original package is retained beside it for recovery.", { cause: rollbackError });
      }
    }
    await report(stage, "not-installed", error);
    throw error;
  }
}

module.exports = { preparePosixUpdate, inspectPortableRuntimeRecovery, stagePortableWorkspaceRuntime, preparePortableRuntimeExchange, runPortableRuntimeExchange, runPosixUpdate, relaunchPosix: relaunch };

if (require.main === module) {
  const path = process.argv[2];
  const portable = process.argv[3] === "portable";
  if (!process.send || !path || process.argv.length !== (portable ? 4 : 3)) process.exitCode = 2;
  else (portable ? runPortableRuntimeExchange : runPosixUpdate)(path, { ready: () => new Promise((accept, reject) => {
    process.send("omni-posix-update-ready", error => error ? reject(error) : accept());
  }) }).catch(() => { process.exitCode = 1; });
}
