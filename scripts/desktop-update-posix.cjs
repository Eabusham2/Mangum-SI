"use strict";

const { execFile, spawn } = require("node:child_process");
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
const PRODUCT = "Omni AGI Studio";
const LINUX_EXE = "omni-agi-studio";
const APP_ID = "ai.omniagi.studio";
const MAX_BYTES = 8n * 1024n ** 3n;
const LINUX_TOP = new Set([LINUX_EXE, "LICENSE", "LICENSE.electron.txt", "LICENSES.chromium.html", "chrome-sandbox", "chrome_crashpad_handler",
  "chrome_100_percent.pak", "chrome_200_percent.pak", "icudtl.dat", "libEGL.so", "libGLESv2.so", "libffmpeg.so", "libvk_swiftshader.so",
  "libvulkan.so.1", "locales", "resources", "resources.pak", "snapshot_blob.bin", "v8_context_snapshot.bin", "vk_swiftshader_icd.json"]);
const LINUX_RESOURCES = new Set(["app.asar", "app.asar.unpacked", "app-update.yml", "catalog", "engine", "engine-runtime", "licenses", "tools", "desktop-update-posix.cjs", "desktop-update"]);

function fail(message) { throw new Error(message); }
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

async function runNative(executable, args, { scratch } = {}) {
  const env = cleanEnvironment();
  // Avoid ambient command configuration and unbounded native process output.
  delete env.TAR_OPTIONS; delete env.ZIPINFO; delete env.UNZIP;
  env.LC_ALL = "C";
  if (scratch) env.TMPDIR = scratch;
  return exec(executable, args, { env, cwd: scratch || "/", maxBuffer: 1024 * 1024, timeout: 180_000 });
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

async function macBundleIdentity(bundle, run) {
  const info = join(bundle, "Contents", "Info.plist"), executable = join(bundle, "Contents", "MacOS", PRODUCT);
  await checkPath(info, "file"); await checkPath(executable, "file", { executable: true });
  if (!(inside(bundle, await fs.realpath(info))) || !(inside(bundle, await fs.realpath(executable)))) fail("The macOS bundle redirects its executable or identity outside itself.");
  const from = async field => (await run("/usr/bin/plutil", ["-extract", field, "raw", "-o", "-", info])).stdout.trim();
  const [identifier, appExecutable, version] = await Promise.all([from("CFBundleIdentifier"), from("CFBundleExecutable"), from("CFBundleShortVersionString")]);
  if (identifier !== APP_ID || appExecutable !== PRODUCT) fail("The macOS bundle is not the Omni AGI Studio application.");
  return { executable, version };
}

async function macSigningTeam(bundle, run, installed = false) {
  let result;
  try { result = await run("/usr/bin/codesign", ["--display", "--verbose=4", bundle]); }
  catch (error) {
    if (installed && /not signed at all/u.test(String(error.stderr))) return null;
    throw error;
  }
  const display = `${result.stdout}\n${result.stderr}`;
  const identifier = /^Identifier=(.*)$/mu.exec(display)?.[1];
  const team = /^TeamIdentifier=([A-Z0-9]{10})$/mu.exec(display)?.[1] ?? null;
  if ((!installed || team) && identifier !== APP_ID) fail("The macOS code signature does not identify Omni AGI Studio.");
  if (installed && team) await run("/usr/bin/codesign", ["--verify", "--strict", bundle]);
  return team;
}

async function checkMacCandidate(candidate, input, host, installedTeam) {
  const run = host.run ?? runNative;
  const { executable, version } = await macBundleIdentity(candidate, run);
  if (version !== input.version) fail("The staged macOS bundle version differs from the update version.");
  await run("/usr/bin/lipo", ["-verify_arch", input.arch === "x64" ? "x86_64" : "arm64", executable]);
  await run("/usr/bin/codesign", ["--verify", "--deep", "--strict", candidate]);
  const team = await macSigningTeam(candidate, run);
  if (!team || (installedTeam && team !== installedTeam)) fail("The staged macOS bundle lacks the expected Apple signing team. Install it manually after verifying the publisher.");
  try {
    const status = await run("/usr/sbin/spctl", ["--status"]);
    if (!/^assessments enabled\s*$/mu.test(`${status.stdout}\n${status.stderr}`)) fail("Gatekeeper assessment is not enabled.");
    const result = await run("/usr/sbin/spctl", ["--assess", "--type", "execute", "--verbose=4", candidate]);
    if (!/^source=Notarized Developer ID\s*$/mu.test(`${result.stdout}\n${result.stderr}`)) fail("Gatekeeper did not identify a notarized Developer ID application.");
  } catch (error) { throw new Error("Gatekeeper did not accept a notarized macOS update. Use the manual installation instructions.", { cause: error }); }
}

async function stageMac(input, host, archive, stage, target) {
  const run = host.run ?? runNative;
  await macBundleIdentity(target, run);
  const team = await macSigningTeam(target, run, true);
  const { stdout } = await run("/usr/bin/zipinfo", ["-t", archive]);
  const expanded = /\b([0-9]+) bytes uncompressed\b/u.exec(stdout)?.[1];
  if (!expanded) fail("The macOS archive does not report a bounded extracted size.");
  await checkSpace(stage, BigInt(expanded));
  const extracted = join(stage, "extracted");
  await fs.mkdir(extracted, { mode: 0o700 });
  // ditto preserves the signed Apple bundle structure. Constrain all extractor
  // writes to the disposable stage, even for malformed archive paths/links.
  const profile = '(version 1)(allow default)(deny file-write*)(allow file-write* (subpath (param "OMNI_UPDATE_ROOT")))';
  await run("/usr/bin/sandbox-exec", ["-D", `OMNI_UPDATE_ROOT=${stage}`, "-p", profile, "/usr/bin/ditto", "-x", "-k", archive, extracted], { scratch: stage });
  const entries = await fs.readdir(extracted);
  const bundle = join(extracted, `${PRODUCT}.app`);
  if (!entries.includes(`${PRODUCT}.app`) || entries.some(name => ![`${PRODUCT}.app`, "__MACOSX"].includes(name))) fail("The macOS archive must contain just one Omni AGI Studio application bundle.");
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

async function checkLinuxProduct(target, arch, version) {
  const resources = join(target, "resources"), executable = join(target, LINUX_EXE);
  await checkPath(resources, "dir", { owned: true });
  if ((await fs.readdir(target)).some(name => !LINUX_TOP.has(name)) ||
      (await fs.readdir(resources)).some(name => !LINUX_RESOURCES.has(name))) fail("The Linux application folder contains unexpected files; only a dedicated release folder can be replaced.");
  await checkPath(executable, "file", { executable: true });
  await checkElf(executable, arch);
  const identity = await asarIdentity(join(resources, "app.asar"));
  if (identity.name !== LINUX_EXE || !STABLE.test(identity.version) || (version !== undefined && identity.version !== version)) fail("The Linux archive package identity or version does not match the desktop update.");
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

async function unpackLinuxArchive(archive, candidate, expectedRoot) {
  await fs.mkdir(candidate, { mode: 0o755 });
  const { bsize, bavail } = await fs.statfs(candidate, { bigint: true });
  const budget = bsize * bavail < MAX_BYTES ? bsize * bavail : MAX_BYTES;
  const source = createReadStream(archive, { flags: constants.O_RDONLY | constants.O_NOFOLLOW });
  const inflated = createGunzip();
  source.on("error", error => inflated.destroy(error));
  source.pipe(inflated);
  const chunks = inflated[Symbol.asyncIterator]();
  let buffer = Buffer.alloc(0), expanded = 0n;
  async function take(bytes) {
    const result = Buffer.allocUnsafe(bytes);
    for (let done = 0; done < bytes;) {
      if (!buffer.length) {
        const next = await chunks.next();
        if (next.done) fail("The Linux tar.gz ended before its closing blocks.");
        buffer = next.value;
      }
      const count = Math.min(bytes - done, buffer.length);
      buffer.copy(result, done, 0, count);
      buffer = buffer.subarray(count);
      done += count;
    }
    return result;
  }
  const entries = new Set(), links = [];
  let extended = null, count = 0;
  try {
    for (;;) {
      const header = await take(512);
      if (header.every(byte => byte === 0)) {
        if (extended || (await take(512)).some(byte => byte !== 0)) fail("The Linux tar.gz is missing a complete ending.");
        let trailing = buffer.length;
        if (buffer.some(byte => byte !== 0)) fail("The Linux tar.gz has data after its ending.");
        for (let entry = await chunks.next(); !entry.done; entry = await chunks.next()) {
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
      if (type === "5") await fs.mkdir(destination, { recursive: true, mode: 0o755 });
      else if (type === "0") {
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
        await take((512 - size % 512) % 512);
      } else if (type === "2" || type === "1") {
        if (!link || isAbsolute(link) || /[\\\x00-\x1f\x7f]/u.test(link) ||
            (type === "2" && !inside(candidate, resolve(dirname(destination), link)))) fail("The Linux archive contains an escaping package link.");
        links.push({ destination, target: type === "1" ? join(candidate, tarArchivePath(link, expectedRoot)) : link, hard: type === "1" });
      } else fail("The Linux tar.gz contains an unsupported special entry.");
    }
    // No archive-created symlink exists during any file write. Hardlinks can
    // only refer to the already-extracted regular files in this private tree.
    for (const link of links.filter(entry => entry.hard)) {
      await checkPath(link.target, "file");
      await fs.mkdir(dirname(link.destination), { recursive: true, mode: 0o755 });
      await fs.link(link.target, link.destination);
    }
    for (const link of links.filter(entry => !entry.hard)) {
      await fs.mkdir(dirname(link.destination), { recursive: true, mode: 0o755 });
      await fs.symlink(link.target, link.destination);
    }
  } finally { source.destroy(); inflated.destroy(); }
}

async function stageLinux(input, host, archive, stage, target) {
  await checkLinuxProduct(target, input.arch);
  await checkTree(target);
  const folder = `${PRODUCT}-${input.version}-Linux-${input.arch}`;
  const candidate = join(stage, "candidate");
  await unpackLinuxArchive(archive, candidate, folder);
  await checkTree(candidate);
  await checkLinuxProduct(candidate, input.arch, input.version);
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
  const executable = await canonical(input.executable);
  const executableStat = await checkPath(executable, "file", { executable: true });
  if (input.mode === "linux-appimage") {
    const dir = host.appDir ?? process.env.APPDIR;
    const mounted = dir ? await fs.realpath(dir) : "";
    if (!mounted || !/^(?:\.mount_.+|appimage_extracted_[a-f0-9]{32})$/u.test(basename(mounted)) ||
        basename(executable) !== LINUX_EXE || !inside(mounted, executable)) fail("The running executable is not in the current AppImage mount.");
    const target = await canonical(input.appImage);
    const suffix = input.arch === "x64" ? "x86_64" : "arm64";
    if (!new RegExp(`^Omni[ .]AGI[ .]Studio-[0-9]+\\.[0-9]+\\.[0-9]+-Linux-${suffix}\\.AppImage$`, "u").test(basename(target)) || !await checkLinuxManagedPath(target, host)) {
      fail("This AppImage is not an identified, user-managed Omni AGI release file; update it manually.");
    }
    return { target, executable, executableStat };
  }
  if (input.mode === "mac") {
    const target = dirname(dirname(dirname(executable)));
    if (!basename(target).endsWith(".app") || executable !== join(target, "Contents", "MacOS", PRODUCT) || target.startsWith("/Volumes/") || target.includes("/AppTranslocation/")) {
      fail("Open the installed Omni AGI Studio app, not a mounted or translocated copy, to apply an update.");
    }
    return { target, executable, executableStat };
  }
  const target = dirname(executable);
  const portableName = /^Omni[ .]AGI[ .]Studio-[0-9]+\.[0-9]+\.[0-9]+-Linux-(?:x64|arm64)$/u;
  if (!portableName.test(basename(target)) || basename(executable) !== LINUX_EXE || !await checkLinuxManagedPath(target, host)) {
    fail("Only a dedicated, user-managed Omni AGI tar.gz release folder can be replaced here; use your package manager or update manually.");
  }
  return { target, executable, executableStat };
}

async function checkSpace(path, bytes) {
  if (bytes <= 0n || bytes > MAX_BYTES) fail("The desktop package is empty or too large for in-app installation.");
  const { bavail, bsize } = await fs.statfs(path, { bigint: true });
  if (bavail * bsize < bytes) fail("There is not enough free space beside the running application to stage this update.");
}

async function preparePosixUpdate(input, host = {}) {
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
      executable, executableId: id(executableStat), parentPid: input.parentPid, version: input.version, arch: input.arch, checks: checks ?? null };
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

function armHelper(executable, stage) {
  return new Promise((accept, reject) => {
    const env = { ...cleanEnvironment(), ELECTRON_RUN_AS_NODE: "1" };
    if (process.platform === "linux") env.LD_LIBRARY_PATH = dirname(executable);
    const child = spawn(executable, [join(stage, "helper.cjs"), stage], { cwd: stage, detached: true,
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

async function relaunch(path, mode) {
  if (mode === "mac") {
    await runNative("/usr/bin/open", ["-n", "-a", path]);
    return;
  }
  const original = mode === "linux-appimage" ? path : join(path, LINUX_EXE);
  await new Promise((accept, reject) => {
    const child = spawn(original, [], { cwd: dirname(path), env: cleanEnvironment(), detached: true, stdio: "ignore" });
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

async function runPosixUpdate(path, host = {}) {
  const stage = await canonical(path), plan = await readPlan(stage, host);
  const lock = await fs.open(join(stage, "running"), "wx", 0o600);
  await lock.close();
  const { target, mode, parentPid, arch } = plan, isImage = mode === "linux-appimage";
  const candidate = candidatePath(stage, mode), previous = join(stage, "previous");
  let backup, replaced = false, replacementId;
  const start = host.relaunch ?? relaunch;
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
    else await checkLinuxProduct(candidate, arch, plan.version);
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

module.exports = { preparePosixUpdate, runPosixUpdate, relaunchPosix: relaunch };

if (require.main === module) {
  const path = process.argv[2];
  if (!process.send || !path || process.argv.length !== 3) process.exitCode = 2;
  else runPosixUpdate(path, { ready: () => new Promise((accept, reject) => {
    process.send("omni-posix-update-ready", error => error ? reject(error) : accept());
  }) }).catch(() => { process.exitCode = 1; });
}
