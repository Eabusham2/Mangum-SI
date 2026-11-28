import { constants } from "node:fs";
import { lstat, open } from "node:fs/promises";

export const POSIX_PORTABLE_LAYOUT = "portable-posix-native-v1";
export const MAC_PORTABLE_APP = "Omni AGI Studio.app";
export const WINDOWS_PORTABLE_EXE = "Omni AGI Studio.exe";
export const LINUX_PORTABLE_EXE = "omni-agi-studio";
export const MAC_PORTABLE_EXE = "Contents/MacOS/Omni AGI Studio";
export const PORTABLE_RUNTIME_CONTROL = ".omni-portable-runtime";

export function isPortableRuntimeSlot(value) {
  return typeof value === "string" && /^slot-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/.exec(value)?.[0] === value;
}

/** Only a validated immutable relative slot can be placed into this program. */
export function portableLinuxLauncher(slot) {
  if (!isPortableRuntimeSlot(slot)) throw new Error("Invalid portable runtime slot.");
  return '#!/bin/sh\nset -eu\nlauncher=$(/usr/bin/readlink -f -- "$0")\n' +
    'exec "${launcher%/*}/' + PORTABLE_RUNTIME_CONTROL + '/' + slot + '/' + LINUX_PORTABLE_EXE + '" "$@"\n';
}

export function posixPortablePaths(platform) {
  if (platform === "darwin") return { resources: "Contents/Resources", receipt: "Contents/Resources/portable-runtime.json", executable: MAC_PORTABLE_EXE, commit: MAC_PORTABLE_APP };
  // Existing Linux archive updaters admit resources/tools, not arbitrary
  // new names at the top level of resources.
  if (platform === "linux") return { resources: "resources", receipt: "resources/tools/portable-runtime.json", executable: LINUX_PORTABLE_EXE, commit: LINUX_PORTABLE_EXE };
  throw new Error("Unsupported portable POSIX application platform.");
}

/** Native releases build one architecture per artifact. Inspect, never execute, selected package files. */
export async function posixPortableArchitecture(path, platform) {
  const before = await lstat(path, { bigint: true });
  if (!before.isFile() || before.isSymbolicLink() || !(before.mode & 0o111n)) {
    throw new Error("Portable runtime requires a regular executable with native launch permissions.");
  }
  const identity = info => [info.dev, info.ino, info.size, info.mode, info.mtimeNs, info.ctimeNs].join(":");
  const handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  try {
    const header = Buffer.alloc(20);
    if ((await handle.read(header, 0, header.length, 0)).bytesRead !== header.length) throw new Error("Truncated portable native executable header.");
    if (identity(await handle.stat({ bigint: true })) !== identity(before) || identity(await lstat(path, { bigint: true })) !== identity(before)) {
      throw new Error("Portable native executable changed during inspection.");
    }
    if (platform === "linux" && header.readUInt32BE(0) === 0x7f454c46 && header[4] === 2 && header[5] === 1 && header[6] === 1) {
      const machine = header.readUInt16LE(18);
      if (machine === 62) return "x64";
      if (machine === 183) return "arm64";
    }
    if (platform === "darwin" && header.readUInt32LE(0) === 0xfeedfacf) {
      const cpu = header.readUInt32LE(4);
      if (cpu === 0x01000007) return "x64";
      if (cpu === 0x0100000c) return "arm64";
    }
    throw new Error("Portable runtime has an unsupported native executable architecture.");
  } finally { await handle.close(); }
}
