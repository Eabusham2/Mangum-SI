import { execFileSync } from "node:child_process";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

const inspector = fileURLToPath(new URL("./inspect-ios-broadcast.py", import.meta.url));

export function inspectIosBroadcastPackage(path) {
  return JSON.parse(execFileSync("python3", ["-I", inspector, resolve(path)], {
    encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], maxBuffer: 16 * 1024, timeout: 5000
  }));
}
