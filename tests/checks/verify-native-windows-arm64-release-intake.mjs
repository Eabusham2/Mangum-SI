// Restricted read-only artifact verification before the ordinary final release gate.
import { createReadStream } from "node:fs";
import { lstat, readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { join, resolve } from "node:path";
import { createWindowsArm64PromotionDraft, loadWindowsArm64Promotion, NATIVE_WINDOWS_ARM64_SMOKE_SCOPE, parseWindowsPackageSmoke,
  verifyWindowsArm64Promotion } from "../../scripts/windows-arm64-native-promotion.mjs";

const args = process.argv.slice(2);
const draft = args[0] === "--draft";
const [staged, sourceCommit, receiptSha256] = draft ? ["", args[3], ""] : args;
if (draft ? args.length !== 4 || !args[1] || !args[2] : args.length !== 3 || !staged)
  throw new Error("Native intake needs staged data, source commit and independent receipt pin; --draft needs the package directory, dependency evidence directory, and source commit.");
if (sourceCommit?.length !== 40 || !/^[a-f0-9]{40}$/u.test(sourceCommit))
  throw new Error("Native intake requires the exact source commit.");
const sourceRoot = resolve(".");
const metadata = JSON.parse(execFileSync("git", ["show", sourceCommit + ":package.json"], {
  cwd: sourceRoot, env: { ...process.env, GIT_NO_LAZY_FETCH: "1" }, timeout: 5000, maxBuffer: 1024 ** 2,
  stdio: ["ignore", "pipe", "pipe"]
}).toString("utf8"));
const release = draft ? resolve(args[1]) : join(staged, "release");
const evidenceRoot = draft ? resolve(args[2]) : join(staged, "review");
const smokePath = join(release, "windows-package-smoke-arm64.json");
const smokeInfo = await lstat(smokePath);
if (!smokeInfo.isFile() || smokeInfo.size <= 0 || smokeInfo.size > 65536)
  throw new Error("Native intake needs a small regular signed package smoke receipt.");
const smokeBytes = await readFile(smokePath);
const windows = parseWindowsPackageSmoke(smokeBytes);
if (windows.scope !== NATIVE_WINDOWS_ARM64_SMOKE_SCOPE || windows.sourceCommit !== sourceCommit ||
    windows.architecture !== "arm64" ||
    ![windows.zip, windows.nsis].every(layout => layout?.desktopArchitecture === "arm64" && layout.packagedWorkerArchitecture === "arm64"))
  throw new Error("Native intake needs the tagged signed native ARM64 package smoke.");
const draftRecord = draft
  ? await createWindowsArm64PromotionDraft({ windows, smokeBytes, sourceRoot, sourceCommit, appVersion: metadata.version, evidenceRoot })
  : null;
if (!draft) {
  const promotion = await loadWindowsArm64Promotion({
    path: join(evidenceRoot, "windows-arm64-release-promotion.json"),
    receiptSha256, sourceCommit, appVersion: metadata.version
  });
  await verifyWindowsArm64Promotion({ promotion, windows, smokeBytes, sourceRoot });
}
for (const [suffix, layout] of [["exe", windows.nsis], ["zip", windows.zip]]) {
  const name = metadata.build.productName + "-" + metadata.version + "-Windows-arm64." + suffix;
  const file = join(release, name), info = await lstat(file);
  if (!info.isFile() || info.size <= 0 || info.size >= 2 ** 31 || layout?.name !== name || layout.bytes !== info.size)
    throw new Error("Native package artifact name or file identity differs from its signed smoke.");
  const hash = createHash("sha256");
  for await (const bytes of createReadStream(file)) hash.update(bytes);
  if (hash.digest("hex") !== layout.sha256) throw new Error("Native package artifact bytes changed after signed smoke.");
}
if (draftRecord) process.stdout.write(JSON.stringify(draftRecord, null, 2) + "\n");
