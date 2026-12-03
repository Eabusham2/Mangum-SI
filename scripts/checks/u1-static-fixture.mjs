/** Owned U1 UI-only compilation/static serving. No Electron, engine or model. */
import { appendFileSync, existsSync, lstatSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { createServer } from "node:http";
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const repository = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const entryPath = "/tests/e2e/whole-app-state-composition-fixture.html";
const inputPaths = ["tests/e2e/whole-app-state-composition-fixture.html", "tests/e2e/whole-app-state-composition-fixture.tsx",
  "tests/e2e/whole-app-audit-contract.ts", "tests/e2e/whole-app-audit-scope.json", "tests/e2e/whole-app-audit-resources.mjs", "tests/e2e/whole-app-audit-resources.d.mts",
  "tests/e2e/appearance-audit-observation.mjs", "tests/e2e/appearance-audit-observation.d.mts",
  "tests/e2e/whole-app-audit-matrix.spec.ts", "tests/e2e/control-paint-evidence.ts", "tests/e2e/responsive-main.cjs", "package.json", "package-lock.json", "scripts/checks/u1-static-fixture.mjs"];
const sourceScopes = ["src/renderer", "src/shared", ...inputPaths];
const boundaries = { ipc: false, models: 0, weights: 0, create: 0, load: 0, training: 0, tools: 0, providers: 0, devices: 0, externalEffects: 0 };
const hash = bytes => createHash("sha256").update(bytes).digest("hex");
const equal = (a, b, label) => { if (JSON.stringify(a) !== JSON.stringify(b)) throw Error(`${label} changed/mismatched.`); };
const bytesOf = path => readFileSync(resolve(repository, path));
function inventory(roots, base = repository) {
  const files = [];
  const visit = directory => {
    for (const entry of readdirSync(directory, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      const path = join(directory, entry.name);
      if (entry.isDirectory()) visit(path);
      else if (entry.isFile()) { const bytes = readFileSync(path); files.push({ path: relative(base, path), bytes: bytes.length, sha256: hash(bytes) }); }
      else throw Error(`Unsupported source/artifact entry: ${path}`);
    }
  };
  roots.forEach(visit); return files;
}
function sourceState() {
  const sourceFiles = inventory([join(repository, "src/renderer"), join(repository, "src/shared")]);
  const sourceFingerprint = hash(JSON.stringify(sourceFiles)), spec = bytesOf("tests/e2e/whole-app-audit-matrix.spec.ts");
  return { repositoryRoot: repository, sourceCommit: execFileSync("git", ["rev-parse", "HEAD"], { cwd: repository, encoding: "utf8" }).trim(),
    sourceFingerprint, sourceFiles, buildInputs: inputPaths.map(path => { const bytes = bytesOf(path); return { path, bytes: bytes.length, sha256: hash(bytes) }; }),
    auditSpecSha256: hash(spec), fixtureSha256: createHash("sha256").update(sourceFingerprint)
      .update(bytesOf("tests/e2e/whole-app-state-composition-fixture.tsx")).update(bytesOf("tests/e2e/whole-app-audit-contract.ts"))
      .update(bytesOf("tests/e2e/whole-app-audit-scope.json")).update(bytesOf("tests/e2e/whole-app-audit-resources.mjs"))
      .update(bytesOf("tests/e2e/appearance-audit-observation.mjs")).update(spec)
      .update(bytesOf("tests/e2e/control-paint-evidence.ts")).digest("hex"),
    productRendererBytesSha256: hash(JSON.stringify(inventory([join(repository, "out/renderer")]))) };
}
function requireFrozen() {
  const dirty = execFileSync("git", ["status", "--porcelain", "--", ...sourceScopes], { cwd: repository, encoding: "utf8" }).trim();
  if (dirty) throw Error("Audited source/spec/helper/package changes must be committed and frozen before UI-only compilation.");
}
function readManifest(path) {
  const file = resolve(path), within = relative(join(repository, ".runtime"), file);
  if (!within || isAbsolute(within) || within === ".." || within.startsWith(`..${sep}`) || lstatSync(file).isSymbolicLink()) throw Error("Manifest is not an owned runtime file in this checkout.");
  const bytes = readFileSync(file), manifest = JSON.parse(bytes.toString("utf8"));
  equal(manifest.format, "omni-u1-static-fixture", "manifest format"); equal(manifest.version, 1, "manifest version");
  const current = sourceState();
  for (const key of Object.keys(current)) equal(manifest[key], current[key], `frozen ${key}`);
  equal(manifest.entryPath, entryPath, "entry path"); equal(manifest.noHmr, true, "no HMR boundary"); equal(manifest.boundaries, boundaries, "inert boundaries");
  equal(manifest.buildBase, "./", "file-compatible relative assets");
  const site = join(dirname(file), "site"), files = inventory([site], site);
  equal(manifest.files, files, "compiled static file inventory"); equal(manifest.artifactBytesSha256, hash(JSON.stringify(files)), "compiled artifact fingerprint");
  return { file, bytes, manifest, site, manifestSha256: hash(bytes) };
}
async function compile() {
  requireFrozen(); const before = sourceState();
  const root = mkdtempSync(join(repository, `.runtime/u1-static-fixture-${before.sourceCommit.slice(0, 12)}-`));
  const site = join(root, "site"); mkdirSync(site);
  const [{ build, version }, { default: react }] = await Promise.all([import("vite"), import("@vitejs/plugin-react")]);
  await build({ configFile: false, root: repository, base: "./", publicDir: false, plugins: [react()], clearScreen: false,
    resolve: { alias: { "@shared": join(repository, "src/shared"), "@renderer": join(repository, "src/renderer/src") } },
    build: { outDir: site, emptyOutDir: false, sourcemap: false, minify: "esbuild", target: "es2022",
      rollupOptions: { input: join(repository, entryPath.slice(1)) } } });
  requireFrozen(); equal(sourceState(), before, "source during UI-only compilation");
  const files = inventory([site], site);
  if (!files.some(file => `/${file.path}` === entryPath) || readFileSync(join(site, entryPath.slice(1)), "utf8").includes("/@vite/client")) throw Error("Expected compiled, non-HMR entry is absent.");
  const manifest = { format: "omni-u1-static-fixture", version: 1, ...before, entryPath, files,
    artifactBytesSha256: hash(JSON.stringify(files)), buildBase: "./", noHmr: true, boundaries, builtAt: new Date().toISOString(),
    builder: { node: process.versions.node, vite: version, helperSha256: hash(readFileSync(fileURLToPath(import.meta.url))) } };
  const file = join(root, "artifact-manifest.json"); writeFileSync(file, `${JSON.stringify(manifest, null, 2)}\n`, { flag: "wx", mode: 0o600 });
  console.log(JSON.stringify({ state: "ui-static-fixture-compiled", manifestPath: file, artifactBytesSha256: manifest.artifactBytesSha256,
    sourceCommit: before.sourceCommit, repositoryRoot: repository, files: files.length,
    fixtureFileUrl: pathToFileURL(join(site, entryPath.slice(1))).href, boundaries }));
}
function serve(path, port = 0) {
  requireFrozen(); const artifact = readManifest(path);
  if (!Number.isInteger(port) || port < 0 || port > 65535 || port === 5189) throw Error("Use a new owned loopback port; old Vite5189 is excluded.");
  const types = { ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".woff2": "font/woff2", ".wasm": "application/wasm" };
  const log = join(dirname(artifact.file), "requests.jsonl");
  const server = createServer((request, response) => {
    const start = performance.now(), url = new URL(request.url ?? "/", "http://127.0.0.1");
    let status = 404, bytes = Buffer.alloc(0), sha256, contentType = "text/plain; charset=utf-8";
    try {
      if (!["GET", "HEAD"].includes(request.method ?? "") || url.search) status = 405;
      else if (url.pathname === "/__omni_u1_manifest.json") { status = 200; bytes = artifact.bytes; sha256 = artifact.manifestSha256; contentType = "application/json; charset=utf-8"; }
      else {
        const file = artifact.manifest.files.find(value => `/${value.path}` === decodeURIComponent(url.pathname));
        if (file) {
          bytes = readFileSync(join(artifact.site, file.path)); sha256 = hash(bytes);
          if (bytes.length !== file.bytes || sha256 !== file.sha256) throw Error("Compiled artifact drifted; refusing changed bytes.");
          status = 200; contentType = types[Object.keys(types).find(extension => file.path.endsWith(extension))] ?? "application/octet-stream";
        }
      }
    } catch (error) { status = 409; bytes = Buffer.from("Static artifact integrity failure"); sha256 = undefined; console.error(JSON.stringify({ state: "artifact-integrity-failure", path: url.pathname, error: error.message })); }
    response.writeHead(status, { "Content-Type": contentType, "Content-Length": bytes.length, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
      ...(sha256 ? { "X-Omni-U1-Sha256": sha256 } : {}) });
    response.end(request.method === "HEAD" ? undefined : bytes);
    appendFileSync(log, `${JSON.stringify({ at: new Date().toISOString(), method: request.method, path: url.pathname, status, bytes: bytes.length, sha256,
      elapsedMs: Math.round((performance.now() - start) * 1000) / 1000 })}\n`);
  });
  server.listen(port, "127.0.0.1", () => {
    const origin = `http://127.0.0.1:${server.address().port}`;
    const receipt = { state: "owned-ui-static-server", pid: process.pid, repositoryRoot: repository, sourceCommit: artifact.manifest.sourceCommit,
      origin, fixtureUrl: `${origin}${entryPath}`, manifestUrl: `${origin}/__omni_u1_manifest.json`, manifestPath: artifact.file,
      manifestSha256: artifact.manifestSha256, artifactBytesSha256: artifact.manifest.artifactBytesSha256, startedAt: new Date().toISOString(), boundaries };
    writeFileSync(join(dirname(artifact.file), `server-${process.pid}.json`), `${JSON.stringify(receipt, null, 2)}\n`, { flag: "wx", mode: 0o600 });
    console.log(JSON.stringify(receipt));
  });
  const shutdown = () => server.close(() => { console.log(JSON.stringify({ state: "owned-ui-static-server-closed", pid: process.pid })); });
  process.once("SIGTERM", shutdown); process.once("SIGINT", shutdown);
}
async function verify(path, origin) {
  const artifact = readManifest(path), url = new URL(origin);
  if (url.protocol === "file:") {
    equal(url.href, pathToFileURL(join(artifact.site, entryPath.slice(1))).href, "exact owned fixture file URL");
    console.log(JSON.stringify({ state: "static-file-verification-passed", sourceCommit: artifact.manifest.sourceCommit, manifestSha256: artifact.manifestSha256,
      artifactBytesSha256: artifact.manifest.artifactBytesSha256, filesVerified: artifact.manifest.files.length,
      totalBytes: artifact.manifest.files.reduce((sum, file) => sum + file.bytes, 0), fixtureFileUrl: url.href, uiLaunched: false, boundaries }));
    return;
  }
  if (url.protocol !== "http:" || url.hostname !== "127.0.0.1" || url.port === "5189") throw Error("Verification accepts only the new owned loopback server.");
  let totalBytes = 0;
  const fetchBytes = async (pathname, bytes, sha256) => {
    const response = await fetch(new URL(pathname, url), { redirect: "error", signal: AbortSignal.timeout(5000) });
    equal(response.status, 200, `HTTP status ${pathname}`); equal(response.headers.get("x-omni-u1-sha256"), sha256, `HTTP fingerprint ${pathname}`);
    const body = Buffer.from(await response.arrayBuffer()); equal(body.length, bytes, `HTTP byte length ${pathname}`); equal(hash(body), sha256, `HTTP actual bytes ${pathname}`); totalBytes += body.length;
  };
  await fetchBytes("/__omni_u1_manifest.json", artifact.bytes.length, artifact.manifestSha256);
  for (const file of artifact.manifest.files) await fetchBytes(`/${file.path}`, file.bytes, file.sha256);
  console.log(JSON.stringify({ state: "http-only-static-verification-passed", sourceCommit: artifact.manifest.sourceCommit, manifestSha256: artifact.manifestSha256,
    artifactBytesSha256: artifact.manifest.artifactBytesSha256, filesVerified: artifact.manifest.files.length, totalBytes, origin: url.origin, uiLaunched: false, boundaries }));
}
try {
  const [mode, argument, extra] = process.argv.slice(2);
  if (mode === "build") await compile();
  else if (mode === "serve" && argument) serve(argument, extra === undefined ? 0 : Number(extra));
  else if (mode === "verify" && argument && extra) await verify(argument, extra);
  else throw Error("Usage: u1-static-fixture.mjs build | serve MANIFEST [PORT] | verify MANIFEST ORIGIN");
} catch (error) { console.error(JSON.stringify({ state: "ui-static-helper-failed", error: error.message })); process.exitCode = 1; }
