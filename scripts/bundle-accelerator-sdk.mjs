#!/usr/bin/env node
// Optional platform-native public SDK payload. CANN never enters it.
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { build } from "vite";

const projectRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const backend = process.argv[2];
if (!["npu", "tpu"].includes(backend)) {
  console.error("Usage: node scripts/bundle-accelerator-sdk.mjs npu|tpu [output directory]");
  process.exitCode = 2;
} else {
  const temporary = await mkdtemp(join(tmpdir(), "omni-sdk-build-"));
  const controller = new AbortController();
  const cancel = () => controller.abort(new Error("SDK payload preparation was cancelled."));
  process.once("SIGINT", cancel);
  process.once("SIGTERM", cancel);
  try {
    await build({ configFile: false, root: projectRoot, logLevel: "warn", build: {
      ssr: join(projectRoot, "src/main/acceleratorSdkProvisioner.ts"), outDir: temporary,
      emptyOutDir: false, rollupOptions: { output: { entryFileNames: "accelerator-sdk.mjs" } }
    } });
    const { AcceleratorSdkProvisioner } = await import(pathToFileURL(join(temporary, "accelerator-sdk.mjs")).href);
    const prepared = await new AcceleratorSdkProvisioner({
      engineRoot: join(projectRoot, "engine"),
      onProgress: (progress) => console.error(progress.message)
    }).preparePortableBundle(backend, resolve(process.argv[3] ?? join(projectRoot, "engine/accelerator-sdks")), controller.signal);
    console.log(`Public ${backend.toUpperCase()} dependency payload ready: ${prepared.pythonCommand}`);
    console.log("Vendor drivers/runtime remain separate. This is not native hardware or full-brain verification.");
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 1;
  } finally {
    process.removeListener("SIGINT", cancel);
    process.removeListener("SIGTERM", cancel);
    await rm(temporary, { recursive: true, force: true });
  }
}
