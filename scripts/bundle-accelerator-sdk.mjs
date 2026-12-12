#!/usr/bin/env node
// Optional platform-native public SDK payload. CANN never enters it.
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { build } from "vite";

const projectRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const arguments_ = process.argv.slice(2);
const backend = arguments_[0];
const reviewFlag = "--review-network-install";
const networkInstallReviewed = arguments_.includes(reviewFlag);
const outputArguments = arguments_.slice(1).filter(argument => argument !== reviewFlag);
if (!["npu", "tpu"].includes(backend) || !networkInstallReviewed || outputArguments.length > 1) {
  console.error(`Usage: node scripts/bundle-accelerator-sdk.mjs npu|tpu [output directory] ${reviewFlag}`);
  console.error("The review flag confirms that version-pinned executable wheels and transitive dependencies will be downloaded from PyTorch and PyPI without independent artifact hashes.");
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
      reviewNetworkInstall: async (review) => {
        console.error(`Reviewed ${review.recipeId}: ${review.packages.join(", ")} plus engine and transitive dependencies from ${review.packageIndexes.join(", ")}.`);
        return networkInstallReviewed;
      },
      onProgress: (progress) => console.error(progress.message)
    }).preparePortableBundle(backend, resolve(outputArguments[0] ?? join(projectRoot, "engine/accelerator-sdks")), controller.signal);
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
