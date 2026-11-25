import { join } from "node:path";
import type { ArchitectureChoice } from "../shared/types";
import { requireSameMergeArchitecture } from "../shared/brainArchitecture";
import type { FullMergeAssemblyInput } from "./fullBrainMerge";
import { readWholeBrainCatalogMetadata, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

/** Read metadata only; neither opening a neural owner nor migrating a parent. */
export async function readFullMergeArchitectureConfig(path: string, options: WholeBrainCatalogReadOptions = {},
  expected?: { sha256: string; bytes: number }): Promise<Record<string, unknown>> {
  const metadata = (await readWholeBrainCatalogMetadata(path, options, expected)).value;
  if (!metadata || typeof metadata !== "object" || Array.isArray(metadata)) throw new Error("Invalid native parent metadata.");
  const config = (metadata as Record<string, unknown>).config;
  if (!config || typeof config !== "object" || Array.isArray(config)) throw new Error("The native parent has no saved configuration.");
  return config as Record<string, unknown>;
}

export async function requireLiveFullMergeArchitecture(root: string, parentIds: readonly string[],
  destinationConfig?: unknown, options: WholeBrainCatalogReadOptions = {}): Promise<ArchitectureChoice> {
  const configs = [];
  for (const id of parentIds) {
    if (!/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$/.test(id)) throw new Error("Invalid full-merge parent identity.");
    configs.push(await readFullMergeArchitectureConfig(join(root, id, "engine", "brain.json"), options));
  }
  return requireSameMergeArchitecture(configs, destinationConfig);
}

/** Check immutable indexed blobs BEFORE materialization or destination setup.
 * A resumed job must not rebase its choice on mutable/deleted live parents.
 */
export async function requireFullMergeAssemblyArchitecture(input: FullMergeAssemblyInput): Promise<ArchitectureChoice> {
  const configs = [];
  for (const parent of input.parents) {
    input.signal?.throwIfAborted();
    let saved: { sha256: string; bytes: number } | undefined;
    for (const file of input.files(parent.brainId)) {
      if (file.path === "engine/brain.json") { saved = file; break; }
    }
    if (!saved || !/^[a-f0-9]{64}$/.test(saved.sha256) || !Number.isSafeInteger(saved.bytes) || saved.bytes < 0) {
      throw new Error("The sealed parent native configuration is missing from the merge snapshot.");
    }
    configs.push(await readFullMergeArchitectureConfig(input.blobPath(saved.sha256),
      { signal: input.signal, admit: input.admit }, saved));
  }
  return requireSameMergeArchitecture(configs, { ...input.request.config, hardwareTier: input.request.hardwareTier });
}
