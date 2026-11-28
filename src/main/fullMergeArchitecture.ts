import { join } from "node:path";
import type { ArchitectureChoice } from "../shared/types";
import { requireNoMiniRuntimeEvidence, requireSameMergeArchitecture } from "../shared/brainArchitecture";
import type { FullMergeAssemblyInput } from "./fullBrainMerge";
import { readWholeBrainCatalogMetadata, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { validateMiniNativeArchitectureDescriptor } from "./miniNativeArchitecture";

function object(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid native merge configuration.");
  return value as Record<string, unknown>;
}

/** Read metadata only; neither opening a neural owner nor migrating a parent. */
export async function readFullMergeArchitectureConfig(path: string, options: WholeBrainCatalogReadOptions = {},
  expected?: { sha256: string; bytes: number }): Promise<Record<string, unknown>> {
  const metadata = (await readWholeBrainCatalogMetadata(path, options, expected)).value;
  if (!metadata || typeof metadata !== "object" || Array.isArray(metadata)) throw new Error("Invalid native parent metadata.");
  const parent = metadata as Record<string, unknown>;
  if (parent.format === "omni-mini-connected-engine") {
    if (parent.formatVersion !== 1 || typeof parent.brain_id !== "string" || !/^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/.test(parent.brain_id) ||
        typeof parent.architectureSha256 !== "string" || !/^[a-f0-9]{64}$/.test(parent.architectureSha256) ||
        parent.connectedExecution !== undefined || !parent.applicationState)
      throw new Error("Connected Mini merge parents need a quiet, exact saved graph and application state.");
    // Classification only. Private preparation verifies the actual stage,
    // shape, bytes, and ownership, and the Worker independently proves idle state.
    return { architecture_choice: "mini", connectedMiniParent: true, brainId: parent.brain_id, architectureSha256: parent.architectureSha256 };
  }
  const config = parent.config;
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
  return requireFullMergeSnapshotArchitecture(configs, destinationConfig);
}

/** Runtime gate, not metadata classification. Do not let another present
 * descriptor/selector alias suppress Mini evidence on either side. */
export function requireFullMergeRuntimeArchitecture(parents: readonly unknown[], destination?: unknown): ArchitectureChoice {
  requireNoMiniRuntimeEvidence(destination);
  for (const parent of parents) requireNoMiniRuntimeEvidence(parent);
  return requireSameMergeArchitecture(parents, destination);
}

/** Same-family metadata eligibility for the trusted coordinator route.
 * This does not authenticate parent bytes or issue any runtime permission. */
export function requireFullMergeSnapshotArchitecture(parents: readonly unknown[], destination?: unknown): ArchitectureChoice {
  const choice = requireSameMergeArchitecture(parents, destination);
  if (choice !== "mini") return requireFullMergeRuntimeArchitecture(parents, destination);
  for (const parent of parents) {
    const body = object(parent);
    if (body.connectedMiniParent === true) {
      if (Object.keys(body).length !== 4 || body.architecture_choice !== "mini" ||
          typeof body.brainId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/.test(body.brainId) ||
          typeof body.architectureSha256 !== "string" || !/^[a-f0-9]{64}$/.test(body.architectureSha256))
        throw new Error("Connected Mini merge parent classification has a different saved owner or graph.");
    } else requireSoloMiniMergeParentConfig(parent);
  }
  if (destination !== undefined) {
    const config = object(destination);
    if (Object.hasOwn(config, "nativeArchitecture") || Object.hasOwn(config, "native_architecture") || Object.hasOwn(config, "config")) {
      throw new Error("The Mini merge destination descriptor must come from the actual assembled native graph.");
    }
    if (config.architectureChoice !== "mini" || Object.hasOwn(config, "architecture_choice")) {
      throw new Error("Review the original Mini architecture for the merge destination.");
    }
  }
  return "mini";
}

export function requireSoloMiniMergeParentConfig(value: unknown) {
  const config = object(value);
  if (Object.hasOwn(config, "nativeArchitecture") || Object.hasOwn(config, "architectureChoice") || Object.hasOwn(config, "config")) {
    throw new Error("Mini merge parents must use the exact saved native configuration schema.");
  }
  const native = validateMiniNativeArchitectureDescriptor(config.native_architecture);
  if (config.hardware_tier !== native.hardwareTier || config.d_model !== native.shape.dModel || config.d_ff !== native.shape.feedForward) {
    throw new Error("Mini merge parent settings differ from its original format-8 descriptor.");
  }
  return native;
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
  return requireFullMergeSnapshotArchitecture(configs, { ...input.request.config, hardwareTier: input.request.hardwareTier });
}
