import { createHash } from "node:crypto";
import { join } from "node:path";
import { PLUGIN_RUNTIME_MEDIA_TYPES, type PluginParserExecutionProvenance, type PluginPreparedMediaAsset,
  type PluginRuntimeMediaKind, type PluginRuntimeMediaType } from "../shared/plugins";
import { canonicalBasicData } from "./basicNativeArchitecture";
import { checkedConnectedMiniEmptyMediaParser } from "./miniConnectedFileEncode";

export type ConnectedMiniPreparedMedia = Readonly<{
  parserBindingSha256: string;
  parserExecution: Readonly<PluginParserExecutionProvenance>;
  outputMediaTypes: readonly PluginRuntimeMediaType[];
}>;

export type ConnectedMiniParserMediaReceipt = Readonly<{
  transactionKey: string;
  contentSha256: string;
  sourceNameSha256: string;
  preparedMedia: ConnectedMiniPreparedMedia;
  records: number;
  parameterSteps: number;
  assetReceiptsSha256: string;
}>;

const digest = (value: string) => createHash("sha256").update(value).digest("hex");
const sha = (value: unknown) => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
const integer = (value: unknown, minimum: number): value is number =>
  typeof value === "number" && Number.isSafeInteger(value) && value >= minimum;
const fields = (value: unknown, keys: string[]): boolean => !!value && typeof value === "object" && !Array.isArray(value) &&
  Object.keys(value).sort().join(",") === keys.sort().join(",");
const expectedMembers: Readonly<Record<PluginRuntimeMediaType, readonly [PluginRuntimeMediaKind, string]>> = {
  "image/png": ["image", "png"], "image/jpeg": ["image", "jpg"], "image/gif": ["image", "gif"], "image/webp": ["image", "webp"],
  "audio/wav": ["audio", "wav"], "audio/x-wav": ["audio", "wav"], "audio/flac": ["audio", "flac"], "audio/mpeg": ["audio", "mp3"],
  "video/mp4": ["video", "mp4"], "video/quicktime": ["video", "mov"], "video/webm": ["video", "webm"]
};

export function connectedMiniParserMediaPath(storagePath: string, transactionKey: string) {
  return join(storagePath, "datasets", "plugin-runtime-media", transactionKey, "media-assets.zip");
}

export function connectedMiniParserMediaTraceId(owner: string, transactionKey: string) {
  return digest([owner, transactionKey, "plugin-media-archive-v1"].join("\0"));
}

export function checkedConnectedMiniPreparedMedia(value: unknown, originalSha256: unknown, originalBytes?: number): ConnectedMiniPreparedMedia {
  const error = () => new Error("Connected Mini parser media requires its exact reviewed nonempty archive and source provenance.");
  if (!fields(value, ["parserBindingSha256", "parserExecution", "outputMediaTypes"])) throw error();
  const { parserExecution: run, parserBindingSha256, outputMediaTypes } = value as ConnectedMiniPreparedMedia;
  const counts = run?.outputModalityCounts;
  if (!run || run.outputKind !== "media-assets" || !sha(run.assetManifestSha256) || !sha(run.outputSha256) ||
      !integer(run.outputBytes, 1) || !integer(run.outputAssets, 1) || run.outputAssets !== run.outputRecords ||
      !counts || !fields(counts, ["image", "audio", "video"]) || !Object.values(counts).every(count => integer(count, 0)) ||
      counts.image + counts.audio + counts.video !== run.outputAssets ||
      !Array.isArray(outputMediaTypes) || !outputMediaTypes.length || new Set(outputMediaTypes).size !== outputMediaTypes.length ||
      !outputMediaTypes.every(type => (PLUGIN_RUNTIME_MEDIA_TYPES as readonly string[]).includes(type))) throw error();
  // The input/ABI shape is the same as a verified empty run, with separately
  // reviewed nonempty output and modality geometry above.
  checkedConnectedMiniEmptyMediaParser({ ...run, outputAssets: 0, outputRecords: 0, outputBytes: 0,
    outputSha256: digest(""), assetManifestSha256: digest("[]"), outputModalityCounts: { image: 0, audio: 0, video: 0 } },
  originalSha256, originalBytes ?? run.sourceBytes);
  const binding = digest(["omni-plugin-parser-binding-v4", run.pluginId, run.packageSha256, run.formatId, "archive",
    ...(run.inputMediaType ? [run.inputMediaType] : []), "runtime-stream", run.moduleId, run.moduleSha256,
    run.abi, "media-assets", ...outputMediaTypes].join("\0"));
  if (binding !== parserBindingSha256) throw error();
  return Object.freeze({ parserBindingSha256, parserExecution: Object.freeze({ ...run, outputModalityCounts: Object.freeze({ ...counts }) }),
    outputMediaTypes: Object.freeze([...outputMediaTypes]) });
}

export function checkedConnectedMiniMediaAssets(value: unknown, evidence: ConnectedMiniPreparedMedia): readonly PluginPreparedMediaAsset[] {
  const error = () => new Error("Connected Mini parser media output changed its exact ordered member inventory.");
  const run = evidence.parserExecution;
  if (!Array.isArray(value) || value.length !== run.outputAssets) throw error();
  const assets = value as PluginPreparedMediaAsset[], ids = new Set<string>(), counts = { image: 0, audio: 0, video: 0 };
  assets.forEach((asset, index) => {
    if (!fields(asset, ["ordinal", "assetId", "kind", "mimeType", "memberName", "bytes", "sha256"]) ||
        asset.ordinal !== index || typeof asset.assetId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(asset.assetId) ||
        ids.has(asset.assetId) || !integer(asset.bytes, 1) || !sha(asset.sha256) ||
        !(evidence.outputMediaTypes as readonly string[]).includes(asset.mimeType)) throw error();
    const [kind, extension] = expectedMembers[asset.mimeType as PluginRuntimeMediaType];
    if (asset.memberName !== `media/${String(index).padStart(8, "0")}.${extension}` || asset.kind !== kind) throw error();
    ids.add(asset.assetId);
    counts[kind] += 1;
  });
  if (digest(canonicalBasicData(assets)) !== run.assetManifestSha256 ||
      (Object.keys(counts) as PluginRuntimeMediaKind[]).some(kind => counts[kind] !== run.outputModalityCounts?.[kind])) throw error();
  return Object.freeze(assets.map(asset => Object.freeze({ ...asset })));
}
