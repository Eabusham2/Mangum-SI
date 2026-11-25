import type { BuildResourceSelection } from "./types";
import { HUGGING_FACE_STARTER_CATALOG, HUGGING_FACE_STARTER_SOURCES } from "./huggingFaceStarterMaterials";

export type StarterMaterialTier = "small" | "medium" | "large";
/** Prefix samples and original shards share one learning collection. */
export function starterMaterialFamily(id: string): string {
  switch (id) {
    case "hf-pile-00": return "train-00";
    case "hf-tinystories": return "tinystories";
    case "hf-ultrachat-200k": return "ultrachat-200k";
    case "hf-fineweb-edu": return "sample-10bt";
    default: return id;
  }
}
export interface StarterMaterialArchive {
  filename: string;
  bytes: number;
  expandedBytes: number;
  fileCount: number;
  sha256: string;
  /** Ordered HTTPS release assets; one ZIP can span several size-limited assets. */
  parts: Array<{ url: string; bytes: number; sha256: string }>;
}
export interface StarterMaterialSize {
  id: StarterMaterialTier;
  label: string;
  detail: string;
  /** Observed download size, not RAM, expanded data, model size or training duration. */
  downloadBytes: number;
  maxDownloadBytes: number;
  fileCount: number;
  sourceIds: string[];
  /** Exact archive and extracted sizes for a downloadable training collection. */
  archiveBytes?: number;
  expandedBytes?: number;
  archive?: StarterMaterialArchive;
}
export interface StarterMaterial {
  id: string;
  title: string;
  description: string;
  modalities: Array<"text" | "image" | "audio" | "video" | "app">;
  tiers: StarterMaterialSize[];
  license: string;
  sourceUrl: string;
  storageNote?: string;
  bundled?: boolean;
  included?: boolean;
}
export interface StarterMaterialAttachRequest {
  requestId: string;
  materialId: string;
  tier: StarterMaterialTier;
}
export interface StarterMaterialProgress extends StarterMaterialAttachRequest {
  phase: "downloading" | "verifying" | "unpacking" | "ready";
  receivedBytes: number;
  totalBytes: number;
  fileIndex: number;
  fileCount: number;
}
export interface StarterMaterialsApi {
  catalog(): Promise<StarterMaterial[]>;
  attach(request: StarterMaterialAttachRequest): Promise<BuildResourceSelection>;
  cancel(requestId: string): Promise<boolean>;
  onProgress(listener: (progress: StarterMaterialProgress) => void): () => void;
}

/** Curated input files only. Nothing here contains model weights or executable add-ons. */
export interface StarterMaterialSource {
  filename: string;
  url: string;
  observedBytes: number;
  maximumBytes: number;
  kind: "text" | "png" | "gzip" | "mp4" | "parquet" | "zstd";
  /** Exact decompressed bytes for a source prepared before it enters learning. */
  expandedBytes?: number;
  /** Pinned public dataset file; permits Hugging Face's HTTPS asset CDN redirects. */
  huggingFace?: true;
  sha256?: string;
  attribution: string;
  license: string;
  licenseUrl: string;
}
const MIB = 1024 * 1024;
const imageBase = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/";
const imageLicense = "https://scikit-image.org/docs/stable/api/skimage.data.html";
const image = (filename: string, observedBytes: number, sha256: string, attribution: string): StarterMaterialSource => ({
  filename, url: imageBase + filename, observedBytes, maximumBytes: observedBytes, kind: "png", sha256,
  attribution, license: "CC0-1.0 / public domain dedication", licenseUrl: imageLicense
});
const book = (id: number, observedBytes: number, title: string): StarterMaterialSource => ({
  filename: `gutenberg-${id}.txt`, url: `https://www.gutenberg.org/cache/epub/${id}/pg${id}.txt`,
  observedBytes, maximumBytes: Math.ceil(observedBytes * 1.1), kind: "text", attribution: `${title}; Project Gutenberg and its volunteers`,
  license: "Public domain in the USA; Project Gutenberg terms included. Check local law elsewhere.",
  licenseUrl: `https://www.gutenberg.org/ebooks/${id}`
});
export const STARTER_MATERIAL_SOURCES: Record<string, StarterMaterialSource> = {
  ...HUGGING_FACE_STARTER_SOURCES,
  alice: book(11, 174311, "Alice's Adventures in Wonderland — Lewis Carroll"),
  sherlock: book(1661, 607606, "The Adventures of Sherlock Holmes — Arthur Conan Doyle"),
  pride: book(1342, 772386, "Pride and Prejudice — Jane Austen"),
  warpeace: book(2600, 3359610, "War and Peace — Leo Tolstoy"),
  camera: image("camera.png", 139512, "b0793d2adda0fa6ae899c03989482bff9a42d3d5690fc7e3648f2795d730c23a", "Lav Varshney; scikit-image"),
  cat: image("chelsea.png", 240512, "596aa1e7cb875eb79f437e310381d26b338a81c2da23439704a73c4651e8c4bb", "Stefan van der Walt; scikit-image"),
  coffee: image("coffee.png", 466706, "cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7", "Rachel Michetti; scikit-image"),
  brick: image("brick.png", 106634, "7966caf324f6ba843118d98f7a07746d22f6a343430add0233eca5f6eaaa8fcf", "CC0Textures; scikit-image"),
  grass: image("grass.png", 217893, "b6b6022426b38936c43a4ac09635cd78af074e90f42ffa8227ac8b7452d39f89", "CC0 photograph via scikit-image"),
  gravel: image("gravel.png", 194247, "c48615b451bf1e606fbd72c0aa9f8cc0f068ab7111ef7d93bb9b0f2586440c12", "CC0Textures; scikit-image"),
  horse: image("horse.png", 16633, "c7fb60789fe394c485f842291ea3b21e50d140f39d6dcb5fb9917cc178225455", "Andreas Preuss (marauder); Openclipart; scikit-image"),
  clock: image("clock_motion.png", 58784, "f029226b28b642e80113d86622e9b215ee067a0966feaf5e60604a1e05733955", "Stefan van der Walt; scikit-image"),
  yesno: {
    filename: "waves_yesno.tar.gz", url: "https://www.openslr.org/resources/1/waves_yesno.tar.gz", observedBytes: 4703754,
    maximumBytes: 6 * MIB, kind: "gzip", attribution: "Anonymous contributor to Kaldi; OpenSLR SLR1",
    license: "OpenSLR: no formal license, free to use for any purpose", licenseUrl: "https://www.openslr.org/1/"
  },
  librispeechDev: {
    filename: "librispeech-dev-clean.tar.gz", url: "https://www.openslr.org/resources/12/dev-clean.tar.gz", observedBytes: 337926286,
    maximumBytes: 340 * MIB, kind: "gzip", attribution: "Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur; LibriSpeech / OpenSLR",
    license: "CC-BY-4.0", licenseUrl: "https://www.openslr.org/12/"
  },
  librispeechTrain: {
    filename: "librispeech-train-clean-100.tar.gz", url: "https://www.openslr.org/resources/12/train-clean-100.tar.gz", observedBytes: 6387309499,
    maximumBytes: 6200 * MIB, kind: "gzip", attribution: "Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur; LibriSpeech / OpenSLR",
    license: "CC-BY-4.0", licenseUrl: "https://www.openslr.org/12/"
  },
  sintel: {
    filename: "sintel-trailer.mp4", url: "https://media.w3.org/2010/05/sintel/trailer.mp4", observedBytes: 4372373,
    maximumBytes: 5 * MIB, kind: "mp4", attribution: "© copyright Blender Foundation | durian.blender.org; W3C media mirror",
    license: "CC-BY-3.0; retain movie credits", licenseUrl: "https://durian.blender.org/sharing/"
  },
  bunny: {
    filename: "big-buck-bunny.mp4", url: "https://media.w3.org/2010/05/bunny/movie.mp4", observedBytes: 249224577,
    maximumBytes: 250 * MIB, kind: "mp4", attribution: "© copyright 2008, Blender Foundation / www.bigbuckbunny.org; W3C media mirror",
    license: "CC-BY-3.0; retain movie credits", licenseUrl: "https://peach.blender.org/about/"
  }
};
function tier(id: StarterMaterialTier, detail: string, sourceIds: string[]): StarterMaterialSize {
  const sources = sourceIds.map(key => STARTER_MATERIAL_SOURCES[key]!);
  return { id, label: id === "small" ? "Small" : id === "medium" ? "Medium" : "Large", detail, sourceIds,
    downloadBytes: sources.reduce((total, source) => total + source.observedBytes, 0),
    maxDownloadBytes: sources.reduce((total, source) => total + source.maximumBytes, 0), fileCount: sourceIds.length };
}
export const STARTER_MATERIAL_CATALOG: StarterMaterial[] = [
  ...HUGGING_FACE_STARTER_CATALOG,
  { id: "reading", title: "Reading & language", description: "Public-domain books for ordinary text learning. Historical fiction, not a current factual or safety reference.", modalities: ["text"],
    tiers: [tier("small", "Alice's Adventures in Wonderland", ["alice"]), tier("medium", "Three complete books", ["alice", "sherlock", "pride"]),
      tier("large", "Four complete books, including War and Peace", ["alice", "sherlock", "pride", "warpeace"])],
    license: "Public domain in the USA; check local law. Gutenberg terms retained.", sourceUrl: "https://www.gutenberg.org/ebooks/11" },
  { id: "images", title: "Images & textures", description: "Open photographs and textures for the same brain's visual learning. A small starter collection, not a complete vision dataset.", modalities: ["image"],
    tiers: [tier("small", "2 photographs", ["camera", "cat"]), tier("medium", "4 photographs and textures", ["camera", "cat", "coffee", "brick"]),
      tier("large", "8 photographs, textures and shapes", ["camera", "cat", "coffee", "brick", "grass", "gravel", "horse", "clock"])],
    license: "CC0 / public domain; individual attributions retained", sourceUrl: imageLicense },
  { id: "speech", title: "Speech & listening", description: "Real speech recordings. Small is Hebrew yes/no; larger sizes are English audiobooks with original transcript files retained.", modalities: ["audio", "text"],
    tiers: [tier("small", "60 short Hebrew yes/no recordings", ["yesno"]), tier("medium", "LibriSpeech dev-clean (~5 hours); using it for learning disqualifies it as a held-out benchmark", ["librispeechDev"]),
      tier("large", "LibriSpeech train-clean-100 (100 hours); long training workload", ["librispeechTrain"])],
    license: "Small: OpenSLR free-use terms. Medium/Large: CC-BY-4.0.", sourceUrl: "https://www.openslr.org/12/",
    storageNote: "Download sizes are compressed archives. Audio decoding and learning need additional temporary storage and time; these sizes are not RAM requirements." },
  { id: "video", title: "Motion & sound", description: "Open animated-film material for the same brain's video and sound learning; not a pretrained media model.", modalities: ["video", "audio"],
    tiers: [tier("small", "Sintel trailer", ["sintel"]), tier("medium", "Trailer plus complete Big Buck Bunny film", ["sintel", "bunny"])],
    license: "CC-BY-3.0; original credits retained", sourceUrl: "https://peach.blender.org/about/",
    storageNote: "Video decoding uses extra temporary storage and the app's video runtime. Learning time is not the movie's playback time." },
  { id: "studio", title: "Omni & add-ons", description: "The current user guide, integrations, add-on/custom-tool SDK, HTML artifacts, training parsers and sandbox guide are included once in initial learning.",
    modalities: ["app", "text"], tiers: [], license: "Omni project licence", sourceUrl: "https://github.com/Eabusham2/Omni-AGI", bundled: true, included: true }
];
