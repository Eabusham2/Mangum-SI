import type { StarterMaterial, StarterMaterialSource } from "./starterMaterials";

type Shard = readonly [path: string, bytes: number, sha256: string, expandedBytes?: number];
interface Collection {
  id: string;
  repo: string;
  revision: string;
  license: string;
  attribution: string;
  kind?: "parquet" | "zstd";
  shards: readonly Shard[];
}

// Original publisher shards, pinned to the revisions represented in the source collection.
// Parquet already stores compressed data; these files are streamed by the dataset reader.
const tinyStories: Collection = {
  id: "hf-tinystories", repo: "roneneldan/TinyStories", revision: "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
  license: "CDLA-Sharing-1.0", attribution: "Ronen Eldan and the TinyStories authors",
  shards: [
    ["data/train-00000-of-00004-2d5a1467fff1081b.parquet", 248731111, "77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b"],
    ["data/train-00001-of-00004-5852b56a2bd28fd9.parquet", 248171980, "e2f173a6dcc2b5895183e8ad376e115bd5c06764eb0cfc01ce1add156b2d017f"],
    ["data/train-00002-of-00004-a26307300439e943.parquet", 245894874, "cac73cd1a0973a7fccde022a5a5c78f8ba58ea6849541835c58e7c5fc747f2ef"],
    ["data/train-00003-of-00004-d243063613e5a057.parquet", 247988350, "862514ae75723ddd339337f1ef7617b88f82290dcddd57445e1d38d257ca7891"],
    ["data/validation-00000-of-00001-869c898b519ad725.parquet", 9989127, "33406a6206554cfc279c29c11f4df51528af487aa1a602b075566fc83c49dcab"]
  ]
};
const ultraChat: Collection = {
  id: "hf-ultrachat-200k", repo: "HuggingFaceH4/ultrachat_200k", revision: "8049631c405ae6576f93f445c6b8166f76f5505a",
  license: "MIT", attribution: "Hugging Face H4 and the UltraChat authors",
  shards: [
    ["data/train_sft-00000-of-00003-a3ecf92756993583.parquet", 243999189, "afa8fa7426081b2a0e732fb50dbb5cd402a28ad5f0dbe66c0d996d63e7220727"],
    ["data/train_sft-00001-of-00003-0a1804bcb6ae68c6.parquet", 243897199, "c8230190bc8b29084c974ff32f05589b458fad1908fc4b2fb2b9e1e9f7921f03"],
    ["data/train_sft-00002-of-00003-ee46ed25cfae92c6.parquet", 244131731, "6fe7d2a5e95cf660f972ecaf304aa5632d7f53384e4b0e0d0f44d9c96733c03e"],
    ["data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet", 81176553, "c18fd6e77395577652bdefbc5a87044ea799e989451ecfca5c6cf977ae5c6f70"]
  ]
};
const fineWebEdu: Collection = {
  id: "hf-fineweb-edu", repo: "HuggingFaceFW/fineweb-edu", revision: "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
  license: "ODC-By-1.0", attribution: "Hugging Face FineWeb team; source web pages collected by Common Crawl",
  shards: [
    ["sample/10BT/000_00000.parquet", 2152819114, "b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871"],
    ["sample/10BT/001_00000.parquet", 2152222432, "3fcf2dc69cd52503986276d3d2d26a8c356d0f2ea28a0de4fdbda8cf87755693"],
    ["sample/10BT/002_00000.parquet", 2151796315, "547ae182d132c9f06b6ce63149567208ea9f57630bfd9b1a2938e504f0c9ebd7"],
    ["sample/10BT/003_00000.parquet", 2152437524, "22184e6eb25759ddd97783751ffc73e1705dfa2542e630dae1f2a8bac8ee6ddb"],
    ["sample/10BT/004_00000.parquet", 2152338550, "33557ddd87a07a4ae6fcaf7a4789c7b484e5cc0c273ca12a65b74200e6d8748b"],
    ["sample/10BT/005_00000.parquet", 2152189947, "e08d79927ecb377786572cd854817c748ceb8880878b1a0eb91abf8c85d505ea"],
    ["sample/10BT/006_00000.parquet", 2152689867, "554fa2613c9261d6c9c396caab881de3160175794c6c3e1856bf28a0e9cb9b76"],
    ["sample/10BT/007_00000.parquet", 2150686637, "4b7d1f697d4afff7f5f65cb7aa4d83acc6db716da4d46ea23399d0c50608c6e3"],
    ["sample/10BT/008_00000.parquet", 2151274846, "a6d9dcc0c72ecd7c7f0173c2d06b3a4249a2ccaa94961469d1a522ca689bbf1a"],
    ["sample/10BT/009_00000.parquet", 2151913277, "f836cd3c70b95776699eb6c356b2dbf702816e25dcf39992f5c80a29029d23c3"],
    ["sample/10BT/010_00000.parquet", 2152798864, "e5a2eae25f057f0856a10bfae314c6ca8ea8bb08456d2131e9e89b2b8305e2f6"],
    ["sample/10BT/011_00000.parquet", 2152323681, "db71cf0425bb3d1813a09f12ff1acd6dabdfb91a2e4f141960254ee5a7f036e7"],
    ["sample/10BT/012_00000.parquet", 2152069689, "08b47a3e1c25161f796d2f8dbf99ccf60affdebdcea4910833d0d5783315551f"],
    ["sample/10BT/013_00000.parquet", 540632672, "b393f51fefab26cd6f4c8f65707c1924f6666c4961a0ebebe04bb57f7ec832de"]
  ]
};
const pileShard: Collection = {
  id: "hf-pile-00", repo: "monology/pile-uncopyrighted", revision: "3be90335b66f24456a5d6659d9c8d208c0357119",
  license: "Other; see the publisher's dataset card and underlying source terms",
  attribution: "Monology's filtered Pile collection; EleutherAI and the original source contributors", kind: "zstd",
  shards: [["train/00.jsonl.zst", 11152428427, "d272462df195e2776402e360f9904ada38d44d10942de826b821d0dd1eafd2c0", 34437661236]]
};
const collections = [tinyStories, ultraChat, fineWebEdu, pileShard];
const cardUrl = (collection: Collection): string =>
  `https://huggingface.co/datasets/${collection.repo}/blob/${collection.revision}/README.md`;
const sourceId = (collection: Collection, index: number): string => `${collection.id}-${index}`;

export const HUGGING_FACE_STARTER_SOURCES: Record<string, StarterMaterialSource> = Object.fromEntries(
  collections.flatMap(collection => collection.shards.map(([path, bytes, sha256, expandedBytes], index) => [
    sourceId(collection, index), {
      filename: `${collection.id}-${path.split("/").at(-1)!}`,
      url: `https://huggingface.co/datasets/${collection.repo}/resolve/${collection.revision}/${path}`,
      observedBytes: bytes, maximumBytes: bytes, kind: collection.kind ?? "parquet", sha256, huggingFace: true,
      ...(expandedBytes === undefined ? {} : { expandedBytes }),
      attribution: collection.attribution, license: collection.license, licenseUrl: cardUrl(collection)
    } satisfies StarterMaterialSource
  ]))
);

function size(collection: Collection, id: "small" | "medium" | "large", count: number, detail: string): StarterMaterial["tiers"][number] {
  const shards = collection.shards.slice(0, count);
  const bytes = shards.reduce((total, shard) => total + shard[1], 0);
  return { id, label: id === "small" ? "Small" : id === "medium" ? "Medium" : "Large", detail,
    downloadBytes: bytes, maxDownloadBytes: bytes, fileCount: shards.length,
    ...(shards.every(shard => shard[3] !== undefined)
      ? { archiveBytes: bytes, expandedBytes: shards.reduce((total, shard) => total + shard[3]!, 0) } : {}),
    sourceIds: shards.map((_, index) => sourceId(collection, index)) };
}
const storageNote = "Compressed Parquet files are streamed directly. Decoding and learning need additional resources; file and download sizes are not RAM requirements.";

export const HUGGING_FACE_STARTER_CATALOG: StarterMaterial[] = [
  {
    id: tinyStories.id, title: "TinyStories · original shards",
    description: "Short, synthetic English stories with a small vocabulary, fetched directly from the original dataset publisher.",
    modalities: ["text"], license: tinyStories.license, sourceUrl: cardUrl(tinyStories), storageNote,
    tiers: [
      size(tinyStories, "small", 1, "1 complete training shard"),
      size(tinyStories, "medium", 2, "2 complete training shards"),
      size(tinyStories, "large", 5, "All 4 training shards plus validation. Learning the validation split means it cannot serve as a held-out evaluation.")
    ]
  },
  {
    id: ultraChat.id, title: "UltraChat 200k · original shards",
    description: "Filtered synthetic conversations with user and assistant roles, fetched directly from the original dataset publisher.",
    modalities: ["text"], license: ultraChat.license, sourceUrl: cardUrl(ultraChat), storageNote,
    tiers: [
      size(ultraChat, "small", 1, "1 complete conversation training shard"),
      size(ultraChat, "medium", 2, "2 complete conversation training shards"),
      size(ultraChat, "large", 4, "All 3 SFT training shards plus test_sft. Learning the test split means it cannot serve as a held-out evaluation.")
    ]
  },
  {
    id: fineWebEdu.id, title: "FineWeb-Edu · original shards",
    description: "Educational web text from the publisher's 10-billion-token sample. Even Small is a substantial download and learning workload.",
    modalities: ["text"], license: fineWebEdu.license, sourceUrl: cardUrl(fineWebEdu), storageNote,
    tiers: [
      size(fineWebEdu, "small", 1, "1 complete educational-text shard"),
      size(fineWebEdu, "medium", 4, "4 complete educational-text shards"),
      size(fineWebEdu, "large", 14, "All 14 shards of the 10-billion-token sample")
    ]
  },
  {
    id: pileShard.id, title: "The Pile uncopyrighted · shard 00",
    description: "Mixed text from the publisher's filtered Pile collection. This complete shard is available in Large and needs substantial disk space.",
    modalities: ["text"], license: pileShard.license, sourceUrl: cardUrl(pileShard),
    storageNote: "Zstandard-compressed JSONL is downloaded and unpacked before learning. Disk space is checked for both files; the displayed sizes are not RAM requirements.",
    tiers: [size(pileShard, "large", 1, "Complete shard 00; approximately 11.2 GB to download and 34.4 GB unpacked")]
  }
];
