/** Exact registered evaluation closure of one owner; these are not learned roles. */
export const MINI_CONNECTED_NAP_EVALUATION = "napEvaluation";
const GEOMETRY = "evaluation/geometry-holdouts.json", DEVELOPMENT = "evaluation/nap-development.json";
const GEOMETRY_DATA = /^evaluation\/data\/[a-f0-9]{32}\.[A-Za-z0-9_-]{1,128}$/;
const NAP_TEXT = /^evaluation\/nap-data\/[a-f0-9]{32}\.jsonl$/;
const NAP_INDEX = /^evaluation\/nap-data\/[a-f0-9]{32}\.hashes$/;
const sha = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
const fail = (): never => { throw new Error("Connected Mini lost its exact registered Nap evaluation closure."); };
const row = (value: unknown): Record<string, unknown> => value && typeof value === "object" && !Array.isArray(value)
  ? value as Record<string, unknown> : fail();
const has = (value: Record<string, unknown>, fields: readonly string[]) =>
  Object.keys(value).length === fields.length && fields.every(key => Object.hasOwn(value, key));

export function checkedMiniConnectedNapEvaluation(value: unknown, brainId: string, architectureSha256: string) {
  const root = row(value), { directory, files } = root;
  if (!has(root, ["format", "version", "brainId", "architectureSha256", "directory", "geometryHoldoutRegistration", "napDevelopmentRegistration", "files"]) ||
      root.format !== "omni-mini-connected-nap-evaluation" || root.version !== 1 || root.brainId !== brainId ||
      root.architectureSha256 !== architectureSha256 || typeof directory !== "string" || !/^mini-connected-nap\/[a-f0-9]{32}$/.test(directory) ||
      !Array.isArray(files)) return fail();
  const declarations = new Map<string, string>();
  for (const [field, format, path] of [["geometryHoldoutRegistration", "omni-geometry-holdout-registration", GEOMETRY],
    ["napDevelopmentRegistration", "omni-nap-development-registration", DEVELOPMENT]] as const) {
    const ref = row(root[field]);
    if (!has(ref, ["format", "formatVersion", "manifestPath", "manifestSha256"]) || ref.format !== format ||
        ref.formatVersion !== 1 || ref.manifestPath !== path || !sha(ref.manifestSha256)) return fail();
    declarations.set(path, ref.manifestSha256);
  }
  let previous = "";
  const ordered = files.map(value => {
    const file = row(value), { path, bytes, sha256 } = file;
    if (!has(file, ["path", "bytes", "sha256"]) || typeof path !== "string" || path <= previous ||
        !Number.isSafeInteger(bytes) || typeof bytes !== "number" || bytes < 1 || !sha(sha256)) return fail();
    const declared = declarations.get(path);
    if (declared ? declared !== sha256 : ![GEOMETRY_DATA, NAP_TEXT, NAP_INDEX].some(pattern => pattern.test(path))) return fail();
    previous = path;
    return { path, bytes, sha256 };
  });
  if (ordered.length < 7 || [...declarations].some(([path]) => !ordered.some(file => file.path === path))) return fail();
  return { directory, files: ordered };
}

/** Re-derive the entire data/index census before copying a selected cohort. */
export function requireMiniConnectedNapManifestFiles(selection: ReturnType<typeof checkedMiniConnectedNapEvaluation>,
  geometryValue: unknown, developmentValue: unknown): void {
  const files = new Map(selection.files.map(file => [file.path, file]));
  const take = (path: unknown, digest: unknown, pattern: RegExp, bytes?: bigint) => {
    if (typeof path !== "string" || !pattern.test(path) || !sha(digest)) return fail();
    const file = files.get(path);
    if (!file || file.sha256 !== digest || (bytes !== undefined && BigInt(file.bytes) !== bytes)) return fail();
    files.delete(path);
  };
  const geometry = row(geometryValue), categories = row(geometry.categories), development = row(developmentValue);
  if (geometry.format !== "omni-registered-geometry-holdouts" || geometry.formatVersion !== 1 ||
      !has(categories, ["modality", "token", "tool"]) || development.format !== "omni-registered-nap-development" ||
      development.formatVersion !== 1 || !sha(development.holdoutBenchmarkSha256) ||
      !Array.isArray(development.files) || !development.files.length) return fail();
  files.delete(GEOMETRY); files.delete(DEVELOPMENT);
  for (const category of Object.values(categories)) {
    if (!Array.isArray(category) || !category.length) return fail();
    for (const value of category) {
      const ref = row(value);
      if (typeof ref.records !== "number" || !Number.isSafeInteger(ref.records) || ref.records < 1) return fail();
      take(ref.path, ref.sha256, GEOMETRY_DATA);
    }
  }
  for (const value of development.files) {
    const ref = row(value);
    if (typeof ref.path !== "string" || !NAP_TEXT.test(ref.path) || ref.recordIndexPath !== ref.path.slice(0, -6) + ".hashes" ||
        typeof ref.records !== "number" || !Number.isSafeInteger(ref.records) || ref.records < 1) return fail();
    take(ref.path, ref.sha256, NAP_TEXT);
    take(ref.recordIndexPath, ref.recordIndexSha256, NAP_INDEX, BigInt(ref.records) * 65n);
  }
  if (files.size) return fail();
}

export const MINI_CONNECTED_NAP_MANIFESTS = [GEOMETRY, DEVELOPMENT] as const;
