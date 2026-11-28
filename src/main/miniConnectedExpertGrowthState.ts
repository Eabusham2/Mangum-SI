/** Root-selected format-9 append DATA, not a Worker mutation authorization. */
export const MINI_CONNECTED_EXPERT_GROWTH_FIELD = "expertGrowth";
const FORMAT = "omni-mini-connected-expert-growth";
type Row = Record<string, unknown>;
const row = (value: unknown): Row => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Connected Mini expert growth needs closed Root data.");
  return value as Row;
};
const keys = (value: Row, fields: readonly string[]) => Object.keys(value).length === fields.length && fields.every(key => Object.hasOwn(value, key));
const count = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
const sha = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);

export interface MiniConnectedExpertGrowth {
  readonly format: typeof FORMAT;
  readonly version: 1;
  readonly noveltyStreak: number;
  readonly regions: readonly Readonly<{ parentRootSha256: string; retainedExpertCount: number }>[];
  readonly births: readonly Readonly<{ regionIndex: number; expertIndex: number; evidenceSha256: string }>[];
}

export function checkedMiniConnectedExpertGrowth(value: unknown, parentRoots?: readonly string[]): Readonly<{
  wire: MiniConnectedExpertGrowth; currentCounts: readonly number[];
}> {
  const source = row(value);
  if (!keys(source, ["format", "version", "noveltyStreak", "regions", "births"]) || source.format !== FORMAT || source.version !== 1 ||
      !count(source.noveltyStreak) || !Array.isArray(source.regions) || source.regions.length < 2 || !Array.isArray(source.births) ||
      parentRoots !== undefined && source.regions.length !== parentRoots.length)
    throw new Error("Connected Mini expert growth has another closed Root protocol.");
  const regions = source.regions.map((value: unknown, index) => {
    const region = row(value), { parentRootSha256, retainedExpertCount } = region;
    if (!keys(region, ["parentRootSha256", "retainedExpertCount"]) || !sha(parentRootSha256) || !count(retainedExpertCount) ||
        parentRoots !== undefined && parentRootSha256 !== parentRoots[index])
      throw new Error("Connected Mini expert growth lost an exact retained parent or count.");
    return Object.freeze({ parentRootSha256, retainedExpertCount });
  });
  const currentCounts = regions.map(region => region.retainedExpertCount), seen = new Set<string>();
  const births = source.births.map((value: unknown) => {
    const item = row(value), { regionIndex, expertIndex, evidenceSha256 } = item;
    if (!keys(item, ["regionIndex", "expertIndex", "evidenceSha256"]) || !count(regionIndex) || regionIndex >= currentCounts.length ||
        !count(expertIndex) || expertIndex >= Number.MAX_SAFE_INTEGER || expertIndex !== currentCounts[regionIndex] ||
        !sha(evidenceSha256) || seen.has(evidenceSha256)) throw new Error("Connected Mini expert growth skipped an ordinal or duplicated replay evidence.");
    seen.add(evidenceSha256);
    currentCounts[regionIndex] = expertIndex + 1;
    return Object.freeze({ regionIndex, expertIndex, evidenceSha256 });
  });
  return Object.freeze({ wire: Object.freeze({ format: FORMAT, version: 1, noveltyStreak: source.noveltyStreak,
    regions: Object.freeze(regions), births: Object.freeze(births) }), currentCounts: Object.freeze(currentCounts) });
}
