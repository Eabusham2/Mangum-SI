/** Current masks/cadence are part of this brain, not an enable switch or a new model. */
type Row = Record<string, unknown>;
function record(value: unknown, keys: readonly string[]): Row {
  if (!value || typeof value !== "object" || Array.isArray(value) || ![Object.prototype, null].includes(Object.getPrototypeOf(value)))
    throw new Error("Nap state requires plain data.");
  const fields = Object.getOwnPropertyDescriptors(value);
  if (Reflect.ownKeys(fields).length !== keys.length || keys.some(key => !fields[key]?.enumerable || !("value" in fields[key]!)))
    throw new Error("Nap state field closure differs.");
  return value as Row;
}
const integer = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;

/** Call only with the already verified native owner inventory, never claimed counts. */
export function validateNapState(value: unknown, ownerNames: readonly string[]): void {
  const layout = new Map<string, Map<number, Set<number>>>();
  for (const name of ownerNames) {
    const match = /^(.*\.feed_forward)\.nap_levels\.(0|[1-9]\d*)\.experts\.(0|[1-9]\d*)\.a$/.exec(name);
    if (!match) continue;
    const level = Number(match[2]), expert = Number(match[3]);
    if (!integer(level) || !integer(expert)) throw new Error("Nap owner index exceeds exact arithmetic.");
    const levels = layout.get(match[1]!) ?? new Map<number, Set<number>>();
    const experts = levels.get(level) ?? new Set<number>();
    experts.add(expert); levels.set(level, experts); layout.set(match[1]!, levels);
  }
  if (value === undefined || value === null) {
    if (layout.size) throw new Error("Nap-trained state is missing its current masks; it cannot be silently reactivated.");
    return;
  }
  const state = record(value, ["format", "version", "feedForwards"]);
  if (state.format !== "omni-nap-state" || state.version !== 1 || !Array.isArray(state.feedForwards) || state.feedForwards.length !== layout.size)
    throw new Error("Nap state does not cover its actual memory levels.");
  let previousPath = "";
  for (const raw of state.feedForwards) {
    const ffn = record(raw, ["modulePath", "levels"]), path = ffn.modulePath;
    const levels = typeof path === "string" ? layout.get(path) : undefined;
    if (typeof path !== "string" || path <= previousPath || !levels || !Array.isArray(ffn.levels) || ffn.levels.length !== levels.size)
      throw new Error("Nap state has a missing, reordered or foreign FFN.");
    previousPath = path;
    for (const [index, raw] of ffn.levels.entries()) {
      const level = record(raw, ["activeExperts", "observedTokens", "lastUpdateTokens", "resetCount"]), experts = levels.get(index);
      if (!experts || [...experts].sort((a, b) => a - b).some((id, ordinal) => id !== ordinal) ||
          !Array.isArray(level.activeExperts) || level.activeExperts[0] !== 0 || !integer(level.observedTokens) || !integer(level.lastUpdateTokens) ||
          !integer(level.resetCount) || level.lastUpdateTokens > level.observedTokens)
        throw new Error("Nap state counters or physical expert extent differ.");
      let previous = -1;
      for (const id of level.activeExperts) {
        if (!integer(id) || id <= previous || !experts.has(id)) throw new Error("Nap active experts must be a sorted unique subset of actual contacts.");
        previous = id;
      }
    }
  }
}
