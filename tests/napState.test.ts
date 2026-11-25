import { expect, it } from "vitest";
import { validateNapState } from "../src/main/napState";

const path = "decoder.blocks.0.feed_forward";
const owners = [0, 1].flatMap(index => [`${path}.nap_levels.0.experts.${index}.a`, `${path}.nap_levels.0.experts.${index}.b`, `${path}.nap_levels.0.routes.${index}`]);
const state = () => ({ format: "omni-nap-state", version: 1, feedForwards: [{ modulePath: path,
  levels: [{ activeExperts: [0, 1], observedTokens: 8, lastUpdateTokens: 4, resetCount: 1 }] }] });

it("does not introduce a mode/state into never-Nap brains", () => {
  expect(() => validateNapState(undefined, ["decoder.blocks.0.feed_forward.up"])).not.toThrow();
});
it("preserves exact inactive/active contacts and cadence without mutating them", () => {
  const value = state(), before = JSON.stringify(value);
  expect(() => validateNapState(value, owners)).not.toThrow(); expect(JSON.stringify(value)).toBe(before);
  value.feedForwards[0]!.levels[0]!.activeExperts = [0];
  expect(() => validateNapState(value, owners)).not.toThrow();
  value.feedForwards[0]!.levels[0]!.activeExperts = [];
  expect(() => validateNapState(value, owners)).toThrow();
});
it("refuses missing masks instead of reactivating a trained brain", () => {
  expect(() => validateNapState(undefined, owners)).toThrow(/silently reactivated/);
  expect(() => validateNapState({ ...state(), feedForwards: [] }, owners)).toThrow(/cover/);
});
it("rejects wrong expert sets, future counters and foreign levels", () => {
  for (const activeExperts of [[1, 0], [1, 1], [2], [-1], [.5]]) {
    const value = state(); value.feedForwards[0]!.levels[0]!.activeExperts = activeExperts;
    expect(() => validateNapState(value, owners)).toThrow();
  }
  const future = state(); future.feedForwards[0]!.levels[0]!.lastUpdateTokens = 9;
  expect(() => validateNapState(future, owners)).toThrow(/counter/);
  const foreign = state(); foreign.feedForwards[0]!.modulePath += ".other";
  expect(() => validateNapState(foreign, owners)).toThrow(/foreign/);
  const duplicate = state(); duplicate.feedForwards.push(structuredClone(duplicate.feedForwards[0]!));
  expect(() => validateNapState(duplicate, owners)).toThrow(/cover/);
});
