import { createHash } from "node:crypto";
import { expect, it } from "vitest";
import { canonicalBasicData } from "../src/main/basicNativeArchitecture";
import { checkedMiniFactorSelection } from "../src/main/miniFactorInstallation";

it("binds a Mini practice installation to its exact training proof rather than a factor journal", () => {
  const sha = (value: string) => value.repeat(64), operationId = "mini-practice-install";
  const expected = { brainId: "mini-owner", candidateId: "candidate", operation: "promote" as const,
    evaluationSha256: sha("a"), baselineSha256: sha("b"), practiceTrainingProofSha256: sha("f"),
    before: { stateChecksum: sha("c"), parameterChecksum: sha("d") },
    after: { stateChecksum: sha("e"), parameterChecksum: sha("1") } };
  const body = { ...expected, format: "omni-mini-factor-install-selection", version: 1, operationId,
    before: { ...expected.before, rootSha256: sha("2") }, after: { ...expected.after, rootSha256: sha("3") },
    recordSha256: sha("4"), evaluationFileSha256: sha("5") };
  const seal = (value: object) => ({ ...value, selectionSha256: createHash("sha256").update(canonicalBasicData(value)).digest("hex") });
  expect(checkedMiniFactorSelection(seal(body), expected, operationId).practiceTrainingProofSha256).toBe(sha("f"));
  expect(() => checkedMiniFactorSelection(seal({ ...body, practiceTrainingProofSha256: sha("6") }), expected, operationId)).toThrow();
  expect(() => checkedMiniFactorSelection(seal({ ...body, factorJournalSha256: sha("7") }), expected, operationId)).toThrow();
  const { practiceTrainingProofSha256: _proof, ...manual } = expected;
  expect(() => checkedMiniFactorSelection(seal(body), manual, operationId)).toThrow();
});
