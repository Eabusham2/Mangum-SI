import { expect, it, vi } from "vitest";
import { issueUnlearningSourceAdmission, privateUnlearningTransportParameters, UnlearningSourceAdmission } from "../src/main/unlearningSourceAdmission";

it("injects cleanup authority only for its actual child, owner and nonlearning methods", async () => {
  const child = {}, guard = vi.fn(async () => undefined), token = "a".repeat(64);
  const scope = issueUnlearningSourceAdmission({ brainId: "brain", operationId: "operation", token }, child, guard);
  const original = { brainId: "brain", requestId: "request" };
  expect(await privateUnlearningTransportParameters(scope, child, "weight_unlearning_sources", original)).toEqual({ ...original, __unlearningOperationToken: token });
  expect(original).not.toHaveProperty("__unlearningOperationToken");
  for (const [actor, method, params] of [[{}, "weight_unlearning_sources", original], [child, "evolution.promote", original],
    [child, "train", original], [child, "weight_program", { brainId: "other" }],
    [child, "weight_program", { ...original, __unlearningOperationToken: token }]] as const)
    await expect(privateUnlearningTransportParameters(scope, actor, method, params)).rejects.toThrow();
  expect(() => new UnlearningSourceAdmission(Symbol())).toThrow("Main-issued");
  expect(() => JSON.stringify(scope)).toThrow("not portable");
  scope.close(); await expect(privateUnlearningTransportParameters(scope, child, "weight_program", original)).rejects.toThrow();
});

it("rechecks the actual authority before returning private dispatch parameters", async () => {
  const child = {}, scope = issueUnlearningSourceAdmission({ brainId: "brain", operationId: "operation", token: "a".repeat(64) }, child,
    async () => { throw new Error("Permission revoked"); });
  await expect(privateUnlearningTransportParameters(scope, child, "weight_program", { brainId: "brain" })).rejects.toThrow("Permission revoked");
  await expect(privateUnlearningTransportParameters({} as UnlearningSourceAdmission, child, "weight_program", { brainId: "brain" })).rejects.toThrow();
});
