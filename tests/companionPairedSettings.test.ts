import { expect, it } from "vitest";
import { CompanionAccess, type CompanionAccessHost } from "../src/main/companionAccess";
import { StudioSettingsService } from "../src/main/studioSettingsService";

it("applies an advanced setting only after every exact page is approved on its paired device", async () => {
  const settings = new StudioSettingsService();
  let applied = 0, desktopApprovals = 0;
  settings.register({ id: "fixture.configure", label: "Current fixture settings", scope: "installation", mutates: true,
    inputSchema: { type: "object", additionalProperties: false, properties: { enabled: { type: "boolean" } }, required: ["enabled"] },
    prepare: async () => ({ revision: 1, completeSource: "source".repeat(4_000) }),
    execute: async (context, args) => {
      await context.authority!.assertCurrent();
      applied += 1;
      return { enabled: args.enabled };
    } });
  const access = new CompanionAccess({ settings, assertWritable: () => undefined,
    approve: async () => { desktopApprovals += 1; return true; } } as unknown as CompanionAccessHost);
  const brain = { id: "brain", name: "Brain" } as Parameters<CompanionAccess["change"]>[0];
  const device = { id: "phone", name: "Phone" }, lifetime = new AbortController();
  const pairing = { signal: lifetime.signal, assertCurrent: () => undefined };
  const invoke = (body: Record<string, unknown>) => access.change(brain, device, body, () => undefined,
    new AbortController().signal, true, pairing);
  const catalog = await access.settingsCatalog(brain.id, lifetime.signal, pairing.assertCurrent);
  expect(catalog.catalog).toMatchObject({ operations: [{ id: "fixture.configure", scope: "installation" }] });
  let result = await invoke({ kind: "studio-setting", operation: "fixture.configure", action: "change", arguments: { enabled: true } });
  let pages = 0;
  while (result.state === "review-required") {
    expect(applied).toBe(0);
    pages += 1;
    result = await invoke({ kind: "confirm-review", reviewId: result.review.id,
      pageSha256: result.review.pageSha256, confirmed: true });
  }
  expect(pages).toBeGreaterThan(1);
  expect(result).toMatchObject({ state: "applied", result: { enabled: true } });
  expect(applied).toBe(1);
  expect(desktopApprovals).toBe(0);
});

it("invalidates a reviewed settings mutation if the registered source state changes", async () => {
  const settings = new StudioSettingsService();
  let revision = 1, applied = 0;
  settings.register({ id: "fixture.change", label: "Fixture", mutates: true,
    inputSchema: { type: "object", additionalProperties: false, properties: {} },
    prepare: async () => ({ revision }), execute: async () => { applied += 1; } });
  const access = new CompanionAccess({ settings, approve: async () => { throw new Error("No desktop review"); } } as unknown as CompanionAccessHost);
  const brain = { id: "brain", name: "Brain" } as Parameters<CompanionAccess["change"]>[0];
  const signal = new AbortController().signal, pairing = { signal, assertCurrent: () => undefined };
  const first = await access.change(brain, { id: "phone", name: "Phone" },
    { kind: "studio-setting", operation: "fixture.change", action: "change", arguments: {} }, () => undefined, signal, true, pairing);
  if (first.state !== "review-required") throw new Error("Missing exact review");
  revision += 1;
  await expect(access.change(brain, { id: "phone", name: "Phone" }, { kind: "confirm-review", reviewId: first.review.id,
    pageSha256: first.review.pageSha256, confirmed: true }, () => undefined, signal, true, pairing)).rejects.toThrow(/changed/);
  expect(applied).toBe(0);
});
