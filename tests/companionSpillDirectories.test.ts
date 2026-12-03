import { mkdtemp, mkdir, rename, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { CompanionSpillDirectories } from "../src/main/companionSpillDirectories";

it("browses directory-only metadata and binds one-use native grants to exact pairing and source", async () => {
  const area = await mkdtemp(join(tmpdir(), "omni-companion-folders-"));
  const lifetime = new AbortController(), picker = new CompanionSpillDirectories();
  const authority = { signal: lifetime.signal, assertCurrent() {} };
  const source = { brainId: "brain", deviceId: "phone", configSha256: "a".repeat(64), path: area };
  try {
    await mkdir(join(area, "dataset"));
    const page = await picker.browse(source, authority);
    expect(page.entries.map(row => row.name)).toEqual(["dataset"]);
    const selection = [{ reviewId: page.review.id, pathSha256: page.review.pathSha256 }];
    await expect(picker.consume("brain", "other-phone", source.configSha256, selection, async () => {})).rejects.toThrow();
    const grant = await picker.consume("brain", "phone", source.configSha256, selection, async () => {});
    expect(grant.paths).toEqual([page.path]);
    await grant.assertCurrent();
    await expect(picker.consume("brain", "phone", source.configSha256, selection, async () => {})).rejects.toThrow();
    lifetime.abort();
    await expect(grant.assertCurrent()).rejects.toThrow();
  } finally { await rm(area, { recursive: true, force: true }); }
});

it("rejects a folder substituted after the exact review", async () => {
  const area = await mkdtemp(join(tmpdir(), "omni-companion-source-"));
  const picker = new CompanionSpillDirectories(), lifetime = new AbortController();
  const selected = join(area, "selected");
  try {
    await mkdir(selected);
    const page = await picker.browse({ brainId: "brain", deviceId: "phone", configSha256: "b".repeat(64), path: selected },
      { signal: lifetime.signal, assertCurrent() {} });
    await rename(selected, join(area, "previous")); await mkdir(selected);
    await expect(picker.consume("brain", "phone", "b".repeat(64), [{ reviewId: page.review.id,
      pathSha256: page.review.pathSha256 }], async () => {})).rejects.toThrow("changed");
  } finally { await rm(area, { recursive: true, force: true }); }
});
