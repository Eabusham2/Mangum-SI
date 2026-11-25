import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { DatasetManifestStore, detectDatasetFormat } from "../src/main/dataIngestion";
import { EXPERIENCE_UPLOADS } from "../src/shared/uploadSupport";
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
describe("skills imported as learning data", () => {
  it("offers skill packages and supporting scripts in the existing learning picker", () => {
    expect(EXPERIENCE_UPLOADS.files.extensions).toEqual(expect.arrayContaining(["skill", "zip", "md", "sh", "ps1", "svg"]));
    expect(detectDatasetFormat("example.SKILL")).toBe("archive");
    for (const path of ["SKILL.md", "check.sh", "check.ps1", "template.svg"]) expect(detectDatasetFormat(path)).toBe("text");
  });
  it("keeps nested assistant skill hierarchies and file hashes without importing account settings", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-skill-data-")); roots.push(root);
    const selected = join(root, "selected"), brain = join(root, "brain"); await mkdir(brain);
    for (const namespace of [".claude", ".agents", ".codex"]) {
      const skill = join(selected, namespace, "skills", "example"); await mkdir(join(skill, "references"), { recursive: true });
      await writeFile(join(skill, "SKILL.md"), "---\nname: example\ndescription: Data only\n---\nRead references/guide.md");
      await writeFile(join(skill, "references", "guide.md"), "Complete support material");
      await writeFile(join(selected, namespace, "account.json"), '"not selected skill data"');
    }
    const store = new DatasetManifestStore(() => brain), manifest = await store.create("brain", [selected]);
    const entries = [];
    for await (const entry of store.entries("brain", manifest.id)) entries.push(entry);
    expect(entries).toHaveLength(6);
    expect(entries.map(entry => entry.relativePath)).toEqual(expect.arrayContaining([".claude/skills/example/SKILL.md", ".agents/skills/example/references/guide.md", ".codex/skills/example/SKILL.md"]));
    expect(entries.every(entry => entry.format === "text" && /^[a-f0-9]{64}$/.test(entry.contentSha256 ?? ""))).toBe(true);
    expect(await readFile(join(selected, ".claude", "skills", "example", "SKILL.md"), "utf8")).toContain("Read references/guide.md");
  });
});
