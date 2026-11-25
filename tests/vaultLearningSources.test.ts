import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { DatasetManifestStore, detectDatasetFormat } from "../src/main/dataIngestion";
import { EXPERIENCE_UPLOADS } from "../src/shared/uploadSupport";

const roots: string[] = [];
afterEach(async () => {
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true });
});
const sha = (value: string | Buffer): string => createHash("sha256").update(value).digest("hex");

/** Manifest/source components only. The synthetic media below is inventoried,
 * not decoded, and no brain or learning worker is created or run. */
describe("Obsidian vaults use the shared learning-material path", () => {
  it("offers vault note formats in the same file filter and text parser used at both stages", () => {
    expect(EXPERIENCE_UPLOADS.files.extensions).toEqual(expect.arrayContaining([
      "md", "markdown", "txt", "canvas", "base", "png", "wav", "mp4"
    ]));
    for (const filename of ["note.md", "note.MARKDOWN", "note.txt", "Ideas.CANVAS", "Tasks.BASE"])
      expect(detectDatasetFormat(filename)).toBe("text");
  });

  it("commits the same nested notes and media for initial and later manifest staging without vault settings or plugins", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-vault-learning-")); roots.push(root);
    const vault = join(root, "selected-vault");
    const sources: Record<string, string | Buffer> = {
      "Home.md": "# Home\nSee [[Nested/Journal]] and ![[Attachments/photo.png]].\n",
      "Nested/Journal.markdown": "A nested note kept as learning material.\n",
      "Nested/Reminder.txt": "Remember this text note.\n",
      "Maps/Ideas.canvas": '{"nodes":[{"id":"idea","type":"text","text":"A connected idea"}],"edges":[]}',
      "Queries/Tasks.base": 'filters:\n  and:\n    - file.ext == "md"\nviews:\n  - type: table\n    name: Tasks\n',
      "Attachments/photo.png": Buffer.from("synthetic image source; manifest test only"),
      "Attachments/voice.wav": Buffer.from("synthetic audio source; manifest test only"),
      "Attachments/clip.mp4": Buffer.from("synthetic video source; manifest test only")
    };
    const ignored: Record<string, string> = {
      ".obsidian/workspace.json": '{"layout":"not training material"}',
      ".obsidian/plugins/example/main.js": "throw new Error('vault plugins must not execute');",
      ".obsidian/plugins/example/data.json": '{"secret":"not training material"}',
      ".trash/Deleted.md": "Deleted notes are not selected learning material."
    };
    for (const [relativePath, content] of Object.entries({ ...sources, ...ignored })) {
      const path = join(vault, relativePath); await mkdir(dirname(path), { recursive: true });
      await writeFile(path, content);
    }
    const store = new DatasetManifestStore(brainId => join(root, brainId));
    const inventories = [];
    for (const brainId of ["initial-stage", "later-stage"]) {
      await mkdir(join(root, brainId));
      const manifest = await store.create(brainId, [vault]);
      const entries = [];
      for await (const entry of store.entries(brainId, manifest.id)) entries.push(entry);
      expect(entries).toHaveLength(Object.keys(sources).length);
      expect(entries.every(entry => !entry.rejection)).toBe(true);
      expect(entries.map(entry => entry.relativePath).sort()).toEqual(Object.keys(sources).sort());
      for (const entry of entries) {
        expect(entry.contentSha256).toBe(sha(sources[entry.relativePath]!));
        expect(entry.format).toBe(entry.relativePath.endsWith(".png") ? "image" :
          entry.relativePath.endsWith(".wav") ? "audio" : entry.relativePath.endsWith(".mp4") ? "video" : "text");
      }
      inventories.push(entries.map(({ relativePath, format, contentSha256 }) => ({ relativePath, format, contentSha256 })));
    }
    expect(inventories[1]).toEqual(inventories[0]);
    for (const [relativePath, content] of Object.entries({ ...sources, ...ignored }))
      expect(await readFile(join(vault, relativePath))).toEqual(Buffer.isBuffer(content) ? content : Buffer.from(content));
  });
});
