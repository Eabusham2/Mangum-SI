import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { detachBuildSource } from "../src/renderer/src/buildSourceRemoval";

const root = resolve(import.meta.dirname, "..");

function read(relativePath: string): string {
  return readFileSync(resolve(root, relativePath), "utf8");
}

function readJson<T>(relativePath: string): T {
  return JSON.parse(read(relativePath)) as T;
}

describe("project integrity", () => {

  it("ships the noncommercial terms separately from commercial permission", () => {
    const packageDocument = readJson<{
      license: string;
      build: { extraResources: Array<{ from: string; to: string }> };
    }>("package.json");
    const noncommercial = read("LICENSE.md");
    const commercial = read("COMMERCIAL_LICENSE.md");
    const notices = read("THIRD_PARTY_NOTICES.md");

    expect(packageDocument.license).toBe("SEE LICENSE IN LICENSE.md");
    expect(noncommercial).toContain("PolyForm Noncommercial License 1.0.0");
    expect(noncommercial).toContain("Noncommercial Purpose");
    expect(commercial).toContain("Commercial and for-profit use");
    expect(notices).toContain("BitNet");
    expect(notices).toContain("snnTorch");
    expect(notices).toContain("NCPS");
    expect(notices).toContain("imageio-ffmpeg");
    expect(notices).toContain("GPL-2.0-or-later");
    expect(notices).toContain("corresponding-source");
    expect(read("licenses/imageio-ffmpeg-BSD-2-Clause.txt")).toContain(
      "Copyright (c) 2019-2025, imageio"
    );
    expect(read("licenses/GPL-2.0.txt")).toContain(
      "GNU GENERAL PUBLIC LICENSE"
    );
    expect(packageDocument.build.extraResources).toContainEqual({
      from: "THIRD_PARTY_NOTICES.md",
      to: "licenses/THIRD_PARTY_NOTICES.md"
    });
    expect(packageDocument.build.extraResources).toContainEqual({
      from: "licenses",
      to: "licenses"
    });
    expect(read("licenses/Ajv-MIT.txt")).toContain("MIT License");
  });

  it("keeps portable application resources free of local Python test caches", () => {
    const packageDocument = readJson<{
      build: {
        extraResources: Array<{ from: string; filter?: string[] }>;
      };
    }>("package.json");
    const engineResource = packageDocument.build.extraResources.find(
      (resource) => resource.from === "engine"
    );

    expect(engineResource?.filter).toEqual(
      expect.arrayContaining([
        "!tests{,/**/*}",
        "!**/__pycache__{,/**/*}",
        "!**/.pytest_cache{,/**/*}",
        "!**/.mypy_cache{,/**/*}",
        "!**/.ruff_cache{,/**/*}",
        "!**/*.pyc",
        "!**/*.pyo"
      ])
    );
  });

  it("requires provenance and license labels for every catalog entry", () => {
    const catalog = readJson<{
      schemaVersion: number;
      entries: Array<{
        id: string;
        kind: string;
        sourceUrl: string;
        license: string;
      }>;
    }>("catalog/catalog.json");

    expect(catalog.schemaVersion).toBe(1);
    expect(catalog.entries.length).toBeGreaterThanOrEqual(4);
    for (const entry of catalog.entries) {
      expect(entry.id).toMatch(/^[a-z0-9-]+$/);
      expect(["brain", "recipe", "dataset"]).toContain(entry.kind);
      expect(entry.sourceUrl.trim().length).toBeGreaterThan(0);
      expect(entry.license.trim().length).toBeGreaterThan(0);
    }
  });

  it("defines structured protocols and explicit permission defaults for every tool", () => {
    const catalog = readJson<{
      schemaVersion: number;
      tools: Array<{
        id: string;
        defaultGrant: string;
        actions: Record<string, { input: object; output: object }>;
      }>;
    }>("tools/catalog.json");

    expect(catalog.schemaVersion).toBe(1);
    expect(catalog.tools.map((tool) => tool.id)).toEqual(
      expect.arrayContaining([
        "system.files",
        "system.shell",
        "code.execute",
        "web.search",
        "web.fetch",
        "browser.automation",
        "device.input",
        "modality.imagine",
        "brain.history",
        "agent.fork",
        "source.self-modify"
      ])
    );
    for (const tool of catalog.tools) {
      expect(["off", "ask", "auto", "full"]).toContain(tool.defaultGrant);
      expect(Object.keys(tool.actions).length).toBeGreaterThan(0);
      for (const action of Object.values(tool.actions)) {
        expect(action.input).toBeTypeOf("object");
        expect(action.output).toBeTypeOf("object");
      }
    }
  });

  it("keeps a Build source selected until native custody permits detachment", async () => {
    const source = { id: "selected-source", kind: "file" };
    const selected = new Set([source.id]);
    const onDetached = (id: string) => { selected.delete(id); };
    await expect(detachBuildSource(source, async () => {
      throw new Error("Native source custody could not be retired.");
    }, onDetached)).rejects.toThrow("Native source custody could not be retired.");
    expect([...selected]).toEqual(["selected-source"]);
    // An already-absent native source can still be removed from this Build.
    await detachBuildSource(source, async () => false, onDetached);
    expect([...selected]).toEqual([]);
  });
});
