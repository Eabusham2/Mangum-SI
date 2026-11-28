import { EventEmitter } from "node:events";
import { createHash } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { chromium } from "@playwright/test";
import { expect, it } from "vitest";
import { MobileGateway } from "../src/main/mobileGateway";
import type { MediaArtifactRegistry } from "../src/main/mediaArtifactRegistry";
import { DEFAULT_CONFIG, type BrainDocument } from "../src/shared/types";

type MediaHost = Pick<MediaArtifactRegistry, "listArtifacts" | "authorize">;

it("projects a paired brain's generated media and serves only its exact authorized byte ranges", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-companion-media-"));
  const source = join(root, "private-media.png"), data = Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", "base64");
  await writeFile(source, data);
  const sha256 = createHash("sha256").update(data).digest("hex"), raw = "omni-media://artifact/private/" + sha256;
  let blockAuthorization = false, entered!: () => void, allow!: () => void;
  const enteredAuthorization = new Promise<void>(resolve => { entered = resolve; });
  const allowAuthorization = new Promise<void>(resolve => { allow = resolve; });
  const gateway = new MobileGateway({
    root, list: async () => [{ id: "owner", name: "Media fixture" }] as never,
    get: async id => ({ id, messages: [], readiness: { state: "ready" }, config: DEFAULT_CONFIG } as unknown as BrainDocument)
  }, { ingestPaths: async () => { throw new Error("No learning here."); } },
  Object.assign(new EventEmitter(), { sendMobileTurn: async () => { throw new Error("No inference here."); }, cancel: () => 0 }));
  const media: MediaHost = {
    listArtifacts: async id => ({ brainId: id, totalArtifacts: 1, artifacts: [
      { id: "saved-image", brainId: id, modality: "image", mimeType: "image/png", bytes: data.length, sha256,
        createdAt: "2026-11-27T00:00:00.000Z", available: true, mediaUrl: raw }
    ] }),
    authorize: async input => {
      expect(input).toBe(raw);
      if (blockAuthorization) { entered(); await allowAuthorization; }
      return { path: source, mimeType: "image/png", size: data.length, sha256 };
    }
  };
  gateway.attachCompanionMedia(media);
  try {
    const first = await gateway.startPairing({ allowLan: false }), base = `http://127.0.0.1:${first.port}/v1`;
    const pair = async (code: string) => (await fetch(base + "/pair", { method: "POST", body: JSON.stringify({ code }) })).json();
    const alice = await pair(first.code), bob = await pair((await gateway.startPairing({ allowLan: false })).code);
    const get = (token: string, path: string, range?: string) => fetch(base + path, { headers: {
      authorization: `Bearer ${token}`, ...(range ? { range } : {})
    } });
    const path = "/brains/owner/generated-media", catalog = await get(alice.token, path);
    expect(catalog.status).toBe(200);
    const content = await catalog.text();
    expect(content).not.toContain(raw);
    expect(content).not.toContain(source);
    const preview = JSON.parse(content).artifacts[0];
    expect(preview).toMatchObject({ id: "saved-image", modality: "image", mimeType: "image/png", bytes: data.length });
    const asset = path + "/" + preview.playbackId;
    expect((await get(bob.token, asset)).status).toBe(404);
    expect((await get(alice.token, asset.replace("owner/", "other/"))).status).toBe(404);
    const result = await get(alice.token, asset, "bytes=2-6");
    expect(result.status).toBe(206);
    expect(result.headers.get("content-range")).toBe(`bytes 2-6/${data.length}`);
    expect(Buffer.from(await result.arrayBuffer())).toEqual(data.subarray(2, 7));
    const replaced = Buffer.from(data);
    const changedOffset = replaced.length - 9;
    replaced[changedOffset] = replaced[changedOffset]! ^ 1;
    await writeFile(source, replaced);
    expect((await get(alice.token, asset, "bytes=2-6")).status).toBe(404);
    await writeFile(source, data);
    blockAuthorization = true;
    const queued = get(alice.token, asset, "bytes=0-3").catch(() => undefined);
    await enteredAuthorization;
    await gateway.revoke(alice.device.id);
    blockAuthorization = false; allow();
    expect(await queued).toBeUndefined();
    expect((await get(alice.token, asset)).status).toBe(401);
    if (process.env.OMNI_BROWSER_TEST_CHROME) {
      const pairing = await gateway.startPairing({ allowLan: false });
      const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME, timeout: 8000 });
      try {
        const page = await browser.newPage();
        page.setDefaultTimeout(3500);
        await page.goto(`http://127.0.0.1:${pairing.port}/companion/`);
        await page.getByLabel("One-time code").fill(pairing.code);
        await page.getByRole("button", { name: "Pair", exact: true }).click();
        await page.getByRole("status").filter({ hasText: "Connected to Studio." }).waitFor();
        await page.getByText("Saved generated media", { exact: true }).click();
        await page.getByRole("button", { name: "Review generated media" }).click();
        await page.getByRole("button", { name: "Preview image" }).click();
        const image = page.getByRole("img", { name: "Saved generated image" });
        await image.waitFor();
        await expect.poll(() => image.evaluate((node: HTMLImageElement) => node.naturalWidth)).toBe(1);
      } finally { await browser.close(); }
    }
  } finally {
    allow();
    await gateway.stop();
    await rm(root, { recursive: true, force: true });
  }
}, 15_000);
