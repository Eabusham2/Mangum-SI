/** Real loopback transport with injected history only; no engine/model actions. */
import { EventEmitter } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MobileGateway } from "../src/main/mobileGateway";
import type { BrainDocument, ConversationLedgerPage } from "../src/shared/types";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const message = (id: string) => ({ id, role: "brain" as const, content: id, createdAt: "2026-10-25T00:00:00Z", status: "complete" as const });

async function fixture(ledger = true) {
  const root = await mkdtemp(join(tmpdir(), "omni-mobile-pages-")); roots.push(root);
  const conversationPage = vi.fn(async (brainId: string, beforeSequence?: number, _limit?: number): Promise<ConversationLedgerPage> => ({
    brainId, entries: [{ sequence: beforeSequence === undefined ? 300 : 100, id: "row", kind: "message", createdAt: "2026-10-25T00:00:00Z",
      attentionEpoch: 0, payloadSha256: "a".repeat(64), rowSha256: "b".repeat(64), message: message(beforeSequence === undefined ? "latest" : "earlier") }],
    totalEntries: 300, hasOlder: beforeSequence === undefined, headSequence: 300, headSha256: "c".repeat(64),
    ...(beforeSequence === undefined ? { nextBeforeSequence: 300 } : { beforeSequence })
  }));
  const gateway = new MobileGateway({ root, list: async () => [], get: async () => ({ messages: [message("legacy")] }) as BrainDocument,
    ...(ledger ? { conversationPage } : {}) }, { ingestPaths: async () => { throw new Error("No ingestion permitted in history fixture"); } },
    Object.assign(new EventEmitter(), { sendMobileTurn: async () => { throw new Error("No chat permitted in history fixture"); }, cancel: () => { throw new Error("No cancellation permitted in history fixture"); } }));
  const pairing = await gateway.startPairing({ allowLan: false });
  const base = `http://127.0.0.1:${pairing.port}`;
  const response = await fetch(`${base}/v1/pair`, { method: "POST", headers: { "content-type": "application/json", connection: "close" },
    body: JSON.stringify({ code: pairing.code, deviceName: "History-only fixture" }) });
  const { token } = await response.json() as { token: string };
  const read = (query = "") => fetch(`${base}/v1/brains/test-owner/messages${query}`, { headers: { authorization: `Bearer ${token}`, connection: "close" } });
  return { gateway, conversationPage, read };
}

describe("companion history cursor compatibility", () => {
  it("preserves recent-page defaults and consumes the advertised cursor and bounded page size", async () => {
    const f = await fixture();
    try {
      expect(await (await f.read()).json()).toMatchObject({ messages: [{ id: "latest" }], hasOlder: true, nextBeforeSequence: 300 });
      expect(f.conversationPage).toHaveBeenLastCalledWith("test-owner", undefined, 200);
      expect(await (await f.read("?beforeSequence=300&limit=80")).json()).toMatchObject({ messages: [{ id: "earlier" }], hasOlder: false });
      expect(f.conversationPage).toHaveBeenLastCalledWith("test-owner", 300, 80);
    } finally { await f.gateway.stop(); }
  });

  it("rejects malformed, repeated and unsafe cursors/limits before reading the ledger", async () => {
    const f = await fixture();
    try {
      for (const query of ["?beforeSequence=0", "?beforeSequence=-1", "?beforeSequence=1.5", "?beforeSequence=9007199254740992", "?beforeSequence=1&beforeSequence=2",
        "?limit=0", "?limit=201", "?limit=1e2", "?limit=", "?limit=10&limit=20"]) {
        const response = await f.read(query);
        expect(response.status, query).toBe(400);
        expect(await response.json()).toMatchObject({ error: expect.stringMatching(/history/) });
      }
      expect(f.conversationPage).not.toHaveBeenCalled();
    } finally { await f.gateway.stop(); }
  });

  it("keeps legacy recent history but refuses to pretend a missing ledger can paginate", async () => {
    const f = await fixture(false);
    try {
      expect(await (await f.read()).json()).toMatchObject({ messages: [{ id: "legacy" }], hasOlder: false });
      const response = await f.read("?beforeSequence=300"); expect(response.status).toBe(409);
      expect(await response.json()).toMatchObject({ error: expect.stringMatching(/conversation ledger/) });
    } finally { await f.gateway.stop(); }
  });
});
