/** Real outer-document/SQLite census+RAM read under an actual received source.
 * All turn/document data are synthetic; no neural brain is created or loaded.
 */
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_CONFIG, type ThoughtTrace } from "../src/shared/types";
import { BrainRepository, DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import { ConversationLedger } from "../src/main/conversationLedger";
import { BrainActivityLedger } from "../src/main/brainActivityLedger";
import { AdmittedChatOutputReceive } from "../src/main/chatOutputReceive";
import { issueChatOutputDocumentRead, type ChatOutputDocumentRead } from "../src/main/chatOutputDocumentRead";
import { chatReceiveFixture, transferChatFrames } from "./fixtures/chatOutputReceive";

const fixtures: Awaited<ReturnType<typeof chatReceiveFixture>>[] = [];
afterEach(async () => { for (const f of fixtures.splice(0)) await f.close(); });
async function fixture() {
  const f = await chatReceiveFixture(); fixtures.push(f);
  const repository = new BrainRepository(f.root);
  await repository.toolPermissionStore.initializeIdentity("brain", DEFAULT_TOOL_PERMISSIONS);
  const conversation = await ConversationLedger.open(f.brainDirectory, "brain");
  conversation.append([{ kind: "trace", value: { id: "outer-trace", createdAt: "2026-10-29T00:00:00Z",
    input: "older source", note: "z".repeat(1024 * 1024) } as unknown as ThoughtTrace }]); conversation.close();
  const activity = await BrainActivityLedger.open(f.brainDirectory, "brain"); activity.close();
  const path = join(f.brainDirectory, "brain.json");
  await writeFile(path, JSON.stringify({ id: "brain", releaseFormat: "stable-1.0", name: "CURRENT outer name",
    config: { ...DEFAULT_CONFIG, name: "CURRENT outer name", systemRamMode: "manual", systemRamSharePercent: 75 },
    readiness: { state: "ready" }, messages: [], traces: [], journal: [], trainingSources: [],
    provenance: { originKind: "ground-up", randomInitialization: false } }));
  const value = f.build(), proof = await f.expectation.require(value.delivery, value.begin.requestId, "chat", f.child); f.track(() => proof.close());
  const lease = await f.reserve(value.body.length); f.track(() => lease.endAllocationPhase());
  const receiver = new AdmittedChatOutputReceive(value.begin, "9".repeat(32), lease, proof, () => undefined);
  f.track(async () => { receiver.fail(); await receiver.endAllocationPhase(); });
  const received = transferChatFrames(value, receiver.receiveId, row => receiver.consume(row)) as { complete: true; source: Parameters<typeof issueChatOutputDocumentRead>[0] };
  return { f, repository, receiver, source: received.source, path };
}

describe("actual admitted current output document", () => {
  it("censuses rich current ledger bytes before hydration and preserves current name/config without generic get or migration", async () => {
    const x = await fixture(), generic = vi.spyOn(x.repository, "get").mockRejectedValue(new Error("no generic rich read"));
    const read = issueChatOutputDocumentRead(x.source, x.repository.toolPermissionStore, x.f.registry, x.f.child.pid!, x.f.measure, () => undefined);
    x.f.track(() => read.close()); await read.prepare();
    const beforeHydration = x.f.db.prepare("SELECT SUM(bytes) AS n FROM leases").get()!.n;
    expect(Number(beforeHydration)).toBeGreaterThan(64 * 1024 * 1024);
    const brain = await x.repository.readForChatOutput(read);
    expect(brain.name).toBe("CURRENT outer name"); expect(brain.config.systemRamSharePercent).toBe(75);
    expect(brain.traces).toHaveLength(1); expect((brain.traces[0] as unknown as { note: string }).note).toHaveLength(1024 * 1024);
    expect(generic).not.toHaveBeenCalled();
    await read.closeSources();
    expect(x.f.db.prepare("SELECT SUM(bytes) AS n FROM leases").get()!.n).toBe(beforeHydration);
    await read.close(); await x.receiver.endAllocationPhase();
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("refuses a current document that changes inside the real census/admission callback", async () => {
    const x = await fixture(); let calls = 0;
    const read = issueChatOutputDocumentRead(x.source, x.repository.toolPermissionStore, x.f.registry, x.f.child.pid!, async () => {
      if (++calls === 2) await writeFile(x.path, '{"raw":"replaced after census"}');
      return x.f.measure();
    }, () => undefined);
    x.f.track(() => read.close());
    await expect(read.prepare()).rejects.toThrow(/changed during.*admitted source read/);
    await read.close(); x.source.require(); await x.receiver.endAllocationPhase();
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("retains its actual read owner on failure before rich parsing instead of dropping receive custody", async () => {
    const x = await fixture();
    const read: ChatOutputDocumentRead = issueChatOutputDocumentRead(x.source, x.repository.toolPermissionStore, x.f.registry,
      x.f.child.pid!, async () => { throw new Error("actual metadata RAM unavailable"); }, () => undefined);
    x.f.track(() => read.close());
    const failure = await read.prepare().catch(error => error);
    expect(failure.retirementOwner).toBe(read); expect(failure.chatDocumentReadPending).toBe(true);
    await expect(x.repository.readForChatOutput(read)).rejects.toThrow(/actual rich-data admission/);
    x.source.require(); await read.close(); await x.receiver.endAllocationPhase();
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });
});
