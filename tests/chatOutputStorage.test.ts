/** Actual admitted source/FS/SQLite storage accounting. Synthetic native turn
 * and process inventory; no learned model, Worker ACK or app-delivery claim. */
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { AdmittedChatOutputReceive, type ChatOutputReceiveSource } from "../src/main/chatOutputReceive";
import { HostResultStorageLease } from "../src/main/sharedResourceRegistry";
import { chatReceiveFixture, transferChatFrames } from "./fixtures/chatOutputReceive";

const fixtures: Awaited<ReturnType<typeof chatReceiveFixture>>[] = [];
const fixture = async () => { const value = await chatReceiveFixture(); fixtures.push(value); return value; };
afterEach(async () => { for (const value of fixtures.splice(0)) await value.close(); });
async function received(f: Awaited<ReturnType<typeof fixture>>, pendingIntents = false) {
  const value = f.build("actual-raw-rpc", { ...f.originalResult, actions: pendingIntents
    ? [{ kind: "tool", actionId: "unexecuted-original-intent", toolId: "calendar", input: { title: "Keep the proposal" } }] : [] });
  const proof = await f.expectation.require(value.delivery, value.begin.requestId, "chat", f.child);
  f.track(() => proof.close());
  const lease = await f.reserve(value.body.length); f.track(() => lease.endAllocationPhase());
  const receiver = new AdmittedChatOutputReceive(value.begin, "8".repeat(32), lease, proof, () => undefined);
  f.track(async () => { receiver.fail(); await receiver.endAllocationPhase(); });
  const output = transferChatFrames(value, receiver.receiveId, frame => receiver.consume(frame)) as { complete: true; result: unknown; source: ChatOutputReceiveSource };
  f.track(async () => { await f.registry.retireFailedHostResultStorage(output.source); });
  return { value, receiver, source: output.source, result: output.result };
}
async function finishActualReceive(receiver: AdmittedChatOutputReceive): Promise<void> {
  for (let attempt = 0; ; attempt++) {
    try { await receiver.endAllocationPhase(); return; }
    catch (error) {
      // Same exact holder, no credit/forged timestamp. A real millisecond RSS
      // sample may equal the split tick; the production gate remains closed
      // until this finite actual cleanup retry gets a strictly newer sample.
      if (attempt >= 2 || !(error instanceof Error) || !/newer actual Main-inclusive sample/.test(error.message)) throw error;
      await new Promise(resolve => setTimeout(resolve, 1));
    }
  }
}

describe("actual immutable Main chat-result disk custody", () => {
  it("durably publishes the exact original bytes and pending intent under a real native spill identity", async () => {
    const f = await fixture(), output = await received(f, true);
    const stored = await f.registry.reserveHostResultStorage(output.source);
    expect(stored).toBeInstanceOf(HostResultStorageLease); stored.requirePublished(output.source);
    expect(await readFile(stored.path)).toEqual(output.value.body);
    expect(JSON.parse((await readFile(stored.path)).toString()).actions[0].actionId).toBe("unexecuted-original-intent");
    expect(stored.path).toBe(join(f.brainDirectory, "engine", "host-chat-results", `${output.value.delivery.resultSha256}-${output.value.begin.bodyRawSha256}.json`));
    const row = f.db.prepare("SELECT state,identity,path,held FROM leases WHERE kind='spill'").get()!;
    expect(row.state).toBe("allocated"); expect(row.path).toBe(stored.path); expect(row.held).toBe(1);
    expect(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes).toBeGreaterThanOrEqual(output.value.body.length);
    await stored.releaseOpenBacking();
    expect(f.db.prepare("SELECT held FROM leases WHERE kind='spill'").get()!.held).toBe(0);
    await output.receiver.endAllocationPhase();
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
    expect(await readFile(stored.path)).toEqual(output.value.body); // RAM end does not delete durable work.
  });

  it("refuses the existing reviewed pool ceiling and retains the real read scope until failed-copy cleanup", async () => {
    const f = await fixture(), output = await received(f);
    f.db.prepare("UPDATE owners SET pool=1 WHERE owner='brain'").run();
    await expect(f.registry.reserveHostResultStorage(output.source)).rejects.toThrow(/reviewed shared app-data pool/);
    await expect(output.receiver.endAllocationPhase()).rejects.toThrow(/in-flight copy/);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='spill'").get()!.n).toBe(0);
    expect(await f.registry.retireFailedHostResultStorage(output.source)).toBe(true);
    const scope = output.source.openRead(); expect(scope.read(0, 1)[0]).toBe(123);
    // Close that newly acquired diagnostic borrow explicitly; no JSON flag
    // or failed storage attempt has permission to retire receive custody.
    expect(() => output.source.openRead()).toThrow(/exclusive/);
    scope.close(); await output.receiver.endAllocationPhase();
  });

  it("never overwrites or deletes a foreign file at the deterministic destination", async () => {
    const f = await fixture(), output = await received(f);
    const path = join(f.brainDirectory, "engine", "host-chat-results", `${output.value.delivery.resultSha256}-${output.value.begin.bodyRawSha256}.json`);
    await mkdir(dirname(path)); const foreign = Buffer.alloc(output.value.body.length, 120); await writeFile(path, foreign);
    await expect(f.registry.reserveHostResultStorage(output.source)).rejects.toThrow(/exact admitted immutable body/);
    expect(await readFile(path)).toEqual(foreign);
    await f.registry.retireFailedHostResultStorage(output.source);
    expect(await readFile(path)).toEqual(foreign);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='spill'").get()!.n).toBe(0);
  });

  it("reuses an already durable exact inode without charging or copying the body twice", async () => {
    const f = await fixture(), first = await received(f);
    const stored = await f.registry.reserveHostResultStorage(first.source);
    const charged = f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes;
    await stored.releaseOpenBacking(); await finishActualReceive(first.receiver);
    const second = await received(f), reused = await f.registry.reserveHostResultStorage(second.source);
    reused.requirePublished(second.source);
    expect(await readFile(reused.path)).toEqual(second.value.body);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM files").get()!.n).toBe(1);
    expect(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes).toBe(charged);
    await reused.releaseOpenBacking(); await finishActualReceive(second.receiver);
  });

  it("indexes the actual durable body and refuses a changed publication row without treating discovery as a source grant", async () => {
    const f = await fixture(), output = await received(f, true);
    const stored = await f.registry.reserveHostResultStorage(output.source);
    expect(f.registry.hostChatResultPublications("brain")).toEqual([{
      delivery: output.value.delivery, bodyRawSha256: output.value.begin.bodyRawSha256, bodyBytes: output.value.body.length
    }]);
    expect(() => f.registry.hostChatResultPublications("other-brain")).toThrow(/saved local brain/);
    expect(() => f.registry.hostChatResultPublications("brain", 129)).toThrow();
    const row = f.db.prepare("SELECT * FROM host_chat_results").get()!;
    expect(row.path).toBe(stored.path);
    expect(row.identity).toBe(f.db.prepare("SELECT identity FROM leases WHERE kind='spill'").get()!.identity);
    f.db.prepare("UPDATE host_chat_results SET raw_sha=?").run("f".repeat(64));
    expect(() => stored.requirePublished(output.source)).toThrow(/indexed|publication|durable/i);
    f.db.prepare("UPDATE host_chat_results SET raw_sha=?").run(output.value.begin.bodyRawSha256);
    stored.requirePublished(output.source);
    expect(JSON.parse((await readFile(stored.path)).toString()).actions[0].input.title).toBe("Keep the proposal");
    await stored.releaseOpenBacking(); await output.receiver.endAllocationPhase();
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM host_chat_results").get()!.n).toBe(1);
  });
});
