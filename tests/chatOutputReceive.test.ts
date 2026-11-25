/** Real private proof + receiver + SQLite escrow, synthetic persisted turn and
 * process inventory. No learned-parent/runtime/app-delivery qualification.
 */
import { writeFile } from "node:fs/promises";
import { afterEach, describe, expect, it } from "vitest";
import { AdmittedChatOutputReceive, ChatOutputReceiveSource } from "../src/main/chatOutputReceive";
import { ChatOutputReceiveProof } from "../src/main/chatOutputCustody";
import { chatReceiveFixture, transferChatFrames } from "./fixtures/chatOutputReceive";

const fixtures: Awaited<ReturnType<typeof chatReceiveFixture>>[] = [];
const fixture = async (text?: string) => { const value = await chatReceiveFixture({ text }); fixtures.push(value); return value; };
afterEach(async () => { for (const value of fixtures.splice(0)) await value.close(); });

describe("issued ordinary output byte source", () => {
  it("keeps ordered proof failures when a large native parse becomes observable", async () => {
    const f = await fixture("inert exact body ".repeat(12000)), value = f.build(), receiveId = "9".repeat(32);
    const proof = await f.expectation.require(value.delivery, value.begin.requestId, "chat", f.child);
    const lease = await f.reserve(value.body.length);
    const receiver = new AdmittedChatOutputReceive(value.begin, receiveId, lease, proof, () => undefined);
    f.track(async () => { receiver.fail(); await receiver.endAllocationPhase(); });
    const original = proof.require.bind(proof), previous = Object.getOwnPropertyDescriptor(Object.prototype, "suspended");
    let installed = false, observed = 0;
    proof.require = (target, requestId) => {
      original(target, requestId);
      if (!installed && new Error().stack?.includes("ChatOutputReceiveProof.verifyResult")) {
        installed = true;
        // A live callback makes the result observable after the receiver
        // has parsed it. The old second field scan must still see the duplicate.
        Object.defineProperty(Object.prototype, "suspended", { configurable: true, get() {
          observed++;
          const body = (lease as unknown as { backing: Buffer }).backing;
          const offset = body.indexOf('"content":');
          expect(offset).toBeGreaterThan(0);
          expect(offset).toBeLessThan(100);
          body.write('"message":', offset, "utf8");
          return false;
        } });
      }
    };
    try {
      expect(() => transferChatFrames(value, receiveId, frame => receiver.consume(frame))).toThrow(/repeats the selected field/);
      expect(installed).toBe(true);
      expect(observed).toBe(1);
    } finally {
      if (previous) Object.defineProperty(Object.prototype, "suspended", previous);
      else Reflect.deleteProperty(Object.prototype, "suspended");
    }
    receiver.fail();
    await receiver.endAllocationPhase();
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("receives beyond 32MiB under actual proof/escrow and retains exclusive immutable copy custody", async () => {
    const f = await fixture("x".repeat(8 * 1024 ** 2 + 31) + "𐐀€"), value = f.build(), receiveId = "9".repeat(32);
    expect(value.body.length).toBeGreaterThan(32 * 1024 ** 2);
    const proof = await f.expectation.require(value.delivery, value.begin.requestId, "chat", f.child); f.track(() => proof.close());
    const lease = await f.reserve(value.body.length); f.track(() => lease.endAllocationPhase());
    const receiver = new AdmittedChatOutputReceive(value.begin, receiveId, lease, proof, () => undefined);
    f.track(async () => { receiver.fail(); await receiver.endAllocationPhase(); });
    const result = transferChatFrames(value, receiveId, frame => receiver.consume(frame)) as { complete: true; result: { text: string }; source: ChatOutputReceiveSource };
    expect(result.complete).toBe(true); expect(result.result.text).toBe(f.originalResult.text);
    expect(result.source.brainDirectory).toBe(f.brainDirectory);
    expect(() => result.source.requireResult({ ...result.result })).toThrow(/copied or different/);
    const read = result.source.openRead(), originalByte = value.body[0];
    const copy = read.read(0, 32); copy[0] = 0;
    expect(read.read(0, 1)[0]).toBe(originalByte);
    expect(() => result.source.openRead()).toThrow(/exclusive/);
    expect(() => read.read(0, 32769)).toThrow(/bounded source/);
    await expect(receiver.endAllocationPhase()).rejects.toThrow(/in-flight copy/);
    read.close();
    // Historical authenticated output can outlive a legitimate parent advance
    // after acceptance. Cleanup has no permission to revalidate/replay it.
    await writeFile(f.parentPath, '{"later":"legitimate parent"}');
    result.source.require(); result.source.requireResult(result.result);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(2);
    await receiver.endAllocationPhase();
    expect(() => result.source.require()).toThrow(/active issued receive custody/);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("refuses a self-consistent framed body that diverges from the actual committed ledger", async () => {
    const f = await fixture(), changed = { ...f.originalResult, message: { ...f.originalResult.message, content: "not the committed reply" } };
    const value = f.build("actual-raw-rpc", changed), proof = await f.expectation.require(value.delivery, value.begin.requestId, "chat", f.child);
    f.track(() => proof.close()); const lease = await f.reserve(value.body.length); f.track(() => lease.endAllocationPhase());
    const receiver = new AdmittedChatOutputReceive(value.begin, "9".repeat(32), lease, proof, () => undefined);
    f.track(async () => { receiver.fail(); await receiver.endAllocationPhase(); });
    expect(() => transferChatFrames(value, receiver.receiveId, frame => receiver.consume(frame))).toThrow(/ledger payload/);
    receiver.fail(); await receiver.endAllocationPhase();
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("cannot mint a receive source from a copied proof prototype or a callback", async () => {
    const f = await fixture(), value = f.build(), lease = await f.reserve(value.body.length);
    f.track(() => lease.endAllocationPhase());
    expect(() => new AdmittedChatOutputReceive(value.begin, "9".repeat(32), lease,
      {} as ChatOutputReceiveProof, () => undefined)).toThrow(/source proof/);
    const copied = Object.create(ChatOutputReceiveProof.prototype) as ChatOutputReceiveProof;
    expect(() => new AdmittedChatOutputReceive(value.begin, "9".repeat(32), lease, copied, () => undefined)).toThrow();
    expect(() => new ChatOutputReceiveSource({}, value.body, JSON.parse(value.body.toString()), value.begin, lease, copied)).toThrow(/actual admitted completed/);
    await lease.endAllocationPhase(); expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("revalidates the held metadata proof through real body-admission callbacks", async () => {
    const f = await fixture(), value = f.build(), proof = await f.expectation.require(value.delivery, value.begin.requestId, "chat", f.child);
    f.track(() => proof.close());
    await expect(f.reserve(value.body.length, () => proof.require(value.delivery, value.begin.requestId), async () => {
      await writeFile(f.parentPath, '{"raw":"late source mutation"}'); return f.measure();
    })).rejects.toThrow(/file\/path identity/);
    await proof.close(); await f.registry.retryHostReceiveRetirements();
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });
});
