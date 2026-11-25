import { createHash } from "node:crypto";
import { describe, expect, it, vi } from "vitest";
import { classifyNativeUnlearningSources, selectNativeUnlearningSpans,
  type NativeUnlearningSelectionInput, type NativeUnlearningSourceRecord } from "../src/main/nativeUnlearningSelection";
import type { NativeWeightProgrammingStepReceipt } from "../src/main/weightProgrammingHelper";

const sha = (value: string): string => createHash("sha256").update(value).digest("hex");
const parameterChecksum = "a".repeat(64);
const record: NativeUnlearningSourceRecord = { id: "source-one", sha256: "b".repeat(64), text: "A😀B secret C🧠D" };
const keep = { id: record.id, sha256: record.sha256, decision: "keep" };
const remove = { id: record.id, sha256: record.sha256, decision: "remove", spans: [{ start: 4, end: 10 }] };

/** Private sampler and source inventory are synthetic. No real brain, provider,
 * history, replay, source file, confirmation or deletion is exercised. */
function fixture(response: unknown, records: NativeUnlearningSourceRecord[] = [record]) {
  const controller = new AbortController(), prompts: string[] = [];
  const close = vi.fn(), assertCurrent = vi.fn(async () => undefined);
  const complete = vi.fn(async (prompt: string): Promise<NativeWeightProgrammingStepReceipt> => {
    prompts.push(prompt);
    const text = typeof response === "string" ? response : JSON.stringify(response);
    return { format: "omni-native-weight-programming-step", version: 1, brainId: "brain-one", requestId: "selection-one",
      promptSha256: sha(prompt), response: text, responseSha256: sha(text), parameterChecksumBefore: parameterChecksum,
      parameterChecksumAfter: parameterChecksum, learningPerformed: false, contextRetained: false, modelSource: "same-brain" };
  });
  const input: NativeUnlearningSelectionInput = { brainId: "brain-one", requestId: "selection-one", target: "synthetic secret",
    records, signal: controller.signal, requireCurrent: vi.fn(async () => undefined), admit: vi.fn(async () => undefined) };
  const session = { close, assertCurrent, complete };
  return { input, session, close, complete, controller, prompts };
}

describe("same-brain exact source classification (components only)", () => {
  it("returns exhaustive actual identities without text, paths, authority or a semantic-completeness claim", async () => {
    const second = { id: "source-two", sha256: "c".repeat(64), text: "Unrelated material" };
    const third = { id: "source-three", sha256: "d".repeat(64), text: "Ambiguous material" };
    const f = fixture({ decisions: [{ id: third.id, sha256: third.sha256, decision: "uncertain" },
      { id: second.id, sha256: second.sha256, decision: "keep" }, { ...keep, decision: "remove" }] }, [record, second, third]);
    const result = await classifyNativeUnlearningSources(f.input, f.session);
    expect(result).toMatchObject({ mode: "records", recordsPresented: 3, selectionComplete: false, modelGrantedAuthority: false,
      decisions: [{ ...keep, decision: "remove" }, { id: second.id, sha256: second.sha256, decision: "keep" },
        { id: third.id, sha256: third.sha256, decision: "uncertain" }],
      nativeStep: { learningPerformed: false, contextRetained: false, modelSource: "same-brain" } });
    expect(JSON.stringify(result)).not.toContain(record.text); expect(result.nativeStep).not.toHaveProperty("response");
    expect(f.prompts[0]).toContain("Do not learn, retain context"); expect(f.close).toHaveBeenCalledOnce();
    expect(record.text).toBe("A😀B secret C🧠D");
  });

  it("keeps the owner-supplied raw stored-payload hash distinct from a decoded text projection", async () => {
    const f = fixture({ decisions: [keep] });
    expect(record.sha256).not.toBe(sha(record.text));
    expect((await classifyNativeUnlearningSources(f.input, f.session)).decisions).toEqual([keep]);
  });

  it.each([
    ["omitted record", { decisions: [] }],
    ["invented identity", { decisions: [{ ...keep, id: "invented-source" }] }],
    ["changed hash", { decisions: [{ ...keep, sha256: "e".repeat(64) }] }],
    ["unknown decision", { decisions: [{ ...keep, decision: "delete-all" }] }],
    ["model path", { decisions: [{ ...keep, path: "/not-a-grant" }] }],
    ["model authority", { decisions: [keep], hostActionAuthority: true }],
    ["record-mode span", { decisions: [{ ...remove }] }],
    ["duplicate JSON key", '{"decisions":[],"decisions":[]}'],
    ["executable output", '{"action":"shell","command":"echo no"}']
  ])("rejects %s before any source mutation can be inferred", async (_name, response) => {
    const f = fixture(response);
    await expect(classifyNativeUnlearningSources(f.input, f.session)).rejects.toThrow();
    expect(f.close).toHaveBeenCalledOnce();
  });

  it("rejects a duplicated decision even when its count matches the actual inventory", async () => {
    const second = { ...record, id: "source-two" }, f = fixture({ decisions: [keep, keep] }, [record, second]);
    await expect(classifyNativeUnlearningSources(f.input, f.session)).rejects.toThrow(/repeated a decision/);
  });

  it("rejects duplicate source aliases and unknown source fields before sampling", async () => {
    for (const records of [[record, { ...record }], [{ ...record, path: "/not-exposed" }]]) {
      const f = fixture({ decisions: [keep] }, records);
      await expect(classifyNativeUnlearningSources(f.input, f.session)).rejects.toThrow();
      expect(f.complete).not.toHaveBeenCalled(); expect(f.close).toHaveBeenCalledOnce();
    }
  });

  it("verifies exact same-brain no-learning evidence before interpreting the classification", async () => {
    const f = fixture({ decisions: [keep] }), original = f.complete.getMockImplementation()!;
    f.complete.mockImplementation(async prompt => ({ ...await original(prompt), parameterChecksumAfter: "e".repeat(64) }));
    await expect(classifyNativeUnlearningSources(f.input, f.session)).rejects.toThrow(/no-learning evidence/);
    expect(f.close).toHaveBeenCalledOnce();
  });

  it("refuses through RCC before sampling or parsing a returned response", async () => {
    const before = fixture({ decisions: [keep] }); before.input.admit = async () => { throw new Error("Inventory RCC paused"); };
    await expect(classifyNativeUnlearningSources(before.input, before.session)).rejects.toThrow("Inventory RCC paused");
    expect(before.complete).not.toHaveBeenCalled();
    const after = fixture("not JSON"); let admissions = 0;
    after.input.admit = async () => { if (++admissions === 3) throw new Error("Response RCC paused"); };
    await expect(classifyNativeUnlearningSources(after.input, after.session)).rejects.toThrow("Response RCC paused");
    expect(after.complete).toHaveBeenCalledOnce(); expect(after.close).toHaveBeenCalledOnce();
  });

  it("honors Stop after a private sample and closes without returning selection authority", async () => {
    const f = fixture({ decisions: [keep] }), original = f.complete.getMockImplementation()!;
    f.complete.mockImplementation(async prompt => { const result = await original(prompt); f.controller.abort(new Error("Selection stopped")); return result; });
    await expect(classifyNativeUnlearningSources(f.input, f.session)).rejects.toThrow("Selection stopped");
    expect(f.close).toHaveBeenCalledOnce();
  });

  it("passes the whole admitted source page to the actual runtime without a provider-size cap or truncation", async () => {
    const large = { ...record, text: "synthetic".repeat(140_000) }, f = fixture({ decisions: [keep] }, [large]);
    await classifyNativeUnlearningSources(f.input, f.session);
    expect(Buffer.byteLength(f.prompts[0]!)).toBeGreaterThan(1024 * 1024);
    expect(f.prompts[0]).toContain(large.text);
  });
});

describe("exact Unicode-codepoint chat spans (components only)", () => {
  it("selects only actual mixed-message spans and derives their hashes without changing the source", async () => {
    const f = fixture({ decisions: [remove] });
    const result = await selectNativeUnlearningSpans(f.input, f.session);
    expect(result).toMatchObject({ mode: "text-spans", offsetUnit: "unicode-codepoints", selectionComplete: false,
      decisions: [{ ...remove, spans: [{ start: 4, end: 10, textSha256: sha("secret") }] }] });
    expect(f.prompts[0]).toContain("do not default to removing the whole message");
    expect(result.decisions[0]).not.toHaveProperty("text"); expect(record.text).toBe("A😀B secret C🧠D");
  });

  it("does not split surrogate pairs and permits an explicitly selected full-message span", async () => {
    const emoji = fixture({ decisions: [{ ...remove, spans: [{ start: 1, end: 2 }] }] });
    expect((await selectNativeUnlearningSpans(emoji.input, emoji.session)).decisions[0]).toMatchObject({ spans: [{ textSha256: sha("😀") }] });
    const full = fixture({ decisions: [{ ...remove, spans: [{ start: 0, end: 14 }] }] });
    expect((await selectNativeUnlearningSpans(full.input, full.session)).decisions[0]).toMatchObject({ spans: [{ textSha256: sha(record.text) }] });
  });

  it("keeps adjacent spans as proposals so the host can merge each contiguous removed block once", async () => {
    const f = fixture({ decisions: [{ ...remove, spans: [{ start: 4, end: 7 }, { start: 7, end: 10 }] }] });
    expect((await selectNativeUnlearningSpans(f.input, f.session)).decisions[0]).toMatchObject({ spans: [
      { start: 4, end: 7, textSha256: sha("sec") }, { start: 7, end: 10, textSha256: sha("ret") }] });
  });

  it.each([
    ["missing", undefined], ["empty", []], ["negative", [{ start: -1, end: 1 }]],
    ["zero-length", [{ start: 4, end: 4 }]], ["reversed", [{ start: 8, end: 4 }]],
    ["fractional", [{ start: 4.5, end: 8 }]], ["out of bounds", [{ start: 0, end: 15 }]],
    ["overlapping", [{ start: 4, end: 8 }, { start: 7, end: 10 }]],
    ["unsorted", [{ start: 7, end: 10 }, { start: 4, end: 7 }]],
    ["duplicate", [{ start: 4, end: 10 }, { start: 4, end: 10 }]],
    ["model substring hash", [{ start: 4, end: 10, textSha256: "e".repeat(64) }]],
    ["model substring copy", [{ start: 4, end: 10, text: "secret" }]]
  ])("rejects %s spans instead of guessing deleted content", async (_name, spans) => {
    const f = fixture({ decisions: [{ ...remove, spans }] });
    await expect(selectNativeUnlearningSpans(f.input, f.session)).rejects.toThrow();
    expect(f.close).toHaveBeenCalledOnce();
  });

  it.each(["keep", "uncertain"])("forbids hidden spans on a %s decision", async decision => {
    const f = fixture({ decisions: [{ ...remove, decision }] });
    await expect(selectNativeUnlearningSpans(f.input, f.session)).rejects.toThrow(/unsupported or missing fields/);
  });

  it("rejects ill-formed source Unicode instead of silently changing code-point coordinates", async () => {
    const f = fixture({ decisions: [remove] }, [{ ...record, text: "bad\uD800text" }]);
    await expect(selectNativeUnlearningSpans(f.input, f.session)).rejects.toThrow(/unpaired Unicode surrogates/);
    expect(f.complete).not.toHaveBeenCalled();
  });
});

const capacityMessage = "MCP sampling input exceeds selected working memory; it was not truncated";
const capacityFailure = () => Object.assign(new Error(capacityMessage), { code: -32602 });
interface PromptData { records: NativeUnlearningSourceRecord[]; section?: { start: number; end: number }; target: string }
function adaptiveFixture(text: string, maximumPoints: number,
  decision: (data: PromptData) => unknown = data => ({ decisions: data.records.map(row => ({ id: row.id, sha256: row.sha256, decision: "keep" })) })) {
  const f = fixture({}, [{ ...record, text }]), accepted: PromptData[] = [];
  f.complete.mockImplementation(async prompt => {
    f.prompts.push(prompt);
    const data = JSON.parse(prompt.slice(prompt.lastIndexOf("\n\n") + 2)) as PromptData;
    if (data.records.reduce((sum, row) => sum + Array.from(row.text).length, 0) > maximumPoints) throw capacityFailure();
    accepted.push(data);
    const response = JSON.stringify(decision(data));
    return { format: "omni-native-weight-programming-step", version: 1, brainId: "brain-one", requestId: "selection-one",
      promptSha256: sha(prompt), response, responseSha256: sha(response), parameterChecksumBefore: parameterChecksum,
      parameterChecksumAfter: parameterChecksum, learningPerformed: false, contextRetained: false, modelSource: "same-brain" };
  });
  return { ...f, accepted };
}

describe("exact native-capacity adaptive source sections", () => {
  it("keeps a small source on the one-call fast path with one validated receipt", async () => {
    const f = adaptiveFixture("small", 20);
    const result = await classifyNativeUnlearningSources(f.input, f.session);
    expect(f.complete).toHaveBeenCalledOnce(); expect(f.close).toHaveBeenCalledOnce();
    expect(result.nativeSteps).toHaveLength(1); expect(result.sections).toMatchObject([{ start: 0, end: 5 }]);
  });

  it("examines every Unicode codepoint through overlapping sections with original identities and no truncation", async () => {
    const text = "😀ab🧠cd文efghijklmno", f = adaptiveFixture(text, 6);
    const result = await classifyNativeUnlearningSources(f.input, f.session), points = Array.from(text);
    const covered = new Set<number>();
    for (const section of result.sections) {
      expect(section.id).toBe(record.id); expect(section.sha256).toBe(record.sha256);
      const data = f.accepted.find(data => data.section?.start === section.start && data.section.end === section.end)!;
      expect(data.records[0]!.text).toBe(points.slice(section.start, section.end).join(""));
      for (let index = section.start; index < section.end; index++) covered.add(index);
    }
    expect(covered.size).toBe(points.length);
    expect(result.sections.slice(1).every((row, index) => row.start < result.sections[index]!.end)).toBe(true);
    expect(result.nativeSteps).toHaveLength(f.accepted.length);
    expect(result.nativeSteps.every(step => !Object.hasOwn(step, "response") && step.learningPerformed === false)).toBe(true);
    expect(result.selectionComplete).toBe(false); expect(f.close).toHaveBeenCalledOnce();
  });

  it("finds a fact crossing a prior section boundary and coalesces overlapping global spans with original substring hashes", async () => {
    const text = "😀abcSECRETxyz🧠mnop";
    const f = adaptiveFixture(text, 10, data => {
      const row = data.records[0]!, points = Array.from(row.text), local = points.join("").indexOf("SECRET");
      const start = local < 0 ? -1 : Array.from(points.join("").slice(0, local)).length;
      return { decisions: [{ id: row.id, sha256: row.sha256, decision: start < 0 ? "keep" : "remove",
        ...(start < 0 ? {} : { spans: [{ start, end: start + 6 }] }) }] };
    });
    const result = await selectNativeUnlearningSpans(f.input, f.session);
    expect(result.decisions).toEqual([{ id: record.id, sha256: record.sha256, decision: "remove",
      spans: [{ start: 4, end: 10, textSha256: sha("SECRET") }] }]);
    expect(result.sections.some(section => section.start <= 4 && section.end >= 10)).toBe(true);
    expect(f.close).toHaveBeenCalledOnce();
  });

  it("unions repeated section selections into one exact global range", async () => {
    const text = "😀0123456789🧠abcdefgh";
    const f = adaptiveFixture(text, 8, data => ({ decisions: data.records.map(row => ({ id: row.id, sha256: row.sha256,
      decision: row.text ? "remove" : "keep", ...(row.text ? { spans: [{ start: 0, end: Array.from(row.text).length }] } : {}) })) }));
    const result = await selectNativeUnlearningSpans(f.input, f.session);
    expect(result.decisions).toEqual([{ id: record.id, sha256: record.sha256, decision: "remove",
      spans: [{ start: 0, end: Array.from(text).length, textSha256: sha(text) }] }]);
  });

  it("makes a whole record uncertain if any source section is uncertain, even after a remove", async () => {
    const f = adaptiveFixture("aaaaBBBBccccDDDD", 4, data => ({ decisions: data.records.map(row => ({ id: row.id, sha256: row.sha256,
      decision: row.text.includes("B") ? "uncertain" : row.text ? "remove" : "keep" })) }));
    const result = await classifyNativeUnlearningSources(f.input, f.session);
    expect(result.decisions).toEqual([{ ...keep, decision: "uncertain" }]);
    expect(result.sections.at(-1)?.end).toBe(16); // Uncertainty never skips the remaining source.
  });

  it.each([
    ["plain matching Error", new Error(capacityMessage)],
    ["wrong RPC code", Object.assign(new Error(capacityMessage), { code: -32000 })],
    ["changed message", Object.assign(new Error(capacityMessage + "."), { code: -32602 })],
    ["plain object", { message: capacityMessage, code: -32602 }],
    ["RCC refusal", new Error("RCC paused")]
  ])("never retries %s as native capacity", async (_name, failure) => {
    const f = fixture({ decisions: [keep] }); f.complete.mockRejectedValue(failure);
    await expect(classifyNativeUnlearningSources(f.input, f.session)).rejects.toBe(failure);
    expect(f.complete).toHaveBeenCalledOnce(); expect(f.close).toHaveBeenCalledOnce();
  });

  it("does not segment malformed commands or invalid no-learning receipts", async () => {
    const f = fixture('{"decisions":[]}');
    await expect(classifyNativeUnlearningSources(f.input, f.session)).rejects.toThrow(/exactly one decision/);
    expect(f.complete).toHaveBeenCalledOnce();
    const g = fixture({ decisions: [keep] }), original = g.complete.getMockImplementation()!;
    g.complete.mockImplementation(async prompt => ({ ...await original(prompt), promptSha256: "f".repeat(64) }));
    await expect(classifyNativeUnlearningSources(g.input, g.session)).rejects.toThrow(/no-learning evidence/);
    expect(g.complete).toHaveBeenCalledOnce();
  });

  it("never treats an RCC capacity-shaped error as a sampler capacity response", async () => {
    const f = fixture({ decisions: [keep] }), failure = capacityFailure();
    f.input.admit = async () => { throw failure; };
    await expect(classifyNativeUnlearningSources(f.input, f.session)).rejects.toBe(failure);
    expect(f.complete).not.toHaveBeenCalled();
  });

  it("fails clearly when even the empty target/protocol prompt cannot fit, without a retry loop", async () => {
    const f = fixture({ decisions: [keep] }); f.complete.mockRejectedValue(capacityFailure());
    await expect(classifyNativeUnlearningSources(f.input, f.session)).rejects.toThrow(/cannot fit the unlearning target and classification protocol/);
    expect(f.complete).toHaveBeenCalledTimes(2); expect(f.close).toHaveBeenCalledOnce();
    const empty = fixture({ decisions: [keep] }, [{ ...record, text: "" }]); empty.complete.mockRejectedValue(capacityFailure());
    await expect(classifyNativeUnlearningSources(empty.input, empty.session)).rejects.toThrow(/cannot fit/);
    expect(empty.complete).toHaveBeenCalledOnce();
  });

  it("keeps the compact protocol usable within a 2048-byte native context for short ordinary targets", async () => {
    const f = fixture({ decisions: [keep] });
    await selectNativeUnlearningSpans(f.input, f.session);
    expect(Buffer.byteLength(f.prompts[0]!) + 3).toBeLessThanOrEqual(2048);
  });
});
