import { describe, expect, it } from "vitest";
import { chatInputHash, receivedChatInput, receivedChatInputFromLedger, receivedChatInputFromStream } from "../src/main/chatInputReceipt";
import { normalizeChatEngineEvent } from "../src/main/brainService";
import { checkedChatInputProvenance } from "../src/shared/chatInputProvenance";
import { readSelectedMiniAttributedInput } from "../src/main/chatOutputCustody";
import { canonicalBasicData } from "../src/main/basicNativeArchitecture";
import type { SavedMiniConnectedSource } from "../src/main/miniConnectedRuntimePlan";
import { nativeAudioIdentityJson, type NativeAudioInput } from "../src/shared/nativeAudioChat";
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { DatabaseSync } from "node:sqlite";
import { tmpdir } from "node:os";
import { join } from "node:path";

const text = "An actual reviewed App task";
const source = checkedChatInputProvenance({ kind: "mcp-app", sourceBrainId: "brain", serverId: "app", serverLabel: "Untrusted app label", endpoint: "https://fixture.invalid/mcp",
  resourceUri: "ui://fixture/view", artifactId: "artifact", captureSha256: "a".repeat(64), originalCallBrainId: "original", toolId: "mcp.original.app.open",
  reviewId: "review", observationId: "observation", streamId: "stream", ordinal: 1, recordSha256: "b".repeat(64), dataSha256: "c".repeat(64), nativeFrontierSha256: "d".repeat(64), inputSha256: chatInputHash(text) });
const receipt = { committed: true, turnId: "turn", inputSha256: chatInputHash(text), humanMessageId: "message", afterimageId: "afterimage", createdAt: "2026-10-11T00:00:00Z", attentionEpoch: 1, inputProvenance: source };
describe("App-attributed canonical task receipts", () => {
  it("retains explicit App authorship metadata without rewriting the task body or injecting a prompt", () => {
    const received = receivedChatInput(receipt, { turnId: "turn", input: text, inputProvenance: source });
    expect(received.humanMessage).toMatchObject({ role: "human", content: text, inputProvenance: source });
    expect(received.inputReceipt.inputProvenance).toEqual(source);
    const ledger = { id: "message", role: "human", content: text, turn_id: "turn", created_at: receipt.createdAt, attention_epoch: 1,
      input_accepted_before_reply: true, input_provenance: source };
    expect(receivedChatInputFromLedger(receipt, ledger).humanMessage.inputProvenance).toEqual(source);
  });
  it("rejects lost/mismatched source attribution and attempts to add persona fields", () => {
    expect(() => receivedChatInput({ ...receipt, inputProvenance: undefined }, { turnId: "turn", input: text, inputProvenance: source })).toThrow("reviewed input");
    expect(() => checkedChatInputProvenance({ ...source, systemPrompt: "hidden persona" })).toThrow("source attribution");
    expect(() => receivedChatInputFromLedger(receipt, { id: "message", role: "human", content: text, turn_id: "turn", created_at: receipt.createdAt, attention_epoch: 1,
      input_accepted_before_reply: true, input_provenance: { ...source, sourceBrainId: "another" } })).toThrow("source differs");
  });
  it("preserves Connected Mini App attribution across both Main projections without accepting invented regions", () => {
    const miniRegionIds = ["mini-region-0", "mini-region-1"];
    const expected = { turnId: "turn", input: text, inputProvenance: source };
    const regional = { ...receipt, afterimageId: "", miniRegionalAdmissions: miniRegionIds.map(regionId =>
      ({ regionId, assemblyId: `${regionId}/${"a".repeat(24)}` })) };
    const event = normalizeChatEngineEvent({ type: "chat-input-accepted", brainId: "brain", streamId: "turn", sequence: 1, data: regional },
      "brain", { ...expected, miniRegionIds });
    if (event?.type !== "chat-input-accepted") throw new Error("missing Main-verified input event");
    expect(receivedChatInputFromStream(event, expected).humanMessage.inputProvenance).toEqual(source);
    expect(() => receivedChatInputFromStream({ ...event }, expected)).toThrow(/durable task\/turn binding/);
    expect(() => receivedChatInput({ ...regional, inputProvenance: undefined }, { ...expected, miniRegionIds })).toThrow();
    expect(() => receivedChatInput(regional, { turnId: "turn", input: text, miniRegionIds })).toThrow();
  });
  it.each(["App", "audio"] as const)("recovers a %s input-only receipt from the selected SQLite image without invoking a worker", async kind => {
    const root = await realpath(await mkdtemp(join(tmpdir(), "selected-mini-app-input-")));
    try {
      const directory = join(root, "brain"), engine = join(directory, "engine"), cohort = "a".repeat(32);
      const stage = join(engine, "mini-connected-sources"), selected = join(engine, "mini-connected-state", cohort);
      await mkdir(stage, { recursive: true }); await mkdir(selected, { recursive: true });
      const path = join(selected, "conversation.sqlite3"), database = new DatabaseSync(path);
      database.exec(`CREATE TABLE meta (key TEXT PRIMARY KEY,value TEXT);
        INSERT INTO meta VALUES ('brain_id','brain'),('format','omni-neural-conversation-ledger');
        CREATE TABLE entries (sequence INT PRIMARY KEY,entry_key TEXT,kind TEXT,created_at TEXT,attention_epoch INT,
          payload_json TEXT,payload_sha256 TEXT,previous_sha256 TEXT,row_sha256 TEXT);
        CREATE TABLE unlearning_redactions(entry_key TEXT);
        CREATE TABLE unlearning_learning_exclusions(entry_key TEXT);`);
      const turnId = kind === "App" ? "app-observation" : "audio-turn";
      const markerId = chatInputHash(`brain\0${turnId}\0accepted-input-v1`);
      const audioAttachment = { brainId: "brain", turnId, attachmentId: "bonded", contentSha256: "e".repeat(64), bytes: 52,
        mimeType: "audio/wav", kind: "audio", relativePath: `attachments/blobs/${"e".repeat(64)}.data`,
        displayName: "Microphone audio", manifestSha256: "c".repeat(64) };
      const identity = { format: "omni-native-audio-input", version: 1, attachment: audioAttachment,
        capture: { sessionId: "audio-session", utteranceId: "clip", sequence: 0, capturedAt: receipt.createdAt, permissionRevision: 1 } } as const;
      const audio: NativeAudioInput = { ...identity, inputSha256: chatInputHash(nativeAudioIdentityJson(identity)) };
      const local = kind === "App" ? "a".repeat(24)
        : chatInputHash("assembly:" + chatInputHash("sensory:audio-conversation:native-audio:" + audio.inputSha256)).slice(0, 24);
      const audioReceipt = { input: audio, assemblyId: local, sourceBytes: 52, sourceSha256: audioAttachment.contentSha256,
        decodedWindows: 1, modelSamples: 4, modelSampleRate: 16_000, wholeInputTraversed: true, nativeSensory: true, transcriptUsed: false };
      const input = kind === "App" ? text : "";
      let previousSha256 = "0".repeat(64);
      const add = (sequence: number, kind: string, id: string, body: unknown) => {
        const entryKey = `${kind}:${id}`, payloadJson = canonicalBasicData(body), payloadSha256 = chatInputHash(payloadJson);
        const rowSha256 = chatInputHash(JSON.stringify({ attentionEpoch: 1, createdAt: receipt.createdAt,
          entryKey, kind, payloadSha256, previousSha256, sequence }));
        database.prepare("INSERT INTO entries VALUES (?,?,?,?,?,?,?,?,?)").run(sequence, entryKey, kind, receipt.createdAt, 1,
          payloadJson, payloadSha256, previousSha256, rowSha256);
        previousSha256 = rowSha256;
      };
      const miniRegionalAdmissions = ["mini-region-0", "mini-region-1"].map(regionId => ({ regionId, assemblyId: `${regionId}/${local}` }));
      add(1, "message", "message", { id: "message", role: "human", content: input, turn_id: turnId, created_at: receipt.createdAt,
        attention_epoch: 1, input_accepted_before_reply: true, ...(kind === "App" ? { input_provenance: source } : { native_audio_input: audioReceipt }) });
      const { inputProvenance: _source, ...acceptedBase } = receipt;
      add(2, "trace", markerId, { id: markerId, kind: "chat-input-accepted", created_at: receipt.createdAt, attention_epoch: 1,
        inputAccepted: { ...acceptedBase, turnId, afterimageId: "", miniRegionalAdmissions, ...(kind === "App" ? { inputProvenance: source }
          : { inputSha256: audio.inputSha256, nativeAudioInput: audioReceipt }) } });
      database.close();
      const image = await readFile(path), architecture = "b".repeat(64);
      const descriptor = { formatVersion: 9, graphId: "brain", regions: [{}, {}], sha256: architecture };
      await writeFile(join(stage, "mini-connected-sources.json"), canonicalBasicData(descriptor));
      const state = Object.fromEntries(["conversation", "replay", "working"].map(role => [role, {
        path: `mini-connected-state/${cohort}/${role}.sqlite3`, bytes: image.length, sha256: createHash("sha256").update(image).digest("hex")
      }]));
      const raw = canonicalBasicData({ format: "omni-mini-connected-engine", formatVersion: 1, brain_id: "brain",
        architectureSha256: architecture, selectedLinkBank: { format: "omni-mini-connected-link-bank-1", descriptorSha256: architecture,
          path: `mini-connected-banks/${cohort}.safetensors`, sha256: "d".repeat(64), bytes: 1 }, applicationState: state });
      await writeFile(join(engine, "brain.json"), raw);
      const selectedSource = { brainId: "brain", descriptor, selectedRootSha256: chatInputHash(raw) } as unknown as SavedMiniConnectedSource;
      const expected = { turnId, input, ...(kind === "App" ? { inputProvenance: source } : { nativeAudioInput: audio }) };
      const recovery = await readSelectedMiniAttributedInput(directory, selectedSource, expected);
      expect(recovery).toMatchObject({ humanMessage: { content: input, turnId, ...(kind === "App" ? { inputProvenance: source }
        : { nativeAudioInput: { assemblyId: local, transcriptUsed: false } }) }, inputReceipt: { miniRegionalAdmissions } });
      await expect(readSelectedMiniAttributedInput(directory, selectedSource)).resolves.toEqual(recovery);
      if (kind === "App")
        await expect(readSelectedMiniAttributedInput(directory, selectedSource, { ...expected, inputProvenance: { ...source, reviewId: "wrong" } })).rejects.toThrow();
      else
        await expect(readSelectedMiniAttributedInput(directory, selectedSource, { ...expected, input: "false text" })).rejects.toThrow();
    } finally { await rm(root, { recursive: true, force: true }); }
  });
});
