import { createHash } from "node:crypto";
import type { ChatInputAcceptedReceipt, ChatMessage } from "../shared/types";
import { checkedChatInputProvenance, type ChatInputProvenance } from "../shared/chatInputProvenance";
import { checkedNativeAudioInfo, nativeAudioMessageInfo, type NativeAudioInput } from "../shared/nativeAudioChat";
import { expectedChatInputHash, observedChatInputHash, verifiedNativeAudioReceipt } from "./nativeAudioIdentity";

export const chatInputHash = (text: string): string => createHash("sha256").update(text, "utf8").digest("hex");
const record = (value: unknown): Record<string, unknown> | undefined => value && typeof value === "object" && !Array.isArray(value)
  ? value as Record<string, unknown> : undefined;
const id = (value: unknown): value is string => typeof value === "string" && /^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$/.test(value);

export interface ChatInputReceiptExpectation {
  turnId: string; input: string; inputProvenance?: ChatInputProvenance; nativeAudioInput?: NativeAudioInput;
  /** Actual Main-selected connected descriptor regions, never supplied by a stream event. */
  miniRegionIds?: readonly string[];
}

function miniAdmissions(value: unknown, expected: readonly string[] | undefined): ChatInputAcceptedReceipt["miniRegionalAdmissions"] {
  if (!expected || expected.length < 2 || !Array.isArray(value) || value.length !== expected.length) return undefined;
  const rows = [];
  for (const [index, regionId] of expected.entries()) {
    const row = record(value[index]);
    if (!row || Object.keys(row).length !== 2 || regionId !== `mini-region-${index}` || row.regionId !== regionId ||
        typeof row.assemblyId !== "string" || !row.assemblyId.startsWith(`${regionId}/`) ||
        !/^[a-f0-9]{24}$/.test(row.assemblyId.slice(regionId.length + 1))) return undefined;
    rows.push(Object.freeze({ regionId, assemblyId: row.assemblyId }));
  }
  return Object.freeze(rows);
}

/** Input admission is not a completed reply, a generated answer or an inference. */
export function receivedChatInput(value: unknown, expected: ChatInputReceiptExpectation): {
  inputReceipt: ChatInputAcceptedReceipt; humanMessage: ChatMessage;
} {
  const raw = record(value);
  const regional = miniAdmissions(raw?.miniRegionalAdmissions, expected.miniRegionIds);
  const exactAfterimage = expected.miniRegionIds === undefined
    ? id(raw?.afterimageId) && raw?.miniRegionalAdmissions === undefined
    : Boolean(regional) && raw?.afterimageId === "" &&
      (raw.nativeAudioInput === undefined) === (expected.nativeAudioInput === undefined) &&
      (raw.inputProvenance === undefined) === (expected.inputProvenance === undefined);
  if (!raw || raw.committed !== true || raw.turnId !== expected.turnId || raw.inputSha256 !== expectedChatInputHash(expected.input, expected.nativeAudioInput) ||
      !/^[a-f0-9]{64}$/.test(String(raw.inputSha256)) || !id(raw.humanMessageId) || !exactAfterimage ||
      typeof raw.createdAt !== "string" || !Number.isFinite(Date.parse(raw.createdAt)) ||
      !Number.isSafeInteger(raw.attentionEpoch) || Number(raw.attentionEpoch) < 0 ||
      raw.slowJobId !== undefined && !id(raw.slowJobId)) {
    throw new Error("Received input has no exact durable task/turn binding.");
  }
  const provenance = raw.inputProvenance === undefined ? undefined : checkedChatInputProvenance(raw.inputProvenance);
  const audioRecord = record(raw.nativeAudioInput);
  const audio = audioRecord === undefined ? undefined : "input" in audioRecord
    ? nativeAudioMessageInfo(verifiedNativeAudioReceipt(audioRecord)) : checkedNativeAudioInfo(audioRecord, expected.nativeAudioInput);
  if ((audio === undefined) !== (expected.nativeAudioInput === undefined) || audio && provenance) throw new Error("Received audio input differs from its owned raw capture.");
  if (audio) checkedNativeAudioInfo(audio, expected.nativeAudioInput);
  if (audio && regional) {
    const local = chatInputHash("assembly:" + chatInputHash("sensory:audio-conversation:native-audio:" + audio.inputSha256)).slice(0, 24);
    if (audio.assemblyId !== local || raw.slowJobId !== undefined || regional.some(row => row.assemblyId !== `${row.regionId}/${local}`))
      throw new Error("Connected Mini audio lost its original regional sensory receipts.");
  }
  if (provenance && provenance.inputSha256 !== raw.inputSha256 || expected.inputProvenance &&
    JSON.stringify(provenance) !== JSON.stringify(checkedChatInputProvenance(expected.inputProvenance))) throw new Error("Received task source does not match the reviewed input.");
  const inputReceipt: ChatInputAcceptedReceipt = { committed: true, turnId: expected.turnId,
    inputSha256: String(raw.inputSha256), humanMessageId: raw.humanMessageId, afterimageId: String(raw.afterimageId),
    createdAt: raw.createdAt, attentionEpoch: Number(raw.attentionEpoch),
    ...(regional ? { miniRegionalAdmissions: regional } : {}),
    ...(typeof raw.slowJobId === "string" ? { slowJobId: raw.slowJobId } : {}), ...(provenance ? { inputProvenance: provenance } : {}),
    ...(audio ? { nativeAudioInput: audio } : {}) };
  return { inputReceipt, humanMessage: { id: inputReceipt.humanMessageId, role: "human", content: expected.input,
    createdAt: inputReceipt.createdAt, turnId: inputReceipt.turnId, attentionEpoch: inputReceipt.attentionEpoch,
    runtime: "adaptive-core", status: "complete", inputReceipt, ...(provenance ? { inputProvenance: provenance } : {}),
    ...(audio ? { nativeAudioInput: audio } : {}) } };
}

type AcceptedInputEvent = { type: "chat-input-accepted"; sequence: number } & ReturnType<typeof receivedChatInput>;
const selectedMiniRegions = new WeakMap<AcceptedInputEvent, readonly string[]>();

/** Main attaches the regional proof to its event, not to an RPC field, so
 * adding task attachment IDs to the nested projection cannot lose it. */
export function receivedChatInputStreamEvent(value: unknown, expected: ChatInputReceiptExpectation, sequence: number): AcceptedInputEvent {
  const event: AcceptedInputEvent = { type: "chat-input-accepted", sequence, ...receivedChatInput(value, expected) };
  if (expected.miniRegionIds !== undefined) selectedMiniRegions.set(event, Object.freeze([...expected.miniRegionIds]));
  return event;
}

export function receivedChatInputFromStream(event: AcceptedInputEvent, expected: Omit<ChatInputReceiptExpectation, "miniRegionIds">) {
  return receivedChatInput(event.inputReceipt, { ...expected, miniRegionIds: selectedMiniRegions.get(event) });
}

/** The original ledger task row remains immutable when a reply later saves. */
export function receivedChatInputFromLedger(receipt: unknown, humanValue: unknown, expected?: ChatInputReceiptExpectation) {
  const human = record(humanValue), raw = record(receipt);
  if (!human || !raw || raw.committed !== true || human.role !== "human" || human.input_accepted_before_reply !== true ||
      human.id !== raw.humanMessageId || typeof human.content !== "string" ||
      (human.turn_id ?? human.turnId) !== raw.turnId || raw.inputSha256 !== observedChatInputHash(human.content, human.native_audio_input ?? human.nativeAudioInput) ||
      raw.createdAt !== undefined && raw.createdAt !== (human.created_at ?? human.createdAt) ||
      raw.attentionEpoch !== undefined && raw.attentionEpoch !== (human.attention_epoch ?? human.attentionEpoch)) {
    throw new Error("Received-input receipt references unavailable or different human ledger state.");
  }
  if (expected && (expected.turnId !== raw.turnId || expected.input !== human.content)) throw new Error("Received input belongs to another request.");
  const ledgerProvenance = human.input_provenance ?? human.inputProvenance;
  const audio = raw.nativeAudioInput === undefined ? undefined : verifiedNativeAudioReceipt(raw.nativeAudioInput);
  const ledgerAudio = human.native_audio_input ?? human.nativeAudioInput;
  if (JSON.stringify(audio) !== JSON.stringify(ledgerAudio === undefined ? undefined : verifiedNativeAudioReceipt(ledgerAudio)) ||
      expected?.nativeAudioInput && JSON.stringify(audio?.input) !== JSON.stringify(expected.nativeAudioInput)) throw new Error("Raw audio attribution differs between receipt and ledger.");
  if (JSON.stringify(raw.inputProvenance === undefined ? undefined : checkedChatInputProvenance(raw.inputProvenance)) !==
    JSON.stringify(ledgerProvenance === undefined ? undefined : checkedChatInputProvenance(ledgerProvenance))) throw new Error("Task input source differs between its durable receipt and ledger.");
  return receivedChatInput({ ...raw, committed: true,
    createdAt: raw.createdAt ?? human.created_at ?? human.createdAt,
    attentionEpoch: raw.attentionEpoch ?? human.attention_epoch ?? human.attentionEpoch },
    { ...(expected ?? { turnId: String(raw.turnId), input: human.content }),
      ...(ledgerProvenance !== undefined ? { inputProvenance: expected?.inputProvenance ?? checkedChatInputProvenance(ledgerProvenance) } : {}),
      ...(audio ? { nativeAudioInput: audio.input } : {}) });
}
