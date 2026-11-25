/** Presentation-copy correlation only. These fields never grant RAM or tools. */
export interface ChatOutputDesktopReceipt {
  format: "omni-desktop-chat-copy";
  version: 1;
  sinkId: string;
  nonce: string;
  brainId: string;
  turnId: string;
  resultSha256: string;
}

export interface ChatOutputRecoveryNotice {
  format: "omni-chat-output-recovery-notice";
  version: 1;
  brainId: string;
  turnId: string;
  state: "held" | "resuming";
  notice: string;
}

const fields = ["format", "version", "sinkId", "nonce", "brainId", "turnId", "resultSha256"];
const id = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
export function checkedChatOutputDesktopReceipt(value: unknown): Readonly<ChatOutputDesktopReceipt> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid desktop chat copy receipt.");
  const row = value as Record<string, unknown>;
  if (Object.keys(row).length !== fields.length || fields.some(key => !Object.hasOwn(row, key)) ||
      row.format !== "omni-desktop-chat-copy" || row.version !== 1 ||
      [row.sinkId, row.nonce, row.brainId, row.turnId].some(value => typeof value !== "string" || !id.test(value)) ||
      typeof row.resultSha256 !== "string" || !/^[a-f0-9]{64}$/.test(row.resultSha256))
    throw new Error("Invalid desktop chat copy receipt.");
  return Object.freeze({ ...row }) as unknown as Readonly<ChatOutputDesktopReceipt>;
}
