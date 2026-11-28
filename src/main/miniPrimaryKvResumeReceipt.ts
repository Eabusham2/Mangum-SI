import { ChatOutputReceiveSource } from "./chatOutputReceive";

interface MiniPrimaryKvResumeReceiptInput {
  readonly brainId: string;
  readonly turnId: string;
  readonly checkpointId: string;
  readonly workerPid: number;
  readonly reply: ChatOutputReceiveSource;
  requireCurrent(): void;
}
const issuance = {};
const issued = new WeakMap<MiniPrimaryKvResumeReceipt, () => void>();

/** Carries terminal receipt custody only, never a dispatch or paging grant. */
export class MiniPrimaryKvResumeReceipt {
  readonly brainId: string;
  readonly turnId: string;
  readonly checkpointId: string;
  readonly workerPid: number;
  readonly reply: ChatOutputReceiveSource;

  constructor(key: object, input: MiniPrimaryKvResumeReceiptInput) {
    if (key !== issuance || !(input.reply instanceof ChatOutputReceiveSource) ||
        input.reply.target.originalMethod !== "resume_chat" || input.reply.target.brainId !== input.brainId ||
        input.reply.target.turnId !== input.turnId || !/^[a-f0-9]{32}$/.test(input.checkpointId) ||
        !Number.isSafeInteger(input.workerPid) || input.workerPid <= 0 || input.workerPid === process.pid ||
        typeof input.requireCurrent !== "function")
      throw new Error("Mini primary KV receipt needs its actual Main-owned completed Resume.");
    this.brainId = input.brainId; this.turnId = input.turnId; this.checkpointId = input.checkpointId;
    this.workerPid = input.workerPid; this.reply = input.reply;
    issued.set(this, input.requireCurrent);
    Object.freeze(this);
    this.requireCurrent();
  }

  requireCurrent(): void {
    const requireOwner = issued.get(this);
    if (!requireOwner) throw new Error("Mini primary KV receipt has no actual Main issuance.");
    const checked: unknown = requireOwner();
    if (checked !== undefined) throw new Error("Mini primary KV receipt requires a synchronous original owner.");
    this.reply.require();
  }
}

export function issueMiniPrimaryKvResumeReceipt(input: MiniPrimaryKvResumeReceiptInput): MiniPrimaryKvResumeReceipt {
  return new MiniPrimaryKvResumeReceipt(issuance, input);
}
