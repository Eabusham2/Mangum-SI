import { useCallback, useEffect, useRef, useState } from "react";
import type { ChatResult, OmniApi } from "../../shared/types";
import { checkedChatOutputDesktopReceipt, type ChatOutputDesktopReceipt } from "../../shared/chatOutputDesktop";

type CopyApi = Pick<OmniApi["chat"], "acknowledgeOutputCopy">;
/** Renderer lifecycle only. The real Main sink checks sender/process/nonce;
 * staging a receipt here never allocates resources or grants delivery. */
export class DesktopChatCopyAdoptions {
  private readonly pending = new Map<string, { receipt: ChatOutputDesktopReceipt; running?: Promise<void> }>();
  private closed = false;
  private revision = 0;
  constructor(private readonly api: CopyApi | undefined, private readonly notice: (error: unknown) => void = console.warn) {}
  open(): void { this.closed = false; }
  stage(result: Pick<ChatResult, "desktopOutputCopy">): number {
    if (!result.desktopOutputCopy) return this.revision;
    const receipt = checkedChatOutputDesktopReceipt(result.desktopOutputCopy), prior = this.pending.get(receipt.sinkId);
    if (prior && (prior.receipt.nonce !== receipt.nonce || prior.receipt.resultSha256 !== receipt.resultSha256 ||
        prior.receipt.brainId !== receipt.brainId || prior.receipt.turnId !== receipt.turnId))
      throw new Error("Desktop copy adoption changed its exact receipt.");
    if (!prior) { this.pending.set(receipt.sinkId, { receipt }); this.revision++; }
    if (this.closed) void this.acknowledge(receipt.sinkId);
    return this.revision;
  }
  isOpen(): boolean { return !this.closed; }
  async acknowledge(id: string): Promise<void> {
    const entry = this.pending.get(id); if (!entry) return;
    if (entry.running) return entry.running;
    const run = (async () => {
      try {
        if (typeof this.api?.acknowledgeOutputCopy !== "function") throw new Error("Desktop copy adoption bridge is unavailable; Main retains the original output.");
        await this.api.acknowledgeOutputCopy(entry.receipt);
        if (this.pending.get(id) === entry) this.pending.delete(id);
      } catch (error) { try { this.notice(error); } catch { /* Diagnostics are not delivery authority. */ } }
    })();
    entry.running = run;
    try { await run; } finally { if (entry.running === run) entry.running = undefined; }
  }
  committed(): void { for (const id of this.pending.keys()) void this.acknowledge(id); }
  discard(result: Pick<ChatResult, "desktopOutputCopy">): void {
    this.stage(result); if (result.desktopOutputCopy) void this.acknowledge(result.desktopOutputCopy.sinkId);
  }
  close(): void { this.closed = true; this.committed(); }
}

/** Only a completed React commit drains normal adoptions. Stale/unmounted
 * results cross an explicit no-future-use discard boundary instead. */
export function useDesktopChatCopyAdoption(api: CopyApi | undefined): (result: Pick<ChatResult, "desktopOutputCopy">, discard?: boolean) => void {
  const queue = useRef<DesktopChatCopyAdoptions | undefined>(undefined);
  queue.current ??= new DesktopChatCopyAdoptions(api);
  const [revision, setRevision] = useState(0);
  useEffect(() => { const current = queue.current!; current.open(); return () => current.close(); }, []);
  useEffect(() => { queue.current!.committed(); }, [revision]);
  return useCallback((result: Pick<ChatResult, "desktopOutputCopy">, discard = false) => {
    const current = queue.current!;
    try {
      if (discard || !current.isOpen()) current.discard(result);
      else setRevision(current.stage(result));
    } catch (error) { console.warn("Desktop output adoption remains pending", error); }
  }, []);
}
