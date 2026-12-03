import { createHash, randomUUID } from "node:crypto";

export interface CompanionReviewPage {
  id: string; page: number; pageCount: number; pageSha256: string;
  detail: string; scope: "brain" | "installation";
}
export type CompanionReviewResult = { schemaVersion: 1; brainId: string } & (
  { state: "review-required"; review: CompanionReviewPage } | { state: "applied" | "declined"; result?: unknown });
interface PendingReview {
  id: string; brainId: string; deviceId: string; scope: "brain" | "installation";
  pages: string[]; page: number; expiresAt: number; signal: AbortSignal;
  assertCurrent(): void; apply(): Promise<unknown>; abort(): void; timer?: NodeJS.Timeout;
}

/** Exact, deliberate paired-user review. Preparing a change grants no effect;
 * each full disclosure page must be acknowledged before its one-use commit.
 * The original Main closures still check target revisions at publication.
 */
export class CompanionExactReviews {
  private readonly pending = new Map<string, PendingReview>();
  constructor(private readonly pageCharacters = 8_000) {
    if (!Number.isSafeInteger(pageCharacters) || pageCharacters < 1) throw new Error("Invalid review page size.");
  }

  private retire(value: PendingReview): void {
    if (this.pending.get(value.id) === value) this.pending.delete(value.id);
    value.signal.removeEventListener("abort", value.abort);
    if (value.timer) clearTimeout(value.timer);
  }

  private check(value: PendingReview): void {
    value.signal.throwIfAborted();
    if (value.expiresAt <= Date.now() || this.pending.get(value.id) !== value) throw new Error("This exact review expired. Refresh the current selection.");
    value.assertCurrent();
  }

  private present(value: PendingReview): CompanionReviewResult & { state: "review-required" } {
    this.check(value);
    const detail = value.pages[value.page]!;
    const pageSha256 = createHash("sha256").update(JSON.stringify([value.id, value.brainId, value.deviceId,
      value.scope, value.page, value.pages.length, detail])).digest("hex");
    return { schemaVersion: 1, brainId: value.brainId, state: "review-required",
      review: { id: value.id, page: value.page + 1, pageCount: value.pages.length, pageSha256, detail, scope: value.scope } };
  }

  prepare(input: Omit<PendingReview, "id" | "pages" | "page" | "expiresAt" | "abort" | "timer"> & { detail: string }):
    CompanionReviewResult & { state: "review-required" } {
    input.signal.throwIfAborted(); input.assertCurrent();
    for (const value of this.pending.values()) {
      if (value.expiresAt <= Date.now() || value.signal.aborted || value.deviceId === input.deviceId) this.retire(value);
    }
    const points = Array.from(input.detail), pages: string[] = [];
    for (let start = 0; start < points.length; start += this.pageCharacters) pages.push(points.slice(start, start + this.pageCharacters).join(""));
    if (!pages.length) throw new Error("A review must disclose its exact proposed change.");
    const value: PendingReview = { ...input, id: randomUUID(), pages, page: 0,
      expiresAt: Date.now() + 10 * 60_000, abort: () => this.retire(value) };
    this.pending.set(value.id, value);
    value.signal.addEventListener("abort", value.abort, { once: true });
    value.timer = setTimeout(value.abort, Math.max(0, value.expiresAt - Date.now()));
    value.timer.unref();
    return this.present(value);
  }

  async confirm(brainId: string, deviceId: string,
    decision: { reviewId: string; pageSha256: string; confirmed: boolean }): Promise<CompanionReviewResult> {
    const value = this.pending.get(decision.reviewId);
    if (!value || value.brainId !== brainId || value.deviceId !== deviceId || typeof decision.confirmed !== "boolean")
      throw new Error("This paired device does not own that exact pending review.");
    this.check(value);
    const page = this.present(value).review;
    if (page.pageSha256 !== decision.pageSha256) throw new Error("The disclosure page changed or has already been answered.");
    if (!decision.confirmed) {
      this.retire(value);
      return { schemaVersion: 1, brainId, state: "declined" };
    }
    if (value.page + 1 < value.pages.length) {
      value.page += 1;
      return this.present(value);
    }
    // Consume before any await. Concurrent/replayed confirmations can never
    // enter the action twice, including a commit that later reports failure.
    value.signal.throwIfAborted(); value.assertCurrent();
    this.retire(value);
    const result = await value.apply();
    return { schemaVersion: 1, brainId, state: "applied", ...(result === undefined ? {} : { result }) };
  }
}
