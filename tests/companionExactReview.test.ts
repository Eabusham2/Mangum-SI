import { expect, it } from "vitest";
import { CompanionExactReviews } from "../src/main/companionExactReview";

it("requires every exact disclosure page and consumes the final decision once", async () => {
  const reviews = new CompanionExactReviews(8);
  const lifetime = new AbortController();
  let writes = 0;
  const first = reviews.prepare({ brainId: "brain", deviceId: "phone", scope: "installation",
    detail: "first123second45third678", signal: lifetime.signal,
    assertCurrent: () => undefined, apply: async () => { writes += 1; } });
  expect(first.review.detail).toBe("first123");
  expect(writes).toBe(0);
  await expect(reviews.confirm("brain", "other", { reviewId: first.review.id,
    pageSha256: first.review.pageSha256, confirmed: true })).rejects.toThrow();
  await expect(reviews.confirm("brain", "phone", { reviewId: first.review.id,
    pageSha256: "0".repeat(64), confirmed: true })).rejects.toThrow();
  const second = await reviews.confirm("brain", "phone", { reviewId: first.review.id,
    pageSha256: first.review.pageSha256, confirmed: true });
  expect(second.state).toBe("review-required");
  if (second.state !== "review-required") throw new Error("missing second page");
  expect(second.review.detail).toBe("second45");
  expect(writes).toBe(0);
  const third = await reviews.confirm("brain", "phone", { reviewId: second.review.id,
    pageSha256: second.review.pageSha256, confirmed: true });
  if (third.state !== "review-required") throw new Error("missing third page");
  expect(third.review.detail).toBe("third678");
  expect(await reviews.confirm("brain", "phone", { reviewId: third.review.id,
    pageSha256: third.review.pageSha256, confirmed: true })).toMatchObject({ state: "applied" });
  expect(writes).toBe(1);
  await expect(reviews.confirm("brain", "phone", { reviewId: third.review.id,
    pageSha256: third.review.pageSha256, confirmed: true })).rejects.toThrow();
  expect(writes).toBe(1);
});

it("never applies a declined or disconnected pairing's pending change", async () => {
  const reviews = new CompanionExactReviews();
  let writes = 0;
  const signal = new AbortController();
  const input = { brainId: "brain", deviceId: "phone", scope: "brain" as const, detail: "exact permission change",
    signal: signal.signal, assertCurrent: () => undefined, apply: async () => { writes += 1; } };
  const first = reviews.prepare(input);
  expect(await reviews.confirm("brain", "phone", { reviewId: first.review.id,
    pageSha256: first.review.pageSha256, confirmed: false })).toMatchObject({ state: "declined" });
  const next = reviews.prepare(input);
  signal.abort();
  await expect(reviews.confirm("brain", "phone", { reviewId: next.review.id,
    pageSha256: next.review.pageSha256, confirmed: true })).rejects.toThrow();
  expect(writes).toBe(0);
});
