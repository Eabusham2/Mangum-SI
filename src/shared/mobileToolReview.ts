/** Display-only view of an exact pending host approval. Never carries a tool grant. */
export interface MobileToolReview {
  actionEventId: string;
  reviewId: string;
  toolId: string;
  action: string;
  argumentDetails: string;
  advisory?: string;
  expiresAt: string;
}

export type MobileToolReviewChoice = "approve" | "decline";
