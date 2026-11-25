import type { BuildProgressEvent } from "../../shared/types";
import type { WorkspaceSession } from "./workspaceTabsState";

export interface WorkspaceCreateIntent { uiRequestId: string; brainId?: string }
/** A display name, newest global event or another tab is never a build owner. */
export function matchWorkspaceBuildEvent(session: WorkspaceSession, event: BuildProgressEvent, intent: WorkspaceCreateIntent | null): boolean {
  if (event.brainId && event.job?.brainId && event.brainId !== event.job.brainId) return false;
  const brainId = event.brainId ?? event.job?.brainId;
  if (session.kind === "brain") return brainId === session.brainId;
  if (!intent || event.uiRequestId !== intent.uiRequestId) return false;
  if (brainId && intent.brainId && brainId !== intent.brainId) return false;
  if (brainId) intent.brainId = brainId;
  return true;
}
