import { Icon, type IconName } from "./icons";
import type { ToolIcon } from "../../shared/toolIcons";
import { ToolGlyph } from "./ToolGlyph";
import { useMemo } from "react";
import type { ActionEvent } from "../../shared/types";
import { fileDiffSummary, type FileDiffSummary } from "./chatToolActivity";
import "./chatToolActivity.css";

export function FileDiffCounts({ counts }: { counts: FileDiffSummary }) {
  return <span className="chat-file-diff-counts" role="group"
    aria-label={`${counts.added.toLocaleString()} ${counts.added === 1 ? "line" : "lines"} added, ${counts.removed.toLocaleString()} ${counts.removed === 1 ? "line" : "lines"} removed`}>
    <span className="chat-file-diff-counts__added" aria-hidden="true">+{counts.added.toLocaleString()}</span>
    <span className="chat-file-diff-counts__removed" aria-hidden="true">−{counts.removed.toLocaleString()}</span>
  </span>;
}

/** The actual compact timeline content, shared with component/visual checks. */
export function ChatToolActivitySummary({ activity, icon, declaredIcon, stateLabel, searchActivity, childStatus, event }: {
  activity: { title: string; detail?: string }; icon: IconName; stateLabel: string;
  declaredIcon?: ToolIcon;
  searchActivity?: string | null; childStatus?: string; event?: ActionEvent;
}) {
  const counts = useMemo(() => event ? fileDiffSummary(event) : undefined, [event]);
  return <>
    <span className="chat-action-card__icon"><ToolGlyph declaredIcon={declaredIcon} fallback={icon} size={15} /></span>
    <span className="chat-action-card__summary-copy">
      <strong>{activity.title}{counts ? <FileDiffCounts counts={counts} /> : null}</strong>
      <small>{searchActivity ? `${stateLabel} · ${searchActivity}` : stateLabel}{activity.detail ? ` · ${activity.detail}` : ""}{childStatus ? ` · ${childStatus}` : ""}</small>
    </span>
    <Icon name="chevron" size={13} />
  </>;
}
