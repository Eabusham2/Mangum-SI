import React, { useMemo, useState } from "react";
import type { ActionEvent } from "../../shared/types";
import { fileDiffRows, fileDiffSummary, fileWritePreview, toolResultLabel, toolTextResult } from "./chatToolActivity";
import { FileDiffCounts } from "./ChatToolActivitySummary";
import "./chatToolActivity.css";

export function ChatToolActivityDetails({ event }: { event: ActionEvent }) {
  const [expanded, setExpanded] = useState(false);
  const preview = fileWritePreview(event), resultLabel = toolResultLabel(event);
  const counts = useMemo(() => fileDiffSummary(event), [event]);
  const result = useMemo(() => expanded ? toolTextResult(event) : undefined, [expanded, event]);
  const before = preview?.before.state === "absent" ? "" : preview?.before.text;
  const after = preview?.after.text;
  const canCompare = !!preview && preview.before.state !== "unavailable" && before !== undefined && after !== undefined;
  const diff = useMemo(() => expanded && canCompare ? fileDiffRows(before!, after!) : { rows: [], omittedRows: 0 }, [expanded, canCompare, before, after]);
  if (!preview && !resultLabel) return null;
  return <details className="chat-tool-result" onToggle={event => setExpanded(event.currentTarget.open)}>
    <summary>{preview ? `View changes — ${preview.path}` : resultLabel}{counts ? <FileDiffCounts counts={counts} /> : null}</summary>
    {expanded ? <div className="chat-tool-result__body">
      {preview ? <>
        <p>{preview.before.state === "absent" ? "New file" : "Compared with the contents observed before this write"}</p>
        {canCompare ? diff.rows.length ? <><pre className="chat-file-diff" aria-label={`File changes: ${preview.path}`}>
          {diff.rows.map((row, index) => <span className={`chat-file-diff__${row.kind}`} key={index}>
            <span className="chat-file-diff__number" aria-hidden="true">{row.before ?? ""}</span>
            <span className="chat-file-diff__number" aria-hidden="true">{row.after ?? ""}</span>
            <span>{row.kind === "added" ? "+" : row.kind === "removed" ? "−" : " "}{row.value.replace(/\r?\n$/, "")}</span>
            {!row.value.endsWith("\n") ? <small> (no newline)</small> : null}{"\n"}
          </span>)}
        </pre>{diff.omittedRows > 0 ? <p>{diff.omittedRows.toLocaleString()} further diff rows not displayed. This is a shortened preview.</p> : null}</> : <p>No text changes.</p> : <>
          <p>A complete comparison was not captured. {preview.before.reason ?? preview.after.reason}</p>
          {after !== undefined ? <pre aria-label="Written content">{after}</pre> : null}
        </>}
      </> : result ? <>{result.note ? <p>{result.note}</p> : null}<pre>{result.content}</pre></> : null}
    </div> : null}
  </details>;
}
