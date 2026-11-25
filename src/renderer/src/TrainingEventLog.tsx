import { useCallback, useEffect, useRef, useState } from "react";
import type { JournalLedgerPage, OmniApi, RuntimeJob } from "../../shared/types";
import { trainingLogRows } from "../../shared/trainingEventLog";
import { conciseUiMessage } from "./uiPresentation";
import "./trainingEventLog.css";

/** Reads real retained activity pages; opening the log never starts learning. */
export function TrainingEventLog(props: { brainId: string; api?: Pick<OmniApi["brain"], "journalPage">; job?: RuntimeJob | null; warning?: string }) {
  return <TrainingEventLogOwner key={props.brainId} {...props} />;
}

function TrainingEventLogOwner({ brainId, api, job, warning }: Parameters<typeof TrainingEventLog>[0]) {
  const [open, setOpen] = useState(false), [page, setPage] = useState<JournalLedgerPage>();
  const [cursors, setCursors] = useState<Array<string | undefined>>([undefined]);
  const [busy, setBusy] = useState(false), [error, setError] = useState("");
  const owner = useRef<object | null>({}), sequence = useRef(0), pending = useRef(false);
  const cursor = cursors.at(-1), live = Boolean(job && ["queued", "running", "cancelling"].includes(job.state));
  useEffect(() => { owner.current = {}; return () => { owner.current = null; sequence.current++; }; }, []);
  const load = useCallback(async () => {
    if (!api || !owner.current || pending.current) return;
    const current = owner.current, ticket = ++sequence.current;
    pending.current = true; setBusy(true); setError("");
    try {
      const value = await api.journalPage(brainId, cursor, 80);
      if (current !== owner.current || ticket !== sequence.current) return;
      if (value.brainId !== brainId || !Array.isArray(value.entries)) throw new Error("The training log response belongs to a different brain.");
      setPage(value);
    } catch (reason) {
      if (current === owner.current && ticket === sequence.current) setError(conciseUiMessage(reason, "Saved training events could not load."));
    } finally { if (current === owner.current && ticket === sequence.current) { pending.current = false; setBusy(false); } }
  }, [api, brainId, cursor]);
  useEffect(() => {
    if (!open) return;
    void load();
    if (!live || cursors.length > 1) return;
    const timer = setInterval(() => { void load(); }, 2000);
    return () => clearInterval(timer);
  }, [open, load, live, cursors.length]);
  const rows = trainingLogRows(page?.entries ?? []);
  return <details className="training-event-log" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Training log</summary>
    {open ? <div className="training-event-log__body">
      {!api ? <p>Saved training events are available in the connected desktop app.</p> : null}
      {warning || job?.trainingLogWarning ? <p role="alert">{warning || job?.trainingLogWarning}</p> : null}
      {error ? <p role="alert">{error}</p> : null}
      {busy && !page ? <p role="status">Reading saved events…</p> : null}
      {page ? <>
        <ol aria-label="Chronological training events" className="training-event-log__entries">
          {rows.map(({ entry, sequence: ordinal, detail }) => <li key={ordinal}>
            <time dateTime={entry.createdAt}>{new Date(entry.createdAt).toLocaleString()}</time>
            <strong>{entry.summary}</strong>
            {detail ? <details><summary>Details</summary><p>{detail}</p></details> : null}
          </li>)}
        </ol>
        {!rows.length ? <p>No training events in this activity page.</p> : null}
        <div className="training-event-log__navigation">
          <span>{page.entries.length.toLocaleString()} of {page.totalEntries.toLocaleString()} saved activity records in this page</span>
          {page.nextCursor ? <button type="button" disabled={busy} onClick={() => setCursors(values => [...values, page.nextCursor])}>Older events</button> : null}
          {cursors.length > 1 ? <button type="button" disabled={busy} onClick={() => setCursors(values => values.slice(0, -1))}>Newer events</button>
            : <button type="button" disabled={busy || !api} onClick={() => void load()}>Refresh</button>}
        </div>
      </> : null}
    </div> : null}
  </details>;
}
