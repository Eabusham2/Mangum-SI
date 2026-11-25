import { useEffect, useRef, useState } from "react";
import type { BrainStorageOperationEvent, OmniApi } from "../../shared/types";
import { Icon } from "./icons";
import "./brainImportControl.css";

export type BrainImportSelection = { kind: "file" } | { kind: "url"; url: string; expectedSha256?: string };
export function nativeBrainImportSelection(url: string, checksum: string): BrainImportSelection {
  const parsed = new URL(url.trim());
  if (!["http:", "https:"].includes(parsed.protocol) || parsed.username || parsed.password) throw new Error("Use an HTTP or HTTPS bundle URL without embedded credentials.");
  const expectedSha256 = checksum.trim().toLowerCase();
  if (expectedSha256 && !/^[a-f0-9]{64}$/.test(expectedSha256)) throw new Error("SHA-256 must contain exactly 64 hexadecimal characters.");
  return { kind: "url", url: parsed.href, ...(expectedSha256 ? { expectedSha256 } : {}) };
}

export function BrainImportControl({ disabled = false, onImport, api, progress, pendingOperationId }: {
  disabled?: boolean;
  onImport(selection: BrainImportSelection, operationId: string): Promise<void>;
  api?: Pick<OmniApi["brain"], "cancelStorageOperation" | "resumeStorageOperation">;
  progress?: BrainStorageOperationEvent;
  pendingOperationId?: string;
}) {
  const [urlMode, setUrlMode] = useState(false), [url, setUrl] = useState(""), [checksum, setChecksum] = useState("");
  const [starting, setStarting] = useState(false), [error, setError] = useState("");
  const busy = starting || Boolean(pendingOperationId);
  const owner = useRef<string | null>(null), alive = useRef(true), operationControl = useRef(false);
  const menu = useRef<HTMLDetailsElement>(null);
  useEffect(() => { alive.current = true; return () => { alive.current = false; }; }, []);
  const start = async (selection: BrainImportSelection): Promise<void> => {
    if (owner.current || pendingOperationId || disabled || !api) return;
    const operationId = globalThis.crypto.randomUUID(); owner.current = operationId;
    setStarting(true); setError("");
    try { await onImport(selection, operationId); if (alive.current && menu.current) menu.current.open = false; }
    catch (failure) { if (alive.current) setError(failure instanceof Error ? failure.message : "The native brain could not be imported."); }
    finally { if (owner.current === operationId) owner.current = null; if (alive.current) setStarting(false); }
  };
  const control = async (kind: "stop" | "resume"): Promise<void> => {
    const operationId = pendingOperationId ?? owner.current;
    if (!operationId || !api || !progress || operationControl.current) return;
    operationControl.current = true; setError("");
    try { await (kind === "stop" ? api.cancelStorageOperation(operationId) : api.resumeStorageOperation(operationId));
    } catch (failure) { if (alive.current) setError(failure instanceof Error ? failure.message : String(failure)); }
    finally { operationControl.current = false; }
  };
  const active = progress && !["complete", "failed", "cancelled"].includes(progress.state);
  return <details ref={menu} className="library-export-menu brain-import-menu" onKeyDown={event => {
    if (event.key === "Escape" && menu.current) { event.preventDefault(); menu.current.open = false; menu.current.querySelector<HTMLElement>("summary")?.focus(); }
  }}>
    <summary className="button button--secondary" aria-disabled={disabled || !api}
      onClick={event => { if (disabled || !api) event.preventDefault(); }}>
      <Icon name="upload" size={16} /><span>{busy ? "Importing…" : "Import brain"}</span><span aria-hidden="true">▾</span>
    </summary>
    <div className="library-export-options brain-import-menu__body">
      <button type="button" className="library-export-option" disabled={busy} onClick={() => void start({ kind: "file" })}>Choose .omni file</button>
      <button type="button" className="library-export-option" disabled={busy} aria-expanded={urlMode} onClick={() => setUrlMode(value => !value)}>Import from URL</button>
      {urlMode ? <form className="brain-import-menu__form" onSubmit={event => {
        event.preventDefault(); try { void start(nativeBrainImportSelection(url, checksum)); }
        catch (failure) { setError(failure instanceof Error ? failure.message : "Enter a valid bundle URL."); }
      }}>
        <label>Native .omni URL<input type="url" required value={url} disabled={busy} placeholder="https://…/brain.omni" onChange={event => setUrl(event.currentTarget.value)} /></label>
        <label>SHA-256 (optional)<input type="text" value={checksum} disabled={busy} spellCheck={false} onChange={event => setChecksum(event.currentTarget.value)} /></label>
        <button type="submit" className="button button--primary" disabled={busy || !url.trim()}>Import URL</button>
      </form> : null}
      {busy || progress ? <div className="brain-import-menu__progress" role="status">
        <strong>{progress?.label ?? "Waiting for file selection…"}</strong>
        {progress ? <span>{progress.logicalBytesCompleted.toLocaleString()} bytes{progress.logicalBytesTotal > 0 ? ` of ${progress.logicalBytesTotal.toLocaleString()}` : ""}</span> : null}
        {active ? <div>{progress.state === "paused" ? <button type="button" className="button" onClick={() => void control("resume")}>Resume</button> : null}
          <button type="button" className="button" disabled={progress.state === "cancelling"} onClick={() => void control("stop")}>{progress.state === "cancelling" ? "Stopping…" : "Stop import"}</button></div> : null}
      </div> : null}
      {error ? <p role="alert">{error}</p> : null}
    </div>
  </details>;
}
