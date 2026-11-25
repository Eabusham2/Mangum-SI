import type { UserProfileAttachment } from "../../shared/userProfile";

function materialSize(bytes: number): string {
  const units = ["B", "KB", "MB", "GB", "TB", "PB"];
  let value = bytes, unit = 0;
  while (value >= 1000 && unit < units.length - 1) { value /= 1000; unit++; }
  return `${value.toLocaleString(undefined, { maximumFractionDigits: unit ? 1 : 0 })} ${units[unit]}`;
}

/** Metadata-only controls; native pickers and private copies stay in Main. */
export function PersonalizationMaterials({ attachments, savedIds, disabled = false, attaching, canAttach,
  onAttach, onRemove }: {
  attachments: readonly UserProfileAttachment[]; savedIds: ReadonlySet<string>;
  disabled?: boolean; attaching?: "files" | "folders"; canAttach: boolean;
  onAttach(selection: "files" | "folders"): void; onRemove(id: string): void;
}) {
  if (!canAttach && !attachments.length) return null;
  return <section className="onboarding-profile__notes" aria-label="Files about you">
    <strong>Files about you</strong>
    {canAttach ? <div className="onboarding-profile__actions">
      <button type="button" className="button button--ghost" disabled={disabled || Boolean(attaching)}
        onClick={() => onAttach("files")}>{attaching === "files" ? "Attaching files…" : "Attach files…"}</button>
      <button type="button" className="button button--ghost" disabled={disabled || Boolean(attaching)}
        onClick={() => onAttach("folders")}>{attaching === "folders" ? "Attaching folders…" : "Attach folders…"}</button>
    </div> : null}
    {attachments.length ? <ul aria-label="Personal files" style={{ maxHeight: "14rem", overflow: "auto", margin: 0, padding: 0, listStyle: "none" }}>
      {attachments.map(attachment => <li key={attachment.id} className="onboarding-profile__actions" style={{ justifyContent: "space-between" }}>
        <span style={{ minWidth: 0, flex: "1 1 12rem", overflowWrap: "anywhere" }}><strong>{attachment.name}</strong>
          <small> · {attachment.kind === "folder" ? `${attachment.fileCount.toLocaleString()} ${attachment.fileCount === 1 ? "file" : "files"}` : "File"} · {materialSize(attachment.bytes)} · {savedIds.has(attachment.id) ? "Saved" : "Not saved"}</small></span>
        <button type="button" className="button button--ghost" disabled={disabled || Boolean(attaching)}
          aria-label={`Remove ${attachment.name}`} onClick={() => onRemove(attachment.id)}>Remove</button>
      </li>)}
    </ul> : null}
  </section>;
}
