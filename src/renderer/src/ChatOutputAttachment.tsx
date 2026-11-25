import { useEffect, useRef, useState } from "react";
import type { ActionEvent } from "../../shared/types";
import type { ChatTaskAttachmentHandle } from "../../shared/taskAttachments";
import { outputAttachmentFromAction } from "./chatOutputAttachmentPresentation";
import { TaskAttachmentStrip } from "./TaskAttachmentStrip";

export function ChatOutputAttachment({ event }: { event: ActionEvent }) {
  const receipt = outputAttachmentFromAction(event);
  const id = receipt?.attachment.id, hash = receipt?.attachment.contentSha256;
  const receiptKey = receipt ? JSON.stringify(receipt) : "";
  const [file, setFile] = useState<ChatTaskAttachmentHandle>();
  const [status, setStatus] = useState(""), [saving, setSaving] = useState(false);
  const owner = useRef<object | null>(null);
  const pending = useRef(false);
  useEffect(() => {
    const active = {}; owner.current = active; pending.current = false; setFile(undefined); setStatus(""); setSaving(false);
    if (!id || !hash) return;
    const api = window.omni?.chat.attachments;
    if (!api?.outputForUser) { setStatus("Saved file review is available in the connected desktop app."); return; }
    void api.outputForUser(event.brainId, JSON.parse(receiptKey)).then(value => {
      if (owner.current !== active) return;
      if (!value || value.contentSha256 !== hash || !["bound", "retired"].includes(value.state)) throw new Error("The exact retained output file is unavailable.");
      setFile(value);
    }).catch(error => { if (owner.current === active) setStatus(error instanceof Error ? error.message : String(error)); });
    return () => { if (owner.current === active) owner.current = null; };
  }, [event.brainId, id, hash, receiptKey]);
  if (!receipt) return null;
  const save = async () => {
    const api = window.omni?.chat.attachments, active = owner.current;
    if (!file || !active || pending.current || !api?.saveCopy) return;
    pending.current = true;
    setSaving(true); setStatus("");
    try { const result = await api.saveCopy(event.brainId, file.id, file.contentSha256);
      if (owner.current === active) setStatus(result.saved ? "Copy saved." : "");
    } catch (error) { if (owner.current === active) setStatus(error instanceof Error ? error.message : String(error)); }
    finally { if (owner.current === active) { pending.current = false; setSaving(false); } }
  };
  return <section aria-label="File attached by the brain" className="chat-output-attachment">
    {file ? <><TaskAttachmentStrip entries={[file]} />
      <button type="button" className="button button--secondary" disabled={saving || !window.omni?.chat.attachments.saveCopy}
        onClick={() => void save()}>{saving ? "Saving copy…" : "Save copy"}</button></> : null}
    {status ? <p role="status">{status}</p> : null}
  </section>;
}
