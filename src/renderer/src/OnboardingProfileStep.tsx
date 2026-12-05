import React, { useEffect, useId, useRef, useState } from "react";
import { PRODUCT_SHORT_NAME } from "../../shared/productBrand";
import { USER_PROFILE_FIELDS, USER_PROFILE_TEXT_LIMIT, localProfileDate, normalizeUserProfile, type UserProfile, type UserProfileApi, type UserProfileAttachment, type UserProfileSnapshot } from "../../shared/userProfile";
import { LinkedVaultControls } from "./LinkedVaultAccess";
import { PersonalizationMaterials } from "./PersonalizationMaterials";

export type OnboardingProfileApi = UserProfileApi;
export interface OnboardingProfileStepProps {
  api?: OnboardingProfileApi;
  preview?: boolean;
  showTutorialHints?: boolean;
  onInteract?(): void;
  onSkip?(): void;
}
type ProfileDraft = Required<UserProfile>;
const PROFILE_KEYS = USER_PROFILE_FIELDS;
const EMPTY_DRAFT: ProfileDraft = { fullName: "", preferredHandle: "", preferredName: "", birthday: "", gender: "", notes: "" };
const PROFILE_LABELS: Record<(typeof PROFILE_KEYS)[number], string> = {
  fullName: "Full name", preferredHandle: "Preferred handle", preferredName: "What should we call you?", birthday: "Birthday", gender: "Gender", notes: "Anything else you’d like it to know (optional)"
};

export function profileDraftFields(draft: UserProfile): UserProfile {
  return Object.fromEntries(PROFILE_KEYS.flatMap(key => {
    const value = draft[key] ?? "";
    return value.trim() ? [[key, key === "notes" ? value : value.trim()]] : [];
  }));
}

function fromSnapshot(snapshot: UserProfileSnapshot): ProfileDraft {
  return { ...EMPTY_DRAFT, ...snapshot.fields };
}

export function profileBirthdayValid(value: string, today = localProfileDate()): boolean {
  try { normalizeUserProfile({ birthday: value }, today); return true; } catch { return false; }
}

interface MaterialOwner {
  api?: UserProfileApi; saved: Set<string>; staged: Set<string>; saving: Set<string>; discarding: Set<string>; closed: boolean;
  picker?: { requestId: string };
}
const NO_SAVED_MATERIALS: ReadonlySet<string> = new Set();
function sameMaterialIds(left: readonly { id: string }[], right: readonly { id: string }[]): boolean {
  return left.length === right.length && left.every((item, index) => item.id === right[index]?.id);
}
/** Only unsaved private copies are ours to discard. Main also rechecks saved
 * references under its queue, including when a Save acknowledgement is lost. */
async function discardMaterials(scope: MaterialOwner, ids: readonly string[], onFailure?: () => void): Promise<void> {
  if (!scope.api?.discardPersonalMaterial) return;
  const pending = [...new Set(ids)].filter(id => scope.staged.has(id) && !scope.saved.has(id) && !scope.saving.has(id) && !scope.discarding.has(id));
  if (!pending.length) return;
  for (const id of pending) scope.discarding.add(id);
  try {
    await scope.api.discardPersonalMaterial({ ids: pending });
    for (const id of pending) scope.staged.delete(id);
  } catch { onFailure?.(); }
  finally { for (const id of pending) scope.discarding.delete(id); }
}
function cancelMaterialPicker(scope: MaterialOwner): void {
  const picker = scope.picker;
  if (!picker) return;
  scope.picker = undefined;
  void scope.api?.cancelPersonalMaterial?.({ requestId: picker.requestId }).catch(() => undefined);
}

/** Personal preferences are read from the private bridge, never localStorage or a model. */
export function OnboardingProfileStep({ api, preview = false, showTutorialHints = true, onInteract, onSkip }: OnboardingProfileStepProps) {
  const [snapshot, setSnapshot] = useState<UserProfileSnapshot>();
  const [draft, setDraft] = useState<ProfileDraft>({ ...EMPTY_DRAFT });
  const [materials, setMaterials] = useState<UserProfileAttachment[]>([]);
  const [loading, setLoading] = useState(Boolean(api)), [saving, setSaving] = useState(false);
  const [importing, setImporting] = useState<"vault" | "exports" | "files" | "folders">();
  const [status, setStatus] = useState(""), [failed, setFailed] = useState(false);
  const [loadAttempt, setLoadAttempt] = useState(0), [confirmClear, setConfirmClear] = useState(false);
  const owner = useRef(0), busy = useRef(false);
  // Vault reads can finish after more typing. Merge with the latest authored
  // draft rather than the render that opened the native picker.
  const draftRef = useRef<ProfileDraft>({ ...EMPTY_DRAFT });
  const materialDraft = useRef<UserProfileAttachment[]>([]), materialOwner = useRef<MaterialOwner | undefined>(undefined);
  const materialPicker = useRef(0);
  const id = useId();
  const dirty = snapshot !== undefined && (PROFILE_KEYS.some(key => draft[key] !== (snapshot.fields[key] ?? "")) || !sameMaterialIds(materials, snapshot.attachments ?? []));
  const birthdayValid = profileBirthdayValid(draft.birthday);
  const textValid = PROFILE_KEYS.every(key => key === "birthday" || key === "notes" || (draft[key].length <= USER_PROFILE_TEXT_LIMIT && !/[\u0000-\u001f\u007f]/u.test(draft[key])));

  useEffect(() => {
    const current = ++owner.current;
    const scope: MaterialOwner = { api, saved: new Set(), staged: new Set(), saving: new Set(), discarding: new Set(), closed: false };
    materialOwner.current = scope; materialDraft.current = []; setMaterials([]);
    const dispose = (): void => {
      owner.current += 1; scope.closed = true;
      cancelMaterialPicker(scope);
      void discardMaterials(scope, [...scope.staged]);
      if (materialOwner.current === scope) materialOwner.current = undefined;
    };
    busy.current = false; setSaving(false); setImporting(undefined); setSnapshot(undefined);
    draftRef.current = { ...EMPTY_DRAFT }; setDraft(draftRef.current);
    setConfirmClear(false); setStatus(""); setFailed(false);
    if (!api) { setLoading(false); return dispose; }
    setLoading(true);
    // Only a read occurs on entry. Typing, skipping and autoplay never call save or clear.
    void api.get().then(value => {
      if (owner.current !== current) return;
      scope.saved = new Set((value.attachments ?? []).map(item => item.id));
      materialDraft.current = value.attachments ?? []; setMaterials(materialDraft.current);
      setSnapshot(value); draftRef.current = fromSnapshot(value); setDraft(draftRef.current); setLoading(false);
    }).catch(() => {
      if (owner.current !== current) return;
      setLoading(false); setFailed(true); setStatus("Could not read your saved profile. Check available RCC/resources and retry, or skip this step.");
    });
    return dispose;
  }, [api, loadAttempt]);

  const change = (key: (typeof PROFILE_KEYS)[number], value: string): void => {
    onInteract?.(); draftRef.current = { ...draftRef.current, [key]: value }; setDraft(draftRef.current);
    setStatus(""); setFailed(false); setConfirmClear(false);
  };
  const save = async (event: React.FormEvent): Promise<void> => {
    event.preventDefault();
    if (!api || materialOwner.current?.api !== api || !snapshot || loading || busy.current || !dirty || !birthdayValid || !textValid) return;
    onInteract?.(); busy.current = true; setSaving(true); setStatus(""); setFailed(false);
    const current = owner.current;
    const scope = materialOwner.current, submittedMaterials = materialDraft.current;
    const materialIds = submittedMaterials.map(item => item.id);
    const materialsChanged = !sameMaterialIds(submittedMaterials, snapshot.attachments ?? []);
    try {
      const submitted = draftRef.current;
      const estimate = PROFILE_KEYS.reduce((total, key) => total + submitted[key].length, 0);
      if (api.checkResources) {
        const resources = await api.checkResources({ textUnits: estimate });
        if (owner.current !== current) return;
        if (!resources.allowed) { setFailed(true); setStatus(resources.message); return; }
      }
      for (const id of materialIds) scope?.saving.add(id);
      const saved = await api.save({ expectedRevision: snapshot.revision, fields: profileDraftFields(submitted),
        ...(materialsChanged ? { attachmentIds: materialIds } : {}) });
      const acknowledgedMaterials = saved.attachments ?? (submittedMaterials.length === 0 ? [] : materialsChanged ? undefined : submittedMaterials);
      // Transfer custody before checking mounted/adapter ownership. A Close
      // during Save must never delete the references that Main committed.
      if (scope && acknowledgedMaterials) {
        scope.saved = new Set(acknowledgedMaterials.map(item => item.id));
        for (const id of scope.saved) scope.staged.delete(id);
      }
      if (owner.current !== current) return;
      setSnapshot(saved.attachments === undefined && acknowledgedMaterials?.length ? { ...saved, attachments: acknowledgedMaterials } : saved);
      if (acknowledgedMaterials) { materialDraft.current = acknowledgedMaterials; setMaterials(acknowledgedMaterials); }
      draftRef.current = fromSnapshot(saved); setDraft(draftRef.current);
      if (!acknowledgedMaterials) { setFailed(true); setStatus("Your details were saved, but attached files could not be confirmed. Reload to review them."); return; }
      setStatus(preview ? "Demo profile saved in this preview only. It disappears when the preview reloads." : "Your private local profile was saved.");
    } catch {
      if (owner.current !== current) return;
      setFailed(true); setStatus("Could not save your profile. Your edits are still here. Check RCC/resources and retry, or reload the saved profile if it changed elsewhere.");
    } finally {
      if (scope) {
        for (const id of materialIds) scope.saving.delete(id);
        if (scope.closed) void discardMaterials(scope, [...scope.staged]);
      }
      if (owner.current === current) { busy.current = false; setSaving(false); }
    }
  };
  const clear = async (): Promise<void> => {
    if (!api || materialOwner.current?.api !== api || !snapshot || loading || busy.current || !confirmClear) return;
    onInteract?.(); busy.current = true; setSaving(true); setStatus(""); setFailed(false);
    const current = owner.current, scope = materialOwner.current;
    try {
      const cleared = await api.clear({ expectedRevision: snapshot.revision });
      if (scope?.api === api) { scope.saved = new Set((cleared.attachments ?? []).map(item => item.id)); void discardMaterials(scope, [...scope.staged]); }
      if (owner.current !== current) return;
      materialDraft.current = cleared.attachments ?? []; setMaterials(materialDraft.current);
      setSnapshot(cleared); draftRef.current = fromSnapshot(cleared); setDraft(draftRef.current); setConfirmClear(false);
      setStatus(preview ? "Demo profile cleared in this preview." : "Saved profile cleared. Information a brain already learned is not erased.");
    } catch {
      if (owner.current !== current) return;
      setFailed(true); setStatus("Could not clear the saved profile. Nothing is being reported as deleted; reload it and try again.");
    } finally {
      if (owner.current === current) { busy.current = false; setSaving(false); }
    }
  };
  const attachMaterials = async (selection: "files" | "folders"): Promise<void> => {
    const scope = materialOwner.current;
    if (!api?.attachPersonalMaterial || !scope || scope.api !== api || !snapshot || loading || busy.current) return;
    onInteract?.(); busy.current = true; setImporting(selection); setStatus(""); setFailed(false); setConfirmClear(false);
    const current = owner.current;
    const picker = ++materialPicker.current;
    const requestId = globalThis.crypto.randomUUID(); scope.picker = { requestId };
    try {
      const result = await api.attachPersonalMaterial({ selection, requestId });
      if (result.kind === "attached") {
        for (const item of result.attachments) if (!scope.saved.has(item.id)) scope.staged.add(item.id);
        if (owner.current !== current || scope.closed || materialPicker.current !== picker) { void discardMaterials(scope, result.attachments.map(item => item.id)); return; }
        if (!result.attachments.length) { setStatus(result.skippedFileCount ? `${result.skippedFileCount} files could not be attached.` : "No files were attached."); return; }
        const combined = new Map(materialDraft.current.map(item => [item.id, item]));
        for (const item of result.attachments) if (!combined.has(item.id)) combined.set(item.id, item);
        materialDraft.current = [...combined.values()];
        setMaterials(materialDraft.current);
        setStatus(result.skippedFileCount ? `${result.skippedFileCount} files could not be attached. Choose Save about you to keep the selected files.` : "Files added to this draft. Choose Save about you to keep them.");
      } else if (owner.current === current && materialPicker.current === picker && result.kind === "failed") { setFailed(true); setStatus(result.message); }
    } catch {
      if (owner.current === current && materialPicker.current === picker) { setFailed(true); setStatus("Could not attach personal files. Your draft and saved profile are unchanged."); }
    } finally {
      if (scope.picker?.requestId === requestId) scope.picker = undefined;
      if (owner.current === current) { busy.current = false; setImporting(undefined); }
    }
  };
  const removeMaterial = (id: string): void => {
    const scope = materialOwner.current;
    if (!scope || scope.api !== api || loading || busy.current) return;
    onInteract?.(); materialDraft.current = materialDraft.current.filter(item => item.id !== id); setMaterials(materialDraft.current);
    setStatus(""); setFailed(false); setConfirmClear(false);
    if (scope) void discardMaterials(scope, [id], () => {
      if (materialOwner.current === scope && !scope.closed) { setFailed(true); setStatus("Could not discard an unsaved file copy. Your saved profile is unchanged."); }
    });
  };
  const skip = (): void => {
    const scope = materialOwner.current;
    if (scope && scope.api === api) {
      materialPicker.current += 1;
      cancelMaterialPicker(scope); void discardMaterials(scope, [...scope.staged]);
      materialDraft.current = snapshot?.attachments ?? []; setMaterials(materialDraft.current);
    }
    onSkip?.();
  };
  const importNotes = async (kind: "vault" | "exports"): Promise<void> => {
    if (!api || !(kind === "vault" ? api.importObsidianVault : api.importAiExports) || !snapshot || loading || busy.current) return;
    onInteract?.(); busy.current = true; setImporting(kind); setStatus(""); setFailed(false); setConfirmClear(false);
    const current = owner.current;
    try {
      const result = kind === "vault" ? await api.importObsidianVault!() : await api.importAiExports!();
      if (owner.current !== current || result.kind === "cancelled") return;
      if (result.kind === "failed") { setFailed(true); setStatus(result.message); return; }
      let previous = draftRef.current;
      if (api.checkResources) {
        while (owner.current === current) {
          const textUnits = PROFILE_KEYS.reduce((total, key) => total + previous[key].length, result.text.length + 2);
          const resources = await api.checkResources({ textUnits });
          if (owner.current !== current) return;
          if (!resources.allowed) { setFailed(true); setStatus(resources.message); return; }
          if (previous === draftRef.current) break;
          previous = draftRef.current;
        }
      }
      const notes = previous.notes ? `${previous.notes}\n\n${result.text}` : result.text;
      draftRef.current = { ...previous, notes }; setDraft(draftRef.current);
      if ("vaultName" in result) {
        const excluded = result.skippedFileCount || result.excludedDirectoryCount
          ? ` ${result.skippedFileCount} ${result.skippedFileCount === 1 ? "file" : "files"} and ${result.excludedDirectoryCount} hidden/settings ${result.excludedDirectoryCount === 1 ? "folder" : "folders"} excluded.` : "";
        setStatus(`Imported ${result.noteCount} text ${result.noteCount === 1 ? "note" : "notes"} from ${result.vaultName}.${excluded} Review the draft, then choose Save about you.`);
      } else {
        const excluded = result.skippedFileCount ? ` ${result.skippedFileCount} unsupported or duplicate ${result.skippedFileCount === 1 ? "file" : "files"} excluded.` : "";
        setStatus(`Imported ${result.sourceNames.length} ${result.sourceNames.length === 1 ? "export" : "exports"} · ${result.conversationCount} conversations · ${result.messageCount} messages.${excluded} Review the draft, then choose Save about you.`);
      }
    } catch {
      if (owner.current === current) { setFailed(true); setStatus(`Could not import ${kind === "vault" ? "the vault" : "the AI exports"}. Your existing draft and saved profile are unchanged.`); }
    } finally {
      if (owner.current === current) { busy.current = false; setImporting(undefined); }
    }
  };
  const reload = (): void => { onInteract?.(); setLoadAttempt(value => value + 1); };

  return <div className="onboarding-profile">
    <div className="onboarding-profile__notice">
      <strong>{preview ? "Preview profile · simulated local state" : "Optional private profile · real settings"}</strong>
      <p>{preview ? "This preview uses an in-memory demo adapter. No personal details are written to the app, browser storage or a brain."
        : `Saved on this device in ${PRODUCT_SHORT_NAME}’s private app data, not browser storage. Only the fields you choose to save are kept.`}</p>
    </div>
    <form onSubmit={event => void save(event)} onFocusCapture={() => onInteract?.()} aria-describedby={`${id}-privacy`}>
      <fieldset disabled={loading || saving || !api || !snapshot} className="onboarding-profile__fields"><legend>About you · all fields optional</legend>
        {PROFILE_KEYS.filter(key => key !== "notes").map(key => <label key={key} htmlFor={`${id}-${key}`}><span>{PROFILE_LABELS[key]}</span>
          <input id={`${id}-${key}`} name={`omni-profile-${key}`} type={key === "birthday" ? "date" : "text"} autoComplete="off"
            value={draft[key]} maxLength={key === "birthday" ? undefined : USER_PROFILE_TEXT_LIMIT}
            min={key === "birthday" ? "0001-01-01" : undefined} max={key === "birthday" ? localProfileDate() : undefined}
            aria-invalid={key === "birthday" && !birthdayValid ? true : undefined}
            aria-describedby={key === "birthday" && !birthdayValid ? `${id}-birthday-error` : key === "gender" ? `${id}-gender-note` : undefined}
            onChange={event => change(key, event.target.value)} />
          {key === "gender" ? <small id={`${id}-gender-note`}>Use your own words, or leave it blank.</small> : null}
        </label>)}
        <label className="onboarding-profile__notes" htmlFor={`${id}-notes`}><span>{PROFILE_LABELS.notes}</span>
          <textarea id={`${id}-notes`} name="omni-profile-notes" rows={6} autoComplete="off" spellCheck={false}
            value={draft.notes} placeholder="Personal notes, preferences, or a memory export from another AI…"
            aria-describedby={`${id}-notes-note`}
            onChange={event => change("notes", event.target.value)} />
          <small id={`${id}-notes-note`}>Write or paste anything you want it to know. Formatting and line breaks are kept.</small>
        </label>
        <PersonalizationMaterials attachments={materials} savedIds={materialOwner.current?.saved ?? NO_SAVED_MATERIALS}
          disabled={loading || saving || !snapshot || Boolean(importing)} attaching={importing === "files" || importing === "folders" ? importing : undefined}
          canAttach={Boolean(api?.attachPersonalMaterial)} onAttach={selection => void attachMaterials(selection)} onRemove={removeMaterial} />
        {api?.importObsidianVault ? <div className="onboarding-profile__notes">
          <button type="button" className="button button--ghost" disabled={loading || saving || Boolean(importing)}
            title="Add the vault’s text notes to this draft. Attachments and settings are excluded; original files are unchanged."
            onClick={() => void importNotes("vault")}>{importing === "vault" ? "Reading vault notes…" : "Import Obsidian vault…"}</button>
        </div> : null}
        {api?.importAiExports ? <div className="onboarding-profile__notes">
          <button type="button" className="button button--ghost" disabled={loading || saving || Boolean(importing)}
            title="Add one or more ZIP, JSON, Markdown or text exports, including ChatGPT conversations, to this draft. Original files are unchanged."
            onClick={() => void importNotes("exports")}>{importing === "exports" ? "Reading AI exports…" : "Exports from other AI interfaces…"}</button>
        </div> : null}
      </fieldset>
      {!birthdayValid ? <p className="onboarding-profile__message" role="alert" id={`${id}-birthday-error`}>Use a real birthday that is not in the future, or leave it blank.</p> : null}
      {!textValid ? <p className="onboarding-profile__message" role="alert">Keep names, handles and gender within {USER_PROFILE_TEXT_LIMIT} characters and on one line.</p> : null}
      <p id={`${id}-privacy`} className="onboarding-profile__privacy">A brain can request saved details with getuserinfo under its normal tool permissions. Information it reads can become learned memory and appear in ordinary brain exports. Saving here does not grant that permission.</p>
      <div className="onboarding-profile__actions">
        <button type="submit" className="button button--primary" disabled={!api || !snapshot || loading || saving || Boolean(importing) || !dirty || !birthdayValid || !textValid}>{saving ? "Saving…" : "Save about you"}</button>
        {onSkip ? <button type="button" className="button button--ghost" onClick={skip}>Skip this step</button> : null}
        {snapshot && (Object.keys(snapshot.fields).length > 0 || (snapshot.attachments?.length ?? 0) > 0) ? <button type="button" className="button button--ghost" disabled={loading || saving || Boolean(importing)}
          onClick={() => { onInteract?.(); setConfirmClear(value => !value); }}>Clear saved details</button> : null}
      </div>
    </form>
    <LinkedVaultControls api={api} disabled={saving || Boolean(importing)} onInteract={onInteract} />
    {confirmClear ? <div className="onboarding-profile__confirmation" role="group" aria-label="Confirm clearing saved profile">
      <p>{snapshot?.attachments?.length ? "Clear all saved profile fields and personal file references?" : "Clear all saved profile fields?"} This does not erase anything a brain already learned.</p>
      <div className="onboarding-profile__actions"><button type="button" className="button button--danger" disabled={saving} onClick={() => void clear()}>Yes, clear saved profile</button>
        <button type="button" className="button" disabled={saving} onClick={() => setConfirmClear(false)}>Keep details</button></div>
    </div> : null}
    {!api ? <p className="onboarding-profile__message" role="status">{showTutorialHints
      ? "Profile saving is unavailable in this preview or older app connection. Skip now and use Guide in the current desktop app later."
      : "Profile saving is unavailable in this connection."}</p> : null}
    {loading ? <p className="onboarding-profile__message" role="status">Reading saved profile…</p> : null}
    {status ? <p className="onboarding-profile__message" role={failed ? "alert" : "status"}>{status}</p> : null}
    {failed ? <button type="button" className="button" disabled={saving || loading || Boolean(importing)} onClick={reload}>{snapshot ? "Reload saved profile (discard edits)" : "Retry reading profile"}</button> : null}
    {showTutorialHints ? <p className="onboarding-demo-status">Typing does not save. Next, Skip and Fast play leave saved details unchanged. Return through Guide to edit or remove them.</p> : null}
  </div>;
}
