import { useEffect, useId, useRef, useState } from "react";
import type { BuildResourceSelection } from "../../shared/types";
import { STARTER_MATERIAL_CATALOG, starterMaterialFamily, type StarterMaterial, type StarterMaterialProgress,
  type StarterMaterialSize, type StarterMaterialsApi } from "../../shared/starterMaterials";
import { Icon, type IconName } from "./icons";
import { conciseUiMessage } from "./uiPresentation";
import { EMPTY_STARTER_MATERIAL_QUEUE, StarterMaterialAttachmentQueue,
  type StarterMaterialQueueState, type StarterMaterialTier } from "./starterMaterialQueue";
import "./initialLearningMaterials.css";

export interface InitialLearningMaterialsProps {
  phase?: "initial" | "learn";
  resources: BuildResourceSelection[];
  onAddResources(resources: BuildResourceSelection[]): void;
  /** The owning surface detaches these existing selections; original user files stay untouched. */
  onRemoveResources(selectionIds: string[]): void;
  ramGb?: number;
  disabled?: boolean;
  demo?: boolean;
  onBusyChange?(busy: boolean): void;
  api?: StarterMaterialsApi;
  discardResource?(selectionId: string): Promise<boolean>;
  openSource?(url: string): Promise<void>;
}

const SIZE_CHOICES: Array<{ id: StarterMaterialTier; label: string }> = [
  { id: "small", label: "Small" }, { id: "medium", label: "Medium" }, { id: "large", label: "Large" }
];
const MATERIAL_ICON: Record<StarterMaterial["modalities"][number], IconName> = {
  text: "file", image: "image", audio: "volume", video: "video", app: "code"
};
const MATERIAL_LABEL: Record<StarterMaterial["modalities"][number], string> = {
  text: "Text", image: "Images", audio: "Audio", video: "Video", app: "Omni & add-ons"
};

export function starterMaterialSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "Size unavailable";
  if (bytes === 0) return "No download";
  if (bytes < 1024) return `${Math.ceil(bytes)} B`;
  const unit = bytes >= 1024 ** 3 ? 3 : bytes >= 1024 ** 2 ? 2 : 1;
  return `${(bytes / 1024 ** unit).toLocaleString(undefined, { maximumFractionDigits: 1 })} ${["B", "KiB", "MiB", "GiB"][unit]}`;
}

export function starterMaterialSizeDetail(size: StarterMaterialSize, bundled = false): string {
  const source = bundled ? "Included on this device" : `${starterMaterialSize(size.downloadBytes)} download`;
  const expanded = size.expandedBytes;
  return `${source}${typeof expanded === "number" && Number.isFinite(expanded) && expanded > 0
    ? ` · ${starterMaterialSize(expanded)} unpacked` : ""}`;
}

export function starterMaterialPreparationLabel(progress?: StarterMaterialProgress): string {
  switch (progress?.phase) {
    case "downloading": return "Downloading…";
    case "unpacking": return "Unpacking…";
    case "verifying": return "Checking sources…";
    case "ready": return "Adding materials…";
    default: return "Preparing materials…";
  }
}

export function readyStarterSelections(resources: readonly BuildResourceSelection[], materialId: string): BuildResourceSelection[] {
  return resources.filter(resource => resource.starterMaterial?.id === materialId);
}

export function toggleStarterMaterialChoice(selected: ReadonlySet<string>, materialId: string, checked: boolean): Set<string> {
  const next = new Set(selected);
  if (checked) {
    const family = starterMaterialFamily(materialId);
    for (const existing of next) if (starterMaterialFamily(existing) === family) next.delete(existing);
    next.add(materialId);
  } else next.delete(materialId);
  return next;
}

/** Selects source material only. Preparation never starts a model or its initial training. */
export function InitialLearningMaterials(props: InitialLearningMaterialsProps) {
  const { resources, ramGb, disabled = false, demo = false } = props;
  const initial = props.phase !== "learn";
  const api = demo ? undefined : props.api ?? (typeof window !== "undefined" ? window.omni?.starterMaterials : undefined);
  const id = useId(), latest = useRef(props), queue = useRef<StarterMaterialAttachmentQueue | undefined>(undefined);
  latest.current = props;
  const [catalog, setCatalog] = useState<readonly StarterMaterial[]>(STARTER_MATERIAL_CATALOG);
  const [catalogError, setCatalogError] = useState("");
  const [catalogRevision, setCatalogRevision] = useState(0);
  const [tier, setTier] = useState<StarterMaterialTier>("small");
  const [selected, setSelected] = useState<Set<string>>(() => new Set());
  const [state, setState] = useState<StarterMaterialQueueState>({ ...EMPTY_STARTER_MATERIAL_QUEUE, errors: {} });
  const [previewNotice, setPreviewNotice] = useState("");
  const busy = state.busy, locked = disabled || busy;

  useEffect(() => {
    if (!api) return;
    let current = true;
    setCatalogError("");
    void api.catalog().then(value => { if (current) { setCatalog(value); setCatalogError(""); } })
      .catch(error => { if (current) setCatalogError(conciseUiMessage(error, "Additional starter materials are temporarily unavailable.")); });
    return () => { current = false; };
  }, [api, catalogRevision]);

  useEffect(() => {
    if (!api) return;
    const owner = new StarterMaterialAttachmentQueue({
      api,
      discardResource: selectionId => {
        const discard = latest.current.discardResource ?? window.omni?.data.discardBuildResource;
        if (!discard) return Promise.reject(new Error("Source cleanup is unavailable. Review selected learning materials before continuing."));
        return discard(selectionId);
      },
      onReady: resource => latest.current.onAddResources([resource]),
      onState: next => { setState(next); latest.current.onBusyChange?.(next.busy); }
    });
    queue.current = owner;
    setState({ ...EMPTY_STARTER_MATERIAL_QUEUE, errors: {} });
    return () => {
      owner.dispose();
      if (queue.current === owner) queue.current = undefined;
      latest.current.onBusyChange?.(false);
    };
  }, [api]);

  const readyFamilies = new Set(resources.flatMap(resource => resource.starterMaterial ? [starterMaterialFamily(resource.starterMaterial.id)] : []));
  const pendingChoices = catalog.filter(material => !material.included && selected.has(material.id) &&
    !readyFamilies.has(starterMaterialFamily(material.id)) && material.tiers.some(size => size.id === tier));
  const pendingSizes = pendingChoices.map(material => material.tiers.find(size => size.id === tier)!);
  const downloadBytes = pendingSizes.reduce((total, size) => total + size.downloadBytes, 0);
  const expandedSizes = pendingSizes.filter(size => typeof size.expandedBytes === "number" && Number.isFinite(size.expandedBytes) && size.expandedBytes > 0);
  const expandedBytes = expandedSizes.reduce((total, size) => total + size.expandedBytes!, 0);
  const readyCount = readyFamilies.size;
  const activeMaterial = catalog.find(material => material.id === state.materialId);
  const progress = state.progress;
  const progressTotal = progress && progress.totalBytes > 0 ? progress.totalBytes : undefined;
  const progressPercent = progressTotal && progress ? Math.min(100, Math.max(0, progress.receivedBytes / progressTotal * 100)) : undefined;
  const canPrepare = !locked && pendingChoices.length > 0 && (demo || Boolean(api));

  const start = (): void => {
    if (!canPrepare) return;
    if (demo) {
      setPreviewNotice(`Demo: ${pendingChoices.length} material${pendingChoices.length === 1 ? "" : "s"} selected. In real setup, this downloads and prepares the chosen sources; nothing downloads, unpacks or trains in this tutorial.`);
      return;
    }
    setPreviewNotice("");
    void queue.current?.start(pendingChoices.map(material => ({ materialId: material.id, tier })));
  };
  const openSource = async (url: string): Promise<void> => {
    if (demo) { setPreviewNotice("Demo: source links show the publisher and license. No website opens during this tutorial."); return; }
    const open = props.openSource ?? window.omni?.window.openExternal;
    if (!open) { setPreviewNotice("Open the desktop app to visit the original source and its license."); return; }
    try { await open(url); }
    catch (error) { setPreviewNotice(conciseUiMessage(error, "The source website could not open.")); }
  };

  return <section className="initial-learning-materials" aria-labelledby={`${id}-title`} data-onboarding="starter-materials">
    <div className="initial-learning-materials__heading">
      <div><h3 id={`${id}-title`}>Starter learning materials</h3>
        <p>Pick one or more ready-made sources, or add your own. Remove any selection before you {initial ? "build" : "learn"}.</p></div>
      {demo ? <span className="initial-learning-materials__badge">Demo · no downloads</span> : readyCount ?
        <span className="initial-learning-materials__badge">{readyCount} ready</span> : null}
    </div>
    <fieldset className="initial-learning-materials__sizes" disabled={locked}>
      <legend>Material size</legend>
      <div>{SIZE_CHOICES.map(size => <label key={size.id} className={tier === size.id ? "is-selected" : undefined}>
        <input type="radio" name={`${id}-size`} value={size.id} checked={tier === size.id} onChange={() => {
          setTier(size.id);
          setSelected(value => new Set([...value].filter(materialId => catalog.some(material =>
            material.id === materialId && !material.included && material.tiers.some(option => option.id === size.id)))));
        }} />
        <span>{size.label}</span>
      </label>)}</div>
      <p>{ramGb !== undefined && ramGb > 0 && ramGb <= 8 ? "Start Small on this device. " : "Small is the quickest start. "}
        Larger selections need more disk space and training time—not a guaranteed smarter brain.</p>
    </fieldset>
    <div className="initial-learning-materials__grid">
      {catalog.map(material => {
        const ready = readyStarterSelections(resources, material.id);
        const counterpart = resources.find(resource => resource.starterMaterial && resource.starterMaterial.id !== material.id &&
          starterMaterialFamily(resource.starterMaterial.id) === starterMaterialFamily(material.id));
        const counterpartTitle = counterpart
          ? catalog.find(option => option.id === counterpart.starterMaterial?.id)?.title ?? counterpart.label
          : undefined;
        const selectedTier = ready[0]?.starterMaterial?.tier ?? tier;
        const size = material.tiers.find(option => option.id === selectedTier);
        const preparing = busy && state.materialId === material.id;
        const chosen = !counterpart && selected.has(material.id);
        return <article key={material.id} className={`initial-learning-materials__card${ready.length ? " is-ready" : chosen ? " is-chosen" : ""}`}>
          {material.included ? <div className="initial-learning-materials__choice">
            <span><strong>{material.title}</strong><span>{material.description}</span></span>
          </div> : <label className="initial-learning-materials__choice">
            <input type="checkbox" checked={ready.length > 0 || chosen} disabled={locked || ready.length > 0 || Boolean(counterpart) || !size}
              onChange={event => { const checked = event.currentTarget.checked;
                setSelected(value => toggleStarterMaterialChoice(value, material.id, checked)); }} />
            <span><strong>{material.title}</strong><span>{material.description}</span></span>
          </label>}
          <div className="initial-learning-materials__kinds" aria-label="Material types">
            {material.modalities.map(kind => <span key={kind}><Icon name={MATERIAL_ICON[kind]} size={13} />{MATERIAL_LABEL[kind]}</span>)}
          </div>
          <p className="initial-learning-materials__size-detail">{material.included ? <strong>Included with initial learning</strong> : size ? <>
            <strong>{size.label} · {starterMaterialSizeDetail(size, material.bundled)}</strong>
            <span>{size.detail}</span>
          </> : "This material is unavailable at the selected size."}</p>
          <details className="initial-learning-materials__source"><summary>Source &amp; license</summary>
            <p>{material.license}</p>
            <button type="button" className="button button--ghost" onClick={() => void openSource(material.sourceUrl)}>
              View original source<Icon name="arrow" size={13} />
            </button>
            {size && !material.bundled ? <small>Download cap: {starterMaterialSize(size.maxDownloadBytes)}. Publisher availability can change.</small> : null}
            {material.storageNote ? <small>{material.storageNote}</small> : null}
          </details>
          {ready.length ? <div className="initial-learning-materials__ready"><span><Icon name="check" size={14} />
            Ready · {ready.map(resource => resource.starterMaterial?.tier).filter(Boolean).join(", ")}</span>
            <button type="button" className="button button--ghost" disabled={locked}
              aria-label={`Remove ${material.title} from ${initial ? "initial learning" : "learning"}`} onClick={() => {
                setSelected(value => { const next = new Set(value); next.delete(material.id); return next; });
                props.onRemoveResources(ready.map(resource => resource.id));
              }}>Remove</button></div>
              : counterpart ? <span className="initial-learning-materials__status">Already added as {counterpartTitle}. Remove that selection from {initial ? "Initial learning" : "selected materials"} to choose this version.</span>
              : preparing ? <span className="initial-learning-materials__status">{state.cancelling ? "Cancelling…" : starterMaterialPreparationLabel(progress)}</span>
              : chosen ? <span className="initial-learning-materials__status">Selected · not added yet</span> : null}
          {state.errors[material.id] ? <p className="initial-learning-materials__error" role="alert">{state.errors[material.id]}</p> : null}
        </article>;
      })}
    </div>
    <div className="initial-learning-materials__footer">
      <p>These are source materials, not pretrained models. The same brain learns them after you choose {initial ? "Build" : "Learn"}.</p>
      {busy ? <div className="initial-learning-materials__progress">
        <div role="status" aria-live="polite"><strong>{state.cancelling ? "Cancelling preparation…" : activeMaterial?.title ?? "Preparing materials…"}</strong>
          <span>{state.cancelling ? "Waiting for preparation to stop…" : starterMaterialPreparationLabel(progress)}{progress ? ` ${progress.receivedBytes > 0 ? starterMaterialSize(progress.receivedBytes) : "0 B"}${progressTotal ? ` / ${starterMaterialSize(progressTotal)}` : ""}` : ""}</span>
          <span>{state.completed} of {state.total} materials added</span>
        </div>
        <progress aria-label="Current material preparation" max={100} value={progressPercent} />
        <button type="button" className="button button--secondary" disabled={state.cancelling} onClick={() => void queue.current?.cancel()}>Cancel preparation</button>
      </div> : <div className="initial-learning-materials__actions">
        <button type="button" className="button button--secondary" disabled={!canPrepare} onClick={start}>
          <Icon name="download" size={15} />{demo ? "Preview selection" : downloadBytes > 0 ? "Download & add selected" : "Add selected materials"}
        </button>
        {pendingChoices.length ? <span>{pendingChoices.length} selected · {starterMaterialSize(downloadBytes)}{downloadBytes > 0 ? " download" : ""}
          {expandedBytes > 0 ? ` · ${starterMaterialSize(expandedBytes)} unpacked${expandedSizes.length < pendingSizes.length ? " (known sizes)" : ""}` : ""}</span> : null}
      </div>}
      {!api && !demo ? <p role="status">Open the desktop app to prepare materials. Your own sources are still available.</p> : null}
      {catalogError ? <div className="initial-learning-materials__actions">
        <p role="alert" className="initial-learning-materials__error">{catalogError} The listed materials are still available to select.</p>
        <button type="button" className="button button--ghost" disabled={locked} onClick={() => setCatalogRevision(value => value + 1)}>Retry material list</button>
      </div> : null}
      {state.errors.cancellation || state.errors.cleanup ? <p role="alert" className="initial-learning-materials__error">{state.errors.cancellation ?? state.errors.cleanup}</p> : null}
      {previewNotice || state.notice ? <p role="status" className="initial-learning-materials__notice">{previewNotice || state.notice}</p> : null}
    </div>
  </section>;
}
