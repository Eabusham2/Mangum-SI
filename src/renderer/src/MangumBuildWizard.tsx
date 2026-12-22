import { useEffect, useRef, useState } from "react";
import { createPresetConfig, type BrainConfig, type BuildResourceSelection, type WorkingMemoryResourcePlan } from "../../shared/types";
import { DEFAULT_MINI_BPW } from "../../shared/miniBpw";
import { Icon } from "./icons";
import { MangumGuidanceChoice } from "./MangumGuidanceChoice";
import { RemoteHostingControls } from "./RemoteHostingControls";
import { SftPicker } from "./SftPicker";
import { clearSftBuildSelection } from "./sftDraft";
import { MANGUM_GUIDANCE_TEXT, stageMangumGuidance } from "./mangumGuidance";
import { mangumSetupConfig, mangumSetupRequest } from "./mangumSetup";
import diamond from "./assets/mangum/diamond-liquid-glass.svg";

export interface MangumBuildExtras {
  architectureChoice: "basic";
  miniBpw: typeof DEFAULT_MINI_BPW;
  hardware: "auto";
  initialTraining: boolean;
  personalized: boolean;
  initialResources: BuildResourceSelection[];
  modalities: Record<"vision" | "image" | "audio" | "video", boolean>;
  tools: Record<string, "off" | "ask" | "auto" | "full">;
}

export function MangumBuildWizard({ onCancel, onCreate, permissions }: {
  onCancel(): void;
  onCreate(config: BrainConfig, extras: MangumBuildExtras): Promise<void>;
  permissions: MangumBuildExtras["tools"];
}) {
  const [name, setName] = useState("Mangum");
  const [guidance, setGuidance] = useState(true);
  const [sftSets, setSftSets] = useState<BuildResourceSelection[]>([]);
  const [plan, setPlan] = useState<WorkingMemoryResourcePlan | null>(null);
  const [checking, setChecking] = useState(Boolean(window.omni));
  const [attempt, setAttempt] = useState(0);
  const [error, setError] = useState("");
  const [building, setBuilding] = useState(false);
  const staged = useRef<BuildResourceSelection | null>(null);
  const inFlight = useRef(false);
  const api = window.omni;
  const sourceBytes = (guidance ? new TextEncoder().encode(MANGUM_GUIDANCE_TEXT).byteLength : 0)
    + sftSets.reduce((bytes, set) => bytes + (set.bytes ?? 0), 0);
  useEffect(() => {
    if (!api) return;
    let active = true;
    setPlan(null); setChecking(true); setError("");
    void api.catalog.hardwareProfile().then(profile => api.catalog.resourcePlan(mangumSetupRequest(profile, sourceBytes)))
      .then(value => { if (active) setPlan(value); })
      .catch(failure => { if (active) setError(failure instanceof Error ? failure.message : "Your device could not be checked. Try again."); })
      .finally(() => { if (active) setChecking(false); });
    return () => { active = false; };
  }, [api, sourceBytes, attempt]);
  const blocked = Boolean(api) && (checking || !plan?.allowed || plan.nativeArchitecture?.formatVersion !== 6);
  const create = async (): Promise<void> => {
    if (blocked || building || inFlight.current || !name.trim()) return;
    inFlight.current = true; setBuilding(true); setError("");
    try {
      const config = plan ? mangumSetupConfig(name, plan)
        : { ...createPresetConfig("whole-brain", name.trim()), architectureChoice: "basic" as const, personalized: false };
      let resources: BuildResourceSelection[] = [];
      if (guidance && api) {
        staged.current ??= await stageMangumGuidance(api.data);
        resources = [staged.current];
      }
      resources.push(...sftSets);
      await onCreate(config, { architectureChoice: "basic", miniBpw: DEFAULT_MINI_BPW, hardware: "auto",
        initialTraining: resources.length > 0, personalized: false, initialResources: resources,
        modalities: { vision: true, image: true, audio: true, video: true }, tools: permissions });
      clearSftBuildSelection(sftSets, setSftSets);
    } catch (failure) { setError(failure instanceof Error ? failure.message : "Your SI could not be created. Your settings are kept; try again."); }
    finally { inFlight.current = false; setBuilding(false); }
  };
  return <main className="mangum-setup">
    <section className="mangum-setup__card" aria-labelledby="mangum-setup-title">
      <button className="button button--ghost mangum-setup__back" onClick={() => {
        clearSftBuildSelection(sftSets, setSftSets, api?.data.discardBuildResource);
        onCancel();
      }} disabled={building}><Icon name="arrow" size={15} /> Back</button>
      <img className="mangum-setup__diamond" src={diamond} alt="" />
      <p className="mangum-kicker">A little beginning. Room to grow.</p>
      <h1 id="mangum-setup-title">Meet your SI.</h1>
      <p className="mangum-setup__intro">One ongoing conversation. An SI that learns from what you share and grows with you.</p>
      <label className="mangum-name">What would you like to call it?
        <input autoFocus value={name} maxLength={40} disabled={building} onChange={event => setName(event.target.value)} placeholder="Give your SI a name" />
      </label>
      <div className="mangum-device" role="status" aria-live="polite">
        <Icon name={checking ? "pulse" : blocked ? "warning" : "check"} size={19} />
        <div><strong>{!api ? "Interface preview" : checking ? "Finding a comfortable fit for your device…" : plan?.allowed ? "Your device is ready" : "A little more room is needed"}</strong>
          <span>{!api ? "No model will run in this preview." : checking ? "Checking memory, storage and available processors." : plan?.allowed
            ? "Memory, storage and processing are configured automatically." : plan?.blockers.join(" ") || "Use Check again after freeing memory or storage."}</span></div>
        {api && !checking ? <button type="button" disabled={building} onClick={() => setAttempt(value => value + 1)}>Check again</button> : null}
      </div>
      {api?.remoteHosting ? <details className="mangum-help-note">
        <summary>Use a server or Modal GPU</summary>
        <RemoteHostingControls page="build" disabled={building} />
      </details> : null}
      <MangumGuidanceChoice value={guidance} disabled={building} onChange={setGuidance} />
      <SftPicker phase="build" data={api?.data} disabled={building} selections={sftSets} onConfirm={setSftSets} />
      <details className="mangum-help-note"><summary>What happens next?</summary><p>Mangum starts with its small built-in learning pack. Optional SFT sets teach it from example replies. You can also add these later under Teach.</p><p>Learning takes time. Actions that access your device still ask for permission; learned guidance does not replace those controls.</p></details>
      {error ? <p className="mangum-error" role="alert">{error}</p> : null}
      <button className="button button--primary mangum-create" disabled={!name.trim() || blocked || building} onClick={() => void create()}>
        <Icon name={building ? "pulse" : "plus"} size={18} />{building ? "Getting started…" : "Add SI"}
      </button>
      <p className="mangum-setup__footnote">Private by default. Your model stays on your device unless you choose a server or export it.</p>
    </section>
  </main>;
}
