import { useEffect, useRef, useState } from "react";
import { createPresetConfig, type BrainConfig, type BuildResourceSelection, type WorkingMemoryResourcePlan } from "../../shared/types";
import { DEFAULT_MINI_BPW } from "../../shared/miniBpw";
import { Icon } from "./icons";
import { MagnumGuidanceChoice } from "./MagnumGuidanceChoice";
import { MAGNUM_GUIDANCE_TEXT, stageMagnumGuidance } from "./magnumGuidance";
import { magnumSetupConfig, magnumSetupRequest } from "./magnumSetup";
import diamond from "./assets/magnum/diamond-liquid-glass.svg";

export interface MagnumBuildExtras {
  architectureChoice: "basic";
  miniBpw: typeof DEFAULT_MINI_BPW;
  hardware: "auto";
  initialTraining: boolean;
  personalized: boolean;
  initialResources: BuildResourceSelection[];
  modalities: Record<"vision" | "image" | "audio" | "video", boolean>;
  tools: Record<string, "off" | "ask" | "auto" | "full">;
}

export function MagnumBuildWizard({ onCancel, onCreate, permissions }: {
  onCancel(): void;
  onCreate(config: BrainConfig, extras: MagnumBuildExtras): Promise<void>;
  permissions: MagnumBuildExtras["tools"];
}) {
  const [name, setName] = useState("Magnum");
  const [guidance, setGuidance] = useState(true);
  const [plan, setPlan] = useState<WorkingMemoryResourcePlan | null>(null);
  const [checking, setChecking] = useState(Boolean(window.omni));
  const [attempt, setAttempt] = useState(0);
  const [error, setError] = useState("");
  const [building, setBuilding] = useState(false);
  const staged = useRef<BuildResourceSelection | null>(null);
  const inFlight = useRef(false);
  const api = window.omni;
  const sourceBytes = guidance ? new TextEncoder().encode(MAGNUM_GUIDANCE_TEXT).byteLength : 0;
  useEffect(() => {
    if (!api) return;
    let active = true;
    setPlan(null); setChecking(true); setError("");
    void api.catalog.hardwareProfile().then(profile => api.catalog.resourcePlan(magnumSetupRequest(profile, sourceBytes)))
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
      const config = plan ? magnumSetupConfig(name, plan)
        : { ...createPresetConfig("whole-brain", name.trim()), architectureChoice: "basic" as const, personalized: false };
      let resources: BuildResourceSelection[] = [];
      if (guidance && api) {
        staged.current ??= await stageMagnumGuidance(api.data);
        resources = [staged.current];
      }
      await onCreate(config, { architectureChoice: "basic", miniBpw: DEFAULT_MINI_BPW, hardware: "auto",
        initialTraining: resources.length > 0, personalized: false, initialResources: resources,
        modalities: { vision: true, image: true, audio: true, video: true }, tools: permissions });
    } catch (failure) { setError(failure instanceof Error ? failure.message : "Your AI could not be created. Your settings are kept; try again."); }
    finally { inFlight.current = false; setBuilding(false); }
  };
  return <main className="magnum-setup">
    <section className="magnum-setup__card" aria-labelledby="magnum-setup-title">
      <button className="button button--ghost magnum-setup__back" onClick={onCancel} disabled={building}><Icon name="arrow" size={15} /> Back</button>
      <img className="magnum-setup__diamond" src={diamond} alt="" />
      <p className="magnum-kicker">A little beginning. Room to grow.</p>
      <h1 id="magnum-setup-title">Meet your AI.</h1>
      <p className="magnum-setup__intro">One ongoing conversation. An AI that learns from what you share and grows with you.</p>
      <label className="magnum-name">What would you like to call it?
        <input autoFocus value={name} maxLength={40} disabled={building} onChange={event => setName(event.target.value)} placeholder="Give your AI a name" />
      </label>
      <div className="magnum-device" role="status" aria-live="polite">
        <Icon name={checking ? "pulse" : blocked ? "warning" : "check"} size={19} />
        <div><strong>{!api ? "Interface preview" : checking ? "Finding a comfortable fit for your device…" : plan?.allowed ? "Your device is ready" : "A little more room is needed"}</strong>
          <span>{!api ? "No model will run in this preview." : checking ? "Checking memory, storage and available processors." : plan?.allowed
            ? "Memory, storage and processing are configured automatically." : plan?.blockers.join(" ") || "Use Check again after freeing memory or storage."}</span></div>
        {api && !checking ? <button type="button" disabled={building} onClick={() => setAttempt(value => value + 1)}>Check again</button> : null}
      </div>
      <MagnumGuidanceChoice value={guidance} disabled={building} onChange={setGuidance} />
      <details className="magnum-help-note"><summary>What happens next?</summary><p>Magnum starts with the small built-in learning pack, without downloading extra datasets or another AI’s weights. Setup teaches this same AI how to use its features. Afterward, you can talk, share files, and teach it about you.</p><p>Learning takes time. Actions that access your device still ask for permission; learned guidance does not replace those controls.</p></details>
      {error ? <p className="magnum-error" role="alert">{error}</p> : null}
      <button className="button button--primary magnum-create" disabled={!name.trim() || blocked || building} onClick={() => void create()}>
        <Icon name={building ? "pulse" : "plus"} size={18} />{building ? "Getting started…" : "Add AI"}
      </button>
      <p className="magnum-setup__footnote">Private by default. Your model stays on your device unless you choose a server or export it.</p>
    </section>
  </main>;
}
