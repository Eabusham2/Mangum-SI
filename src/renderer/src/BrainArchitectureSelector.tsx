import React from "react";
import type { ArchitectureChoice } from "../../shared/types";
import { architectureChoiceLabel } from "../../shared/brainArchitecture";
import "./brainArchitectureSelector.css";

const CHOICES: readonly ArchitectureChoice[] = ["basic", "standard", "ultra"];
const DESCRIPTION: Record<ArchitectureChoice, string> = {
  basic: "Compact plain ternary weights with shared scales, without extra per-connection strength or plasticity state.",
  standard: "The original foundation, with 16 connection-strength levels, plasticity and regional feedback.",
  ultra: "26 connection-strength levels with richer recurrent cortical processing and adaptive dynamics."
};

export function BrainArchitectureSelector({ value, disabled, onChange }: {
  value: ArchitectureChoice; disabled?: boolean; onChange: (value: ArchitectureChoice) => void;
}) {
  const descriptionId = React.useId();
  return <section className="brain-architecture-selector" aria-label="Brain architecture">
    <div className="working-memory-planner__choices" role="group" aria-label="Choose architecture">
      {CHOICES.map(choice => <button key={choice} type="button"
        className={value === choice ? "is-active" : undefined}
        aria-label={architectureChoiceLabel(choice)} aria-describedby={`${descriptionId}-${choice}`}
        aria-pressed={value === choice} disabled={disabled} onClick={() => onChange(choice)}>
        <strong>{architectureChoiceLabel(choice)}</strong>
        <small id={`${descriptionId}-${choice}`}>{DESCRIPTION[choice]}</small>
      </button>)}
    </div>
    <p>Auto configures resources within this choice. These are design choices, not intelligence ratings.</p>
  </section>;
}
