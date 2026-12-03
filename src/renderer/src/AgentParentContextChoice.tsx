import type { AgentContextPolicy } from "../../shared/externalAgents";

export type AgentSharingChoice = AgentContextPolicy | "none";
export function AgentParentContextChoice({ value, onChange, disabled }: {
  value: AgentSharingChoice; onChange(value: AgentSharingChoice): void; disabled?: boolean;
}) {
  return <label>Parent context for this agent<select value={value} disabled={disabled}
    onChange={event => onChange(event.target.value as AgentSharingChoice)}>
    <option value="none">Do not share</option><option value="rolling">Rolling · keep newest</option>
    <option value="truncate-middle">Truncate middle · keep beginning and end</option>
  </select></label>;
}
