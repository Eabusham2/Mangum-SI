import type { TriggerSource } from "../../shared/triggers";

export function triggerSourceLabel(source: TriggerSource): string {
  if (source.kind === "event") return `Topic: ${source.topic}`;
  if (source.kind === "tool") return `${source.toolId} · ${source.action}`;
  return `App ${source.event ?? "opened"}: ${[source.match.name, source.match.path].filter(Boolean).join(" · ")}`;
}
