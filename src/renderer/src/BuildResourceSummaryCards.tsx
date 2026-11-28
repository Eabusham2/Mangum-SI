import React from "react";
import type { WorkingMemoryResourcePlan } from "../../shared/types";
import type { DeviceResourceTopology } from "../../shared/deviceResources";
import { builderResourceSummary, type ResourceSummaryRow } from "./builderResourceSummary";
import { formatStorageGb } from "./storageBudgetInput";

function ResourceRows({ rows, format }: { rows: ResourceSummaryRow[]; format: (bytes: number) => string }) {
  return <dl className="builder-resource-rows">{rows.map(row => <div className="builder-resource-row" key={row.id}>
    <dt>{row.label}</dt>
    <dd>{row.bytes === null ? "Not reported" : format(row.bytes)}</dd>
    {row.note ? <dd className="builder-resource-row__note">{row.note}</dd> : null}
  </div>)}</dl>;
}

/** Two read-only cards of reviewed estimates, never allocation authority. */
export function BuilderResourceSummary({ plan, topology, sourceCount, localBytes, webCount,
  webReserveBytes, previousMessage, pending, placeholder, formatBytes }: {
  plan: WorkingMemoryResourcePlan | null; topology?: DeviceResourceTopology;
  sourceCount: number; localBytes: number; webCount: number; webReserveBytes: number;
  previousMessage?: string; pending: boolean; placeholder: string; formatBytes: (bytes: number) => string;
}) {
  const rows = builderResourceSummary(plan, topology);
  const dense = rows.memory.length + rows.storage.length > 4;
  const personalBytes = plan?.personalization?.enabled ? plan.personalization.sourceBytes : 0;
  const selectedSourceCount = sourceCount + (personalBytes > 0 ? 1 : 0);
  const mini = plan?.nativeArchitecture?.formatVersion === 8 ? plan.nativeArchitecture.sizing : undefined;
  return <div className="memory-storage-inputs" aria-label="Memory and storage calculation"
    aria-busy={pending || undefined} data-estimates={previousMessage ? "previous" : "current"}>
    <div className="builder-experiences-card">
      <small>Selected experiences</small>
      <strong>{selectedSourceCount ? `${selectedSourceCount} source${selectedSourceCount === 1 ? "" : "s"}` : "Conversation first"}</strong>
      <span>{localBytes + personalBytes > 0 ? `${formatBytes(localBytes + personalBytes)} local data` : "No local source bytes"}
        {webCount > 0 ? ` · ${formatBytes(webCount * webReserveBytes)} initial web reserve` : ""}</span>
      {plan?.personalization?.enabled ? <span>Personal facts included · {formatBytes(plan.personalization.sourceBytes)}</span> : null}
      {previousMessage ? <span role="status">{previousMessage}</span> : null}
    </div>
    <div className={`builder-rcc-card${dense ? " is-dense" : ""}`}>
      <small>RCC allocation</small>
      {plan ? <>
        <div className="builder-rcc-groups">
          <section aria-label="RAM and accelerators"><h3>Memory</h3><ResourceRows rows={rows.memory} format={formatBytes} /></section>
          <section aria-label="HDD and SSD storage"><h3>Storage</h3><ResourceRows rows={rows.storage} format={formatStorageGb} /></section>
        </div>
        <span className="builder-rcc-remaining">{formatStorageGb(plan.diskSpace.projectedRemainingBytes)} storage left after plan
          {plan.diskSpace.mandatoryReserveBytes > 0 ? ` · ${formatStorageGb(plan.diskSpace.projectedAboveReserveBytes)} above the selected reserve` : ""}</span>
        {plan.buildHeadroom ? <span>Build headroom · at least 10% above the estimate{plan.buildHeadroom.allowed ? "" : " · increase allocation"}</span> : null}
        {mini ? <>
          <span>0.30 BPW reference budget · {formatBytes(mini.referenceBudgetBytes)}</span>
          <span>Encoded weight payload · {formatBytes(mini.artifactPayloadBytes)} ({(8 * mini.artifactPayloadBytes / mini.logicalWeightCount).toFixed(2)} BPW)</span>
          <span>FP32 training masters · {formatBytes(mini.trainingMasterBytes)} additional</span>
          <span>{mini.artifactPayloadBytes > mini.referenceBudgetBytes ? "The encoded payload exceeds the reference budget. " : ""}
            Weight estimates exclude checkpoint overhead, activations and training scratch.</span>
        </> : null}
      </> : <strong>{placeholder}</strong>}
    </div>
  </div>;
}
