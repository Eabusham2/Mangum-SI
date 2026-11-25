import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import type { OmniApi, ToolPermissionRecord } from "../../shared/types";
import { observeToolActivityDescriptions, type ToolActivityDescription } from "./toolActivityMetadata";

const ToolActivityContext = createContext<{
  brainId: string; descriptions: ReadonlyMap<string, ToolActivityDescription>;
} | undefined>(undefined);

export function ToolActivityDescriptions({ brainId, api, permissions, children }: {
  brainId: string; api?: OmniApi; permissions?: readonly ToolPermissionRecord[]; children: ReactNode;
}) {
  const [snapshot, setSnapshot] = useState<{
    brainId: string; api: OmniApi | undefined; labelsKey: string; descriptions: ReadonlyMap<string, ToolActivityDescription>;
  }>();
  const labelsKey = JSON.stringify((permissions ?? []).map(({ toolId, label }) => [toolId, label]));
  useEffect(() => observeToolActivityDescriptions(api, brainId, descriptions => {
    setSnapshot({ brainId, api, labelsKey, descriptions });
  }), [api, brainId, labelsKey]);
  const value = useMemo(() => {
    const descriptions = new Map<string, ToolActivityDescription>(
      (JSON.parse(labelsKey) as [string, string][]).map(([id, label]) => [id, { id, label }])
    );
    if (snapshot?.brainId === brainId && snapshot.api === api && snapshot.labelsKey === labelsKey)
      for (const [id, description] of snapshot.descriptions) descriptions.set(id, description);
    return { brainId, descriptions };
  }, [brainId, api, labelsKey, snapshot]);
  return <ToolActivityContext.Provider value={value}>{children}</ToolActivityContext.Provider>;
}

export function useToolActivityDescription(brainId: string, toolId: string | undefined): ToolActivityDescription | undefined {
  const current = useContext(ToolActivityContext);
  return current?.brainId === brainId && toolId ? current.descriptions.get(toolId) : undefined;
}
