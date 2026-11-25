import { useEffect, useRef } from "react";
import type { AppSettingsApi, AppSettingsDomainChange } from "../../shared/appSettings";

export function settingsDomainMatches(event: AppSettingsDomainChange, brainId: string | undefined, operations: readonly string[]): boolean {
  return Number.isSafeInteger(event.sequence) && event.sequence >= 0 && typeof event.operation === "string" &&
    (event.scope === "installation" || event.scope === "brain" && typeof event.brainId === "string" && (brainId === "*" || event.brainId === brainId) && brainId !== undefined) &&
    operations.some(operation => operation.endsWith(".") ? event.operation.startsWith(operation) : event.operation === operation);
}
/** Refresh an existing metadata owner; never remount a workspace or replace a draft. */
export function useSettingsDomainRefresh(brainId: string | undefined, operations: readonly string[],
  refresh: (event: AppSettingsDomainChange) => void | Promise<void>, explicitApi?: Pick<AppSettingsApi, "onDomainChanged">) {
  const api = explicitApi ?? (typeof window === "undefined" ? undefined : window.omni?.appSettings);
  const key = operations.join("\0"), latest = useRef({ brainId, key, refresh }); latest.current = { brainId, key, refresh };
  useEffect(() => {
    if (!api?.onDomainChanged) return;
    let active = true, sequence = -1;
    const unsubscribe = api.onDomainChanged(event => {
      if (!active || latest.current.brainId !== brainId || latest.current.key !== key || !event ||
          !settingsDomainMatches(event, brainId, operations) || event.sequence <= sequence) return;
      sequence = event.sequence;
      try { void Promise.resolve(latest.current.refresh(event)).catch(() => undefined); } catch { /* The metadata owner reports its own errors. */ }
    });
    return () => { active = false; unsubscribe(); };
  }, [api, brainId, key]);
}
