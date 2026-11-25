import { useEffect, useMemo, useSyncExternalStore } from "react";
import { LINKED_VAULT_CHANGED_EVENT, LinkedVaultController, type LinkedVaultApi } from "./linkedVaultControls";

/** IPC status refreshes on open/focus or explicit mutation, never polling. */
export function useLinkedVaultStatus(api: LinkedVaultApi | undefined, brainId?: string, active = true) {
  const controller = useMemo(() => new LinkedVaultController(api, brainId, () => {
    if (typeof window !== "undefined") window.dispatchEvent(new Event(LINKED_VAULT_CHANGED_EVENT));
  }), [api, brainId]);
  const state = useSyncExternalStore(controller.subscribe, controller.getSnapshot, controller.getSnapshot);
  useEffect(() => {
    if (!active || !api?.vaultStatus) return;
    const refresh = (): void => { void controller.refresh(); };
    refresh();
    window.addEventListener("focus", refresh);
    window.addEventListener(LINKED_VAULT_CHANGED_EVENT, refresh);
    return () => {
      window.removeEventListener("focus", refresh);
      window.removeEventListener(LINKED_VAULT_CHANGED_EVENT, refresh);
    };
  }, [controller, api?.vaultStatus, active]);
  return { controller, state };
}
