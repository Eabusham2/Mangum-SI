import { useEffect, useMemo, useRef, useSyncExternalStore } from "react";
import type { OmniApi } from "../../shared/types";
import { NapRunController, type NapControls } from "./napControls";

export function useNap(brainId: string, api: Pick<OmniApi["evolution"], "start"> | undefined,
  onStatus: (message: string) => void, busy: boolean): NapControls {
  const notify = useRef(onStatus); notify.current = onStatus;
  const ownerRef = useRef({ brainId, active: true });
  if (ownerRef.current.brainId !== brainId) ownerRef.current = { brainId, active: true };
  const owner = ownerRef.current;
  const controller = useMemo(() => new NapRunController(brainId, api,
    message => { if (owner.active && ownerRef.current === owner) notify.current(message); }, busy), [brainId, api, owner]);
  const state = useSyncExternalStore(controller.subscribe, controller.getSnapshot, controller.getSnapshot);
  useEffect(() => { owner.active = true; return () => { owner.active = false; controller.cancelWait(false); }; }, [owner, controller]);
  // Only an explicit waiting request may continue at this observed boundary.
  useEffect(() => { controller.setBusy(busy); }, [controller, busy]);
  return { state, request: controller.request, setBusy: controller.setBusy, cancelWait: controller.cancelWait };
}
