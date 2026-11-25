import { useEffect, useMemo, useRef, useSyncExternalStore } from "react";
import type { UserProfileApi } from "../../shared/userProfile";
import { BrainPersonalizationController } from "./brainPersonalization";

export function useBrainPersonalization({ brainId, api, opened, busy, onStatus }: {
  brainId: string;
  api?: Pick<UserProfileApi, "checkPersonalization" | "personalize">;
  opened: boolean;
  busy: boolean;
  onStatus(message: string): void;
}) {
  const statusRef = useRef(onStatus);
  statusRef.current = onStatus;
  const ownerRef = useRef({ brainId, active: true });
  if (ownerRef.current.brainId !== brainId) ownerRef.current = { brainId, active: true };
  const owner = ownerRef.current;
  const controller = useMemo(() => new BrainPersonalizationController(brainId, api, message => {
    if (owner.active && ownerRef.current === owner) statusRef.current(message);
  }), [brainId, api, owner]);
  const state = useSyncExternalStore(controller.subscribe, controller.getSnapshot, controller.getSnapshot);
  useEffect(() => { owner.active = true; return () => { owner.active = false; }; }, [owner]);
  useEffect(() => { controller.setOpen(opened); }, [controller, opened]);
  useEffect(() => { controller.setBusy(busy); }, [controller, busy]);
  return { state, controller };
}
