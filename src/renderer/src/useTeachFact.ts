import { useEffect, useMemo, useRef, useSyncExternalStore } from "react";
import type { TeachFactResult, TeachingApi } from "../../shared/teaching";
import { TeachFactController } from "./teachFactControls";

export function useTeachFact({ brainId, api, onCompleted, onStatus }: {
  brainId: string; api?: TeachingApi;
  onCompleted(result: TeachFactResult, command?: string): void;
  onStatus(message: string): void;
}) {
  const callbacks = useRef({ onCompleted, onStatus }); callbacks.current = { onCompleted, onStatus };
  const ownerRef = useRef({ brainId, active: true });
  if (ownerRef.current.brainId !== brainId) ownerRef.current = { brainId, active: true };
  const owner = ownerRef.current;
  const controller = useMemo(() => new TeachFactController(brainId, api,
    (result, command) => { if (owner.active && ownerRef.current === owner) callbacks.current.onCompleted(result, command); },
    message => { if (owner.active && ownerRef.current === owner) callbacks.current.onStatus(message); }), [brainId, api, owner]);
  const state = useSyncExternalStore(controller.subscribe, controller.getSnapshot, controller.getSnapshot);
  useEffect(() => { owner.active = true; return () => { owner.active = false; }; }, [owner]);
  return { controller, state };
}
