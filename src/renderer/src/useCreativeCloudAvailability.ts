import { useCallback, useEffect, useRef, useState } from "react";
import type { CreativeCloudConnectionsApi } from "../../shared/creativeCloud";
import { RendererRequestOwner } from "./rendererRequestOwner";

/** Reads backend readiness only. Browsing never opens an account sign-in. */
export function useCreativeCloudAvailability(api?: CreativeCloudConnectionsApi) {
  const [status, setStatus] = useState<{ api: CreativeCloudConnectionsApi; configured: boolean; pdfConfigured: boolean }>();
  const owner = useRef(new RendererRequestOwner<CreativeCloudConnectionsApi | undefined>());
  const liveApi = useRef(api); liveApi.current = api;
  const pending = useRef<{ api: CreativeCloudConnectionsApi; promise: Promise<void> } | undefined>(undefined);
  const refresh = useCallback(async (): Promise<void> => {
    if (!api || liveApi.current !== api) return;
    if (pending.current?.api === api) return pending.current.promise;
    const current = owner.current.next(api); if (!current()) return;
    const flight = { api, promise: Promise.resolve() };
    pending.current = flight;
    flight.promise = Promise.resolve().then(() => api.availability()).then(value => {
      if (current() && liveApi.current === api) setStatus({ api, configured: value.configured === true, pdfConfigured: value.pdfConfigured === true });
    }).catch(() => {
      if (current() && liveApi.current === api) setStatus({ api, configured: false, pdfConfigured: false });
    }).finally(() => { if (pending.current === flight) pending.current = undefined; });
    return flight.promise;
  }, [api]);
  useEffect(() => {
    owner.current.activate(api); pending.current = undefined; setStatus(undefined); void refresh();
    return () => owner.current.retire(api);
  }, [api, refresh]);
  const current = Boolean(api && status?.api === api);
  return { configured: current && Boolean(status?.configured), pdfConfigured: current && Boolean(status?.pdfConfigured), refresh };
}
