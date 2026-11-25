type BoundIntegrationApi<T extends object, K extends keyof T> = { [P in K]: OmitThisParameter<T[P]> };

/** Optional local setup cannot prevent Studio opening or dispatch half-ready methods. */
export function optionalIntegration<T extends object, K extends keyof T>(
  label: string, service: T, initialize: () => Promise<void>, methods: readonly K[]
): { api: BoundIntegrationApi<T, K>; initialize(): Promise<void> } {
  let ready = false, pending: Promise<void> | undefined;
  const ensure = async (): Promise<void> => {
    if (ready) return;
    pending ??= Promise.resolve().then(initialize).then(() => { ready = true; }).catch(error => {
      throw new Error(`${label} is unavailable: ${error instanceof Error ? error.message : String(error)}`);
    });
    const current = pending;
    try { await current; } finally { if (pending === current) pending = undefined; }
  };
  const api = {} as BoundIntegrationApi<T, K>;
  for (const key of methods) {
    const method = service[key];
    if (typeof method !== "function") throw new Error("Optional integration exposes only explicitly listed host methods.");
    api[key] = (async (...args: unknown[]) => { await ensure(); return Reflect.apply(method, service, args); }) as BoundIntegrationApi<T, K>[K];
  }
  return { api, initialize: ensure };
}
