import { useEffect, useRef, useState } from "react";
import type { CliModelApi, CliModelAuthStatus, CliModelLoginProgress, CliModelProvider } from "../../shared/cliModels";
import { conciseUiMessage } from "./uiPresentation";

/** Explicit user actions only. CLI credentials are never read by this UI. */
export function CliModelConnectionControls({ provider, executable, api = typeof window === "undefined" ? undefined : window.omni?.cliModels }: {
  provider: CliModelProvider; executable?: string; api?: CliModelApi;
}) {
  return <CliConnectionOwner key={`${provider}:${executable ?? "default"}`} provider={provider} executable={executable} api={api} />;
}
function CliConnectionOwner({ provider, executable, api }: { provider: CliModelProvider; executable?: string; api?: CliModelApi }) {
  const [status, setStatus] = useState<CliModelAuthStatus>(), [progress, setProgress] = useState<CliModelLoginProgress>();
  const [busy, setBusy] = useState(false), [error, setError] = useState("");
  const alive = useRef(false), pending = useRef(false);
  useEffect(() => {
    alive.current = true;
    const unsubscribe = api?.onProgress?.(value => { if (alive.current && pending.current && value.provider === provider) setProgress(value); });
    return () => { alive.current = false; unsubscribe?.(); };
  }, [api, provider]);
  const run = async (operation: () => Promise<CliModelAuthStatus>) => {
    if (!api || pending.current) return;
    pending.current = true; setBusy(true); setError(""); setProgress(undefined);
    try { const value = await operation(); if (alive.current) setStatus(value); }
    catch (failure) { if (alive.current) setError(conciseUiMessage(failure, "CLI sign-in could not finish.")); }
    finally { pending.current = false; if (alive.current) setBusy(false); }
  };
  const authUrl = progress?.authUrl ?? progress?.verificationUrl;
  const safeUrl = (() => { try { const url = new URL(authUrl ?? ""); return url.protocol === "https:" && !url.username && !url.password ? url.href : undefined; } catch { return undefined; } })();
  return <div className="external-advice-panel__settings">
    <div className="external-advice-panel__row">
      <button type="button" className="button" disabled={!api || busy} onClick={() => void run(() => api!.status(provider, executable))}>Check CLI sign-in</button>
      {provider !== "opencode-cli" ? <button type="button" className="button" disabled={!api || busy} onClick={() => void run(() => api!.login({ provider, ...(executable ? { executable } : {}), method: "browser" }))}>
        Sign in with {provider === "codex-cli" ? "ChatGPT / Codex" : "Claude"}
      </button> : <small>Sign in in your terminal with <code>opencode auth login</code>, then check here. OpenCode keeps its own provider credentials.</small>}
      {busy && api ? <button type="button" className="button button--ghost" onClick={() => void api.cancel(provider).catch(failure => {
        if (alive.current) setError(conciseUiMessage(failure, "CLI login cancellation could not finish."));
      })}>Cancel sign-in</button> : null}
    </div>
    {progress ? <small role="status">{progress.message}{progress.userCode ? ` · ${progress.userCode}` : ""}</small> : null}
    {safeUrl ? <button type="button" className="button button--ghost" onClick={() => void window.omni?.window.openExternal(safeUrl).catch(failure => {
      if (alive.current) setError(conciseUiMessage(failure, "Sign-in page could not open."));
    })}>Open CLI sign-in page</button> : null}
    {status ? <small role="status">{status.installed ? status.authenticated ? "CLI signed in" : "CLI installed · sign-in needed" : "CLI not installed"} · {status.detail}</small> : null}
    {!api ? <small>CLI connection controls require the desktop app.</small> : null}
    {error ? <small role="alert">{error}</small> : null}
  </div>;
}
