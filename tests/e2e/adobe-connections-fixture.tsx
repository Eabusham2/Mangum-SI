import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import { AdobeConnectionsPanel } from "../../src/renderer/src/AdobeConnectionsPanel";
import type { AdobeDocumentConnectionsApi } from "../../src/shared/adobeDocuments";
import type { CreativeCloudAccount, CreativeCloudConnectionsApi } from "../../src/shared/creativeCloud";
import "../../src/renderer/src/styles.css";

// Only public synthetic account callbacks. No private setup, Electron, provider,
// credentials, OAuth window, OS operation or brain is attached.
let holdRead = false, configured = true, failCancelRefresh = false, failCloudRead = false; const releases: Array<() => void> = [];
const delayed = <T,>(value: T): Promise<T> => new Promise(resolve => releases.push(() => resolve(value)));
const account = (owner: string): CreativeCloudAccount => ({ id: `cloud-${owner}`, revision: 1, label: `Cloud owner ${owner}`, account: { state: "disconnected" } });
function makeApi(owner: string): AdobeDocumentConnectionsApi {
  const creativeCloud: CreativeCloudConnectionsApi = { availability: async () => {
    if (failCloudRead) { failCloudRead = false; throw new Error("Synthetic account refresh failed after cancellation"); }
    const value = { configured, pdfConfigured: false, accounts: configured ? [account(owner)] : [] }; if (holdRead) { holdRead = false; return delayed(value); } return value;
  }, cancelLink: async () => { if (failCancelRefresh) { failCancelRefresh = false; failCloudRead = true; } }, disconnect: async () => ({ localDisconnected: true, providerRevocation: "not-needed" }),
    link: async () => delayed({ ...account(owner), account: { state: "linked", name: `Late linked ${owner}` } }) };
  return { creativeCloud };
}
const apis = { a: makeApi("a"), b: makeApi("b") };
function Fixture() {
  const [owner, setOwner] = useState<"a" | "b">("a"), [mounted, setMounted] = useState(true), [released, setReleased] = useState(0);
  return <main style={{ maxWidth: 800, padding: 20, margin: "auto", minHeight: "100vh", boxSizing: "border-box" }}>
    <h1>Adobe account controls · synthetic UI</h1><p>No private setup, account, provider, brain or real action is attached.</p>
    <div><button onClick={() => setOwner(value => value === "a" ? "b" : "a")}>Switch API owner</button><button onClick={() => { holdRead = true; }}>Hold next account read</button>
      <button onClick={() => { for (const release of releases.splice(0)) release(); setReleased(value => value + 1); }}>Release old replies</button>
      <button onClick={() => { failCancelRefresh = true; }}>Fail cancellation refresh</button><button onClick={() => { configured = !configured; }}>Toggle backend readiness</button>
      <button onClick={() => setMounted(value => !value)}>Toggle panels</button></div>
    <output data-testid="owner">{owner}</output><output data-testid="released">{released}</output>
    {mounted ? <AdobeConnectionsPanel api={apis[owner]} /> : null}
  </main>;
}
createRoot(document.getElementById("root")!).render(<Fixture />);
