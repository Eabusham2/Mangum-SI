import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { OmniApi } from "../src/shared/types";
import { IPC } from "../src/shared/ipc";
import { registerAdobeDocumentIpc } from "../src/main/adobeDocumentIpc";
import { AdobeConnectionsPanel } from "../src/renderer/src/AdobeConnectionsPanel";
import { CreativeCloudConnectionsPanel } from "../src/renderer/src/CreativeCloudConnectionsPanel";
import { declaredAdobeCapabilityPack } from "../src/main/adobeCapabilityPack";

const electron = vi.hoisted(() => ({ invoke: vi.fn(async () => undefined), expose: vi.fn() }));
vi.mock("electron", () => ({ contextBridge: { exposeInMainWorld: electron.expose }, ipcRenderer: { invoke: electron.invoke, on: vi.fn(), removeListener: vi.fn() }, webUtils: { getPathForFile: vi.fn() } }));
const account = { id: "approved", revision: 1, label: "Adobe", account: { state: "disconnected" as const } };
function bridge(configured = true) {
  const handlers = new Map<string, (event: unknown, ...args: unknown[]) => unknown>(), trusted = { current: true };
  const backend = { availability: vi.fn(async () => ({ configured, pdfConfigured: false, accounts: configured ? [account] : [] })) };
  const cloud = { link: vi.fn(async () => ({ ...account, clientId: "private-registration", redirectUri: "https://private.invalid/callback", clientSecretConfigured: true })), cancelLink: vi.fn(async () => undefined), disconnect: vi.fn(async () => ({ localDisconnected: true, providerRevocation: "not-needed" })) };
  const removeHandler = vi.fn(), dispose = registerAdobeDocumentIpc({ ipc: { handle: (channel, fn) => { handlers.set(channel, fn as never); }, removeHandler },
    requireTrustedSender: () => { if (!trusted.current) throw new Error("Untrusted renderer"); }, backend, creativeCloud: cloud as never });
  return { handlers, trusted, backend, cloud, removeHandler, dispose };
}

describe("Adobe account-only bridge — backend configuration, no live services", () => {
  it("exposes availability and explicit login intents without developer, PDF, credential, fetch or tool configuration", async () => {
    await import("../src/preload/index"); const api = electron.expose.mock.calls.find(([name]) => name === "omni")?.[1] as OmniApi;
    const adobe = api.adobeDocuments!, cloud = adobe.creativeCloud!;
    await cloud.availability(); expect(electron.invoke).toHaveBeenLastCalledWith(IPC.adobeDocuments.creativeCloudAvailability);
    await cloud.link("eligible", 2); expect(electron.invoke).toHaveBeenLastCalledWith(IPC.adobeDocuments.creativeCloudLink, "eligible", 2);
    await cloud.cancelLink("eligible"); expect(electron.invoke).toHaveBeenLastCalledWith(IPC.adobeDocuments.creativeCloudCancelLink, "eligible");
    await cloud.disconnect("eligible", 2); expect(electron.invoke).toHaveBeenLastCalledWith(IPC.adobeDocuments.creativeCloudDisconnect, "eligible", 2);
    expect(Object.keys(adobe)).toEqual(["creativeCloud"]); expect(Object.keys(cloud).sort()).toEqual(["availability", "cancelLink", "disconnect", "link"]);
    for (const target of [adobe, cloud]) for (const key of ["saveClient", "removeClient", "listClients", "saveConnection", "removeConnection", "listConnections", "getCredential", "getToken", "fetch", "execute"]) expect(target).not.toHaveProperty(key);
  });
  it("checks every trusted sender and current backend-selected account, strips registration details and rejects ambiguous operands", async () => {
    const f = bridge(); expect(f.handlers.size).toBe(4);
    expect(await f.handlers.get(IPC.adobeDocuments.creativeCloudLink)!({}, "approved", 1)).toEqual(account); expect(f.cloud.link).toHaveBeenCalledWith("approved", 1);
    await expect(f.handlers.get(IPC.adobeDocuments.creativeCloudLink)!({}, "approved", 1, "extra")).rejects.toThrow(/exact Adobe account/);
    await expect(f.handlers.get(IPC.adobeDocuments.creativeCloudDisconnect)!({}, "approved", 0)).rejects.toThrow(/revision/);
    await expect(f.handlers.get(IPC.adobeDocuments.creativeCloudLink)!({}, "unselected", 1)).rejects.toThrow(/not configured/);
    await expect(f.handlers.get(IPC.adobeDocuments.creativeCloudLink)!({}, "approved", 2)).rejects.toThrow(/changed/);
    f.trusted.current = false; for (const handler of f.handlers.values()) expect(() => handler({}, "approved", 1)).toThrow(/Untrusted/);
    expect(f.cloud.disconnect).not.toHaveBeenCalled(); f.dispose(); expect(f.removeHandler).toHaveBeenCalledTimes(4);
  });
  it("refuses login, cancellation and disconnect without a configured backend, rather than trusting renderer readiness", async () => {
    const f = bridge(false);
    expect(await f.handlers.get(IPC.adobeDocuments.creativeCloudAvailability)!({})).toEqual({ configured: false, pdfConfigured: false, accounts: [] });
    for (const [channel, operands] of [[IPC.adobeDocuments.creativeCloudLink, ["approved", 1]], [IPC.adobeDocuments.creativeCloudCancelLink, ["approved"]], [IPC.adobeDocuments.creativeCloudDisconnect, ["approved", 1]]] as const)
      await expect(f.handlers.get(channel)!({}, ...operands)).rejects.toThrow(/not configured/);
    expect(f.cloud.link).not.toHaveBeenCalled(); expect(f.cloud.cancelLink).not.toHaveBeenCalled(); expect(f.cloud.disconnect).not.toHaveBeenCalled();
  });
  it("renders only a disabled account login until availability resolves, with no client, redirect or PDF setup UI", () => {
    const cloud = { availability: vi.fn(), link: vi.fn(), cancelLink: vi.fn(), disconnect: vi.fn() };
    const html = renderToStaticMarkup(<AdobeConnectionsPanel api={{ creativeCloud: cloud }} />);
    expect(html).toContain('id="creative-cloud-connections"'); expect(html).toContain("Creative Cloud"); expect(html).toContain("Checking Adobe connection"); expect(html).toContain("disabled");
    for (const unwanted of ["Adobe PDF Services", "client ID", "client secret", "callback URI", "Client settings", "Add Creative Cloud", "<input", "<select", "<iframe", "<script"]) expect(html).not.toContain(unwanted);
    expect(cloud.link).not.toHaveBeenCalled(); expect(cloud.availability).not.toHaveBeenCalled(); expect(renderToStaticMarkup(<CreativeCloudConnectionsPanel />)).toBe("");
  });
  it("publishes exact declared tool schemas with no credential-taking or account-link tool and no invented execution", () => {
    const pack = declaredAdobeCapabilityPack(); expect(pack.schemas.map(row => row.id)).toEqual(["adobe.document", "adobe.creative-cloud"]); expect(pack.sha256).toMatch(/^[a-f0-9]{64}$/);
    const cc = pack.schemas.find(row => row.id === "adobe.creative-cloud")!; expect(cc.actions).not.toContain("link"); expect(cc.actions).toContain("create-color");
    expect(JSON.stringify(pack.schemas)).not.toMatch(/clientSecret|accessToken|refreshToken|bearerToken|authorizationUrl/); expect(pack.executedHostActions).toBe(false); expect(pack.rewardModel).toBe(false);
  });
});
