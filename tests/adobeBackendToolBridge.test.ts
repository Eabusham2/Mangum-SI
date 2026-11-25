import { describe, expect, it, vi } from "vitest";
import { adobeBackendToolServices } from "../src/main/adobeBackendToolBridge";
import type { AdobeDocumentService } from "../src/main/adobeDocumentService";
import type { CreativeCloudService } from "../src/main/creativeCloudService";

// No config file, account, provider, model, or real host operation is attached.
function fixture() {
  const pdf = { execute: vi.fn<AdobeDocumentService["execute"]>(async () => "retained PDF") };
  const cc = { execute: vi.fn<CreativeCloudService["execute"]>(async () => "retained CC result") };
  const backend = { require: vi.fn(async (_provider: "creative-cloud" | "pdf-services"): Promise<void> => { throw new Error("Backend not configured"); }),
    availability: vi.fn(async () => ({ configured: false, pdfConfigured: false, accounts: [] })), pdfConnections: vi.fn(async () => []) };
  const services = adobeBackendToolServices(pdf, cc, backend), guard = vi.fn(async () => undefined);
  const invoke = (kind: keyof typeof services, action: string, args = {}) => services[kind].execute("owner", action, args,
    "inert-request", new AbortController().signal, { policyRevision: "current", assertCurrent: guard });
  return { pdf, cc, backend, services, guard, invoke };
}
describe("backend-only Adobe selection and local history", () => {
  it("denies provider actions until backend setup and preserves safe local review", async () => {
    const f = fixture();
    await expect(f.invoke("documents", "submit")).rejects.toThrow("Backend not configured");
    await expect(f.invoke("creativeCloud", "libraries")).rejects.toThrow("Backend not configured");
    expect(f.pdf.execute).not.toHaveBeenCalled(); expect(f.cc.execute).not.toHaveBeenCalled();
    expect(await f.invoke("documents", "read")).toBe("retained PDF");
    expect(await f.invoke("documents", "job")).toBe("retained PDF");
    expect(await f.invoke("creativeCloud", "result")).toBe("retained CC result");
    expect(f.backend.require).toHaveBeenCalledTimes(2);
  });
  it("shows only backend-selected summaries, never old public profile setup", async () => {
    const f = fixture();
    expect(await f.invoke("documents", "connections")).toMatchObject({ connections: [] });
    expect(await f.invoke("creativeCloud", "accounts")).toMatchObject({ configured: false, clients: [] });
    expect(f.pdf.execute).not.toHaveBeenCalled(); expect(f.cc.execute).not.toHaveBeenCalled();
    await expect(f.invoke("creativeCloud", "accounts", { clientSecret: "must not be accepted" })).rejects.toThrow("no arguments");
  });
  it("rechecks current authority after backend readiness before delegating", async () => {
    const f = fixture(); let current = true;
    f.guard.mockImplementation(async () => { if (!current) throw new Error("retired"); });
    f.backend.require.mockImplementation(async () => { current = false; });
    await expect(f.invoke("documents", "submit")).rejects.toThrow("retired");
    expect(f.pdf.execute).not.toHaveBeenCalled();
  });
});
