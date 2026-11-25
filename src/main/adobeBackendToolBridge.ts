import { ADOBE_DOCUMENT_CAPABILITIES, type AdobeDocumentConnection } from "../shared/adobeDocuments";
import type { AdobeDocumentService } from "./adobeDocumentService";
import type { CreativeCloudService } from "./creativeCloudService";

interface BackendSelection {
  require(provider: "creative-cloud" | "pdf-services"): Promise<void>;
  availability(): Promise<{ configured: boolean; pdfConfigured: boolean; accounts: unknown[] }>;
  pdfConnections(): Promise<AdobeDocumentConnection[]>;
}

/** Backend configuration gates provider work, not access to the owner's retained copies. */
export function adobeBackendToolServices(
  documents: Pick<AdobeDocumentService, "execute">,
  creativeCloud: Pick<CreativeCloudService, "execute">,
  backend: BackendSelection
): { documents: Pick<AdobeDocumentService, "execute">; creativeCloud: Pick<CreativeCloudService, "execute"> } {
  return {
    documents: { execute: async (...args) => {
      const [, action, operands, , signal, context] = args;
      signal.throwIfAborted(); await context.assertCurrent();
      if (action === "connections") {
        if (Object.keys(operands).length) throw new Error("Adobe connections takes no arguments.");
        const connections = await backend.pdfConnections();
        signal.throwIfAborted(); await context.assertCurrent();
        return { ...ADOBE_DOCUMENT_CAPABILITIES, connections };
      }
      if (["submit", "status", "collect"].includes(action)) await backend.require("pdf-services");
      signal.throwIfAborted(); await context.assertCurrent();
      return documents.execute(...args);
    } },
    creativeCloud: { execute: async (...args) => {
      const [, action, operands, , signal, context] = args;
      signal.throwIfAborted(); await context.assertCurrent();
      if (action === "accounts") {
        if (Object.keys(operands).length) throw new Error("Adobe accounts takes no arguments.");
        const available = await backend.availability();
        signal.throwIfAborted(); await context.assertCurrent();
        return { provider: "adobe-creative-cloud-libraries", configured: available.configured,
          clients: available.accounts, builtInClient: false, desktopDocumentEditing: false };
      }
      if (action !== "result") await backend.require("creative-cloud");
      signal.throwIfAborted(); await context.assertCurrent();
      return creativeCloud.execute(...args);
    } }
  };
}
