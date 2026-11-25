/** Device-owned connections are not exported as part of a brain. */
export interface AdobeDocumentConnection {
  id: string;
  revision: number;
  label: string;
  provider: "adobe-pdf-services";
  region: "us" | "eu";
  enabled: boolean;
  credentialConfigured: boolean;
  credentialPersistence: "encrypted" | "session";
  cloudProcessingAccepted: true;
  retainedResultsAccepted: true;
  requestTimeoutMs: number;
}

export interface AdobeDocumentConnectionSave {
  id: string;
  expectedRevision: number;
  label: string;
  provider: "adobe-pdf-services";
  region: "us" | "eu";
  enabled: boolean;
  cloudProcessingAccepted: true;
  retainedResultsAccepted: true;
  /** Omit both to keep the current device credential; null clears both. */
  credentials?: { clientId: string; clientSecret: string } | null;
  requestTimeoutMs?: number;
}

export interface AdobeDocumentConnectionsApi {
  creativeCloud?: import("./creativeCloud").CreativeCloudConnectionsApi;
}

export interface AdobePageRange { start: number; end: number }
export type AdobePdfOperation =
  | { kind: "inspect"; documentId: string; pageLevel?: boolean }
  | { kind: "extract"; documentId: string; elements?: Array<"text" | "tables">;
      renditions?: Array<"tables" | "figures">; includeStyling?: boolean;
      getCharBounds?: boolean; tableFormat?: "csv" | "xlsx" }
  | { kind: "export"; documentId: string; targetFormat: "doc" | "docx" | "pptx" | "xlsx" | "rtf" }
  | { kind: "pages"; documentId: string; actions: Array<
      { kind: "rotate"; angle: 90 | 180 | 270; ranges: AdobePageRange[] } |
      { kind: "delete"; ranges: AdobePageRange[] }> }
  /** Ordered ranges also provide insert/reorder/replace without editing originals. */
  | { kind: "combine"; documents: Array<{ documentId: string; ranges?: AdobePageRange[] }> }
  | { kind: "fill-form"; documentId: string; fields: Record<string, unknown> };

export interface AdobeRetainedDocument {
  format: "omni-adobe-document";
  version: 1;
  id: string;
  brainId: string;
  name: string;
  mediaType: string;
  bytes: number;
  sha256: string;
  relativePath: string;
  createdAt: string;
  origin: { kind: "import"; sourceName: string } | {
    kind: "adobe-pdf-services"; jobId: string; connectionId: string;
    connectionRevision: number; operation: AdobePdfOperation["kind"];
    parents: string[]; role: "document" | "content" | "resources";
  };
  authority: "historical-not-live";
  untrustedTaskData: true;
}

export interface AdobeDocumentJob {
  format: "omni-adobe-document-job";
  version: 1;
  id: string;
  brainId: string;
  requestId: string;
  requestSha256: string;
  provider: "adobe-pdf-services";
  connectionId: string;
  connectionRevision: number;
  operation: AdobePdfOperation;
  state: "preparing" | "submitted" | "in-progress" | "ready" | "complete" |
    "failed" | "outcome-unknown";
  createdAt: string;
  updatedAt: string;
  submittedAt?: string;
  providerJob?: { id: string; operation: string };
  inherited?: true;
  resumable?: false;
  custody?: Array<{ brainId: string; originalSha256: string }>;
  documents: AdobeRetainedDocument[];
  /** A source-time response, not instructions or a new permission. */
  metadata?: Record<string, unknown>;
  failure?: { message: string; status?: number; code?: string };
  cloudWorkMayContinue: boolean;
  automaticRetry: false;
  authority: "historical-not-live";
  untrustedTaskData: true;
}

export interface AdobeDocumentRead {
  format: "omni-adobe-document-page";
  version: 1;
  document: AdobeRetainedDocument;
  offset: number;
  returnedBytes: number;
  content: string;
  encoding: "base64";
  sha256: string;
  nextOffset?: number;
  untrustedTaskData: true;
}

/** Additional capabilities must pass the same exact invocation's host review. */
export function adobeRequiredToolIds(action: string): readonly string[] {
  if (action === "import" || action === "export-file") return ["adobe.document", "system.files"];
  if (["submit", "status", "collect"].includes(action)) return ["adobe.document", "web.fetch"];
  return ["adobe.document"];
}

export const ADOBE_PDF_OPERATION_KINDS = ["inspect", "extract", "export", "pages", "combine", "fill-form"] as const;

/** A capability catalog, not a claim that a connection/account is ready. */
export const ADOBE_DOCUMENT_CAPABILITIES = {
  provider: "adobe-pdf-services",
  documentTypes: ["application/pdf"],
  operations: ADOBE_PDF_OPERATION_KINDS,
  originalDocumentsModified: false,
  desktopApplicationControl: false,
  setupRequired: "An explicitly enabled Adobe PDF Services connection with the user's own credentials.",
  documentation: "https://developer.adobe.com/document-services/docs/apis/"
} as const;
