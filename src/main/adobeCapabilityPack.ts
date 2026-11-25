import { createHash } from "node:crypto";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";
import type { ExternalToolSchema } from "./brainService";

const string = { type: "string", minLength: 1 }, positive = { type: "integer", minimum: 1 }, offset = { type: "integer", minimum: 0 };
const schema = (properties: Record<string, unknown>, required = Object.keys(properties)): Record<string, unknown> => ({ type: "object", properties, required, additionalProperties: false });
const ranges = { type: "array", minItems: 1, items: schema({ start: positive, end: positive }) };
const kind = (value: string) => ({ type: "string", const: value });
const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
  ? Object.fromEntries(Object.entries(value).sort(([left], [right]) => left < right ? -1 : left > right ? 1 : 0)
    .map(([key, child]) => [key, canonical(child)])) : value;
const operation = { oneOf: [
  schema({ kind: kind("inspect"), documentId: string, pageLevel: { type: "boolean" } }, ["kind", "documentId"]),
  schema({ kind: kind("extract"), documentId: string, elements: { type: "array", minItems: 1, uniqueItems: true, items: { enum: ["text", "tables"] } },
    renditions: { type: "array", minItems: 1, uniqueItems: true, items: { enum: ["tables", "figures"] } }, includeStyling: { type: "boolean" }, getCharBounds: { type: "boolean" }, tableFormat: { enum: ["csv", "xlsx"] } }, ["kind", "documentId"]),
  schema({ kind: kind("export"), documentId: string, targetFormat: { enum: ["doc", "docx", "pptx", "xlsx", "rtf"] } }),
  schema({ kind: kind("pages"), documentId: string, actions: { type: "array", minItems: 1, items: { oneOf: [schema({ kind: kind("rotate"), angle: { enum: [90, 180, 270] }, ranges }), schema({ kind: kind("delete"), ranges })] } } }),
  schema({ kind: kind("combine"), documents: { type: "array", minItems: 1, items: schema({ documentId: string, ranges }, ["documentId"]) } }),
  schema({ kind: kind("fill-form"), documentId: string, fields: { type: "object" } })
] };

/** Declared structured semantics only: no provider execution or neural claim. */
export function declaredAdobeCapabilityPack(): DeclaredCapabilityPack {
  const page = { offset, limit: { type: "integer", minimum: 1, maximum: 100 } }, job = schema({ jobId: string });
  const client = { clientId: { ...string, description: "Configured connection id from accounts, not a credential or an Adobe app id." }, expectedRevision: positive };
  const library = { ...client, libraryId: string }, element = { ...library, elementId: string };
  // The legacy pack return type infers its first simple schema too narrowly;
  // these remain ordinary closed JSON Schemas, including operation oneOf.
  const schemas = [
    { id: "adobe.document", actions: ["connections", "import", "list", "read", "jobs", "job", "export-file", "submit", "status", "collect"], grant: "ask", actionInputSchemas: {
      connections: schema({}), import: schema({ path: string, name: string, expectedSha256: { type: "string", pattern: "^[a-f0-9]{64}$" } }, ["path"]),
      list: schema(page, []), jobs: schema(page, []), read: schema({ documentId: string, offset, bytes: { type: "integer", minimum: 1, maximum: 1048576 } }, ["documentId"]),
      job, status: job, collect: job, "export-file": schema({ documentId: string, path: string }),
      submit: schema({ connectionId: string, expectedRevision: positive, operation })
    } },
    { id: "adobe.creative-cloud", actions: ["accounts", "libraries", "library", "elements", "element", "create-library", "rename-library", "create-color", "archive-element", "operation-status", "result"], grant: "ask", actionInputSchemas: {
      accounts: schema({}), libraries: schema({ ...client, start: offset, limit: { type: "integer", minimum: 1, maximum: 10 } }, Object.keys(client)),
      library: schema(library), elements: schema({ ...library, start: offset, limit: { type: "integer", minimum: 1, maximum: 100 } }, Object.keys(library)), element: schema(element),
      "create-library": schema({ ...client, name: string }), "rename-library": schema({ ...library, name: string }),
      "create-color": schema({ ...library, name: string, red: { type: "number", minimum: 0, maximum: 255 }, green: { type: "number", minimum: 0, maximum: 255 }, blue: { type: "number", minimum: 0, maximum: 255 } }),
      "archive-element": schema(element), "operation-status": schema({ resultId: string }), result: schema({ resultId: string })
    } }
  ] as unknown as DeclaredCapabilityPack["schemas"];
  const records: DeclaredCapabilityPack["records"] = [
    { utterance: "Which Creative Cloud accounts did I configure and connect here?", kind: "tool", toolId: "adobe.creative-cloud", action: "accounts", arguments: {} },
    { utterance: "Read a page of libraries from the connected Adobe account using its current configuration revision.", kind: "tool", toolId: "adobe.creative-cloud", action: "libraries", arguments: { clientId: "selected-eligible-client", expectedRevision: 1, start: 0, limit: 10 } },
    { utterance: "Which Adobe PDF Services connections are actually configured?", kind: "tool", toolId: "adobe.document", action: "connections", arguments: {} },
    { utterance: "Inspect this retained PDF with the selected authorized Adobe PDF Services connection.", kind: "tool", toolId: "adobe.document", action: "submit", arguments: { connectionId: "selected-pdf-connection", expectedRevision: 1, operation: { kind: "inspect", documentId: "selected-retained-document", pageLevel: true } } },
    { utterance: "Check the already submitted Adobe job without repeating its operation.", kind: "tool", toolId: "adobe.document", action: "status", arguments: { jobId: "acknowledged-job" } }
  ];
  records.push(
    { utterance: "Retain the PDF at the exact file path I authorized for this document task; do not learn it merely because it was attached.", kind: "tool", toolId: "adobe.document", action: "import", arguments: { path: "/user/selected/source.pdf" } },
    { utterance: "List a page of PDF inputs and Adobe outputs retained in this brain.", kind: "tool", toolId: "adobe.document", action: "list", arguments: { offset: 0, limit: 20 } },
    { utterance: "Read the next exact byte page of the selected retained Adobe result.", kind: "tool", toolId: "adobe.document", action: "read", arguments: { documentId: "selected-retained-document", offset: 0, bytes: 65536 } },
    { utterance: "Show the retained Adobe job history, including dormant inherited receipts.", kind: "tool", toolId: "adobe.document", action: "jobs", arguments: { offset: 0, limit: 20 } },
    { utterance: "Review this saved Adobe job locally; an inherited receipt is not a live account or resumable cloud grant.", kind: "tool", toolId: "adobe.document", action: "job", arguments: { jobId: "saved-job" } },
    { utterance: "Save a new copy of the selected Adobe output at my authorized path without overwriting an existing file.", kind: "tool", toolId: "adobe.document", action: "export-file", arguments: { documentId: "selected-output", path: "/user/selected/output.pdf" } },
    { utterance: "Collect and retain the outputs of the acknowledged Adobe job once its actual status is ready.", kind: "tool", toolId: "adobe.document", action: "collect", arguments: { jobId: "acknowledged-job" } },
    { utterance: "Read this library's actual metadata from my connected Adobe account.", kind: "tool", toolId: "adobe.creative-cloud", action: "library", arguments: { clientId: "selected-eligible-client", expectedRevision: 1, libraryId: "selected-library" } },
    { utterance: "List a page of elements in the selected connected Creative Cloud library.", kind: "tool", toolId: "adobe.creative-cloud", action: "elements", arguments: { clientId: "selected-eligible-client", expectedRevision: 1, libraryId: "selected-library", start: 0, limit: 20 } },
    { utterance: "Read the actual representations and metadata of the selected library element.", kind: "tool", toolId: "adobe.creative-cloud", action: "element", arguments: { clientId: "selected-eligible-client", expectedRevision: 1, libraryId: "selected-library", elementId: "selected-element" } },
    { utterance: "Create the Creative Cloud library I requested using the connected account and current permissions.", kind: "tool", toolId: "adobe.creative-cloud", action: "create-library", arguments: { clientId: "selected-eligible-client", expectedRevision: 1, name: "My requested library" } },
    { utterance: "Rename my selected Creative Cloud library to the name I requested.", kind: "tool", toolId: "adobe.creative-cloud", action: "rename-library", arguments: { clientId: "selected-eligible-client", expectedRevision: 1, libraryId: "selected-library", name: "Requested name" } },
    { utterance: "Add the requested RGB color to my selected Creative Cloud library.", kind: "tool", toolId: "adobe.creative-cloud", action: "create-color", arguments: { clientId: "selected-eligible-client", expectedRevision: 1, libraryId: "selected-library", name: "Requested blue", red: 20, green: 80, blue: 160 } },
    { utterance: "Archive the exact Creative Cloud element I selected, subject to its current action review.", kind: "tool", toolId: "adobe.creative-cloud", action: "archive-element", arguments: { clientId: "selected-eligible-client", expectedRevision: 1, libraryId: "selected-library", elementId: "selected-element" } },
    { utterance: "Poll the stored Creative Cloud asynchronous operation identity without repeating the original write.", kind: "tool", toolId: "adobe.creative-cloud", action: "operation-status", arguments: { resultId: "acknowledged-operation" } },
    { utterance: "Review this retained Creative Cloud result locally, without account access or a new API call.", kind: "tool", toolId: "adobe.creative-cloud", action: "result", arguments: { resultId: "saved-result" } }
  );
  const body = { format: "omni-declared-capability-pack", version: 1, id: "adobe-connected-app-and-documents-2", sourceKind: "project-authored-declared-examples",
    executedHostActions: false, preferenceLabels: false, rewardModel: false, license: "PolyForm-Noncommercial-1.0.0-or-commercial-license", provenanceUrl: "https://github.com/Eabusham2/Omni-AGI", schemas, records };
  return { ...body, sha256: createHash("sha256").update(JSON.stringify(canonical(body))).digest("hex") };
}

/** Runtime/catalog composition shares the exact declared action schemas. */
export function adobeToolSchemas(): ExternalToolSchema[] {
  return declaredAdobeCapabilityPack().schemas.map(({ grant: _grant, ...value }) => value);
}
