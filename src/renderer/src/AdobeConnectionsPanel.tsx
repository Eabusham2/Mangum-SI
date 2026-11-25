import type { AdobeDocumentConnectionsApi } from "../../shared/adobeDocuments";
import { CreativeCloudConnectionsPanel } from "./CreativeCloudConnectionsPanel";

function availableApi(): AdobeDocumentConnectionsApi | undefined {
  return typeof window === "undefined" ? undefined : window.omni?.adobeDocuments;
}

/** The user connects an account; provider/client/PDF setup is private main config. */
export function AdobeConnectionsPanel({ api = availableApi() }: { api?: AdobeDocumentConnectionsApi }) {
  return <CreativeCloudConnectionsPanel api={api?.creativeCloud} />;
}
