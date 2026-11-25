import { useState } from "react";
import type { McpServerSummary } from "../../shared/types";
import { connectedAppCapabilities } from "./connectedAppPresentation";
import "./connectedApps.css";

/** Uses only actual registered/discovered names, never preset promises. */
export function ConnectedAppCapabilities({ server }: { server: McpServerSummary }) {
  const [pageIndex, setPageIndex] = useState(0);
  const pageCount = Math.max(1, Math.ceil(server.tools.length / 40)), page = Math.min(pageIndex, pageCount - 1);
  const tools = server.tools.slice(page * 40, (page + 1) * 40), capabilities = connectedAppCapabilities(server);
  return <details className="connected-app-capabilities">
    <summary>{server.connected && server.effectiveEnabled ? "Available features" : "Last discovered features"} · {server.tools.length.toLocaleString()} tools</summary>
    {capabilities.length ? <p>{capabilities.join(" · ")}</p> : null}
    {!server.connected ? <p>Saved capability names are not a live connection. Reconnect to check current availability.</p> : null}
    {tools.length ? <ul>{tools.map(tool => <li key={tool.id}><strong>{tool.title || tool.remoteName}</strong>
      {tool.description ? <span>{tool.description}</span> : null}</li>)}</ul> : <p>No tool schemas have been discovered for this connection.</p>}
    {pageCount > 1 ? <div className="integration-adder__actions">
      <button type="button" className="button button--secondary" disabled={!page} onClick={() => setPageIndex(page - 1)}>Previous tools</button>
      <span>Page {page + 1} of {pageCount}</span>
      <button type="button" className="button button--secondary" disabled={page + 1 >= pageCount} onClick={() => setPageIndex(page + 1)}>More tools</button>
    </div> : null}
  </details>;
}
