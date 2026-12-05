import React from "react";
import ReactDOM from "react-dom/client";
import { App } from "./App";
import { RendererStartupGate } from "./RendererStartupGate";
import { SideChatDetachedWindow } from "./SideChatPanel";
import "./styles.css";
import "./magnum.css";

const detached = /^#side-chat=([0-9a-f-]+)$/.exec(window.location.hash)?.[1];
ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    {detached ? <SideChatDetachedWindow api={window.omni?.sideChat} id={detached} /> :
    <RendererStartupGate bridge={window.omni} search={window.location.search} onReload={() => window.location.reload()}>
      <App />
    </RendererStartupGate>}
  </React.StrictMode>
);
