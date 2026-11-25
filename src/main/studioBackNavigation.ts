import { WORKSPACE_COMMAND_CHANNEL } from "../shared/workspaceTabs";

interface BackEvent { preventDefault?(): void }
interface StudioBackWindow {
  on(event: "app-command", listener: (event: BackEvent, command: string) => void): unknown;
  removeListener(event: "app-command", listener: (event: BackEvent, command: string) => void): unknown;
  isDestroyed(): boolean;
  isFocused(): boolean;
  webContents: { isDestroyed(): boolean; send(channel: string, command: "navigate-back"): void };
}

/** Window-owned OS/mouse Back. Never navigates URLs or reaches a brain/tool API. */
export function installStudioBackNavigation(window: StudioBackWindow): () => void {
  const back = (event: BackEvent, command: string): void => {
    if (command !== "browser-backward" || window.isDestroyed() || !window.isFocused() || window.webContents.isDestroyed()) return;
    event.preventDefault?.();
    window.webContents.send(WORKSPACE_COMMAND_CHANNEL, "navigate-back");
  };
  window.on("app-command", back);
  return () => { window.removeListener("app-command", back); };
}
