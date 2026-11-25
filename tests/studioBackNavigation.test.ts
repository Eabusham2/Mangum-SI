import { EventEmitter } from "node:events";
import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import { installStudioBackNavigation } from "../src/main/studioBackNavigation";
import { WORKSPACE_COMMAND_CHANNEL } from "../src/shared/workspaceTabs";

function fixture() {
  const window = Object.assign(new EventEmitter(), { isDestroyed: vi.fn(() => false), isFocused: vi.fn(() => true),
    webContents: { isDestroyed: vi.fn(() => false), send: vi.fn() } });
  const dispose = installStudioBackNavigation(window);
  return { window, dispose, event: { preventDefault: vi.fn() } };
}

describe("native Studio Back command (no app window or brain)", () => {
  it("routes the actual OS/mouse browser-backward command to its own renderer", () => {
    const f = fixture(); f.window.emit("app-command", f.event, "browser-backward");
    expect(f.event.preventDefault).toHaveBeenCalledOnce();
    expect(f.window.webContents.send).toHaveBeenCalledExactlyOnceWith(WORKSPACE_COMMAND_CHANNEL, "navigate-back");
  });
  it("ignores media/forward commands and does not manufacture browser URL navigation", () => {
    const f = fixture();
    for (const command of ["browser-forward", "media-play-pause", "browser-back", "navigate-back"])
      f.window.emit("app-command", f.event, command);
    expect(f.window.webContents.send).not.toHaveBeenCalled(); expect(f.event.preventDefault).not.toHaveBeenCalled();
  });
  it("does not dispatch into unfocused, destroyed or closed renderer windows", () => {
    for (const field of ["focus", "window", "renderer"]) {
      const f = fixture();
      if (field === "focus") f.window.isFocused.mockReturnValue(false);
      else if (field === "window") f.window.isDestroyed.mockReturnValue(true);
      else f.window.webContents.isDestroyed.mockReturnValue(true);
      f.window.emit("app-command", f.event, "browser-backward");
      expect(f.window.webContents.send).not.toHaveBeenCalled();
    }
  });
  it("removes its exact listener when the owning window closes", () => {
    const f = fixture(); expect(f.window.listenerCount("app-command")).toBe(1);
    f.dispose(); f.dispose(); f.window.emit("app-command", f.event, "browser-backward");
    expect(f.window.listenerCount("app-command")).toBe(0); expect(f.window.webContents.send).not.toHaveBeenCalled();
  });
  it("is installed for both local and hosted Studio windows, not OAuth/plugin windows", () => {
    for (const file of ["src/main/index.ts", "src/main/remoteHostWindow.ts"]) {
      const source = readFileSync(file, "utf8");
      expect(source.includes("installStudioBackNavigation(window)")).toBe(true);
      expect(source.includes('window.once("closed", disposeBackNavigation)')).toBe(true);
    }
    const source = readFileSync("src/main/studioBackNavigation.ts", "utf8");
    expect(/goBack|loadURL|unloadInstance|cancel|disconnect/.test(source)).toBe(false);
  });
});
