import type { Menu, MenuItemConstructorOptions } from "electron";
import { WORKSPACE_COMMAND_CHANNEL, type WorkspaceCommand } from "../shared/workspaceTabs";

type MenuFactory = Pick<typeof Menu, "getApplicationMenu" | "buildFromTemplate" | "setApplicationMenu">;
type Target = { isDestroyed(): boolean; send(channel: string, command: WorkspaceCommand): void };

/** Extend the actual native View menu; never give an OAuth/plugin window commands. */
export function installWorkspaceTabsMenu(options: {
  menu: MenuFactory;
  focusedStudio: () => Target | undefined;
  platform: NodeJS.Platform;
}): void {
  const command = (id: WorkspaceCommand): (() => void) => () => {
    const target = options.focusedStudio();
    if (target && !target.isDestroyed()) target.send(WORKSPACE_COMMAND_CHANNEL, id);
  };
  const items: MenuItemConstructorOptions[] = [
    { id: "omni-navigation-back", label: "Back", click: command("navigate-back") },
    { type: "separator" },
    { id: "omni-workspace-new", label: "New tab", accelerator: "CmdOrCtrl+T", click: command("new-tab") },
    { label: "Close tab", click: command("close-tab") },
    { type: "separator" },
    { label: "Split right", click: command("split-right") },
    { label: "Split down", click: command("split-down") },
    { label: "Close pane", click: command("close-pane") },
    { label: "Next pane", click: command("focus-next-pane") }
  ];
  const existing = options.menu.getApplicationMenu();
  if (existing?.getMenuItemById("omni-workspace-new")) return;
  const view = existing?.items.find(item => item.role === "viewMenu" || item.label.replace(/&/g, "").toLowerCase() === "view");
  if (existing && view?.submenu) {
    const additions = options.menu.buildFromTemplate([{ type: "separator" }, { label: "Workspace tabs", submenu: items }]);
    for (const item of additions.items) view.submenu.append(item);
    options.menu.setApplicationMenu(existing);
    return;
  }
  if (existing) {
    const addition = options.menu.buildFromTemplate([{ label: "View", submenu: items }]);
    for (const item of addition.items) existing.append(item);
    options.menu.setApplicationMenu(existing);
    return;
  }
  // Electron may not have installed its default menu yet. Preserve the
  // standard platform roles rather than replacing the app with a custom bar.
  const template: MenuItemConstructorOptions[] = [
    ...(options.platform === "darwin" ? [{ role: "appMenu" as const }] : []),
    { role: "fileMenu" }, { role: "editMenu" },
    { label: "View", submenu: [{ role: "reload" }, { role: "toggleDevTools" }, { type: "separator" },
      { role: "resetZoom" }, { role: "zoomIn" }, { role: "zoomOut" }, { type: "separator" },
      { role: "togglefullscreen" }, { type: "separator" }, { label: "Workspace tabs", submenu: items }] },
    { role: "windowMenu" }
  ];
  options.menu.setApplicationMenu(options.menu.buildFromTemplate(template));
}
