import { describe, expect, it, vi } from "vitest";
import { installWorkspaceTabsMenu } from "../src/main/workspaceTabsMenu";
import { WORKSPACE_COMMAND_CHANNEL, isWorkspaceCommand } from "../src/shared/workspaceTabs";

type Item = { id?: string; role?: string; label?: string; submenu?: FakeMenu; click?: () => void };
class FakeMenu {
  items: Item[];
  constructor(items: Item[] = []) { this.items = items; }
  append(item: Item): void { this.items.push(item); }
  getMenuItemById(id: string): Item | undefined {
    for (const item of this.items) {
      if (item.id === id) return item;
      const found = item.submenu?.getMenuItemById(id);
      if (found) return found;
    }
    return undefined;
  }
}
function harness(initial: FakeMenu | null) {
  let current = initial;
  const build = (rows: Array<Record<string, unknown>>): FakeMenu => new FakeMenu(rows.map(row => ({ ...row,
    ...(Array.isArray(row.submenu) ? { submenu: build(row.submenu) } : {}) })) as Item[]);
  const menu = { getApplicationMenu: () => current, buildFromTemplate: vi.fn(build),
    setApplicationMenu: vi.fn((value: FakeMenu) => { current = value; }) };
  return { menu: menu as unknown as Parameters<typeof installWorkspaceTabsMenu>[0]["menu"], current: () => current };
}

describe("native workspace tab commands", () => {
  it("extends existing View without replacing its controls and installs once", () => {
    const view = new FakeMenu([{ label: "Original zoom" }]);
    const original = new FakeMenu([{ label: "Edit" }, { label: "View", role: "viewMenu", submenu: view }]);
    const h = harness(original);
    installWorkspaceTabsMenu({ menu: h.menu, focusedStudio: () => undefined, platform: "darwin" });
    expect(h.current()).toBe(original);
    expect(view.items[0]!.label).toBe("Original zoom");
    expect(original.getMenuItemById("omni-workspace-new")).toBeDefined();
    const count = view.items.length;
    installWorkspaceTabsMenu({ menu: h.menu, focusedStudio: () => undefined, platform: "darwin" });
    expect(view.items).toHaveLength(count);
  });

  it("only delivers a presentation command to the current live Studio target", () => {
    const h = harness(null), send = vi.fn();
    let target: { isDestroyed(): boolean; send: typeof send } | undefined;
    installWorkspaceTabsMenu({ menu: h.menu, focusedStudio: () => target, platform: "linux" });
    const newTab = h.current()!.getMenuItemById("omni-workspace-new")!;
    newTab.click!(); expect(send).not.toHaveBeenCalled();
    target = { isDestroyed: () => true, send };
    newTab.click!(); expect(send).not.toHaveBeenCalled();
    target = { isDestroyed: () => false, send };
    newTab.click!(); expect(send).toHaveBeenCalledExactlyOnceWith(WORKSPACE_COMMAND_CHANNEL, "new-tab");
  });

  it("preserves an existing custom menu even if it has no View role", () => {
    const original = new FakeMenu([{ label: "Custom feature" }]), h = harness(original);
    installWorkspaceTabsMenu({ menu: h.menu, focusedStudio: () => undefined, platform: "win32" });
    expect(h.current()).toBe(original);
    expect(original.items[0]!.label).toBe("Custom feature");
    expect(original.getMenuItemById("omni-workspace-new")).toBeDefined();
  });

  it("accepts only the closed presentation command vocabulary", () => {
    expect(isWorkspaceCommand("navigate-back")).toBe(true);
    expect(isWorkspaceCommand("split-down")).toBe(true);
    expect(isWorkspaceCommand("focus-next-pane")).toBe(true);
    for (const value of ["execute", "load-brain", {}, undefined, "new-tab\u0000"]) expect(isWorkspaceCommand(value)).toBe(false);
  });
  it("adds a native Back menu entry using the same presentation-only command", () => {
    const h = harness(null), send = vi.fn();
    installWorkspaceTabsMenu({ menu: h.menu, platform: "win32", focusedStudio: () => ({ isDestroyed: () => false, send }) });
    h.current()!.getMenuItemById("omni-navigation-back")!.click!();
    expect(send).toHaveBeenCalledExactlyOnceWith(WORKSPACE_COMMAND_CHANNEL, "navigate-back");
  });
});
