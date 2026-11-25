import { createContext, useCallback, useContext, type ReactNode } from "react";

const WorkspaceDomScope = createContext("");
const WorkspacePresentation = createContext({ visible: true, focused: true });
export function WorkspaceDomScopeProvider({ prefix, visible = true, focused = true, children }: { prefix: string; visible?: boolean; focused?: boolean; children: ReactNode }) {
  return <WorkspaceDomScope.Provider value={prefix}>
    <WorkspacePresentation.Provider value={{ visible, focused }}>{children}</WorkspacePresentation.Provider>
  </WorkspaceDomScope.Provider>;
}
export function useWorkspacePresentation(): { visible: boolean; focused: boolean } { return useContext(WorkspacePresentation); }
/** Retained subpages share their DOM ID scope while inactive controls become non-presented. */
export function WorkspacePresentationScope({ visible, focused, children }: { visible: boolean; focused: boolean; children: ReactNode }) {
  const parent = useContext(WorkspacePresentation);
  return <WorkspacePresentation.Provider value={{ visible: parent.visible && visible, focused: parent.focused && focused }}>{children}</WorkspacePresentation.Provider>;
}
/** A stable session namespace keeps labels/anchors local across visible panes. */
export function useWorkspaceDomIds(): (logicalId: string) => string {
  const prefix = useContext(WorkspaceDomScope);
  return useCallback((logicalId: string) => prefix ? `${prefix}-${logicalId}` : logicalId, [prefix]);
}
