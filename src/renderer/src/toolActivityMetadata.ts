import type { OmniApi } from "../../shared/types";
import type { ToolDescription } from "../../shared/toolDescriptions";
import type { ToolIcon } from "../../shared/toolIcons";

/** Small UI projection only: no schemas are retained in conversation state. */
export type ToolActivityDescription = Pick<ToolDescription, "id" | "label"> & {
  actionTitles?: Record<string, string>;
  icon?: ToolIcon;
  actionIcons?: Record<string, ToolIcon>;
};

/** One observer per workspace, not an IPC lookup for every historical card.
 * Registry changes coalesce; late replies cannot update another brain/view.
 * Failed metadata lookups leave normal humanized action labels available.
 */
export function observeToolActivityDescriptions(api: OmniApi | undefined, brainId: string,
  onDescriptions: (descriptions: ReadonlyMap<string, ToolActivityDescription>) => void): () => void {
  if (!api?.tool?.descriptions) return () => undefined;
  let active = true, refreshing = false, queued = false;
  let known = new Set<string>();
  const requestedUnknown = new Set<string>();
  const refresh = async () => {
    queued = true;
    if (refreshing) return;
    refreshing = true;
    do {
      queued = false;
      try {
        const page = await api.tool.descriptions(brainId);
        if (!active || page.brainId !== brainId) continue;
        const descriptions = new Map(page.tools.map(tool => [tool.id, {
          id: tool.id, label: tool.label,
          ...(tool.actionTitles ? { actionTitles: tool.actionTitles } : {}),
          ...(tool.icon ? { icon: tool.icon } : {}),
          ...(tool.actionIcons ? { actionIcons: tool.actionIcons } : {})
        }]));
        known = new Set(descriptions.keys());
        onDescriptions(descriptions);
      } catch { /* Labels must never block a reply, grant access, or raise a toast. */ }
    } while (active && queued);
    refreshing = false;
  };
  const subscriptions = [
    api.pluginRuntime?.onEvent?.(event => {
      if (active && event.brainId === brainId && event.kind === "tools") void refresh();
    }),
    api.plugins?.onEvent?.(event => {
      if (active && event.type !== "semantic-learning" && (!event.brainId || event.brainId === brainId)) void refresh();
    }),
    api.mcp?.onCapabilityEvent?.(event => {
      if (active && event.brainId === brainId && ["tools-list-changed", "connection-ready"].includes(event.kind)) void refresh();
    }),
    api.chat?.onAction?.(event => {
      const id = event.action.toolId;
      if (!active || event.brainId !== brainId || !id || known.has(id) || requestedUnknown.has(id)) return;
      requestedUnknown.add(id);
      void refresh();
    })
  ];
  void refresh();
  return () => { active = false; for (const unsubscribe of subscriptions) unsubscribe?.(); };
}
