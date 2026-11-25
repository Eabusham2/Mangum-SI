import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { IPC } from "../shared/ipc";
import { MCP_LIBRARY_CATEGORIES, type McpLibraryCategory, type McpLibraryEntry, type McpLibraryPage,
  type McpLibraryQuery, type McpLibraryStageResult, type McpLibrarySuggestions } from "../shared/mcpLibrary";

function record(input: unknown, keys: string[]): Record<string, unknown> {
  if (!input || typeof input !== "object" || Array.isArray(input) || Object.keys(input).some(key => !keys.includes(key))) {
    throw new Error("Invalid MCP Library request.");
  }
  return input as Record<string, unknown>;
}

function searchText(value: unknown): string {
  if (typeof value !== "string" || value.length > 512 || /[\x00-\x08\x0b-\x1f\x7f]/.test(value)) throw new Error("Enter a short MCP search (up to 512 characters).");
  return value.trim();
}

/** Desktop-local browsing and staging; no remote-host delegate or model tool. */
export function registerMcpLibraryIpc(options: {
  ipc: Pick<IpcMain, "handle" | "removeHandler">;
  requireTrustedSender(event: IpcMainInvokeEvent): void;
  page(query: McpLibraryQuery): Promise<McpLibraryPage>;
  entry(id: string): Promise<McpLibraryEntry | undefined>;
  suggest(query: string, signal: AbortSignal): Promise<McpLibrarySuggestions>;
  confirm(entry: McpLibraryEntry, event: IpcMainInvokeEvent): Promise<boolean>;
  stage(entry: McpLibraryEntry, requireCurrent: () => Promise<void>): Promise<McpLibraryStageResult>;
}): () => void {
  const lifetime = new AbortController();
  const ipc = IPC.mcpLibrary;
  let finding = false;
  let staging = false;
  const handlers = {
    [ipc.search]: (_event: IpcMainInvokeEvent, input: unknown) => {
      const { query, offset, refresh, view, category } = record(input, ["query", "offset", "refresh", "view", "category"]);
      if (offset !== undefined && (typeof offset !== "number" || !Number.isSafeInteger(offset) || offset < 0 || offset > 1_000_000) ||
          refresh !== undefined && typeof refresh !== "boolean" || view !== undefined && view !== "recommended" && view !== "all" ||
          category !== undefined && (typeof category !== "string" || !Object.hasOwn(MCP_LIBRARY_CATEGORIES, category))) throw new Error("Invalid MCP Library page.");
      return options.page({ ...(query !== undefined ? { query: searchText(query) } : {}),
        ...(offset !== undefined ? { offset } : {}), ...(refresh !== undefined ? { refresh } : {}),
        ...(view !== undefined ? { view } : {}), ...(category !== undefined ? { category: category as McpLibraryCategory } : {}) });
    },
    [ipc.suggest]: async (event: IpcMainInvokeEvent, input: unknown) => {
      const query = searchText(record(input, ["query"]).query);
      if (!query) throw new Error("Describe the MCP server you want to find.");
      if (finding) throw new Error("The helper is already finding MCP servers. Wait for it before trying again.");
      finding = true;
      const window = new AbortController();
      const onDestroyed = () => window.abort(new Error("The MCP Library window closed."));
      event.sender.once("destroyed", onDestroyed);
      try { return await options.suggest(query, AbortSignal.any([window.signal, lifetime.signal, AbortSignal.timeout(60_000)])); }
      finally { event.sender.removeListener("destroyed", onDestroyed); finding = false; }
    },
    [ipc.stage]: async (event: IpcMainInvokeEvent, input: unknown): Promise<McpLibraryStageResult> => {
      const { id } = record(input, ["id"]);
      if (typeof id !== "string" || /^[\w:-]{1,160}$/.exec(id)?.[0] !== id) throw new Error("Choose a server from the MCP Library.");
      if (staging) throw new Error("Finish the current MCP review first.");
      staging = true;
      const requireCurrent = async () => { lifetime.signal.throwIfAborted(); options.requireTrustedSender(event); };
      try {
        const entry = await options.entry(id);
        if (!entry?.canStage || entry.transport !== "http" || !entry.url) throw new Error("This listing has no public HTTPS connection Omni can add from the library.");
        await requireCurrent();
        if (!await options.confirm(entry, event)) return { state: "cancelled" };
        await requireCurrent();
        const current = await options.entry(id);
        if (!current?.canStage || current.transport !== entry.transport || current.url !== entry.url) {
          throw new Error("The reviewed MCP listing changed. Review the latest entry before adding it.");
        }
        return options.stage(entry, requireCurrent);
      } finally { staging = false; }
    }
  };
  for (const [channel, handle] of Object.entries(handlers)) options.ipc.handle(channel, (event, ...args: unknown[]) => {
    lifetime.signal.throwIfAborted();
    options.requireTrustedSender(event);
    if (args.length !== 1) throw new Error("Invalid MCP Library request.");
    return handle(event, args[0]);
  });
  return () => { lifetime.abort(); for (const channel of Object.keys(handlers)) options.ipc.removeHandler(channel); };
}
