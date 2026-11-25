export const MCP_LIBRARY_CATEGORIES = {
  developer: "Development", productivity: "Productivity", data: "Data & analytics", web: "Search & web",
  media: "Media & design", automation: "Automation", other: "Other"
} as const;
export type McpLibraryCategory = keyof typeof MCP_LIBRARY_CATEGORIES;

/** Public catalog metadata only; nothing here is an installed capability. */
export interface McpLibraryEntry {
  id: string;
  label: string;
  description: string;
  source: "official" | "docker" | "reviewed" | "reviewed+official" | "configured";
  sources?: Array<"official" | "docker" | "reviewed" | "configured">;
  configured?: boolean;
  category?: McpLibraryCategory;
  recommended?: boolean;
  registryNames: string[];
  version?: string;
  url?: string;
  transport: "http" | "stdio" | "other";
  packages: string[];
  documentationUrl?: string;
  canStage: boolean;
  review?: string;
}

export interface McpLibraryQuery {
  query?: string; offset?: number; refresh?: boolean; view?: "recommended" | "all"; category?: McpLibraryCategory;
}
export interface McpLibraryPage {
  entries: McpLibraryEntry[];
  total: number;
  nextOffset?: number;
  status: "syncing" | "ready" | "stale" | "unavailable";
  sourceStatuses?: { official: McpLibraryPage["status"]; docker: McpLibraryPage["status"] };
  categories?: Array<{ id: McpLibraryCategory; count: number }>;
  featured?: McpLibraryEntry[];
}
export interface McpLibrarySuggestions { suggestions: Array<{ entry: McpLibraryEntry; reason: string }> }
export type McpLibraryStageResult = { state: "staged" | "already-added"; serverId: string } | { state: "cancelled" };

export interface McpLibraryApi {
  searchLibrary(request: McpLibraryQuery): Promise<McpLibraryPage>;
  suggestLibrary(request: { query: string }): Promise<McpLibrarySuggestions>;
  stageLibrary(request: { id: string }): Promise<McpLibraryStageResult>;
}
