import { expect, it, vi } from "vitest";
import { OfficialMcpCatalog } from "../src/main/officialMcpCatalog";
import type { McpLibraryEntry } from "../src/shared/mcpLibrary";

const officialHost = "registry.modelcontextprotocol.io";
const dockerUrl = "https://desktop.docker.com/mcp/catalog/v3/catalog.json";
const officialKey = "io.modelcontextprotocol.registry/official";
const remote = (url: string, type = "streamable-http") => ({ type, url });
const listed = (name: string, fields: Record<string, unknown> = {}, state: Record<string, unknown> = {}) => ({
  server: { name, version: "1.0.0", description: "Publisher description", ...fields },
  _meta: { [officialKey]: { status: "active", isLatest: true, ...state } }
});
const registry = (servers: unknown[], nextCursor?: string) => Response.json({ servers, metadata: { count: servers.length, nextCursor } });
const docker = (entries: Record<string, unknown> = {}) => Response.json({ version: 3, registry: entries });

function controlledFetch(load: (url: URL) => Promise<Response> | Response, loadDocker: () => Promise<Response> | Response = docker) {
  return vi.fn<typeof fetch>(async (input, init) => {
    const url = new URL(String(input));
    expect(init).toMatchObject({ method: "GET", credentials: "omit", redirect: "error" });
    expect(new Headers(init?.headers).has("authorization")).toBe(false);
    if (url.href === dockerUrl) return loadDocker();
    expect(url.origin).toBe(`https://${officialHost}`);
    expect(url.pathname).toBe("/v0.1/servers");
    expect(url.searchParams.get("version")).toBe("latest");
    expect(url.searchParams.get("limit")).toBe("100");
    expect([...url.searchParams.keys()].every(key => ["version", "limit", "cursor"].includes(key))).toBe(true);
    return load(url);
  });
}

const until = async (catalog: OfficialMcpCatalog, status: string) => {
  await vi.waitFor(async () => expect((await catalog.page({})).status).toBe(status), { interval: 5, timeout: 2000 });
};

it("serves indexed rows before the last cursor and reaches a searchable full census", async () => {
  const cursor = "not a decoded cursor /:?&+%25";
  let complete!: (value: Response) => void;
  const second = new Promise<Response>(resolve => { complete = resolve; });
  const fetcher = controlledFetch(url => {
    if (url.searchParams.has("cursor")) {
      expect(url.searchParams.get("cursor")).toBe(cursor);
      return second;
    }
    return registry([listed("com.example/early", { title: "Early Result" })], cursor);
  });
  const catalog = new OfficialMcpCatalog(fetcher);
  try {
    const [first, parallel] = await Promise.all([catalog.page({}), catalog.page({ refresh: true })]);
    expect(first.status).toBe("syncing");
    expect(parallel.status).toBe("syncing");
    await vi.waitFor(async () => expect((await catalog.page({ query: "early" })).entries).toHaveLength(1));
    const early = (await catalog.entries()).find(entry => entry.registryNames.includes("com.example/early"));
    expect(early).toBeDefined();
    expect(await catalog.get(early!.id)).toEqual(early);
    expect((await catalog.page({ query: "com.example/late" })).total).toBe(0);
    complete(registry([
      listed("com.example/late", { title: "Late Result", description: "Cross-catalog phrase", packages: [
        { registryType: "npm", identifier: "@example/late-package", transport: { type: "stdio" } }
      ] }),
      ...Array.from({ length: 99 }, (_, i) => listed(`com.example/census-${i}`, { title: `Census entry ${i}` }))
    ]));
    await until(catalog, "ready");
    expect((await catalog.page({ query: "CROSS-CATALOG late-package" })).entries[0])
      .toMatchObject({ label: "Late Result", transport: "stdio", canStage: false });
    const page = await catalog.page({ query: "census entry" });
    expect(page.total).toBe(99);
    expect(page.nextOffset).toBe(page.entries.length);
    const next = await catalog.page({ query: "census entry", offset: page.nextOffset });
    expect(next.entries.some(entry => entry.id === page.entries[0]?.id)).toBe(false);
    expect(page.entries.length + next.entries.length).toBe(99);
    expect(fetcher).toHaveBeenCalledTimes(3);
  } finally { complete(registry([])); }
});

it("deduplicates versions and endpoint aliases without collapsing unrelated publishers or distinct endpoints", async () => {
  const fetcher = controlledFetch(() => registry([
    listed("com.notion/mcp", { title: "Notion Official", version: "2.1.0", description: "Registry copy", remotes: [
      remote("https://MCP.NOTION.COM:443/mcp/"), remote("https://mcp.notion.com/separate")
    ] }),
    listed("com.notion/mcp", { title: "Old Notion", version: "9.9.9", remotes: [remote("https://old.notion.com/mcp")] }, { isLatest: false }),
    listed("com.example/notion-alias", { title: "Notion alias", remotes: [remote("https://mcp.notion.com/mcp")] }),
    listed("com.example/unrelated", { title: "Notion Official", remotes: [remote("https://unrelated.example.org/mcp")] }),
    listed("com.example/first", { title: "Same Title" }),
    listed("com.other/second", { title: "Same Title" })
  ]));
  const catalog = new OfficialMcpCatalog(fetcher);
  await until(catalog, "ready");
  expect(await catalog.get("notion")).toMatchObject({
    id: "notion", label: "Notion Official", source: "reviewed+official",
    url: "https://mcp.notion.com/mcp", registryNames: ["com.example/notion-alias", "com.notion/mcp"],
    description: "Search and work with authorized Notion pages and databases.",
    documentationUrl: "https://developers.notion.com/guides/mcp/get-started-with-mcp",
    version: "2.1.0", canStage: true
  });
  expect((await catalog.page({ query: "notion alias" })).entries).toEqual([await catalog.get("notion")]);
  expect((await catalog.entries()).filter(row => row.url?.includes("notion.com/")).map(row => row.url).sort())
    .toEqual(["https://mcp.notion.com/mcp", "https://mcp.notion.com/separate"]);
  expect((await catalog.page({ query: "same title" })).total).toBe(2);
  expect((await catalog.page({ query: "unrelated.example.org" })).entries).toEqual([
    expect.objectContaining({ label: "Notion Official", source: "official", url: "https://unrelated.example.org/mcp" })
  ]);
});

it("never stages unsafe, templated, local, legacy, deprecated, or package-only registry listings", async () => {
  const prohibited = [
    "https://127.1/mcp", "https://[::ffff:127.0.0.1]/mcp", "https://mdns.local/mcp",
    "https://device.internal/mcp", "https://user:redact-this@example.com/mcp", "https://@example.com/mcp",
    "https://example.com/mcp?token=redact-this", "https://example.com/mcp#redact-this",
    "https://example.com/%7Btenant%7D/mcp", "https://example.com/%257Btenant%257D/mcp", "https://example.com/%00/mcp",
    "https://{tenant}.example.com/mcp", "http://example.com/mcp"
  ];
  const fetcher = controlledFetch(() => registry([
    ...prohibited.map((url, i) => listed(`com.example/blocked-${i}`, { remotes: [
      { ...remote(url), headers: [{ name: "authorization", value: "redact-this" }] }
    ] })),
    listed("com.example/legacy", { remotes: [remote("https://legacy.example.com/sse", "sse")] }),
    listed("com.example/deprecated", { remotes: [remote("https://deprecated.example.com/mcp")] }, { status: "deprecated" }),
    listed("com.example/package-only", { packages: [
      { registryType: "npm", identifier: "@example/safe-name", transport: { type: "stdio" },
        runtimeHint: "npx", runtimeArguments: [{ value: "redact-this" }], environmentVariables: [{ value: "redact-this" }] }
    ] }),
    listed("com.example/allowed", { websiteUrl: "javascript:alert(1)", remotes: [
      { ...remote("https://public.example.com/mcp"), headers: [{ name: "authorization", value: "redact-this" }] }
    ] })
  ]));
  const catalog = new OfficialMcpCatalog(fetcher);
  await until(catalog, "ready");
  const entries = (await catalog.entries()).filter(entry => entry.source === "official");
  expect(entries.filter(entry => entry.canStage)).toEqual([expect.objectContaining({
    url: "https://public.example.com/mcp", transport: "http", canStage: true
  })]);
  expect(entries.filter(entry => entry.registryNames[0]?.startsWith("com.example/blocked")).every(entry => !entry.url))
    .toBe(true);
  expect(entries.find(entry => entry.registryNames.includes("com.example/package-only"))).toMatchObject({
    transport: "stdio", packages: ["npm: @example/safe-name"], canStage: false
  });
  expect(JSON.stringify(entries)).not.toMatch(/redact-this|javascript:|runtimeArguments|environmentVariables/);
  expect(fetcher).toHaveBeenCalledTimes(2);
});

it("aborts a repeated cursor and keeps only the last complete snapshot until its stale bound", async () => {
  let fail = false;
  const clock = vi.spyOn(Date, "now");
  try {
    const fetcher = controlledFetch(() => {
      if (!fail) return registry([listed("org.example/last-complete", { title: "Last complete" })]);
      return registry([listed("org.example/partial-new", { title: "Incomplete replacement" })], "repeating-cursor");
    }, () => fail ? new Response(null, { status: 503 }) : docker());
    const catalog = new OfficialMcpCatalog(fetcher);
    await until(catalog, "ready");
    fail = true;
    expect((await catalog.page({ refresh: true })).status).toBe("syncing");
    await until(catalog, "stale");
    expect((await catalog.page({ query: "last complete" })).total).toBe(1);
    expect((await catalog.page({ query: "partial-new" })).total).toBe(0);
    expect(fetcher).toHaveBeenCalledTimes(5);
    clock.mockReturnValue(Date.now() + 3 * 24 * 60 * 60 * 1000);
    await until(catalog, "unavailable");
    expect((await catalog.page({ query: "last complete" })).total).toBe(0);
    expect((await catalog.page({ query: "GitHub read-only" })).entries).toEqual([
      expect.objectContaining({ id: "github-readonly", source: "reviewed" })
    ]);
  } finally { clock.mockRestore(); }
});

it("enumerates the Docker library, de-duplicates exact remote and repository matches, and never installs an image", async () => {
  const fetcher = controlledFetch(() => registry([
    listed("com.example/acme", { title: "Acme Official", remotes: [remote("https://acme.example.com/mcp")] }),
    listed("com.example/local", { title: "Acme Tool", repository: {
      url: "https://github.com/Acme/tooling", source: "github", subfolder: "servers/local"
    } })
  ]), () => docker({
    "acme-remote": { title: "Acme via Docker", type: "remote", remote: {
      transport_type: "streamable-http", url: "https://acme.example.com/mcp/", headers: { Authorization: "redact-this" }
    } },
    "acme-local": { title: "Acme in Docker", type: "server", image: "mcp/local@sha256:abcdef",
      source: "https://github.com/acme/tooling/tree/1234567/servers/local",
      secrets: [{ name: "redact-this" }], command: ["redact-this"] },
    "similar-name": { title: "Acme Tool", type: "server", image: "mcp/unrelated",
      source: "https://github.com/acme/tooling/tree/1234567/servers/different" },
    standalone: { title: "Docker-only remote", type: "remote", remote: {
      transport_type: "streamable-http", url: "https://docker-only.example.net/mcp"
    } }
  }));
  const catalog = new OfficialMcpCatalog(fetcher);
  await until(catalog, "ready");
  expect((await catalog.page({ query: "acme via docker" })).entries).toEqual([expect.objectContaining({
    label: "Acme Official", registryNames: expect.arrayContaining(["com.example/acme", "docker/acme-remote"]),
    source: "official", sources: ["official", "docker"], canStage: true
  })]);
  expect((await catalog.page({ query: "docker/acme-local" })).entries).toEqual([expect.objectContaining({
    label: "Acme Tool", registryNames: expect.arrayContaining(["com.example/local", "docker/acme-local"]),
    packages: ["oci: mcp/local@sha256:abcdef"], canStage: false
  })]);
  expect((await catalog.page({ query: "acme tool" })).total).toBe(2);
  expect((await catalog.page({ query: "Docker-only remote" })).entries).toEqual([
    expect.objectContaining({ source: "docker", canStage: true })
  ]);
  expect(JSON.stringify(await catalog.entries())).not.toContain("redact-this");
  expect(fetcher).toHaveBeenCalledTimes(2);
});

it("marks existing endpoints without letting configured device data into the public helper index", async () => {
  const catalog = new OfficialMcpCatalog(controlledFetch(() => registry([
    listed("com.example/catalogued", { title: "Catalog title", remotes: [
      remote("https://catalog.example.org/mcp")
    ] })
  ])));
  const configured: Array<McpLibraryEntry & { command: string }> = [
    { id: "configured:match", label: "Existing custom name", description: "", source: "configured",
      url: "https://CATALOG.example.org:443/mcp/", transport: "http", registryNames: [], packages: [], canStage: false,
      command: "do-not-disclose" },
    { id: "configured:unique", label: "Existing \u202e unique", description: "", source: "configured",
      url: "https://example.org/mcp?token=do-not-disclose", transport: "http", registryNames: [], packages: [], canStage: false,
      command: "do-not-disclose" }
  ];
  await until(catalog, "ready");
  const publicEntry = (await catalog.page({ query: "Catalog title" })).entries[0]!;
  const matched = await catalog.page({ query: "Existing custom name" }, configured);
  expect(matched.entries).toEqual([expect.objectContaining({
    id: publicEntry.id, label: "Catalog title", source: "official", sources: ["official", "configured"], configured: true, canStage: false
  })]);
  const unique = await catalog.page({ query: "Existing unique" }, configured);
  expect(unique.entries).toEqual([expect.objectContaining({ id: "configured:unique", label: "Existing unique", configured: true, canStage: false })]);
  expect(JSON.stringify(unique.entries)).not.toContain("do-not-disclose");
  expect(await catalog.get(publicEntry.id)).toMatchObject({ canStage: true, sources: ["official"] });
  expect((await catalog.entries()).some(entry => entry.id.startsWith("configured:"))).toBe(false);
});

it("keeps recommended and featured results curated without trimming the all-server catalog", async () => {
  const catalog = new OfficialMcpCatalog(controlledFetch(() => registry([
    listed("com.example/unreviewed", { title: "Unreviewed code server", remotes: [
      remote("https://unreviewed.example.org/mcp")
    ] })
  ])));
  await until(catalog, "ready");
  const picks = await catalog.page({ view: "recommended" });
  expect(picks.entries.every(entry => entry.recommended && entry.sources?.includes("reviewed"))).toBe(true);
  expect(picks.featured?.map(entry => entry.id)).toEqual(["github", "notion", "linear", "context7"]);
  expect((await catalog.page({ view: "recommended", query: "com.example/unreviewed" })).total).toBe(0);
  expect((await catalog.page({ view: "all", query: "com.example/unreviewed" })).total).toBe(1);
  expect((await catalog.page({ view: "recommended", category: "productivity" })).featured?.map(entry => entry.id))
    .toEqual(["notion", "linear"]);
});

it("counts taxonomy facets within the requested search and view before applying the selected category", async () => {
  const catalog = new OfficialMcpCatalog(controlledFetch(() => registry([
    listed("io.github.example/observatory-db", { title: "Observatory suite", description: "Query a SQL database." }),
    listed("com.example/observatory-calendar", { title: "Observatory suite", description: "Manage calendar events." }),
    listed("com.example/unclassified", { title: "Observatory suite", description: "A publisher listing." })
  ]), () => docker({
    "observatory-media": { title: "Observatory suite", type: "server", image: "mcp/observatory",
      metadata: { category: "video" } }
  })));
  await until(catalog, "ready");
  const page = await catalog.page({ view: "all", query: "Observatory suite", category: "data" });
  expect(page.total).toBe(1);
  expect(page.entries).toEqual([expect.objectContaining({ category: "data", registryNames: ["io.github.example/observatory-db"] })]);
  expect(page.categories).toEqual(expect.arrayContaining([
    { id: "data", count: 1 }, { id: "productivity", count: 1 }, { id: "media", count: 1 }, { id: "other", count: 1 }
  ]));
  const recommended = await catalog.page({ view: "recommended", query: "Observatory suite", category: "data" });
  expect(recommended.total).toBe(0);
  expect(recommended.categories?.every(facet => facet.count === 0)).toBe(true);
});
