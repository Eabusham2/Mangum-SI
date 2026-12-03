import { setImmediate } from "node:timers/promises";
import { afterEach, expect, it, vi } from "vitest";
import { OfficialMcpCatalog } from "../src/main/officialMcpCatalog";

afterEach(() => { vi.restoreAllMocks(); });

function page(name: string | null, nextCursor?: string) {
  return Response.json({ servers: name ? [{ server: { name: "io.fixture/" + name } }] : [], metadata: { nextCursor } });
}

function registry(serve: (cursor: string | null, signal: AbortSignal) => Response) {
  const cursors: (string | null)[] = [];
  const catalog = new OfficialMcpCatalog(async (input, init) => {
    const url = new URL(String(input));
    if (url.hostname === "desktop.docker.com") return Response.json({ registry: {} });
    if (url.hostname !== "registry.modelcontextprotocol.io") throw new Error("Unexpected fixture URL");
    const cursor = url.searchParams.get("cursor");
    cursors.push(cursor);
    return serve(cursor, init!.signal!);
  });
  const read = () => catalog.page({ query: "io.fixture/" });
  return { catalog, cursors, read };
}

function clock() {
  let now = Date.now();
  vi.spyOn(Date, "now").mockImplementation(() => now);
  return (ms: number) => { now += ms; };
}

it("keeps the library polling if the first registry page is temporarily unavailable", async () => {
  const advance = clock();
  let online = false;
  const { read, cursors } = registry(() => online ? page("first") : new Response(null, { status: 503 }));
  await read(); await setImmediate();
  expect((await read()).sourceStatuses?.official).toBe("syncing");
  online = true; advance(60_001);
  await read(); await setImmediate();
  expect((await read()).sourceStatuses?.official).toBe("ready");
  expect(cursors).toEqual([null, null]);
});

it("keeps a cold catalog searchable and automatically resumes at its last accepted cursor after an outage", async () => {
  const advance = clock();
  let online = false;
  const { read, cursors } = registry(cursor => cursor === null ? page("first", "next token") :
    online ? page("second") : new Response(null, { status: 503 }));
  await read(); await setImmediate();
  const partial = await read();
  expect(partial.entries.map(row => row.label)).toEqual(["io.fixture/first"]);
  expect(partial.sourceStatuses?.official).toBe("syncing"); // keeps the open library polling
  expect(cursors).toEqual([null, "next token"]);

  online = true;
  advance(60_001);
  await read(); await setImmediate();
  const complete = await read();
  expect(complete.sourceStatuses?.official).toBe("ready");
  expect(complete.entries.map(row => row.label)).toEqual(["io.fixture/first", "io.fixture/second"]);
  expect(cursors).toEqual([null, "next token", "next token"]);
});

it("serves the last complete snapshot until the replacement has reached its final page", async () => {
  const advance = clock();
  let refreshing = false, online = false;
  const { catalog, read, cursors } = registry(cursor => {
    if (!refreshing) return page("old");
    if (cursor === null) return page("new-first", "tail");
    if (!online) throw new TypeError("Connection interrupted");
    return page("new-last");
  });
  await read(); await setImmediate();
  expect((await read()).entries.map(row => row.label)).toEqual(["io.fixture/old"]);
  refreshing = true;
  await catalog.page({ refresh: true }); await setImmediate();
  expect((await read()).entries.map(row => row.label)).toEqual(["io.fixture/old"]);
  // A persistently offline cursor must stop automatic retries, but it is still valid to resume explicitly.
  for (let i = 0; i < 5; i++) { advance(60_001); await read(); await setImmediate(); }
  const stalled = await read();
  expect(stalled.sourceStatuses?.official).toBe("stale");
  expect(stalled.entries.map(row => row.label)).toEqual(["io.fixture/old"]);
  const attempts = cursors.length;
  advance(60_001); await read(); await setImmediate();
  expect(cursors).toHaveLength(attempts);
  online = true;
  await catalog.page({ refresh: true }); await setImmediate();
  const complete = await read();
  expect(complete.sourceStatuses?.official).toBe("ready");
  expect(complete.entries.map(row => row.label)).toEqual(["io.fixture/new-first", "io.fixture/new-last"]);
  expect(cursors.filter(cursor => cursor === null)).toHaveLength(2);
});

it("does not restart an invalid cursor cycle on each polling interval", async () => {
  const advance = clock();
  let online = false, repaired = false;
  const { read, catalog, cursors } = registry(cursor => {
    if (repaired) return page("repaired");
    if (cursor === null) return page("first", "a");
    if (cursor === "a") return page("second", "b");
    return online ? page("invalid", "a") : new Response(null, { status: 429 });
  });
  await read(); await setImmediate();
  online = true; advance(60_001);
  await read(); await setImmediate();
  const stopped = await read();
  expect(stopped.sourceStatuses?.official).toBe("unavailable");
  expect(stopped.entries).toEqual([]);
  advance(60_001); await read(); await setImmediate();
  expect(cursors).toEqual([null, "a", "b", "b"]);
  repaired = true;
  await catalog.page({ refresh: true }); await setImmediate();
  expect(cursors.at(-1)).toBeNull();
  expect((await read()).entries.map(row => row.label)).toEqual(["io.fixture/repaired"]);
});

it("enforces the page cap over the entire census, including before a resumed attempt", async () => {
  const advance = clock();
  let paused = true;
  const { read, cursors } = registry(cursor => {
    const index = Number(cursor ?? "0");
    if (index === 900 && paused) return new Response(null, { status: 503 });
    return page(null, String(index + 1));
  });
  await read(); await setImmediate();
  paused = false; advance(60_001);
  await read(); await setImmediate();
  expect((await read()).sourceStatuses?.official).toBe("unavailable");
  expect(cursors).toHaveLength(1_801); // 1,800 pages plus the interrupted request
  expect(cursors.at(-1)).toBe("1799");
  advance(60_001); await read(); await setImmediate();
  expect(cursors).toHaveLength(1_801);
});
