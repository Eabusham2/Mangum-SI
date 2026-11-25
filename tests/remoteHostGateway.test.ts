/** Real loopback HTTP, inert callbacks and fixture-owned bytes only. No Studio, engine, model or external host starts. */
import { createHash, randomUUID } from "node:crypto";
import { mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { RemoteHostGateway, REMOTE_HOST_DIALOG_CHANNEL, REMOTE_HOST_DOWNLOAD_CHANNEL, REMOTE_HOST_GAP_CHANNEL } from "../src/main/remoteHostGateway";
import { IPC } from "../src/shared/ipc";
import type { RemoteHostEvent, RemoteHostHealth, RemoteHostReply } from "../src/shared/remoteHosting";
import { RemoteHostClient } from "../src/main/remoteHostClient";

const roots: string[] = [], gateways: RemoteHostGateway[] = [], readers: ReadableStreamDefaultReader<Uint8Array>[] = [];
const clients: RemoteHostClient[] = [];
const TOKEN = "fixture-only-authentication-token-0123456789";
const HEALTH: RemoteHostHealth = { format: "omni-full-host", version: 1, protocolVersion: 1, appVersion: "2.0.0", hostName: "inert fixture", capabilities: ["full-studio-backend"] };
afterEach(async () => { for (const client of clients.splice(0)) client.close(); for (const reader of readers.splice(0)) await reader.cancel().catch(() => undefined); for (const gateway of gateways.splice(0)) await gateway.close(); for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(done => { resolve = done; }); return { promise, resolve }; }
async function fixture(extra: Partial<ConstructorParameters<typeof RemoteHostGateway>[0]> = {}) {
  const root = await mkdtemp(join(tmpdir(), "omni-full-host-fixture-")); roots.push(root);
  const invoke = vi.fn(async (_channel: string, args: unknown[], _client: string, _request: string): Promise<unknown> => ({ echoed: args }));
  const protocol = vi.fn(async (_request: Request) => new Response("fixture media", { headers: { "Content-Type": "image/png" } })), checkDisk = vi.fn(async (_path: string, _bytes: number): Promise<void> => undefined);
  const options = { token: TOKEN, temporaryRoot: root, metadata: HEALTH, invoke, protocol, checkDisk, ...extra };
  const gateway = new RemoteHostGateway(options); gateways.push(gateway); const address = await gateway.start(), base = `http://${address.host}:${address.port}`;
  const post = (path: string, value: unknown, additional: RequestInit = {}) => fetch(`${base}${path}`, { method: "POST", headers: { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" }, body: JSON.stringify(value), ...additional });
  const call = (requestId: string, args: unknown[] = [], channel: string = IPC.brain.list, clientId = "client-a") => post("/v1/call", { clientId, requestId, channel, args });
  const events = async (clientId = "client-a", after: number | "latest" = 0) => {
    const response = await fetch(`${base}/v1/events?clientId=${clientId}&after=${after}`, { headers: { Authorization: `Bearer ${TOKEN}` } }); expect(response.status).toBe(200);
    const reader = response.body!.getReader(); readers.push(reader); let text = ""; const decoder = new TextDecoder();
    return { reader, cursor: response.headers.get("x-omni-event-cursor"), next: async (): Promise<RemoteHostEvent> => { for (;;) { const end = text.indexOf("\n"); if (end >= 0) { const line = text.slice(0, end); text = text.slice(end + 1); return JSON.parse(line) as RemoteHostEvent; } const value = await reader.read(); if (value.done) throw new Error("Event stream ended before the next fixture event"); text += decoder.decode(value.value, { stream: true }); } } };
  };
  const upload = (name: string, body: string, suffix = "", client = "client-a") => fetch(`${base}/v1/upload?clientId=${client}&name=${encodeURIComponent(name)}${suffix}`, { method: "POST", headers: { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/octet-stream", "Content-Length": String(Buffer.byteLength(body)) }, body });
  return { gateway, options, root, address, base, invoke, protocol, checkDisk, post, call, events, upload };
}

describe("full Studio server gateway boundaries", () => {
  it("binds only loopback and authenticates health, ordinary calls and browser-origin rejection", async () => {
    expect(() => new RemoteHostGateway({ token: "short", temporaryRoot: "/unused", metadata: HEALTH, invoke: async () => undefined, protocol: async () => new Response() })).toThrow(/32/);
    const f = await fixture(); expect(f.address.host).toBe("127.0.0.1"); expect(f.address.port).toBeGreaterThan(0);
    expect((await fetch(`${f.base}/v1/health`)).status).toBe(401);
    expect((await fetch(`${f.base}/v1/health`, { headers: { Authorization: "Bearer wrong" } })).status).toBe(401);
    expect(await (await fetch(`${f.base}/v1/health`, { headers: { Authorization: `Bearer ${TOKEN}` } })).json()).toEqual(HEALTH);
    expect((await fetch(`${f.base}/v1/health`, { headers: { Authorization: `Bearer ${TOKEN}`, Origin: "https://example.invalid" } })).status).toBe(403);
    for (const channel of [IPC.window.close, IPC.remoteHosting.invoke, IPC.location.request, "main:arbitrary-method"]) expect((await f.call(randomUUID(), [], channel)).status).toBe(403);
    expect((await f.call("read-work-status", [], IPC.window.workStatus)).status).toBe(200); expect(f.invoke).toHaveBeenCalledOnce();
  });
  it("coalesces pending identical requests before awaited admission and rejects identity operand changes", async () => {
    const f = await fixture(), admission = deferred<void>(), invoked = deferred<void>(), result = deferred<unknown>();
    f.checkDisk.mockImplementationOnce(async () => admission.promise);
    f.invoke.mockImplementation(async () => { invoked.resolve(); return result.promise; });
    const first = f.call("same", [{ x: 1 }]); await vi.waitFor(() => expect(f.checkDisk).toHaveBeenCalledTimes(2));
    const second = f.call("same", [{ x: 1 }]); expect((await f.call("same", [{ x: 2 }])).status).toBe(409);
    admission.resolve(); await invoked.promise; result.resolve({ committed: "inert callback" });
    const results = await Promise.all([first, second]); for (const response of results) expect(await response.json()).toEqual({ ok: true, value: { committed: "inert callback" } });
    expect(await (await f.call("same", [{ x: 1 }])).json()).toEqual({ ok: true, value: { committed: "inert callback" } }); expect(f.invoke).toHaveBeenCalledOnce();
  });
  it("retains identity tombstones across reply eviction and restart instead of reexecuting effects", async () => {
    const f = await fixture({ maxReceipts: 1 });
    await (await f.call("old")).json(); await (await f.call("retained")).json();
    expect(await (await f.call("old")).json()).toMatchObject({ ok: false, error: expect.stringMatching(/expired/) }); expect(f.invoke).toHaveBeenCalledTimes(2);
    await f.gateway.close();
    const restarted = new RemoteHostGateway(f.options); gateways.push(restarted); const endpoint = await restarted.start();
    const repeated = await fetch(`http://${endpoint.host}:${endpoint.port}/v1/call`, { method: "POST", headers: { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" }, body: JSON.stringify({ clientId: "client-a", requestId: "old", channel: IPC.brain.list, args: [] }) });
    expect(await repeated.json()).toMatchObject({ ok: false, error: expect.stringMatching(/will not be repeated/) }); expect(f.invoke).toHaveBeenCalledTimes(2);
  });
  it("does not cancel a dispatched operation or repeat it after a receiver loses its reply", async () => {
    const f = await fixture(), entered = deferred<void>(), finish = deferred<unknown>(), abort = new AbortController();
    f.invoke.mockImplementation(async () => { entered.resolve(); return finish.promise; });
    const lost = f.post("/v1/call", { clientId: "client-a", requestId: "lost", channel: IPC.brain.create, args: [] }, { signal: abort.signal }).catch(() => undefined);
    await entered.promise; abort.abort(); await lost; finish.resolve({ saved: "source-only fixture" });
    expect(await (await f.call("lost", [], IPC.brain.create)).json()).toEqual({ ok: true, value: { saved: "source-only fixture" } }); expect(f.invoke).toHaveBeenCalledOnce();
  });
  it("keeps void IPC replies undefined, bounds JSON/results and does not leak bearer values through errors", async () => {
    const f = await fixture({ maxBodyBytes: 1024, maxResultBytes: 1024 });
    f.invoke.mockResolvedValueOnce(undefined); expect(await (await f.call("void")).json()).toEqual({ ok: true });
    f.invoke.mockRejectedValueOnce(new Error(`Untrusted message included ${TOKEN} and Bearer ${TOKEN}\n at private stack`));
    const failure = JSON.stringify(await (await f.call("failure")).json()); expect(failure).not.toContain(TOKEN); expect(failure).toContain("[credential]");
    expect((await f.call("oversized", ["x".repeat(2048)])).status).toBe(413);
    f.invoke.mockResolvedValueOnce("x".repeat(2048)); expect(await (await f.call("large-result")).json()).toMatchObject({ ok: false, error: expect.stringMatching(/may have completed/) });
    expect(await (await f.call("large-result")).json()).toMatchObject({ ok: false }); expect(f.invoke).toHaveBeenCalledTimes(3);
  });
  it("replays bounded sequenced events, scopes dialogs to their client and explicitly reports gaps", async () => {
    const f = await fixture(), a = await f.events(), b = await f.events("client-b");
    f.gateway.publish(IPC.chat.streamEvent, [{ token: "first" }]); f.gateway.publish(REMOTE_HOST_DIALOG_CHANNEL, [{ clientId: "client-a", dialogId: randomUUID() }]); f.gateway.publish(IPC.chat.streamEvent, [{ token: "third" }]);
    expect((await a.next()).sequence).toBe(1); expect((await a.next()).channel).toBe(REMOTE_HOST_DIALOG_CHANNEL); expect((await a.next()).sequence).toBe(3);
    expect((await b.next()).sequence).toBe(1); expect((await b.next()).sequence).toBe(3);
    const resumed = await f.events("client-a", 1); expect((await resumed.next()).sequence).toBe(2); expect((await resumed.next()).sequence).toBe(3);
    const bounded = await fixture({ maxReplayBytes: 256 });
    for (let i = 0; i < 8; i++) bounded.gateway.publish(IPC.chat.streamEvent, [{ text: "x".repeat(90), i }]);
    expect((await (await bounded.events()).next()).channel).toBe(REMOTE_HOST_GAP_CHANNEL);
  });
  it("starts a fresh connection at its current cursor after old replay expired while explicit stale resumes still fail", async () => {
    const f = await fixture({ maxReplayBytes: 256 });
    for (let i = 0; i < 8; i++) f.gateway.publish(IPC.chat.streamEvent, [{ text: "x".repeat(90), i }]);
    const fresh = await f.events("fresh-client", "latest"); expect(fresh.cursor).toBe("8");
    f.gateway.publish(IPC.chat.streamEvent, [{ text: "new after ready" }]);
    expect(await fresh.next()).toMatchObject({ sequence: 9, channel: IPC.chat.streamEvent, args: [{ text: "new after ready" }] });
    expect((await (await f.events("resume-client", 0)).next()).channel).toBe(REMOTE_HOST_GAP_CHANNEL);
  });
  it("streams replay through backpressure even when total retained history exceeds the live receiver queue", async () => {
    const f = await fixture({ maxReplayBytes: 8192, maxSubscriberBytes: 256 });
    for (let i = 0; i < 12; i++) f.gateway.publish(IPC.chat.streamEvent, [{ text: "fixture".repeat(20), i }]);
    const replay = await f.events();
    for (let i = 0; i < 12; i++) expect((await replay.next()).sequence).toBe(i + 1);
  });
  it("proxies only registered protocol reads with range semantics and stripped connection/cookie headers", async () => {
    const f = await fixture(); f.protocol.mockImplementation(async request => new Response(new Uint8Array([1, 2, 3]), { status: 206, headers: { "Content-Type": "image/png", "Content-Range": "bytes 0-2/3", "Set-Cookie": "must-not-forward=1" } }));
    const media = await f.post("/v1/protocol", { url: "omni-media://owned/fixture", method: "GET", headers: { Range: "bytes=0-2" } });
    expect(media.status).toBe(206); expect([...new Uint8Array(await media.arrayBuffer())]).toEqual([1, 2, 3]); expect(media.headers.get("set-cookie")).toBeNull(); expect(f.protocol.mock.calls[0]![0].headers.get("range")).toBe("bytes=0-2");
    for (const url of ["file:///etc/passwd", "https://example.invalid/", "http://127.0.0.1/"]) expect((await f.post("/v1/protocol", { url })).status).toBe(403);
    for (const header of ["Authorization", "Cookie", "User-Agent", "Sec-Fetch-Mode", "Accept-Language", "Referer"])
      expect((await f.post("/v1/protocol", { url: "omni-media://owned/fixture", headers: { [header]: "not-permitted" } })).status).toBe(400);
    expect(f.protocol).toHaveBeenCalledOnce();
  });
  it("uses request-local dialogs and accepts only fully uploaded owned input IDs", async () => {
    const f = await fixture(), events = await f.events(); expect(f.gateway.hasDialogContext()).toBe(false);
    await expect(f.gateway.dialog("open", {})).rejects.toThrow(/exact active client/);
    f.invoke.mockImplementation(async () => { expect(f.gateway.hasDialogContext()).toBe(true); const result = await f.gateway.dialog("open", { properties: ["openFile"] }) as { filePaths: string[] }; return readFile(result.filePaths[0]!, "utf8"); });
    const call = f.call("choose-input"), event = await events.next(), dialog = event.args[0] as { dialogId: string };
    expect(event.channel).toBe(REMOTE_HOST_DIALOG_CHANNEL);
    const upload = await (await f.upload("sample.txt", "complete fixture bytes")).json() as { uploadId: string; path: string; bytes: number };
    expect((await f.post("/v1/dialog/reply", { clientId: "client-b", dialogId: dialog.dialogId, result: { canceled: false, uploads: [upload.uploadId] } })).status).toBe(404);
    expect((await f.post("/v1/dialog/reply", { clientId: "client-a", dialogId: dialog.dialogId, result: { canceled: false, filePaths: ["/etc/passwd"] } })).status).toBe(400);
    expect((await f.post("/v1/dialog/reply", { clientId: "client-a", dialogId: dialog.dialogId, result: { canceled: false, uploads: [upload.uploadId] } })).status).toBe(200);
    expect(await (await call).json()).toEqual({ ok: true, value: "complete fixture bytes" });
    await f.gateway.close(); expect(await readFile(upload.path, "utf8")).toBe("complete fixture bytes");
  });
  it("retains selected folder hierarchy and blocks traversal, duplicates and unfinalized directory inputs", async () => {
    const f = await fixture(), events = await f.events(), groupId = randomUUID();
    f.invoke.mockImplementation(async () => { const result = await f.gateway.dialog("open", { properties: ["openDirectory"] }) as { filePaths: string[] }; return readFile(join(result.filePaths[0]!, "nested", "a.txt"), "utf8"); });
    const call = f.call("choose-folder"), dialog = (await events.next()).args[0] as { dialogId: string };
    const root = await (await f.upload("curriculum", "", `&kind=directory&groupId=${groupId}&rootName=curriculum`)).json() as { uploadId: string };
    expect((await f.post("/v1/dialog/reply", { clientId: "client-a", dialogId: dialog.dialogId, result: { canceled: false, uploads: [root.uploadId] } })).status).toBe(403);
    expect((await f.upload("a.txt", "one", `&groupId=${groupId}&rootName=curriculum&relativePath=../a.txt`)).status).toBe(400);
    expect((await f.upload("a.txt", "one", `&groupId=${groupId}&rootName=curriculum&relativePath=nested/a.txt`)).status).toBe(200);
    expect((await f.upload("a.txt", "two", `&groupId=${groupId}&rootName=curriculum&relativePath=nested/a.txt`)).status).toBe(409);
    expect((await f.post("/v1/upload/complete", { clientId: "client-a", groupId, files: 2, bytes: 3 })).status).toBe(409);
    expect((await f.post("/v1/upload/complete", { clientId: "client-a", groupId, files: 1, bytes: 3 })).status).toBe(200);
    await f.post("/v1/dialog/reply", { clientId: "client-a", dialogId: dialog.dialogId, result: { canceled: false, uploads: [root.uploadId] } });
    expect(await (await call).json()).toEqual({ ok: true, value: "one" });
  });
  it("relays save destinations through owned host files and streams exact hashed downloads back to the choosing client", async () => {
    const f = await fixture(), events = await f.events();
    f.invoke.mockImplementation(async () => { const result = await f.gateway.dialog("save", { defaultPath: "brain.omni" }) as { filePath: string }; await writeFile(result.filePath, "fixture export bytes"); return undefined; });
    const call = f.call("save-export", [], IPC.brain.export), dialog = (await events.next()).args[0] as { dialogId: string };
    expect((await f.post("/v1/dialog/reply", { clientId: "client-a", dialogId: dialog.dialogId, result: { canceled: false, name: "../bad.omni" } })).status).toBe(400);
    await f.post("/v1/dialog/reply", { clientId: "client-a", dialogId: dialog.dialogId, result: { canceled: false, name: "brain.omni" } });
    expect(await (await call).json()).toMatchObject({ ok: true, downloads: [{ dialogId: dialog.dialogId, name: "brain.omni" }] }); const event = await events.next(), download = event.args[0] as { downloadId: string; dialogId: string; sha256: string; bytes: number; path?: string };
    expect(event.channel).toBe(REMOTE_HOST_DOWNLOAD_CHANNEL); expect(download.dialogId).toBe(dialog.dialogId); expect(download.path).toBeUndefined();
    expect((await fetch(`${f.base}/v1/download?id=${download.downloadId}&clientId=client-b`, { headers: { Authorization: `Bearer ${TOKEN}` } })).status).toBe(404);
    const received = await fetch(`${f.base}/v1/download?id=${download.downloadId}&clientId=client-a`, { headers: { Authorization: `Bearer ${TOKEN}` } }); const bytes = Buffer.from(await received.arrayBuffer());
    expect(bytes.toString()).toBe("fixture export bytes"); expect(download.bytes).toBe(bytes.length); expect(download.sha256).toBe(createHash("sha256").update(bytes).digest("hex"));
  });
  it("uses the actual client codec and dialog/upload/download implementations together against this gateway", async () => {
    const f = await fixture(), downloaded = deferred<string>(), binaryEvent = deferred<unknown>(), errors: unknown[] = [];
    const writerStarted = deferred<void>(), commit = deferred<void>(); let downloadGets = 0;
    const stream = (text: string) => new ReadableStream<Uint8Array>({ start(controller) { controller.enqueue(Buffer.from(text)); controller.close(); } });
    const client = new RemoteHostClient({ endpoint: f.base, token: TOKEN, fetch: async (input, init) => { if (String(input).includes("/v1/download?")) downloadGets++; return fetch(input, init); }, fileBridge: {
      open: async () => ({ canceled: false, selections: [{ kind: "directory", name: "fixture-materials", files: (async function* () { yield { kind: "file" as const, name: "lesson.txt", relativePath: "nested/lesson.txt", bytes: 6, open: () => stream("lesson") }; })() }] }),
      save: async () => ({ canceled: false, name: "fixture.omni", write: async response => { const value = await response.text(); writerStarted.resolve(); await commit.promise; downloaded.resolve(value); } }),
      message: async () => ({ response: 0 })
    } }); clients.push(client);
    client.events(event => { if (event.channel === IPC.chat.streamEvent) binaryEvent.resolve(event.args[0]); }, { onError: error => errors.push(error) });
    f.invoke.mockImplementation(async (channel, args) => {
      if (channel === IPC.catalog.list) { expect(args[0]).toBeInstanceOf(Uint8Array); f.gateway.publish(IPC.chat.streamEvent, [new Uint8Array([3, 4])]); return { bytes: args[0], literal: { $omniRemote: "bytes-v1", base64: "literal user object" } }; }
      if (channel === IPC.brain.importFile) { const selection = await f.gateway.dialog("open", { properties: ["openDirectory"], filters: undefined }) as { filePaths: string[] }; return readFile(join(selection.filePaths[0]!, "nested", "lesson.txt"), "utf8"); }
      if (channel === IPC.brain.export) { const selection = await f.gateway.dialog("save", {}) as { filePath: string }; await writeFile(selection.filePath, "saved export"); return undefined; }
      if (channel === IPC.chat.stageDroppedAttachments) return readFile((args[1] as string[])[0]!, "utf8");
      throw new Error("Unexpected fixture call");
    });
    expect(await client.call(IPC.catalog.list, [new Uint8Array([1, 2])])).toEqual({ bytes: new Uint8Array([1, 2]), literal: { $omniRemote: "bytes-v1", base64: "literal user object" } });
    expect(await binaryEvent.promise).toEqual(new Uint8Array([3, 4]));
    expect(await client.call(IPC.brain.importFile, [])).toBe("lesson");
    let exportSettled = false; const exported = client.call(IPC.brain.export, []).then(value => { exportSettled = true; return value; });
    await writerStarted.promise; await Promise.resolve(); expect(exportSettled).toBe(false); commit.resolve();
    await expect(exported).resolves.toBeUndefined(); expect(await downloaded.promise).toBe("saved export"); expect(downloadGets).toBe(1);
    expect(await client.callWithFiles(IPC.chat.stageDroppedAttachments, ["brain-id", []], [{ kind: "file", name: "dropped.txt", bytes: 4, open: () => stream("drop") }])).toBe("drop");
    expect(errors).toEqual([]);
  });
  it("requires same-client completed handles for dropped paths, fingerprints them, and never accepts paths as substitutes", async () => {
    const f = await fixture(), upload = await (await f.upload("drop.txt", "file")).json() as { uploadId: string };
    const request = { clientId: "client-a", requestId: "drop-input", channel: IPC.data.ingestDropped, args: ["brain-id", ["/client/path/must-not-be-used"]] };
    expect((await f.post("/v1/call", request)).status).toBe(403);
    expect(await (await f.post("/v1/call", { ...request, clientId: "other-client", pathUploads: [upload.uploadId] })).json()).toMatchObject({ ok: false }); expect(f.invoke).not.toHaveBeenCalled();
    f.invoke.mockImplementation(async (_channel, args) => readFile((args[1] as string[])[0]!, "utf8"));
    expect(await (await f.post("/v1/call", { ...request, pathUploads: [upload.uploadId] })).json()).toEqual({ ok: true, value: "file" });
    expect((f.invoke.mock.calls[0]![1][1] as string[])[0]).toContain(f.root);
    expect((await f.post("/v1/call", { ...request, pathUploads: [randomUUID()] })).status).toBe(409);
    expect((await f.post("/v1/call", { ...request, requestId: "wrong-channel", channel: IPC.brain.list, pathUploads: [upload.uploadId] })).status).toBe(400);
    expect(f.invoke).toHaveBeenCalledOnce();
  });
});
