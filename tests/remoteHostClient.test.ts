import { createHash, randomUUID } from "node:crypto";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { afterEach, describe, expect, it } from "vitest";
import { normalizeRemoteHostEndpoint, RemoteHostClient, RemoteHostDisconnectedError, RemoteHostOperationError,
  type RemoteHostFileBridge } from "../src/main/remoteHostClient";
import { IPC } from "../src/shared/ipc";

const TOKEN = "inert-test-token-never-a-real-credential";
const clients: RemoteHostClient[] = [], servers: Server[] = [];
const health = { format: "omni-full-host", version: 1, protocolVersion: 1, appVersion: "test", hostName: "inert fixture",
  capabilities: ["full-studio-backend", "events", "client-file-dialogs"] };
afterEach(async () => {
  for (const client of clients.splice(0)) client.close();
  await Promise.all(servers.splice(0).map(server => new Promise<void>(resolve => { server.closeAllConnections(); server.close(() => resolve()); })));
});
async function fixture(handler: (request: IncomingMessage, response: ServerResponse) => void | Promise<void>, fileBridge?: RemoteHostFileBridge) {
  const server = createServer((request, response) => {
    if (request.url?.startsWith("/v1/events")) response.setHeader("x-omni-event-cursor", "0");
    void Promise.resolve(handler(request, response)).catch(() => { response.writeHead(500); response.end(); });
  });
  servers.push(server);
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
  const endpoint = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  const client = new RemoteHostClient({ endpoint, token: TOKEN, fileBridge }); clients.push(client);
  return { client, server, endpoint };
}
async function body(request: IncomingMessage): Promise<Buffer> {
  const chunks: Buffer[] = [];
  for await (const chunk of request) chunks.push(Buffer.from(chunk));
  return Buffer.concat(chunks);
}
const json = (response: ServerResponse, value: unknown) => { response.writeHead(200, { "content-type": "application/json" }); response.end(JSON.stringify(value)); };
const stream = (value: string) => new ReadableStream<Uint8Array>({ start(controller) { controller.enqueue(Buffer.from(value)); controller.close(); } });
function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(yes => { resolve = yes; }); return { promise, resolve }; }

describe("full remote Studio client without local fallback", () => {
  it("requires HTTPS or exact literal loopback and forbids embedded URL authority", () => {
    for (const endpoint of ["http://localhost:8080", "http://127.1:8080", "http://2130706433:8080", "http://0x7f000001:8080",
      "http://192.168.1.2", "https://user:password@host.example", "https://host.example/?", "https://host.example/#",
      "https://host.example?a=b", "https://host.example/#x", "file:///tmp/a", "https://host.example\\evil"])
      expect(() => normalizeRemoteHostEndpoint(endpoint)).toThrow();
    expect(normalizeRemoteHostEndpoint("http://127.0.0.1:8080/")).toBe("http://127.0.0.1:8080");
    expect(normalizeRemoteHostEndpoint("http://[::1]:8080/")).toBe("http://[::1]:8080");
    expect(normalizeRemoteHostEndpoint("https://Example.com/service/")).toBe("https://example.com/service");
  });
  it("authenticates bounded health and real RPC once with independent client/request identities", async () => {
    const calls: Record<string, unknown>[] = [], headers: string[] = [];
    const { client } = await fixture(async (request, response) => {
      headers.push(String(request.headers.authorization));
      if (request.url === "/v1/health") return json(response, health);
      const call = JSON.parse((await body(request)).toString()) as Record<string, unknown>; calls.push(call);
      json(response, { ok: true, value: call.args });
    });
    expect(await client.health()).toEqual(health);
    expect(await client.call("omni:catalog:list", ["example", { page: 2 }])).toEqual(["example", { page: 2 }]);
    expect(await client.call("omni:catalog:list", [])).toEqual([]);
    expect(calls).toHaveLength(2);
    expect(calls[0]?.clientId).toBe(calls[1]?.clientId);
    expect(calls[0]?.requestId).not.toBe(calls[1]?.requestId);
    expect(headers).toEqual(Array(3).fill("Bearer " + TOKEN));
    expect(JSON.stringify(client)).not.toContain(TOKEN);
  });
  it("preserves void replies, known remote rejection, and redacts the credential from errors", async () => {
    let count = 0;
    const { client } = await fixture((_request, response) => json(response, count++ === 0 ? { ok: true } : { ok: false, error: "Denied " + TOKEN }));
    await expect(client.call("omni:example:void", [])).resolves.toBeUndefined();
    const error = await client.call("omni:example:reject", []).catch(value => value);
    expect(error).toBeInstanceOf(RemoteHostOperationError);
    if (!(error instanceof RemoteHostOperationError)) throw new Error("Expected a confirmed remote rejection.");
    expect(error.message).toBe("Denied [redacted]");
    expect(count).toBe(2);
  });
  it("never follows redirects or resubmits an uncertain side effect", async () => {
    let redirected = 0, dispatched = 0;
    const target = await fixture((_request, response) => { redirected++; json(response, { ok: true, value: "bad" }); });
    const source = await fixture(async (request, response) => {
      if (request.url === "/v1/health") { response.writeHead(302, { location: target.endpoint + "/v1/health" }); response.end(); return; }
      await body(request); dispatched++; request.socket.destroy();
    });
    await expect(source.client.health()).rejects.toBeInstanceOf(RemoteHostDisconnectedError);
    const error = await source.client.call("omni:brain:mutate", []).catch(value => value);
    expect(error).toBeInstanceOf(RemoteHostDisconnectedError);
    if (!(error instanceof RemoteHostDisconnectedError)) throw new Error("Expected an uncertain disconnect.");
    expect(error.uncertainOutcome).toBe(true);
    expect(dispatched).toBe(1); expect(redirected).toBe(0);
  });
  it("streams remote media and preserves status/range headers instead of buffering", async () => {
    const captured: unknown[] = [];
    const { client } = await fixture(async (request, response) => {
      captured.push(JSON.parse((await body(request)).toString()));
      response.writeHead(206, { "content-type": "image/png", "content-range": "bytes 0-3/100" }); response.end("data");
    });
    const response = await client.protocol({ url: "omni-media://fixture/output.png", method: "GET", headers: { range: "bytes=0-3" } });
    expect(response.status).toBe(206); expect(response.headers.get("content-range")).toBe("bytes 0-3/100");
    expect(await response.text()).toBe("data");
    expect(captured).toEqual([{ url: "omni-media://fixture/output.png", method: "GET", headers: { range: "bytes=0-3" } }]);
    await expect(client.protocol({ url: "https://unrelated.example" })).rejects.toThrow(/invalid/);
    await expect(client.protocol({ url: "omni-media://fixture/output", method: "POST" })).rejects.toThrow(/invalid/);
  });
  it("rejects insecure TLS overrides before attempting HTTPS", async () => {
    const previous = process.env.NODE_TLS_REJECT_UNAUTHORIZED;
    let requests = 0;
    const client = new RemoteHostClient({ endpoint: "https://fixture.invalid", token: TOKEN,
      fetch: async () => { requests++; return new Response(JSON.stringify(health)); } }); clients.push(client);
    process.env.NODE_TLS_REJECT_UNAUTHORIZED = "0";
    try { await expect(client.health()).rejects.toBeInstanceOf(RemoteHostDisconnectedError); }
    finally { if (previous === undefined) delete process.env.NODE_TLS_REJECT_UNAUTHORIZED; else process.env.NODE_TLS_REJECT_UNAUTHORIZED = previous; }
    expect(requests).toBe(0);
  });
  it("forwards real NDJSON events, ignores duplicates and makes an explicit gap fail closed", async () => {
    const seen = deferred<unknown>(), failed = deferred<RemoteHostDisconnectedError>();
    let eventResponse: ServerResponse | undefined, requests = 0;
    const { client } = await fixture((request, response) => {
      requests++;
      expect(request.url).toContain("/v1/events?clientId="); expect(request.url).toContain("after=2");
      response.writeHead(200, { "content-type": "application/x-ndjson" }); eventResponse = response;
      response.write(JSON.stringify({ sequence: 3, channel: "omni:brain:event", args: ["first"] }) + "\n");
      response.write(JSON.stringify({ sequence: 3, channel: "omni:brain:event", args: ["duplicate"] }) + "\n");
    });
    const events: unknown[] = [];
    client.events(event => { events.push(event); seen.resolve(event); }, { after: 2, onError: failed.resolve });
    await seen.promise;
    eventResponse!.write(JSON.stringify({ sequence: 8, channel: "omni:remote-host:gap", args: [{ reason: "retention" }] }) + "\n");
    const error = await failed.promise;
    expect(error).toBeInstanceOf(RemoteHostDisconnectedError);
    await expect(client.call("omni:brain:mutate", [])).rejects.toBe(error);
    expect(events).toEqual([{ sequence: 3, channel: "omni:brain:event", args: ["first"] }]);
    expect(requests).toBe(1);
  });
  it("waits for a fresh latest event boundary before invoking and never loses its first dialog", async () => {
    const eventRequest = deferred<ServerResponse>(); let eventResponse!: ServerResponse, callResponse!: ServerResponse, calls = 0;
    const { client } = await fixture(async (request, response) => {
      if (request.url?.startsWith("/v1/events")) {
        expect(request.url).toContain("after=latest"); eventResponse = response; eventRequest.resolve(response); return;
      }
      const value = JSON.parse((await body(request)).toString());
      if (request.url === "/v1/call") {
        calls++; callResponse = response;
        eventResponse.write(JSON.stringify({ sequence: 41, channel: "omni:remote-host:dialog", args: [{ clientId: value.clientId,
          requestId: value.requestId, dialogId: randomUUID(), kind: "open", options: {} }] }) + "\n");
      } else { expect(value.result).toEqual({ canceled: true }); json(response, { ok: true }); json(callResponse, { ok: true, value: "cancelled safely" }); }
    });
    client.events(() => undefined);
    const call = client.call("omni:files:select", []), connection = await eventRequest.promise;
    expect(calls).toBe(0);
    connection.writeHead(200, { "content-type": "application/x-ndjson", "x-omni-event-cursor": "40" }); connection.flushHeaders();
    await expect(call).resolves.toBe("cancelled safely"); expect(calls).toBe(1);
  });
  it("close cancels a pending call as uncertain without a retry", async () => {
    const started = deferred<void>(); let requests = 0;
    const { client } = await fixture(async (request, _response) => { await body(request); requests++; started.resolve(); });
    const call = client.call("omni:train:start", []);
    await started.promise; client.close();
    const error = await call.catch(value => value);
    if (!(error instanceof RemoteHostDisconnectedError)) throw new Error("Expected an uncertain disconnect.");
    expect(error.uncertainOutcome).toBe(true); expect(requests).toBe(1);
    await expect(client.health()).rejects.toBeInstanceOf(RemoteHostDisconnectedError);
  });
});

describe("client-chosen file transfers without server path authority", () => {
  it.each([false, true])("waits for verified local export commit and deduplicates event/reply downloads (bad hash: %s)", async badHash => {
    const ready = deferred<void>(), downloadStarted = deferred<ServerResponse>(), consumed = deferred<void>(), commit = deferred<void>();
    const bytes = Buffer.from("bounded exported fixture"), sha256 = badHash ? "0".repeat(64) : createHash("sha256").update(bytes).digest("hex");
    let eventResponse!: ServerResponse, callResponse!: ServerResponse, requestId = "", clientId = "", dialogId = "", writes = 0, downloads = 0, settled = false;
    const bridge: RemoteHostFileBridge = {
      open: async () => ({ canceled: true }), message: async () => ({ response: 0 }),
      save: async () => ({ canceled: false, name: "copy.omni", write: async response => {
        writes++; await response.text(); consumed.resolve(); await commit.promise;
      } }),
    };
    const { client } = await fixture(async (request, response) => {
      if (request.url?.startsWith("/v1/events")) {
        response.writeHead(200); response.write("\n"); eventResponse = response; ready.resolve(); return;
      }
      if (request.url?.startsWith("/v1/download")) { downloads++; downloadStarted.resolve(response); return; }
      const value = JSON.parse((await body(request)).toString());
      if (request.url === "/v1/call") {
        clientId = value.clientId; requestId = value.requestId; dialogId = randomUUID(); callResponse = response;
        eventResponse.write(JSON.stringify({ sequence: 1, channel: "omni:remote-host:dialog", args: [{ clientId, requestId, dialogId, kind: "save", options: {} }] }) + "\n");
      } else {
        json(response, { ok: true });
        const download = { clientId, requestId, dialogId, downloadId: randomUUID(), name: "copy.omni", bytes: bytes.length, sha256 };
        eventResponse.write(JSON.stringify({ sequence: 2, channel: "omni:remote-host:download", args: [download] }) + "\n");
        json(callResponse, { ok: true, value: "exported", downloads: [download] });
      }
    }, bridge);
    client.events(() => undefined); await ready.promise;
    const call = client.call("omni:brain:export", []).then(value => { settled = true; return value; }, error => { settled = true; throw error; });
    void call.catch(() => undefined);
    const response = await downloadStarted.promise;
    expect(settled).toBe(false);
    response.writeHead(200); response.end(bytes);
    if (badHash) await expect(call).rejects.toThrow(/not verified|not confirmed/);
    else {
      await consumed.promise; expect(settled).toBe(false); commit.resolve(); await expect(call).resolves.toBe("exported");
    }
    expect(writes).toBe(1); expect(downloads).toBe(1);
  });
  it("uploads explicit dropped selections and never sends client paths to the server", async () => {
    let callBody: Record<string, unknown> | undefined, requests = 0;
    const uploadId = randomUUID();
    const { client } = await fixture(async (request, response) => {
      requests++;
      const bytes = await body(request);
      if (request.url?.startsWith("/v1/upload?")) {
        expect(bytes.toString()).toBe("one");
        json(response, { uploadId, bytes: 3, sha256: createHash("sha256").update(bytes).digest("hex") });
      } else { callBody = JSON.parse(bytes.toString()); json(response, { ok: true, value: "attached" }); }
    });
    await expect(client.call(IPC.chat.stageDroppedAttachments, [{ brainId: "example" }, ["/client/private/note.txt"]])).rejects.toThrow(/selected-file/);
    expect(requests).toBe(0);
    await expect(client.callWithFiles(IPC.chat.stageDroppedAttachments, [{ brainId: "example" }, ["/client/private/note.txt"]],
      [{ kind: "file", name: "note.txt", bytes: 3, open: () => stream("one") }])).resolves.toBe("attached");
    expect(callBody).toMatchObject({ channel: IPC.chat.stageDroppedAttachments, args: [{ brainId: "example" }, []], pathUploads: [uploadId] });
    expect(JSON.stringify(callBody)).not.toContain("/client/private");
    expect(requests).toBe(2);
  });
  it("does not dispatch a dropped-file operation after an unconfirmed upload checksum", async () => {
    let calls = 0;
    const { client } = await fixture(async (request, response) => {
      const bytes = await body(request);
      if (request.url?.startsWith("/v1/upload?")) json(response, { uploadId: randomUUID(), bytes: bytes.length, sha256: "0".repeat(64) });
      else { calls++; json(response, { ok: true, value: "not allowed" }); }
    });
    await expect(client.callWithFiles(IPC.data.ingestDropped, [{ brainId: "example" }, []],
      [{ kind: "file", name: "note.txt", bytes: 3, open: () => stream("one") }])).rejects.toThrow(/checksum/);
    expect(calls).toBe(0);
  });
  it("rejects a selected folder escape before opening its source or completing an operation", async () => {
    let sourceOpened = false, finalized = false;
    const { client } = await fixture(async (request, response) => {
      await body(request);
      if (request.url?.startsWith("/v1/upload?")) json(response, { uploadId: randomUUID() });
      else { finalized = true; json(response, { ok: true }); }
    });
    await expect(client.callWithFiles(IPC.data.ingestDropped, [{ brainId: "example" }, []], [{ kind: "directory", name: "chosen", files: (async function* () {
      yield { kind: "file" as const, name: "secret", relativePath: "../secret", bytes: 0, open: () => { sourceOpened = true; return stream(""); } };
    })() }])).rejects.toThrow(/unsafe relative/);
    expect(sourceOpened).toBe(false); expect(finalized).toBe(false);
  });
  it("streams selected files and nested folders, finalizes once, then sends only upload IDs", async () => {
    const ready = deferred<void>(), received = deferred<Record<string, unknown>>();
    const uploads: { query: URLSearchParams; bytes: Buffer; uploadId: string }[] = [];
    let eventResponse!: ServerResponse, pendingResponse!: ServerResponse, rootUpload = "", completion: unknown;
    const bridge: RemoteHostFileBridge = {
      open: async (_options, context) => {
        expect(context.channel).toBe("omni:dataset:select");
        return { canceled: false, selections: [
          { kind: "file", name: "note.txt", bytes: 3, open: () => stream("one") },
          { kind: "directory", name: "training", files: (async function* () {
            yield { kind: "file" as const, name: "image.bin", relativePath: "nested/image.bin", bytes: 3, open: () => stream("two") };
          })() },
        ] };
      },
      save: async () => ({ canceled: true }), message: async () => ({ response: 0 }),
    };
    const { client } = await fixture(async (request, response) => {
      const url = new URL(request.url!, "http://fixture");
      if (url.pathname === "/v1/events") {
        response.writeHead(200, { "content-type": "application/x-ndjson" }); response.write("\n"); eventResponse = response; ready.resolve(); return;
      }
      if (url.pathname === "/v1/call") {
        const call = JSON.parse((await body(request)).toString()); pendingResponse = response;
        eventResponse.write(JSON.stringify({ sequence: 1, channel: "omni:remote-host:dialog", args: [{ clientId: call.clientId,
          dialogId: randomUUID(), requestId: call.requestId, kind: "open", options: { properties: ["openFile", "openDirectory"] } }] }) + "\n"); return;
      }
      if (url.pathname === "/v1/upload/complete") {
        completion = JSON.parse((await body(request)).toString()); json(response, { uploadId: rootUpload }); return;
      }
      if (url.pathname === "/v1/upload") {
        const bytes = await body(request), uploadId = randomUUID(); uploads.push({ query: url.searchParams, bytes, uploadId });
        if (url.searchParams.get("kind") === "directory") rootUpload = uploadId;
        json(response, { uploadId, path: "/private-host/owned", name: url.searchParams.get("name"), bytes: bytes.length,
          sha256: createHash("sha256").update(bytes).digest("hex") }); return;
      }
      if (url.pathname === "/v1/dialog/reply") {
        const reply = JSON.parse((await body(request)).toString()); received.resolve(reply);
        json(response, { ok: true }); json(pendingResponse, { ok: true, value: "selected" });
      }
    }, bridge);
    client.events(() => undefined); await ready.promise;
    await expect(client.call("omni:dataset:select", [])).resolves.toBe("selected");
    const reply = await received.promise;
    expect(reply.result).toEqual({ canceled: false, uploads: [uploads[0]!.uploadId, rootUpload] });
    expect(JSON.stringify(reply)).not.toContain("private-host");
    expect(uploads.map(item => item.bytes.toString())).toEqual(["one", "", "two"]);
    expect(uploads[2]!.query.get("relativePath")).toBe("nested/image.bin");
    expect(completion).toMatchObject({ files: 1, bytes: 3 });
  });
  it("streams a save only into the exact chosen destination and validates checksum", async () => {
    const ready = deferred<void>(), saved = deferred<string>();
    let eventResponse!: ServerResponse, callId = "", clientId = "", dialogId = "";
    const bytes = Buffer.from("private exported content"), sha256 = createHash("sha256").update(bytes).digest("hex");
    const bridge: RemoteHostFileBridge = {
      open: async () => ({ canceled: true }), message: async () => ({ response: 0 }),
      save: async () => ({ canceled: false, name: "backup.omni", write: async (response, metadata) => {
        expect(metadata.sha256).toBe(sha256); saved.resolve(await response.text());
      } }),
    };
    const { client } = await fixture(async (request, response) => {
      const url = new URL(request.url!, "http://fixture");
      if (url.pathname === "/v1/events") {
        response.writeHead(200, { "content-type": "application/x-ndjson" }); response.write("\n"); eventResponse = response; ready.resolve(); return;
      }
      if (url.pathname === "/v1/call") {
        const call = JSON.parse((await body(request)).toString()); callId = call.requestId; clientId = call.clientId; dialogId = randomUUID();
        eventResponse.write(JSON.stringify({ sequence: 1, channel: "omni:remote-host:dialog", args: [{ clientId, requestId: callId,
          dialogId, kind: "save", options: {} }] }) + "\n");
        setTimeout(() => json(response, { ok: true, value: "exported" }), 50); return;
      }
      if (url.pathname === "/v1/dialog/reply") {
        const choice = JSON.parse((await body(request)).toString()); expect(choice.result).toEqual({ canceled: false, name: "backup.omni" });
        json(response, { ok: true });
        eventResponse.write(JSON.stringify({ sequence: 2, channel: "omni:remote-host:download", args: [{ clientId, requestId: callId,
          dialogId, downloadId: randomUUID(), name: "backup.omni", bytes: bytes.length, sha256 }] }) + "\n"); return;
      }
      if (url.pathname === "/v1/download") { response.writeHead(200, { "content-type": "application/octet-stream" }); response.end(bytes); }
    }, bridge);
    client.events(() => undefined); await ready.promise;
    const call = client.call("omni:brain:export", []);
    expect(await saved.promise).toBe(bytes.toString()); await expect(call).resolves.toBe("exported");
  });
  it("cancels native dialogs when no local picker bridge is installed", async () => {
    const ready = deferred<void>(); let eventResponse!: ServerResponse, invokeResponse!: ServerResponse;
    const { client } = await fixture(async (request, response) => {
      if (request.url?.startsWith("/v1/events")) { response.writeHead(200); response.write("\n"); eventResponse = response; ready.resolve(); return; }
      const value = JSON.parse((await body(request)).toString());
      if (request.url === "/v1/call") {
        invokeResponse = response;
        eventResponse.write(JSON.stringify({ sequence: 1, channel: "omni:remote-host:dialog", args: [{ clientId: value.clientId,
          requestId: value.requestId, dialogId: randomUUID(), kind: "open", options: {} }] }) + "\n");
      } else { expect(value.result).toEqual({ canceled: true }); json(response, { ok: true }); json(invokeResponse, { ok: true, value: "cancelled" }); }
    });
    client.events(() => undefined); await ready.promise;
    await expect(client.call("omni:files:select", [])).resolves.toBe("cancelled");
  });
});
