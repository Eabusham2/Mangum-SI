import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, test, vi } from "vitest";
import { ToolExecutor } from "../src/main/toolExecutor";

type BrowserRequestDecision = { cancel: boolean };
type BrowserRequestListener = (
  details: { url: string; webContentsId?: number },
  callback: (decision: BrowserRequestDecision) => void
) => void;

const browserState = vi.hoisted(() => ({
  captures: vi.fn(() => ({ toPNG: () => Buffer.from("screen fixture") })),
  load: vi.fn(async (_url: string, _webContentsId: number) => undefined),
  nextWebContentsId: 1,
  onBeforeRequest: vi.fn<(listener: BrowserRequestListener | null) => void>(),
  remoteCheck: vi.fn(async (_url: URL) => "remote" as const),
  requestListener: undefined as BrowserRequestListener | undefined,
  scripts: [] as string[],
  windows: [] as Array<{ webContents: { id: number } }>
}));

vi.mock("../src/main/brainService", async (importOriginal) => ({
  ...await importOriginal<typeof import("../src/main/brainService")>(),
  assertSafeRemoteUrl: browserState.remoteCheck
}));

vi.mock("electron", () => {
  const requestSession = {
    webRequest: {
      onBeforeRequest: browserState.onBeforeRequest.mockImplementation((listener) => {
        browserState.requestListener = listener ?? undefined;
      })
    },
    setPermissionRequestHandler: vi.fn(),
    on: vi.fn(),
    removeListener: vi.fn()
  };
  return { BrowserWindow: class {
    private url = "https://example.com";
    private destroyed = false;
    webContents = {
      id: browserState.nextWebContentsId++,
      session: requestSession,
      setWindowOpenHandler: vi.fn(),
      on: vi.fn(),
      isLoading: () => false,
      getURL: () => this.url,
      sendInputEvent: vi.fn(),
      capturePage: browserState.captures,
      executeJavaScript: vi.fn(async (script: string) => {
        browserState.scripts.push(script);
        return script.includes("document.title.slice")
          ? { title: "Fixture", text: "page body", links: [] }
          : true;
      })
    };
    constructor() { browserState.windows.push(this); }
    async loadURL(url: string): Promise<void> {
      this.url = url;
      await browserState.load(url, this.webContents.id);
    }
    isDestroyed(): boolean { return this.destroyed; }
    destroy(): void { this.destroyed = true; }
  }
  };
});

const folders: string[] = [];
afterEach(async () => {
  browserState.captures.mockClear();
  browserState.load.mockReset();
  browserState.load.mockResolvedValue(undefined);
  browserState.remoteCheck.mockClear();
  browserState.scripts.length = 0;
  browserState.windows.length = 0;
  for (const folder of folders.splice(0)) await rm(folder, { recursive: true, force: true });
});

async function runBrowser(steps: unknown) {
  const folder = await mkdtemp(join(tmpdir(), "omni-browser-policy-"));
  folders.push(folder);
  const executor = new ToolExecutor({
    repository: { brainDirectory: () => folder }
  } as never, {} as never);
  const browser = executor as unknown as {
    browser: (
      brainId: string, action: string, args: Record<string, unknown>,
      signal: AbortSignal
    ) => Promise<Record<string, unknown>>;
  };
  const result = await browser.browser(
    "fixture", "task", { url: "https://example.com", steps },
    new AbortController().signal
  );
  return { result, folder };
}

async function requestDecision(url: string, webContentsId?: number): Promise<BrowserRequestDecision> {
  if (!browserState.requestListener) throw new Error("Browser request dispatcher was not installed.");
  return new Promise((resolve) => browserState.requestListener!({ url, webContentsId }, resolve));
}

test("URL-only browsing returns page text without an unrequested screenshot", async () => {
  const { result } = await runBrowser([]);
  expect(result).toMatchObject({ finalUrl: "https://example.com/", text: "page body" });
  expect(result).not.toHaveProperty("artifactPath");
  expect(browserState.captures).not.toHaveBeenCalled();
});

test("typing preserves existing input unless clear is explicitly true", async () => {
  await runBrowser([{ kind: "type", selector: "#field", value: "new" }]);
  expect(browserState.scripts.find((script) => script.includes("insertText")))
    .toContain('"clear":false');
  expect(browserState.captures).not.toHaveBeenCalled();
});

test("an explicit clear request is honored", async () => {
  await runBrowser([{ kind: "type", selector: "#field", value: "new", clear: true }]);
  expect(browserState.scripts.find((script) => script.includes("insertText")))
    .toContain('"clear":true');
});

test("an explicit screenshot step produces one artifact", async () => {
  const { result } = await runBrowser([{ kind: "screenshot" }]);
  expect(browserState.captures).toHaveBeenCalledOnce();
  expect(result.artifactPath).toMatch(/\.png$/);
  expect(await readFile(result.artifactPath as string, "utf8"))
    .toBe("screen fixture");
});

test("browser input rejects malformed or overlong steps rather than silently skipping them", async () => {
  await expect(runBrowser([null])).rejects.toThrow(/invalid typed operation/);
  await expect(runBrowser([{ kind: "unknown" }])).rejects.toThrow(/invalid typed operation/);
  await expect(runBrowser([{ kind: "click", selector: "#go", extra: "hidden" }]))
    .rejects.toThrow(/unexpected field/);
  await expect(runBrowser([{ kind: "type", selector: "#go", value: "x", clear: "yes" }]))
    .rejects.toThrow(/type step is invalid/);
  await expect(runBrowser([{ kind: "wait", milliseconds: 60_000 }]))
    .rejects.toThrow(/wait step is invalid/);
  await expect(runBrowser([{ kind: "navigate", url: "http://example.com" }]))
    .rejects.toThrow(/navigation URL is invalid/);
  await expect(runBrowser(Array.from({ length: 201 }, () => ({ kind: "screenshot" }))))
    .rejects.toThrow(/at most 200/);
  expect(browserState.captures).not.toHaveBeenCalled();
});

test("one task teardown preserves another task's private-network policy", async () => {
  const releaseLoads = new Map<number, () => void>();
  browserState.load.mockImplementation((_url, webContentsId) => new Promise<void>((resolve) => {
    releaseLoads.set(webContentsId, resolve);
  }));

  const first = runBrowser([]);
  await vi.waitFor(() => expect(browserState.windows).toHaveLength(1));
  const firstId = browserState.windows[0]!.webContents.id;
  const second = runBrowser([]);
  await vi.waitFor(() => expect(browserState.windows).toHaveLength(2));
  const secondId = browserState.windows[1]!.webContents.id;

  releaseLoads.get(secondId)!();
  await second;
  browserState.remoteCheck.mockRejectedValueOnce(new Error("private network"));
  await expect(requestDecision("http://127.0.0.1/admin", firstId))
    .resolves.toEqual({ cancel: true });
  await expect(requestDecision("https://example.com/next", firstId))
    .resolves.toEqual({ cancel: false });
  await expect(requestDecision("https://example.com/unowned", secondId))
    .resolves.toEqual({ cancel: true });

  releaseLoads.get(firstId)!();
  await first;
  expect(browserState.onBeforeRequest).toHaveBeenCalledTimes(1);
  expect(browserState.onBeforeRequest).not.toHaveBeenCalledWith(null);
});
