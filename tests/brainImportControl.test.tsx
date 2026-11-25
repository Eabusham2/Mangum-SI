/** Inert React/native-dialog callback contracts; no browser or network. */
import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { afterEach, expect, it, vi } from "vitest";
import { BrainImportControl, nativeBrainImportSelection } from "../src/renderer/src/BrainImportControl";
import type { BrainStorageOperationEvent } from "../src/shared/types";
const hooks = vi.hoisted(() => ({ current: undefined as undefined | { cursor: number; values: Map<number, unknown> } }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual, useState: (initial: unknown) => {
    const owner = hooks.current; if (!owner) return actual.useState(initial); const index = owner.cursor++;
    if (!owner.values.has(index)) owner.values.set(index, initial);
    return [owner.values.get(index), (value: unknown) => owner.values.set(index, typeof value === "function" ? value(owner.values.get(index)) : value)];
  }, useRef: (initial: unknown) => {
    const owner = hooks.current; if (!owner) return actual.useRef(initial); const index = owner.cursor++;
    if (!owner.values.has(index)) owner.values.set(index, { current: initial }); return owner.values.get(index);
  }, useEffect: (effect: () => void, deps: readonly unknown[]) => hooks.current ? undefined : actual.useEffect(effect, deps) };
});
afterEach(() => { hooks.current = undefined; vi.unstubAllGlobals(); });
function nodes(value: ReactNode): ReactElement<Record<string, any>>[] {
  if (Array.isArray(value)) return value.flatMap(nodes); if (!isValidElement(value)) return [];
  const element = value as ReactElement<Record<string, any>>; return [element, ...nodes(element.props.children)];
}
const api = () => ({ cancelStorageOperation: vi.fn(async (operationId: string) => ({ operationId } as BrainStorageOperationEvent)), resumeStorageOperation: vi.fn(async (operationId: string) => ({ operationId } as BrainStorageOperationEvent)) });
it("keeps one Home import control with file and URL choices, not a starter or foreign-model chooser", () => {
  const html = renderToStaticMarkup(<BrainImportControl api={api()} onImport={async () => undefined} />);
  expect(html).toContain("Import brain"); expect(html).toContain("Choose .omni file"); expect(html).toContain("Import from URL");
  expect(html).not.toMatch(/GGUF|Falcon|starter|blank brain/);
});
it("validates optional SHA and literal remote URLs without interpreting them as model recipes", () => {
  expect(nativeBrainImportSelection(" https://example.org/native.omni ", "A".repeat(64))).toEqual({ kind: "url", url: "https://example.org/native.omni", expectedSha256: "a".repeat(64) });
  expect(nativeBrainImportSelection("https://example.org/native", "")).not.toHaveProperty("expectedSha256");
  expect(() => nativeBrainImportSelection("file:///tmp/brain", "")).toThrow("HTTP");
  expect(() => nativeBrainImportSelection("https://name:password@example.org/brain", "")).toThrow("credentials");
  expect(() => nativeBrainImportSelection("https://example.org/brain", "bad")).toThrow("64");
});
it("keeps local file selection on the native-dialog callback with its own operation identity", async () => {
  const onImport = vi.fn(async () => undefined); vi.stubGlobal("crypto", { randomUUID: () => "local-file-operation" });
  hooks.current = { cursor: 0, values: new Map() };
  const tree = BrainImportControl({ api: api(), onImport }); hooks.current = undefined;
  nodes(tree).find(node => node.type === "button" && node.props.children === "Choose .omni file")!.props.onClick();
  await Promise.resolve(); await Promise.resolve();
  expect(onImport).toHaveBeenCalledExactlyOnceWith({ kind: "file" }, "local-file-operation");
});
it("sends the URL and exact fresh operation identity once through the actual component handler", async () => {
  const onImport = vi.fn(async () => undefined);
  vi.stubGlobal("crypto", { randomUUID: () => "own-import-operation" });
  const owner = { cursor: 0, values: new Map<number, unknown>([[0, true], [1, "https://example.org/native.omni"], [2, "b".repeat(64)]]) };
  hooks.current = owner; const tree = BrainImportControl({ api: api(), onImport }); hooks.current = undefined;
  const form = nodes(tree).find(node => node.type === "form")!;
  form.props.onSubmit({ preventDefault() {} }); form.props.onSubmit({ preventDefault() {} });
  await Promise.resolve(); await Promise.resolve();
  expect(onImport).toHaveBeenCalledExactlyOnceWith({ kind: "url", url: "https://example.org/native.omni", expectedSha256: "b".repeat(64) }, "own-import-operation");
});
it("restores progress after Home remount and stops only that pending import", async () => {
  const host = api(), onImport = vi.fn(async () => undefined);
  hooks.current = { cursor: 0, values: new Map() };
  const tree = BrainImportControl({ api: host, onImport, pendingOperationId: "my-operation", progress: {
    operationId: "my-operation", kind: "import", state: "running", label: "Downloading native brain bundle",
    logicalBytesCompleted: 128, logicalBytesTotal: 0 } as BrainStorageOperationEvent });
  hooks.current = undefined;
  const html = renderToStaticMarkup(tree); expect(html).toContain("128 bytes"); expect(html).not.toContain("of 0");
  nodes(tree).find(node => node.type === "button" && node.props.children === "Stop import")!.props.onClick();
  await Promise.resolve(); expect(host.cancelStorageOperation).toHaveBeenCalledExactlyOnceWith("my-operation"); expect(onImport).not.toHaveBeenCalled();
});
it("mounts the saved-native caller on Home without implicit open/load/training or redundant privacy slogans", () => {
  const app = readFileSync("src/renderer/src/App.tsx", "utf8"), ipc = readFileSync("src/main/ipc.ts", "utf8"), service = readFileSync("src/main/brainService.ts", "utf8");
  const start = app.indexOf("const importBrain = async"), end = app.indexOf("const updateActiveBrain", start), handler = app.slice(start, end);
  expect(app).toContain("<BrainImportControl"); expect(handler).toContain("brain.importFile(operationId)"); expect(handler).toContain("catalog.importUrl");
  for (const forbidden of ["onOpenBrain(", "brain.load(", "createBrain(", "train."]) expect(handler).not.toContain(forbidden);
  expect(app).not.toContain('className="privacy-note"');
  const url = ipc.slice(ipc.indexOf("handle(IPC.catalog.importUrl"), ipc.indexOf("handle(IPC.catalog.loadRecipeUrl"));
  expect(url).toContain('storageOperations.create(operationId, "import")'); expect(url).toContain("session.hooks"); expect(url).toContain("storageOperations.finish(operationId)");
  expect(service).toContain("this.repository.importBundle(downloaded.path, options, operation)");
});
