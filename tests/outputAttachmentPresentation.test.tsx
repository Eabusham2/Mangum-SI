/** Inert saved-action/component contracts only; never opens a browser or host file. */
import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { afterEach, expect, it, vi } from "vitest";
import type { ActionEvent } from "../src/shared/types";
import type { ChatOutputAttachmentReceipt } from "../src/shared/taskAttachments";
import { outputAttachmentFromAction } from "../src/renderer/src/chatOutputAttachmentPresentation";
import { ChatOutputAttachment } from "../src/renderer/src/ChatOutputAttachment";
const hooks = vi.hoisted(() => ({ current: undefined as undefined | { cursor: number; values: Map<number, unknown> } }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual, useState: (initial: unknown) => {
    const owner = hooks.current; if (!owner) return actual.useState(initial); const index = owner.cursor++;
    if (!owner.values.has(index)) owner.values.set(index, initial);
    return [owner.values.get(index), (value: unknown) => owner.values.set(index, value)];
  }, useRef: (initial: unknown) => {
    const owner = hooks.current; if (!owner) return actual.useRef(initial); const index = owner.cursor++;
    if (!owner.values.has(index)) owner.values.set(index, { current: initial }); return owner.values.get(index);
  }, useEffect: (effect: () => void, dependencies: readonly unknown[]) => hooks.current ? undefined : actual.useEffect(effect, dependencies) };
});
afterEach(() => { hooks.current = undefined; vi.unstubAllGlobals(); });
const receipt: ChatOutputAttachmentReceipt = { format: "omni-chat-output-attachment", version: 1, brainId: "brain", turnId: "reply", requestId: "attach",
  bindingTurnId: "output-binding", ingestionStarted: false, parametersChanged: false,
  attachment: { format: "omni-chat-task-attachment", version: 1, id: "output-file", brainId: "brain", turnId: "output-binding", displayName: "Report.pdf",
    state: "bound", bytes: 42, kind: "file", mimeType: "application/pdf", contentSha256: "a".repeat(64), manifestSha256: "b".repeat(64),
    createdAt: "2026-10-22T00:00:00Z", updatedAt: "2026-10-22T00:00:00Z", ingestionStarted: false, parametersChanged: false } };
const event = { id: "action", brainId: "brain", state: "complete", action: { toolId: "system.files", action: "attach", kind: "tool", arguments: {} },
  execution: { state: "complete", output: receipt } } as ActionEvent;
function nodes(value: ReactNode): ReactElement<Record<string, any>>[] {
  if (Array.isArray(value)) return value.flatMap(nodes); if (!isValidElement(value)) return [];
  const element = value as ReactElement<Record<string, any>>; return [element, ...nodes(element.props.children)];
}
it("accepts only exact dedicated file-output receipts, not arbitrary paths, URLs or another tool's JSON", () => {
  expect(outputAttachmentFromAction(event)).toEqual(receipt);
  expect(outputAttachmentFromAction({ ...event, action: { ...event.action, toolId: "web.fetch" } })).toBeUndefined();
  expect(outputAttachmentFromAction({ ...event, execution: { ...event.execution!, output: { path: "/tmp/loose", url: "https://example.com/file" } } })).toBeUndefined();
  expect(outputAttachmentFromAction({ ...event, execution: { ...event.execution!, output: { ...receipt, attachment: { ...receipt.attachment, turnId: "unrelated" } } } })).toBeUndefined();
  expect(outputAttachmentFromAction({ ...event, execution: { ...event.execution!, state: "failed" } })).toBeUndefined();
  expect(outputAttachmentFromAction({ ...event, execution: { ...event.execution!, state: "failed", output: { ...receipt, attachmentPublished: true } } })).toBeDefined();
});
it("shows verified retained file metadata and invokes Save copy only on its explicit button", async () => {
  const saveCopy = vi.fn(async () => ({ saved: true })); vi.stubGlobal("window", { omni: { chat: { attachments: { saveCopy } } } });
  const owner = { cursor: 0, values: new Map<number, unknown>([[0, receipt.attachment], [1, ""], [2, false], [3, { current: {} }]]) };
  hooks.current = owner; const tree = ChatOutputAttachment({ event }); hooks.current = undefined;
  const html = renderToStaticMarkup(tree);
  expect(html).toContain("Report.pdf"); expect(html).toContain("Save copy"); expect(html).not.toContain("href=");
  expect(saveCopy).not.toHaveBeenCalled(); nodes(tree).find(node => node.type === "button")!.props.onClick();
  nodes(tree).find(node => node.type === "button")!.props.onClick();
  await Promise.resolve(); await Promise.resolve();
  expect(saveCopy).toHaveBeenCalledExactlyOnceWith("brain", "output-file", receipt.attachment.contentSha256);
  expect(owner.values.get(1)).toBe("Copy saved.");
});
it("mounts output attachments chronologically and permits brain message attachment handles", () => {
  const app = readFileSync("src/renderer/src/App.tsx", "utf8");
  expect(app).toContain("<ChatOutputAttachment event={event} />");
  expect(app).toContain("<ChatOutputAttachment key={`file-${child.id}`} event={child} />");
  expect(app).toContain("{message.turnId && message.taskAttachmentIds?.length ? <MessageTaskAttachments");
  expect(app).not.toContain("{!isBrain && message.turnId && message.taskAttachmentIds?.length ? <MessageTaskAttachments");
});
