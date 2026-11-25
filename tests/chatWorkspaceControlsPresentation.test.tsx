/** Inert real-component callbacks and SSR only; no Electron/browser/brain. */
import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChatWorkspaceControlCard, chatWorkspaceControlLabel } from "../src/renderer/src/ChatWorkspaceControlCard";
import { FullMergePanel } from "../src/renderer/src/FullMergePanel";
import { DEFAULT_CONFIG, type ActionEvent, type BrainSummary, type OmniApi } from "../src/shared/types";
import type { ChatMergeReceipt, ChatMergeReview, ChatResourceOperation } from "../src/shared/chatWorkspaceControls";

const hooks = vi.hoisted(() => ({ current: undefined as undefined | { cursor: number; values: Map<number, unknown> } }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual,
    useState: (initial: unknown) => {
      const owner = hooks.current; if (!owner) return actual.useState(initial); const index = owner.cursor++;
      if (!owner.values.has(index)) owner.values.set(index, typeof initial === "function" ? initial() : initial);
      return [owner.values.get(index), (value: unknown) => owner.values.set(index, typeof value === "function" ? value(owner.values.get(index)) : value)];
    },
    useRef: (initial: unknown) => {
      const owner = hooks.current; if (!owner) return actual.useRef(initial); const index = owner.cursor++;
      if (!owner.values.has(index)) owner.values.set(index, { current: initial }); return owner.values.get(index);
    },
    useEffect: (effect: () => void, deps: readonly unknown[]) => hooks.current ? undefined : actual.useEffect(effect, deps),
    useCallback: (callback: (...args: never[]) => unknown, deps: readonly unknown[]) => hooks.current ? callback : actual.useCallback(callback, deps)
  };
});
vi.mock("../src/renderer/src/WorkspaceDomScope", () => ({ useWorkspaceDomIds: () => (id: string) => id }));
afterEach(() => { hooks.current = undefined; });
function nodes(value: ReactNode): ReactElement<Record<string, any>>[] {
  if (Array.isArray(value)) return value.flatMap(nodes);
  if (!isValidElement(value)) return [];
  const element = value as ReactElement<Record<string, any>>;
  return [element, ...nodes(element.props.children)];
}
const review: ChatMergeReview = { format: "omni-chat-merge-review", id: "review-one", operationId: "bound-operation", brainId: "owner",
  parents: ["one", "two"].map(brainId => ({ brainId, name: brainId, identitySha256: "a".repeat(64), configSha256: "b".repeat(64) })),
  summaries: ["one", "two"].map(id => ({ id, name: id, runtime: "adaptive-core" } as BrainSummary)),
  config: { ...DEFAULT_CONFIG, name: "Prepared from chat", idleCognition: false }, hardwareTier: "personal", expiresAt: "2099-01-01T00:00:00Z" };
const receipt: ChatMergeReceipt = { format: "omni-chat-merge-request", id: review.id, operationId: review.operationId, brainId: review.brainId,
  parentIds: ["one", "two"], state: "awaiting-human-confirmation", parentsPreserved: true, updatedAt: "2026-10-22T00:00:00Z" };
function event(output: ChatMergeReceipt | ChatResourceOperation): ActionEvent {
  return { id: "action", brainId: "owner", state: "complete", action: { kind: "tool", source: "organic", arguments: {},
    toolId: output.format === "omni-chat-merge-request" ? "studio.merge" : "studio.resources", action: "prepare" },
    execution: { id: "effect", state: "complete", output } } as ActionEvent;
}

describe("existing UI for chat RAM/context and whole merge", () => {
  it("does not label a merely prepared merge or queued config as completed", () => {
    expect(chatWorkspaceControlLabel(event(receipt))).toBe("Awaiting your settings confirmation");
    expect(renderToStaticMarkup(<ChatWorkspaceControlCard event={event(receipt)} />)).toContain("Review settings before merging");
    const queued: ChatResourceOperation = { format: "omni-chat-resource-operation", id: "resource-op", brainId: "owner", state: "queued",
      expectedConfigSha256: "a".repeat(64), reviewedConfigSha256: "b".repeat(64), updatedAt: "now", modelLoadedByAction: false };
    expect(chatWorkspaceControlLabel(event(queued))).toBe("Queued · not applied");
    expect(renderToStaticMarkup(<ChatWorkspaceControlCard event={event(queued)} />)).toContain("not applied yet");
    expect(renderToStaticMarkup(<ChatWorkspaceControlCard event={event({ ...receipt, brainId: "foreign" })} />)).toBe("");
  });

  it("opens the exact existing review panel only on the person's Review click without starting a merge", async () => {
    const mergeReview = vi.fn(async () => review), confirmMerge = vi.fn();
    const api = { brain: { workspaceControls: { mergeReview, confirmMerge } } } as unknown as OmniApi;
    const outer = ChatWorkspaceControlCard({ event: event(receipt), api }) as ReactElement<Record<string, unknown>>;
    const owner = { cursor: 0, values: new Map<number, unknown>() };
    const render = () => { owner.cursor = 0; hooks.current = owner;
      const result = (outer.type as (props: typeof outer.props) => ReactNode)(outer.props); hooks.current = undefined; return result; };
    const initial = render(); expect(mergeReview).not.toHaveBeenCalled(); expect(confirmMerge).not.toHaveBeenCalled();
    nodes(initial).find(node => node.type === "button" && node.props.children === "Review merge settings")!.props.onClick();
    await vi.waitFor(() => expect(mergeReview).toHaveBeenCalledExactlyOnceWith("owner", "review-one"));
    await Promise.resolve();
    const panel = nodes(render()).find(node => node.type === FullMergePanel)!;
    expect(panel.props).toMatchObject({ selectedParentIds: ["one", "two"], open: true, chatReview: review });
    expect(confirmMerge).not.toHaveBeenCalled();
  });

  it("keeps the existing explicit confirmation checkbox and submits the bound operation only once", async () => {
    const confirmMerge = vi.fn(async () => ({ ...receipt, state: "complete", progress: { operationId: receipt.operationId, targetBrainId: "result",
      state: "complete", parents: [], filesDiscovered: 0, filesCopied: 0, logicalBytes: 0, copiedBytes: 0, uniqueBlobBytes: 0 } }));
    const startFullMerge = vi.fn();
    const api = { brain: { startFullMerge, workspaceControls: { confirmMerge }, fullMergeStatus: vi.fn() } } as unknown as OmniApi;
    const props = { summaries: review.summaries, selectedParentIds: ["one", "two"], open: true, api, chatReview: review };
    const owner = { cursor: 0, values: new Map<number, unknown>() };
    const render = () => { owner.cursor = 0; hooks.current = owner; const tree = FullMergePanel(props); hooks.current = undefined; return tree; };
    let tree = render();
    const form = () => nodes(tree).find(node => node.type === "form")!;
    form().props.onSubmit({ preventDefault() {} });
    expect(confirmMerge).not.toHaveBeenCalled();
    const reviewCheckbox = nodes(tree).find(node => node.type === "input" && node.props.type === "checkbox" && node.props.required)!;
    reviewCheckbox.props.onChange({ target: { checked: true } }); tree = render();
    form().props.onSubmit({ preventDefault() {} }); form().props.onSubmit({ preventDefault() {} });
    await vi.waitFor(() => expect(confirmMerge).toHaveBeenCalledOnce());
    expect(confirmMerge.mock.calls[0]).toEqual(["owner", "review-one", expect.objectContaining({ operationId: "bound-operation", parentIds: ["one", "two"],
      config: expect.objectContaining({ name: "Prepared from chat", idleCognition: false }), accessPolicy: expect.objectContaining({ credentials: "none", mcp: "disabled" }) })]);
    expect(startFullMerge).not.toHaveBeenCalled();
  });
});
