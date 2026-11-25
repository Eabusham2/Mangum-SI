/** Fake completion receipts only. No engine, brain, context or weights run. */
import React, { type ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import type { BrainDocument } from "../src/shared/types";
import type { TeachFactRequest, TeachFactResult, TeachingApi } from "../src/shared/teaching";
import { TeachFactController, teachCommand } from "../src/renderer/src/teachFactControls";
import { TeachFactPanel, teachFactCharacterLabel } from "../src/renderer/src/TeachFactPanel";

vi.mock("react", async original => ({ ...await original<typeof import("react")>(), useId: () => "teach-fixture" }));
const ids = ["00000000-0000-4000-8000-000000000001", "00000000-0000-4000-8000-000000000002", "00000000-0000-4000-8000-000000000003"];
const result = (request: TeachFactRequest): TeachFactResult => ({
  brain: { id: request.brainId } as BrainDocument,
  receipt: { format: "omni-teach-fact-receipt", version: 1, brainId: request.brainId, requestId: request.requestId,
    contentSha256: "a".repeat(64), characters: [...request.text].length, tokenCount: 10,
    context: { beforeTokens: 20, afterTokens: 30, capacityTokens: 2048 }, learning: { policy: "pretrain", parameterSteps: 1 }, committed: true }
});
function fixture() {
  const teach = vi.fn<TeachingApi["teach"]>(async request => result(request));
  const completed = vi.fn(), notify = vi.fn();
  let nonce = 0;
  const controller = new TeachFactController("brain-a", { teach }, completed, notify, () => ids[nonce++]!);
  return { controller, teach, completed, notify };
}

describe("explicit short-fact teaching", () => {
  it("recognizes the exact slash command and payload boundary, not ordinary chat or similar names", () => {
    expect(teachCommand("/teach")).toEqual({ fact: "" });
    expect(teachCommand("  /teach \n")).toEqual({ fact: "" });
    expect(teachCommand("/teach The Moon orbits Earth.")).toEqual({ fact: "The Moon orbits Earth." });
    expect(teachCommand("/teach\nFact\nwith details ")).toEqual({ fact: "Fact\nwith details " });
    for (const text of ["/teacher fact", "please /teach fact", "/Teach fact", "teach fact", "/teach?", "/teaching"]) expect(teachCommand(text)).toBeUndefined();
  });

  it("opening and cancelling preserve the fact and never start learning", () => {
    const { controller, teach } = fixture();
    controller.openForm("A fact"); controller.close(); controller.openForm();
    expect(controller.getSnapshot()).toMatchObject({ open: true, text: "A fact", pending: false });
    expect(teach).not.toHaveBeenCalled();
  });

  it("counts Unicode characters rather than UTF16 units and permits500 emoji", async () => {
    const { controller, teach } = fixture();
    const text = "🌍".repeat(500);
    expect(text.length).toBe(1000); expect(teachFactCharacterLabel(text)).toBe("500");
    controller.openForm(text); await controller.submit();
    expect(teach).toHaveBeenCalledExactlyOnceWith({ brainId: "brain-a", text, requestId: ids[0] });
  });

  it("routes longer facts to Learn before any bridge call while retaining all text", async () => {
    const { controller, teach } = fixture();
    const text = "🌍".repeat(501);
    controller.openForm(text); await controller.submit();
    expect(controller.getSnapshot()).toMatchObject({ open: true, text, pending: false, error: expect.stringContaining("Use Learn") });
    expect(teachFactCharacterLabel(text)).toBe(">500"); expect(teach).not.toHaveBeenCalled();
  });

  it("rejects blank, NUL or invalid Unicode without losing the authored fact", async () => {
    for (const text of ["  \n", "Fact\0", "Fact\ud800"]) {
      const { controller, teach } = fixture(); controller.openForm(text); await controller.submit();
      expect(teach).not.toHaveBeenCalled(); expect(controller.getSnapshot().text).toBe(text);
      expect(controller.getSnapshot().error).not.toBe("");
    }
  });

  it("waits on actual completion, shows current-work pending state and never sends a duplicate", async () => {
    const { controller, teach, completed } = fixture();
    let finish!: (value: TeachFactResult) => void;
    teach.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    controller.openForm("A fact", "/teach A fact");
    const pending = controller.submit(true);
    expect(controller.getSnapshot()).toMatchObject({ pending: true, status: "Teaching after current work…" });
    expect(completed).not.toHaveBeenCalled();
    await controller.submit(); controller.close();
    expect(teach).toHaveBeenCalledOnce();
    finish(result(teach.mock.calls[0]![0])); await pending;
    expect(completed).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ brain: { id: "brain-a" } }), "/teach A fact");
    expect(controller.getSnapshot()).toMatchObject({ pending: false, open: false, text: "" });
  });

  it("retains fact/error and exact request identity after uncertain/context admission failure", async () => {
    const { controller, teach, completed } = fixture();
    teach.mockRejectedValueOnce(new Error("This fact does not fit current context. Use Learn instead."));
    controller.openForm("A fact", "/teach A fact"); await controller.submit();
    expect(controller.getSnapshot()).toMatchObject({ open: true, pending: false, text: "A fact", error: expect.stringContaining("Use Learn") });
    expect(completed).not.toHaveBeenCalled();
    controller.close(); controller.openForm("A fact", "/teach A fact");
    expect(controller.getSnapshot().error).toContain("Use Learn");
    await controller.submit();
    expect(teach.mock.calls.map(call => call[0].requestId)).toEqual([ids[0], ids[0]]);
    expect(completed).toHaveBeenCalledOnce();
  });

  it("assigns a new UUID for edited text, and a new explicit submission after success", async () => {
    const { controller, teach } = fixture();
    teach.mockRejectedValueOnce(new Error("Unavailable"));
    controller.openForm("First fact"); await controller.submit();
    controller.setText("Second fact"); await controller.submit();
    controller.openForm("Second fact"); await controller.submit();
    expect(teach.mock.calls.map(call => call[0].requestId)).toEqual(ids);
  });

  it("never reports success for a foreign or uncommitted result", async () => {
    for (const mismatch of ["brain", "request", "commit"] as const) {
      const { controller, teach, completed } = fixture();
      teach.mockImplementation(async request => {
        const value = result(request);
        if (mismatch === "brain") value.brain.id = "other";
        if (mismatch === "request") value.receipt.requestId = ids[1]!;
        if (mismatch === "commit") (value.receipt as unknown as { committed: boolean }).committed = false;
        return value;
      });
      controller.openForm("A fact"); await controller.submit();
      expect(completed).not.toHaveBeenCalled();
      expect(controller.getSnapshot()).toMatchObject({ open: true, text: "A fact", pending: false, error: expect.stringContaining("not confirmed") });
    }
  });

  it("does not replace the pending fact when a second slash command is entered", async () => {
    const { controller, teach, completed } = fixture();
    let finish!: (value: TeachFactResult) => void;
    teach.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    controller.openForm("First", "/teach First"); const pending = controller.submit();
    controller.openForm("Second", "/teach Second"); await controller.submit();
    expect(controller.getSnapshot().text).toBe("First"); expect(teach).toHaveBeenCalledOnce();
    finish(result(teach.mock.calls[0]![0])); await pending;
    expect(completed.mock.calls[0]?.[1]).toBe("/teach First");
  });
});

describe("compact existing-style Teach form and chat join", () => {
  it("has an expandable short-fact form with no UTF16 maxLength or auto submission", () => {
    const onSubmit = vi.fn(), onClose = vi.fn(), onChange = vi.fn();
    const state = { open: true, text: "A fact", pending: false, error: "", status: "" };
    const root = TeachFactPanel({ state, onChange, onSubmit, onClose })!;
    const html = renderToStaticMarkup(root);
    expect(html).toContain('class="plugin-approval-review"'); expect(html).toContain("/500 characters");
    expect(html).toContain('class="onboarding-profile__fields"');
    expect(html).toContain("current context and learned state"); expect(html).toContain("Use Learn");
    expect(html).not.toMatch(/maxLength|maxlength|aria-modal/);
    const form = React.Children.toArray(root.props.children).find(child => React.isValidElement(child) && child.type === "form") as ReactElement<{ onSubmit(event: { preventDefault(): void }): void }>;
    form.props.onSubmit({ preventDefault: vi.fn() }); expect(onSubmit).toHaveBeenCalledOnce();
    expect(onClose).not.toHaveBeenCalled();
  });

  it("keeps pending work closeable without pretending to cancel its writer, and shows errors", () => {
    const markup = renderToStaticMarkup(<TeachFactPanel state={{ open: true, text: "Fact", pending: true, status: "Teaching after current work…", error: "" }} onChange={() => {}} onSubmit={() => {}} onClose={() => {}} />);
    expect(markup).toContain("Teaching after current work…"); expect(markup).toContain("Close");
    expect(markup).not.toContain(">Cancel<"); expect(markup).toContain('disabled=""');
    const failed = renderToStaticMarkup(<TeachFactPanel state={{ open: true, text: "Fact", pending: false, status: "", error: "Use Learn instead" }} onChange={() => {}} onSubmit={() => {}} onClose={() => {}} />);
    expect(failed).toContain('role="alert"'); expect(failed).toContain("Use Learn instead");
  });

  it("intercepts before neural send/queue/steer and only clears the exact command on completion", () => {
    const source = readFileSync(new URL("../src/renderer/src/App.tsx", import.meta.url), "utf8");
    for (const start of ["  const send = async (", "  const steerCurrentTurn = async (", "  const queueCurrentTurn = ()"]) {
      const body = source.slice(source.indexOf(start), source.indexOf(start) + 1050);
      expect(body.indexOf("consumeTeachingCommand")).toBeGreaterThan(0);
      expect(body.indexOf("consumeTeachingCommand")).toBeLessThan(body.indexOf("if (allocationLock)"));
    }
    const consume = source.slice(source.indexOf("  const consumeTeachingCommand"), source.indexOf("  const consumeNapCommand"));
    expect(consume).not.toMatch(/setInput\(|setSending\(|setPartialText\(|taskAttachmentDraft\.take/);
    expect(consume).toContain("taskAttachmentDraft.restore");
    expect(source).toContain('setInput(current => current === command ? "" : current)');
    const learn = source.indexOf('label="Learn" icon="brain"', source.indexOf('className="composer__source-actions"'));
    const teach = source.indexOf('title="Teach a short fact to current context and learned state"', learn);
    expect(teach).toBeGreaterThan(learn);
  });
});
