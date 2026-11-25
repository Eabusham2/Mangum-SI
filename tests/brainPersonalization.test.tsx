/** Inert profile/job APIs only. No brain, worker, source learning or providers. */
import React, { type ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import { BrainPersonalizationController, isPersonalizationCommand } from "../src/renderer/src/brainPersonalization";
import { PersonalizationOffer } from "../src/renderer/src/PersonalizationOffer";
import type { UserProfilePersonalizationResult, UserProfilePersonalizationStatus } from "../src/shared/userProfile";

const status = (shouldPrompt = true): UserProfilePersonalizationStatus => ({ personalized: true, revision: 2, hasFacts: true, shouldPrompt });
const flush = async () => { for (let index = 0; index < 8; index++) await Promise.resolve(); };
function fixture() {
  const checkPersonalization = vi.fn(async () => status());
  const personalize = vi.fn(async (): Promise<UserProfilePersonalizationResult> => ({ state: "started", revision: 2, jobId: "learn-2" }));
  const notify = vi.fn();
  const controller = new BrainPersonalizationController("brain-a", { checkPersonalization, personalize }, notify);
  return { controller, checkPersonalization, personalize, notify };
}

describe("explicit personal-facts chat commands and opening offer", () => {
  it("recognizes only the two complete slash commands, not normal chat or command arguments", () => {
    for (const text of ["/personalize", "/repersonalize", "  /personalize\n"]) expect(isPersonalizationCommand(text)).toBe(true);
    for (const text of ["", "/personalize now", "please /personalize", "/PERSONALIZE", "/repersonalize?", "/personalized"]) expect(isPersonalizationCommand(text)).toBe(false);
  });

  it("opens with a check only and survives StrictMode-style subscriber cleanup/re-attachment", async () => {
    const { controller, checkPersonalization, personalize } = fixture();
    const unsubscribe = controller.subscribe(vi.fn());
    controller.setOpen(true); unsubscribe();
    controller.subscribe(vi.fn()); controller.setOpen(true);
    await flush();
    expect(checkPersonalization).toHaveBeenCalledExactlyOnceWith("brain-a");
    expect(controller.getSnapshot().offer).toBe(true);
    expect(personalize).not.toHaveBeenCalled();
  });

  it("checks once on each actual reopen rather than every render or telemetry update", async () => {
    const { controller, checkPersonalization, personalize } = fixture();
    controller.setOpen(true); await flush(); controller.later();
    for (let index = 0; index < 8; index++) controller.setOpen(true);
    expect(checkPersonalization).toHaveBeenCalledOnce();
    checkPersonalization.mockResolvedValue(status(false));
    controller.setOpen(false); controller.setOpen(true); await flush();
    expect(checkPersonalization).toHaveBeenCalledTimes(2);
    expect(controller.getSnapshot().offer).toBe(false);
    expect(personalize).not.toHaveBeenCalled();
  });

  it("Later only dismisses the reminder and never starts learning", async () => {
    const { controller, personalize } = fixture();
    controller.setOpen(true); await flush(); controller.later();
    expect(controller.getSnapshot().offer).toBe(false);
    expect(personalize).not.toHaveBeenCalled();
  });

  it("manual personalization works for a brain not initially marked personalized", async () => {
    const { controller, checkPersonalization, personalize, notify } = fixture();
    checkPersonalization.mockResolvedValue({ ...status(false), personalized: false });
    controller.setOpen(true); await flush();
    expect(controller.getSnapshot().offer).toBe(false);
    controller.request(); await flush();
    expect(personalize).toHaveBeenCalledExactlyOnceWith("brain-a");
    expect(notify).toHaveBeenLastCalledWith(expect.stringContaining("learning started"));
    expect(notify).not.toHaveBeenCalledWith(expect.stringMatching(/have been learned|learning completed/i));
  });

  it("defers one explicit request while replying or queued, and never interrupts chat", async () => {
    const { controller, personalize } = fixture();
    controller.setBusy(true); controller.request(); controller.request();
    expect(controller.getSnapshot().queued).toBe(true);
    expect(personalize).not.toHaveBeenCalled();
    controller.setBusy(false); controller.setBusy(false); await flush();
    expect(personalize).toHaveBeenCalledOnce();
    expect(controller.getSnapshot()).toMatchObject({ queued: false, pending: false, activeJobId: "learn-2" });
    controller.request(); expect(personalize).toHaveBeenCalledOnce();
    controller.observeJob({ brainId: "other-brain", id: "learn-2", state: "complete" });
    controller.request(); expect(personalize).toHaveBeenCalledOnce();
    controller.observeJob({ brainId: "brain-a", id: "learn-2", state: "complete" });
    controller.request(); await flush(); expect(personalize).toHaveBeenCalledTimes(2);
  });

  it("Later can cancel the explicitly deferred request before chat becomes idle", async () => {
    const { controller, personalize } = fixture();
    controller.setBusy(true); controller.request(); controller.later(); controller.setBusy(false);
    await flush();
    expect(personalize).not.toHaveBeenCalled();
    expect(controller.getSnapshot().queued).toBe(false);
  });

  it("restores a visible retry offer when the brain is unavailable or allocation admission fails", async () => {
    const { controller, personalize, notify } = fixture();
    personalize.mockRejectedValueOnce(new Error("Load this brain before learning."));
    controller.request(); await flush();
    expect(controller.getSnapshot()).toMatchObject({ offer: true, pending: false, error: "Load this brain before learning." });
    expect(notify).toHaveBeenCalledWith("Load this brain before learning.");
    controller.request(); await flush();
    expect(personalize).toHaveBeenCalledTimes(2);
    expect(controller.getSnapshot()).toMatchObject({ offer: false, activeJobId: "learn-2" });
  });

  it("reports an empty saved profile without claiming learning happened", async () => {
    const { controller, personalize, notify } = fixture();
    personalize.mockResolvedValue({ state: "empty", revision: 3 });
    controller.request(); await flush();
    expect(controller.getSnapshot()).toMatchObject({ pending: false, offer: false, activeJobId: undefined });
    expect(notify).toHaveBeenLastCalledWith("No saved About you details or files to learn.");
  });

  it("does not resurrect a delayed opening offer after manual learning or a deferred command", async () => {
    for (const busy of [false, true]) {
      const { controller, checkPersonalization } = fixture();
      let resolveCheck!: (value: UserProfilePersonalizationStatus) => void;
      checkPersonalization.mockImplementation(() => new Promise(resolve => { resolveCheck = resolve; }));
      controller.setOpen(true); await flush();
      controller.setBusy(busy); controller.request(); await flush();
      resolveCheck(status()); await flush();
      expect(controller.getSnapshot().offer).toBe(false);
    }
  });

  it("does not keep a completed fast job falsely marked active if its event preceded the API reply", async () => {
    const { controller, personalize } = fixture();
    let finish!: (value: UserProfilePersonalizationResult) => void;
    personalize.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    controller.request();
    controller.observeJob({ id: "fast", brainId: "brain-a", state: "complete" });
    finish({ state: "started", revision: 2, jobId: "fast" }); await flush();
    expect(controller.getSnapshot().activeJobId).toBeUndefined();
    expect(controller.getSnapshot().pending).toBe(false);
  });

  it("restores the retry offer after an asynchronous learning job fails without retrying automatically", async () => {
    const { controller, personalize } = fixture();
    controller.request(); await flush();
    controller.observeJob({ id: "learn-2", brainId: "brain-a", state: "failed" });
    expect(controller.getSnapshot()).toMatchObject({ offer: true, activeJobId: undefined,
      error: expect.stringContaining("did not finish") });
    controller.setBusy(false); await flush();
    expect(personalize).toHaveBeenCalledOnce();
  });

  it("keeps failed checks visible but does not retry automatically on rendering", async () => {
    const { controller, checkPersonalization, notify } = fixture();
    checkPersonalization.mockRejectedValue(new Error("Profile unavailable"));
    controller.setOpen(true); await flush(); controller.setOpen(true); await flush();
    expect(checkPersonalization).toHaveBeenCalledOnce();
    expect(notify).toHaveBeenCalledExactlyOnceWith("Profile unavailable");
  });
});

describe("existing-style nonblocking personalization presentation", () => {
  it("offers neutral Learn now/Later choices without inventing a changed or learned baseline", () => {
    const onLearn = vi.fn(), onLater = vi.fn();
    const element = PersonalizationOffer({ state: { offer: true, queued: false, pending: false }, onLearn, onLater })!;
    const html = renderToStaticMarkup(element);
    expect(html).toContain('class="plugin-approval-review"');
    expect(html).toContain("Refresh personal facts?"); expect(html).toContain("/repersonalize");
    expect(html).not.toMatch(/aria-modal|role="dialog"|facts changed|already learned|erase/i);
    const actions = React.Children.toArray(element.props.children).find(child => React.isValidElement(child) && child.type === "div") as ReactElement<{ children: ReactElement<{ onClick(): void }>[] }>;
    const buttons = React.Children.toArray(actions.props.children) as ReactElement<{ onClick(): void }>[];
    buttons[0]!.props.onClick(); buttons[1]!.props.onClick();
    expect(onLearn).toHaveBeenCalledOnce(); expect(onLater).toHaveBeenCalledOnce();
  });

  it("shows recoverable errors and a cancelable deferred request using the same existing styles", () => {
    const error = renderToStaticMarkup(<PersonalizationOffer state={{ offer: true, pending: false, queued: false, error: "Review allocation" }} onLearn={() => {}} onLater={() => {}} />);
    expect(error).toContain('role="alert"'); expect(error).toContain("Review allocation");
    const queued = renderToStaticMarkup(<PersonalizationOffer state={{ offer: false, pending: false, queued: true }} onLearn={() => {}} onLater={() => {}} />);
    expect(queued).toContain("Personalization queued"); expect(queued).toContain("Later"); expect(queued).not.toContain("Learn now");
  });

  it("joins before neural send/queue/steer and preserves drafts, files and running output", () => {
    const source = readFileSync(new URL("../src/renderer/src/App.tsx", import.meta.url), "utf8");
    for (const start of ["  const send = async (", "  const steerCurrentTurn = async (", "  const queueCurrentTurn = ()"]) {
      const body = source.slice(source.indexOf(start), source.indexOf(start) + 1050);
      expect(body.indexOf("consumePersonalizationCommand")).toBeGreaterThan(0);
      expect(body.indexOf("consumePersonalizationCommand")).toBeLessThan(body.indexOf("if (allocationLock)"));
    }
    const commandStart = source.indexOf("  const consumePersonalizationCommand");
    const commandEnd = source.indexOf("  const consumeTeachingCommand", commandStart);
    expect(commandStart).toBeGreaterThan(0); expect(commandEnd).toBeGreaterThan(commandStart);
    const command = source.slice(commandStart, commandEnd);
    expect(command).toContain("taskAttachmentDraft.restore");
    expect(command).not.toMatch(/taskAttachmentDraft\.take|setInput\(|setSending\(|setPartialText\(|chat\.send|\.steer\(/);
    expect(source.indexOf("const liveVoiceGenerationActive =")).toBeLessThan(source.indexOf("const personalization = useBrainPersonalization"));
    const hook = readFileSync(new URL("../src/renderer/src/useBrainPersonalization.ts", import.meta.url), "utf8");
    expect(hook).not.toMatch(/localStorage|brain\.updatedAt|setInterval|\.load\(/);
    expect(source).toContain('opened: focused && brain.readiness.state === "ready"');
  });
});
