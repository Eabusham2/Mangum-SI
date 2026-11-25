import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import { OnboardingScene, OnboardingTour } from "../src/renderer/src/OnboardingTour";
import {
  DEMO_CHAT_REPLY, DEMO_CHAT_STEERED_REPLY, ONBOARDING_EMAIL_URL, ONBOARDING_FEATURES, ONBOARDING_GITHUB_URL,
  ONBOARDING_STEPS, ONBOARDING_STORAGE_KEY, demoChatFrame, nextTutorialStep, recordOnboardingOutcome,
  shouldOfferOnboarding, tutorialElapsedDelta
} from "../src/renderer/src/onboardingTutorial";

function memoryStorage() {
  const values = new Map<string, string>();
  return { values, getItem: (key: string) => values.get(key) ?? null, setItem: (key: string, value: string) => { values.set(key, value); } };
}
const source = readFileSync(new URL("../src/renderer/src/OnboardingTour.tsx", import.meta.url), "utf8");
const css = readFileSync(new URL("../src/renderer/src/onboarding.css", import.meta.url), "utf8");

describe("versioned first-run tutorial preference", () => {
  it("offers a first run and remembers either completed or skipped, without storing demo inputs", () => {
    for (const outcome of ["completed", "skipped"] as const) {
      const storage = memoryStorage();
      expect(shouldOfferOnboarding(storage)).toBe(true);
      expect(recordOnboardingOutcome(storage, outcome)).toBe(true);
      expect(shouldOfferOnboarding(storage)).toBe(false);
      expect(JSON.parse(storage.getItem(ONBOARDING_STORAGE_KEY)!)).toEqual({ version: 1, outcome });
      expect(storage.values.size).toBe(1);
    }
  });
  it("handles absent, inaccessible and malformed storage without blocking startup", () => {
    expect(shouldOfferOnboarding()).toBe(true);
    expect(recordOnboardingOutcome(undefined, "completed")).toBe(false);
    const unavailable = { getItem: () => { throw new Error("blocked"); }, setItem: () => { throw new Error("blocked"); } };
    expect(shouldOfferOnboarding(unavailable)).toBe(true);
    expect(recordOnboardingOutcome(unavailable, "skipped")).toBe(false);
    for (const value of ["invalid-json", "false", "[]", "null", '{"version":2,"outcome":"completed"}', '{"version":1,"outcome":"other"}']) {
      const storage = memoryStorage(); storage.setItem(ONBOARDING_STORAGE_KEY, value);
      expect(shouldOfferOnboarding(storage)).toBe(true);
    }
  });
});

describe("finite tutorial playback and honest scripted chat", () => {
  it("covers the required path and ends at explicit credits rather than automatically building", () => {
    expect(ONBOARDING_STEPS.map(step => step.id)).toEqual(["home", "profile", "setup", "resources", "workspace", "features", "simulation", "chat", "credits"]);
    expect(ONBOARDING_STEPS.slice(0, -1).every(step => step.durationMs >= 9000)).toBe(true);
    expect(ONBOARDING_STEPS.at(-1)?.durationMs).toBe(0);
    expect(nextTutorialStep(0)).toBe(1);
    expect(nextTutorialStep(7)).toBe(8);
    expect(nextTutorialStep(8)).toBe(8);
    expect(nextTutorialStep(999)).toBe(8);
    expect(nextTutorialStep(-50)).toBe(0);
    expect(nextTutorialStep(Number.NaN)).toBe(0);
  });
  it("speeds timeline progress fourfold and bounds suspended-tab jumps", () => {
    expect(tutorialElapsedDelta(80, "normal")).toBe(80);
    expect(tutorialElapsedDelta(80, "fast")).toBe(320);
    expect(tutorialElapsedDelta(30000, "normal")).toBe(250);
    expect(tutorialElapsedDelta(30000, "fast")).toBe(1000);
    expect(tutorialElapsedDelta(-1, "fast")).toBe(0);
    expect(tutorialElapsedDelta(Infinity, "fast")).toBe(0);
    expect(tutorialElapsedDelta(Number.NaN, "normal")).toBe(0);
  });
  it("shows a ponder, types a reply, preserves it through steer, then serves a queued message", () => {
    expect(demoChatFrame(0)).toMatchObject({ pondering: true, reply: "", complete: false });
    expect(demoChatFrame(2300).reply.length).toBeGreaterThan(20);
    const beforeSteer = demoChatFrame(4150).reply;
    expect(beforeSteer).toBe(DEMO_CHAT_REPLY);
    expect(demoChatFrame(4500).reply).toBe(beforeSteer);
    expect(demoChatFrame(6000)).toMatchObject({ steer: true, reply: `${DEMO_CHAT_REPLY}\n\n${DEMO_CHAT_STEERED_REPLY}` });
    expect(demoChatFrame(8000)).toMatchObject({ queued: true, followup: false });
    expect(demoChatFrame(12000)).toMatchObject({ queued: false, followup: true, complete: true });
  });
  it("provides complete static chat for reduced motion without a typing animation", () => {
    const initial = demoChatFrame(0, true);
    expect(initial.complete).toBe(true);
    expect(initial.reply).toBe(`${DEMO_CHAT_REPLY}\n\n${DEMO_CHAT_STEERED_REPLY}`);
    expect(initial.pondering).toBe(false);
    expect(initial.followup).toBe(true);
  });
});

describe("onboarding presentation (no engine or host calls)", () => {
  it("provides a native modal, skip, normal/fast playback and manual navigation", () => {
    const close = vi.fn(), start = vi.fn();
    const markup = renderToStaticMarkup(<OnboardingTour onClose={close} onStartSetup={start} />);
    expect(markup).toContain("<dialog");
    expect(markup).toContain('aria-modal="true"');
    expect(markup).toContain("Skip tutorial");
    expect(markup).toContain("Play tutorial at normal speed");
    expect(markup).toContain("Fast play");
    expect(markup).toContain('role="progressbar"');
    expect(markup).toContain("no brain, download or training starts here");
    expect(close).not.toHaveBeenCalled(); expect(start).not.toHaveBeenCalled();
  });
  it("renders every scene without host effects and describes learned quality without guaranteed intelligence", () => {
    const close = vi.fn(), start = vi.fn();
    for (const step of ONBOARDING_STEPS) {
      const markup = renderToStaticMarkup(<OnboardingScene step={step.id} elapsed={12000} onClose={close} onStartSetup={start} />);
      expect(markup.length).toBeGreaterThan(200);
      expect(markup).not.toContain("iframe");
    }
    expect(close).not.toHaveBeenCalled(); expect(start).not.toHaveBeenCalled();
    expect(ONBOARDING_FEATURES.find(feature => feature.id === "learning")?.detail).toContain("not an instant intelligence guarantee");
    expect(ONBOARDING_FEATURES.find(feature => feature.id === "media")?.detail).toContain("same brain");
    expect(source).not.toMatch(/window\.omni\.(?:brain|chat|catalog|training|evolution|plugins|mcp)\./);
    expect(source).not.toMatch(/\b(?:fetch|XMLHttpRequest|WebSocket)\s*\(/);
  });
  it("explains detachable multi-format starter material without pretending downloads occur", () => {
    const markup = renderToStaticMarkup(<OnboardingScene step="setup" onClose={() => {}} />);
    for (const text of ["Small", "Medium", "Large", "Text", "Images", "Audio", "Video", "App &amp; add-ons", "Nothing downloads in this tour", "remove unwanted items before building", "does not erase already learned knowledge"]) {
      expect(markup).toContain(text);
    }
    expect(markup).toContain('aria-pressed="true"');
    expect(markup).toContain('aria-pressed="false"');
  });
  it("teaches Auto and the difference between working memory, learned state and disk", () => {
    const markup = renderToStaticMarkup(<OnboardingScene step="resources" onClose={() => {}} />);
    for (const text of ["Auto · start here", "Manual example", "not your hardware", "RAM / VRAM", "Working context", "Drive pool", "real setup checks fit before Build", "not recommendations for your device"]) expect(markup).toContain(text);
    expect(markup).toContain("Leave it on for your first build");
  });
  it("includes add-ons, permission boundaries and one native imagination path", () => {
    const markup = renderToStaticMarkup(<OnboardingScene step="features" onClose={() => {}} />);
    expect(markup).toContain("Add-ons &amp; custom tools");
    expect(markup).toContain("Review source and requested access");
    expect(markup).toContain("Tools &amp; permissions");
    expect(markup).toContain("Connected apps &amp; MCP");
    const simulation = renderToStaticMarkup(<OnboardingScene step="simulation" onClose={() => {}} />);
    expect(simulation).toContain("not live neural activity");
    expect(simulation).toContain("No parameters, activity or performance measurements are being read or changed");
  });
  it("credits exactly the requested developer and exposes only the requested external destinations", () => {
    const markup = renderToStaticMarkup(<OnboardingScene step="credits" onClose={() => {}} onStartSetup={() => {}} />);
    expect(markup).toContain("Developed by Eabusham2 (Eyad Abushama)");
    expect(markup).toContain(`href="${ONBOARDING_EMAIL_URL}"`);
    expect(markup).toContain(`href="${ONBOARDING_GITHUB_URL}"`);
    expect(markup).toContain("eabusham2@gmail.com");
    expect(markup).toContain("GitHub");
    expect(markup).toContain("Set up my first brain");
    expect(markup).toContain("Any About you details you explicitly saved remain in your local profile");
    expect(markup).not.toContain("Nothing in this tour created a brain or changed your settings");
    const withoutSetup = renderToStaticMarkup(<OnboardingScene step="credits" onClose={() => {}} />);
    expect(withoutSetup).not.toContain("Set up my first brain");
  });
  it("owns and cleans up its modal, focus, visibility listener and animation timer", () => {
    expect(source).toContain("dialog.showModal()");
    expect(source).toContain("dialog?.close()");
    expect(source).toContain("previous?.isConnected");
    expect(source).toContain('document.removeEventListener("keydown", keydown, true)');
    expect(source).toContain('document.removeEventListener("focusin", containFocus)');
    expect(source).toContain('document.removeEventListener("visibilitychange", update)');
    expect(source).toContain("window.clearInterval(timer)");
    expect(source).toContain("paused || !visible || final || sceneFinished");
    expect(css).toContain("prefers-reduced-motion: reduce");
    expect(css).toContain(".onboarding-backdrop:not([open]) { display: none;");
  });
  it("passes the optional profile during autoplay by navigation only, without any save dispatch", () => {
    const playback = source.slice(source.indexOf("if (!autoAdvance || paused || final"), source.indexOf("const navigate ="));
    expect(playback).toContain("setIndex(value => nextTutorialStep(value))");
    expect(playback).not.toContain(".save(");
    expect(playback).not.toContain(".clear(");
    expect(source).toContain("onSkipProfile={() => navigate(index + 1)}");
    expect(source).toContain("profileApi={currentProfileApi}");
    expect(source).toContain('profilePreview || typeof window === "undefined" ? undefined : window.omni?.userProfile');
  });
});
