import { EventEmitter } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { chromium } from "@playwright/test";
import { expect, it } from "vitest";
import { MobileGateway } from "../src/main/mobileGateway";
import { DEFAULT_CONFIG, type BrainDocument, type BrainSummary, type ChatMessage } from "../src/shared/types";

interface VoiceFixture {
  listening: number;
  spoken: string[];
  cancelled: number;
  level: number;
  detectorEnabled: boolean;
  say(text: string, final?: boolean): void;
  late(): void;
  finished(): void;
}

it.skipIf(!process.env.OMNI_BROWSER_TEST_CHROME)("uses only final speech for the selected brain and speaks only its committed reply", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-browser-voice-"));
  const now = new Date(0).toISOString(), messages: ChatMessage[] = [], requests: { brainId: string; text: string }[] = [];
  let releaseWaiting!: () => void, waitingTurn: string | undefined;
  const waiting = new Promise<void>(resolve => { releaseWaiting = resolve; });
  const cancelled: string[] = [];
  const brain = { id: "voice-fixture", name: "Voice fixture", readiness: { state: "ready" }, config: DEFAULT_CONFIG, messages } as BrainDocument;
  const gateway = new MobileGateway({ root, list: async () => [{ id: brain.id, name: brain.name, updatedAt: now } as BrainSummary],
    get: async () => brain }, { ingestPaths: async () => { throw new Error("Voice must not start a learning job."); } }, Object.assign(new EventEmitter(), {
    cancel: (id: string, turnId: string) => {
      if (id !== brain.id || waitingTurn !== turnId) return 0;
      cancelled.push(turnId); releaseWaiting(); return 1;
    },
    async sendMobileTurn(id: string, input: string, _signal: AbortSignal, turnId: string, admit: () => Promise<void>) {
      await admit(); requests.push({ brainId: id, text: input });
      if (input === "Rejected voice turn") throw new Error("The fixture rejected this reply before committing it.");
      if (input === "Wait for interruption") { waitingTurn = turnId; await waiting; }
      const humanMessage = { id: `in-${turnId}`, role: "human", content: input, createdAt: now, turnId } as ChatMessage;
      const brainMessage = { id: `out-${turnId}`, role: "brain", content: "The saved Omni reply.", createdAt: now, turnId } as ChatMessage;
      messages.push(humanMessage, brainMessage);
      return { brain, humanMessage, brainMessage, proposedActions: [], trace: { id: turnId, createdAt: now, input, seed: 1, runtime: "adaptive-core" as const,
        activatedConcepts: [], recalledIdeas: [], driveScores: { novelty: 0, coherence: 0, curiosity: 0 }, steps: [], branches: 1, selectedBranch: 0, note: "Inert voice contract" } };
    }
  }));
  const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME, timeout: 8000 });
  try {
    const pairing = await gateway.startPairing({ allowLan: false }), page = await browser.newPage();
    page.setDefaultTimeout(4000);
    await page.addInitScript(() => {
      type Result = { resultIndex: number; results: (Array<{ transcript: string }> & { isFinal: boolean })[] };
      let receive: ((result: Result) => void) | null = null, last: ((result: Result) => void) | null = null, end: (() => void) | null = null;
      const fixture: VoiceFixture = { listening: 0, spoken: [], cancelled: 0, level: 0, detectorEnabled: false,
        say(text, final = true) { receive?.({ resultIndex: 0, results: [Object.assign([{ transcript: text }], { isFinal: final })] }); },
        late() { last?.({ resultIndex: 0, results: [Object.assign([{ transcript: "No stale speech" }], { isFinal: true })] }); },
        finished() { end?.(); }
      };
      Object.defineProperty(window, "omniVoiceFixture", { value: fixture });
      Object.defineProperty(window, "SpeechRecognition", { value: class {
        onresult: ((result: Result) => void) | null = null;
        start() { fixture.listening++; receive = last = this.onresult; }
        abort() { receive = null; }
      } });
      Object.defineProperty(window, "SpeechSynthesisUtterance", { value: class { onend: (() => void) | null = null; constructor(readonly text: string) {} } });
      Object.defineProperty(window, "speechSynthesis", { value: {
        speak(value: { text: string; onend: () => void; onstart?: () => void }) { fixture.spoken.push(value.text); end = value.onend; value.onstart?.(); },
        cancel() { fixture.cancelled++; }
      } });
      const track = {
        get enabled() { return fixture.detectorEnabled; }, set enabled(active: boolean) { fixture.detectorEnabled = active; },
        readyState: "live", getSettings: () => ({ echoCancellation: true }), stop() { fixture.detectorEnabled = false; }
      };
      Object.defineProperty(navigator.mediaDevices, "getUserMedia", { value: async () => ({ getTracks: () => [track], getAudioTracks: () => [track] }) });
      const node = () => ({ connect() {}, disconnect() {} });
      Object.defineProperty(window, "AudioContext", { value: class {
        state = "running"; destination = {}; close = async () => {};
        createMediaStreamSource = node; createGain = () => ({ ...node(), gain: { value: 1 } });
        createAnalyser = () => ({ ...node(), fftSize: 1024, getFloatTimeDomainData(samples: Float32Array) {
          for (let i = 0; i < samples.length; ++i) samples[i] = i % 2 ? fixture.level : -fixture.level;
        } });
      } });
    });
    await page.goto(`http://127.0.0.1:${pairing.port}/companion/`);
    await page.getByLabel("One-time code").fill(pairing.code);
    await page.getByRole("button", { name: "Pair", exact: true }).click();
    await page.getByRole("status").filter({ hasText: "Connected to Studio." }).waitFor();
    const read = () => page.evaluate(() => {
      const f = (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture;
      return { spoken: f.spoken, listening: f.listening, cancelled: f.cancelled, detectorEnabled: f.detectorEnabled };
    });
    const execute = (action: "late" | "finished" | "final" | "interim" | "rejected" | "waiting") => page.evaluate(value => {
      const f = (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture;
      if (value === "late" || value === "finished") f[value]();
      else f.say(value === "final" ? "Speak to this brain" : value === "rejected" ? "Rejected voice turn" :
        value === "waiting" ? "Wait for interruption" : "Do not send a partial", value !== "interim");
    }, action);
    const draft = page.getByRole("textbox", { name: "Message" });
    await draft.fill("Unsent typed draft");
    const start = page.getByRole("button", { name: "Start voice conversation" });
    page.once("dialog", dialog => { void dialog.dismiss(); }); await start.click();
    expect((await read()).listening).toBe(0);
    page.once("dialog", dialog => { expect(dialog.message()).toContain("speech service"); void dialog.accept(); }); await start.click();
    await expect.poll(async () => (await read()).listening).toBe(1);
    await execute("interim"); expect(requests).toEqual([]);
    await execute("final");
    await expect.poll(async () => (await read()).spoken).toEqual(["The saved Omni reply."]);
    expect(requests).toEqual([{ brainId: brain.id, text: "Speak to this brain" }]);
    expect((await read()).listening).toBe(1);
    expect(await draft.inputValue()).toBe("Unsent typed draft");
    await page.getByRole("button", { name: "Interrupt playback" }).click();
    await expect.poll(async () => (await read()).listening).toBe(2);
    expect((await read()).cancelled).toBe(1);
    await execute("rejected");
    await page.getByRole("button", { name: "Listen again" }).waitFor();
    expect((await read()).spoken).toEqual(["The saved Omni reply."]);
    await page.getByRole("button", { name: "End voice conversation" }).click();
    await execute("late"); await execute("finished");
    expect(requests).toHaveLength(2);
    expect((await read()).listening).toBe(2);
    await page.getByLabel("Hands-free interrupt").check();
    page.once("dialog", dialog => { void dialog.accept(); }); await start.click();
    await expect.poll(async () => (await read()).listening).toBe(3);
    expect((await read()).detectorEnabled).toBe(false);
    await execute("final");
    await expect.poll(async () => (await read()).spoken).toHaveLength(2);
    await expect.poll(async () => (await read()).detectorEnabled).toBe(true);
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.level = 0.24; });
    await expect.poll(async () => (await read()).listening).toBe(4);
    expect((await read()).cancelled).toBe(2);
    expect((await read()).detectorEnabled).toBe(false);
    expect(requests).toHaveLength(3);
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.level = 0; });
    await execute("waiting");
    await expect.poll(() => waitingTurn).toBeDefined();
    await expect.poll(async () => (await read()).detectorEnabled, { timeout: 1500 }).toBe(true);
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.level = 0.24; });
    await expect.poll(async () => (await read()).listening).toBe(5);
    expect(cancelled).toEqual([waitingTurn]);
    expect((await read()).spoken).toHaveLength(2);
    const peer = (await gateway.status()).devices[0];
    expect(peer).toBeDefined();
    await gateway.revoke(peer!.id);
    await page.getByRole("status").filter({ hasText: "Disconnected." }).waitFor({ timeout: 7000 });
    await execute("late"); expect(requests).toHaveLength(4);
  } finally {
    releaseWaiting();
    await browser.close(); await gateway.stop(); await rm(root, { recursive: true, force: true });
  }
}, 18_000);
