import { EventEmitter } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { chromium } from "@playwright/test";
import { expect, it } from "vitest";
import { MobileGateway } from "../src/main/mobileGateway";
import { DEFAULT_CONFIG, type BrainDocument, type BrainSummary, type ChatMessage } from "../src/shared/types";

interface LocalSpeechOptions {
  langs: string[];
  processLocally?: boolean;
}

interface VoiceFixture {
  listening: number;
  spoken: string[];
  cancelled: number;
  level: number;
  detectorEnabled: boolean;
  localSpeechInstalled: boolean;
  localSpeechInstalls: { options: LocalSpeechOptions; trustedClick: boolean; userActivation: boolean }[];
  readySpeechChecks: LocalSpeechOptions[];
  microphoneRequests: number;
  normalStarts: boolean[];
  duplexStarts: number;
  samples: number;
  say(text: string, final?: boolean): void;
  late(): void;
  finished(): void;
  recognitionEnded(): void;
  recognitionError(error: string): void;
}

it.skipIf(!process.env.OMNI_BROWSER_TEST_CHROME)("uses only final speech for the selected brain and speaks only its committed reply", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-browser-voice-"));
  const now = new Date(0).toISOString(), messages: ChatMessage[] = [], requests: { brainId: string; text: string }[] = [];
  let releaseWaiting!: () => void, waitingTurn: string | undefined;
  const waiting = new Promise<void>(resolve => { releaseWaiting = resolve; });
  let releaseLocalWaiting!: () => void, localWaitingTurn: string | undefined;
  const localWaiting = new Promise<void>(resolve => { releaseLocalWaiting = resolve; });
  let releaseUnconfirmed!: () => void, unconfirmedTurn: string | undefined;
  const unconfirmed = new Promise<void>(resolve => { releaseUnconfirmed = resolve; });
  let releaseEnding!: () => void, endingTurn: string | undefined;
  const ending = new Promise<void>(resolve => { releaseEnding = resolve; });
  const cancelled: string[] = [];
  const brain = { id: "voice-fixture", name: "Voice fixture", readiness: { state: "ready" }, config: DEFAULT_CONFIG, messages } as BrainDocument;
  const gateway = new MobileGateway({ root, list: async () => [{ id: brain.id, name: brain.name, updatedAt: now } as BrainSummary],
    get: async () => brain }, { ingestPaths: async () => { throw new Error("Voice must not start a learning job."); } }, Object.assign(new EventEmitter(), {
    cancel: (id: string, turnId: string) => {
      if (id !== brain.id || waitingTurn !== turnId && localWaitingTurn !== turnId && endingTurn !== turnId) return 0;
      cancelled.push(turnId);
      if (waitingTurn === turnId) releaseWaiting();
      if (endingTurn === turnId) releaseEnding();
      return 1;
    },
    async sendMobileTurn(id: string, input: string, _signal: AbortSignal, turnId: string, admit: () => Promise<void>) {
      await admit(); requests.push({ brainId: id, text: input });
      if (input === "Rejected voice turn") throw new Error("The fixture rejected this reply before committing it.");
      if (input === "Wait for interruption") { waitingTurn = turnId; await waiting; }
      if (input === "Wait for local speech") { localWaitingTurn = turnId; await localWaiting; }
      if (input === "End this voice turn") { endingTurn = turnId; await ending; }
      const humanMessage = { id: `in-${turnId}`, role: "human", content: input, createdAt: now, turnId } as ChatMessage;
      const brainMessage = { id: `out-${turnId}`, role: "brain", content: "The saved Omni reply.", createdAt: now, turnId } as ChatMessage;
      messages.push(humanMessage, brainMessage);
      return { brain, humanMessage, brainMessage, proposedActions: [], trace: { id: turnId, createdAt: now, input, seed: 1, runtime: "adaptive-core" as const,
        activatedConcepts: [], recalledIdeas: [], driveScores: { novelty: 0, coherence: 0, curiosity: 0 }, steps: [], branches: 1, selectedBranch: 0, note: "Inert voice contract" } };
    }
  }));
  const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME, timeout: 8000 });
  try {
    const pairing = await gateway.startPairing({ allowLan: false }), page = await browser.newPage({ locale: "en-GB" });
    page.setDefaultTimeout(4000);
    await page.addInitScript(() => {
      type Result = { resultIndex: number; results: (Array<{ transcript: string }> & { isFinal: boolean })[] };
      type RecognitionError = { error: string };
      let receive: ((result: Result) => void) | null = null, last: ((result: Result) => void) | null = null, end: (() => void) | null = null,
        recognitionEnd: (() => void) | null = null, failRecognition: ((event: RecognitionError) => void) | null = null;
      const fixture: VoiceFixture = { listening: 0, spoken: [], cancelled: 0, level: 0, detectorEnabled: false, localSpeechInstalled: false,
        localSpeechInstalls: [], readySpeechChecks: [], microphoneRequests: 0, normalStarts: [], duplexStarts: 0, samples: 0,
        say(text, final = true) { receive?.({ resultIndex: 0, results: [Object.assign([{ transcript: text }], { isFinal: final })] }); },
        late() { last?.({ resultIndex: 0, results: [Object.assign([{ transcript: "No stale speech" }], { isFinal: true })] }); },
        finished() { end?.(); },
        recognitionEnded() { recognitionEnd?.(); },
        recognitionError(error) { failRecognition?.({ error }); }
      };
      Object.defineProperty(window, "omniVoiceFixture", { value: fixture });
      Object.defineProperty(window, "SpeechRecognition", { value: class {
        static async available(options: LocalSpeechOptions) {
          if (!fixture.localSpeechInstalled) return "downloadable";
          fixture.readySpeechChecks.push(options);
          return "available";
        }
        static async install(options: LocalSpeechOptions) {
          const click = window.event;
          fixture.localSpeechInstalls.push({ options, trustedClick: click?.type === "click" && click.isTrusted &&
            click.target instanceof Element && click.target.closest("#prepare-local-speech") !== null,
            userActivation: navigator.userActivation.isActive });
          // Model one failed browser download; only another explicit attempt can succeed.
          fixture.localSpeechInstalled = fixture.localSpeechInstalls.length > 1;
          return fixture.localSpeechInstalled;
        }
        processLocally = false;
        onresult: ((result: Result) => void) | null = null;
        onend: (() => void) | null = null;
        onerror: ((event: RecognitionError) => void) | null = null;
        start(input?: typeof track) {
          if (input === track && this.processLocally) fixture.duplexStarts++;
          if (!input) fixture.normalStarts.push(this.processLocally);
          fixture.listening++;
          receive = last = this.onresult;
          recognitionEnd = this.onend;
          failRecognition = this.onerror;
        }
        abort() { receive = null; }
      } });
      Object.defineProperty(window, "SpeechSynthesisUtterance", { value: class { onend: (() => void) | null = null; constructor(readonly text: string) {} } });
      Object.defineProperty(window, "speechSynthesis", { value: {
        speak(value: { text: string; onend: () => void; onstart?: () => void }) { fixture.spoken.push(value.text); end = value.onend; value.onstart?.(); },
        cancel() { fixture.cancelled++; }
      } });
      const track = {
        get enabled() { return fixture.detectorEnabled; }, set enabled(active: boolean) { fixture.detectorEnabled = active; },
        kind: "audio", readyState: "live", getSettings: () => ({ echoCancellation: true }), stop() { fixture.detectorEnabled = false; }
      };
      Object.defineProperty(navigator.mediaDevices, "getUserMedia", { value: async () => {
        fixture.microphoneRequests++;
        return { getTracks: () => [track], getAudioTracks: () => [track] };
      } });
      const node = () => ({ connect() {}, disconnect() {} });
      Object.defineProperty(window, "AudioContext", { value: class {
        state = "running"; destination = {}; close = async () => {};
        createMediaStreamSource = node; createGain = () => ({ ...node(), gain: { value: 1 } });
        createAnalyser = () => ({ ...node(), fftSize: 1024, getFloatTimeDomainData(samples: Float32Array) {
          fixture.samples++;
          for (let i = 0; i < samples.length; ++i) samples[i] = i % 2 ? fixture.level : -fixture.level;
        } });
      } });
    });
    await page.goto(`http://127.0.0.1:${pairing.port}/companion/`);
    const setupSpeech = page.getByRole("button", { name: "Set up on-device speech", exact: true });
    expect(await setupSpeech.isVisible()).toBe(false);
    await page.getByLabel("One-time code").fill(pairing.code);
    await page.getByRole("button", { name: "Pair", exact: true }).click();
    await page.getByRole("status").filter({ hasText: "Connected to Studio." }).waitFor();
    const handsFree = page.getByLabel("Hands-free interrupt");
    expect(await handsFree.isChecked()).toBe(false);
    expect(await setupSpeech.isVisible()).toBe(true);
    const read = () => page.evaluate(() => {
      const f = (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture;
      return { spoken: f.spoken, listening: f.listening, cancelled: f.cancelled, detectorEnabled: f.detectorEnabled,
        duplexStarts: f.duplexStarts, samples: f.samples, microphoneRequests: f.microphoneRequests,
        localSpeechInstalls: f.localSpeechInstalls, readySpeechChecks: f.readySpeechChecks, normalStarts: f.normalStarts };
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
    expect((await read()).normalStarts).toEqual([false]);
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
    const beforeOptIn = await read();
    await handsFree.check();
    await setupSpeech.waitFor();
    await expect.poll(() => setupSpeech.isEnabled()).toBe(true);
    const afterOptIn = await read();
    expect(afterOptIn.localSpeechInstalls).toEqual([]);
    expect(afterOptIn.microphoneRequests).toBe(beforeOptIn.microphoneRequests);
    expect(afterOptIn.listening).toBe(beforeOptIn.listening);
    await setupSpeech.evaluate(button => (button as HTMLButtonElement).click());
    expect((await read()).localSpeechInstalls).toEqual([]);
    page.once("dialog", dialog => { void dialog.accept(); }); await start.click();
    await expect.poll(async () => (await read()).listening).toBe(3);
    expect(await setupSpeech.isVisible()).toBe(false);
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
    await page.getByRole("button", { name: "End voice conversation" }).click();
    await page.evaluate(() => {
      (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.level = 0;
    });
    const beforeSetup = await read(), requestsBeforeSetup = requests.length;
    expect(beforeSetup.localSpeechInstalls).toEqual([]);
    const setupStatus = page.locator("#local-speech-setup-status");
    const speechOptions = { langs: ["en-GB"], processLocally: true };
    const expectedInstall = { options: speechOptions, trustedClick: true, userActivation: true };
    await setupSpeech.click();
    await expect.poll(async () => (await read()).localSpeechInstalls).toEqual([expectedInstall]);
    await expect.poll(() => setupSpeech.isEnabled()).toBe(true);
    expect(await setupStatus.isVisible()).toBe(true);
    expect(await setupStatus.textContent()).not.toContain("On-device speech is ready.");
    await handsFree.uncheck();
    await setupSpeech.waitFor();
    expect((await read()).localSpeechInstalls).toEqual([expectedInstall]);
    await setupSpeech.click();
    await setupStatus.getByText("On-device speech is ready.", { exact: true }).waitFor();
    const afterSetup = await read();
    expect(afterSetup.localSpeechInstalls).toEqual([expectedInstall, expectedInstall]);
    expect(afterSetup.readySpeechChecks).toContainEqual(speechOptions);
    expect(afterSetup.microphoneRequests).toBe(beforeSetup.microphoneRequests);
    expect(afterSetup.listening).toBe(beforeSetup.listening);
    expect(requests).toHaveLength(requestsBeforeSetup);
    expect(await draft.inputValue()).toBe("Unsent typed draft");

    let localConsent = "";
    page.once("dialog", dialog => { localConsent = dialog.message(); void dialog.accept(); });
    await start.click();
    expect(localConsent).toMatch(/on (?:this )?device|on-device|locally/i);
    expect(localConsent).not.toMatch(/may process.*online/i);
    await expect.poll(async () => (await read()).normalStarts).toEqual([...afterSetup.normalStarts, true]);
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.recognitionEnded(); });
    await page.getByRole("button", { name: "Listen again" }).click();
    const localStarts = [...afterSetup.normalStarts, true, true];
    await expect.poll(async () => (await read()).normalStarts).toEqual(localStarts);
    await page.evaluate(() => {
      (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.recognitionError("language-not-supported");
    });
    await setupSpeech.waitFor();
    expect(await start.isVisible()).toBe(true);
    expect(await page.getByRole("button", { name: "End voice conversation" }).isVisible()).toBe(false);
    expect(await page.locator("#voice-conversation-status").textContent()).toMatch(/on-device.*unavailable/i);
    await execute("late");
    expect(requests).toHaveLength(requestsBeforeSetup);
    await setupSpeech.click();
    await setupStatus.getByText("On-device speech is ready.", { exact: true }).waitFor();
    expect((await read()).normalStarts).toEqual(localStarts);
    expect((await read()).microphoneRequests).toBe(afterSetup.microphoneRequests);
    await handsFree.check();
    const listeningBeforeDuplex = (await read()).listening;
    page.once("dialog", dialog => { void dialog.accept(); }); await start.click();
    await expect.poll(async () => (await read()).listening).toBe(listeningBeforeDuplex + 1);
    await execute("final");
    await expect.poll(async () => (await read()).duplexStarts).toBe(1);
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.level = 0.24; });
    await page.waitForFunction(() => document.querySelector("#voice-conversation-status")?.textContent?.startsWith("Recognizing"));
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.say("the saved Omni reply"); });
    expect(requests).toHaveLength(5);
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.recognitionEnded(); });
    expect((await read()).cancelled).toBe(2);
    await expect.poll(async () => (await read()).duplexStarts).toBe(2);
    const loudSamples = (await read()).samples;
    await expect.poll(async () => (await read()).samples).toBeGreaterThanOrEqual(loudSamples + 12);
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.say("Do not accept the previous cue"); });
    expect(requests).toHaveLength(5);
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.level = 0; });
    const quietSamples = (await read()).samples;
    await expect.poll(async () => (await read()).samples).toBeGreaterThanOrEqual(quietSamples + 4);
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.level = 0.24; });
    await page.waitForFunction(() => document.querySelector("#voice-conversation-status")?.textContent?.startsWith("Recognizing"));
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.say("My next question"); });
    await expect.poll(() => requests.map(request => request.text)).toContain("My next question");
    expect((await read()).cancelled).toBe(3);
    await expect.poll(async () => (await read()).spoken).toHaveLength(4);
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.level = 0; });
    await execute("finished");
    const incomingStart = (await read()).duplexStarts;
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.say("Wait for local speech"); });
    await expect.poll(() => localWaitingTurn).toBeDefined();
    await expect.poll(async () => (await read()).duplexStarts).toBe(incomingStart + 1);
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.level = 0.24; });
    await expect.poll(() => cancelled).toEqual([waitingTurn, localWaitingTurn]);
    await page.evaluate(() => {
      const f = (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture;
      f.say("Do not send an interim interruption", false);
      f.say("Keep the first interruption");
      f.say("Do not duplicate the interruption");
      f.level = 0;
    });
    expect(requests.map(request => request.text)).not.toContain("Keep the first interruption");
    releaseLocalWaiting();
    await expect.poll(() => requests.slice(6).map(request => request.text)).toEqual(["Wait for local speech", "Keep the first interruption"]);
    await expect.poll(async () => (await read()).spoken).toHaveLength(5); // No obsolete reply was spoken after Stop.
    expect(await draft.inputValue()).toBe("Unsent typed draft");
    await execute("finished");
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.say("End this voice turn"); });
    await expect.poll(() => endingTurn).toBeDefined();
    await page.getByRole("button", { name: "End voice conversation" }).click();
    await expect.poll(() => cancelled, { timeout: 1800 }).toEqual([waitingTurn, localWaitingTurn, endingTurn]);
    await execute("late");
    expect((await read()).spoken).toHaveLength(5);
    expect(await draft.inputValue()).toBe("Unsent typed draft");
    page.once("dialog", dialog => { void dialog.accept(); }); await start.click();
    await page.locator("#voice-conversation-status").getByText(/^Listening/).waitFor();
    await page.route(`**/v1/brains/${brain.id}/chat`, async route => {
      const body = route.request().postDataJSON();
      if (body.input !== "Wait without a terminal") { await route.continue(); return; }
      unconfirmedTurn = body.turnId;
      await unconfirmed;
      await route.fulfill({ contentType: "application/x-ndjson", body: JSON.stringify({ type: "stream", event: {
        type: "chat-input-accepted", brainId: brain.id, turnId: unconfirmedTurn
      } }) + "\n" }).catch(() => undefined);
    });
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.say("Wait without a terminal"); });
    await expect.poll(() => unconfirmedTurn).toBeDefined();
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.level = 0.24; });
    await page.waitForFunction(() => /Interrupting the current|confirm Stop|confirm the current reply/.test(
      document.querySelector("#voice-conversation-status")?.textContent ?? ""));
    await page.evaluate(() => { (window as unknown as { omniVoiceFixture: VoiceFixture }).omniVoiceFixture.say("Do not send on incomplete transport"); });
    releaseUnconfirmed();
    await page.locator("#voice-conversation-status").getByText(/did not confirm the previous turn ended safely/).waitFor();
    expect(requests).toHaveLength(9);
    expect((await read()).spoken).toHaveLength(5);
    const peer = (await gateway.status()).devices[0];
    expect(peer).toBeDefined();
    await gateway.revoke(peer!.id);
    await page.getByRole("status").filter({ hasText: "Disconnected." }).waitFor({ timeout: 7000 });
    expect(await setupSpeech.isVisible()).toBe(false);
    await execute("late"); expect(requests).toHaveLength(9);
  } finally {
    releaseWaiting();
    releaseLocalWaiting();
    releaseUnconfirmed();
    releaseEnding();
    await browser.close(); await gateway.stop(); await rm(root, { recursive: true, force: true });
  }
}, 24_000);
