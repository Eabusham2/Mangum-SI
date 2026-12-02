import { randomUUID } from "node:crypto";
import type { RouterSpikeActivity, RouterSpikeQuery } from "../shared/routerActivity";
import { checkedRouterSpikeActivity } from "./routerSpikeProtocol";

const CHANNELS = 16;
const MAX_CHANNELS = 64;
const MAX_CHANNEL_INDEX = 0x7fff_ffff;
const PAGE_SIZE = 24;
const DEFAULT_CONTACT_PAGE_SIZE = 16;
const MAX_CONTACT_PAGE_SIZE = 128; // Studio's existing live-selection limit.
const MAX_CONTACT_OFFSET = 65_535;
const CAPTURE_LIFETIME_MS = 60_000;
const IDLE_TIMEOUT_MS = 10_000;
const START_TIMEOUT_MS = 6_000;
const POLL_INTERVAL_MS = 500;
const START_INTERVAL_MS = 1000;
const MAX_CAPTURES = 8;

export interface CompanionRouterActivityHost {
  routerActivity(brainId: string, query: RouterSpikeQuery, signal?: AbortSignal): Promise<unknown>;
}

export class CompanionRouterActivityError extends Error {
  constructor(readonly status: 400 | 404 | 409 | 429, message: string) { super(message); }
}

interface Capture {
  id: string;
  brainId: string;
  deviceId: string;
  start: number;
  count: number;
  contacts: boolean;
  contactOffset: number;
  contactPageSize: number;
  contactTotal?: number;
  expires: number;
  controller: AbortController;
  timer?: NodeJS.Timeout;
  starting?: Promise<RouterSpikeActivity>;
  retiring?: Promise<void>;
  epoch?: string;
  afterSequence: number;
  transmissionEpoch?: string;
  afterTransmissionSequence: number;
  channelCount: number;
  nextPoll: number;
  polling: boolean;
}

const unavailable = (brainId: string, captureId: string | null, reason: string) => ({
  schemaVersion: 1, brainId, captureId, available: false, active: false,
  channelStart: 0, channelCount: 0, frames: [], droppedFrames: 0, reason
});

function unavailableReason(result: RouterSpikeActivity): string {
  switch (result.reason) {
    case "router-spike-capture-busy": return "Studio or another companion is already observing this router.";
    case "brain-not-loaded-no-inspection-model-created": return "Load this brain in Studio before observing its live router.";
    case "no-real-LIF-population-on-this-owner": return "This loaded owner does not expose an observable LIF router.";
    case "router-contact-offset-out-of-range": return "That contact offset is beyond the selected channel range.";
    default: return "The actual router observation is no longer available.";
  }
}

/** The companion owns only its expiring observation handle. Private engine
 * epochs, contact IDs and raw input operands are never sent over HTTP. */
export class CompanionRouterActivity {
  private readonly captures = new Map<string, Capture>();
  private readonly nextStarts = new Map<string, number>();

  constructor(private readonly host: CompanionRouterActivityHost) {}

  private query(capture: Capture, enabled: boolean, contactOffset = capture.contactOffset): RouterSpikeQuery {
    const query = { captureId: capture.id, enabled, start: capture.start, count: capture.count, pageSize: PAGE_SIZE,
      ...(capture.contacts ? { contactOffset, contactPageSize: capture.contactPageSize,
        transmissionPageSize: PAGE_SIZE } : { contactPageSize: 1, transmissionPageSize: 1 }) };
    return capture.epoch === undefined ? { ...query, nonReplacingLeaseMs: CAPTURE_LIFETIME_MS,
      ...(capture.contacts ? { leasedContactTransmissions: true as const } : {}) }
      : { ...query, epoch: capture.epoch, afterSequence: capture.afterSequence,
        ...(capture.transmissionEpoch && contactOffset === capture.contactOffset ? { transmissionEpoch: capture.transmissionEpoch,
          afterTransmissionSequence: capture.afterTransmissionSequence } : {}) };
  }

  private current(capture: Capture, current: () => boolean, signal: AbortSignal) {
    if (signal.aborted || !current() || this.captures.get(capture.id) !== capture || Date.now() >= capture.expires)
      throw new CompanionRouterActivityError(409, "The exact live router observation is no longer current.");
  }

  private touch(capture: Capture): void {
    clearTimeout(capture.timer);
    capture.timer = setTimeout(() => void this.retire(capture), Math.max(1, Math.min(IDLE_TIMEOUT_MS, capture.expires - Date.now()))).unref();
  }

  private retire(capture: Capture): Promise<void> {
    if (capture.retiring) return capture.retiring;
    const retired = Promise.resolve().then(async () => {
      // A request can disconnect just after allocation was offered. A late
      // successful start still supplies the only exact epoch we can stop.
      await capture.starting?.catch(() => undefined);
      if (capture.epoch !== undefined) {
        try { await this.host.routerActivity(capture.brainId, this.query(capture, false)); }
        catch { /* The independent worker lease expires even if Main lost the receipt/connection. */ }
      }
    });
    capture.retiring = retired;
    this.captures.delete(capture.id);
    clearTimeout(capture.timer);
    capture.controller.abort();
    return retired;
  }

  private find(brainId: string, deviceId: string, id: string): Capture {
    const capture = this.captures.get(id);
    if (!capture || capture.brainId !== brainId || capture.deviceId !== deviceId || capture.epoch === undefined)
      throw new CompanionRouterActivityError(404, "This live router observation is not active for the paired device and brain.");
    return capture;
  }

  private present(capture: Capture, result: RouterSpikeActivity) {
    if (result.channelStart !== capture.start || result.requestedCount !== capture.count || result.admittedCount < 1 ||
        result.admittedCount > capture.count || result.frames.length > PAGE_SIZE ||
        capture.channelCount !== 0 && capture.channelCount !== result.admittedCount)
      throw new Error("Router observation exceeded or changed its admitted viewport.");
    capture.channelCount = result.admittedCount;
    capture.afterSequence = result.nextSequence;
    const observed = capture.contacts && result.transmissionPage?.available === true ? result.transmissionPage : undefined;
    const snapshot = observed?.enabled && result.contactSnapshot?.available ? result.contactSnapshot : undefined;
    const total = snapshot?.totalContacts ?? undefined;
    if (capture.contactTotal !== undefined && total !== undefined && capture.contactTotal !== total)
      throw new Error("Router contact count changed during the leased capture.");
    capture.contactTotal = total;
    if (observed) {
      if (!observed.epoch || capture.transmissionEpoch && capture.transmissionEpoch !== observed.epoch)
        throw new Error("Router transmission selection changed during the leased capture.");
      capture.transmissionEpoch = observed.epoch;
      capture.afterTransmissionSequence = observed.nextSequence;
    }
    return { schemaVersion: 1, brainId: capture.brainId, captureId: capture.id, available: true, active: true,
      channelStart: capture.start, channelCount: capture.channelCount, droppedFrames: result.droppedFrames, reason: null,
      frames: result.frames.map(({ sequence, observedAtUnix, spikes }) => ({ sequence, observedAtUnix, spikes: [...spikes] })),
      ...(capture.contacts ? { transmissions: { available: observed?.enabled === true,
        ...(snapshot && total !== undefined ? { window: { offset: capture.contactOffset, count: snapshot.returned, total,
          hasPrevious: capture.contactOffset > 0,
          hasNext: snapshot.hasMore && capture.contactOffset + capture.contactPageSize <= MAX_CONTACT_OFFSET } } : {}),
        droppedRecords: observed?.droppedRecords ?? 0, events: (observed?.events ?? []).map(
          ({ sequence, observedAtUnix, sourceChannel, targetChannel, classification, effectiveContribution }) =>
            ({ sequence, observedAtUnix, sourceChannel, targetChannel, classification, effectiveContribution })) } } : {}) };
  }

  async start(brainId: string, deviceId: string, current: () => boolean, signal: AbortSignal, viewport: Record<string, unknown> = {}) {
    if (!current() || signal.aborted) throw new CompanionRouterActivityError(409, "The companion pairing is no longer valid.");
    const keys = Object.keys(viewport);
    const rangeChanged = Object.hasOwn(viewport, "start") || Object.hasOwn(viewport, "count");
    const { start, count } = rangeChanged ? viewport : { start: 0, count: CHANNELS };
    const contacts = viewport.transmissions === true;
    const contactOffset = viewport.contactOffset ?? 0;
    const contactPageSize = Object.hasOwn(viewport, "contactPageSize") ? viewport.contactPageSize : DEFAULT_CONTACT_PAGE_SIZE;
    if (Object.hasOwn(viewport, "contactPageSize") && !contacts || typeof contactPageSize !== "number" ||
        !Number.isSafeInteger(contactPageSize) || contactPageSize < 1 || contactPageSize > MAX_CONTACT_PAGE_SIZE)
      throw new CompanionRouterActivityError(400, "Choose between 1 and 128 contacts when observing transmissions.");
    if (keys.some(key => !["start", "count", "transmissions", "contactOffset", "contactPageSize"].includes(key)) ||
        Object.hasOwn(viewport, "transmissions") && typeof viewport.transmissions !== "boolean" ||
        Object.hasOwn(viewport, "contactOffset") && (!contacts || viewport.contactOffset === null) ||
        typeof contactOffset !== "number" || !Number.isSafeInteger(contactOffset) || contactOffset < 0 || contactOffset > MAX_CONTACT_OFFSET ||
        typeof start !== "number" || !Number.isSafeInteger(start) || start < 0 ||
        typeof count !== "number" || !Number.isSafeInteger(count) || count < 1 || count > MAX_CHANNELS ||
        start > MAX_CHANNEL_INDEX - count)
      throw new CompanionRouterActivityError(400, "Choose a nonnegative first channel and between 1 and 64 channels.");
    const now = Date.now();
    for (const [id, deadline] of this.nextStarts) if (now >= deadline) this.nextStarts.delete(id);
    if (this.nextStarts.has(deviceId)) throw new CompanionRouterActivityError(429, "Wait before requesting another live router observation.");
    if (this.captures.size >= MAX_CAPTURES || [...this.captures.values()].some(capture => capture.deviceId === deviceId || capture.brainId === brainId))
      return unavailable(brainId, null, "Studio or another companion is already observing this router.");
    this.nextStarts.set(deviceId, now + START_INTERVAL_MS);
    const capture: Capture = { id: randomUUID(), brainId, deviceId, start, count, contacts, contactOffset, contactPageSize, expires: now + CAPTURE_LIFETIME_MS,
      controller: new AbortController(), afterSequence: 0, afterTransmissionSequence: 0, channelCount: 0, nextPoll: 0, polling: false };
    this.captures.set(capture.id, capture);
    const abort = () => { void this.retire(capture); };
    signal.addEventListener("abort", abort, { once: true });
    const query = this.query(capture, true);
    const startSignal = AbortSignal.any([capture.controller.signal, AbortSignal.timeout(START_TIMEOUT_MS)]);
    capture.starting = Promise.resolve().then(async () => {
      startSignal.throwIfAborted();
      const result = checkedRouterSpikeActivity(await this.host.routerActivity(brainId, query, startSignal), brainId, query);
      capture.epoch = result.epoch ?? undefined;
      return result;
    });
    let keep = false;
    try {
      const result = await capture.starting;
      this.current(capture, current, signal);
      if (!result.available || !result.enabled || !capture.epoch) return unavailable(brainId, null, unavailableReason(result));
      const reply = this.present(capture, result);
      this.touch(capture); keep = true;
      return reply;
    } catch {
      this.current(capture, current, signal);
      return unavailable(brainId, null, "The loaded router could not start an observation. Check the brain in Studio.");
    } finally {
      signal.removeEventListener("abort", abort);
      if (!keep) await this.retire(capture);
    }
  }

  async poll(brainId: string, deviceId: string, id: string, current: () => boolean, signal: AbortSignal,
    direction?: "next" | "previous") {
    const capture = this.find(brainId, deviceId, id);
    this.current(capture, current, signal);
    const now = Date.now();
    if (capture.polling || now < capture.nextPoll)
      throw new CompanionRouterActivityError(429, "Live router requests are limited. Wait before polling again.");
    const contactOffset = direction === "previous" ? Math.max(0, capture.contactOffset - capture.contactPageSize)
      : direction === "next" ? capture.contactOffset + capture.contactPageSize : capture.contactOffset;
    if (direction && (!capture.contacts || capture.contactTotal === undefined || contactOffset === capture.contactOffset ||
        contactOffset >= capture.contactTotal || contactOffset > MAX_CONTACT_OFFSET))
      throw new CompanionRouterActivityError(409, "There is no additional contact window in that direction.");
    capture.polling = true;
    capture.nextPoll = now + POLL_INTERVAL_MS;
    const abort = () => { void this.retire(capture); };
    signal.addEventListener("abort", abort, { once: true });
    try {
      const query = this.query(capture, true, contactOffset);
      const result = checkedRouterSpikeActivity(await this.host.routerActivity(brainId, query,
        AbortSignal.any([signal, capture.controller.signal])), brainId, query);
      this.current(capture, current, signal);
      if (!result.available || !result.enabled) {
        await this.retire(capture);
        return unavailable(brainId, id, unavailableReason(result));
      }
      if (direction) {
        if (result.transmissionPage?.enabled !== true || !result.transmissionPage.epoch ||
            result.transmissionPage.epoch === capture.transmissionEpoch || result.contactSnapshot?.available !== true ||
            result.contactSnapshot.totalContacts !== capture.contactTotal)
          throw new Error("Router did not confirm the new contact window on the same capture.");
        capture.contactOffset = contactOffset;
        capture.transmissionEpoch = undefined;
        capture.afterTransmissionSequence = 0;
      }
      const reply = this.present(capture, result);
      this.touch(capture);
      return reply;
    } catch {
      const stillCurrent = !signal.aborted && current() && this.captures.get(id) === capture;
      await this.retire(capture);
      if (!stillCurrent) throw new CompanionRouterActivityError(409, "The exact live router observation is no longer current.");
      return unavailable(brainId, id, "The actual router observation is no longer available.");
    } finally {
      signal.removeEventListener("abort", abort);
      capture.polling = false;
    }
  }

  async stop(brainId: string, deviceId: string, id: string) {
    await this.retire(this.find(brainId, deviceId, id));
    return { schemaVersion: 1, brainId, captureId: id, active: false };
  }

  async cancelDevice(deviceId?: string): Promise<void> {
    if (deviceId === undefined) this.nextStarts.clear();
    else this.nextStarts.delete(deviceId);
    await Promise.all([...this.captures.values()].filter(capture => deviceId === undefined || capture.deviceId === deviceId)
      .map(capture => this.retire(capture)));
  }
}
