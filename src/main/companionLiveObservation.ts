import type { IncomingMessage } from "node:http";
import { createHash, randomBytes, timingSafeEqual } from "node:crypto";
import type { RuntimeJobManager } from "./brainService";
import type { LiveObservationPacket, LiveObservationPermissionSource, LiveObservationSession,
  LiveObservationSessionStartRequest } from "../shared/types";

export type CompanionObservationHost = Pick<RuntimeJobManager, "startObservation" | "pushObservation" | "stopObservation" | "cancelObservation">;
type Source = Exclude<LiveObservationPermissionSource, "mixed">;
type Owner = () => boolean;
const SESSION_IDLE_MS = 22_000;
const BROADCAST_LAUNCH_SECONDS = 20;
const BROADCAST_SECONDS = 15 * 60;
const PCM = "audio/pcm-f32le";
const PNG = "image/png";
const PNG_HEADER = Buffer.from("89504e470d0a1a0a", "hex");

export class CompanionObservationError extends Error {
  constructor(readonly status: number, message: string) { super(message); }
}

function within(input: unknown, low: number, high: number): input is number {
  return typeof input === "number" && Number.isSafeInteger(input) && input >= low && input <= high;
}

function startRequest(brainId: string, body: Record<string, unknown>): LiveObservationSessionStartRequest {
  const { source, confirmed, width, height, fps, sampleRate } = body;
  const mic = source === "microphone";
  if (confirmed !== true || (!mic && source !== "camera" && source !== "screen") ||
      Object.keys(body).sort().join(",") !== (mic ? "confirmed,sampleRate,source" : "confirmed,fps,height,source,width") ||
      (mic ? !within(sampleRate, 8000, 96000) : !within(width, 1, 320) || !within(height, 1, 180) || fps !== 1)) {
    throw new CompanionObservationError(400, "Confirm a microphone, camera, or screen source at the supported live fallback format.");
  }
  return { brainId, permission: { source, scope: "session", granted: true, grantedAt: new Date().toISOString() },
    retention: "working", modalities: [mic ? "audio" : "image"], maxInFlight: 1,
    capture: { mode: "auto", benchmarkClass: "fallback",
      ...(mic ? { audioSampleRate: Number(sampleRate) } :
        { width: Number(width), height: Number(height), sourceNativeWidth: Number(width), sourceNativeHeight: Number(height), sourceNativeFps: 1, fps: 1 })
    }
  };
}

interface Observation {
  session: LiveObservationSession;
  deviceId: string;
  source: Source;
  next: number;
  busy: boolean;
  timer?: NodeJS.Timeout;
  closing?: true;
  retirement?: Promise<LiveObservationSession>;
  broadcast?: { launch?: BroadcastCredential; transport?: BroadcastCredential; stopHandoff?: BroadcastCredential };
}

interface BroadcastCredential { readonly hash: Buffer; readonly deadline: number }

const credentialHash = (value: string) => createHash("sha256").update(value).digest();

function broadcastCredential(seconds: number) {
  const token = randomBytes(32).toString("base64url");
  return { token, credential: { hash: credentialHash(token), deadline: performance.now() + seconds * 1000 } };
}

async function exactPacket(request: IncomingMessage, observation: Observation): Promise<Buffer> {
  const rawLength = request.headers["content-length"], length = typeof rawLength === "string" && /^[1-9]\d*$/u.test(rawLength)
    ? Number(rawLength) : NaN;
  if (!Number.isSafeInteger(length)) throw new CompanionObservationError(400, "A live frame needs its exact byte length.");
  if (length > observation.session.maxPacketBytes) throw new CompanionObservationError(413, "The frame exceeds Studio’s live byte budget.");
  const mic = observation.source === "microphone";
  if (request.headers["content-type"] !== (mic ? PCM : PNG))
    throw new CompanionObservationError(400, "The live frame did not match the selected sensor format.");
  const capture = observation.session.capture;
  if (mic ? length % 4 !== 0 || length > capture.audioSampleRate! * 2 : length < 24) {
    throw new CompanionObservationError(400, "The live frame did not match the selected sensor window.");
  }
  const bytes = Buffer.alloc(length);
  let offset = 0;
  for await (const value of request) {
    const chunk = Buffer.isBuffer(value) ? value : Buffer.from(value);
    if (offset + chunk.length > length) throw new CompanionObservationError(400, "The live frame was larger than declared.");
    chunk.copy(bytes, offset); offset += chunk.length;
  }
  if (offset !== length) throw new CompanionObservationError(400, "The live frame ended before its declared length.");
  if (mic) {
    for (let i = 0; i < bytes.length; i += 4) {
      const sample = bytes.readFloatLE(i);
      if (!Number.isFinite(sample) || Math.abs(sample) > 1)
        throw new CompanionObservationError(400, "Microphone samples must be finite and normalized.");
    }
  } else if (!bytes.subarray(0, 8).equals(PNG_HEADER) || bytes.readUInt32BE(8) !== 13 ||
      bytes.toString("ascii", 12, 16) !== "IHDR" || bytes.readUInt32BE(16) !== capture.width || bytes.readUInt32BE(20) !== capture.height) {
    throw new CompanionObservationError(400, "The PNG frame did not match the negotiated capture dimensions.");
  }
  return bytes;
}

/** Companion ownership only. Native planning, decoder admission and cleanup remain in RuntimeJobManager. */
export class CompanionLiveObservations {
  private readonly active = new Map<string, Observation>();
  private readonly occupied = new Set<string>();
  private readonly pending = new Map<Promise<unknown>, string>();

  constructor(private readonly host: CompanionObservationHost) {}

  async start(brainId: string, deviceId: string, body: Record<string, unknown>, current: Owner, broadcast = false) {
    const request = startRequest(brainId, body);
    if (broadcast && request.permission.source !== "screen")
      throw new CompanionObservationError(400, "An iOS broadcast can only share the screen.");
    // Register before calling the host so pairing and listener shutdown can
    // join even an admission that has not returned a session ID yet.
    const admission = Promise.resolve().then(() => this.admit(request, deviceId, current, broadcast));
    this.pending.set(admission, deviceId);
    try { return await admission; }
    finally { this.pending.delete(admission); }
  }

  private async admit(request: LiveObservationSessionStartRequest, deviceId: string, current: Owner, broadcast: boolean) {
    const { brainId } = request;
    if (!current()) throw new CompanionObservationError(409, "The companion pairing ended.");
    if (this.occupied.has(brainId)) throw new CompanionObservationError(409, "This brain already has a companion observation.");
    this.occupied.add(brainId);
    let opened: LiveObservationSession | undefined, recorded = false;
    try {
      const session = opened = await this.host.startObservation(request);
      const capture = session.capture, source = request.permission.source as Source;
      if (!current() || session.brainId !== brainId || session.state !== "active" || session.retention !== "working" ||
          session.permission.source !== source || session.modalities.length !== 1 || session.modalities[0] !== request.modalities[0] ||
          !within(session.maxPacketBytes, 1, Number.MAX_SAFE_INTEGER) || !within(capture.revision, 0, Number.MAX_SAFE_INTEGER) ||
          (source === "microphone" ? capture.audioSampleRate !== request.capture!.audioSampleRate :
            !within(capture.width, 1, request.capture!.width!) || !within(capture.height, 1, request.capture!.height!) || capture.fps !== 1) ||
          this.active.has(session.id)) {
        throw new CompanionObservationError(409, "Studio did not admit the exact selected working observation.");
      }
      const observation: Observation = { session, deviceId, source, next: 0, busy: false };
      const launch = broadcast ? broadcastCredential(BROADCAST_LAUNCH_SECONDS) : undefined;
      if (launch) observation.broadcast = { launch: launch.credential };
      this.active.set(session.id, observation);
      recorded = true; this.touch(observation);
      return { schemaVersion: 1, sessionId: session.id, brainId, source, retention: "working",
        maxPacketBytes: session.maxPacketBytes, ...(source === "microphone" ? { sampleRate: capture.audioSampleRate }
          : { width: capture.width, height: capture.height, fps: capture.fps }),
        ...(launch ? { broadcastLaunchToken: launch.token, broadcastLaunchTtlSeconds: BROADCAST_LAUNCH_SECONDS } : {}) };
    } catch (error) {
      if (opened?.brainId === brainId && !this.active.has(opened.id)) {
        const closing: Observation = { session: opened, deviceId, source: request.permission.source as Source, next: 0, busy: false };
        this.active.set(opened.id, closing); recorded = true;
        await this.finish(closing, true).catch(() => undefined);
      }
      if (error instanceof CompanionObservationError) throw error;
      console.warn("Studio refused a companion observation:", error);
      throw new CompanionObservationError(409, "Studio refused this live observation. Check the loaded brain and capture settings on Studio.");
    } finally { if (!recorded) this.occupied.delete(brainId); }
  }

  async push(brainId: string, deviceId: string, id: string, request: IncomingMessage, current: Owner) {
    const record = this.requireOwner(brainId, deviceId, id);
    if (record.broadcast) throw new CompanionObservationError(409, "Start this screen share in the iOS broadcast picker.");
    return this.pushFrame(record, request, current);
  }

  claimBroadcast(brainId: string, id: string, token: string, current: (deviceId: string) => boolean) {
    const record = this.requireBroadcast(brainId, id, token, "launch", current);
    const transport = broadcastCredential(BROADCAST_SECONDS);
    // A system Stop can cross the claim acknowledgement. Consume the launch
    // authority now, keeping only its exact stop-only hash for one idle window.
    record.broadcast = { transport: transport.credential,
      stopHandoff: { hash: record.broadcast!.launch!.hash, deadline: performance.now() + SESSION_IDLE_MS } };
    this.touch(record);
    return { schemaVersion: 1, brainId, sessionId: id, broadcastToken: transport.token, broadcastTtlSeconds: BROADCAST_SECONDS };
  }

  async pushBroadcast(brainId: string, id: string, token: string, request: IncomingMessage,
      current: (deviceId: string) => boolean) {
    const record = this.requireBroadcast(brainId, id, token, "transport", current);
    // The extension demonstrably received its transport token.
    delete record.broadcast!.stopHandoff;
    return this.pushFrame(record, request, () => current(record.deviceId) &&
      (record.broadcast?.transport?.deadline ?? 0) > performance.now());
  }

  async stopBroadcast(brainId: string, id: string, token: string, current: (deviceId: string) => boolean) {
    const record = this.requireBroadcast(brainId, id, token, "stop", current);
    return this.stop(record.session.brainId, record.deviceId, record.session.id);
  }

  private requireBroadcast(brainId: string, id: string, token: string, kind: "launch" | "transport" | "stop",
      current: (deviceId: string) => boolean): Observation {
    const record = this.active.get(id), broadcast = record?.broadcast;
    const credentials = kind === "stop" ? [broadcast?.transport, broadcast?.launch, broadcast?.stopHandoff] : [broadcast?.[kind]];
    const now = performance.now(), hash = credentialHash(token);
    if (!record || record.source !== "screen" || record.session.brainId !== brainId || !current(record.deviceId) ||
        record.closing && kind !== "stop" || !credentials.some(candidate => candidate && now < candidate.deadline && timingSafeEqual(candidate.hash, hash))) {
      throw new CompanionObservationError(401, "This iOS screen broadcast ticket is no longer valid.");
    }
    return record;
  }

  private async pushFrame(record: Observation, request: IncomingMessage, current: Owner) {
    const { id, brainId } = record.session;
    if (record.closing) throw new CompanionObservationError(409, "This live observation is stopping. No new frames are accepted.");
    if (record.busy) throw new CompanionObservationError(409, "Wait for the previous live frame.");
    record.busy = true;
    try {
      const data = await exactPacket(request, record);
      if (!current() || this.active.get(id) !== record || record.closing)
        throw new CompanionObservationError(409, "The observation ended before this frame arrived.");
      this.touch(record);
      const { capture } = record.session, mic = record.source === "microphone";
      const packet: LiveObservationPacket = { sessionId: id, captureRevision: capture.revision, sequence: record.next++,
        modality: mic ? "audio" : "image", mimeType: mic ? PCM : PNG, timestampMs: performance.now(), data,
        settings: mic ? { sampleRate: capture.audioSampleRate, channels: 1 } : { width: capture.width, height: capture.height } };
      const result = await this.host.pushObservation(packet);
      if (!current() || this.active.get(id) !== record || record.closing ||
          result.session.id !== id || result.session.brainId !== brainId ||
          result.session.state !== "active" || result.session.retention !== "working" || result.session.capture.revision !== capture.revision) {
        throw new CompanionObservationError(409, "The live observation changed before Studio confirmed this frame.");
      }
      this.touch(record);
      return { schemaVersion: 1, accepted: result.accepted, ...(result.reason ? { reason: result.reason } : {}),
        packetsAccepted: result.session.packetsAccepted, sequence: packet.sequence };
    } catch (error) {
      if (error instanceof CompanionObservationError) {
        if (error.status === 409) void this.finish(record, true).catch(() => undefined);
        throw error;
      }
      console.warn("Studio refused a companion observation frame:", error);
      void this.finish(record, true).catch(() => undefined);
      throw new CompanionObservationError(409, "Studio could not accept the live frame. Check the active capture on Studio.");
    } finally { record.busy = false; }
  }

  async stop(brainId: string, deviceId: string, id: string) {
    const record = this.requireOwner(brainId, deviceId, id);
    const stopped = await this.finish(record, false).catch(() => undefined);
    if (stopped?.id !== id || !["stopped", "cancelled"].includes(stopped.state))
      throw new CompanionObservationError(409, "Studio did not confirm that this observation ended.");
    return { schemaVersion: 1, state: stopped.state };
  }

  async cancelDevice(deviceId?: string) {
    const pending = [...this.pending].filter(([, owner]) => deviceId === undefined || owner === deviceId)
      .map(([admission]) => admission);
    const closing = [...this.active.values()].filter(record => deviceId === undefined || record.deviceId === deviceId)
      .map(record => this.finish(record, true));
    await Promise.allSettled([...pending, ...closing]);
  }

  private requireOwner(brainId: string, deviceId: string, id: string) {
    const record = this.active.get(id);
    if (!record || record.session.brainId !== brainId || record.deviceId !== deviceId)
      throw new CompanionObservationError(404, "This companion does not own that live observation.");
    return record;
  }

  private touch(record: Observation) {
    if (record.closing) return;
    clearTimeout(record.timer);
    const deadline = record.broadcast?.transport?.deadline ?? record.broadcast?.launch?.deadline;
    const left = deadline === undefined ? SESSION_IDLE_MS : Math.max(1, Math.min(SESSION_IDLE_MS, deadline - performance.now()));
    record.timer = setTimeout(() => void this.finish(record, true).catch(() => undefined), left).unref();
  }

  private async finish(record: Observation, cancel: boolean): Promise<LiveObservationSession | undefined> {
    const { id, brainId } = record.session;
    if (this.active.get(id) !== record) return;
    if (record.retirement) return record.retirement;
    record.closing = true; clearTimeout(record.timer);
    const terminal = (session: LiveObservationSession) => {
      if (session.id !== id || session.brainId !== brainId || !["stopped", "cancelled"].includes(session.state))
        throw new Error("Studio did not confirm the exact terminated observation.");
      return session;
    };
    const task = (async () => {
      let stopped: LiveObservationSession;
      try { stopped = terminal(await (cancel ? this.host.cancelObservation(id) : this.host.stopObservation(id))); }
      catch (error) {
        if (cancel) throw error;
        stopped = terminal(await this.host.cancelObservation(id));
      }
      this.active.delete(id); this.occupied.delete(brainId);
      return stopped;
    })().finally(() => {
      record.retirement = undefined;
      if (this.active.get(id) === record) {
        // A failed worker acknowledgement does not drop the exact session or
        // reenable frames: Stop/revocation can retry the same retirement.
        record.timer = setTimeout(() => void this.finish(record, true).catch(() => undefined), 3000).unref();
      }
    });
    record.retirement = task;
    return task;
  }
}
