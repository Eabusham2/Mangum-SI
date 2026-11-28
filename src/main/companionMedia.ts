import { createHash, randomUUID } from "node:crypto";
import { once } from "node:events";
import { constants, type BigIntStats } from "node:fs";
import { open, type FileHandle } from "node:fs/promises";
import type { IncomingMessage, ServerResponse } from "node:http";
import type { MediaArtifactRegistry } from "./mediaArtifactRegistry";
import { authorizedMediaResponse } from "./mediaProtocol";

export type CompanionMediaHost = Pick<MediaArtifactRegistry, "listArtifacts" | "authorize">;
export class CompanionMediaError extends Error {
  constructor(readonly status: number, message: string) { super(message); }
}

interface Playback {
  brainId: string;
  deviceId: string;
  url: string;
  hash: string;
  bytes: number;
  mimeType: string;
  expiry: number;
}
interface MediaRow {
  id: string;
  modality: string;
  mimeType: string;
  bytes: number;
  createdAt: string;
  available: boolean;
  playbackId?: string;
}

const PAGE_SIZE = 20, LEASE_MS = 5 * 60_000, MAX_LEASES = 2048;
const MIME = /^(?:image\/(?:png|jpeg|webp|gif)|audio\/(?:wav|wave|x-wav|mpeg|mp4|ogg|opus|flac|webm|aac)|video\/(?:mp4|webm|quicktime|x-matroska))$/u;
const sameFile = (left: BigIntStats, right: BigIntStats) =>
  left.dev === right.dev && left.ino === right.ino && left.size === right.size &&
  left.mtimeNs === right.mtimeNs && left.ctimeNs === right.ctimeNs;

/** A paired client never receives a local path or underlying registry token. */
export class CompanionMedia {
  private readonly playback = new Map<string, Playback>();
  private readonly playing = new Map<string, Set<ServerResponse>>();
  constructor(private readonly host: CompanionMediaHost) {}

  async list(brainId: string, deviceId: string, params: URLSearchParams, current: () => boolean) {
    const cursor = params.get("cursor");
    if ([...params.keys()].some(key => key !== "cursor") || params.getAll("cursor").length > 1 ||
        cursor !== null && (!cursor || cursor.length > 16384 || /[\0\r\n]/u.test(cursor))) {
      throw new CompanionMediaError(400, "Choose an exact saved media page.");
    }
    const page = await this.host.listArtifacts(brainId, cursor ?? undefined, PAGE_SIZE).catch(() => {
      throw new CompanionMediaError(409, "Studio could not open this saved media page.");
    });
    if (!current() || page.brainId !== brainId)
      throw new CompanionMediaError(409, "The selected companion or brain changed.");
    this.prune();
    const rows = page.artifacts.slice(0, PAGE_SIZE).flatMap<MediaRow>(asset => {
      if (asset.brainId !== brainId || !MIME.test(asset.mimeType) ||
          !["image", "audio", "video"].includes(asset.modality) || !asset.mimeType.startsWith(asset.modality + "/") ||
          !Number.isSafeInteger(asset.bytes) || asset.bytes < 1) return [];
      const { id, modality, mimeType, bytes, createdAt } = asset;
      if (!asset.available || !asset.mediaUrl || !/^omni-media:\/\/artifact\//u.test(asset.mediaUrl) || !/^[a-f0-9]{64}$/u.test(asset.sha256))
        return [{ id, modality, mimeType, bytes, createdAt, available: false }];
      const playbackId = randomUUID();
      this.playback.set(playbackId, { brainId, deviceId, url: asset.mediaUrl, hash: asset.sha256, bytes, mimeType, expiry: Date.now() + LEASE_MS });
      return [{ id, modality, mimeType, bytes, createdAt, available: true, playbackId }];
    });
    this.prune();
    return { schemaVersion: 1, brainId, artifacts: rows, totalArtifacts: page.totalArtifacts,
      ...(page.nextCursor ? { nextCursor: page.nextCursor } : {}) };
  }

  async play(brainId: string, deviceId: string, id: string, request: IncomingMessage, response: ServerResponse, current: () => boolean) {
    const permit = this.playback.get(id);
    if (!permit || permit.brainId !== brainId || permit.deviceId !== deviceId || permit.expiry <= Date.now())
      throw new CompanionMediaError(404, "That saved media is not available in this companion session.");
    const active = this.playing.get(deviceId) ?? new Set<ServerResponse>();
    active.add(response); this.playing.set(deviceId, active);
    const stale = () => new CompanionMediaError(404, "Refresh this brain’s saved media list before opening the file.");
    const owns = () => current() && this.playback.get(id) === permit && !response.destroyed;
    let file: FileHandle | undefined, reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
    const abort = new AbortController(), close = () => { abort.abort(); void reader?.cancel().catch(() => undefined); };
    response.once("close", close);
    try {
      const asset = await this.host.authorize(permit.url).catch(() => undefined);
      if (!asset || asset.sha256 !== permit.hash || asset.size !== permit.bytes || asset.mimeType !== permit.mimeType || !owns())
        throw stale();
      const handle = file = await open(asset.path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
      const initial = await handle.stat({ bigint: true });
      if (!initial.isFile() || initial.size !== BigInt(permit.bytes)) throw stale();
      const hash = createHash("sha256");
      // Recheck the actual bytes at playback, not just the registry's old checksum
      // label. The range stream starts on this same pinned descriptor.
      for await (const chunk of handle.createReadStream({ start: 0, end: permit.bytes - 1, autoClose: false })) {
        if (!owns()) throw stale();
        hash.update(chunk as Buffer);
      }
      if (!sameFile(initial, await handle.stat({ bigint: true })) || hash.digest("hex") !== permit.hash || !owns()) throw stale();
      const range = request.headers.range;
      const authorized = authorizedMediaResponse(new Request("http://studio.local/", { headers: range ? { range } : undefined }), asset,
        (start, end) => handle.createReadStream({ start, end, autoClose: false }));
      response.writeHead(authorized.status, { ...Object.fromEntries(authorized.headers.entries()), "cross-origin-resource-policy": "same-origin" });
      if (!authorized.body) { response.end(); return; }
      reader = authorized.body.getReader();
      while (!abort.signal.aborted && owns()) {
        const next = await reader.read();
        if (next.done) { response.end(); return; }
        if (!sameFile(initial, await handle.stat({ bigint: true })) || !owns()) break;
        if (!response.write(next.value)) await once(response, "drain", { signal: abort.signal });
      }
      response.destroy();
    } catch (error) {
      if (response.headersSent || response.destroyed) response.destroy();
      else throw error instanceof CompanionMediaError ? error : stale();
    }
    finally {
      response.off("close", close);
      await reader?.cancel().catch(() => undefined);
      reader?.releaseLock();
      await file?.close().catch(() => undefined);
      active.delete(response);
      if (!active.size && this.playing.get(deviceId) === active) this.playing.delete(deviceId);
    }
  }

  revoke(deviceId?: string): void {
    for (const [id, entry] of this.playback) if (!deviceId || entry.deviceId === deviceId) this.playback.delete(id);
    for (const [owner, responses] of this.playing) {
      if (deviceId && owner !== deviceId) continue;
      this.playing.delete(owner);
      for (const response of responses) response.destroy();
    }
  }

  private prune(): void {
    for (const [id, entry] of this.playback) if (entry.expiry <= Date.now()) this.playback.delete(id);
    while (this.playback.size > MAX_LEASES) this.playback.delete(this.playback.keys().next().value!);
  }
}
