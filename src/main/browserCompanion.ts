/// <reference types="vite/client" />
import type { IncomingMessage, ServerResponse } from "node:http";
import type { TLSSocket } from "node:tls";
import page from "./browserCompanion/index.html?raw";
import style from "./browserCompanion/style.css?raw";
import client from "./browserCompanion/client.js?raw";
import capture from "./browserCompanion/capture.js?raw";
import live from "./browserCompanion/live.js?raw";
import liveAudio from "./browserCompanion/liveAudioWorklet.js?raw";
import gallery from "./browserCompanion/gallery.js?raw";
import access from "./browserCompanion/access.js?raw";
import voice from "./browserCompanion/voice.js?raw";
import voiceBargeIn from "./browserCompanion/voiceBargeIn.js?raw";

const assets = new Map([
  ["/companion", ["text/html; charset=utf-8", page]],
  ["/companion/style.css", ["text/css; charset=utf-8", style]],
  ["/companion/client.js", ["text/javascript; charset=utf-8", client]],
  ["/companion/capture.js", ["text/javascript; charset=utf-8", capture]],
  ["/companion/live.js", ["text/javascript; charset=utf-8", live]],
  ["/companion/live-audio.js", ["text/javascript; charset=utf-8", liveAudio]],
  ["/companion/gallery.js", ["text/javascript; charset=utf-8", gallery]],
  ["/companion/access.js", ["text/javascript; charset=utf-8", access]],
  ["/companion/voice.js", ["text/javascript; charset=utf-8", voice]],
  ["/companion/voiceBargeIn.js", ["text/javascript; charset=utf-8", voiceBargeIn]]
]);

export function browserCompanionOrigin(request: IncomingMessage, port: number | undefined): string | undefined {
  const host = request.headers.host, encrypted = (request.socket as TLSSocket).encrypted === true;
  if (!host || !port) return;
  try {
    const url = new URL(`${encrypted ? "https" : "http"}://${host}`);
    if (url.host !== host.toLowerCase() || url.port !== String(port) || url.pathname !== "/" ||
        url.search || url.hash || url.username || url.password) return;
    return url.origin;
  } catch { return; }
}

export function acceptsBrowserCompanionRequest(request: IncomingMessage, port: number | undefined): boolean {
  const origin = browserCompanionOrigin(request, port);
  return !!origin && ["GET", "POST", "DELETE"].includes(request.method ?? "") &&
    request.headers["x-omni-browser"] === "1" && request.headers["sec-fetch-site"] === "same-origin" &&
    (request.headers.origin === origin || request.method === "GET" && request.headers.origin === undefined);
}

export function serveBrowserCompanionAsset(request: IncomingMessage, response: ServerResponse, path: string,
  port: number | undefined): boolean {
  const origin = browserCompanionOrigin(request, port);
  if (request.method !== "GET" || !origin || request.headers.origin && request.headers.origin !== origin) return false;
  const asset = assets.get(path);
  if (!asset) return false;
  const [type, body] = asset;
  response.writeHead(200, {
    "content-type": type!,
    "cache-control": "no-store",
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "cross-origin-resource-policy": "same-origin",
    "permissions-policy": "microphone=(self), camera=(self), display-capture=(self)",
    "content-security-policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src blob:; media-src blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
  });
  response.end(body);
  return true;
}
