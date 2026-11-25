"use strict";

/**
 * Tiny stdio source for the hidden desktop-output composition check.
 * It emits one synthetic, already-completed turn. It is not an Omni worker,
 * never imports Python/Torch, and performs no inference or learning.
 */
const { appendFileSync } = require("node:fs");
const { createHash } = require("node:crypto");

const required = (name) => {
  const value = process.env[name];
  if (!value) throw new Error(`Desktop-output fixture requires ${name}.`);
  return value;
};
const configuration = JSON.parse(Buffer.from(required("OMNI_DESKTOP_SOURCE_CONFIG"), "base64").toString("utf8"));
const protocolLog = required("OMNI_DESKTOP_SOURCE_PROTOCOL_LOG");
const canonical = (value) => {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value && typeof value === "object") return `{${Object.entries(value)
    .sort(([left], [right]) => left < right ? -1 : left > right ? 1 : 0)
    .map(([key, item]) => `${JSON.stringify(key)}:${canonical(item)}`).join(",")}}`;
  return JSON.stringify(value);
};
const digest = (value) => createHash("sha256").update(value).digest("hex");
const send = (value) => process.stdout.write(`${JSON.stringify(value)}\n`);
const record = (method) => appendFileSync(protocolLog, `${method}\n`, { encoding: "utf8" });
let buffered = "";
let active;

function completedSource(requestId) {
  const rawResult = canonical(configuration.result).replace('"score":1,', '"score":1.0,');
  const delivery = {
    format: "omni-chat-result-delivery",
    version: 1,
    brainId: configuration.brainId,
    originalRequestId: requestId,
    originalMethod: "chat",
    turnId: configuration.turnId,
    inputSha256: configuration.inputSha256,
    executionId: null,
    turnReceiptSha256: digest(canonical(configuration.turnReceipt)),
    parentSha256: configuration.parentSha256,
    resultSha256: digest(rawResult)
  };
  const body = Buffer.from(`${rawResult.slice(0, -1)},"chatDelivery":${canonical(delivery)}}`, "utf8");
  return {
    delivery,
    body,
    begin: {
      format: "omni-chat-output-receive",
      version: 1,
      phase: "begin",
      requestId,
      delivery,
      bodyBytes: body.length,
      bodyRawSha256: digest(body)
    }
  };
}

function handle(request) {
  if (!request || request.jsonrpc !== "2.0" || typeof request.id !== "string" || typeof request.method !== "string") {
    throw new Error("Desktop-output source received an invalid JSON-RPC request.");
  }
  record(request.method);
  if (request.method === "chat") {
    active = completedSource(request.id);
    send({ jsonrpc: "2.0", method: "chat_output_receive", params: active.begin });
    return;
  }
  if (request.method === "chat_output_receive_control") {
    if (!active || request.params?.requestId !== active.begin.requestId || typeof request.params?.receiveId !== "string") {
      throw new Error("Desktop-output source lost its exact receive request.");
    }
    const receiveId = request.params.receiveId;
    send({ jsonrpc: "2.0", id: request.id, result: {
      format: "omni-chat-output-receive-control-ack", version: 1,
      requestId: active.begin.requestId, receiveId, status: "requested"
    } });
    queueMicrotask(() => {
      for (let offset = 0; offset < active.body.length; offset += 32768) {
        send({ jsonrpc: "2.0", method: "chat_output_receive", params: {
          format: "omni-chat-output-receive", version: 1, phase: "chunk",
          requestId: active.begin.requestId, receiveId, offset,
          dataBase64: active.body.subarray(offset, offset + 32768).toString("base64")
        } });
      }
      send({ jsonrpc: "2.0", method: "chat_output_receive", params: {
        format: "omni-chat-output-receive", version: 1, phase: "end",
        requestId: active.begin.requestId, receiveId,
        bodyBytes: active.body.length, bodyRawSha256: active.begin.bodyRawSha256
      } });
    });
    return;
  }
  if (request.method === "chat_result_delivery_receipt") {
    if (!active || request.params?.resultSha256 !== active.delivery.resultSha256) {
      throw new Error("Desktop-output source received a foreign delivery receipt.");
    }
    const { storagePath: _storagePath, ...target } = request.params;
    send({ jsonrpc: "2.0", id: request.id, result: {
      ...target, format: "omni-chat-result-delivery-receipt-ack", retired: true
    } });
    return;
  }
  if (request.method === "fixture_shutdown") {
    send({ jsonrpc: "2.0", id: request.id, result: { stopped: true, neuralWork: false } });
    setTimeout(() => process.exit(0), 10).unref();
    return;
  }
  send({ jsonrpc: "2.0", id: request.id, error: { code: -32601, message: "Fixture method unavailable." } });
}

process.stdin.setEncoding("utf8");
process.stdin.on("data", (chunk) => {
  buffered += chunk;
  for (;;) {
    const newline = buffered.indexOf("\n");
    if (newline < 0) break;
    const line = buffered.slice(0, newline); buffered = buffered.slice(newline + 1);
    if (!line) continue;
    try { handle(JSON.parse(line)); }
    catch (error) {
      process.stderr.write(`${error instanceof Error ? error.stack : String(error)}\n`);
      process.exitCode = 1;
      process.stdin.pause();
      break;
    }
  }
});
