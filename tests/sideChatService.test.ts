import { mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it, vi } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { DEFAULT_CONFIG } from "../src/shared/types";
import { sideChatCommand, type SideChatRetainedTurn } from "../src/shared/sideChat";
import { SideChatService, SideChatUnconfirmedMerge } from "../src/main/sideChatService";
import { executeSideRead, sideReadRequest, sideReadTools } from "../src/main/sideChatReadTools";

function fixture(directory: string) {
  const runtime = {
    forkId: "private-fork",
    send: vi.fn(async (input: string, _retained: SideChatRetainedTurn[], id: string) =>
      ({ text: `Native: ${input}`, retained: [{ id, tokens: [259, 65, 260, 66, 2] }] })),
    merge: vi.fn(async () => undefined), dispose: vi.fn(async () => undefined)
  };
  const start = vi.fn(async () => runtime), admit = vi.fn(async () => undefined);
  const service = new SideChatService({ parent: async () => ({ directory, name: "Parent" }),
    start, admit, checkDisk: async () => undefined });
  return { runtime, service, start, admit };
}

it("parses both exact aliases without treating an ordinary message as a command", () => {
  expect(sideChatCommand("/ask First question")).toEqual({ question: "First question" });
  expect(sideChatCommand("/side")).toEqual({ question: "" });
  expect(sideChatCommand("/aside")).toBeUndefined();
  expect(sideChatCommand("message /ask Hi")).toBeUndefined();
});

it("permits only the local clock and calculator under the parent's current grant", async () => {
  const signal = new AbortController().signal, request = sideReadRequest("@side-calc 6*7")!;
  expect(sideReadRequest("@side-file write /tmp/irrelevant")).toBeUndefined();
  expect(sideReadRequest("Answer and @side-time")).toBeUndefined();
  const permitted = [{ toolId: "utility.calculate", level: "auto" as const, label: "Calculator", updatedAt: "2026-11-25T00:00:00Z" }];
  expect(sideReadTools(permitted)).toEqual(["utility.calculate"]);
  expect(JSON.parse(await executeSideRead(request, permitted, signal))).toMatchObject({ value: 42 });
  expect(await executeSideRead(request, [{ ...permitted[0]!, level: "ask" }], signal)).toContain("not allowed");
});

it("rehosts one read-only session, retires old context, and archives all messages without a merge", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-side-chat-fixture-"));
  try {
    const { runtime, service, start } = fixture(root);
    const session = await service.open("brain", "first");
    expect(session.turns).toEqual([]); expect(session.draft).toBe("first");
    expect(start).not.toHaveBeenCalled();
    const first = await service.send(session.id, "first");
    service.setDetached(session.id, true, "second");
    expect((await service.open("brain")).id).toBe(session.id);
    const second = await service.send(session.id, "second");
    expect(start).toHaveBeenCalledOnce();
    expect(second.turns.map(turn => turn.input)).toEqual(["first", "second"]);
    expect(second.retainedTurnIds).not.toContain(first.retainedTurnIds[0]);
    await service.finish(session.id, "close");
    const paths = await readdir(join(root, "sidechat"));
    expect(paths).toHaveLength(1);
    const archive = JSON.parse(await readFile(join(root, "sidechat", paths[0]!), "utf8"));
    expect(archive).toMatchObject({ turns: [{ input: "first" }, { input: "second" }], closedAt: expect.any(String) });
    expect(runtime.merge).not.toHaveBeenCalled(); expect(runtime.dispose).toHaveBeenCalledOnce();
    expect(service.current("brain")).toBeUndefined();
  } finally { await rm(root, { recursive: true, force: true }); }
});

it("passes exact live coverage and all source turns to merge, holding the fork on refusal", async () => {
  const { runtime, service, admit } = fixture("/unused");
  const opened = await service.open("brain");
  admit.mockRejectedValueOnce(new Error("RCC exhausted"));
  await expect(service.send(opened.id, "won't fit")).rejects.toThrow("RCC");
  expect(runtime.send).not.toHaveBeenCalled();
  await service.send(opened.id, "older");
  const last = await service.send(opened.id, "retained");
  runtime.merge.mockRejectedValueOnce(new Error("Merge cannot fit"));
  await expect(service.finish(opened.id, "merge")).rejects.toThrow("cannot fit");
  expect(runtime.dispose).not.toHaveBeenCalled();
  expect(service.get(opened.id).mergePending).toBe(true);
  await service.finish(opened.id, "merge");
  expect(runtime.merge).toHaveBeenLastCalledWith(last.turns, [expect.objectContaining({ id: last.retainedTurnIds[0] })]);
  expect(runtime.dispose).toHaveBeenCalledOnce();
});

it("does not let close or shutdown destroy a fork after an unconfirmed parent merge", async () => {
  const { runtime, service } = fixture("/unused");
  const { id } = await service.open("brain");
  await service.send(id, "keep this");
  runtime.merge.mockRejectedValueOnce(new SideChatUnconfirmedMerge(new Error("lost receipt")));
  await expect(service.finish(id, "merge")).rejects.toThrow("lost receipt");
  expect(service.get(id)).toMatchObject({ mergePending: true, mergeUnconfirmed: true });
  await expect(service.finish(id, "close")).rejects.toThrow("Retry the unconfirmed merge");
  await service.close();
  expect(runtime.dispose).not.toHaveBeenCalled();
  expect(service.get(id).turns).toHaveLength(1);
});

it("keeps the temporary repository fork private and removes only its own files", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-side-repository-fixture-"));
  try {
    const repository = new BrainRepository(root);
    await repository.initialize();
    const parent = await repository.create({ ...DEFAULT_CONFIG, name: "Parent fixture", agentForkEnabled: true, bestWorkEnabled: true });
    const fork = await repository.forkForSideChat(parent.id, { signal: new AbortController().signal,
      checkpoint: async () => undefined, checkDisk: async (_path, operationWriteBytes) => ({
        schemaVersion: 1, measuredAt: new Date().toISOString(), diskTotalBytes: 100 * 1024 ** 3,
        diskFreeBytes: 80 * 1024 ** 3, mandatoryReserveBytes: 0, selectedDatasetBytes: 0, modelBytes: 0,
        checkpointBytes: 0, maximumWorkingMemorySpillBytes: 0, futureGrowthBytes: 0, operationWriteBytes,
        projectedRemainingBytes: 80 * 1024 ** 3 - operationWriteBytes,
        projectedAboveReserveBytes: 80 * 1024 ** 3 - operationWriteBytes, paused: false
      }) });
    expect(fork.id).toMatch(/^sidechat-/);
    expect(fork.lineage.parentId).toBe(parent.id);
    expect(fork.config).toMatchObject({ agentForkEnabled: false, bestWorkEnabled: false, onlineLearning: false });
    expect(fork.messages).toEqual([]);
    expect(fork.toolPermissions?.every(row => row.level === "off")).toBe(true);
    expect((await repository.list()).map(brain => brain.id)).toEqual([parent.id]);
    await expect(repository.removeSideChatFork(fork.id, "wrong-parent")).rejects.toThrow("different saved brain");
    await repository.removeSideChatFork(fork.id, parent.id);
    expect(await readdir(root)).not.toContain(fork.id);
    expect((await repository.get(parent.id)).name).toBe("Parent fixture");
  } finally { await rm(root, { recursive: true, force: true }); }
});
