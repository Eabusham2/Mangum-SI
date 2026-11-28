import { createHash, randomUUID } from "node:crypto";
import { lstatSync, realpathSync } from "node:fs";
import { mkdir, open, rename, unlink } from "node:fs/promises";
import { join } from "node:path";
import { isSideChatForkId, type SideChatRetainedTurn, type SideChatTurn } from "../shared/sideChat";
import type { BrainDocument } from "../shared/types";
import type { AgentForkLease, AgentForkService } from "./agentForkService";
import type { BrainService } from "./brainService";
import { withBrainWrite } from "./brainWriteCoordinator";
import type { BrainStorageOperationHooks } from "./brainStorageOperations";
import { EngineRequestError, type ConnectedMiniSideTurnRequest } from "./engineSupervisor";
import { executeSideRead, sideReadRequest, sideReadTools } from "./sideChatReadTools";
import { requireSideChatTurnResult, SideChatUnconfirmedMerge, type SideChatRuntime, type SideChatTurnResult } from "./sideChatService";
import { readWholeBrainCatalogMetadata, wholeBrainCatalogCanonical } from "./wholeBrainCatalogPortability";

const digest = (value: Buffer | string) => createHash("sha256").update(value).digest("hex");
const SHA = /^[a-f0-9]{64}$/;
const record = (value: unknown) => value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
type RetainedSideTurn = SideChatRetainedTurn & Pick<SideChatTurn, "input" | "output">;

function fileIdentity(path: string): string {
  const value = lstatSync(path, { bigint: true });
  if (!value.isFile() || value.nlink !== 1n || realpathSync(path) !== path) throw new Error("Connected Mini side chat needs its owned selected checkpoint.");
  return [value.dev, value.ino, value.size, value.birthtimeNs, value.mtimeNs, value.ctimeNs].join("/");
}

export function createConnectedMiniSideChatReader(parentId: string, options: {
  service: BrainService;
  agents: AgentForkService;
  checkDisk: BrainStorageOperationHooks["checkDisk"];
}): SideChatRuntime {
  const { service, agents, checkDisk } = options, { repository, engine, sharedResources } = service;
  if (!engine.independentBrainWorkers || !sharedResources || isSideChatForkId(parentId) ||
      !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(parentId))
    throw new Error("Connected Mini side chat needs its own managed temporary Worker and exact parent.");
  const resources = new AbortController(), { signal } = resources, registry = sharedResources;
  let lease: AgentForkLease | undefined, child: BrainDocument | undefined, bound = false;
  let current: { id: string; storagePath: string; workerPid: number; rootSha256: string; require(): void } | undefined;
  let inheritedRemaining: number | undefined;
  let side: RetainedSideTurn[] = [];
  let selectedReturn: { sealSha256: string; expectedParentRootSha256: string; bytes: number; path: string } | undefined;
  let confirmed = false, uncertain = false, returning: Promise<void> | undefined;
  let sending: Promise<SideChatTurnResult> | undefined, disposal: Promise<void> | undefined, closing = false;

  const requireAdmission = async () => {
    signal.throwIfAborted(); service.requireRuntimeAdmissionOpen();
    const fit = await agents.check(parentId);
    signal.throwIfAborted();
    if (fit.paused) throw new Error(fit.reason ?? "The main brain's RCC allocation is holding side-chat work.");
    agents.requireRunnable(parentId);
  };
  const prepare = async () => {
    await requireAdmission();
    if (current) { current.require(); return current; }
    lease ??= await agents.acquire(parentId, { signal, temporarySideChat: true });
    if (lease.rootBrainId !== parentId) throw new Error("A Connected Mini side chat requires its original main-brain lease.");
    child ??= await repository.forkConnectedMiniForSideChat(parentId, { signal, checkDisk, checkpoint: async () => {
      signal.throwIfAborted(); service.requireRuntimeAdmissionOpen(); agents.requireRunnable(parentId);
    } });
    const id = child.id, source = repository.connectedMiniChatSource(child);
    if (!isSideChatForkId(id) || child.lineage.parentId !== parentId || child.name !== "Temporary side chat" || !source ||
        child.config.onlineLearning !== false || child.config.idleCognition !== false || child.config.bestWorkEnabled !== false ||
        child.config.agentForkEnabled !== false || child.config.recursiveImprovement !== false)
      throw new Error("Connected Mini side chat did not stage its original read-only temporary child.");
    if (!bound) { await lease.bindChild(id); bound = true; }
    agents.requireRunnable(id);
    if (engine.pidForBrain(id) !== undefined || registry.activeRuntimeEpoch(id) !== undefined)
      throw new Error("A prior side-chat Load has not retired. Close this temporary side chat without reopening its Worker.");
    const storagePath = realpathSync(repository.brainDirectory(id));
    const files = [join(storagePath, "brain.json"), join(storagePath, "engine", "brain.json")];
    const stamps = files.map(fileIdentity);
    const policy = repository.toolPermissionStore.captureInstalledForkPolicy(id);
    if (!policy.records.length || policy.records.some(record => record.level !== "off"))
      throw new Error("The temporary Connected Mini may not inherit any tool authority.");
    const loaded = await service.loadInstance(id);
    signal.throwIfAborted();
    if (loaded.brainId !== id || loaded.phase !== "loaded" || !loaded.learnedRuntimeResident || loaded.autoLoad ||
        loaded.resume || loaded.inheritedExecutions?.pending)
      throw new Error(loaded.error?.message ?? "Connected Mini side chat did not confirm its own quiescent managed Load.");
    const workerPid = engine.pidForBrain(id), epoch = registry.activeRuntimeEpoch(id);
    if (workerPid === undefined || epoch === undefined) throw new Error("Connected Mini side chat lost its loaded Worker or RAM grant.");
    const require = () => {
      signal.throwIfAborted(); service.requireInstanceLoaded(id); agents.requireRunnable(id); registry.requireSynchronized();
      if (!agents.isChild(id) || agents.rootFor(id) !== parentId || engine.pidForBrain(id) !== workerPid ||
          registry.activeRuntimeEpoch(id) !== epoch || files.some((path, index) => fileIdentity(path) !== stamps[index]))
        throw new Error("Connected Mini side chat lost its original temporary Root, worker, or resource selection.");
      policy.requireCurrent();
    };
    require();
    const native = await engine.instanceStatus(id, storagePath);
    require();
    if (native.brainId !== id || !native.learnedRuntimeResident || native.resume || native.inheritedExecutions?.pending ||
        native.connectedMini?.selectedRootSha256 !== source.selectedRootSha256 ||
        native.connectedMini.architectureSha256 !== source.descriptor.sha256)
      throw new Error("Connected Mini side chat loaded another selected checkpoint.");
    return current = { id, storagePath, workerPid, rootSha256: source.selectedRootSha256, require };
  };

  const sameRetained = (retained: SideChatRetainedTurn[]) => wholeBrainCatalogCanonical(retained) ===
    wholeBrainCatalogCanonical(side.map(({ id, tokens }) => ({ id, tokens })));

  const send = async (text: string, retained: SideChatRetainedTurn[], turnId: string) => {
    if (!sameRetained(retained)) throw new Error("Connected Mini side chat cannot replace its original retained suffix.");
    const owned = await prepare();
    const request = async (observation: Pick<ConnectedMiniSideTurnRequest, "allowedReads" | "observation">) => {
      owned.require();
      const value = await engine.requestLoadedConnectedMiniSideTurn({ brainId: owned.id, storagePath: owned.storagePath,
        turnId, retained, text, ...observation, ...(inheritedRemaining === undefined ? {} : { inheritedRemaining }) }, owned.workerPid,
      signal, { requestId: randomUUID(), brainId: owned.id, turnId, owner: "system", label: "Temporary side chat", beforeDispatch: owned.require });
      owned.require();
      requireSideChatTurnResult(value, retained, turnId);
      const remaining = (value as SideChatTurnResult & { inheritedRemaining?: unknown }).inheritedRemaining;
      if (typeof remaining !== "number" || !Number.isSafeInteger(remaining) || remaining < 0 ||
          remaining > child!.config.contextWindowTokens || inheritedRemaining !== undefined && remaining > inheritedRemaining)
        throw new Error("The temporary side chat returned an invalid inherited context cursor.");
      return { text: value.text, retained: value.retained, inheritedRemaining: remaining };
    };
    const allowedReads = sideReadTools(await service.listToolPermissions(parentId));
    let answer = await request({ allowedReads });
    const read = sideReadRequest(answer.text);
    if (read && allowedReads.includes(read.toolId)) {
      await requireAdmission(); owned.require();
      const observation = await executeSideRead(read, await service.listToolPermissions(parentId), signal);
      answer = await request({ observation });
      if (sideReadRequest(answer.text)) throw new Error("This read-only side turn did not return an answer after its tool result.");
    }
    inheritedRemaining = answer.inheritedRemaining;
    side = answer.retained.map(({ id, tokens }) => {
      const prior = side.find(row => row.id === id);
      return { id, tokens: [...tokens], input: prior?.input ?? text, output: prior?.output ?? answer.text };
    });
    return { text: answer.text, retained: answer.retained };
  };

  const merge = async (turns: SideChatTurn[], retained: SideChatRetainedTurn[]) => {
    const owned = current;
    if (!owned || !side.length || !sameRetained(retained) || side.some((row, index) => {
      const original = turns[turns.length - side.length + index];
      return original?.id !== row.id || original.input !== row.input || original.output !== row.output;
    })) throw new Error("Connected Mini side-context return requires its exact displayed retained turns.");
    if (confirmed) return;
    await requireAdmission();
    await withBrainWrite(repository, [parentId, owned.id], async () => {
      service.requireInstanceLoaded(parentId); agents.requireRunnable(parentId); registry.requireSynchronized();
      const parentPid = engine.pidForBrain(parentId), epoch = registry.activeRuntimeEpoch(parentId);
      if (parentPid === undefined || epoch === undefined || !lease || !agents.isChild(owned.id) || agents.rootFor(owned.id) !== parentId)
        throw new Error("Connected Mini side-context return needs its actual loaded parent and retained temporary child.");
      const storagePath = realpathSync(repository.brainDirectory(parentId)), rootPath = join(storagePath, "engine", "brain.json");
      const readOptions = { signal, admit: (bytes: number, purpose: string) => repository.admitMetadataTransfer(bytes, purpose) };
      const read = () => readWholeBrainCatalogMetadata(rootPath, readOptions);
      const before = await read(), prior = record(before.value), priorApp = record(prior?.applicationState);
      if (prior?.format !== "omni-mini-connected-engine" || prior.brain_id !== parentId || !priorApp || Object.hasOwn(prior, "connectedExecution"))
        throw new Error("Connected Mini side-context return needs the committed parent application state without a pending cursor.");
      const selectedBefore = digest(before.raw), beforeStamp = fileIdentity(rootPath);
      if (!selectedReturn) {
        owned.require();
        const wire = JSON.stringify({ format: "omni-mini-side-context-seal", version: 1, parentId, childId: owned.id,
          childRootSha256: owned.rootSha256, turns: side });
        const bytes = Buffer.byteLength(wire), sealSha256 = digest(wire);
        const directory = join(owned.storagePath, "engine", ".side-context"), path = join(directory, `${sealSha256}.json`);
        await checkDisk(owned.storagePath, 65536 + bytes);
        await mkdir(directory, { mode: 0o700 }).catch(error => { if (error.code !== "EEXIST") throw error; });
        if (!lstatSync(directory).isDirectory() || realpathSync(directory) !== directory) throw new Error("Side-context seal directory is not owned.");
        const temporary = join(directory, `.${randomUUID()}.next`);
        const output = await open(temporary, "wx", 0o600);
        try {
          try { await output.writeFile(wire); await output.sync(); } finally { await output.close(); }
          owned.require();
          await rename(temporary, path);
          if (process.platform !== "win32") {
            const folder = await open(directory, "r");
            try { await folder.sync(); } finally { await folder.close(); }
          }
        } finally { await unlink(temporary).catch(error => { if (error.code !== "ENOENT") throw error; }); }
        await readWholeBrainCatalogMetadata(path, readOptions, { bytes, sha256: sealSha256 });
        selectedReturn = { path, bytes, sealSha256, expectedParentRootSha256: selectedBefore };
      }
      const seal = selectedReturn, sealStamp = fileIdentity(seal.path);
      await readWholeBrainCatalogMetadata(seal.path, readOptions, { bytes: seal.bytes, sha256: seal.sealSha256 });
      const native = await engine.instanceStatus(parentId, storagePath);
      if (!native.learnedRuntimeResident || native.resume || native.inheritedExecutions?.pending ||
          native.connectedMini?.selectedRootSha256 !== selectedBefore)
        throw new Error("Connected Mini side-context return lost its exact mounted parent Root.");
      let dispatched = false;
      const beforeDispatch = () => {
        signal.throwIfAborted(); service.requireInstanceLoaded(parentId); agents.requireRunnable(parentId); registry.requireSynchronized();
        if (engine.pidForBrain(parentId) !== parentPid || registry.activeRuntimeEpoch(parentId) !== epoch ||
            !agents.isChild(owned.id) || agents.rootFor(owned.id) !== parentId || fileIdentity(rootPath) !== beforeStamp ||
            fileIdentity(seal.path) !== sealStamp) throw new Error("Connected Mini side-context changed before its exact dispatch.");
        dispatched = true;
      };
      try {
        const receipt = record(await engine.requestLoadedConnectedMiniSideContext({ brainId: parentId, storagePath,
          childId: owned.id, childStoragePath: owned.storagePath, expectedChildRootSha256: owned.rootSha256,
          expectedParentRootSha256: seal.expectedParentRootSha256, sealSha256: seal.sealSha256 }, parentPid,
        signal, { requestId: randomUUID(), brainId: parentId, owner: "system", label: "Return retained side-chat context", beforeDispatch }));
        const total = side.reduce((sum, row) => sum + row.tokens.length, 0);
        const { addedTokens, duplicateTokens, priorTokens } = receipt ?? {};
        if (receipt?.format !== "omni-mini-side-context-return" || receipt.version !== 1 || receipt.brainId !== parentId ||
            receipt.childId !== owned.id || receipt.sealSha256 !== seal.sealSha256 || receipt.previousRootSha256 !== seal.expectedParentRootSha256 ||
            receipt.parameterStateUnchanged !== true || receipt.replayChanged !== false || typeof receipt.selectedRootSha256 !== "string" ||
            !SHA.test(receipt.selectedRootSha256) || typeof addedTokens !== "number" || typeof duplicateTokens !== "number" ||
            typeof priorTokens !== "number" || ![addedTokens, duplicateTokens, priorTokens].every(count => Number.isSafeInteger(count) && count >= 0) ||
            addedTokens + duplicateTokens !== total || (receipt.selectedRootSha256 === selectedBefore) !== (addedTokens === 0))
          throw new Error("Connected Mini side-context return did not acknowledge the original selected suffix.");
        const after = await read(), next = record(after.value), nextApp = record(next?.applicationState);
        const other = (root: Record<string, unknown>) => { const { applicationState: _app, ...state } = root; return state; };
        if (!next || !nextApp || digest(after.raw) !== receipt.selectedRootSha256 ||
            wholeBrainCatalogCanonical(other(prior)) !== wholeBrainCatalogCanonical(other(next)) ||
            ["replay", "working"].some(role => {
              const old = record(priorApp[role]), current = record(nextApp[role]);
              return !old || !current || old.sha256 !== current.sha256 || old.bytes !== current.bytes;
            })) throw new Error("Connected Mini side-context Root did not retain its exact non-context state.");
        confirmed = true; uncertain = false;
      } catch (error) {
        if (error instanceof EngineRequestError && [-32602, -32800].includes(error.code ?? 0)) throw error;
        if (dispatched) { uncertain = true; throw new SideChatUnconfirmedMerge(error); }
        throw error;
      }
    }, signal);
  };

  return Object.freeze({
    get forkId() { return child?.id; },
    send(text: string, retained: SideChatRetainedTurn[], turnId: string) {
      if (closing || sending || returning || selectedReturn) return Promise.reject(new Error("This temporary side chat is still settling its original operation."));
      const operation = sending = send(text, retained, turnId);
      void operation.finally(() => { if (sending === operation) sending = undefined; }).catch(() => undefined);
      return operation;
    },
    merge(turns: SideChatTurn[], retained: SideChatRetainedTurn[]) {
      if (closing || sending) return Promise.reject(new Error("This temporary side chat is still settling its original turn."));
      if (returning) return returning;
      const operation = returning = merge(turns, retained);
      void operation.finally(() => { if (returning === operation) returning = undefined; }).catch(() => undefined);
      return operation;
    },
    dispose() {
      if (disposal) return disposal;
      if (uncertain || returning) return Promise.reject(new Error("Confirm the original Connected Mini side-context return before disposing of its seal."));
      closing = true;
      const operation = disposal = (async () => {
        await sending?.catch(() => undefined);
        resources.abort();
        // The family lease's real closeChild runs managed Unload and waits
        // for detach. Do not remove files merely because a request ended.
        await lease?.release({ closeChild: child !== undefined });
        lease = undefined;
        if (child) {
          const id = child.id;
          if (engine.pidForBrain(id) !== undefined || engine.ownedManagedProcessIds(id).length || registry.activeRuntimeEpoch(id) !== undefined)
            throw new Error("The exact temporary Connected Mini is still owned; retry cleanup after its Unload settles.");
          await repository.removeSideChatFork(id, parentId);
          child = undefined; current = undefined;
        }
      })();
      void operation.finally(() => { if (disposal === operation) disposal = undefined; }).catch(() => undefined);
      return operation;
    }
  });
}
