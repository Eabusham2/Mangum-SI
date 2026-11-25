/** Opt-in consumer of a NEW, retained authentic numeric native checkpoint.
 * Only Main FD/hash/registry metadata custody is exercised here. Process/RAM
 * observations are synthetic; this is not cold loading, a Worker or delivery.
 */
import { readFile, realpath } from "node:fs/promises";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { chatHash, chatReceiveFixture } from "./fixtures/chatOutputReceive";
import { issueChatOutputReceiveExpectation, type ChatOutputTurnOwner } from "../src/main/chatOutputCustody";
import { issueChatOutputSavedOrigin, type SavedChatPublication } from "../src/main/chatOutputSavedOrigin";

const selectedDirectory = process.env.OMNI_SAVED_FINALIZER_NATIVE_SOURCE;
const expectedFile = process.env.OMNI_SAVED_FINALIZER_NATIVE_EXPECTED;
interface ExpectedSource {
  publication9: SavedChatPublication;
  checkpointId: string;
  rootMetadataSha256: string;
  hostManifestSha256: string;
  capsuleSha256: string;
}

describe("actual retained native files through Main origin custody", () => {
  it.runIf(Boolean(selectedDirectory && expectedFile))(
    "authenticates the unchanged native Single source without constructing or restoring a brain", async () => {
      // The sidecar supplies assertions only. The real cap independently reads
      // the selected immutable parent/host/capsule and never trusts this JSON
      // as restoration, dispatch, completion or tensor-read authority.
      const expected = JSON.parse(await readFile(expectedFile!, "utf8")) as ExpectedSource;
      const brainDirectory = await realpath(selectedDirectory!);
      const rootPath = join(brainDirectory, "engine", "brain.json");
      const rootBefore = chatHash(await readFile(rootPath));
      expect(rootBefore).toBe(expected.rootMetadataSha256);
      const publication = expected.publication9;
      const f = await chatReceiveFixture({ bind: false, brainId: publication.brainId,
        turnId: publication.turnId, inputSha256: publication.inputSha256 });
      let cap: ReturnType<typeof issueChatOutputSavedOrigin> | undefined;
      try {
        const owner: ChatOutputTurnOwner = { brainId: publication.brainId, turnId: publication.turnId,
          inputSha256: publication.inputSha256 };
        expect(publication.executionId).toBeNull();
        const later = async () => {
          // Wait for an actual later wall-clock instant, never stamp a future
          // synthetic time to bypass the production freshness requirement.
          await new Promise<void>(resolve => setTimeout(resolve, 2)); return (await f.measure()).residency;
        };
        f.registry.setRuntimeResidencyCollector(later);
        const owners = new Map([["actual-native-files-owner", owner]]);
        const expectation = issueChatOutputReceiveExpectation({ owners, ownerKey: "actual-native-files-owner", owner,
          originalMethod: "resume_chat", brainDirectory, registry: f.registry, memoryReading: f.measure });
        expectation.bindRequest("native-files-new-resume", "resume_chat", f.child);
        cap = issueChatOutputSavedOrigin(expectation, f.child);
        await cap.prepare({ checkpointId: expected.checkpointId });
        expect(cap.publication()).toEqual(publication);
        expect(cap.sourceIdentity()).toEqual({ rootMetadataSha256: expected.rootMetadataSha256,
          hostManifestSha256: expected.hostManifestSha256, capsuleSha256: expected.capsuleSha256 });
        expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBeGreaterThan(0);
        expect(() => cap!.requireBound(expectation, "native-files-new-resume", "resume_chat", f.child))
          .toThrow(/privately dispatched/);
        cap.require(); await cap.close();
        expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
        expect(chatHash(await readFile(rootPath))).toBe(rootBefore);
      } finally {
        await cap?.close(); await f.close();
      }
    }, 20_000);
});
