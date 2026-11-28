import { mkdtemp, open, rm, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it, vi } from "vitest";
import { BrainActivityLedger } from "../src/main/brainActivityLedger";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";
import * as miniEncode from "../src/main/miniConnectedFileEncode";
import type { JournalEntry, TrainingSource } from "../src/shared/types";
import { pcm16MonoWave } from "./fixtures/miniConnectedPcmFixture";

it("checks the complete original PCM WAV geometry, not just its extension or RIFF signature", async () => {
  const temporary = await mkdtemp(join(tmpdir(), "mini-pcm-source-"));
  try {
    const probe = async (filename: string, wav: Buffer) => {
      const path = join(temporary, filename);
      await writeFile(path, wav, { flag: "wx" });
      const file = await open(path, "r");
      try { return await miniEncode.readConnectedMiniPcmWavHeader(file, wav.length); }
      finally { await file.close(); }
    };
    const original = pcm16MonoWave(181);
    await expect(probe("actual.wav", original)).resolves.toEqual({ sampleRate: 16_000, processedSamples: 181 });
    const wrongCodec = Buffer.from(original); wrongCodec.writeUInt16LE(3, 20);
    const wrongRate = Buffer.from(original); wrongRate.writeUInt32LE(22_050, 24);
    const wrongChannels = Buffer.from(original); wrongChannels.writeUInt16LE(2, 22);
    const partialDeclaredFrame = Buffer.from(original); partialDeclaredFrame.writeUInt32LE(361, 40);
    const extraBytes = Buffer.concat([original, Buffer.from([7, 3])]);
    await expect(probe("renamed-nonwav.wav", Buffer.from("not a PCM file"))).rejects.toThrow(/exact.*PCM.*WAV/i);
    await expect(probe("float.wav", wrongCodec)).rejects.toThrow(/exact.*PCM.*WAV/i);
    await expect(probe("wrong-rate.wav", wrongRate)).rejects.toThrow(/exact.*PCM.*WAV/i);
    await expect(probe("stereo.wav", wrongChannels)).rejects.toThrow(/exact.*PCM.*WAV/i);
    await expect(probe("partial-frame.wav", partialDeclaredFrame)).rejects.toThrow(/exact.*PCM.*WAV/i);
    await expect(probe("trailing.wav", extraBytes)).rejects.toThrow(/exact.*PCM.*WAV/i);
    await expect(probe("empty.wav", pcm16MonoWave(0))).rejects.toThrow(/exact.*PCM.*WAV/i);
  } finally { await rm(temporary, { recursive: true, force: true }); }
});

it("requires the sealed PCM receipt to account for every original sample and optimizer window", () => {
  const extent = pcm16MonoWave(97).length;
  const selected = { sampleRate: 16_000, processedSamples: 97, windowSize: 64, windows: 2, tailSamples: 33 };
  expect(miniEncode.checkedConnectedMiniPcmWavCoverage(selected, extent, 64)).toEqual(selected);
  for (const change of [{ processedSamples: 96 }, { windowSize: 0 }, { windowSize: 65, tailSamples: 32 }, { windowSize: 32, windows: 4, tailSamples: 1 },
    { windows: 1 }, { tailSamples: 0 }, { sampleRate: 48_000 }]) {
    expect(() => miniEncode.checkedConnectedMiniPcmWavCoverage({ ...selected, ...change }, extent, 64)).toThrow(/PCM WAV.*coverage/i);
  }
  expect(miniEncode.checkedConnectedMiniPcmWavCoverage({ ...selected, processedSamples: 128, tailSamples: 0 }, pcm16MonoWave(128).length, 64))
    .toMatchObject({ windows: 2, tailSamples: 0 });
});

it("atomically projects a multisample PCM file as one source and one journal, with one step per window", async () => {
  const directory = await mkdtemp(join(tmpdir(), "mini-wav-activity-"));
  try {
    const ledger = await BrainActivityLedger.open(directory, "pcm-owner");
    try {
      const digest = (value: string | Buffer) => createHash("sha256").update(value).digest("hex"), time = "2030-01-02T03:04:05.000Z";
      const wav = pcm16MonoWave(97);
      const source: TrainingSource = { id: digest("selected PCM WAV"), name: "tone.wav", kind: "audio", bytes: wav.length,
        learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedRecords: 1, learnedParameterSteps: 2, parametersChanged: true,
        policy: "encode", rawTextRetained: false, importedAt: time, contentHash: digest(wav) };
      const journal: JournalEntry = { id: digest("PCM WAV journal"), kind: "learning", createdAt: time, summary: "Learned from tone.wav." };
      let currentChecks = 0;
      expect(() => ledger.commitConnectedMiniAudioIngest(source, journal, () => {
        if (++currentChecks === 2) throw new Error("selected native receipt changed");
      })).toThrow("selected native receipt changed");
      expect(ledger.getSummary()).toMatchObject({ trainingSourceCount: 0, journalCount: 0 });
      const committed = ledger.commitConnectedMiniAudioIngest(source, journal, () => undefined);
      expect(committed).toMatchObject({ trainingSourceCount: 1, journalCount: 1, learnedRecords: 1, learnedParameterSteps: 2 });
      expect(ledger.commitConnectedMiniAudioIngest(source, journal, () => undefined)).toEqual(committed);
      expect(() => ledger.commitConnectedMiniAudioIngest({ ...source, learnedParameterSteps: 1 }, journal, () => undefined)).toThrow(/conflict/i);
    } finally { ledger.close(); }
  } finally { await rm(directory, { recursive: true, force: true }); }
});

it("refuses a cold PCM WAV dispatch without starting or adopting a Worker", async () => {
  const pool = new EngineSupervisorPool({ appPath: process.cwd() });
  try {
    const brainId = "cold-pcm", hash = "d".repeat(64), beforeWire = vi.fn();
    const send = pool.ingestLoadedConnectedMiniAudio({ brainId, storagePath: join(tmpdir(), brainId), path: join(tmpdir(), "source.wav"),
      name: "source.wav", jobId: "", kind: "audio", policy: "encode", contentHash: hash, transactionKey: hash, idempotencyKey: hash,
      manifestId: "dataset", manifestHash: hash, entryIndex: 0, epoch: 0, allowReplay: false, committedSqliteSnapshot: false },
    701, new AbortController().signal, { brainId, requestId: "cold-wav-fixture", label: "Cold PCM test", beforeWire });
    await expect(send).rejects.toThrow(/load this brain.*no replacement worker/i);
    expect(beforeWire).not.toHaveBeenCalled();
    expect(pool.managedProcessIds).toEqual([]);
  } finally { await pool.stop(); }
});
