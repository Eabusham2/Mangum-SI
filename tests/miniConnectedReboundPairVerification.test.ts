import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { link, mkdir, mkdtemp, readFile, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { canonicalBasicData } from "../src/main/basicNativeArchitecture";
import { verifySavedMiniConnectedReboundPair, type MiniConnectedNativeArchitectureDescriptor } from "../src/main/miniConnectedRuntimePlan";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const id = "fresh-connected-mini-verification";
const digest = (input: string | Buffer) => createHash("sha256").update(input).digest("hex");

describe.skipIf(!python)("private rebound Mini pair verification", () => {
  let root: string, path: string;
  let expected: {
    brainId: string; architectureSha256: string; currentRootSha256: string; originRootSha256: string;
    originalDescriptor: MiniConnectedNativeArchitectureDescriptor;
  };

  beforeAll(async () => {
    root = await realpath(await mkdtemp(join(tmpdir(), "mini-connected-rebound-proof-")));
    path = join(root, "rebound", id);
    const { stdout } = await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedReboundPairBridge.py", root], {
      env: { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter),
        OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1" }, timeout: 50_000
    });
    const { receipt, originalDescriptor } = JSON.parse(stdout);
    expected = { brainId: id, originalDescriptor, architectureSha256: receipt.architecture_sha256,
      currentRootSha256: receipt.current_root_sha256, originRootSha256: receipt.origin_root_sha256 };
  }, 55_000);

  afterAll(async () => { if (root) await rm(root, { recursive: true, force: true }); });

  it("reopens both genuine Roots for the same fresh graph without changing the selected bytes", async () => {
    const live = join(path, "engine", "brain.json"), born = join(path, "engine", "mini-connected-origin.json");
    const [beforeLive, beforeBorn] = await Promise.all([readFile(live), readFile(born)]);
    const result = await verifySavedMiniConnectedReboundPair(path, expected);
    expect(result).toMatchObject({ brainId: id, storageDirectory: path, currentRootSha256: digest(beforeLive),
      originRootSha256: digest(beforeBorn), neuralEngineVerified: false,
      descriptor: { graphId: id, sha256: expected.architectureSha256, regions: expected.originalDescriptor.regions,
        links: expected.originalDescriptor.links, modalitySelector: expected.originalDescriptor.modalitySelector } });
    expect(result.originRootSha256).not.toBe(result.currentRootSha256);
    expect(await readFile(live)).toEqual(beforeLive);
    expect(await readFile(born)).toEqual(beforeBorn);
  });

  it.each(["currentRootSha256", "originRootSha256", "architectureSha256"] as const)("refuses approval for another %s", async port => {
    await expect(verifySavedMiniConnectedReboundPair(path, { ...expected, [port]: "0".repeat(64) })).rejects.toThrow(/receipt|selection/i);
  });

  it("refuses a different original native body even when its descriptor is self-sealed", async () => {
    const { sha256: _saved, ...body } = structuredClone(expected.originalDescriptor);
    body.regions[0]!.parameterChecksum = "1".repeat(64);
    const originalDescriptor = { ...body, sha256: digest(canonicalBasicData(body)) };
    await expect(verifySavedMiniConnectedReboundPair(path, { ...expected, originalDescriptor })).rejects.toThrow(/original.*(body|descriptor|graph)/i);
  });

  it.each(["unselected-outer-file", "engine scratch directory", "symbolic link", "hard-linked selected file"])("refuses %s in the physical output", async variant => {
    const native = join(path, "engine", "brain.json");
    const added = variant === "unselected-outer-file" ? join(path, "brain.json")
      : variant === "engine scratch directory" ? join(path, "engine", ".stale-stage")
      : variant === "symbolic link" ? join(path, "engine", "alien-link") : join(root, "other-owner-hard-link");
    try {
      if (variant === "unselected-outer-file") await writeFile(added, "unpublished output has no outer document");
      else if (variant === "engine scratch directory") await mkdir(added);
      else if (variant === "symbolic link") await symlink(native, added, "file");
      else await link(native, added);
      await expect(verifySavedMiniConnectedReboundPair(path, expected)).rejects.toThrow(/closure|inventory|linked/i);
    } finally { await rm(added, { recursive: true, force: true }); }
  });
});
