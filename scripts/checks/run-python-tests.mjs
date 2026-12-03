import { existsSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { delimiter, join } from "node:path";
import { fileURLToPath } from "node:url";

const requested = process.env.OMNI_PYTHON;
const trainingMaterials = process.argv.includes("--training-materials");
const root = fileURLToPath(new URL("../../", import.meta.url));
const candidates = [
  requested,
  process.platform === "win32" ? "python" : "/usr/bin/python3",
  "python3",
  "python"
].filter(Boolean);

let selected;
for (const candidate of candidates) {
  if (candidate.includes("/") && !existsSync(candidate)) continue;
  const probe = spawnSync(candidate, ["-c", trainingMaterials ? "import sys; assert sys.version_info >= (3, 10)" : "import torch; print(torch.__version__)"], {
    encoding: "utf8",
    shell: false
  });
  if (probe.status === 0) {
    selected = candidate;
    break;
  }
}

if (!selected) {
  console.error(
    trainingMaterials ? "Python 3.10 or newer is required. Set OMNI_PYTHON to its executable." : "No Python runtime with PyTorch was found. Set OMNI_PYTHON or install engine/requirements.txt."
  );
  process.exit(1);
}

console.log(`Running ${trainingMaterials ? "training-material publisher" : "OmniCortex"} tests with ${selected}`);
const result = spawnSync(
  selected,
  ["-m", "unittest", "discover", "-s", trainingMaterials ? "tests/publisher" : "tests/engine", "-t", ".", "-p", "test_*.py", "-v"],
  {
    cwd: root,
    stdio: "inherit",
    shell: false,
    env: {
      ...process.env,
      PYTHONPATH: [root, join(root, "engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter)
    }
  }
);
process.exit(result.status ?? 1);
