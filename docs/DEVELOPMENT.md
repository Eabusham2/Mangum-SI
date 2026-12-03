# Develop Omni AGI Studio

This guide covers running Studio from source, choosing checks, and building packages. For using an installed app, start with the [user guide](v2/USER_GUIDE.md).

## Requirements

- Node.js from the repository's `.nvmrc` (currently 24.18.0) and npm.
- Python 3.10–3.12 for development; release worker packaging uses CPython 3.11.
- A C++17 compiler for the native packed kernels. On Windows, install Visual Studio C++ Build Tools; on macOS, install Xcode Command Line Tools.
- Enough free disk space for dependencies, native libraries, and application data.

Use the repository-selected Node runtime for SQLite and Windows long-path support. Packaged desktop users do not need a separate Node or Python installation.

## Run locally

Clone the repository, open its directory, and use a Python virtual environment for the engine dependencies. The following commands use `python`; substitute `python3` where your system requires it.

```sh
git clone https://github.com/Eabusham2/Omni-AGI.git
cd Omni-AGI
python -m venv .venv
```

Activate the environment:

```sh
# macOS or Linux
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

Then install dependencies and start Studio:

```sh
npm ci
python -m pip install -r engine/requirements.txt
python scripts/build-native-kernels.py
npm run dev
```

Use a Python runtime and PyTorch distribution compatible with the target machine. The [release procedure](RELEASE.md) describes the platform dependency locks used for packaged workers.

### Google Workspace sign-in for a custom build

If you want the shared Google Workspace sign-in in a build you distribute, register a desktop OAuth client and configure the Workspace services using [Google's setup guide](https://developers.google.com/workspace/guides/configure-mcp-servers). The requested scopes are declared in `src/main/googleWorkspaceMcp.ts`. For the main-process build, set `MAIN_VITE_OMNI_GOOGLE_WORKSPACE_CLIENT_ID` and, if the registered desktop client requires it, `MAIN_VITE_OMNI_GOOGLE_WORKSPACE_CLIENT_SECRET`.

When running locally, the main process also accepts `OMNI_GOOGLE_WORKSPACE_CLIENT_ID` and `OMNI_GOOGLE_WORKSPACE_CLIENT_SECRET`; each overrides its build-time counterpart. A desktop client is distributed with the app: don't supply a confidential web-app secret or commit credentials or user tokens. People using your packaged app sign in through [Connected apps](v2/mcp.md#connect-google-workspace), not through environment variables.

## Repository layout

| Directory | Purpose |
| --- | --- |
| `src/renderer/` | React desktop interface |
| `src/main/` | Electron lifecycle, storage, tools, and engine supervision |
| `src/preload/` | Typed interface between the desktop UI and host services |
| `src/shared/` | Shared types and protocols |
| `engine/` | OmniCortex engine and JSON-lines worker |
| `mobile/android/`, `mobile/ios/` | Native companion apps |
| `catalog/`, `tools/` | Catalog and tool declarations |
| `tests/` | All test suites and their fixtures: desktop, engine, publisher, and mobile |
| `scripts/checks/` | Test runners and packaging, smoke, and release checks |
| `docs/` | Manuals and technical references |
| `docs/development/` | Internal implementation and evidence boundaries |

## Checks

Run checks relevant to the files you change:

```sh
npm run typecheck
npx vitest run tests/path-to-your-test.test.ts
```

The full Node and Python suites are available through `npm run test:node` and `npm run test:python`. Review a test's scope before running it: some integration checks exercise neural operations or create temporary test state. Follow the Playwright configuration for UI tests.

Desktop source/unit suites live directly in `tests/`, browser suites in
`tests/e2e/`, Python engine suites in `tests/engine/`, and material-publisher
checks in `tests/publisher/`. Android and iOS suites live in `tests/mobile/`;
Gradle and Xcode reference those locations. Test runners are in `scripts/checks/`.
Opt-in engine benchmarks and diagnostic probes are in `tests/engine/tools/`;
they are not part of normal test discovery.

Public manuals are also included in the initial-learning documentation pack. When changing a bundled manual, update its documentation-pack version and maintain the declaration, content-hash, and relevant documentation checks. Keep user instructions in the manuals and implementation and evidence boundaries in the developer reference.

## Desktop packages

Build on a native host for the target OS and architecture:

| Target | Command |
| --- | --- |
| Windows x64 | `npm run package:win` |
| Windows ARM64 | `npm run package:win:arm64` |
| macOS Intel | `npm run package:mac:x64` |
| macOS Apple Silicon | `npm run package:mac:arm64` |
| Linux x64 | `npm run package:linux:x64` |
| Linux arm64 | `npm run package:linux:arm64` |

Standard packages are written beneath `release/`. Each desktop package includes its engine worker. The [Windows ARM64 native-worker guide](v2/windows-arm64-native-qualification.md) describes its source-build route, runtime receipts and compatibility requirements without changing the release target.

See the [release procedure](RELEASE.md) for dependency locks, signing, checksums, licensing files, and verification. A local build does not publish a release.

## Learning material distribution

Starter datasets are separate downloads, not installer resources. The initial
learning selector combines the built-in catalog with the project's GitHub
training-material catalog. `src/shared/huggingFaceStarterMaterials.ts` declares
original Hugging Face files at pinned revisions, with exact sizes and SHA-256
hashes. Preserve those identities when maintaining the catalog.

`scripts/publish-training-materials.py` prepares the GitHub collections. Its
default operation inventories the supplied folder without writing files or
contacting GitHub:

```sh
python3 scripts/publish-training-materials.py --source-root '/path/to/ai train'
```

Small and Medium contain the first 1,000 and 10,000 complete records. Large
preserves complete selected files and requires an explicit `--tier large`.
The publisher excludes teacher models, tools, cache files and the metadata-only
Python-Edu index. Review each collection's actual contents and source terms;
the source directory's name is not proof that it contains training text or code.

For a draft upload, use a persistent staging directory outside both the
repository and the source tree:

```sh
python3 scripts/publish-training-materials.py \
  --source-root '/path/to/ai train' \
  --staging '/path/to/training-upload' \
  --collection tinystories --tier small --tier medium --upload
```

The publisher streams ZIP64 archives using maximum DEFLATE compression, uploads
bounded parts and records hashes, expanded sizes, attribution and completion
receipts. Repeating the command uses those receipts to verify completed assets.
An upload creates or updates a draft; `--publish` is the explicit publication
step after review. `--catalog-only` rebuilds the catalog from completed receipts
without recompressing source data. Keep the release tag in the publisher aligned
with `src/main/starterMaterialArchives.ts`.

The app validates the catalog and downloaded assets before registering a source
selection. Archive preparation checks compressed and expanded disk needs,
streams extraction with cancellation, and preserves the disk reserve. Parquet
originals stay compressed; the Pile's Zstandard source is decoded to JSONL.
Preparation never starts a brain or a learning operation. See the
[training guide](TRAINING.md#initial-learning-and-starter-materials) for the
user-facing workflow.

After publishing a training-material release, the optional transport check can
download the Small TinyStories sample, verify and unpack its ZIP64 archive, and
detach the temporary selection:

```sh
OMNI_STARTER_ARCHIVE_NETWORK_SMOKE=1 npx vitest run \
  tests/starterMaterialArchives.test.ts -t 'published GitHub prefix' --maxWorkers=1
```

This check requires less than 1 MiB of download, less than 8 MiB of unpacked data
and 2 GiB of free-space reserve. It uses isolated files and never creates or
trains a brain; the app's production disk-reserve policy is unchanged.

## Companion apps

- [Android development](../mobile/android/README.md): JDK, SDK, emulator, and APK commands.
- [iOS and iPadOS development](../mobile/ios/README.md): Xcode, simulator, provisioning, and IPA commands.

## Technical references

[Architecture](ARCHITECTURE.md) · [Streaming protocol](STREAMING_PROTOCOL.md) · [Brain archives](OMNI_FORMAT.md) · [Tool and integration APIs](v2/INTEGRATIONS.md) · [Add-on SDK](v2/plugins.md)

## Implementation contracts

- Build and recall: [ground-up native Build](development/GROUND_UP_OMNICORTEX.md), [native text and Ponder](development/NATIVE_TEXT_CONDITIONING_BOUNDARY.md), and [native memory acceptance](development/MULTISTAGE_MEMORY_ACCEPTANCE.md).
- Storage and integrity: [disk-space admission](development/DISK_SPACE_CONTRACT.md), [resource planning](RESOURCE_MEMORY_PLANNER.md), [substrate persistence](development/SUBSTRATE_PERSISTENCE.md), and [paged dirty journal and checkpoint recovery](development/PAGED_DIRTY_JOURNAL_SEAM.md).
- Isolation and rollback: [inline media and slow snapshots](development/INLINE_SLOW_SNAPSHOT_BOUNDARY.md) and [parameter diagnostics](development/PARAMETER_DIAGNOSTIC_BOUNDARY.md).
- Media: [first-use codec gateway](development/CODEC_GATEWAY_BOUNDARY.md), [video runtime provisioning](development/VIDEO_RUNTIME_PROVISIONING.md), and [same-brain voice](development/SAME_BRAIN_VOICE.md).
