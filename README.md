# Omni AGI Studio v2

Build a personal AI, teach it from your own material, and keep working with it in one continuous conversation.

Omni AGI Studio is a desktop app for Windows, macOS, and Linux. Each **brain** is a saved OmniCortex model with its own learned state, conversation, files, and settings. Use it to explore learning, work with documents and media, and connect tools you choose.

Omni is research software. A new brain needs training, and its responses and generated media depend on its learning and available hardware.

**Mini**, **Basic**, **Standard** and **Ultra** are architecture choices, not fixed intelligence levels. New Mini brains use one fixed starting core size with a choice of 0.10, 0.30 (default), or 0.55 BPW LittleBit presets. These figures describe packed weights, not the whole save or the RAM it needs. Mini keeps its learned state on CPU. With Acceleration on, eligible chat work can also use compatible Metal, CUDA, Vulkan or ROCm GPUs, or a selected NPU, TPU, LPU or Intel XPU. The app keeps CPU execution where the device path is unavailable, changes results, or is slower. Basic uses plain grouped ternary connections with shared scales; Standard adds 16 connection-strength levels and regional, learning and sensory refinements; Ultra uses 26 strength levels and six processing roles. New Basic, Standard and Ultra brains start with an untrained scaffold sized from the built-in lessons and selected initial material. **Auto** plans resources within your choice. Actual resource, compatibility and ownership checks still apply.

[Get started](docs/v2/USER_GUIDE.md) · [Downloads](https://github.com/Eabusham2/Omni-AGI/releases) · [Documentation](docs/README.md)

## What you can do

- **Keep a continuous conversation.** Send a message, queue a follow-up, steer an active reply, or stop it. Attach files for the current task and keep useful outputs in the conversation.
- **Teach your brain.** Learn from text, documents, folders, datasets, images, audio, video, web sources, and skill bundles. Optional starter materials help you choose a first learning set.
- **Work with media.** Ask for images, audio, or video in chat, use voice calls and permitted camera or screen input, and save imagination recordings. These use the brain's native multimodal regions.
- **Connect your tools.** Configure files, web browsing, calendars, maps, timers, MCP servers, and supported connected apps. Choose what each brain may use.
- **Make it your workspace.** Adjust appearance, manage RAM and storage, use a remote host, and enable agent forks within your allocation.
- **Delegate to agents.** Use Omni self-forks or your configured local/API helper models through shared agent controls, permissions and allocation. [Connect models and use agents](docs/v2/agents-and-model-connections.md).
- **Keep and share your work.** Save recovery points, duplicate brains, merge selected brains into a new one, or export a `.omni` archive.
- **Extend the app.** Import or create add-ons for tools, themes, panels, learning formats, and trusted backend features.

## Install

Choose an asset for your operating system and processor from the [release downloads](https://github.com/Eabusham2/Omni-AGI/releases). Check the version on the release page; these manuals describe v2.

| Platform | Package options |
| --- | --- |
| Windows | Installer or ZIP; x64 and ARM64 |
| macOS | DMG or ZIP; Apple Silicon (arm64) and Intel (x64) |
| Linux | AppImage, DEB, or tar.gz; x64 and arm64 |

Packaged desktop apps include their runtime. Node.js and Python are needed only when [running from source](docs/DEVELOPMENT.md). Leave disk space for your learning material, saved brains, and backups. Studio checks the available resources during setup. Use the release notes for the matching package; the platform list is not a claim that every architecture/device combination has completed full lifecycle testing.

In builds with **Updates** in the title bar, use **Check for updates**, then **Download**. Automatic checks can be turned off there. Omni verifies the stable GitHub release and downloads the package for your platform. **Install** waits for saved work before replacing the application or opening the system installer. For eligible macOS and Linux portable workspaces, [Install in place](docs/v2/portable-workspaces.md#update-a-portable-workspace) updates the runtime without replacing saved files. A fresh portable copy is the option for moving to another device or path. If your build doesn’t have the Updates control yet, install a newer package once from GitHub.

The Android and iPhone/iPad companions connect to a running Studio brain. Follow the [companion guide](docs/v2/mobile-companions.md) for pairing and installation details.

## Start your first brain

1. Open Studio and follow the tour. Use **Fast play** or **Skip tutorial**, or reopen it later with **Guide**.
2. On Home, choose **Build a new brain** and give it a name.
3. Choose initial learning material. You can combine your own sources with downloadable starter selections.
4. In **Memory & storage**, choose **Mini**, **Basic**, **Standard** or **Ultra**, then review resources and tool access. **Auto** plans RAM/context/storage without switching architecture. Basic, Standard and Ultra keep their material-based starting target if the allocation is too small. Increase the allocation or enable a supported automatic budget increase. A 90% RCC pause can also clear after reducing agents, once the retained work fits a fresh resource check. Studio reports resource, format and supported-device blockers before creation.
5. Choose **Create** and let initial learning finish.
6. Open the brain, review its fit when prompted, and start a conversation.

Have a saved brain already? Choose **Import brain** on Home and select its `.omni` file.

For the complete walkthrough, see the [user guide](docs/v2/USER_GUIDE.md).

## Everyday controls

| Control | What it does |
| --- | --- |
| **Attach** | Gives the current task access to selected files. |
| **Learn** | Adds selected material to the brain's learning workflow. |
| **Queue** | Saves a message to send after the active reply. |
| **Steer** | Sends a direction for the active reply; hold Ctrl or Command while submitting. |
| **Stop** | Requests the active work to stop and keeps completed output. |
| **Back** | Returns to the previous view while retaining the workspace. |
| **Unload** | Saves supported running state and releases the brain's runtime resources. |

Use **Training & Evolution** for ongoing learning, **Brain map** to explore recorded connections, **Tools & permissions** for access and integrations, and **Settings** for detailed configuration.

Use **Appearance → Performance → Acceleration** to control optional speedups for local Omni chat, Best Work, and native agent forks. The switch applies to new work and does not change the brain or its device allocation.

Replies have no default architecture-based length budget, and generated-media previews have no default tier count cap. Natural completion, an explicit request limit, **Stop**, permissions and actual resource pressure are separate controls. More output is not a quality guarantee.

Merges combine eligible brains of the same architecture while preserving their learned regions and parent history; they do not convert another architecture's weights.

## Your data and connections

Brain data is stored on the machine running it. A remote-hosted brain uses the selected server. Web tools, connected services, optional API assistants, and learning downloads contact their configured services when used.

Review access in **Tools & permissions**. Available policies let you turn a tool off, approve its actions, or allow it to run under the selected policy. Connections and operating-system permissions may require separate setup.

With **Omni interface settings**, you can ask a brain to adjust app preferences,
its runtime settings and plugins through the existing interface. Code activation
and access changes retain exact review; saved credentials are not exposed.
See [settings through chat](docs/v2/app-settings.md).

A regular brain export can contain conversations, learned source material, files, and personal information. Keep private backups private and review any archive before sharing. Installation credentials and live access grants must be configured on the destination.

See [connections and tools](docs/v2/INTEGRATIONS.md), [backups and exports](docs/v2/USER_GUIDE.md#backups-and-exports), and [remote hosting](docs/v2/remote-hosting.md).

## Documentation

- [User guide](docs/v2/USER_GUIDE.md) — setup, conversation, learning, settings, and troubleshooting.
- [Learning guide](docs/TRAINING.md) — sources, progress, recovery, and teacher-assisted learning.
- [Skills as learning material](docs/v2/skill-learning.md) — `SKILL.md`, folders, ZIP, and `.skill` files.
- [Connections and tools](docs/v2/INTEGRATIONS.md) — services, permissions, and configuration.
- [Add-ons](docs/v2/plugins.md) — install, create, and manage extensions.
- [Mobile companions](docs/v2/mobile-companions.md) — use the same brain from a phone or tablet.
- [Developer setup](docs/DEVELOPMENT.md) — run from source, repository layout, and package commands.
- [All documentation](docs/README.md) — guides and technical references.

## Help and contact

For a problem, include your operating system, app version, what you were doing, and the visible error in a [GitHub issue](https://github.com/Eabusham2/Omni-AGI/issues). Keep API keys, pairing codes, private conversations, and brain archives out of public reports.

Developed by **Eabusham2 (Eyad Abushama)**. [GitHub](https://github.com/Eabusham2) · [eabusham2@gmail.com](mailto:eabusham2@gmail.com)

## License

See the [PolyForm Noncommercial License 1.0.0](LICENSE.md), [commercial licensing information](COMMERCIAL_LICENSE.md), and [third-party notices](THIRD_PARTY_NOTICES.md).

## Search keywords (ignore)

`experimental-ai`, `ai-research`, `continual-learning`, `local-ai`, `neural-networks`, `ternary-neural-networks`,
`spiking-neural-networks`, `stdp`, `liquid-neural-networks`, `fast-weights`, `associative-memory`, `recurrent-networks`,
`neural-plasticity`, `pytorch`, `python`, `electron`, `typescript`, `react`,
`desktop-app`, `windows`, `macos`, `linux`, `multimodal-learning`, `model-training`,
`checkpoints`, `model-forking`, `content-addressed-storage`, `model-context-protocol`, `mcp`, `tool-permissions`,
`plugin-sdk`, `sandboxed-artifacts`, `android-companion`, `ios-companion`, `streaming-archives`, `language-model`
