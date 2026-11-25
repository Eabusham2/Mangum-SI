# Learn from skills

Teach a brain from skill instructions and their supporting material through **Learn** or **Training & Evolution**.

## Choose your material

You can select:

- A `SKILL.md` file for its instructions and metadata.
- A complete skill folder, including references, scripts, templates, and supported media.
- A ZIP or ZIP-based `.skill` package to keep a skill's files together.
- A repository folder containing `.claude/skills`, `.agents/skills`, or `.codex/skills`.

This covers instruction bundles used by tools such as Claude, ChatGPT, Claude Code, and Codex. Export or download the actual skill files first; an account link or a proprietary package without readable skill material is not a learning source.

## Add a skill

1. Open your brain and choose **Learn**, or open **Training & Evolution**.
2. Select the skill file, package, or folder.
3. Review the selected sources and start learning.
4. Check the progress and any reported skipped or unsupported files.

For a phone upload, use a ZIP or `.skill` bundle when the skill has supporting files. See [mobile learning](mobile-companions.md#learn-from-a-file).

## How the material is used

Instructions and YAML metadata are read as learning material. Scripts are read as code examples. Importing a skill does not run its scripts, install dependencies, or change the brain's tool permissions. Fields such as `allowed-tools` describe the source; actual access is controlled in **Tools & permissions**.

Omni preserves relative file relationships and reports unsupported binary assets. Unsafe archive paths and symbolic links are rejected. Your source-retention settings apply to skill material in the same way as other learning sources.

Completing a source means it has passed through learning. You can then try a relevant task to see how well the brain uses it.

To add executable app features instead, see [add-ons](plugins.md).
