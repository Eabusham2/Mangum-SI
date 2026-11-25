# Disposable Side Chat and Native Context Merge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add temporary read-only side chats and make side/agent merges transfer exact child context into the existing parent.

**Architecture:** Extend the reviewed native overlay operation with an exact retained-context participant. Keep side-chat admission, temporary state, and close/merge routing main-owned; reuse the existing chat surface in a separate read-only session.

**Tech Stack:** Python native worker, Electron main/preload, React.

**Spec:** [Disposable side chat](../specs/2026-11-25-disposable-side-chat-design.md)

## Global constraints

- No learned writes, long-term memory, agents, Best Work, or write-capable tools while the side chat is open.
- Close archives only. Merge adopts context and disjoint older evidence into the existing parent, never through a synthetic message.
- Respect the parent's RCC, preserve its existing conversation, and never discard the source on a blocked or unconfirmed merge.
- No subagents, commits, or real user brain changes for verification in this side conversation.

## Review focus

- Parent and child both advanced: retain the distinct context spans and do not overwrite the parent.
- Context changes after review or exceeds capacity: refuse before dispatching the native merge and retain the source.
- Repeated source IDs: do not copy unchanged inherited context twice.
- Session has evicted turns: keep the full local transcript; merge disjoint older evidence at most once.
- Redocking and closing during generation: keep one native owner and do not release it before its final decision is durable.

### Task 1: Native retained context in ordinary agent merges

**Files:** `engine/omni_core/retained_context_merge.py`, `engine/worker.py`,
`engine/omni_core/brain.py`, `engine/omni_core/basic_overlay.py`, `src/main/brainService.ts`,
`src/main/index.ts`, `tests/engine/test_retained_context_merge.py`.

- [x] Test inherited-span deduplication, independent turns on both branches, exact review, and overflow refusal.
- [x] Add a reviewed `includeRetainedContext` participant to the same overlay preview/save boundary; make the native agent coordinator request it.
- [x] Run constructor-free native contracts and host TypeScript checks (16 Python tests, 52 coordinator/spawner tests, TypeScript passed). No live brain merge was run.

### Task 2: Temporary fork and close/merge custody

**Interfaces:** The main-only session binds exact parent, native fork, allocation lease,
transcript, and context-coverage IDs. Provide `open`, `send`, `close`, and `merge`
operations; only the final two may expose the source to archive or parent merge.

- [x] Test isolated read-only inference, no learned writes, empty inherited conversation, RCC refusal, rollover, and close/merge recovery.
- [x] Wire the side session through native fork admission and a bounded inference-only turn; allow only explicitly audited read-only actions.
- [x] Record evicted turns locally and import them only as disjoint native merge evidence after explicit merge.

### Task 3: Side panel and launch routes

- [x] Test aliases, model action, resizing/docking/pop-out, and the same native owner across renderers.
- [x] Reuse the composer layout and implement the floating/docked/standalone views and explicit X decision without changing ordinary chat behavior.
- [x] Verify interaction and RCC refusal in focused checks and update the user guide. Browser interaction used the real renderer with a mock bridge; Electron window creation and live-model inference/merge were not exercised.
