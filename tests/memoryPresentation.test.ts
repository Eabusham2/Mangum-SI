import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  presentJournalKind,
  presentMemoryOperation,
  presentTraceEvidence,
  presentTraceSignalMeasures
} from "../src/renderer/src/memoryPresentation";

const rendererApp = readFileSync(
  resolve(import.meta.dirname, "../src/renderer/src/App.tsx"),
  "utf8"
);

describe("memory presentation", () => {
  it("translates internal memory terms without changing stored events", () => {
    expect(presentMemoryOperation("Plasticity")).toBe("connection learning");
    expect(presentMemoryOperation("Forming temporal latents")).toBe(
      "Forming temporal neural memory"
    );
    expect(presentMemoryOperation("Latent replay and consolidation")).toBe(
      "memory rehearsal and adaptive retention"
    );
    expect(presentMemoryOperation("Human Consolidation")).toBe("adaptive retention");
    expect(presentMemoryOperation("Background consolidation")).toBe("adaptive retention");
    expect(presentMemoryOperation("Grammar-selected fact lookup")).toBe(
      "fact lookup"
    );
    expect(presentMemoryOperation("Raw key/value lookup")).toBe(
      "key/value lookup"
    );
    expect(presentMemoryOperation("Fact lookup")).toBe("Fact lookup");
    expect(presentJournalKind("consolidation")).toBe("adaptive retention");
    expect(presentJournalKind("human-consolidation")).toBe("adaptive retention");
    expect(presentJournalKind("background-consolidation")).toBe("adaptive retention");
    expect(presentJournalKind("tool-use")).toBe("tool use");
  });

  it("derives unordered trace mechanisms and measurements without positional stages", () => {
    const trace = {
      id: "trace-order-independent",
      activatedConcepts: [
        { id: "identity", label: "Identity", activation: 0.91 }
      ],
      recalledIdeas: [
        { id: "idea-one", preview: "Identity persists through change.", score: 0.84 }
      ],
      branches: 3,
      selectedBranch: 2,
      steps: [
        {
          stage: "Ponder",
          detail: "Compared three candidate continuations.",
          value: "branch 2"
        },
        {
          stage: "Connection learning",
          detail: "Strengthened a measured pathway.",
          value: "+0.018"
        },
        {
          stage: "Activated ideas",
          detail: "Spread activity across learned associations.",
          value: "0.91 mean"
        },
        {
          stage: "Background consolidation",
          detail: "Replayed retained neural activity.",
          value: "1 update"
        }
      ]
    };
    const presented = presentTraceEvidence(trace);

    expect(presented.mechanisms).toMatchObject([
      { kind: "branching", title: "Ponder", measure: "branch 2" },
      { kind: "adaptation", title: "Connection learning", measure: "+0.018" },
      { kind: "activation", title: "Activated ideas", measure: "0.91 mean" },
      { kind: "recall", title: "adaptive retention", measure: "1 update" }
    ]);
    expect(presented.activatedConcepts).toEqual(trace.activatedConcepts);
    expect(presented.recalledIdeas).toEqual(trace.recalledIdeas);
    expect(presented.candidates).toEqual([
      {
        id: "trace-order-independent:candidate:1",
        label: "Candidate 1",
        outcome: "compared"
      },
      {
        id: "trace-order-independent:candidate:2",
        label: "Candidate 2",
        outcome: "selected"
      },
      {
        id: "trace-order-independent:candidate:3",
        label: "Candidate 3",
        outcome: "compared"
      }
    ]);
    expect(presented.mechanisms.every((mechanism) => !("ordinal" in mechanism)))
      .toBe(true);

    const reordered = presentTraceEvidence({
      ...trace,
      steps: [...trace.steps].reverse()
    });
    expect(reordered.activatedConcepts).toEqual(presented.activatedConcepts);
    expect(reordered.recalledIdeas).toEqual(presented.recalledIdeas);
    expect(reordered.candidates).toEqual(presented.candidates);
    expect(Object.fromEntries(
      reordered.mechanisms.map((mechanism) => [mechanism.title, mechanism.kind])
    )).toEqual(Object.fromEntries(
      presented.mechanisms.map((mechanism) => [mechanism.title, mechanism.kind])
    ));
  });

  it("keeps signal/vector activity separate from captured recall preview counts", () => {
    const trace = {
      steps: [
        {
          stage: "neural-associative-sequence recall",
          detail: "Spread signed activity through the recalled pathway.",
          value: "25 active, 33 inhibited signals"
        },
        {
          stage: "vector activation",
          detail: "Measured current recurrent activity.",
          value: "1 active vectors"
        },
        {
          stage: "timing",
          detail: "Recorded elapsed time.",
          value: "4 ms"
        }
      ]
    };

    expect(presentTraceSignalMeasures(trace)).toEqual([
      "25 active, 33 inhibited signals",
      "1 active vectors"
    ]);
    expect(rendererApp).not.toContain("Ideas activated");
    // Signal and recall metadata stay available without restoring the removed
    // standalone Trace page or its old inspection counters.
    expect(rendererApp).not.toContain('view === "trace"');
    expect(rendererApp).toContain("recentTrace.steps.map");
  });
});
