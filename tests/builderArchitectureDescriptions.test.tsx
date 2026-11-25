import React from "react";
import { readFileSync } from "node:fs";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { BrainArchitectureSelector } from "../src/renderer/src/BrainArchitectureSelector";

describe("Builder architecture explanations; SSR and source wiring only", () => {
  it("shows all three truthful descriptions with stable labels, selection and direct choice callbacks", () => {
    const choices = ["basic", "standard", "ultra"] as const;
    const labels = ["Basic", "Standard", "Ultra"];
    const descriptions = [
      "Compact plain ternary weights with shared scales, without extra per-connection strength or plasticity state.",
      "The original foundation, with 16 connection-strength levels, plasticity and regional feedback.",
      "26 connection-strength levels with richer recurrent cortical processing and adaptive dynamics."
    ];
    const onChange = vi.fn();
    for (const selected of choices) {
      const html = renderToStaticMarkup(<BrainArchitectureSelector value={selected} onChange={onChange} />);
      const buttons = html.match(/<button\b[\s\S]*?<\/button>/g) ?? [];
      expect(buttons).toHaveLength(3);
      expect(html).toContain('class="working-memory-planner__choices"');
      expect(html).toContain("Auto configures resources within this choice.");
      expect(html).toContain("not intelligence ratings");
      expect(html).not.toMatch(/experimental|unavailable|smarter than/i);
      const ids: string[] = [];
      for (const [index, button] of buttons.entries()) {
        expect(button).toContain('type="button"');
        expect(button).toContain(`aria-label="${labels[index]}"`);
        expect(button).toContain(`aria-pressed="${choices[index] === selected}"`);
        expect(button).toContain(`<strong>${labels[index]}</strong>`);
        const describedBy = button.match(/aria-describedby="([^"]+)"/)?.[1];
        expect(describedBy).toBeTruthy();
        ids.push(describedBy!);
        expect(button).toContain(`<small id="${describedBy}">${descriptions[index]}</small>`);
      }
      expect(new Set(ids).size).toBe(3);
      const busy = renderToStaticMarkup(<BrainArchitectureSelector value={selected} disabled onChange={onChange} />);
      expect(busy.match(/disabled=""/g)).toHaveLength(3);
      for (const description of descriptions) expect(busy).toContain(description);
    }
    expect(onChange).not.toHaveBeenCalled(); // SSR is not a user interaction or brain creation.
    const source = readFileSync(new URL("../src/renderer/src/BrainArchitectureSelector.tsx", import.meta.url), "utf8");
    expect(source).toContain('const CHOICES: readonly ArchitectureChoice[] = ["basic", "standard", "ultra"]');
    expect(source).toContain("CHOICES.map(choice =>");
    expect(source).toContain("onClick={() => onChange(choice)}");
    expect(source).not.toContain("useEffect");
  });
});
