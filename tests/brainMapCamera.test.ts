import { describe, expect, it } from "vitest";
import { brainMapPointerPoint, initialBrainMapCamera, zoomBrainMapCamera } from "../src/renderer/src/brainMapCamera";

describe("display-only brain map navigation", () => {
  it("zooms around the pointer, preserving the selected layout point", () => {
    const camera = { zoom: 2, x: 20, y: -30 }, point = { x: 650, y: 400 };
    const zoomed = zoomBrainMapCamera(camera, 1.25, point);
    expect((point.x - 500 - camera.x) / camera.zoom).toBeCloseTo((point.x - 500 - zoomed.x) / zoomed.zoom);
    expect((point.y - 325 - camera.y) / camera.zoom).toBeCloseTo((point.y - 325 - zoomed.y) / zoomed.zoom);
    expect(camera).toEqual({ zoom: 2, x: 20, y: -30 });
  });
  it("has bounded zoom and ignores invalid input instead of changing graph data", () => {
    expect(zoomBrainMapCamera(initialBrainMapCamera, 100).zoom).toBe(8);
    expect(zoomBrainMapCamera(initialBrainMapCamera, 0.001).zoom).toBe(0.4);
    expect(zoomBrainMapCamera(initialBrainMapCamera, Number.NaN)).toBe(initialBrainMapCamera);
    expect(zoomBrainMapCamera(initialBrainMapCamera, -1)).toBe(initialBrainMapCamera);
  });
  it("accounts for SVG letterboxing when converting pointer coordinates", () => {
    expect(brainMapPointerPoint(600, 400, { left: 100, top: 50, width: 1000, height: 700 })).toEqual({ x: 500, y: 325 });
    expect(brainMapPointerPoint(100, 50, { left: 100, top: 50, width: 0, height: 0 })).toBeUndefined();
  });
});
