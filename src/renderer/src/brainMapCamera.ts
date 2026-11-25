export interface BrainMapCamera { zoom: number; x: number; y: number }
export const initialBrainMapCamera: BrainMapCamera = { zoom: 1, x: 0, y: 0 };

/** Display-only navigation; never changes the queried records or neural state. */
export function zoomBrainMapCamera(camera: BrainMapCamera, factor: number, point = { x: 500, y: 325 }): BrainMapCamera {
  if (!Number.isFinite(factor) || factor <= 0 || !Number.isFinite(point.x) || !Number.isFinite(point.y)) return camera;
  const zoom = Math.max(0.4, Math.min(8, camera.zoom * factor));
  const ratio = zoom / camera.zoom;
  return { zoom, x: point.x - 500 - (point.x - 500 - camera.x) * ratio,
    y: point.y - 325 - (point.y - 325 - camera.y) * ratio };
}

export function brainMapPointerPoint(clientX: number, clientY: number, bounds: Pick<DOMRect, "left" | "top" | "width" | "height">) {
  const scale = Math.min(bounds.width / 1000, bounds.height / 650);
  if (!Number.isFinite(scale) || scale <= 0) return undefined;
  return { x: (clientX - bounds.left - (bounds.width - 1000 * scale) / 2) / scale,
    y: (clientY - bounds.top - (bounds.height - 650 * scale) / 2) / scale };
}
