import { vi } from "vitest";
import type { BrainService } from "../../src/main/brainService";
import type { EngineSupervisor } from "../../src/main/engineSupervisor";

/** Real explicit lifecycle admission, with only the native process boundary inert.
 * Chat/receipt/merge fixtures keep their original request assertions independent
 * of this prior Load, and never start optional background learning in teardown.
 */
export async function loadFixtureInstance(service: BrainService, brainId: string): Promise<void> {
  const engine = service.engine;
  if (!vi.isMockFunction(engine.request)) throw new Error("Fixture Load requires an inert request boundary.");
  const originalRequest = engine.request;
  engine.instanceStatus = vi.fn(async id => ({ brainId: id, learnedRuntimeResident: true,
    minimumContextTokens: 0, reconnect: [] }));
  engine.request = vi.fn(async (method, params) => {
    if (method !== "load" || params?.brainId !== brainId) throw new Error("Unexpected fixture Load dispatch.");
    return {};
  }) as EngineSupervisor["request"];
  vi.spyOn(service, "resumeCompletedActionLearning").mockImplementation(() => undefined);
  vi.spyOn(service, "resumePendingChatLearning").mockImplementation(() => undefined);
  try {
    const loaded = await service.loadInstance(brainId);
    if (loaded.phase !== "loaded") throw new Error(loaded.error?.message ?? "Fixture instance did not Load.");
  } finally {
    engine.request = originalRequest;
  }
}
