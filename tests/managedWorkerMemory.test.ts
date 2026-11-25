/** Pure launcher environment fixture; never launch a worker or probe RAM. */
import { describe, expect, it } from "vitest";
import { managedWorkerMemoryEnvironment } from "../src/main/engineSupervisor";

describe("trusted managed-family memory ownership", () => {
  it("always binds the app's actual PID, not a supplied environment owner", () => {
    const caller = { OMNI_MEMORY_OWNER_PID: "1", CUSTOM_KEY: "fixture" };
    const actual = managedWorkerMemoryEnvironment(caller);
    expect(actual.OMNI_MEMORY_OWNER_PID).toBe(String(process.pid));
    expect(actual.CUSTOM_KEY).toBe("fixture");
    expect(caller.OMNI_MEMORY_OWNER_PID).toBe("1");
  });
  it("admits worker-family scope only through the trusted launch option", () => {
    const caller = { OMNI_MEMORY_OWNER_PID: "1", OMNI_MEMORY_OWNER_SCOPE: "brain-worker-family", OMNI_MEMORY_BRAIN_OWNER_ID: "untrusted", OMNI_MEMORY_BRAIN_WORKER_PID: "99", OMNI_MEMORY_OWNER_SESSION: "untrusted" };
    expect(managedWorkerMemoryEnvironment(caller).OMNI_MEMORY_OWNER_SCOPE).toBeUndefined();
    expect(managedWorkerMemoryEnvironment(caller).OMNI_MEMORY_BRAIN_OWNER_ID).toBeUndefined();
    const session = "11111111-1111-1111-1111-111111111111";
    const own = managedWorkerMemoryEnvironment(caller, undefined, "brain-worker-family", "brain-a", session);
    expect(own.OMNI_MEMORY_OWNER_SCOPE).toBe("brain-worker-family");
    expect(own.OMNI_MEMORY_OWNER_PID).toBe(String(process.pid));
    expect(own.OMNI_MEMORY_BRAIN_OWNER_ID).toBe("brain-a");
    expect(own.OMNI_MEMORY_BRAIN_WORKER_PID).toBeUndefined();
    expect(managedWorkerMemoryEnvironment(caller).OMNI_MEMORY_BRAIN_WORKER_PID).toBeUndefined();
    expect(own.OMNI_MEMORY_OWNER_SESSION).toBe(session);
    expect(managedWorkerMemoryEnvironment(caller).OMNI_MEMORY_OWNER_SESSION).toBeUndefined();
    expect(() => managedWorkerMemoryEnvironment(caller, undefined, "brain-worker-family", "brain-a")).toThrow(/inventory session/);
    expect(() => managedWorkerMemoryEnvironment(caller, undefined, "brain-worker-family")).toThrow(/trusted saved owner/);
  });
});
