/// <reference types="vite/client" />
import helper from "./waylandInputPortalHelper.js?raw";
import type {
  DeviceInputAction,
  DeviceInputActionCapability,
  DeviceInputResult,
  DeviceProcessInvocation,
  DeviceProcessOutcome
} from "./deviceInput";

const EXECUTABLE = "/usr/bin/gjs";
const PREPARE_MS = 30_000;
const PROBE_MS = 4_000;
const CLEANUP_MS = 1_000;
const KEYBOARD = 1;
const POINTER = 2;

type Environment = Readonly<Record<string, string | undefined>>;

export function isWaylandInputSession(environment: Environment): boolean {
  return environment.XDG_SESSION_TYPE?.trim().toLowerCase() === "wayland" ||
    Boolean(environment.WAYLAND_DISPLAY?.trim() || environment.WAYLAND_SOCKET?.trim());
}

export function waylandInputInvocation(
  command: { action: "probe" } | { action: DeviceInputAction; timeoutMs: number },
  signal: AbortSignal | undefined,
  environment: Environment
): DeviceProcessInvocation {
  const prepareMs = command.action === "probe" ? PROBE_MS : PREPARE_MS;
  return {
    executable: EXECUTABLE,
    args: ["-c", helper],
    stdin: JSON.stringify({ ...command, prepareMs }),
    timeoutMs: prepareMs + (command.action === "probe" ? 0 : command.timeoutMs) + CLEANUP_MS,
    signal,
    environment: {
      ...environment,
      // Use system GJS/GIO rather than any libraries bundled with the AppImage.
      GJS_PATH: undefined,
      GI_TYPELIB_PATH: undefined,
      GIO_EXTRA_MODULES: undefined,
      GIO_MODULE_DIR: undefined,
      LD_LIBRARY_PATH: undefined,
      LD_PRELOAD: undefined
    },
    shell: false,
    windowsHide: true
  };
}

function report(outcome: DeviceProcessOutcome): Record<string, unknown> | undefined {
  if (outcome.exitCode !== 0 || outcome.outputTruncated || outcome.cancelled || outcome.timedOut) return;
  try {
    const value: unknown = JSON.parse(outcome.stdout);
    if (value && typeof value === "object" && !Array.isArray(value)) {
      return value as Record<string, unknown>;
    }
  } catch {
    // An incomplete or unrecognized response is never a completed input.
  }
}

const requiresConsent = "Wayland input requires Studio approval and access granted by the desktop's Remote Desktop portal.";
const unavailable = "The active Wayland desktop does not expose a usable Remote Desktop portal.";
const missingGjs = "Wayland host input requires the system GJS runtime at /usr/bin/gjs.";

export function waylandInputCapabilityProbe(outcome: DeviceProcessOutcome): {
  hasPortal: boolean; actions: Record<DeviceInputAction, DeviceInputActionCapability>;
} {
  const value = report(outcome);
  const devices = value?.status === "ready" && Number.isInteger(value.devices) &&
    Number(value.devices) >= 0 && Number(value.devices) <= 0xffffffff ? Number(value.devices) : 0;
  const hasPortal = Boolean(devices & (KEYBOARD | POINTER));
  const capability = (mask: number, requiresMonitor = false): DeviceInputActionCapability => {
    const supported = Boolean(devices & mask) && (!requiresMonitor || value?.monitors === true);
    return {
      supported,
      available: false,
      permission: supported ? "required" : "unknown",
      reason: outcome.cancelled ? "Capability detection was cancelled." :
        supported ? requiresConsent :
          outcome.errorCode === "ENOENT" ? missingGjs :
            hasPortal ? "The Wayland portal does not advertise the required input device or monitor source." : unavailable
    };
  };
  return {
    hasPortal,
    actions: {
      "move-pointer": capability(POINTER, true),
      click: capability(POINTER),
      scroll: capability(POINTER),
      "key-press": capability(KEYBOARD),
      text: capability(KEYBOARD)
    }
  };
}

export function waylandInputResult(
  outcome: DeviceProcessOutcome,
  signal?: AbortSignal
): Pick<DeviceInputResult, "state" | "errorCode" | "error"> {
  if (outcome.cancelled || signal?.aborted) {
    return { state: "cancelled", errorCode: "cancelled", error: "Device input was cancelled." };
  }
  const status = report(outcome)?.status;
  if (outcome.timedOut || status === "timed-out") {
    return { state: "failed", errorCode: "timed-out", error: "Wayland portal consent or input timed out." };
  }
  if (status === "complete") return { state: "complete" };
  if (status === "permission-required" || status === "session-closed") {
    return { state: "denied", errorCode: "permission-required",
      error: "The Wayland portal denied the required device access or closed the session." };
  }
  if (status === "target-unavailable") {
    return { state: "unavailable", errorCode: "capability-unavailable",
      error: "The point is outside the selected Wayland monitor or its logical bounds are unavailable." };
  }
  if (status === "unavailable" || outcome.errorCode === "ENOENT") {
    return { state: "unavailable", errorCode: "capability-unavailable",
      error: outcome.errorCode === "ENOENT" ? missingGjs : unavailable };
  }
  if (status === "invalid-text") {
    return { state: "failed", errorCode: "invalid-command",
      error: "Wayland text input cannot translate this control character or invalid Unicode." };
  }
  return { state: "failed", errorCode: "backend-failed", error: "The Wayland portal did not complete the requested input." };
}
