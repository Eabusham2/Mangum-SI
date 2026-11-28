import { createHash } from "node:crypto";
import { runInNewContext } from "node:vm";
import { describe, expect, it } from "vitest";
import {
  HostDeviceInputBackend,
  type DeviceInputAuthorization,
  type DeviceProcessInvocation,
  type DeviceProcessRunner
} from "../src/main/deviceInput";

const portal = "org.freedesktop.portal.Desktop";
const desktop = "/org/freedesktop/portal/desktop";
const remote = "org.freedesktop.portal.RemoteDesktop";
const screenCast = "org.freedesktop.portal.ScreenCast";
const request = "org.freedesktop.portal.Request";
const session = "org.freedesktop.portal.Session";
const properties = "org.freedesktop.DBus.Properties";
const owner = ":1.8";
const clientPath = "1_42";
const authorization: DeviceInputAuthorization = {
  granted: true,
  policy: "full-authority",
  decisionId: "reviewed:wayland-input",
  humanApproved: true
};

class Variant {
  constructor(readonly signature: string, readonly value: unknown) {}
  get_type_string() { return this.signature; }
  deep_unpack() { return this.value; }
}

interface Call {
  to: string;
  path: string;
  iface: string;
  method: string;
  input: Variant;
}

interface PortalOptions {
  devices?: number;
  monitorTypes?: number;
  granted?: number;
  responseCode?: number;
  streams?: Array<[number, Record<string, Variant>]>;
  unexpectedHandle?: boolean;
  revokeAtFirstEvent?: boolean;
  rejectEvent?: boolean;
  stallConsent?: boolean;
  legacyGio?: boolean;
}

// Execute the actual packaged helper source. Substitute only GIO/GLib and the
// external portal so the JS call signatures, signals and custody are exercised.
function mockPortal(options: PortalOptions = {}) {
  const invocations: DeviceProcessInvocation[] = [];
  const calls: Call[] = [];
  let tokenCount = 0;
  const runner: DeviceProcessRunner = async (invocation) => {
    invocations.push(invocation);
    const [flag, program] = invocation.args;
    if (invocation.executable !== "/usr/bin/gjs" || flag !== "-c" || !program) {
      return { exitCode: null, stdout: "", stderr: "", errorCode: "ENOENT" };
    }
    return await new Promise((resolve) => {
      const signals = new Map<number, {
        from: string; iface: string; member: string; path: string | null;
        handle: (...args: unknown[]) => void;
      }>();
      const timers = new Map<number, ReturnType<typeof setTimeout>>();
      let nextId = 0;
      let stdout = "";
      let sessionPath = "";
      const emit = (from: string, iface: string, member: string, path: string, params: Variant) => {
        for (const sub of signals.values()) {
          if (sub.from === from && sub.iface === iface && sub.member === member &&
            (sub.path === null || sub.path === path)) {
            sub.handle(bus, from, path, iface, member, params);
          }
        }
      };
      const bus = {
        get_unique_name: () => ":1.42",
        call(to: string, path: string, iface: string, method: string, input: Variant, reply: VariantType,
          _flags: number, _timeout: number, _cancellable: unknown,
          callback: (connection: unknown, result: Variant | Error) => void) {
          calls.push({ to, path, iface, method, input });
          queueMicrotask(() => {
            let result: Variant | Error;
            if (to === "org.freedesktop.DBus" && method === "GetNameOwner") {
              result = new Variant("(s)", [owner]);
            } else if (iface === properties && method === "Get" && (to === portal || to === owner)) {
              const [propertyInterface, property] = input.value as [string, string];
              const value = property === "version" ? 2 :
                propertyInterface === remote && property === "AvailableDeviceTypes" ? options.devices ?? 3 :
                propertyInterface === screenCast && property === "AvailableSourceTypes" ? options.monitorTypes ?? 1 :
                undefined;
              result = value === undefined ? new Error("Unknown property") : new Variant("(v)", [new Variant("u", value)]);
            } else if (to !== owner) {
              result = new Error("Not sent to the portal owner");
            } else if (["CreateSession", "SelectDevices", "SelectSources", "Start"].includes(method)) {
              const args = input.value as Array<unknown>;
              const opts = args.at(-1) as Record<string, Variant>;
              const requestPath = `${desktop}/request/${clientPath}/${opts.handle_token?.value}`;
              let response: Record<string, Variant> = {};
              if (method === "CreateSession") {
                sessionPath = `${desktop}/session/${clientPath}/${opts.session_handle_token?.value}`;
                response = { session_handle: new Variant("s", sessionPath) };
              } else if (method === "Start") {
                const selected = calls.filter((entry) => entry.method === "SelectDevices").at(-1);
                const [, selectOptions] = selected?.input.value as [string, Record<string, Variant>];
                response = {
                  devices: new Variant("u", options.granted ?? selectOptions.types?.value),
                  clipboard_enabled: new Variant("b", false),
                  ...(options.streams ? { streams: new Variant("a(ua{sv})", options.streams) } : {})
                };
              }
              const code = method === "Start" ? options.responseCode ?? 0 : 0;
              // The portal signal can precede its method reply. Also simulate
              // a success signal from the wrong sender before the actual reply.
              if (method === "Start") emit(":1.99", request, "Response", requestPath,
                new Variant("(ua{sv})", [0, response]));
              if (!(method === "Start" && options.stallConsent)) {
                emit(owner, request, "Response", requestPath, new Variant("(ua{sv})", [code, response]));
              }
              result = new Variant("(o)", [options.unexpectedHandle && method === "Start"
                ? `${desktop}/request/${clientPath}/other`
                : requestPath]);
            } else if (method.startsWith("Notify")) {
              if (options.revokeAtFirstEvent) {
                emit(owner, session, "Closed", sessionPath, new Variant("(a{sv})", [{}]));
              }
              result = options.rejectEvent ? new Error("Backend rejected input") : new Variant("()", []);
            } else if (method === "Close") {
              result = new Variant("()", []);
            } else {
              result = new Error("Unexpected method");
            }
            if (result instanceof Variant && result.signature !== reply.signature) {
              result = new Error("Unexpected reply signature");
            }
            callback(bus, result);
          });
        },
        call_finish(result: Variant | Error) {
          if (result instanceof Error) throw result;
          return result;
        },
        signal_subscribe(from: string, iface: string, member: string, path: string | null,
          _arg0: string | null, _flags: number, handle: (...args: unknown[]) => void) {
          signals.set(++nextId, { from, iface, member, path, handle });
          return nextId;
        },
        signal_unsubscribe(id: number) { signals.delete(id); }
      };
      class VariantType {
        constructor(readonly signature: string) {}
      }
      const stdin = new Uint8Array(Buffer.from(invocation.stdin ?? "", "utf8"));
      class InputStream {
        private offset = 0;
        constructor(options: { fd: number }) {
          if (options.fd !== 0) throw new Error("The helper must read the inherited stdin descriptor");
        }
        read_bytes(count: number) {
          const bytes = stdin.subarray(this.offset, this.offset + Math.min(count, 7));
          this.offset += bytes.length;
          return { get_data: () => bytes };
        }
      }
      runInNewContext(program, {
        imports: {
          gi: {
            get GioUnix() {
              if (options.legacyGio) throw new Error("GioUnix is not installed");
              return { InputStream };
            },
            Gio: {
              BusType: { SESSION: 2 },
              DBusCallFlags: { NONE: 0 },
              DBusSignalFlags: { NONE: 0 },
              UnixInputStream: options.legacyGio ? InputStream : undefined,
              bus_get_sync: () => bus
            },
            GLib: {
              Variant, VariantType, PRIORITY_DEFAULT: 0, SOURCE_REMOVE: false,
              MainLoop: {
                new: () => ({
                  run() {},
                  quit() {
                    for (const timer of timers.values()) clearTimeout(timer);
                    resolve({ exitCode: 0, stdout, stderr: "" });
                  }
                })
              },
              uuid_string_random: () => `00000000-0000-4000-8000-${String(++tokenCount).padStart(12, "0")}`,
              get_monotonic_time: () => performance.now() * 1_000,
              timeout_add: (_priority: number, ms: number, fn: () => void) => {
                const id = ++nextId;
                timers.set(id, setTimeout(() => {
                  timers.delete(id);
                  fn();
                }, options.stallConsent ? 2 : ms));
                return id;
              },
              Source: {
                remove: (id: number) => { clearTimeout(timers.get(id)); timers.delete(id); }
              }
            }
          }
        },
        TextDecoder,
        print: (text: string) => { stdout += text + "\n"; }
      });
    });
  };
  const backend = new HostDeviceInputBackend({
    platform: "linux",
    runner,
    environment: { WAYLAND_DISPLAY: "wayland-0", DISPLAY: ":0" }
  });
  const notifications = () => calls.filter(({ method }) => method.startsWith("Notify"));
  return { backend, calls, invocations, notifications };
}

describe("Wayland desktop input", () => {
  it("quietly probes available portal devices even when a Wayland session also has DISPLAY", async () => {
    const fake = mockPortal({ devices: 2, monitorTypes: 0 });

    const capabilities = await fake.backend.detectCapabilities();

    expect(capabilities).toMatchObject({ backend: "linux-wayland-portal", available: false });
    expect(capabilities.actions.click).toMatchObject({ supported: true, available: false, permission: "required" });
    expect(capabilities.actions["move-pointer"]).toMatchObject({ supported: false, available: false });
    expect(capabilities.actions["key-press"]).toMatchObject({ supported: false, available: false });
    expect(fake.calls.map(({ method }) => method).filter((method) => method !== "GetNameOwner"))
      .toEqual(["Get", "Get"]);
    expect(fake.invocations[0]).toMatchObject({ shell: false, executable: "/usr/bin/gjs" });
  });

  it("requests pointer-only consent per click and closes the session after releasing the button", async () => {
    const fake = mockPortal();

    const result = await fake.backend.execute({ action: "click", button: "right" }, { authorization });

    expect(result).toMatchObject({
      ok: true, state: "complete", audit: { backend: "linux-wayland-portal", policyDecisionId: authorization.decisionId }
    });
    expect(fake.calls.filter(({ iface }) => iface !== properties && iface !== "org.freedesktop.DBus")
      .map(({ iface, method }) => [iface, method])).toEqual([
      [remote, "CreateSession"], [remote, "SelectDevices"], [remote, "Start"],
      [remote, "NotifyPointerButton"], [remote, "NotifyPointerButton"], [session, "Close"]
    ]);
    const select = fake.calls.find(({ method }) => method === "SelectDevices")!;
    const [path, opts] = select.input.value as [string, Record<string, Variant>];
    expect(opts.types).toEqual(new Variant("u", 2));
    expect(opts.persist_mode?.value ?? 0).toBe(0);
    expect(opts).not.toHaveProperty("restore_token");
    expect(fake.notifications().map(({ input }) => [input.signature, input.value])).toEqual([
      ["(oa{sv}iu)", [path, {}, 273, 1]], ["(oa{sv}iu)", [path, {}, 273, 0]]
    ]);
    expect(fake.calls.at(-1)).toMatchObject({ path, iface: session, method: "Close" });
  });

  it.each([{ responseCode: 1 }, { responseCode: 2 }, { granted: 1 }])(
    "does not inject input without the requested device grant (%j)",
    async (options) => {
      const fake = mockPortal(options);

      const result = await fake.backend.execute({ action: "click" }, { authorization });

      expect(result).toMatchObject({ ok: false, state: "denied", errorCode: "permission-required" });
      expect(fake.notifications()).toHaveLength(0);
      expect(fake.calls.at(-1)).toMatchObject({ iface: session, method: "Close" });
    }
  );

  it("rejects a mismatched request handle even when a success signal was received", async () => {
    const fake = mockPortal({ unexpectedHandle: true });

    const result = await fake.backend.execute({ action: "click" }, { authorization });

    expect(result).toMatchObject({ ok: false, errorCode: "backend-failed" });
    expect(fake.notifications()).toHaveLength(0);
    expect(fake.calls.at(-1)).toMatchObject({ iface: session, method: "Close" });
  });

  it("cleans up a consent request that never answers instead of using an untrusted sender's response", async () => {
    const fake = mockPortal({ stallConsent: true });

    const result = await fake.backend.execute({ action: "click" }, { authorization });

    expect(result).toMatchObject({ ok: false, errorCode: "timed-out" });
    expect(fake.notifications()).toHaveLength(0);
    expect(fake.calls.slice(-2).map(({ iface, method }) => [iface, method]))
      .toEqual([[request, "Close"], [session, "Close"]]);
  });

  it("maps absolute coordinates only into the selected monitor's logical rectangle", async () => {
    const fake = mockPortal({ streams: [
      [27, { source_type: new Variant("u", 1), position: new Variant("(ii)", [-1920, 0]),
        size: new Variant("(ii)", [1920, 1080]) }]
    ] });

    const result = await fake.backend.execute({ action: "move-pointer", x: -1820, y: 50 }, { authorization });

    expect(result.state).toBe("complete");
    const [, opts] = fake.calls.find(({ method }) => method === "SelectSources")!.input.value as [string, Record<string, Variant>];
    expect(opts.types).toEqual(new Variant("u", 1));
    expect(fake.notifications()).toMatchObject([{
      method: "NotifyPointerMotionAbsolute",
      input: { signature: "(oa{sv}udd)", value: [expect.any(String), {}, 27, 100, 50] }
    }]);
  });

  it("does not guess a monitor target outside the selected bounds", async () => {
    const fake = mockPortal({ streams: [
      [27, { position: new Variant("(ii)", [-1920, 0]), size: new Variant("(ii)", [1920, 1080]) }]
    ] });

    const result = await fake.backend.execute({ action: "move-pointer", x: 0, y: 50 }, { authorization });

    expect(result).toMatchObject({ ok: false, errorCode: "capability-unavailable" });
    expect(fake.calls.some(({ method }) => method === "Start")).toBe(true);
    expect(fake.notifications()).toHaveLength(0);
  });

  it("translates both scroll axes to signed discrete portal steps", async () => {
    const fake = mockPortal();

    const result = await fake.backend.execute({ action: "scroll", deltaX: -240, deltaY: 120 }, { authorization });

    expect(result.state).toBe("complete");
    expect(fake.notifications().map(({ method, input }) => [method, input.signature,
      (input.value as Array<unknown>).slice(2)])).toEqual([
      ["NotifyPointerAxisDiscrete", "(oa{sv}ui)", [0, -1]],
      ["NotifyPointerAxisDiscrete", "(oa{sv}ui)", [1, -2]]
    ]);
  });

  it("preserves modifier ordering and releases in reverse order", async () => {
    const fake = mockPortal();

    const result = await fake.backend.execute({ action: "key-press", key: "f2", modifiers: ["ctrl", "meta"] },
      { authorization });

    expect(result.state).toBe("complete");
    expect(fake.notifications().map(({ input }) => (input.value as Array<unknown>).slice(2))).toEqual([
      [0xffe3, 1], [0xffeb, 1], [0xffbf, 1], [0xffbf, 0], [0xffeb, 0], [0xffe3, 0]
    ]);
  });

  it.each([false, true])("sends text over inherited stdin without leaking it (legacy GLib: %s)", async (legacyGio) => {
    const fake = mockPortal({ legacyGio });
    const text = "A🧠";

    const result = await fake.backend.execute({ action: "text", text }, { authorization });

    expect(result.state).toBe("complete");
    expect(fake.invocations.flatMap(({ args }) => args).join(" ")).not.toContain(text);
    expect(JSON.stringify(result)).not.toContain(text);
    expect(result.audit.request).toEqual({
      utf8Bytes: 5, utf16Units: 3, sha256: createHash("sha256").update(text).digest("hex")
    });
    expect(fake.notifications().map(({ input }) => (input.value as Array<unknown>).slice(2))).toEqual([
      [0x41, 1], [0x41, 0], [0x101f9e0, 1], [0x101f9e0, 0]
    ]);
  });

  it.each([{ revokeAtFirstEvent: true }, { rejectEvent: true }])(
    "never reports success or continues input after a revocation or failed event (%j)",
    async (options) => {
      const fake = mockPortal(options);

      const result = await fake.backend.execute({ action: "key-press", key: "enter", modifiers: ["ctrl"] },
        { authorization });

      expect(result.ok).toBe(false);
      expect(fake.notifications()).toHaveLength(1);
      expect(fake.calls.at(-1)).toMatchObject({ iface: session, method: "Close" });
    }
  );

  it("does not start or probe a portal without an audited app decision", async () => {
    const fake = mockPortal();

    const result = await fake.backend.execute({ action: "click" });

    expect(result.errorCode).toBe("authorization-required");
    expect(fake.invocations).toHaveLength(0);
  });

  it("does not accept ambient Full Authority as Wayland action approval", async () => {
    const fake = mockPortal();

    const { humanApproved: _, ...ambientAuthority } = authorization;
    const result = await fake.backend.execute({ action: "click" }, { authorization: ambientAuthority });

    expect(result).toMatchObject({ ok: false, state: "denied", errorCode: "authorization-required" });
    expect(fake.invocations).toHaveLength(0);
  });

  it("does not fall back to XWayland when the system portal helper is missing", async () => {
    const calls: DeviceProcessInvocation[] = [];
    const backend = new HostDeviceInputBackend({
      platform: "linux",
      environment: { XDG_SESSION_TYPE: "wayland", DISPLAY: ":0" },
      runner: async (invocation) => {
        calls.push(invocation);
        return { exitCode: null, stdout: "", stderr: "", errorCode: "ENOENT" };
      }
    });

    const result = await backend.execute({ action: "click" }, { authorization });

    expect(result).toMatchObject({ ok: false, state: "unavailable", errorCode: "capability-unavailable" });
    expect(calls.map(({ executable }) => executable)).toEqual(["/usr/bin/gjs"]);
  });

  it("does not accept an exit-zero helper that did not acknowledge input", async () => {
    const backend = new HostDeviceInputBackend({
      platform: "linux",
      environment: { XDG_SESSION_TYPE: "wayland" },
      runner: async () => ({ exitCode: 0, stdout: "", stderr: "" })
    });

    const result = await backend.execute({ action: "click" }, { authorization });

    expect(result).toMatchObject({ ok: false, state: "failed", errorCode: "backend-failed" });
  });

  it("does not treat an acknowledgement racing with cancellation as completion", async () => {
    const controller = new AbortController();
    const backend = new HostDeviceInputBackend({
      platform: "linux",
      environment: { XDG_SESSION_TYPE: "wayland" },
      runner: async () => {
        controller.abort();
        return { exitCode: 0, stdout: '{"status":"complete"}', stderr: "" };
      }
    });

    const result = await backend.execute({ action: "click" }, { authorization, signal: controller.signal });

    expect(result).toMatchObject({ ok: false, state: "cancelled", errorCode: "cancelled" });
  });
});
