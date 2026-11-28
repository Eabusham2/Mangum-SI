/* Executed by system GJS, not imported as Node code. A single short-lived
 * D-Bus client owns the nonpersistent session and only the approved action.
 * Protocol: one bounded JSON command on stdin, one redacted status on stdout.
 */
const { Gio, GLib } = imports.gi;
const SERVICE = "org.freedesktop.portal.Desktop";
const DESKTOP = "/org/freedesktop/portal/desktop";
const REMOTE = "org.freedesktop.portal.RemoteDesktop";
const SCREEN_CAST = "org.freedesktop.portal.ScreenCast";
const REQUEST = "org.freedesktop.portal.Request";
const SESSION = "org.freedesktop.portal.Session";
const DBUS = "org.freedesktop.DBus";
const MAX_COMMAND_BYTES = 100_000; // Allows worst-case JSON escaping of 16 KiB of text.
const KEYBOARD = 1;
const POINTER = 2;
const MONITOR = 1;
const BUTTON = { left: 272, middle: 274, right: 273 }; // Button values required by the portal protocol.
const MODIFIER = { ctrl: 0xffe3, alt: 0xffe9, shift: 0xffe1, meta: 0xffeb }; // Super_L
const KEY = {
  backspace: 0xff08, tab: 0xff09, enter: 0xff0d, escape: 0xff1b, space: 0x20,
  pageup: 0xff55, pagedown: 0xff56, end: 0xff57, home: 0xff50,
  left: 0xff51, up: 0xff52, right: 0xff53, down: 0xff54, insert: 0xff63, delete: 0xffff
};

const variant = (type, value) => new GLib.Variant(type, value);
const read = (value, type) => value?.get_type_string() === type ? value.deep_unpack() : undefined;
const now = () => GLib.get_monotonic_time() / 1000;
const token = () => "omni_" + GLib.uuid_string_random().replace(/-/g, "_");
const fail = (status) => { throw { status }; };

function remaining(deadline) {
  const ms = Math.ceil(deadline - now());
  if (ms <= 0) fail("timed-out");
  return ms;
}

function readCommand() {
  let InputStream;
  try {
    InputStream = imports.gi.GioUnix.InputStream;
  } catch {
    InputStream = Gio.UnixInputStream; // GLib before GioUnix split out of Gio.
  }
  // Node's stdio may be a Unix socket, which cannot be reopened via /dev/stdin on Linux.
  const stdin = new InputStream({ fd: 0, close_fd: false });
  const bytes = new Uint8Array(MAX_COMMAND_BYTES + 1);
  let total = 0;
  while (total < bytes.length) {
    const chunk = stdin.read_bytes(bytes.length - total, null).get_data();
    if (!chunk?.length) break;
    bytes.set(chunk, total);
    total += chunk.length;
  }
  if (total > MAX_COMMAND_BYTES) fail("backend-failed");
  return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(0, total)));
}

function call(bus, to, path, iface, method, type, args, replyType, deadline) {
  return new Promise((resolve, reject) => {
    bus.call(to, path, iface, method, variant(type, args), new GLib.VariantType(replyType),
      Gio.DBusCallFlags.NONE, Math.min(2_000, remaining(deadline)), null, (connection, result) => {
        try {
          const reply = connection.call_finish(result);
          remaining(deadline);
          resolve(reply.deep_unpack());
        } catch (error) {
          reject(error);
        }
      });
  });
}

async function property(bus, iface, name, deadline) {
  const [boxed] = await call(bus, SERVICE, DESKTOP, DBUS + ".Properties", "Get",
    "(ss)", [iface, name], "(v)", deadline);
  const value = read(boxed, "u");
  if (!Number.isInteger(value)) fail("unavailable");
  return value;
}

function subscribe(bus, owner, path, iface, signal, handle) {
  return bus.signal_subscribe(owner, iface, signal, path, null, Gio.DBusSignalFlags.NONE,
    (_bus, from, object, receivedInterface, member, params) => {
      if (from === owner && object === path && receivedInterface === iface && member === signal) handle(params);
    });
}

async function close(bus, owner, path, iface) {
  try {
    await call(bus, owner, path, iface, "Close", "()", [], "()", now() + 400);
  } catch {
    // Exiting the process disconnects the owning sender even if Close failed.
  }
}

async function request(bus, owner, sender, iface, method, args, options, type, deadline) {
  const handle = token();
  const path = DESKTOP + "/request/" + sender + "/" + handle;
  const ms = remaining(deadline);
  let settle;
  const response = new Promise((resolve) => { settle = resolve; });
  let timeout = GLib.timeout_add(GLib.PRIORITY_DEFAULT, ms, () => {
    timeout = 0;
    settle(undefined);
    return GLib.SOURCE_REMOVE;
  });
  let answered = false;
  const subscription = subscribe(bus, owner, path, REQUEST, "Response", (params) => {
    settle(read(params, "(ua{sv})"));
  });
  try {
    // Subscribe first: a successful Response can arrive before the reply.
    const [returned] = await call(bus, owner, DESKTOP, iface, method, type,
      [...args, { ...options, handle_token: variant("s", handle) }], "(o)", deadline);
    if (returned !== path) fail("backend-failed");
    const reply = await response;
    if (!reply) {
      if (!timeout) fail("timed-out");
      fail("backend-failed");
    }
    answered = true;
    const [code, values] = reply;
    if (code !== 0) {
      if (method === "Start" && (code === 1 || code === 2)) fail("permission-required");
      fail("backend-failed");
    }
    return values;
  } finally {
    bus.signal_unsubscribe(subscription);
    if (timeout) GLib.Source.remove(timeout);
    if (!answered) await close(bus, owner, path, REQUEST);
  }
}

function keySymbol(key) {
  if (/^[a-z0-9]$/.test(key)) return key.charCodeAt(0);
  if (/^f(?:[1-9]|1[0-2])$/.test(key)) return 0xffbd + Number(key.slice(1));
  return KEY[key];
}

function textSymbols(text) {
  const symbols = [];
  for (const character of text) {
    const point = character.codePointAt(0);
    if (point === 0x09) symbols.push(KEY.tab);
    else if (point === 0x0a || point === 0x0d) symbols.push(KEY.enter);
    else if (point < 0x20 || (point >= 0x7f && point <= 0x9f) || (point >= 0xd800 && point <= 0xdfff)) {
      fail("invalid-text");
    } else {
      symbols.push(point <= 0xff ? point : 0x01000000 + point);
    }
  }
  return symbols;
}

function monitorTarget(result, x, y) {
  const streams = read(result.streams, "a(ua{sv})");
  if (!Array.isArray(streams) || streams.length !== 1) fail("target-unavailable");
  const [node, properties] = streams[0];
  const sourceType = read(properties.source_type, "u");
  const position = read(properties.position, "(ii)");
  const size = read(properties.logical_size, "(ii)") ?? read(properties.size, "(ii)");
  if (!node || (sourceType !== undefined && sourceType !== MONITOR) ||
    !position || !size || size[0] <= 0 || size[1] <= 0) fail("target-unavailable");
  const relativeX = x - position[0];
  const relativeY = y - position[1];
  if (relativeX < 0 || relativeY < 0 || relativeX >= size[0] || relativeY >= size[1]) {
    fail("target-unavailable");
  }
  return [node, relativeX, relativeY];
}

async function dispatch(command, text, started, notify) {
  if (command.action === "move-pointer") {
    await notify("NotifyPointerMotionAbsolute", "(oa{sv}udd)", monitorTarget(started, command.x, command.y));
    return;
  }
  if (command.action === "click") {
    const button = BUTTON[command.button];
    await notify("NotifyPointerButton", "(oa{sv}iu)", [button, 1]);
    await notify("NotifyPointerButton", "(oa{sv}iu)", [button, 0]);
    return;
  }
  if (command.action === "scroll") {
    // Keep the X11 route's magnitude and directions: positive Y is up,
    // positive X is right. The portal's discrete vertical axis uses down.
    const steps = (delta) => Math.sign(delta) * Math.min(100, Math.ceil(Math.abs(delta) / 120));
    if (command.deltaY) await notify("NotifyPointerAxisDiscrete", "(oa{sv}ui)", [0, -steps(command.deltaY)]);
    if (command.deltaX) await notify("NotifyPointerAxisDiscrete", "(oa{sv}ui)", [1, steps(command.deltaX)]);
    return;
  }
  const key = (symbol, state) => notify("NotifyKeyboardKeysym", "(oa{sv}iu)", [symbol, state]);
  if (command.action === "key-press") {
    const modifiers = command.modifiers.map((modifier) => MODIFIER[modifier]);
    const symbol = keySymbol(command.key);
    for (const modifier of modifiers) await key(modifier, 1);
    await key(symbol, 1);
    await key(symbol, 0);
    for (const modifier of modifiers.reverse()) await key(modifier, 0);
  } else {
    for (const symbol of text) {
      await key(symbol, 1);
      await key(symbol, 0);
    }
  }
}

async function main() {
  const command = readCommand();
  const prepareDeadline = now() + command.prepareMs;
  const move = command.action === "move-pointer";
  const probe = command.action === "probe";
  const keyboard = command.action === "key-press" || command.action === "text";
  const required = keyboard ? KEYBOARD : POINTER;
  let bus;
  let devices;
  let monitors = false;
  try {
    bus = Gio.bus_get_sync(Gio.BusType.SESSION, null);
    devices = await property(bus, REMOTE, "AvailableDeviceTypes", prepareDeadline);
  } catch {
    fail("unavailable");
  }
  if ((move || probe) && (devices & POINTER)) {
    try {
      monitors = Boolean((await property(bus, SCREEN_CAST, "AvailableSourceTypes", prepareDeadline)) & MONITOR);
    } catch {
      // Some compositor backends provide input without a Screencast portal.
    }
  }
  if (probe) return { status: "ready", devices, monitors };
  if (!(devices & required) || (move && !monitors)) fail("unavailable");
  const text = command.action === "text" ? textSymbols(command.text) : undefined;
  const [owner] = await call(bus, DBUS, "/org/freedesktop/DBus", DBUS, "GetNameOwner",
    "(s)", [SERVICE], "(s)", prepareDeadline);
  const unique = bus.get_unique_name();
  if (!owner?.startsWith(":") || !unique?.startsWith(":")) fail("unavailable");
  const sender = unique.slice(1).replace(/\./g, "_");
  const sessionToken = token();
  const path = DESKTOP + "/session/" + sender + "/" + sessionToken;
  let closed = false;
  const subscription = subscribe(bus, owner, path, SESSION, "Closed", () => { closed = true; });
  const checkOpen = () => { if (closed) fail("session-closed"); };
  const ask = async (iface, method, args, options, type) => {
    checkOpen();
    const values = await request(bus, owner, sender, iface, method, args, options, type, prepareDeadline);
    checkOpen();
    return values;
  };
  try {
    const creation = await ask(REMOTE, "CreateSession", [], { session_handle_token: variant("s", sessionToken) }, "(a{sv})");
    // Older versions encode the object path as a string for this result.
    const created = read(creation.session_handle, "s") ?? read(creation.session_handle, "o");
    if (created !== path) fail("backend-failed");
    // Do not request persistence. The Portal defaults to a one-shot grant.
    await ask(REMOTE, "SelectDevices", [path], { types: variant("u", required) }, "(oa{sv})");
    if (move) {
      await ask(SCREEN_CAST, "SelectSources", [path],
        { types: variant("u", MONITOR), multiple: variant("b", false) }, "(oa{sv})");
    }
    const started = await ask(REMOTE, "Start", [path, ""], {}, "(osa{sv})");
    const granted = read(started.devices, "u");
    if (!Number.isInteger(granted) || !(granted & required)) fail("permission-required");
    const inputDeadline = now() + command.timeoutMs;
    const notify = async (method, type, args) => {
      checkOpen();
      await call(bus, owner, DESKTOP, REMOTE, method, type, [path, {}, ...args], "()", inputDeadline);
      checkOpen();
    };
    await dispatch(command, text, started, notify);
    return { status: "complete" };
  } finally {
    bus.signal_unsubscribe(subscription);
    await close(bus, owner, path, SESSION);
  }
}

const loop = GLib.MainLoop.new(null, false);
main().then(
  (result) => print(JSON.stringify(result)),
  (error) => print(JSON.stringify({ status: error?.status ?? "backend-failed" }))
).finally(() => loop.quit());
loop.run();
