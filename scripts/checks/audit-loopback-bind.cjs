// Optional audit-driver workaround for macOS default-source socket
// allocation failure. No app/runtime code, external destination, OS setting,
// credential, protocol response or evaluation result is modified.
const net = require("node:net");
const original = net.connect;
function loopbackConnect(...args) {
  const options = args[0];
  if (options && typeof options === "object" && !Array.isArray(options) &&
      !options.path && !options.localAddress &&
      (options.host === "127.0.0.1" || options.hostname === "127.0.0.1")) {
    args[0] = { ...options, localAddress: "127.0.0.1" };
  }
  return original.apply(this, args);
}
net.connect = net.createConnection = loopbackConnect;
