// Hidden, no-preload design window. Never imports Omni Main or the AI engine.
const { app, BrowserWindow } = require("electron");
const path = require("node:path");
if (!process.env.OMNI_ADDONS_TEST_USER_DATA || !process.env.OMNI_ADDONS_TEST_ROOT) throw new Error("Isolated test paths are required.");
app.setPath("userData", process.env.OMNI_ADDONS_TEST_USER_DATA);
globalThis.__omniAddonsTestRequire = require;
app.whenReady().then(async () => {
  const window = new BrowserWindow({ width: 1280, height: 860, show: false,
    webPreferences: { contextIsolation: true, sandbox: true, nodeIntegration: false } });
  await window.loadFile(path.join(process.env.OMNI_ADDONS_TEST_ROOT, "out/renderer/index.html"), { query: { "omni-preview": "1" } });
});
app.on("window-all-closed", () => app.quit());
