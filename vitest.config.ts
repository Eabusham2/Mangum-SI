import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    // The gateway serves this raw stylesheet as an HTTP asset in Chromium tests.
    css: { include: [/browserCompanion\/style\.css(?:\?|$)/] },
    exclude: ["tests/e2e/**", "node_modules/**", "out/**", "release/**", ".runtime/**"]
  }
});
