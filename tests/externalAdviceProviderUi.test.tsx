import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { ExternalAdvicePanel, adviceAgentSettingsSaved } from "../src/renderer/src/ExternalAdvicePanel";
import { CliModelConnectionControls } from "../src/renderer/src/CliModelConnectionControls";
import type { ExternalAdviceChannelConfiguration, ExternalAdviceSettings } from "../src/shared/externalAdvice";

describe("existing model connection panel", () => {
  it("offers real provider presets using the retained styles without starting any connection", () => {
    const html = renderToStaticMarkup(<ExternalAdvicePanel hidden={false} onClose={() => {}} />);
    for (const label of ["OpenRouter", "OpenUncensored", "OpenCode", "Z.ai (GLM)", "MLX LM", "LM Studio", "oMLX", "TensorFold", "PrismML", "BitNet", "Custom HTTPS", "Claude CLI", "Codex CLI"]) expect(html).toContain(label);
    expect(html).toContain('class="external-advice-panel"');
    expect(html).not.toContain("Signed in");
  });
  it("shows CLI-owned sign-in and executable controls instead of an API-key form", () => {
    const html = renderToStaticMarkup(<ExternalAdvicePanel hidden={false} initialProvider="codex-cli" onClose={() => {}} />);
    expect(html).toContain("Sign in with ChatGPT / Codex"); expect(html).toContain("CLI executable");
    expect(html).not.toContain("Your provider key"); expect(html).toContain("No API key or account token is copied");
  });
  it("does not run status or login merely by rendering the auth controls", () => {
    const api = { status: vi.fn(), login: vi.fn(), cancel: vi.fn(), onProgress: vi.fn(() => vi.fn()) };
    renderToStaticMarkup(<CliModelConnectionControls provider="claude-cli" api={api} />);
    expect(api.status).not.toHaveBeenCalled(); expect(api.login).not.toHaveBeenCalled();
  });
  it("keeps OpenCode in the same helper settings without borrowing another CLI's sign-in", () => {
    const html = renderToStaticMarkup(<ExternalAdvicePanel hidden={false} initialProvider="opencode-cli" onClose={() => {}} />);
    expect(html).toContain('placeholder="opencode"');
    expect(html).toContain("CLI executable"); expect(html).toContain("Host response budget hint");
    expect(html).not.toContain("Your provider key");
    expect(html).not.toContain("Sign in with Claude"); expect(html).not.toContain("Sign in with ChatGPT / Codex");
  });
  it("keeps task execution and activation inside the brain, not the app-wide connection form", () => {
    const global = renderToStaticMarkup(<ExternalAdvicePanel hidden={false} onClose={() => {}} />);
    expect(global).toContain("Shared across the app"); expect(global).toContain("Provider");
    for (const text of ["Run as agent", "Ask the separate assistant", "Assistant history", "Enable assistant for this brain"]) expect(global).not.toContain(text);
    const brain = renderToStaticMarkup(<ExternalAdvicePanel brainId="one" hidden={false} onClose={() => {}} />);
    expect(brain).toContain("Enable assistant for this brain"); expect(brain).toContain("Run as agent");
    expect(brain).toContain("Model connections");
    for (const text of ["CLI executable", "API key", "Make this connection available", "Your provider key", "<select"]) expect(brain).not.toContain(text);
  });
  it("requires exactly saved enabled settings and device authority before wrapping a helper into an agent", () => {
    const config: ExternalAdviceChannelConfiguration = { enabled: true, provider: "lm-studio", model: "Qwen", maxOutputTokens: 64,
      endpoint: "http://127.0.0.1:1234/v1", context: { includeTask: true, includeActivity: true, maxCharacters: 1000 } };
    const settings = { assistant: config, reviewer: config, deviceAuthority: { assistant: true, reviewer: false } } as unknown as ExternalAdviceSettings;
    expect(adviceAgentSettingsSaved(settings, "assistant", config)).toBe(true);
    expect(adviceAgentSettingsSaved(settings, "reviewer", config)).toBe(false);
    expect(adviceAgentSettingsSaved(settings, "assistant", { ...config, endpoint: "http://127.0.0.1:9999/v1" })).toBe(false);
    expect(adviceAgentSettingsSaved(settings, "assistant", { ...config, enabled: false })).toBe(false);
  });
});
