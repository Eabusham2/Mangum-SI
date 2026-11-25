import { describe, expect, it, vi } from "vitest";
import { authorizeCalendarAccount } from "../src/main/calendarAuthLoopback";

function input(provider: "google" | "outlook" = "google", signal = new AbortController().signal) {
  const url = new URL(provider === "google" ? "https://accounts.google.com/o/oauth2/v2/auth" : "https://login.microsoftonline.com/common/oauth2/v2.0/authorize");
  const redirectUri = "http://127.0.0.1:0/oauth/calendar/callback";
  for (const [key, value] of Object.entries({ redirect_uri: redirectUri, state: "test-state-that-is-long-enough", response_type: "code", code_challenge: "a".repeat(43), code_challenge_method: "S256" })) url.searchParams.set(key, value);
  return { provider, authorizationUrl: url.href, redirectUri, signal };
}

describe("native calendar OAuth loopback; no real provider/browser/account", () => {
  it.each(["google", "outlook"] as const)("uses a bound private callback for %s and forwards the actual redirect for token exchange", async provider => {
    let callback = "";
    const result = await authorizeCalendarAccount(input(provider), { openExternal: async value => {
      const url = new URL(value); callback = url.searchParams.get("redirect_uri")!;
      expect(new URL(callback).hostname).toBe("127.0.0.1"); expect(new URL(callback).port).not.toBe("0");
      const response = await fetch(`${callback}?code=synthetic-code&state=${url.searchParams.get("state")}`);
      expect(response.status).toBe(200); expect(await response.text()).not.toContain("synthetic-code");
    } });
    expect(result.redirectUri).toBe(callback); expect(new URL(result.callbackUrl).searchParams.get("code")).toBe("synthetic-code");
    await expect(fetch(callback)).rejects.toThrow();
  });
  it("ignores forged state without consuming the legitimate pending sign-in", async () => {
    const result = await authorizeCalendarAccount(input(), { openExternal: async value => {
      const url = new URL(value), callback = url.searchParams.get("redirect_uri")!;
      const forged = await fetch(`${callback}?code=fake&state=wrong`); expect(forged.status).toBe(400);
      const duplicate = await fetch(`${callback}?code=fake&state=${url.searchParams.get("state")}&state=wrong`); expect(duplicate.status).toBe(400);
      await fetch(`${callback}?code=correct&state=${url.searchParams.get("state")}`);
    } });
    expect(new URL(result.callbackUrl).searchParams.get("code")).toBe("correct");
  });
  it("cancels a pending sign-in and closes its callback listener", async () => {
    const controller = new AbortController(); let callback = "";
    await expect(authorizeCalendarAccount(input("google", controller.signal), { openExternal: async value => {
      callback = new URL(value).searchParams.get("redirect_uri")!; controller.abort();
    } })).rejects.toThrow("cancelled");
    await expect(fetch(callback)).rejects.toThrow();
  });
  it("reports a provider denial without reflecting it into the browser page", async () => {
    const result = await authorizeCalendarAccount(input(), { openExternal: async value => {
      const url = new URL(value); await fetch(`${url.searchParams.get("redirect_uri")}?error=access_denied&state=${url.searchParams.get("state")}`);
    } });
    expect(new URL(result.callbackUrl).searchParams.get("error")).toBe("access_denied");
  });
  it("rejects untrusted endpoint, non-PKCE requests, pre-abort, timeout and failed browser open", async () => {
    const openExternal = vi.fn(async () => undefined), original = input();
    await expect(authorizeCalendarAccount({ ...original, authorizationUrl: original.authorizationUrl.replace("accounts.google.com", "attacker.invalid") }, { openExternal })).rejects.toThrow();
    await expect(authorizeCalendarAccount({ ...original, authorizationUrl: original.authorizationUrl.replace("S256", "plain") }, { openExternal })).rejects.toThrow();
    const controller = new AbortController(); controller.abort();
    await expect(authorizeCalendarAccount(input("google", controller.signal), { openExternal })).rejects.toThrow();
    expect(openExternal).not.toHaveBeenCalled();
    await expect(authorizeCalendarAccount(original, { openExternal: async () => undefined, timeoutMs: 10 })).rejects.toThrow("timed out");
    await expect(authorizeCalendarAccount(original, { openExternal: async () => { throw new Error("synthetic"); } })).rejects.toThrow("could not open");
  });
});
