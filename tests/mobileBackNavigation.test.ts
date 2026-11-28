/** Native source contracts only. No device, pairing, gateway, or model calls. */
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

const android = "mobile/android/app/src/main/";
const activity = readFileSync(`${android}java/ai/omniagi/companion/MainActivity.kt`, "utf8");
const navigation = readFileSync(`${android}java/ai/omniagi/companion/CompanionNavigation.kt`, "utf8");
const layout = readFileSync(`${android}res/layout/activity_main.xml`, "utf8");
const manifest = readFileSync(`${android}AndroidManifest.xml`, "utf8");
const ios = readFileSync("mobile/ios/OmniCompanion/ContentView.swift", "utf8");

function body(source: string, declaration: string): string {
  const start = source.indexOf(declaration); expect(start).toBeGreaterThanOrEqual(0);
  const open = source.indexOf("{", start); let depth = 1;
  for (let position = open + 1; position < source.length; position++) {
    if (source[position] === "{") depth++;
    else if (source[position] === "}" && --depth === 0) return source.slice(open + 1, position);
  }
  throw new Error("Unclosed native source fixture");
}

describe("native companion Back source boundaries", () => {
  it("puts an accessible clickable Back first in Android's existing header", () => {
    const button = layout.match(/<Button\s+android:id="@\+id\/backButton"[\s\S]*?\/>/)?.[0] ?? "";
    expect(button).toContain('android:contentDescription="Back"');
    expect(button).toContain('android:layout_width="48dp"');
    expect(button).toContain('android:layout_height="48dp"');
    expect(layout.indexOf('android:id="@+id/backButton"')).toBeLessThan(layout.indexOf("<ImageView"));
    expect(activity).toContain("backButton.setOnClickListener { handleCompanionBack() }");
  });

  it("uses the guarded platform callback on API33+ and only the legacy fallback below it", () => {
    const create = body(activity, "override fun onCreate");
    expect(create).toMatch(/if \(Build\.VERSION\.SDK_INT >= 33\)\s*\{\s*nativeBackRegistration = Api33Back\.register\(this\) \{ handleCompanionBack\(\) \}/);
    const platform = body(activity, "private object Api33Back");
    expect(platform).toContain("android.window.OnBackInvokedCallback { onBack() }");
    expect(platform).toContain("OnBackInvokedDispatcher.PRIORITY_DEFAULT");
    expect(platform).not.toContain("PRIORITY_OVERLAY");
    expect(manifest).toContain('android:enableOnBackInvokedCallback="true"');
    expect(body(activity, "override fun onBackPressed")).toContain("if (Build.VERSION.SDK_INT < 33) handleCompanionBack() else super.onBackPressed()");
    expect(activity).not.toContain("KEYCODE_BACK");
  });

  it("keeps keyboard-first local routing separate from all gateway/session/task operations", () => {
    const back = body(activity, "private fun handleCompanionBack");
    expect(back).toContain("isVisible(WindowInsetsCompat.Type.ime())");
    expect(back).toContain("CompanionBackTarget.HIDE_KEYBOARD -> WindowInsetsControllerCompat(window, root).hide");
    expect(back).toContain("CompanionBackTarget.CONNECTION -> showConnectionPanel()");
    expect(back).toContain("CompanionBackTarget.BACKGROUND -> moveTaskToBack(true)");
    for (const content of [back, body(activity, "private fun showConnectionPanel"), body(activity, "private fun showChatPanel")])
      expect(content).not.toMatch(/disconnectActiveChat\(|disconnectLocally\(|clearSession\(|stopCurrentTurn\(|\.cancel\(|\.shutdownNow\(|\.removeAllViews\(|queuedMessages\.clear\(|messageInput\.text\.clear\(/);
    expect(back).not.toContain("finish()");
  });

  it("returns to the existing Android chat without re-pairing, reloading history, or dropping its draft", () => {
    expect(activity).toContain("returnToChatButton.setOnClickListener { showChatPanel() }");
    const connection = body(activity, "private fun showConnectionPanel");
    expect(connection).toContain("chatPanel.visibility = View.GONE");
    expect(connection).toContain('connectionBadge.text = "PAIRED"');
    expect(body(activity, "private fun showChatPanel")).toContain("chatPanel.visibility = View.VISIBLE");
    expect(body(activity, "private fun showChatPanel")).not.toMatch(/loadHistory\(|loadBrains\(|pair\(/);
    expect(layout).toContain('android:id="@+id/returnToChatButton"');
  });

  it("retains native popup/picker ownership and unregisters only its Activity callback on destruction", () => {
    expect(body(activity, "private fun chooseExperience")).toContain("startActivityForResult(intent, if (taskOnly) ATTACHMENT_REQUEST else EXPERIENCE_REQUEST)");
    expect(activity).not.toMatch(/override fun dispatchKeyEvent|override fun onKeyDown/);
    expect(body(activity, "override fun onDestroy")).toContain("Api33Back.unregister(this, it)");
    expect(body(activity, "private fun handleCompanionBack")).not.toContain("onDestroy");
  });

  it("defines a pure keyboard/chat/root decision and native unit fixtures without task APIs", () => {
    expect(navigation).toContain("keyboardVisible -> CompanionBackTarget.HIDE_KEYBOARD");
    expect(navigation.indexOf("keyboardVisible ->")).toBeLessThan(navigation.indexOf("screen == CompanionScreen.CHAT ->"));
    expect(navigation).toContain("screen == CompanionScreen.CHAT -> CompanionBackTarget.CONNECTION");
    expect(navigation).toContain("else -> CompanionBackTarget.BACKGROUND");
    expect(navigation).not.toMatch(/import android|Gateway|\.cancel\(|disconnect\(/);
    const fixture = readFileSync("tests/mobile/android/unit/java/ai/omniagi/companion/CompanionNavigationTest.kt", "utf8");
    expect(fixture).toContain("keyboardDismissalAlwaysPrecedesScreenNavigation");
    expect(fixture).toContain("chatBackReturnsToConnectionRatherThanTerminatingWork");
  });

  it("uses one paired iOS navigation stack with native Back/swipe and a return-to-chat route", () => {
    const paired = body(ios, "private struct PairedNavigationView");
    expect(paired).toContain("@State private var path: [CompanionDestination] = [.chat]");
    expect(paired).toContain("NavigationStack(path: $path)");
    expect(paired).toContain("path.append(.chat)");
    expect(paired).toContain(".navigationDestination(for: CompanionDestination.self)");
    expect(paired).toContain('accessibilityIdentifier("returnToChatButton")');
    expect(body(ios, "private struct ChatView")).not.toContain("NavigationStack");
    expect(ios).not.toMatch(/navigationBarBackButtonHidden|interactivePopGestureRecognizer/);
  });

  it("does not cancel or replace the iOS shared model when chat is popped", () => {
    const paired = body(ios, "private struct PairedNavigationView"), chat = body(ios, "private struct ChatView");
    expect(paired).toContain("@EnvironmentObject private var model: CompanionViewModel");
    expect(paired).not.toMatch(/disconnect|stopTurn|\.cancel\(|CompanionViewModel\(/);
    expect(chat).not.toContain("onDisappear");
    expect(chat).toContain("action: model.disconnect"); // Existing explicit destructive action remains separate.
    expect(chat).toContain(".fileImporter(isPresented: $showImporter");
  });
});
