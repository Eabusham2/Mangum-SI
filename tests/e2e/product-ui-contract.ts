import { readFileSync } from "node:fs";
import type { Page } from "@playwright/test";
import { portableProductFromPackage } from "../../src/main/portableRuntimeNative.mjs";

/** Exact supported UI editions; engine, MCP and .omni protocol names are shared. */
export function productUiContract(productName: string) {
  if (productName !== "Magnum AI" && productName !== "Omni AGI Studio") throw new Error("Unsupported desktop UI contract.");
  const magnum = productName === "Magnum AI";
  return {
    magnum,
    libraryHeading: magnum ? "Your AIs" : "Brain Library",
    openLibrary: magnum ? "Open your AIs" : "Open brain library",
    addAi: magnum ? "Add AI" : "Build a new brain",
    setupHeading: magnum ? "Meet your AI." : "Build a brain",
    setupBack: magnum ? "Back" : "Open brain library",
    onboardingHeading: magnum ? "Make yourself at home." : undefined,
    dismissOnboarding: magnum ? "Keep exploring" : "Skip tutorial",
    chatRoute: magnum ? "Chat" : "Conversation",
    learningRoute: magnum ? "Teach" : "Training & Evolution",
    mapRoute: magnum ? "Explore" : "Brain map",
    routes: magnum ? ["Chat", "Teach", "Explore", "Permissions", "Settings"]
      : ["Conversation", "Training & Evolution", "Brain map", "Tools & permissions", "Settings"],
    previewLabel: magnum ? "Preview · no engine" : "Design preview",
    dataEnvironmentVariable: magnum ? "MAGNUM_AI_DATA_DIR" : "OMNI_AGI_DATA_DIR",
    defaultArrangement: magnum ? "focus" : "split"
  };
}

const packaged = JSON.parse(readFileSync(new URL("../../package.json", import.meta.url), "utf8"));
export const productUi = productUiContract(portableProductFromPackage(packaged).productName);

export async function revealWorkspaceControls(page: Page): Promise<void> {
  if (!productUi.magnum) return;
  const navigation = page.getByRole("navigation", { name: "Workspace", exact: true });
  const more = navigation.locator("details").filter({ has: page.getByLabel("More AI controls", { exact: true }) });
  if (!await more.evaluate(element => element.hasAttribute("open"))) {
    await more.getByLabel("More AI controls", { exact: true }).click();
  }
}

export async function openAppearanceSettings(page: Page): Promise<void> {
  if (productUi.magnum) {
    const menu = page.locator("details").filter({ has: page.getByLabel("More options", { exact: true }) });
    if (!await menu.evaluate(element => element.hasAttribute("open"))) {
      await menu.getByLabel("More options", { exact: true }).click();
    }
  }
  await page.getByRole("button", { name: "Appearance settings", exact: true }).click();
}

export async function revealChatOptions(page: Page): Promise<void> {
  if (!productUi.magnum) return;
  const more = page.locator(".chat-call-toolbar details").filter({ has: page.locator("summary", { hasText: /^More$/u }) });
  if (!await more.evaluate(element => element.hasAttribute("open"))) {
    await more.locator("summary").click();
  }
}
