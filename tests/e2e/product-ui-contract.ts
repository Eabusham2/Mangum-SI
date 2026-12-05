import { readFileSync } from "node:fs";
import type { Page } from "@playwright/test";
import { portableProductFromPackage } from "../../src/main/portableRuntimeNative.mjs";

/** Exact supported UI editions; engine, MCP and .omni protocol names are shared. */
export function productUiContract(productName: string) {
  if (productName !== "Mangum SI" && productName !== "Omni AGI Studio") throw new Error("Unsupported desktop UI contract.");
  const mangum = productName === "Mangum SI";
  return {
    mangum,
    libraryHeading: mangum ? "Your SIs" : "Brain Library",
    openLibrary: mangum ? "Open your SIs" : "Open brain library",
    addAi: mangum ? "Add SI" : "Build a new brain",
    setupHeading: mangum ? "Meet your SI." : "Build a brain",
    setupBack: mangum ? "Back" : "Open brain library",
    onboardingHeading: mangum ? "Make yourself at home." : undefined,
    dismissOnboarding: mangum ? "Keep exploring" : "Skip tutorial",
    chatRoute: mangum ? "Chat" : "Conversation",
    learningRoute: mangum ? "Teach" : "Training & Evolution",
    mapRoute: mangum ? "Explore" : "Brain map",
    routes: mangum ? ["Chat", "Teach", "Explore", "Permissions", "Settings"]
      : ["Conversation", "Training & Evolution", "Brain map", "Tools & permissions", "Settings"],
    previewLabel: mangum ? "Preview · no engine" : "Design preview",
    dataEnvironmentVariable: mangum ? "MANGUM_SI_DATA_DIR" : "OMNI_AGI_DATA_DIR",
    defaultArrangement: mangum ? "focus" : "split"
  };
}

const packaged = JSON.parse(readFileSync(new URL("../../package.json", import.meta.url), "utf8"));
export const productUi = productUiContract(portableProductFromPackage(packaged).productName);

/** The empty-state CTA shares this label; open setup from the visible library header. */
export async function openBuildFromLibrary(page: Page): Promise<void> {
  await page.locator(".library-page:visible .library-hero").getByRole("button", { name: productUi.addAi, exact: true }).click();
}

/** The card center can belong to its separate, non-opening Details disclosure. */
export async function openLibraryInstance(page: Page, name: string): Promise<void> {
  await page.locator("article.brain-card").getByRole("heading", { name, exact: true }).click();
}

export async function revealWorkspaceControls(page: Page): Promise<void> {
  if (!productUi.mangum) return;
  const navigation = page.getByRole("navigation", { name: "Workspace", exact: true });
  const more = navigation.locator("details").filter({ has: page.getByLabel("More SI controls", { exact: true }) });
  if (!await more.evaluate(element => element.hasAttribute("open"))) {
    await more.getByLabel("More SI controls", { exact: true }).click();
  }
}

export async function openAppearanceSettings(page: Page): Promise<void> {
  if (productUi.mangum) {
    const menu = page.locator("details").filter({ has: page.getByLabel("More options", { exact: true }) });
    if (!await menu.evaluate(element => element.hasAttribute("open"))) {
      await menu.getByLabel("More options", { exact: true }).click();
    }
  }
  await page.getByRole("button", { name: "Appearance settings", exact: true }).click();
}

export async function revealChatOptions(page: Page): Promise<void> {
  if (!productUi.mangum) return;
  const more = page.locator(".chat-call-toolbar details").filter({ has: page.locator("summary", { hasText: /^More$/u }) });
  if (!await more.evaluate(element => element.hasAttribute("open"))) {
    await more.locator("summary").click();
  }
}
