/** Source/package contracts only: no Electron launch, worker or neural runtime. */
import { readFileSync } from "node:fs";
import { expect, it } from "vitest";
import { portableProductFromPackage } from "../src/main/portableRuntimeNative.mjs";
import { productUi, productUiContract } from "./e2e/product-ui-contract";

const read = (path: string): string => readFileSync(new URL(`../${path}`, import.meta.url), "utf8");
const document = JSON.parse(read("package.json"));

it("keeps Mangum desktop package names exact while retaining portable engine formats", () => {
  const product = portableProductFromPackage(document);
  expect(product).toMatchObject({ productName: "Mangum SI", packageName: "mangum-si", appId: "si.mangum.studio",
    macApp: "Mangum SI.app", windowsExe: "Mangum SI.exe", linuxExe: "mangum-si" });
  expect(document.build.linux.executableName).toBe(product.linuxExe);
  expect(document.build.nsis.shortcutName).toBe(product.productName);
  expect(document.build.fileAssociations).toContainEqual(expect.objectContaining({ ext: "omni" }));
  expect(document.build.extraResources).toContainEqual({ from: "engine-dist/omni-engine", to: "engine-runtime" });
});

it("selects exact UI labels for each recognized edition without permitting a generic fallback", () => {
  expect(productUi).toMatchObject({ mangum: true, libraryHeading: "Your SIs", setupHeading: "Meet your SI.",
    previewLabel: "Preview · no engine", dataEnvironmentVariable: "MANGUM_SI_DATA_DIR", defaultArrangement: "focus",
    routes: ["Chat", "Teach", "Explore", "Permissions", "Settings"] });
  expect(productUiContract("Omni AGI Studio")).toMatchObject({ mangum: false,
    setupHeading: "Build a brain", dataEnvironmentVariable: "OMNI_AGI_DATA_DIR", defaultArrangement: "split" });
  expect(() => productUiContract("renamed-payload")).toThrow("Unsupported desktop UI contract");
});

it("isolates the actual packaged app with its product override and verifies Electron accepted it", () => {
  const smoke = read("tests/e2e/packaged-shell.spec.ts");
  expect(smoke).toContain("[productUi.dataEnvironmentVariable]: dataDirectory");
  expect(smoke).toContain('app.getPath("userData")');
  expect(smoke).toContain(".toBe(resolve(dataDirectory))");
  expect(smoke).not.toContain("OMNI_AGI_DATA_DIR: dataDirectory");
  expect(read("tests/e2e/electron.spec.ts")).toContain("[productUi.dataEnvironmentVariable]: dataDirectory");
});

it("names a published release from the checked-out product without altering tag custody", () => {
  const workflow = read(".github/workflows/release.yml"), publish = workflow.split("\n  publish:\n")[1]!;
  expect(publish).toContain('RELEASE_PRODUCT="$(node -p "require(\'./package.json\').build.productName")"');
  expect(publish).toContain('--title "$RELEASE_PRODUCT $RELEASE_TAG"');
  expect(publish).toContain('--verify-tag');
  expect(publish).toContain('test "$(git rev-parse --verify "$RELEASE_TAG^{commit}")" = "$RELEASE_COMMIT"');
});

it("requires focused Mangum and updater contracts in the bounded CI selection", () => {
  const command = document.scripts["test:node:ci"] as string;
  for (const path of ["tests/mangumSetup.test.ts", "tests/mangumConsumerUi.test.tsx", "tests/mangumGuidance.test.tsx",
    "tests/mangumReleaseContracts.test.ts", "tests/productDataPaths.test.ts", "tests/desktopUpdates.test.ts", "tests/desktopUpdatePosix.test.ts",
    "tests/desktopUpdateWindowsPortable.test.ts"]) {
    expect(command.split(/\s+/u).filter(value => value === path), path).toHaveLength(1);
  }
  expect(command).toContain("--maxWorkers=");
});
