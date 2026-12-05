import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import { BrainImportControl } from "../src/renderer/src/BrainImportControl";
import type { OmniApi } from "../src/shared/types";

// Only inert markup is rendered; no browser, file dialog or saved identity.
const storageApi: Pick<OmniApi["brain"], "cancelStorageOperation" | "resumeStorageOperation"> = {
  cancelStorageOperation: async () => { throw new Error("Not used by static rendering"); },
  resumeStorageOperation: async () => { throw new Error("Not used by static rendering"); }
};
it("offers ordinary new-identity import and labelled optional replacement targets without enabling the open AI", () => {
  const html = renderToStaticMarkup(<BrainImportControl api={{ ...storageApi, lifecycle: async () => { throw new Error("Not used by static rendering"); } }}
    onImport={async () => null} replacementTargets={[{ id: "closed-ai", name: "Closed AI" }, { id: "open-ai", name: "Open AI" }]}
    activeBrainId="open-ai" onReplaceImported={() => {}} />);
  expect(html).toContain("Import destination");
  expect(html).toContain("<select");
  expect(html).toContain("New AI (keep existing AIs)");
  expect(html).toContain('value="closed-ai"');
  expect(html).toMatch(/<option[^>]*value="open-ai"[^>]*disabled/);
  expect(html).toContain("Choose .omni file");
});

it("does not advertise replacement without the native lifecycle and confirmation integration", () => {
  const html = renderToStaticMarkup(<BrainImportControl api={storageApi} onImport={async () => {}}
    replacementTargets={[{ id: "closed-ai", name: "Closed AI" }]} />);
  expect(html).not.toContain("<select");
  expect(html).toContain("Choose .omni file");
});
