import { readFileSync } from "node:fs";
import ts from "typescript";
import { expect, it } from "vitest";
import { nativeSystemToolExamples } from "../src/renderer/src/systemToolPresentation";
import type { ToolPermissionRecord } from "../src/shared/types";

it("maps first-build access for About you and Device input, and backfills older brains without granting access", () => {
  const source = readFileSync("src/renderer/src/App.tsx", "utf8");
  const file = ts.createSourceFile("App.tsx", source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const wanted = new Set(["buildToolProtocolIds", "standardBuildAccess", "buildAccessLevels", "nativeToolExamples", "protocolMeta", "mergeToolPermissionDefaults"]);
  const declarations = file.statements.filter(statement => {
    if (ts.isFunctionDeclaration(statement)) return statement.name && wanted.has(statement.name.text);
    return ts.isVariableStatement(statement) && statement.declarationList.declarations.some(item =>
      ts.isIdentifier(item.name) && wanted.has(item.name.text));
  }).map(statement => statement.getText(file)).join("\n");
  const code = ts.transpileModule(declarations, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None } }).outputText;
  const { buildAccessLevels, buildToolProtocolIds, mergeToolPermissionDefaults } = new Function(
    "nativeSystemToolExamples",
    `${code}; return {buildAccessLevels, buildToolProtocolIds, mergeToolPermissionDefaults};`
  )(nativeSystemToolExamples) as {
    buildAccessLevels(enabled: boolean, full?: boolean): Record<string, string>;
    buildToolProtocolIds: Record<string, string[]>;
    mergeToolPermissionDefaults(records: ToolPermissionRecord[], fallbackUpdatedAt: string): ToolPermissionRecord[];
  };
  const permissions = (enabled: boolean, full = false) => Object.fromEntries(Object.entries(buildAccessLevels(enabled, full))
    .flatMap(([group, grant]) => buildToolProtocolIds[group]!.map(id => [id, grant])));
  expect(permissions(true)).toMatchObject({ "user.info": "ask", "device.input": "ask" });
  expect(permissions(false)).toMatchObject({ "user.info": "off", "device.input": "off" });
  expect(permissions(true, true)).toMatchObject({ "user.info": "full", "device.input": "full" });

  const updatedAt = "2026-11-25T00:00:00.000Z";
  const device = { toolId: "device.input", label: "Device input", level: "off", updatedAt } as const;
  expect(mergeToolPermissionDefaults([], updatedAt)).toContainEqual(device);
  const saved = { ...device, level: "ask" } as const;
  expect(mergeToolPermissionDefaults([saved], "2026-11-26T00:00:00.000Z")).toContainEqual(saved);
});
