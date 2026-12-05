import { readFileSync } from "node:fs";
import React, { type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ts from "typescript";
import { expect, it } from "vitest";
import { nativeSystemToolExamples } from "../src/renderer/src/systemToolPresentation";
import { conciseUiMessage } from "../src/renderer/src/uiPresentation";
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

it("shows a failed Create without losing retryability and distinguishes configured reserve from projected free space", async () => {
  const file = ts.createSourceFile("App.tsx", readFileSync("src/renderer/src/App.tsx", "utf8"), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const wizard = file.statements.find(node => ts.isFunctionDeclaration(node) && node.name?.text === "SimpleBuildWizard")!;
  function find<T extends ts.Node>(root: ts.Node, predicate: (node: ts.Node) => node is T): T {
    let found: T | undefined;
    const visit = (node: ts.Node): void => { if (predicate(node)) found ??= node; else ts.forEachChild(node, visit); };
    visit(root);
    if (!found) throw new Error("The current wizard behavior was not found");
    return found;
  }
  function evaluate(expression: ts.Node, bindings: Record<string, unknown>): unknown {
    const code = ts.transpileModule(`return (${expression.getText(file)});`, { compilerOptions: {
      target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None, jsx: ts.JsxEmit.React
    } }).outputText;
    return new Function(...Object.keys(bindings), code)(...Object.values(bindings));
  }
  const submit = find(wizard, (node): node is ts.VariableDeclaration => ts.isVariableDeclaration(node) && node.name.getText(file) === "submit");
  let failure = true, error = "Previous failure";
  const errors: string[] = [], busy: boolean[] = [];
  const plan = { allowed: true, selectedItems: 32, context: { selectedTokens: 2048 },
    resources: { mandatoryFreeDiskBytes: 0, checkpointHeadroomBytes: 12 },
    diskSpace: { projectedRemainingBytes: 4096 }, offload: { required: false, benchmark: {} } };
  const run = evaluate(submit.initializer!, { config: {}, name: "Jem", extras: { architectureChoice: "ultra", initialResources: [] },
    sourceOperationsBusy: false, initialTextStage: { current: false }, building: false, memoryPlanBlocksProgress: false,
    effectiveDeviceResources: undefined, workingMemoryMode: "auto", systemRamMode: "auto", systemRamSharePercent: 65,
    memoryPlan: plan, conciseUiMessage, setBuilding: (value: boolean) => busy.push(value),
    setCreateError: (value: string) => { error = value; errors.push(value); },
    onCreate: async () => { if (failure) throw new Error("Error invoking remote method 'omni:brain:create': Error: Storage allocation changed"); }
  }) as () => Promise<void>;
  await expect(run()).resolves.toBeUndefined();
  expect(errors).toEqual(["", "Storage allocation changed"]);
  expect(busy).toEqual([true, false]);
  const alert = find(wizard, (node): node is ts.ConditionalExpression => ts.isConditionalExpression(node) && node.condition.getText(file) === "createError");
  const html = renderToStaticMarkup(evaluate(alert, { React, createError: error }) as ReactNode);
  expect(html).toContain('role="alert"'); expect(html).toContain("Storage allocation changed");
  failure = false;
  await expect(run()).resolves.toBeUndefined();
  expect(error).toBe(""); expect(busy).toEqual([true, false, true, false]);
  const status = find(wizard, (node): node is ts.JsxElement => ts.isJsxElement(node)
    && node.openingElement.tagName.getText(file) === "small" && node.getText(file).includes("mandatoryFreeDiskBytes"));
  const copy = status.children.find(ts.isJsxExpression)!.expression!;
  expect(evaluate(copy, { memoryPlan: plan, extras: { architectureChoice: "ultra" }, formatBytes: (bytes: number) => `${bytes} B` }))
    .toBe("Configured primary-drive reserve: 0 B · checkpoint headroom: 12 B · projected free after plan: 4096 B");
});
