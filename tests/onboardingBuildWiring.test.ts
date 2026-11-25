import { readFileSync } from "node:fs";
import ts from "typescript";
import { expect, it } from "vitest";

it("the real first-build access choices include About you in Ask, Off and Full mappings", () => {
  const source = readFileSync("src/renderer/src/App.tsx", "utf8");
  const file = ts.createSourceFile("App.tsx", source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const wanted = new Set(["buildToolProtocolIds", "standardBuildAccess", "buildAccessLevels"]);
  const declarations = file.statements.filter(statement => {
    if (ts.isFunctionDeclaration(statement)) return statement.name && wanted.has(statement.name.text);
    return ts.isVariableStatement(statement) && statement.declarationList.declarations.some(item =>
      ts.isIdentifier(item.name) && wanted.has(item.name.text));
  }).map(statement => statement.getText(file)).join("\n");
  expect(declarations).toContain('profile: ["user.info"]');
  const code = ts.transpileModule(declarations, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None } }).outputText;
  const { buildAccessLevels, buildToolProtocolIds } = new Function(`${code}; return {buildAccessLevels, buildToolProtocolIds};`)() as {
    buildAccessLevels(enabled: boolean, full?: boolean): Record<string, string>;
    buildToolProtocolIds: Record<string, string[]>;
  };
  const permissions = (enabled: boolean, full = false) => Object.fromEntries(Object.entries(buildAccessLevels(enabled, full))
    .flatMap(([group, grant]) => buildToolProtocolIds[group]!.map(id => [id, grant])));
  expect(permissions(true)["user.info"]).toBe("ask");
  expect(permissions(false)["user.info"]).toBe("off");
  expect(permissions(true, true)["user.info"]).toBe("full");
});
