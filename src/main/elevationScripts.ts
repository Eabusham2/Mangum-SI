import type { ElevationAdapter } from "../shared/elevation";
import type { ElevationProcessRequest } from "./elevationProcess";
import { ELEVATION_OUTPUT_LIMIT } from "./elevationProcess";

export const ELEVATION_MAC_SUCCESS = "OMNI_ADMIN_SUCCESS\n";
export const ELEVATION_MAC_ERROR = "OMNI_ADMIN_ERROR:";
export const ELEVATION_WINDOWS_MARKER = "OMNI_UAC_RESULT:";
const sh = (value: string): string => `'${value.replaceAll("'", "'\\''")}'`;
const ps = (value: string): string => `'${value.replaceAll("'", "''")}'`;
const apple = (value: string): string => `"${value.replaceAll("\\", "\\\\").replaceAll('"', '\\"').replaceAll("\r", "\\r").replaceAll("\n", "\\n")}"`;
export const encodePowerShell = (script: string): string => Buffer.from(script, "utf16le").toString("base64");

export interface ElevationLaunchInput {
  executable: string;
  adapter: ElevationAdapter;
  command: string;
  cwd: string;
  timeoutMs: number;
  startedPath: string;
  outputPath: string;
  completionPath: string;
}

/** Command content is immutable argv/encoded text, never a mutable elevated script file. */
export function elevationLaunch(input: ElevationLaunchInput): ElevationProcessRequest {
  if (input.adapter === "linux-polkit") {
    const script = `umask 077; set -C; : > ${sh(input.startedPath)} || exit 125; cd ${sh(input.cwd)} || exit 125; exec /bin/sh -c ${sh(input.command)}`;
    return { executable: input.executable, arguments: ["--disable-internal-agent", "/bin/sh", "-c", script], cwd: input.cwd, timeoutMs: input.timeoutMs };
  }
  if (input.adapter === "macos-administrator") {
    const command = `umask 077; set -C; : > ${sh(input.startedPath)} || exit 125; cd ${sh(input.cwd)} || exit 125; exec /bin/sh -c ${sh(input.command)}`;
    const script = [
      "try",
      `set shellResult to do shell script ${apple(command)} with administrator privileges without altering line endings`,
      `return ${apple(ELEVATION_MAC_SUCCESS)} & shellResult`,
      "on error errorMessage number errorNumber",
      `return ${apple(ELEVATION_MAC_ERROR)} & (errorNumber as text) & linefeed & errorMessage`,
      "end try"
    ].join("\n");
    return { executable: input.executable, arguments: ["-e", script], cwd: input.cwd, timeoutMs: input.timeoutMs };
  }
  if (input.adapter !== "windows-uac") throw new Error("An OS elevation adapter is unavailable.");

  // RunAs and redirected StandardOutput are distinct Start-Process parameter
  // sets. Capture bounded combined text INSIDE the consented child instead.
  // No password, policy edits, ExecutionPolicy bypass or saved credential is used.
  const body = [
    "$ErrorActionPreference='Stop'",
    "$principal=New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())",
    "if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { exit 125 }",
    `$started=[IO.File]::Open(${ps(input.startedPath)},[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read); $started.Dispose()`,
    `$stream=[IO.File]::Open(${ps(input.outputPath)},[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read)`,
    "$captured=0; $truncated=$false; $code=0; $hadError=$false",
    "try {",
    `  Set-Location -LiteralPath ${ps(input.cwd)}`,
    "  $ErrorActionPreference='Continue'; $global:LASTEXITCODE=0",
    `  & ${ps(input.executable)} -NoLogo -NoProfile -NonInteractive -EncodedCommand '${encodePowerShell(input.command)}' *>&1 | ForEach-Object {`,
    "    if ($_ -is [Management.Automation.ErrorRecord]) { $hadError=$true }",
    "    $bytes=[Text.Encoding]::UTF8.GetBytes(([string]$_)+[Environment]::NewLine)",
    `    $remaining=${ELEVATION_OUTPUT_LIMIT}-$captured`,
    "    if ($remaining -gt 0) { $count=[Math]::Min($remaining,$bytes.Length); $stream.Write($bytes,0,$count); $captured+=$count }",
    "    if ($bytes.Length -gt $remaining) { $truncated=$true }",
    "  }",
    "  if (-not $? -or $hadError) { $code=1 }; if ($global:LASTEXITCODE -ne 0) { $code=[int]$global:LASTEXITCODE }",
    "} catch { $code=1; $bytes=[Text.Encoding]::UTF8.GetBytes($_.Exception.Message); $remaining=" + ELEVATION_OUTPUT_LIMIT + "-$captured; if ($remaining -gt 0) { $count=[Math]::Min($remaining,$bytes.Length); $stream.Write($bytes,0,$count) }; if ($bytes.Length -gt $remaining) { $truncated=$true } }",
    "finally { $stream.Flush(); $stream.Dispose() }",
    "$result=@{version=1; exitCode=$code; truncated=$truncated} | ConvertTo-Json -Compress",
    `$receipt=[IO.File]::Open(${ps(input.completionPath)},[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read)`,
    "try { $bytes=[Text.Encoding]::UTF8.GetBytes($result); $receipt.Write($bytes,0,$bytes.Length); $receipt.Flush() } finally { $receipt.Dispose() }",
    "exit $code"
  ].join("\n");
  const launcher = [
    "$ErrorActionPreference='Stop'",
    "try {",
    `  $child=Start-Process -FilePath ${ps(input.executable)} -Verb RunAs -ArgumentList @('-NoLogo','-NoProfile','-NonInteractive','-EncodedCommand','${encodePowerShell(body)}') -Wait -PassThru`,
    `  [Console]::Out.Write('${ELEVATION_WINDOWS_MARKER}'+(@{state='returned';exitCode=$child.ExitCode}|ConvertTo-Json -Compress))`,
    "} catch {",
    "  $native=0; $cause=$_.Exception; while ($null -ne $cause) { if ($cause -is [ComponentModel.Win32Exception]) { $native=$cause.NativeErrorCode; break }; $cause=$cause.InnerException }",
    `  [Console]::Out.Write('${ELEVATION_WINDOWS_MARKER}'+(@{state='launch-error';nativeErrorCode=$native;message=$_.Exception.Message}|ConvertTo-Json -Compress))`,
    "  exit 1",
    "}"
  ].join("\n");
  return { executable: input.executable, arguments: ["-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encodePowerShell(launcher)], cwd: input.cwd, timeoutMs: input.timeoutMs };
}
