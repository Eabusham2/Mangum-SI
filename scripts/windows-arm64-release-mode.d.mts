type WindowsReleaseRow = Readonly<{
  arch: "x64" | "arm64";
  runner: "windows-2022" | "windows-11-arm";
  node_arch: "x64" | "arm64";
  python_arch: "x64" | "arm64";
  worker_arch: "x64" | "arm64";
  package_script: "package:win" | "package:win:arm64";
}>;

export function stableWindowsReleaseMode(event: string, runId: string, pin: string,
  selection?: { tag?: string; commit?: string; registration?: string }): {
  useNative: boolean;
  runId: string;
  pin: string;
  windowsMatrix: { include: WindowsReleaseRow[] };
};
