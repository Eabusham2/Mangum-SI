export const POSIX_PORTABLE_LAYOUT: "portable-posix-native-v1";
export const MAC_PORTABLE_APP: "Omni AGI Studio.app";
export const WINDOWS_PORTABLE_EXE: "Omni AGI Studio.exe";
export const LINUX_PORTABLE_EXE: "omni-agi-studio";
export const MAC_PORTABLE_EXE: "Contents/MacOS/Omni AGI Studio";
export const PORTABLE_RUNTIME_CONTROL: ".omni-portable-runtime";
export interface PortableProductIdentity {
  productName: "Omni AGI Studio" | "Mangum SI";
  packageName: string;
  appId: string;
  macApp: string;
  windowsExe: string;
  linuxExe: string;
  macExe: string;
}
export function portableProductIdentity(productName?: string): PortableProductIdentity;
export function portableProductFromPackage(packaged: { name?: unknown; build?: { productName?: unknown; appId?: unknown } }): PortableProductIdentity;
export function isPortableRuntimeSlot(value: unknown): value is string;
export function portableLinuxLauncher(slot: string, productName?: string): string;
export function posixPortablePaths(platform: "darwin" | "linux", productName?: string): {
  resources: "Contents/Resources" | "resources";
  receipt: "Contents/Resources/portable-runtime.json" | "resources/tools/portable-runtime.json";
  executable: string;
  commit: string;
};
export function posixPortableArchitecture(path: string, platform: "darwin" | "linux"): Promise<"x64" | "arm64">;
