export interface DesktopUpdateState {
  currentVersion: string;
  automatic: boolean;
  portablePackage?: true;
  portableCopy?: true;
  portableInPlace?: true;
  phase: "disabled" | "idle" | "checking" | "current" | "available" | "downloading" | "ready" | "installing" | "error";
  availableVersion?: string;
  progress?: number;
  message?: string;
  downloadedBytes?: number;
  totalBytes?: number;
  releaseUrl?: string;
}

export interface DesktopUpdatesApi {
  get(): Promise<DesktopUpdateState>;
  check(): Promise<DesktopUpdateState>;
  download(): Promise<DesktopUpdateState>;
  savePackage(): Promise<DesktopUpdateState>;
  install(): Promise<DesktopUpdateState>;
  setAutomatic(enabled: boolean): Promise<DesktopUpdateState>;
  onChanged(listener: (state: DesktopUpdateState) => void): () => void;
}
