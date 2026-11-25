/** Process appearance is observable metadata, not window/focus/screen access. */
export interface RunningApplication {
  id: string;
  pid: number;
  name: string;
  path: string;
  startedAt?: string;
}
export interface SystemAppsSnapshot {
  observedAt: string;
  scope: "running-processes";
  applications: RunningApplication[];
  processResidentRequired: true;
}
