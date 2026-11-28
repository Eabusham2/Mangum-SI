export interface MobileBrainSettingsSnapshot {
  schemaVersion: 1;
  brainId: string;
  configSha256: string;
  onlineLearning: boolean;
  activeMode: boolean;
  bestWorkEnabled: boolean;
  bestWorkExplorationBranches: number;
  autoLoad: boolean;
  autoLoadRevision: number;
}

export type MobileBrainSettingChange = { configSha256: string } & (
  | { setting: "onlineLearning"; value: boolean }
  | { setting: "activeMode"; value: boolean }
  | { setting: "bestWorkEnabled"; value: boolean }
  | { setting: "bestWorkExplorationBranches"; value: number }
  | { setting: "autoLoad"; value: boolean; autoLoadRevision: number }
);

/** Only a concrete edit to the selected brain can be submitted. The exact
 * saved configuration and any separate preference revision are checked in Main. */
export function checkedMobileBrainSetting(brainId: string, body: Record<string, unknown>): MobileBrainSettingChange | undefined {
  const { setting, value, autoLoadRevision, configSha256 } = body;
  const required = setting === "autoLoad" ? "autoLoadRevision,brainId,configSha256,confirmed,setting,value"
    : "brainId,configSha256,confirmed,setting,value";
  if (Object.keys(body).sort().join(",") !== required || body.brainId !== brainId || body.confirmed !== true ||
      typeof configSha256 !== "string" || !/^[a-f0-9]{64}$/u.test(configSha256)) return;
  if (setting === "bestWorkExplorationBranches") {
    if (typeof value === "number" && Number.isSafeInteger(value) && value >= 1 && value <= 16)
      return { configSha256, setting, value };
    return;
  }
  if (typeof value !== "boolean") return;
  if (setting === "onlineLearning" || setting === "activeMode" || setting === "bestWorkEnabled") return { configSha256, setting, value };
  if (setting === "autoLoad" && typeof autoLoadRevision === "number" && Number.isSafeInteger(autoLoadRevision) && autoLoadRevision >= 0)
    return { configSha256, setting, value, autoLoadRevision };
}
