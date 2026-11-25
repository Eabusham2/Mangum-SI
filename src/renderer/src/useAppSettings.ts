import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react";
import type { AppearancePreferences } from "../../shared/types";
import { DEFAULT_ACCELERATION_ENABLED, sameAppSettings, type AppSettingsApi, type AppSettingsSeed, type AppearanceWorkspacePreferences } from "../../shared/appSettings";
import { DEFAULT_DICTATION_PREFERENCES, type DictationPreferences } from "../../shared/dictation";
import { AppSettingsSync } from "./appSettingsSync";
import { PLUGIN_THEME_CHANGE_EVENT, loadPluginThemeSelection, savePluginThemeSelection, clearPluginThemeSelection } from "./PluginThemes";

export function useAppSettings(initial: () => AppSettingsSeed, api: AppSettingsApi | undefined, onError: (message: string) => void) {
  const notify = useRef(onError); notify.current = onError;
  const [controller] = useState(() => new AppSettingsSync(initial(), api, message => notify.current(message)));
  const [view, setView] = useState(() => controller.view());
  useEffect(() => {
    const unsubscribe = controller.subscribe(setView), stop = controller.start(api);
    return () => { unsubscribe(); stop(); };
  }, [controller, api]);
  useEffect(() => {
    const selected = (): void => {
      try {
        const pluginTheme = loadPluginThemeSelection(window.localStorage), from = controller.view();
        if (JSON.stringify(pluginTheme) !== JSON.stringify(from.pluginTheme))
          controller.change({ appearance: from.appearance, workspace: from.workspace, pluginTheme }, from);
      } catch { notify.current("Theme preferences could not be synchronized."); }
    };
    window.addEventListener(PLUGIN_THEME_CHANGE_EVENT, selected);
    return () => window.removeEventListener(PLUGIN_THEME_CHANGE_EVENT, selected);
  }, [controller]);
  useEffect(() => {
    if (view.pluginTheme === undefined) return; // Legacy omission is not a request to clear a selected theme.
    try {
      if (JSON.stringify(loadPluginThemeSelection(window.localStorage)) === JSON.stringify(view.pluginTheme)) return;
      if (view.pluginTheme) savePluginThemeSelection(window.localStorage, view.pluginTheme);
      else clearPluginThemeSelection(window.localStorage);
    } catch { notify.current("Theme selection is active for this session but its local cache could not be updated."); }
  }, [view.pluginTheme]);
  const setAppearance: Dispatch<SetStateAction<AppearancePreferences>> = update => {
    const from = typeof update === "function" && controller.view().generation === view.generation ? controller.view() : view;
    controller.change({ appearance: typeof update === "function" ? update(from.appearance) : update, workspace: from.workspace }, from);
  };
  const setAppearanceWorkspace: Dispatch<SetStateAction<AppearanceWorkspacePreferences>> = update => {
    const from = typeof update === "function" && controller.view().generation === view.generation ? controller.view() : view;
    controller.change({ appearance: from.appearance, workspace: typeof update === "function" ? update(from.workspace) : update }, from);
  };
  const setDictation: Dispatch<SetStateAction<DictationPreferences>> = update => {
    const from = typeof update === "function" && controller.view().generation === view.generation ? controller.view() : view;
    controller.change({ appearance: from.appearance, workspace: from.workspace,
      dictation: typeof update === "function" ? update(from.dictation ?? { ...DEFAULT_DICTATION_PREFERENCES }) : update }, from);
  };
  const setAccelerationEnabled = async (enabled: boolean): Promise<void> => {
    if (!controller.canPersist()) return;
    controller.change({ appearance: view.appearance, workspace: view.workspace, accelerationEnabled: enabled }, view);
    await controller.whenSettled();
  };
  const restorePresentation = async (seed: AppSettingsSeed): Promise<boolean> => {
    if (controller.view().generation !== view.generation) return false;
    const target = { ...seed, accelerationEnabled: view.accelerationEnabled,
      ...(seed.dictation === undefined && view.dictation !== undefined ? { dictation: view.dictation } : {}) };
    controller.change(target, view);
    const saved = await controller.whenSettled();
    return Boolean(saved && sameAppSettings(saved, target));
  };
  return { appearance: view.appearance, appearanceWorkspace: view.workspace, dictation: view.dictation ?? DEFAULT_DICTATION_PREFERENCES,
    accelerationEnabled: view.accelerationEnabled ?? DEFAULT_ACCELERATION_ENABLED, accelerationAvailable: controller.canPersist(),
    setAppearance, setAppearanceWorkspace, setDictation, restorePresentation, setAccelerationEnabled };
}
