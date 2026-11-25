import { applyAppSettingsPatch, appSettingsDifference, checkedAppSettingsSeed, checkedAppSettingsSnapshot,
  sameAppSettings, type AppSettingsApi, type AppSettingsPatch, type AppSettingsSeed, type AppSettingsSnapshot } from "../../shared/appSettings";

export interface AppSettingsView extends AppSettingsSeed { generation: number }
interface Intent { generation: number; patch: AppSettingsPatch }
interface Flight { generation: number; patch: AppSettingsPatch; expectedRevision: number; requestId: string; candidate: AppSettingsSeed }
const hasPatch = (patch: AppSettingsPatch): boolean => Boolean(patch.appearance && Object.keys(patch.appearance).length || patch.workspace && Object.keys(patch.workspace).length || patch.pluginTheme !== undefined || patch.dictation !== undefined || patch.accelerationEnabled !== undefined);
/** Presentation state is optimistic; only explicit UI intents write Main.
 * Main snapshots never feed a state->save effect or replay stale full objects. */
export class AppSettingsSync {
  private seed: AppSettingsSeed;
  private value: AppSettingsView;
  private authority?: AppSettingsSnapshot;
  private readonly listeners = new Set<(view: AppSettingsView) => void>();
  private pending: Intent[] = [];
  private flight?: Flight;
  private generation = 0;
  private session = 0;
  private active = false;
  private ready = false;
  private scheduled = false;
  private unsubscribe?: () => void;
  private requiresMain: boolean;
  private readonly waiters = new Set<(view: AppSettingsView | undefined) => void>();
  constructor(seed: AppSettingsSeed, private api?: AppSettingsApi, private readonly onError: (message: string) => void = () => undefined) {
    this.seed = checkedAppSettingsSeed(seed); this.value = { ...structuredClone(this.seed), generation: 0 }; this.requiresMain = Boolean(api);
  }
  view(): AppSettingsView { return this.value; }
  canPersist(): boolean { return this.active && this.ready && Boolean(this.api); }
  whenSettled(): Promise<AppSettingsView | undefined> {
    if (!this.active) return Promise.resolve(undefined);
    if (this.ready && !this.flight && !this.pending.length) return Promise.resolve(this.requiresMain && !this.api ? undefined : this.value);
    return new Promise(resolve => { this.waiters.add(resolve); });
  }
  subscribe(listener: (view: AppSettingsView) => void): () => void { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; }
  private publish(): void {
    let seed: AppSettingsSeed = this.authority ?? this.seed;
    if (this.flight?.generation === this.generation) seed = applyAppSettingsPatch(seed, this.flight.patch);
    for (const intent of this.pending) if (intent.generation === this.generation) seed = applyAppSettingsPatch(seed, intent.patch);
    const pluginTheme = seed.pluginTheme === undefined ? this.seed.pluginTheme : seed.pluginTheme;
    const dictation = seed.dictation;
    this.value = { appearance: structuredClone(seed.appearance), workspace: structuredClone(seed.workspace), generation: this.generation,
      ...(pluginTheme === undefined ? {} : { pluginTheme: structuredClone(pluginTheme) }),
      ...(dictation === undefined ? {} : { dictation: structuredClone(dictation) }),
      ...(seed.accelerationEnabled === undefined ? {} : { accelerationEnabled: seed.accelerationEnabled }) };
    for (const listener of this.listeners) listener(this.value);
    if (this.ready && !this.flight && !this.pending.length) {
      for (const resolve of this.waiters) resolve(this.requiresMain && !this.api ? undefined : this.value);
      this.waiters.clear();
    }
  }
  private receive(value: AppSettingsSnapshot): void {
    const snapshot = checkedAppSettingsSnapshot(value);
    if (this.authority && snapshot.revision < this.authority.revision) return;
    if (this.authority && snapshot.revision === this.authority.revision) {
      if (!sameAppSettings(snapshot, this.authority)) throw new Error("Interface state changed without a new revision.");
      return;
    }
    const owned = this.flight?.generation === this.generation && snapshot.revision === this.flight.expectedRevision + 1 && sameAppSettings(snapshot, this.flight.candidate);
    const safeBootstrap = !this.ready && sameAppSettings(snapshot, this.seed);
    if (!owned && !safeBootstrap) {
      const conflicted = this.pending.length > 0;
      this.generation++; this.pending = [];
      if (conflicted) this.onError("Interface settings changed elsewhere. Review the current choices before changing them again.");
    }
    this.authority = snapshot; this.ready = snapshot.initialized;
    this.publish(); this.schedule();
  }
  start(api = this.api): () => void {
    this.unsubscribe?.();
    if (api !== this.api) {
      this.seed = checkedAppSettingsSeed({ appearance: this.value.appearance, workspace: this.value.workspace,
        ...(this.value.pluginTheme === undefined ? {} : { pluginTheme: this.value.pluginTheme }),
        ...(this.value.dictation === undefined ? {} : { dictation: this.value.dictation }),
        ...(this.value.accelerationEnabled === undefined ? {} : { accelerationEnabled: this.value.accelerationEnabled }) });
      this.authority = undefined; this.ready = false; this.pending = []; this.flight = undefined; this.generation++;
    }
    this.api = api; this.requiresMain = Boolean(api); this.active = true; this.publish();
    const session = ++this.session;
    if (!api) { this.ready = true; this.publish(); }
    else {
      this.unsubscribe = api.onChanged(snapshot => {
        if (!this.active || this.session !== session) return;
        try { this.receive(snapshot); } catch { this.onError("Current interface settings could not be synchronized."); }
      });
      void api.initializeLegacy(this.seed).then(snapshot => {
        if (this.active && this.session === session) this.receive(snapshot);
      }).catch(() => {
        if (!this.active || this.session !== session) return;
        this.api = undefined; this.ready = true; this.generation++; this.pending = []; this.flight = undefined;
        this.onError("Interface settings could not be synchronized. Local appearance remains available; reload to reconnect."); this.publish();
      });
    }
    return () => {
      if (this.session !== session) return;
      this.active = false; this.session++; this.unsubscribe?.(); this.unsubscribe = undefined; this.pending = []; this.flight = undefined; this.generation++;
      for (const resolve of this.waiters) resolve(undefined); this.waiters.clear();
    };
  }
  change(next: AppSettingsSeed, from: AppSettingsView): void {
    if (!this.active) return;
    if (from.generation !== this.generation) { this.onError("Interface settings changed elsewhere. Use the current choices to try again."); return; }
    const checked = checkedAppSettingsSeed(next), patch = appSettingsDifference(from, checked);
    if (!hasPatch(patch)) return;
    if (!this.api) { this.seed = applyAppSettingsPatch(this.authority ?? this.seed, patch); this.authority = undefined; this.publish(); return; }
    this.pending.push({ generation: this.generation, patch }); this.publish(); this.schedule();
  }
  private schedule(): void {
    if (this.scheduled || !this.active || !this.ready || !this.api || this.flight || !this.pending.length) return;
    this.scheduled = true;
    queueMicrotask(() => { this.scheduled = false; void this.drain(); });
  }
  private async drain(): Promise<void> {
    const api = this.api;
    if (!this.active || !this.ready || !api || this.flight || !this.authority) return;
    const intents = this.pending.splice(0).filter(intent => intent.generation === this.generation);
    if (!intents.length) return;
    const patch: AppSettingsPatch = {};
    for (const intent of intents) {
      if (intent.patch.appearance) patch.appearance = { ...patch.appearance, ...intent.patch.appearance };
      if (intent.patch.workspace) patch.workspace = { ...patch.workspace, ...intent.patch.workspace };
      if (intent.patch.pluginTheme !== undefined) patch.pluginTheme = intent.patch.pluginTheme;
      if (intent.patch.dictation !== undefined) patch.dictation = intent.patch.dictation;
      if (intent.patch.accelerationEnabled !== undefined) patch.accelerationEnabled = intent.patch.accelerationEnabled;
    }
    const candidate = applyAppSettingsPatch(this.authority, patch);
    if (sameAppSettings(candidate, this.authority)) { this.publish(); return; }
    const flight: Flight = { generation: this.generation, patch, candidate, expectedRevision: this.authority.revision, requestId: globalThis.crypto.randomUUID() };
    const session = this.session; this.flight = flight; this.publish();
    try {
      const snapshot = await api.update({ expectedRevision: flight.expectedRevision, requestId: flight.requestId, patch });
      if (this.active && session === this.session) this.receive(snapshot);
    } catch {
      if (!this.active || session !== this.session) return;
      this.pending = this.pending.filter(intent => intent.generation !== flight.generation);
      if (this.generation === flight.generation) this.generation++;
      if (this.flight === flight) this.flight = undefined;
      this.onError("Interface settings were not saved. Current Main settings will be kept; review them before trying again.");
      try {
        const snapshot = await api.get();
        if (this.active && session === this.session) this.receive(snapshot);
      } catch { /* Keep the last authoritative snapshot, never a blind retry. */ }
    } finally {
      if (this.active && session === this.session) {
        if (this.flight === flight) this.flight = undefined;
        this.publish(); this.schedule();
      }
    }
  }
}
