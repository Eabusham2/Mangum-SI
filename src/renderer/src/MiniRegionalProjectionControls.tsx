import { DEFAULT_DEVICE_RESOURCE_SETTINGS, deviceTensorTransportSupported,
  type DeviceResourceSettings, type DeviceResourceTopology } from "../../shared/deviceResources";
import { isMiniRegionalProjectionDeviceId, MINI_REGIONAL_PROJECTION_LIMIT, observedMiniRegionalProjectionDevice } from "../../shared/miniRegionalProjection";

export function MiniRegionalProjectionControls({ settings, topology, regionCount, disabled, loaded, onChange }: {
  settings?: DeviceResourceSettings; topology?: DeviceResourceTopology; regionCount: number; disabled?: boolean; loaded: boolean;
  onChange(settings: DeviceResourceSettings): void;
}) {
  const accelerators = settings?.allocations.filter(row => row.enabled && row.deviceId !== "ram:system" && !row.deviceId.startsWith("storage:")) ?? [];
  const deviceId = accelerators.length === 1 && !accelerators[0]!.autoIncrease &&
    isMiniRegionalProjectionDeviceId(accelerators[0]!.deviceId) ? accelerators[0]!.deviceId : undefined;
  const current = settings?.regionalExecution, enabled = current?.enabled === true;
  const regionIds = regionCount >= 2 && regionCount <= MINI_REGIONAL_PROJECTION_LIMIT
    ? Array.from({ length: regionCount }, (_, index) => `mini-region-${index}`) : [];
  const gpuIds = accelerators.map(row => row.deviceId);
  const observed = gpuIds.map(id => topology?.devices.find(device => device.id === id));
  const cohort = gpuIds.length >= 2 && gpuIds.length <= regionIds.length && accelerators.every(row => !row.autoIncrease) &&
    new Set(gpuIds.map(id => id.toLowerCase())).size === gpuIds.length && new Set(observed.map(row => row?.executionDevice)).size === observed.length &&
    observed.every(row => row && /^cuda:GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}$/.test(row.id) &&
      row.backend === "cuda" && row.memoryGroupId === row.id && row.unifiedMemory === false && !row.miniCudaDirect && !row.miniRocmProjection &&
      row.allocatorLimitSupported === true && deviceTensorTransportSupported(row));
  const available = cohort ? gpuIds : deviceId ? [deviceId] : [];
  const options = !loaded && !disabled && !accelerators.length && regionIds.length && topology?.neuralModelConstructed === false
    ? topology.devices.filter(observedMiniRegionalProjectionDevice) : [];
  const choose = (deviceId: string) => {
    if (!options.some(row => row.id === deviceId)) return;
    const base = settings ?? DEFAULT_DEVICE_RESOURCE_SETTINGS;
    const previous = base.allocations.find(row => row.deviceId === deviceId);
    const allocation = { mode: "auto" as const, percent: 90, ...previous, deviceId, enabled: true, autoIncrease: false };
    const allocations = previous ? base.allocations.map(row => row.deviceId === deviceId ? allocation : row)
      : [...base.allocations, allocation];
    // Choosing a device is a draft allocation only; no region moves until assigned.
    onChange({ ...base, allocations, regionalExecution: { version: 1, enabled: true, mode: "manual", routes: [] } });
  };
  const active = new Map(current?.routes.filter(route => available.includes(route.deviceId) && route.executionMode === "native" &&
    regionIds.includes(route.regionId)).map(route => [route.regionId, route.deviceId] as const) ?? []);
  const apply = (nextEnabled: boolean, selected: ReadonlyMap<string, string>) => {
    if (!settings || nextEnabled && (!available.length || !regionIds.length)) return;
    onChange({ ...settings, regionalExecution: { version: 1, enabled: nextEnabled, mode: "manual",
      routes: nextEnabled ? regionIds.flatMap(regionId => {
        const deviceId = selected.get(regionId);
        return deviceId && available.includes(deviceId) ? [{ regionId, deviceId, executionMode: "native" as const }] : [];
      }) : [] } });
  };
  const assign = (regionId: string, target: string) => {
    const selected = new Map(active);
    if (target && available.includes(target)) selected.set(regionId, target); else selected.delete(regionId);
    apply(true, selected);
  };
  return <fieldset className="regional-execution" disabled={disabled || loaded}>
    <legend>Mini regional projections</legend>
    <p>Only selected regions can borrow a qualified accelerator during chat. Other regions, shared links, learned factors, and context stay on CPU.</p>
    {loaded ? <p>Unload the brain to change these preferences.</p> :
      !regionIds.length ? <p>This graph has more regions than the current Mini accelerator can qualify.</p> :
      cohort ? <p>Assign at least one region to each enabled NVIDIA GPU, or disable unused GPUs. Unassigned regions stay on CPU.</p> :
      deviceId ? <p>Selected accelerator: <code>{deviceId}</code></p> : options.length ? <label>Draft a fixed accelerator allocation
        <select aria-label="Mini regional accelerator" value="" onChange={event => choose(event.currentTarget.value)}>
          <option value="">Choose accelerator…</option>{options.map(row => <option key={row.id} value={row.id}>{row.label} · {row.id}</option>)}
        </select></label> : <p>Enable one compatible accelerator, or multiple verified dedicated NVIDIA CUDA GPUs, without automatic increases in Per-device allocation.</p>}
    <label><input type="checkbox" checked={enabled} disabled={!enabled && (!available.length || !regionIds.length)}
      onChange={event => apply(event.currentTarget.checked, active)} /> Restrict accelerator projection by region</label>
    {enabled && available.length && regionIds.length ? <ul className="regional-execution__routes">{regionIds.map(id => <li key={id}>
      {cohort ? <label><code>{id}</code> <select aria-label={`Projection device for ${id}`} value={active.get(id) ?? ""}
        onChange={event => assign(id, event.currentTarget.value)}>
        <option value="">CPU</option>{observed.map(row => <option key={row!.id} value={row!.id}>{row!.label} · {row!.id}</option>)}
      </select></label> : <label><input type="checkbox" checked={active.has(id)}
        onChange={event => assign(id, event.currentTarget.checked ? deviceId! : "")} /> <code>{id}</code></label>}
    </li>)}</ul> : null}
    <p>Apply these preferences before the next cold load. A device must still pass exactness and speed checks or the turn uses CPU.</p>
  </fieldset>;
}
