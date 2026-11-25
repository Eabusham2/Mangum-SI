/** Pure descriptor/axis DATA plus static caller wiring; no neural imports. */
import { spawnSync } from "node:child_process";
import { describe, expect, it } from "vitest";
import { makeStandardNativeArchitecture, standardFreshInventory, standardNativeArchitectureSha256,
  validateStandardNativeArchitectureDescriptor, type StandardArchitectureMutation,
  type StandardNativeArchitectureDescriptor } from "../src/main/standardNativeArchitecture";

const shape = { dModel: 32, layers: 2, feedForward: 96, nHeads: 4, vsaDimensions: 128, routerNeurons: 24,
  modalityChannels: 8, imageSize: 8, audioSamples: 64, videoFrames: 2, workingMemoryItems: 32,
  workspaceLatents: 8, vocabSize: 261, liquidMode: "cfc" as const };

// Execute the actual existing reseal/lineage/coordinate function ASTs, not a
// rewritten test algorithm. Their dependencies here are genuine pure DATA
// modules. No torch/Brain/Decoder/Source module is imported or constructed.
const script = String.raw`
import ast,copy,json,pathlib,sys,types
from typing import Mapping
root=pathlib.Path('engine/omni_core')
p=types.ModuleType('standard_evolution_data');p.__path__=[str(root)];sys.modules[p.__name__]=p
from standard_evolution_data.native_architecture import validate_native_architecture,native_core_inventory,native_architecture_sha256
from standard_evolution_data.standard_native_architecture import validate_standard_native_architecture
ns={'__name__':p.__name__+'.migration_data','__package__':p.__name__,'copy':copy,'Mapping':Mapping,
 'validate_native_architecture':validate_native_architecture,'native_core_inventory':native_core_inventory,
 'native_architecture_sha256':native_architecture_sha256}
tree=ast.parse((root/'architecture_migration.py').read_text())
names={'normalize_architecture_change','reseal_native_descriptor','validate_compatible_architecture_lineage',
 'geometry_axis_segments','_validate_axis_segments','geometry_owner_plan'}
nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names or
 isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_OPERATIONS' for t in n.targets)]
assert len(nodes)==len(names)+1
module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*nodes],type_ignores=[])
exec(compile(ast.fix_missing_locations(module),'actual_architecture_migration_data','exec'),ns)
mode,data=json.loads(sys.argv[1])
if mode=='reseal':
 birth=data['birth'];original=copy.deepcopy(birth);rows=[birth]
 for mutation in data['mutations']:
  current=rows[-1];s=current['shape'];config=types.SimpleNamespace(native_architecture=current,n_layers=s['layers'],
   router_neurons=s['routerNeurons'],d_model=s['dModel'],d_ff=s['feedForward'],n_heads=s['nHeads'])
  kind=mutation['mutation']
  if kind=='grow-depth':config.n_layers+=mutation['addLayers']
  elif kind=='grow-router':config.router_neurons+=mutation['addNeurons']
  elif kind=='grow-regions':config.router_neurons+=mutation['addRegions']*mutation['neuronsPerRegion']
  elif kind=='resize-width':
   config.d_model=mutation['dModel'];config.d_ff=mutation.get('feedForward',config.d_ff);config.n_heads=mutation.get('nHeads',config.n_heads)
  elif kind=='repartition-heads':config.n_heads=mutation['nHeads']
  result=ns['reseal_native_descriptor'](config,mutation)
  ns['validate_compatible_architecture_lineage'](result,original)
  rows.append(result)
 assert birth==original
 result=rows
elif mode=='validate':
 result=[]
 for value,origin in data:
  try:
   validate_standard_native_architecture(value);ns['validate_compatible_architecture_lineage'](value,origin);result.append(True)
  except (ValueError,TypeError,KeyError):result.append(False)
elif mode=='axes':
 old={'d_model':32,'idea_dim':32};new={'d_model':64,'idea_dim':64}
 result=[ns['geometry_owner_plan'](name,a,b,old,new,role=role) for name,a,b,role in data]
 # Static caller joins only, not an executing geometric model proof.
 source=(root/'geometry_candidate_application.py').read_text();factory=(root/'standard_native_factory.py').read_text()
 assert 'standard_native_initialization(config)' in source and 'construct_standard_geometry_regional(brain, config, replacements' in source
 assert 'field in {"_connection_state", "_bias_connection_state"}' in source
 assert '"width"' in source and '_GeometryRetirement' in factory and 'pending.append(retirement)' in factory
 assert 'apply_isolated_geometry_candidate.__code__' in factory and '_brain=weakref.ref(brain)' in factory
 application=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='apply_isolated_geometry_candidate')
 attempt=next(n for n in application.body if isinstance(n,ast.Try))
 admission=next(n for n in attempt.body if isinstance(n,ast.With))
 settled=next(n for n in attempt.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
  and isinstance(n.value.func,ast.Name) and n.value.func.id=='settle_standard_geometry_regional')
 assert attempt.body.index(settled)>attempt.body.index(admission)
 assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='settle_standard_geometry_regional' for n in ast.walk(admission))
else:raise AssertionError(mode)
assert 'torch' not in sys.modules
print(json.dumps(result,ensure_ascii=False,separators=(',',':')))
`;

function python<T>(mode: string, value: unknown): T {
  const executable = process.env.OMNI_TEST_PYTHON || (process.platform === "win32" ? "python" : "python3");
  const result = spawnSync(executable, ["-B", "-c", script, JSON.stringify([mode, value])],
    { encoding: "utf8", timeout: 10000, maxBuffer: 2 * 1024 ** 2 });
  expect(result.error).toBeUndefined(); expect(result.status, result.stderr).toBe(0);
  return JSON.parse(result.stdout) as T;
}

const mutations: StandardArchitectureMutation[] = [{ mutation: "grow-experts", addExperts: 2 },
  { mutation: "grow-depth", addLayers: 2 }, { mutation: "grow-router", addNeurons: 5 },
  { mutation: "grow-regions", addRegions: 2, neuronsPerRegion: 3 }, { mutation: "repartition-heads", nHeads: 8 },
  { mutation: "resize-width", dModel: 64, feedForward: 160, nHeads: 8 }];

describe("Standard5 evolution descriptor and source joins; DATA only", () => {
  it("reseals actual compatible and geometry timelines with original birth and all Standard inventory in both parsers", () => {
    const birth = makeStandardNativeArchitecture(shape, "personal", { "\u{10000}": "café 🧠", "\uE000": 7 }, 3, 4);
    const before = JSON.stringify(birth);
    const rows = python<StandardNativeArchitectureDescriptor[]>("reseal", { birth, mutations });
    expect(rows).toHaveLength(mutations.length + 1);
    for (const [index, row] of rows.entries()) {
      expect(validateStandardNativeArchitectureDescriptor(row)).toEqual(row);
      expect(row.formatVersion).toBe(5);
      expect(row.inventory).toEqual(standardFreshInventory(row.shape, 3, 4));
      expect(row.regional).toMatchObject({ width: row.shape.dModel, regions: 3, revisits: 4 });
      if (index) expect(row.evolutionLineage).toMatchObject({ rootArchitectureSha256: birth.sha256,
        parentArchitectureSha256: rows[index - 1]!.sha256, qualityVerified: false });
    }
    expect(rows[4]!.evolutionLineage?.formatVersion).toBe(1);
    expect(rows[6]!.evolutionLineage?.formatVersion).toBe(2);
    expect(rows[6]!.shape).toMatchObject({ dModel: 64, layers: 4, routerNeurons: 35, nHeads: 8, feedForward: 160 });
    expect(JSON.stringify(birth)).toBe(before);
  });

  it("refuses hash-valid forged origins, parents, timeline fields and a base-only inventory without granting saved DATA authority", () => {
    const birth = makeStandardNativeArchitecture(shape, "gpu", {});
    const valid = python<StandardNativeArchitectureDescriptor[]>("reseal", { birth, mutations }).at(-1)!;
    const changes: Array<(value: StandardNativeArchitectureDescriptor) => void> = [
      value => { value.evolutionLineage!.parentArchitectureSha256 = "0".repeat(64); },
      value => { value.evolutionLineage!.rootArchitectureSha256 = "0".repeat(64); },
      value => { value.evolutionLineage!.rootShape.dModel = 64; },
      value => { value.evolutionLineage!.mutations.reverse(); },
      value => { Object.assign(value.evolutionLineage!, { runtimeAvailable: true }); },
      value => { Object.assign(value.evolutionLineage!.mutations[0]!, { author: "forged" }); },
      value => { value.inventory.packedOwners -= value.inventory.regionalProjectionOwners; },
      value => { Object.assign(value, { evolutionLineage: null }); },
    ];
    const invalid = changes.map(change => { const value = structuredClone(valid); change(value);
      value.sha256 = standardNativeArchitectureSha256(value); return value; });
    for (const value of invalid) expect(() => validateStandardNativeArchitectureDescriptor(value)).toThrow();
    expect(python<boolean[]>("validate", invalid.map(value => [value, birth]))).toEqual(invalid.map(() => false));
    const differentBirth = makeStandardNativeArchitecture({ ...shape, routerNeurons: 25 }, "gpu", {});
    expect(python<boolean[]>("validate", [[valid, birth], [valid, differentBirth]])).toEqual([true, false]);
    let reads = 0;
    const accessor = Object.defineProperty({}, "mutations", { enumerable: true, get: () => { reads++; return []; } });
    expect(() => validateStandardNativeArchitectureDescriptor({ ...valid, evolutionLineage: accessor })).toThrow();
    expect(reads).toBe(0);
  });

  it("preserves the real segmented Standard contact axes and checks issued same-Brain geometry caller wiring without constructing models", () => {
    const plans = python<Array<{ rowSegments: number[][]; columnSegments: number[][] }>>("axes", [
      ["decoder.standard_regional.dynamics.r0", [64, 32], [128, 64], "weight"],
      ["decoder.standard_regional.branches.r0", [64, 32], [128, 64], "weight"],
      ["decoder.standard_regional.sensory.heads.concept_feedback", [32, 64], [64, 128], "weight"],
      ["decoder.standard_regional.sensory.heads.concept_feedback", [1, 32], [1, 64], "bias"],
    ]);
    expect(plans[0]!.rowSegments).toEqual([[0, 0, 32], [32, 64, 32]]);
    expect(plans[1]!.rowSegments).toEqual(plans[0]!.rowSegments);
    expect(plans[2]!.columnSegments).toEqual([[0, 0, 32], [32, 64, 32]]);
    expect(plans[3]!.columnSegments).toEqual([[0, 0, 32]]);
  });
});
