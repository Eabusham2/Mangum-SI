# Declarative catalog formats

Omni AGI Studio accepts two catalog artifacts in addition to complete `.omni`
brains. Both are data-only formats. They cannot declare commands, packages,
plugins, post-install hooks, or repository setup scripts.

## Build recipe JSON

A version-1 recipe is a UTF-8 JSON object no larger than 1 MiB. Unknown fields,
invalid ranges, non-HTTPS remote URLs, every legacy origin, and every Starter
URL are rejected.
The desktop validates the document before applying it to the Build wizard.
Stable v1 treats historical architecture fields as compatibility metadata:
hardware profiling resolves tensor shapes, and the mandatory ternary,
spiking/STDP, liquid, VSA, organic-drive, and resource-governed growth systems
cannot be turned into personality or capability switches by a recipe.

```json
{
  "schemaVersion": 1,
  "id": "whole-brain-micro",
  "name": "Whole Brain Micro",
  "description": "A small complete OmniCortex recipe.",
  "origin": "ground-up",
  "hardwareProfile": "micro",
  "architecture": {
    "preset": "whole-brain",
    "text": {
      "vocabularySize": 261,
      "contextLength": 64,
      "dimension": 32,
      "layers": 1,
      "heads": 4,
      "ternary": true
    },
    "spiking": {
      "enabled": true,
      "neurons": 2048,
      "stdp": true,
      "metaplasticity": true,
      "structuralGrowth": "elastic"
    },
    "liquid": {
      "enabled": true,
      "kind": "cfc",
      "units": 32
    },
    "ideas": {
      "enabled": true,
      "hypervectorDimensions": 128
    },
    "modalities": {
      "vision": true,
      "imageGeneration": true,
      "audio": true,
      "video": true
    }
  },
  "memoryRecipe": "adaptive-retention",
  "toolPermission": "ask",
  "license": "PolyForm Noncommercial 1.0.0",
  "provenanceUrl": "https://example.org/whole-brain-micro"
}
```

Allowed values are:

- `origin`: `ground-up`. Recipes cannot attach a Starter URL or external
  foundation. Whole-brain Import separately accepts only verified native
  ground-up OmniCortex packages; it is not a legacy-checkpoint path.
- `hardwareProfile`: `micro`, `personal`, `gpu`, or `workstation`.
- `architecture.preset`: `whole-brain`, `ternary`, `neuromorphic`, `liquid`,
  `symbolic`, or `custom`.
- `memoryRecipe`: `adaptive-retention`, `total-recall`, or `synapses-only`.
- `toolPermission`: `off`, `ask`, `auto`, or `full`; the selected initial level
  is expanded across the known tool protocols and remains visible in Build.

Architecture and shape fields are range/type-validated for compatibility and
provenance, but are not copied into the public or persisted `BrainConfig`. The
selected hardware profile owns final tensor shapes; neural constants and live
organic-drive state live in the engine architecture/runtime manifests. A
recipe therefore cannot allocate arbitrary shapes, impose neuron/synapse
ceilings, set curiosity/noise/parallel-thought behavior, disable mandatory
ternary paths, or execute code.

The recipe and ingestion-policy strings are persisted compatibility identifiers,
not a menu of fixed memory stages or manual consolidation controls. Valid
experiences still move through overlapping working activity, fast temporal and
episodic connections, spreading assemblies, replay into slow weights, and
continuous salience/interference/stability/decay dynamics.

Recipes may be bundled in `catalog/recipes`, opened from a local file, or
downloaded from HTTPS. A catalog entry can pin its SHA-256 digest. Remote
downloads use the same public-network/redirect guard and bounded reader as
other catalog imports.

## Native imagination, not modality-weight packs

Image, audio, and video generation use the selected OmniCortex brain's own
native regions and learned state. Partial `.omnipack` installation is not
supported. Learn from media data, import a complete compatible native `.omni`,
or use a reviewed whole-brain merge instead of replacing a modality with a
separate weight bundle.

Historical installed-pack provenance in existing saved brains remains intact.
It is history only, not current readiness evidence or permission to install
weights. Removing the installer does not erase previously saved weights or
user files.

The automatic video runtime is a codec binary for reading/writing media, not
a generative model. Optional API teachers and connected tools remain separate,
explicitly selected workflows; native imagination does not fall back to them.

## GitHub and third-party distribution

GitHub is treated as a transport, not an installer. A URL may point directly to
a recipe JSON or complete `.omni`, but Omni AGI Studio never
clones and executes an arbitrary repository as part of import. Publishers
should provide immutable release assets, SHA-256 values, a model card, dataset
provenance, and a license declaration. License metadata is informative and
does not prove that a publisher owns redistribution rights.
