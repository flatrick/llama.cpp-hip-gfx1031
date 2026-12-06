# openspec-config Specification

## Purpose

Defines requirements for the `openspec/config.yaml` file — the AI context document read
by OpenSpec when generating artifacts for this repository.

## Requirements

### Requirement: Config states repo purpose
The config SHALL identify the repo as a fit & speed finder for llama.cpp on an
RX 6700 XT (gfx1031), and SHALL state that it is not a launcher or dashboard.

#### Scenario: AI receives purpose context
- **WHEN** an AI reads the config context
- **THEN** it SHALL know the four questions the repo answers (fit with reserve, largest
  context, smallest `n_cpu_moe`, speed)
- **AND** it SHALL know `run.py` only starts a found config

### Requirement: Config describes the llama.cpp builds
The config SHALL state that the native build is the default for measuring, that it
targets gfx1031 only and must run without `HSA_OVERRIDE_GFX_VERSION`, and that
containers (gfx1030 + override, or Vulkan) are for A/B comparisons.

#### Scenario: AI troubleshoots a warmup abort
- **WHEN** an AI sees "ROCm error: device kernel image is invalid" from a native launch
- **THEN** it SHALL check the HSA override against the build's gfx targets before anything else

### Requirement: Config lists the tools
The config SHALL list the `llamactl` subcommands (`machine`, `plan`, `sweep`) and
`run.py`, and SHALL explain that model TOML keys are llama-server flags.

#### Scenario: AI proposes a measurement change
- **WHEN** an AI proposes a change
- **THEN** it SHALL place new capability in a llamactl subcommand or core module

### Requirement: Config records facts that shape decisions
The config SHALL record the llama.cpp behaviours that change how fit is judged:
`--fit` being disabled by `n_gpu_layers`/`n_cpu_moe`, `-ngl -1` meaning auto, spill to
GTT, granted vs requested context, and what `llama-fit-params` cannot project.

#### Scenario: AI judges whether a setting fits
- **WHEN** an AI interprets sweep results
- **THEN** it SHALL use GTT, granted context and measured-vs-projected VRAM, not VRAM alone

### Requirement: Config includes breakage taxonomy and decision logic
The config SHALL enumerate what breaks the setup independently (llama.cpp update,
ROCm/kernel update, HuggingFace repo change) and SHALL give if-then rules for common
situations.

#### Scenario: AI applies decision logic for a new model
- **WHEN** an AI is asked to size a new model
- **THEN** it SHALL run `plan` first and confirm with `sweep`

### Requirement: Config has rules for all artifact types
The config rules section SHALL include entries for `proposal`, `specs`, `design` and
`tasks`.

#### Scenario: AI follows design rules
- **WHEN** an AI creates a design artifact for this repo
- **THEN** it SHALL apply the design rules from config
