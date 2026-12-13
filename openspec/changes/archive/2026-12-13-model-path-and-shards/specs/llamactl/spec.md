# Spec Delta

## ADDED Requirements

### Requirement: Top-level keys are flags
Every top-level scalar key of a model config except `name` SHALL map to a llama-server flag by the same convention as `[settings]`. These flags SHALL come before the settings flags in the argv. Top-level tables (`settings`, `backends`, `presets`, `images`) SHALL stay structure and never become flags.

#### Scenario: Local model path becomes --model
- **WHEN** a config has `model = "/m/a.gguf"` and `[settings] ctx_size = 4096`
- **THEN** the server argv starts with `--model /m/a.gguf` and then contains `--ctx-size 4096`

#### Scenario: hf keeps its single-dash flag
- **WHEN** a config has `hf = "org/repo:Q8_0"`
- **THEN** the server argv starts with `-hf org/repo:Q8_0`

#### Scenario: Engram shard at the top level
- **WHEN** a config has `model = "/m/a.gguf"` and `shard = "/e/ple.gguf_file"`
- **THEN** the server argv contains `--model /m/a.gguf --shard /e/ple.gguf_file` before any settings flag

### Requirement: One model source per config
A model config SHALL set exactly one of `model` (a local GGUF path) and `hf` (an `org/repo:QUANT` spec). It SHALL NOT set the other llama-server model sources `hf_repo`, `hf_file`, `model_url` or `docker_repo`, because llamactl cannot find a local file for them. `shard` SHALL only be used with `model`, not with `hf`. A config that breaks these rules SHALL fail to load with a `ConfigError` naming the keys.

#### Scenario: Neither source
- **WHEN** a config has neither `model` nor `hf`
- **THEN** loading it raises a `ConfigError` that names `model` and `hf`

#### Scenario: Both sources
- **WHEN** a config has both `model` and `hf`
- **THEN** loading it raises a `ConfigError` saying only one is allowed

#### Scenario: Unsupported source
- **WHEN** a config has `hf` and `model_url`
- **THEN** loading it raises a `ConfigError` that names `model_url`

#### Scenario: Engram with an hf model
- **WHEN** a config has `hf = "org/repo:Q4_K_M"` and `shard = "/e/ple.gguf_file"`
- **THEN** loading it raises a `ConfigError` saying `shard` needs `model`

#### Scenario: Bad file stays isolated
- **WHEN** `configs/models/` holds one valid config and one with neither `model` nor `hf`
- **THEN** `load_all` returns the valid model plus an error entry for the other file

### Requirement: Top-level keys are fixed per model id
A key set at the top level SHALL NOT be set again in `[settings]`, a backend section or a preset. The keys `model`, `hf` and `shard` SHALL only be set at the top level. A config that breaks either rule SHALL fail to load with a `ConfigError` naming the key and the section. A different engram quant therefore needs its own model config.

#### Scenario: Preset swaps the engram
- **WHEN** a config has top-level `shard` and `[presets.x]` sets `shard`
- **THEN** loading it raises a `ConfigError` naming `shard` and `presets.x`

#### Scenario: shard only in settings
- **WHEN** a config has `model` at the top level and `shard` in `[settings]`
- **THEN** loading it raises a `ConfigError` saying `shard` belongs at the top level

#### Scenario: Same key in two places
- **WHEN** a config has top-level `jinja = true` and `[settings] jinja = true`
- **THEN** loading it raises a `ConfigError` naming `jinja` and `settings`

### Requirement: Home-relative paths are expanded
llamactl SHALL expand a leading `~/` to the home folder of the user running llamactl in every string value of a model config: top-level, `[settings]`, backends and presets. It SHALL expand each list element and each comma-separated element of a string. llama-server receives values without a shell, and llama.cpp does not expand `~` for `-m` or `--shard`.

#### Scenario: Model path
- **WHEN** a config has `model = "~/LLM/a.gguf"` and the home folder is `/home/u`
- **THEN** the resolved `model` and the argv use `/home/u/LLM/a.gguf`

#### Scenario: Comma-separated shards
- **WHEN** a config has `shard = "~/e/a.gguf_file,~/e/b.gguf_file"` and the home folder is `/home/u`
- **THEN** the argv contains `--shard /home/u/e/a.gguf_file,/home/u/e/b.gguf_file`

#### Scenario: Other values untouched
- **WHEN** `[settings]` has `override_tensor = "per_layer_token_embd=CPU"`
- **THEN** the value reaches the argv unchanged

### Requirement: Local model files must exist
After `~/` expansion, `model` and every `shard` path (string, comma-separated string, or list) SHALL be absolute and SHALL name an existing file. Otherwise the config SHALL fail to load with a `ConfigError` naming the key and the path.

#### Scenario: Relative path
- **WHEN** a config has `model = "LLM/a.gguf"`
- **THEN** loading it raises a `ConfigError` saying `model` must be an absolute path

#### Scenario: Missing engram
- **WHEN** a config has `shard = "/e/missing.gguf_file"` and that file does not exist
- **THEN** loading it raises a `ConfigError` naming `shard` and `/e/missing.gguf_file`

### Requirement: Split completeness is left to llama.cpp
llamactl SHALL NOT require the other split files of a split `model` to exist. With an engram, one split may be absent on purpose: when an extra shard holds only `per_layer_token_embd.weight`, llama.cpp skips one missing split ("GGUF split %s not found, assuming it only holds the per-layer embedding table") and rejects anything else ("incomplete model: %zu split(s) skipped").

#### Scenario: Engram replaces the embedding split
- **WHEN** `model` names an existing `X-00001-of-00002.gguf`, `X-00002-of-00002.gguf` does not exist, and `shard` names an existing engram file
- **THEN** the config loads and the argv contains `--model` and `--shard` with those paths

### Requirement: Container mounts for local model files
When a config sets `model` or `shard`, a container launch (`run.py --container` and `llamactl.core.lifecycle.launch_container`) SHALL bind-mount the folder of each such file read-only at the same path (`-v DIR:DIR:ro`), once per distinct folder, besides the cache mounts. The server argv SHALL equal the native one. An `hf` config without `shard` SHALL get no extra mounts.

#### Scenario: Model and engram in two folders
- **WHEN** `model = "/m/q4/a.gguf"` and `shard = "/m/engram/e.gguf_file"` launch in a container
- **THEN** the command mounts `/m/q4:/m/q4:ro` and `/m/engram:/m/engram:ro`, and the argv names both paths unchanged

#### Scenario: Shared folder mounted once
- **WHEN** `model` and `shard` are both in `/m/x/`
- **THEN** the command mounts `/m/x:/m/x:ro` exactly once

### Requirement: find leaves fixed keys alone
Before planning or launching anything, `llamactl find` SHALL refuse with an error naming the key when a key it would tune (`ctx_size`, `n_cpu_moe` for MoE models, the KV cache types with `--cache`, the slot keys with `--slots`) is set at the top level. Top-level keys are fixed for the model id, and `--write` would add a second copy in `[settings]` that fails to load.

#### Scenario: Tuned key fixed at the top level
- **WHEN** a MoE config sets `n_cpu_moe = 30` at the top level and `find --write` runs
- **THEN** it exits with an error naming `n_cpu_moe` before any launch, and the model TOML is unchanged

#### Scenario: Untuned fixed key
- **WHEN** a config sets `jinja = true` at the top level and `find --write` runs
- **THEN** `find` runs, writes its tuned keys to `[settings]`, and the config still loads

## MODIFIED Requirements

### Requirement: Local model resolution
When a config sets `model`, the local GGUF SHALL be that path. When it sets `hf`, `llamactl.core.gguf.resolve_gguf_path` SHALL resolve the `org/repo:QUANT` spec to a local file without network access, SHALL reject specs containing path traversal or glob metacharacters, SHALL never pick an `mmproj` file, SHALL return the first shard of a split model, and SHALL return `None` instead of guessing when several models share the quant.

#### Scenario: Split model
- WHEN a snapshot holds `Big-UD-Q5_K_XL-00001-of-00003.gguf` through `-00003-of-00003.gguf`
- THEN the resolved path is the `-00001-of-00003` shard

#### Scenario: Local path model skips the cache lookup
- **WHEN** a config sets `model = "/m/a.gguf"` and `plan` reads the model facts
- **THEN** it reads `/m/a.gguf` and does not search the llama.cpp or HF caches

### Requirement: Projection via llama-fit-params
`llamactl.core.project` SHALL run `llama-fit-params -m <gguf> [--shard <paths>] <memory settings> -fit off -lv 4`, passing the config's top-level `shard` unchanged and otherwise only memory-relevant settings. It SHALL parse the first GPU row and the Host row of its memory breakdown into model/context/compute/host MiB, and memoise identical calls.

#### Scenario: Smallest n_cpu_moe
- WHEN projected GPU memory falls monotonically with `n_cpu_moe` and a budget is given
- THEN `min_n_cpu_moe` returns the smallest value whose projection fits, using a bisection rather than a linear walk

#### Scenario: Engram reaches the projection
- **WHEN** a config has `model = "/m/a.gguf"` and `shard = "/e/ple.gguf_file"`
- **THEN** the llama-fit-params command contains `-m /m/a.gguf --shard /e/ple.gguf_file`

### Requirement: Bench engine selection
`llamactl bench` SHALL accept `--engine auto|server|llama-bench` (default `auto`). `auto` SHALL choose `server` when the resolved settings set `spec_type` to anything but `none`, or set `model_draft`, or the config sets `shard`, and `llama-bench` otherwise. `--engine llama-bench` with `shard` SHALL fail before launch, because llama-bench has no `--shard` flag. `find` SHALL time its winner with the same choice. The output header and the saved result SHALL name the engine used.

#### Scenario: MTP model defaults to the server engine
- WHEN `bench` runs without `--engine` on settings with `spec_type = "draft-mtp"`
- THEN the server engine is used and the header and `-bench.json` record `engine: server`

#### Scenario: Plain model keeps llama-bench
- WHEN `bench` runs without `--engine` on settings without `spec_type` or `model_draft`
- THEN llama-bench is used, as before

#### Scenario: Old results without an engine
- WHEN a saved `-bench.json` has no `engine` field
- THEN it is read as `engine: llama-bench`

#### Scenario: Engram model defaults to the server engine
- **WHEN** `bench` runs without `--engine` on a config with `shard`
- **THEN** the server engine is used

#### Scenario: llama-bench refused for an engram model
- **WHEN** `bench --engine llama-bench` runs on a config with `shard`
- **THEN** it exits with an error naming `--shard` before launching anything

#### Scenario: find times an engram winner through the server
- **WHEN** `find` reaches its speed step on a config with `model` and `shard`
- **THEN** it uses the server engine and records `bench_engine: server`

### Requirement: Results store
`plan`, `sweep` and `bench` SHALL write `results/<model>/<UTC timestamp>-<kind>.json` unless `--no-save` is given, containing the resolved settings, the results, and evidence of what was measured: llama.cpp build and commit, GPU targets, kernel, ROCm version, GPU memory in use before the run, and `model_files`, the resolved path and byte size of the model file and of each shard. Two results in the same second SHALL NOT overwrite each other.

#### Scenario: Saved plan carries evidence
- WHEN `plan` completes without `--no-save`
- THEN a `-plan.json` file exists for the model containing `environment`, `gpu_before`, `settings` and `rows`

#### Scenario: Model files recorded
- **WHEN** `plan` completes on a config with `model = "/m/a.gguf"` and `shard = "/e/ple.gguf_file"`
- **THEN** the saved result's `model_files` lists both paths with their byte sizes
