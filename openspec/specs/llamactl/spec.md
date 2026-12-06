# llamactl Specification

## Purpose
`llamactl` finds llama.cpp settings that fit this machine and measures how fast they
run: an instant projection (`plan`) via `llama-fit-params`, measured sweeps (`sweep`)
with real launches, and machine facts (`machine`). `run.py` reuses its config and
argv mapping to start a found config.

## Requirements

### Requirement: Convention-based flag mapping
`llamactl.core.mapper.to_argv` SHALL convert settings keys to llama-server flags mechanically: snake_case keys become `--kebab-case` flags, `True` becomes a bare flag, `False`/`None` omit the flag, lists repeat the flag per element, and a small exceptions table maps single-dash flags (`cram` → `-cram`, `hf` → `-hf`); launcher-owned keys (`host`, `port`) are skipped.

#### Scenario: New upstream flag requires no code change
- WHEN a model config contains `some_new_flag = 5` and settings are mapped
- THEN the argv contains `--some-new-flag 5` with no change to llamactl source

#### Scenario: Boolean convention
- WHEN settings contain `no_mmproj = true` and `no_warmup = false`
- THEN argv contains `--no-mmproj` and contains no `--no-warmup`

### Requirement: Layered settings resolution
`llamactl.core.config.resolve_settings` SHALL merge `[settings]`, then the named preset, then the backend section, then explicit overrides (later layers win), and SHALL raise `ConfigError` naming the available presets when the requested preset does not exist.

#### Scenario: Backend overrides preset
- WHEN a preset sets `cache_type_k = "f16"` and `[backends.rocm]` sets `cache_type_k = "q8_0"`
- THEN resolving with that preset and backend `rocm` yields `cache_type_k = "q8_0"`

#### Scenario: Unknown preset fails fast
- WHEN resolving with preset name `thinking-budgted` (typo)
- THEN a `ConfigError` is raised listing the model's available presets

### Requirement: TOML model config store
`llamactl.core.config.load_all` SHALL load every `configs/models/*.toml`, and SHALL isolate per-file failures: an unparseable or invalid file is reported as an error entry while remaining models load normally.

#### Scenario: One bad file does not break the store
- WHEN `configs/models/` contains one valid model file and one file with a TOML syntax error
- THEN `load_all` returns the valid model plus an error entry naming the bad path

### Requirement: Live reserve-based budget
The model VRAM budget SHALL be `total VRAM - VRAM in use now - reserve_gb`, read from amdgpu sysfs at the time of the command; `--budget` SHALL override it with a fixed value. A global config containing the removed `vram_budget_gb` key SHALL raise a `ConfigError` that names `reserve_gb`.

#### Scenario: Budget follows current usage
- WHEN the GPU has 12.0 GiB total, 1.0 GiB in use and `reserve_gb = 1.5`
- THEN the budget is 9.5 GiB

### Requirement: Local model resolution
`llamactl.core.gguf.resolve_gguf_path` SHALL resolve an `org/repo:QUANT` spec to a local file without network access, SHALL reject specs containing path traversal or glob metacharacters, SHALL never pick an `mmproj` file, SHALL return the first shard of a split model, and SHALL return `None` instead of guessing when several models share the quant.

#### Scenario: Split model
- WHEN a snapshot holds `Big-UD-Q5_K_XL-00001-of-00003.gguf` through `-00003-of-00003.gguf`
- THEN the resolved path is the `-00001-of-00003` shard

### Requirement: Projection via llama-fit-params
`llamactl.core.project` SHALL run `llama-fit-params -m <gguf> <memory settings> -fit off -lv 4`, pass only memory-relevant settings, parse the first GPU row and the Host row of its memory breakdown into model/context/compute/host MiB, and memoise identical calls.

#### Scenario: Smallest n_cpu_moe
- WHEN projected GPU memory falls monotonically with `n_cpu_moe` and a budget is given
- THEN `min_n_cpu_moe` returns the smallest value whose projection fits, using a bisection rather than a linear walk

### Requirement: Plan reports margins for unprojected memory
`llamactl plan` SHALL add and print a margin for memory `llama-fit-params` cannot project: a speculative/MTP draft context when `spec_type` or `model_draft` is set, and a vision projector when one is present and `no_mmproj` is not set; `--extra` SHALL replace the margins.

#### Scenario: MTP margin changes the answer
- WHEN the same MoE model is planned with and without `spec_type = "draft-mtp"`
- THEN the plan with MTP prints the margin and suggests an equal or larger `n_cpu_moe`

### Requirement: Measured sweeps
`llamactl sweep` SHALL, for each arm, launch llama-server with the resolved settings plus the arm's override, wait for `/health`, record the server's own VRAM and GTT, the context granted by `/props`, the projection, and one request's prefill and generation speed, and SHALL always stop the server. It SHALL refuse to start when anything already answers on the port, and SHALL classify each arm as `ok`, `tight`, `over`, `spill?`, `clamped`, `fit-failed` or `fail`.

#### Scenario: Server dies during load
- WHEN the server process exits before `/health` reports ready
- THEN the arm is `fail`, the error contains the tail of the server log, and the server is stopped

### Requirement: Fill measurement
With `--fill PCT`, each loaded arm SHALL send a prompt sized with the server's `/tokenize` to about PCT% of the granted context (below it by the generation budget and a safety margin), and SHALL record the processed prompt tokens, prefill and generation speed, and the server's VRAM and GTT afterwards. GTT growth during the fill SHALL count toward `spill?`, and fill-time VRAM SHALL count against the budget.

#### Scenario: Spill only visible after filling
- WHEN GTT is flat after load but grows by more than 0.25 GiB after the fill
- THEN the arm's verdict is `spill?`

### Requirement: Speed at context depths via llama-bench
`llamactl bench` SHALL run `llama-bench` with the model's placement, KV and batch settings mapped to llama-bench flags, at the requested depths, SHALL accept several `n_cpu_moe` or KV values in one run, SHALL stream one row per test from `-o jsonl`, and SHALL state when settings it cannot express (speculative decoding) are present.

#### Scenario: Compare offload values in one run
- WHEN `bench` is given `--n-cpu-moe 30 33`
- THEN llama-bench is invoked once with `-ncmoe 30,33` and the summary has a line per value and depth

### Requirement: Results store
`plan`, `sweep` and `bench` SHALL write `results/<model>/<UTC timestamp>-<kind>.json` unless `--no-save` is given, containing the resolved settings, the results, and evidence of what was measured: llama.cpp build and commit, GPU targets, kernel, ROCm version and GPU memory in use before the run. Two results in the same second SHALL NOT overwrite each other.

#### Scenario: Saved plan carries evidence
- WHEN `plan` completes without `--no-save`
- THEN a `-plan.json` file exists for the model containing `environment`, `gpu_before`, `settings` and `rows`

### Requirement: One-shot find
`llamactl find` SHALL take its candidate from the projection (MoE: smallest `n_cpu_moe` for the target context; dense: largest context), SHALL confirm with real launches stepping one setting at a time from the candidate until the best setting whose verdict is `ok` (MoE: try fewer CPU layers after an `ok`, more after a failure; dense: step the context down), SHALL time the winner with llama-bench unless disabled, and with `--write` SHALL store the tuned keys in the model TOML, preserving comments, in `[backends.<backend>]` when that section already sets the key and in `[settings]` otherwise.

#### Scenario: Projection was optimistic
- WHEN the projected `n_cpu_moe` measures `over` and one more CPU layer measures `ok`
- THEN `find` reports the larger value as the winner and `--write` stores it

### Requirement: Registered builds for A/B
`llamactl build REF` SHALL build another llama.cpp revision and register it; native targets SHALL be linked statically and provide `llama-server`, `llama-bench` and `llama-fit-params` from the same source. `--build SPEC` on `sweep`, `find` and `bench` SHALL resolve a registered build by build tag, sha prefix, requested ref or image tag, and SHALL fail with a listing when the spec is ambiguous.

#### Scenario: Native build tools
- WHEN a native build is registered and `find --build b13100` runs
- THEN the server, the projection and the bench step all use binaries from that build

### Requirement: Native ROCm GPU-target handling
Native ROCm launches SHALL set `HSA_OVERRIDE_GFX_VERSION=10.3.0` only when the binary and its linked `libggml-hip` contain no gfx1031 code, and SHALL leave an override already present in the environment untouched.

#### Scenario: gfx1031-only build
- WHEN the native build embeds `amdgcn-amd-amdhsa--gfx1031`
- THEN no override is added to the launch environment

### Requirement: Artifact registry persistence
`llamactl.core.registry` SHALL persist build artifacts (target, requested ref, resolved sha, build number, timestamp, image tag or binary path) to `state/registry.toml`, SHALL load an empty list when the file is absent, and SHALL replace an existing entry on `(target, sha)` collision rather than duplicating it.

#### Scenario: Round-trip
- WHEN two artifacts are added and saved, and the file is loaded again
- THEN the loaded artifacts equal the saved ones field-for-field
