# Proposal

## Why

Qwen4 engrams pair a VRAM quant with a higher-quant engram file on disk/SSD,
loaded with `--shard` / `--ple` (`common/arg.cpp:3052` in `llama.cpp-src`
`7f6ead10d`). The engram replaces the model's own per-layer embedding split,
so the model is given as a local path (`-m`) to its first split, with that
split left out. Model configs only accept `hf = "org/repo:QUANT"`. `~` in a path also never expands,
because llamactl starts llama-server without a shell. llama.cpp expands `~`
only for server tool paths (`expand_home` in `tools/server/server-tools.cpp`),
not for `-m` or `--shard`.

## What Changes

- **Top-level keys are flags.** Every top-level scalar key except `name` maps to
  a llama-server flag through the existing mapper and comes first in the argv.
  Top-level tables (`settings`, `backends`, `presets`, `images`) stay structure.
  **BREAKING:** an unknown top-level scalar was ignored before; now it becomes a flag.
- **Top-level keys are fixed for the model id.** `[settings]`, backends and presets
  cannot override them. A key at both the top level and in `[settings]` is a
  `ConfigError`. A different engram quant gets its own model file, so each
  `results/<id>/` folder stays tied to one set of weights.
- **Model source.** A config needs exactly one of `model` (local path, `--model`)
  or `hf` (`-hf`). Other sources (`hf_repo`, `hf_file`, `model_url`, `docker_repo`)
  are a `ConfigError`, because llamactl cannot find a local file for them.
  `shard` needs `model`; `hf` with `shard` is a `ConfigError` for now.
  `shard` is allowed only at the top level for now.
- **Path handling.** llamactl expands a leading `~/` in every string value,
  top-level and in `[settings]`, including each element of a list. `model` and
  every `shard` path must then be absolute and exist. `shard` may be a string
  with comma-separated paths or a list; llama.cpp accepts both
  ("comma separated; may be given more than once").
- **Split checks stay with llama.cpp.** llamactl does not check the other split
  files of a split `model`, because an engram layout leaves one out on purpose.
  If an extra shard holds only `per_layer_token_embd.weight`, the loader skips
  one missing split ("GGUF split %s not found, assuming it only holds the
  per-layer embedding table") and fails on anything else with "incomplete
  model: %zu split(s) skipped" (`src/llama-model-loader.cpp`, PR #31185).
  llama-fit-params uses the same loader, so `plan` and `find` catch a broken
  layout before any server starts.
- **Identity keys reach every tool.** `model`/`hf` and `shard` go to
  llama-server and llama-fit-params. Today `project.py` drops `shard`, because it
  is not in `MEMORY_KEYS`.
- **Bench engine.** llama-bench has no `--shard` flag. `--engine auto` picks the
  server engine when `shard` is set. `--engine llama-bench` with `shard` fails
  with a clear error.
- **Evidence.** Saved results record the resolved paths and byte sizes of the
  model file and each shard.
- **Container mode.** For a local `model`/`shard`, the container launch
  bind-mounts the folder of each file read-only (`:ro`) at the same path, once
  per distinct folder. The argv stays identical to the native launch, and an
  engram config can be compared across llama.cpp refs. llama.cpp only reads
  GGUF files, so read-only mounts are enough.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `llamactl`: modifies "Local model resolution" (`model` paths), "Projection
  via llama-fit-params" (`shard` passed), "Bench engine selection" (`shard`
  selects the server engine) and "Results store" (`model_files` evidence).
  Adds requirements for top-level keys as flags, one model source per config,
  fixed top-level keys, `~/` expansion, local file checks, split completeness
  left to llama.cpp, and read-only container mounts. "Convention-based flag
  mapping", "Layered settings resolution" and "TOML model config store" stay
  unchanged.

## Impact

- **Core modules:** `core/config.py` (load, validation, `~` expansion),
  `core/mapper.py` (top-level keys instead of the fixed `hf` argument),
  `core/gguf.py` / `cli_common.local_model` (path models), `core/project.py`
  (identity keys to fit-params), `core/bench.py` (llama-bench refusal),
  `core/lifecycle.py` (`launch_container` mounts), `run.py` (`container_groups`
  mounts), `core/script.py`, `core/results.py`, `config_edit.py`.
- **Subcommands:** `plan`, `sweep`, `find`, `bench` and `run.py` (native and
  `--script`).
- **Configs:** the uncommitted `qwen4-35b-a3b-ple.toml` moves `shard` to the top
  level. Its `model` points at `-00001-of-00002.gguf` of UD-Q4_K_XL with
  `-00002-of-00002.gguf` absent, which is the intended engram layout. The
  uncommitted `qwen4-35b-a3b-mtp.toml` combines `hf` with
  `shard = "~/.cache/..."` in `[settings]`. That config fails to load after
  this change: `shard` must be top-level and needs `model`.

## Out of scope

- **Stale-snapshot pick in `resolve_gguf_path`:** it returns the snapshot hash
  that sorts last, not `refs/main`. On this machine it returns the 5 Dec
  snapshot (`85a5118…`) of `unsloth/Qwen4-35B-A3B-GGUF`, while `refs/main` is
  `3260a77…`. This needs a separate change.
