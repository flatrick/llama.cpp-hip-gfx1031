# Design

## Context

See `proposal.md` for the motivation and `specs/llamactl/spec.md` for the
requirements.

**Current state:**
- **Model identity.** `ModelConfig.hf: str` is the only model identity.
- **Launch argv.** `core/mapper.server_argv_groups(hf, settings, host, port)`
  prepends `-hf` to the argv. Its callers are `run.py` (native and container
  groups, `--script`) and `core/lifecycle.py`.
- **Local file.** `cli_common.local_model` calls `resolve_gguf_path(model.hf)`.
  `plan`, `sweep`, `find` and `bench` use the result for `model_facts` and the
  `Projector`.
- **Projection.** `Projector.project` builds `[fit-params, -m, gguf,
  *projection_argv(settings), -fit off -lv 4]`. `projection_argv` keeps only
  `MEMORY_KEYS`.
- **Bench engine.** `--engine auto` reads only the resolved settings, through
  `bench.unbenched` / `NOT_BENCHED`.
- **Container mounts.** Two places build the container command and mount only
  the two caches: `lifecycle.launch_container` and `run.py container_groups`.
- **TOML writes.** `config_edit` (`find --write`) edits the TOML text with
  tomlkit and never sees the parsed `ModelConfig`.

**Validated against:**
- **Source read:** `llama.cpp-src` submodule `7f6ead10d` (2026-12-06):
  - `common/arg.cpp:3052` (`--ple`, `--shard`)
  - `src/llama-model-loader.cpp` (skipping the per-layer embedding split)
  - `tools/server/server-tools.cpp:136` (`expand_home`, used only for tool
    paths)
- **Native binary:** b13111 (`218c576c89`). Its `llama-server --help` lists
  `--ple, --shard FNAME,...`.
- **Verified 2026-12-13 on b13111:** the loader skips the missing split when an
  engram is given. Re-derive with the `qwen4-35b-a3b-dld` config (`model` =
  `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` with `-00002` absent, `shard` =
  `Qwen4-35B-A3B-engram-Q8_0.gguf_file`, 21760487616 bytes):
  `python run.py --model qwen4-35b-a3b-dld --set load_mode=mmap --set verbosity=4
  --ctx-size 16384 --n-cpu-moe 41`. The log prints "GGUF split …-00002-of-00002.gguf
  not found, assuming it only holds the per-layer embedding table" and "appended
  extra GGUF shard … (declared split numbering ignored)", and `/props` answers.
  The same `llama-fit-params -m <split 1>` call without `--shard` fails with
  "failed to load GGUF split …-00002-of-00002.gguf", so the skip needs the shard.

## Goals / Non-Goals

**Goals:**
- One place decides the model's identity: the fixed top-level keys. Every
  consumer reads them from `ModelConfig`: argv, the local file lookup,
  projection, bench engine choice, container mounts and results.
- All config errors appear at load time, through the existing `ConfigError`
  and `load_all` error entries.

**Non-Goals:**
- `config_edit.new_model_doc` keeps creating `hf` configs only. Nothing in
  `llamactl` calls it; only its test does.
- `model_facts` keeps reading only the main file. Engram tensors live outside
  VRAM (`override_tensor = "per_layer_token_embd=CPU"`), and the facts it
  reports (layers, experts, MTP) come from the main file.
- No check of split siblings or the engram's contents. llama.cpp does that
  (see the spec).
- The stale-snapshot pick in `resolve_gguf_path` (see the proposal, Out of
  scope).

## Decisions

### D1. `ModelConfig.fixed` replaces `ModelConfig.hf`

`ModelConfig` gains `fixed: dict[str, Any]`, the top-level scalar keys except
`name`, with `~/` expanded. It also gains read-only helpers:
- `model_path: Path | None`
- `hf: str | None`
- `shards: list[Path]`, which splits a comma-separated string or reads a list

`server_argv_groups(fixed, settings, host, port)` becomes
`argv_groups(fixed) + argv_groups(settings) + host/port`. The existing
`hf` → `-hf` exception still applies.

- **Alternative: merge the top-level keys into `[settings]` as the lowest
  merge layer.** Rejected. The fixed-key rule would then need its own tracking.
  `resolve_settings` output, which results save as `settings`, would also mix
  identity keys with tuning keys.
- **Alternative: add separate `model`/`shard` fields beside `hf`.** Rejected.
  It needs a code change for each new identity flag, which is the opposite of
  the mapper's no-allowlist convention.

### D2. All validation in `_build_model_config`, after expansion

The order is:
1. Parse the TOML.
2. Expand `~/` in every string value, recursively.
3. Split the scalar top-level keys into `fixed`.
4. Check the model-source rule.
5. Check fixed-key collisions across `settings`, backends and presets.
6. Check that `shard` is set only at the top level.
7. Check that the paths are absolute and the files exist.

Each check raises `ConfigError` naming the key and the section. This keeps the
`load_all` isolation (one bad file is one error entry) with no new mechanism.

**Trade-off (accepted by the user):** a config whose files are missing shows as
an error in every command, including `run.py --list`.

### D3. `~/` expansion is a pure function in `config.py`

`expand_home(value)` works like this:
- It recurses into dicts and lists.
- For a string, it splits on `,`.
- It replaces a leading `~/` in each element with `Path.home()`, then joins the
  elements again.

`~user/` and a `~` that is not at the start of an element stay unchanged. The
function applies to the parsed data only. The TOML on disk keeps `~`, because
`config_edit` works on the tomlkit document.

**Alternative: expand only known path keys.** Rejected. It needs an allowlist,
and the user chose the generic rule.

### D4. One function for the local files

`cli_common.model_gguf(ctx)` returns `model.model_path` when it is set.
Otherwise it calls `resolve_gguf_path(model.hf)` and raises `CliError` when the
model is not in the caches. `local_model` reads the model facts from that file.

`model_files(ctx, main=None)` returns the main file plus `model.shards`, each as
`{"path", "bytes"}`, for the results store. Callers pass the file `local_model`
already found as `main`, so the caches are not searched twice. Without `main`,
it calls `model_gguf`; if that fails, the main entry is `{"path": None,
"bytes": None}` instead of an error, because `sweep` keeps running when an
`hf` model is not in the caches (it only drops the projection column) and must
still save its result. Container mounts do not use `model_files`; they read
`model.model_path` and `model.shards` directly (D8).

### D5. Projector takes the shard paths

`Projector(binary, gguf, shards=..., ...)` adds `--shard <comma-joined>` after
`-m <gguf>`. `projection_argv` and `MEMORY_KEYS` stay unchanged: shards are
identity, not a memory setting. Memoisation is per `Projector` instance, and
one instance serves one model, so the memo key needs no change.

### D6. The bench engine choice takes the config

The engine choice also checks `model.shards`. `--engine llama-bench` with
shards raises a `CliError` before launch, naming `--shard`. `NOT_BENCHED`
stays settings-only, because `shard` is no longer a setting.

### D7. `results.save` requires `model_files`

`save(..., model_files=...)` becomes a required keyword-only argument and is
written into the document. pyright then flags every call site that is missing
it: plan, sweep, find, and both bench engines.

**Alternative: an evidence hook that reads the files itself.** Rejected.
`results` would then depend on config and resolver code.

### D8. One mount helper for both container paths

`lifecycle.model_mounts(model) -> list[list[str]]` returns
`["-v", f"{d}:{d}:ro"]` for each distinct parent folder of `model_path` and of
each shard, in sorted order. Both `launch_container` and `run.py
container_groups` call it after the cache mounts.

## Risks / Trade-offs

- **The PLE skip depends on the llama.cpp build.** Verified on b13111 (see
  Context); an older build without it fails with the loader's split error,
  and llamactl's behaviour stays correct.
- **A rewritten argv order could change existing launches.** → For `hf`
  configs, `fixed` is `{hf: ...}` and gives the same `-hf X` first group as
  today. A unit test pins the argv of an existing config before and after the
  change.
- **The comma split in `expand_home` touches every string.** → Only an element
  that starts with `~/` changes. The spec scenario "Other values untouched"
  pins this.
- **The uncommitted `qwen4-35b-a3b-mtp.toml` stops loading** (`shard` in
  `[settings]` with `hf`). → This is intended. The error message tells the
  user to move `shard` to the top level and use `model`.
- **`Path.home()` follows `$HOME`.** Under `sudo` without `-H`, `$HOME` may
  belong to another user. → Accepted. Running llamactl with sudo is not a
  supported workflow.

## Migration Plan

1. The six committed configs need no edit: each has only `name` and `hf` at
   the top level, and none sets `shard` in its committed version.
2. Edit `qwen4-35b-a3b-dld.toml` by hand: move `shard` from `[settings]` to the
   top level.
3. Edit or delete `qwen4-35b-a3b-mtp.toml`'s `shard` line by hand. Both files
   are the user's uncommitted work.
4. Rollback: revert the commits. Configs without `model` or `shard` load the
   same way under the old code.
