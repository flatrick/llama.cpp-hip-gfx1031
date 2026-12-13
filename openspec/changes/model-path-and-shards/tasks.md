# Tasks

Each group is one commit. Every task ends with `python -m pytest -q` and
`pyright` passing (0 errors). Save long output with `tee` and never truncate it.

## 1. Home-folder expansion (`core/config.py`)

- [ ] 1.1 Add `expand_home(value)` to `core/config.py` (design D3). It recurses into dicts and lists, splits strings on `,`, and replaces a leading `~/` in each element with `Path.home()`. Verify with tests in `tests/llamactl/test_config.py`, using a monkeypatched home: model path, comma-separated shards, list elements, `override_tensor = "per_layer_token_embd=CPU"` unchanged, and `~user/` and a `~` in mid-element unchanged. Then run `python -m pytest -q` and `pyright`.

## 2. Top-level keys become flags (`core/config.py`, `core/mapper.py`, callers)

- [ ] 2.1 Before any change, add a test in `tests/llamactl/test_mapper.py` that pins the current full argv of a `hf` config with settings. Verify it passes on the old code.
- [ ] 2.2 Replace `ModelConfig.hf` with `fixed: dict[str, Any]`: the top-level scalar keys except `name`, with tables left as structure. Add the helpers `model_path`, `hf` and `shards` (design D1). The `hf` helper returns `str | None`, so update `cli_common.local_model` and its error message in the same task to handle `None`. Verify with `test_config.py` cases: an `hf` config, a `model` + `shard` config, and `shard` given as a string and as a list. Check that the existing `test_plan_cli.py` and `test_bench_cli.py` still pass. Then run `python -m pytest -q` and `pyright`.
- [ ] 2.3 Change `server_argv_groups` / `build_server_argv` to take `fixed`, and update `run.py`, `core/lifecycle.py` and `core/script.py` to pass `model.fixed`. Verify that the pinned argv test from 2.1 still passes unchanged, and that the spec scenarios "Local model path becomes --model", "hf keeps its single-dash flag" and "Engram shard at the top level" pass in `test_mapper.py`. Then run `python -m pytest -q` and `pyright`.

## 3. Load-time validation (`core/config.py`, README)

- [ ] 3.1 In `_build_model_config`, apply `expand_home` to the parsed data, then check the rules in the order of design D2: one model source, `shard` only with `model`, no other source keys, no fixed key repeated in `settings`/backends/presets, `shard` only at the top level, and absolute existing paths for `model` and every shard. Verify each scenario under "One model source per config", "Top-level keys are fixed per model id" and "Local model files must exist" in `test_config.py`, using `tmp_path` files. Then run `python -m pytest -q` and `pyright`.
- [ ] 3.2 Add a `load_all` test: one valid config and one with neither `model` nor `hf` give one model and one error entry. Add a test for the scenario "Engram replaces the embedding split": `-00001-of-00002.gguf` exists, `-00002` is absent, and `shard` exists, so the config loads. Then run `python -m pytest -q` and `pyright`.
- [ ] 3.3 Document the config format in `README.md` (model config section near line 88): `model` or `hf`, top-level keys are fixed flags, `shard` only with `model` at the top level, `~/` expansion, and an engram example. Verify that the README example parses with `load_model` in a test, or by running `python -c` against a temporary copy of it.

## 4. Local files and projection (`cli_common.py`, `core/project.py`)

- [ ] 4.1 `local_model` returns `model.model_path` when it is set, without searching the caches. Add `model_files(ctx)`, which returns the path and byte size of the main file and each shard (design D4). Verify the scenario "Local path model skips the cache lookup" with a fake resolver that fails if it is called. Then run `python -m pytest -q` and `pyright`.
- [ ] 4.2 `Projector` takes `shards` and adds `--shard <comma-joined>` after `-m <gguf>`. `plan`, `sweep` and `find` pass `model.shards` (design D5). Verify the scenario "Engram reaches the projection" in `test_project.py` with a fake runner that records the command. Then run `python -m pytest -q` and `pyright`.

## 5. Bench engine (`core/bench.py`, `bench_cli.py`)

- [ ] 5.1 `--engine auto` picks `server` when `model.shards` is set. `--engine llama-bench` with shards raises a `CliError` naming `--shard` before launch (design D6). Update the `--engine` help text. Verify the scenarios "Engram model defaults to the server engine" and "llama-bench refused for an engram model" in `test_bench_cli.py`, and check that the existing engine scenarios still pass. Then run `python -m pytest -q` and `pyright`.

## 6. Results evidence (`core/results.py`, every save site)

- [ ] 6.1 `results.save` requires the keyword `model_files` and writes it into the document. Pass it from `plan_cli`, `sweep_cli`, `find_cli` and both bench engines (design D7). Verify the scenario "Model files recorded" in `test_results.py` and `test_plan_cli.py`. Use pyright to confirm that no call site is missing the argument. Then run `python -m pytest -q` and `pyright`.

## 7. Container mounts (`core/lifecycle.py`, `run.py`, AGENTS.md)

- [ ] 7.1 Add `lifecycle.model_mounts(model)`, which returns sorted, distinct `-v DIR:DIR:ro` groups. Call it from `launch_container` and from `run.py container_groups`, after the cache mounts (design D8). Verify the scenarios "Model and engram in two folders" and "Shared folder mounted once" in `test_lifecycle.py`, and that an `hf` config gets no extra mounts. Then run `python -m pytest -q` and `pyright`.
- [ ] 7.2 Update the `Configs:` line in `AGENTS.md` to say `model` (local path) or `hf`, with `shard` for engrams. Verify by reading the line back.

## 8. Integration on this machine (needs the user's go-ahead)

- [ ] 8.1 With the user's approval, edit the uncommitted `configs/models/qwen4-35b-a3b-dld.toml`: move `shard` to the top level. Verify that `python run.py --list` shows it without an error. Then report the expected load error for `qwen4-35b-a3b-mtp.toml` (`shard` in `[settings]` with `hf`) to the user. Do not edit that file without approval.
- [ ] 8.2 After `python -m llamactl machine` shows the GPU is idle, and with the user's approval, run `python -m llamactl plan qwen4-35b-a3b-dld --no-save 2>&1 | tee /tmp/plan-dld.log`. Verify that the fit-params command contains `--shard`, and that no "incomplete model" error appears.
- [ ] 8.3 With the user's approval, start `python run.py --model qwen4-35b-a3b-dld` on the native build b13111. Verify that the log contains "GGUF split ... not found, assuming it only holds the per-layer embedding table" (or "tensor 'per_layer_token_embd.weight' overridden by ...") and that `/props` answers. This confirms the design's one unverified assumption.

## Workflow follow-up

- Run `openspec validate model-path-and-shards --strict`, then archive the change once the user has reviewed it.
