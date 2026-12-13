# Tasks

Each group is one commit. Every task ends with `python -m pytest -q` and
`pyright` passing (0 errors). Save long output with `tee` and never truncate it.
Tasks that launch a model need `python -m llamactl machine` to show an idle GPU
and the user's approval first.

## 1. Host readers and the RAM budget (`core/hostmem.py`, `core/config.py`, `machine`, `results`)

- [x] 1.1 Create `core/hostmem.py` with the `/proc/meminfo` reader (`MemTotal`, `MemAvailable`, `SwapTotal`) and `host_budget_gib(meminfo, reserve_gib)`, each reader taking a root path (design D1). Verify the scenario "Budget follows available RAM" in a new `tests/llamactl/test_hostmem.py` with a fake `/proc` tree. Then run `python -m pytest -q` and `pyright`.
- [x] 1.2 Add `ram_reserve_gb` (default 4.0) and `stream_gb` (default 3.0) to `GlobalConfig`, validated as positive numbers like `reserve_gb`, and document both in `configs/llamactl.toml` (design D10). Verify the scenarios "Invalid reserve" and "Invalid stream threshold" in `test_config.py`. Then run `python -m pytest -q` and `pyright`.
- [x] 1.3 Add `--ram-budget` beside `--budget` in `cli_common.py`, and extend the budget object with the host budget and reserve. `llamactl machine` prints RAM total, `MemAvailable` and the host budget. Verify the scenario "Fixed host budget" in `test_cli_common.py`, and the machine output in `test_machine.py`. Then run `python -m pytest -q` and `pyright`.
- [x] 1.4 `results.evidence()` records `host_before` (meminfo), `ram_reserve_gb` and `stream_gb`. Add a loader helper that reads missing host fields as `host_absent: "not recorded"`, like `bench_engine()`. Verify the scenario "Old results without host evidence" in `test_results.py`. Then run `python -m pytest -q` and `pyright`.

## 2. Plan: host split, RAM check, MoE-cache margin (`core/project.py`, `plan_cli.py`)

- [x] 2.1 Parse the Host row into `host_model`, `host_context` and `host_compute`, and add `host_split(p, settings, shard_bytes)` with the table in design D7 (the shard is subtracted from the Host model column). Verify the scenarios "mmap weights are streamed", "Pinned weights are resident" and "Engram is streamed" in `test_project.py`, using the b13111 Host row `38824 = 38615 + 0 + 209` and a 21760487616-byte shard. Then run `python -m pytest -q` and `pyright`.
- [x] 2.2 `plan` prints resident and streamed host memory per row, marks a row `ram-over` when resident exceeds the host budget, and never suggests a `ram-over` row. Verify the scenario "Pinned weights do not fit RAM" in `test_plan_cli.py`. Then run `python -m pytest -q` and `pyright`.
- [x] 2.3 Add the MoE-cache margin (`moe_cache_mib` MiB when > 0) to `unprojected()` and to the plan's margins; `--extra` still replaces all margins. Verify the scenarios "MoE cache margin" and "No MoE cache" in `test_plan_cli.py`, and that "MTP margin changes the answer" still passes. Then run `python -m pytest -q` and `pyright`.
- [x] 2.4 Document the host columns and the MoE-cache margin in the `plan` section of `docs/tuning-guide.md`, and in the `plan` line of `AGENTS.md`. Verify by reading both back.

## 3. The measured VRAM gap (design D8; needs a launch)

- [x] 3.1 With the user's approval, launch `qwen4-35b-a3b-ple` with `n_cpu_moe = 35`, `ctx_size = 130048`, `load_mode = "mmap"` (as in the probe; `[backends.rocm]` sets `"none"`) and `verbosity = 4` on b13111, and save the load log with `tee` under `results/qwen4-35b-a3b-ple/` (force-add it). List each ROCm0 buffer line (model, KV, RS, compute, MTP draft context) next to the fit-params breakdown (model 5134, context 1754, compute 2080 MiB) and the 0.75 GiB MTP margin. Write the itemized gap and the chosen fix into design D8, with the commands that re-derive it. Verify that the items explain the measured VRAM after load within 0.2 GiB (the 10.95 GiB peak includes growth during requests; see D8).
- [x] 3.2 Apply the D8 fix in `core/project.py`: either pass the missing flag through `MEMORY_KEYS`, or replace the fixed margin with one computed from the load-log item. Verify with a unit test in `test_project.py` for the changed argv or margin. Then, with the user's approval, run `python -m llamactl plan qwen4-35b-a3b-ple --no-save` with the same settings and check the scenario "Engram config is not under-projected" (at least 10.95 GiB). Then run `python -m pytest -q` and `pyright`.

## 4. Scoped launches (`core/lifecycle.py`, `core/hostmem.py`)

- [x] 4.1 Add `ScopeSpec` (unit name, optional `MemoryMax`) and the scope availability check (`systemd-run` on PATH, `memory` in the user manager's `cgroup.controllers`) to `core/hostmem.py` (design D2). Verify the scenario "No memory controller" for the check in `test_hostmem.py` with a fake cgroup tree. Then run `python -m pytest -q` and `pyright`.
- [x] 4.2 `launch_native` takes `scope: ScopeSpec | None`. With a scope, it prefixes `systemd-run --user --scope -q --collect --unit <unit>`, adding `-p MemoryMax=<cap> -p MemorySwapMax=0` when a cap is set. Without one, the command is unchanged, so `run.py` is unaffected. Verify in `test_lifecycle.py` with a recording spawner: the argv with and without a cap, the unchanged argv for `scope=None`, and a unit name that differs between two launches. Then run `python -m pytest -q` and `pyright`.
- [x] 4.3 Add `cgroup_of(pid)`, which polls `/proc/<pid>/cgroup` until it names the unit and gives up after 5 s with `scope not joined`. Verify both outcomes in `test_hostmem.py` with a fake `/proc` and a fake clock. Then run `python -m pytest -q` and `pyright`.

## 5. Host evidence in sweeps (`core/hostmem.py`, `core/sweep.py`)

- [x] 5.1 Add `HostMonitor` to `core/hostmem.py`: a sampling thread (0.5 s, largest `anon + shmem` and largest `file` from `memory.stat`), `mark()` / `since_mark()` for `read_bytes`, `majflt` and `workingset_refault_file`, and `final()` for `memory.peak` and `memory.events` (design D3, D4). Make the sampler injectable so tests run without a thread. Verify the scenario "Resident memory from the cgroup" in `test_hostmem.py`. Then run `python -m pytest -q` and `pyright`.
- [x] 5.2 Add `host` to `SweepEnv` (`make_env`: scoped native launches return a `HostMonitor`; containers and unscoped launches return none with a reason). `ArmResult` gains `host` and `host_absent`. Load reads span launch to `/health` ready; speed and fill requests each get their own delta, and concurrent batches divide by N. Verify the scenarios "Reads per measured request", "No memory controller" and "Container launch" in `test_sweep.py` with a fake env. Then run `python -m pytest -q` and `pyright`.
- [x] 5.3 Add `host_budget_gib`, `stream_gib` and `allow_streaming` to `SweepOptions`. Extend `classify` to the order in design D5 (`ram-over` and `streaming` after `over`, before `tight`), skipping both for arms without host evidence. Verify the scenarios "Verdict order with host verdicts", "Capped arm streams" and "Engram reads with free RAM" in `test_sweep.py`. Then run `python -m pytest -q` and `pyright`.
- [x] 5.4 `arm_dicts` and the sweep table show the host evidence (resident GiB, read GB per request) and the reason when it is absent. Verify the scenario "Sweep result carries host evidence" in `test_results.py` or `test_sweep.py`. Then run `python -m pytest -q` and `pyright`.
- [x] 5.5 Document the host columns and the `ram-over` and `streaming` verdicts in `docs/tuning-guide.md`, next to `spill?`. Verify by reading the section back.

## 6. RAM cap axis and cold page cache (`sweep_cli.py`, `core/sweep.py`, `core/hostmem.py`)

- [x] 6.1 `Arm` gains `ram_cap_gib`, and `SweepEnv.launch` takes it (design D6). `sweep ctx|moe|fit` accept `--ram-cap GIB...`, build arms × caps labelled ` cap<N>G`, and fail before any launch when the memory controller is missing. An arm with `oom_kill` > 0 in `memory.events` is `fail` with the cap in its error. Verify the scenarios "Two caps", "Killed by the cap" and "Cap without a memory controller" in `test_sweep.py`. Then run `python -m pytest -q` and `pyright`.
- [x] 6.2 Add the page-cache drop (`posix_fadvise` `POSIX_FADV_DONTNEED`) and the `fincore --bytes --noheadings --output RES` read to `core/hostmem.py`, with `null` when `fincore` is missing (design D9). `sweep --cold` drops the model file, shards and `model_draft` before every launch; every sweep result records `page_cache` and the cached bytes per file. Verify the scenarios "Cold launch" and "Warm by default" in `test_sweep.py` with fake drop and fincore runners. Then run `python -m pytest -q` and `pyright`.
- [x] 6.3 Update the `sweep` line in `AGENTS.md` (`--ram-cap`, `--cold`) and the sweep section of `docs/tuning-guide.md`. Verify by reading both back.

## 7. Host evidence in bench (`core/serverbench.py`, `bench_cli.py`)

- [x] 7.1 The server engine marks before each measure request and records resident memory and read bytes per row. A row whose request reads more than `stream_gb` is marked `streaming`. Verify the scenario "Streaming depth" in `test_serverbench.py` with a fake host monitor. Then run `python -m pytest -q` and `pyright`.
- [x] 7.2 `bench --cold` drops the model files before each launch, and the `-bench.json` records `page_cache` and the cached bytes per file. Verify in `test_bench_cli.py` with fake drop and fincore runners. Then run `python -m pytest -q` and `pyright`.
- [x] 7.3 Update the `bench` line in `AGENTS.md`. Verify by reading it back.

## 8. Find respects host RAM (`core/find.py`, `find_cli.py`)

- [x] 8.1 `search_moe` and `search_dense` take a `stop(r)` predicate and return the arms tried so far when it fires. `good(r)` accepts `streaming` only with `allow_streaming` (design D11). Verify in `test_find.py` that a `ram-over` up-step ends the search with no winner. Then run `python -m pytest -q` and `pyright`.
- [x] 8.2 `find` accepts `--allow-streaming`, `--cold` and `--ram-budget`, and prints the host reason when it stops. With `load_mode = "none"`, it suggests `load_mode = "mmap"`. Verify the scenarios "Pinned weights do not fit" and "Streaming allowed" in `test_find_cli.py`. Then run `python -m pytest -q` and `pyright`.
- [x] 8.3 Update the `find` line in `AGENTS.md`. Verify by reading it back.

## 9. Config guidance (docs; model TOMLs need approval)

- [x] 9.1 Document `load_mode = "mmap"` as the default for models with CPU-side weights, and `lazy_mode` with engram configs, in `docs/tuning-guide.md` and the `Key Parameters` of `AGENTS.md`. Cite the probe table in `proposal.md` (commit `4c716ca`). Verify by reading both back.
- [x] 9.2 With the user's approval, change `load_mode = "none"` to `"mmap"` in the model TOMLs that set it (`qwen3.5-9b-mtp`, `qwen3.6-35b-a3b-bartowski`, `qwen3.6-35b-a3b-mtp`, `qwen4-35b-a3b-mtp`, and `[backends.rocm]` in `qwen4-35b-a3b-ple`, which overrides its `[settings]` `load_mode = "mmap"` on ROCm). Verify that `python run.py --list` loads them all without an error, and that the resolved ROCm settings of `qwen4-35b-a3b-ple` have `load_mode = "mmap"`.

## 10. Integration on this machine (needs the user's go-ahead)

These runs need `qwen4-35b-a3b-ple` to resolve to `load_mode = "mmap"` on ROCm (task 9.2). Without that, a capped `load_mode = "none"` arm is killed by the cap instead of streaming.

- [x] 10.1 With the user's approval, run `python -m llamactl sweep moe qwen4-35b-a3b-ple --values 35 --ram-cap 16 8 --cold --fill 8 2>&1 | tee` a log file under `results/`. Verify that both arms record host evidence, the 16 GiB and 8 GiB arms read several GB per request, and both are `streaming`. Compare their speeds with the probe table in `proposal.md`. While an arm runs, check the scenario "Server runs in its own scope": `cat /proc/<server pid>/cgroup` names a `llamactl-qwen4-35b-a3b-ple-…` scope unit, and `systemctl --user list-units 'llamactl-*'` no longer lists it after the sweep.
- [x] 10.2 With the user's approval, check the `stream_gb` default (design, Risks): run one cold sweep arm of `qwen4-35b-a3b-ple` with free RAM and `--fill 80`. Verify that its fill request reads less than 3 GiB. If it reads more, report the value and propose a new default to the user before changing it. (Done 2026-12-13: it read 5.92 GB, all engram rows; the user chose a rule change instead of a new default, see design Risks.)
- [x] 10.3 Run `openspec validate storage-streaming --strict` and check that every spec scenario names a test or a step in this file.

## Workflow follow-up

- Archive the change once the user has reviewed it.
