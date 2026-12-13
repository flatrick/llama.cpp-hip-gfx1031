# Spec Delta

## MODIFIED Requirements

### Requirement: Measured sweeps
`llamactl sweep` SHALL, for each arm, launch llama-server with the resolved settings plus the arm's override, wait for `/health`, record the server's own VRAM and GTT, the context granted by `/props`, the projection, and prefill and generation speed, and SHALL always stop the server. It SHALL refuse to start when anything already answers on the port, and SHALL classify each arm as `ok`, `tight`, `over`, `ram-over`, `streaming`, `spill?`, `clamped`, `fit-failed` or `fail`.

#### Scenario: Server dies during load
- WHEN the server process exits before `/health` reports ready
- THEN the arm is `fail`, the error contains the tail of the server log, and the server is stopped

#### Scenario: Verdict order with host verdicts
- GIVEN a loaded arm whose VRAM is within budget, whose GTT did not grow, and whose resident host memory exceeds the host budget
- WHEN the arm is classified
- THEN its verdict is `ram-over`, and an arm that also exceeds the VRAM budget is `over`

### Requirement: Plan reports margins for unprojected memory
`llamactl plan` SHALL add and print a margin for memory `llama-fit-params` cannot project: a draft context when `model_draft` or a non-MTP `spec_type` is set, VRAM growth during requests when `spec_type = "draft-mtp"`, a vision projector when one is present and `no_mmproj` is not set, and the MoE expert cache (`moe_cache_mib` MiB) when `moe_cache_mib` > 0. `--extra` SHALL replace the margins.

#### Scenario: MTP margin changes the answer
- WHEN the same MoE model is planned with and without `spec_type = "draft-mtp"`
- THEN the plan with MTP prints the margin and suggests an equal or larger `n_cpu_moe`

#### Scenario: MoE cache margin
- WHEN a config sets `moe_cache_mib = 1024` (flag `--moe-cache-mib`, "GPU cache size in MiB for the MoE experts kept in the CPU")
- THEN `plan` prints a 1.00 GiB MoE-cache margin and adds it to every projected GPU total

#### Scenario: No MoE cache
- WHEN `moe_cache_mib` is unset or 0
- THEN `plan` prints no MoE-cache margin

## ADDED Requirements

### Requirement: Live host RAM budget
The host RAM budget SHALL be `MemAvailable` from `/proc/meminfo` at the time of the command minus `ram_reserve_gb` from the global config (default 4.0). `--ram-budget GIB` SHALL override it with a fixed value. `llamactl machine` SHALL print RAM total, `MemAvailable` and the host budget next to the VRAM budget.

#### Scenario: Budget follows available RAM
- GIVEN `/proc/meminfo` reports `MemAvailable: 26214400 kB` and `ram_reserve_gb = 4.0`
- WHEN the host budget is computed
- THEN it is 21.0 GiB

#### Scenario: Fixed host budget
- WHEN a command runs with `--ram-budget 12`
- THEN the host budget is 12.0 GiB whatever `/proc/meminfo` reports

#### Scenario: Invalid reserve
- WHEN `configs/llamactl.toml` sets `ram_reserve_gb = "four"`
- THEN loading the global config fails with an error naming `ram_reserve_gb`

### Requirement: Plan splits host memory into resident and streamed
`llamactl plan` SHALL report host memory as resident and streamed. Host model weights SHALL be streamed when `load_mode` is unset, `auto` or `mmap` (llama-server: "auto: mmap, unless a device does not support it"), and resident otherwise. Host context and compute buffers SHALL be resident. Each `shard` file SHALL be streamed with its file size in every load mode.

#### Scenario: mmap weights are streamed
- GIVEN llama-fit-params reports a Host row of model 18000 MiB, context 200 MiB, compute 300 MiB, and `load_mode` is unset
- WHEN `plan` prints that row
- THEN host resident is 500 MiB and host streamed is 18000 MiB

#### Scenario: Pinned weights are resident
- GIVEN the same Host row and `load_mode = "none"`
- WHEN `plan` prints that row
- THEN host resident is 18500 MiB and host streamed is 0 MiB

#### Scenario: Engram is streamed
- GIVEN a config with `shard` pointing to a 21764000000-byte file and `load_mode = "none"`
- WHEN `plan` prints a row
- THEN the shard's size is counted in host streamed and not in host resident

### Requirement: Plan checks resident host memory against the host budget
Each `plan` row SHALL compare its host resident memory with the host budget. A row whose resident memory exceeds the budget SHALL be marked `ram-over` and SHALL NOT be suggested, even when its GPU projection fits.

#### Scenario: Pinned weights do not fit RAM
- GIVEN a host budget of 12.0 GiB and `load_mode = "none"`
- WHEN a row projects 19.0 GiB host resident and fits the VRAM budget
- THEN the row is marked `ram-over` and is not the suggestion

### Requirement: Projection covers measured engram VRAM
For the measured engram config, the VRAM `plan` projects, including its margins, SHALL NOT be below the VRAM the server used. Measured: `qwen4-35b-a3b-ple` (then named `-dld`), b13111, `n_cpu_moe = 35`, ctx 130048, MTP, engram: projected 9.51 GiB, measured 10.95 GiB in 15 of 15 runs (results on commit `4c716ca`).

#### Scenario: Engram config is not under-projected
- WHEN `plan qwen4-35b-a3b-ple` runs with `n_cpu_moe = 35` and `ctx_size = 130048` on build b13111
- THEN the projected GPU total including margins is at least 10.95 GiB

### Requirement: Projection includes the MTP draft context
For `spec_type = "draft-mtp"` without `model_draft`, every projection SHALL include the MTP draft context (draft KV, draft compute and `h_nextn`), computed from the GGUF and the row's settings, and `plan` SHALL print it as `draft` in the row. `--extra` SHALL NOT replace it.

#### Scenario: Draft shown per row
- GIVEN a fit-params breakdown of 5700 + 1760 + 1524 MiB and a computed draft context of 1549 MiB
- WHEN `plan` prints the row with a 0.75 GiB margin
- THEN the row shows `draft 1.51` and a GPU total of 11.04 GiB

### Requirement: Launches run in a cgroup scope
On native launches, each server that `sweep`, `bench` (server engine) and `find` start SHALL run in its own transient user scope (`systemd-run --user --scope`) so that its memory and I/O can be read from its cgroup. When the scope or its memory controller is unavailable, or the launch is a container, the launch SHALL proceed without host evidence and the result SHALL record why.

#### Scenario: Server runs in its own scope
- GIVEN `systemd-run` is present and the user cgroup delegates the memory controller
- WHEN a sweep arm launches
- THEN the server's `/proc/<pid>/cgroup` names a scope unit created for that arm, and the scope is gone after the server stops

#### Scenario: No memory controller
- GIVEN the user cgroup does not list `memory` in `cgroup.controllers`
- WHEN a sweep arm launches without `--ram-cap`
- THEN the arm runs, its host evidence is absent, the result records the reason, and its verdict ignores host memory

#### Scenario: Container launch
- WHEN a sweep runs with `--container`
- THEN the arms record no host evidence and the reason is `container`

### Requirement: Host evidence per arm
Each launch in a scope SHALL record the cgroup's `memory.peak`, the largest sampled resident memory (`anon` + `shmem` from `memory.stat`), the largest sampled `file` share, and over the run the server's major faults (`/proc/<pid>/stat`), bytes read from storage (`read_bytes` in `/proc/<pid>/io`) and `workingset_refault_file`. Process RSS SHALL NOT be used as a fit measure.

#### Scenario: Resident memory from the cgroup
- GIVEN a fake cgroup whose samples show `anon` up to 1.2 GiB, `shmem` 0.4 GiB and `file` 20.0 GiB
- WHEN the arm's host evidence is built
- THEN resident memory is 1.6 GiB and the file share is 20.0 GiB

#### Scenario: Reads per measured request
- WHEN an arm sends its speed request and its fill request
- THEN the evidence records the bytes read from storage during each request separately from the load

### Requirement: Host verdicts
An arm with host evidence SHALL be `ram-over` when its resident memory exceeds the host budget. It SHALL be `streaming` when a measured request (speed, fill or bench measure request) reads more than `stream_gb` from storage (global config, default 3.0 GiB) while the weights that requests read are not fully cached (see "Weights cache check"). Load-time reads SHALL NOT count toward `streaming`.

#### Scenario: Capped arm streams
- GIVEN an arm whose 8k-token fill request read 6.9 GB from storage while the weight files were not fully cached
- WHEN it is classified with `stream_gb = 3.0`
- THEN its verdict is `streaming`

#### Scenario: Shard reads with cached weights
- GIVEN an arm whose 103k-token fill request read 5.92 GB from storage while the main GGUF stayed fully cached
- WHEN it is classified with `stream_gb = 3.0`
- THEN its verdict is not `streaming`

#### Scenario: Engram reads with free RAM
- GIVEN an arm whose requests read at most 1.14 GB each and whose load read 25 GB
- WHEN it is classified with `stream_gb = 3.0`
- THEN its verdict is not `streaming`

#### Scenario: Invalid stream threshold
- WHEN `configs/llamactl.toml` sets `stream_gb = 0` or a non-number
- THEN loading the global config fails with an error naming `stream_gb`

### Requirement: Weights cache check
The weights that requests read SHALL be the load log's `CPU_Mapped` model buffers minus the shard bytes, or the size of the main GGUF and `model_draft` when the log has none. They SHALL count as not fully cached when the page-cache bytes of the main GGUF and `model_draft` are more than 0.5 GiB below that at the start or end of the request. When the cached bytes cannot be read, the reads alone SHALL decide.

#### Scenario: GPU-side pages evicted
- GIVEN a fill request that read 6.15 GB while the 24.72 GB main GGUF was cached at 24.12 GB and requests read 19.32 GB of it
- WHEN the arm is classified with `stream_gb = 3.0`
- THEN its verdict is not `streaming`

#### Scenario: Unknown cache state
- GIVEN a request that read 4 GiB and `fincore` could not read the weight files
- WHEN the arm is classified with `stream_gb = 3.0`
- THEN its verdict is `streaming`

### Requirement: RAM cap sweep axis
`sweep ctx|moe|fit` SHALL accept `--ram-cap GIB...`. Each arm SHALL then run once per cap, in its scope with `MemoryMax` set to the cap and `MemorySwapMax=0`, labelled with the cap. An arm whose cgroup reports an `oom_kill` in `memory.events` SHALL be `fail` with an error naming the cap.

#### Scenario: Two caps
- WHEN `sweep moe` runs with `--values 35 --ram-cap 16 8`
- THEN it launches two arms, `35 cap16G` and `35 cap8G`, with `MemoryMax` 16 GiB and 8 GiB

#### Scenario: Killed by the cap
- GIVEN an arm with `--ram-cap 8` and `load_mode = "none"`
- WHEN the server is killed and `memory.events` shows `oom_kill 1`
- THEN the arm is `fail` and its error names the 8 GiB cap

#### Scenario: Cap without a memory controller
- GIVEN the memory controller is unavailable
- WHEN `sweep` runs with `--ram-cap 8`
- THEN it fails before any launch and names the missing memory controller

### Requirement: Cold or warm page cache
`sweep`, `bench` and `find` SHALL accept `--cold`, which drops the model file, each `shard` and the draft model from the page cache before every launch (`posix_fadvise` `POSIX_FADV_DONTNEED`). Every result SHALL record `page_cache: cold|warm` and, per model file, the bytes in the page cache just before launch.

#### Scenario: Cold launch
- WHEN `sweep moe --cold` runs one arm
- THEN the model files are dropped before launch and the result records `page_cache: cold` with the cached bytes per file

#### Scenario: Warm by default
- WHEN `sweep` runs without `--cold`
- THEN no file is dropped and the result records `page_cache: warm`

### Requirement: Host evidence in bench rows
Each server-engine bench row SHALL report the server's resident host memory after its measure request and the bytes read from storage during that request, when the launch has host evidence. A row whose measure request streams by the rule of "Host verdicts" SHALL be marked `streaming`.

#### Scenario: Streaming depth
- GIVEN a launch under a RAM cap where the measure request at depth 32768 reads 7.9 GB while the weight files are not fully cached
- WHEN the row is built with `stream_gb = 3.0`
- THEN the row is marked `streaming` and shows the read bytes

### Requirement: Find respects host RAM
`find` SHALL count only `ok` arms as winners, so `ram-over` and `streaming` arms never win unless `--allow-streaming` is given, which accepts `streaming`. When a MoE step is `ram-over` or `streaming`, `find` SHALL stop stepping and report that the target does not fit host RAM, naming the verdict; with `load_mode = "none"` it SHALL suggest `load_mode = "mmap"`.

#### Scenario: Pinned weights do not fit
- GIVEN `load_mode = "none"` and a candidate arm that is `ram-over`
- WHEN `find` runs
- THEN it launches no further arm, reports `ram-over`, and suggests `load_mode = "mmap"`

#### Scenario: Streaming allowed
- GIVEN the only arm that fits VRAM is `streaming`
- WHEN `find --allow-streaming` runs
- THEN that arm is the winner and the report says it streams

### Requirement: Host evidence in results
Saved results SHALL record the host state before the run (`MemTotal`, `MemAvailable`, `SwapTotal`), the host budget, `ram_reserve_gb`, `stream_gb`, the page-cache mode, and per arm or bench row its host evidence or the reason it is absent.

#### Scenario: Sweep result carries host evidence
- WHEN a sweep with one scoped arm completes without `--no-save`
- THEN the `-sweep.json` has `host_before`, `host_budget_gib` and `page_cache`, and the arm has `memory_peak`, `resident_gib`, `file_gib`, `majflt`, `read_bytes` and `refault_file_pages`

#### Scenario: Old results without host evidence
- WHEN a saved result has no host fields
- THEN it loads, and its host evidence reads as absent with reason `not recorded`
