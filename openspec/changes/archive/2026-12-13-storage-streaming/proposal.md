# Proposal

## Why

llama.cpp can run a model that does not fit in VRAM plus RAM by streaming
weights from the SSD. With `load_mode = "mmap"`, the experts kept on the CPU
(`n_cpu_moe`) are file-backed pages that the kernel drops and reads back on
demand. With `lazy_mode = "on"`, the per-layer embedding or engram (`shard`) is
read row by row from disk and never kept resident. llamactl judges fit on VRAM
only, so it cannot say whether a config fits in RAM, how much RAM it pins, or
how much speed it loses when RAM is short. It also cannot see the streaming:
like a GTT spill, it shows up only as lower tok/s.

**Measured (`qwen4-35b-a3b-ple`, b13111, `n_cpu_moe 35`, ctx 130048, 3
repeats each).** Results:
`results/qwen4-35b-a3b-ple/*-probe-stream-*-r{1,2,3}.json`. They were first
committed in `4c716ca` (branch `model-path-and-shards`) under the config's
former id, `qwen4-35b-a3b-dld`.
Regenerate the table with `python docs/probes/stream_summary.py qwen4-35b-a3b-ple`
(probe: `docs/probes/stream_probe.py`). Values are medians.

| | mmap | none | mmap, 16 GiB cap | mmap, 8 GiB cap |
|---|---|---|---|---|
| Pinned RAM (cgroup anon + shmem) | 1.6 GiB | 19.0 GiB | 1.6 GiB | 1.6 GiB |
| Lowest system MemAvailable | 25.5 GiB | 8.2 GiB | 25.3 GiB | 25.0 GiB |
| Generation, first answer (cold) | 30.7 t/s | 34.4 t/s | 16.7 t/s | 8.6 t/s |
| Generation, repeat answer | 34.6 t/s | 34.8 t/s | 30.8 t/s | 21.7 t/s |
| Prefill, 8k tokens (cold) | 719 t/s | 764 t/s | 221 t/s | 60 t/s |
| Read from SSD, 8k request | 0.4 GB | 0.4 GB | 6.9 GB | 12.2 GB |

The caps are cgroup `MemoryMax` limits on the server (no swap), so they stand
in for other processes taking RAM. They have not been tested against real
pressure from another program.

- **With free RAM, mmap is as fast as `none`** (warm mmap: prefill 757 t/s,
  generation 34.3–35.8 t/s). `none` pins 19 GiB that no other process can use.
- **The engram streams in every load mode.** Only the rows a prompt uses are
  read: an uncached 8k-token request reads 0.40–0.62 GB, and at most 0.39 GiB
  of the 20.27 GiB file is in the page cache after a run. A repeat of the same
  prompt reads nothing (the rows are still cached).
- **Under a RAM cap, speed falls with the cap**, and SSD reads per request grow
  from under 1 GB to 12–15 GB.
- **VRAM is under-projected for this config.** `plan` projects 9.51 GiB
  (llama-fit-params 8970 MiB + the 0.75 GiB MTP margin); the server used
  10.95 GiB in all 15 runs. Re-derive the projection with
  `llama-fit-params -m <…-00001-of-00002.gguf> --shard <…engram-Q8_0.gguf_file>
  --ctx-size 130048 --batch-size 4096 --ubatch-size 2048 --n-cpu-moe 35
  --parallel 1 --flash-attn on --override-tensor per_layer_token_embd=CPU
  --cache-type-k q8_0 --cache-type-v q8_0 -fit off -lv 4` (b13111). The cause
  is not established. AGENTS.md already notes that the fixed MTP margin is short
  at large contexts.

**Source (llama.cpp submodule `7f6ead10d`, not re-read at b13111):**
`src/llama-model.cpp:2063` maps a lazy context "whatever the load mode", and
`:2072` keeps lazy tensors and CPU-side MoE tensors "out of RAM" under mmap.
b13111's `--help` lists `--lazy-mode`, `--load-mode`, `--moe-cache-mib` and
`--moe-cache-cpu-share`.

## What Changes

- **RAM budget next to the VRAM budget.** A live host budget (MemAvailable
  minus a reserve) and a split of host memory into **resident** memory (anon +
  shmem: pinned weights with `load_mode = "none"`, host KV and compute buffers),
  which must fit, and **streamed** memory (file-backed mmap weights and lazy
  tensors), which may exceed RAM at a speed cost.
- **Measured host evidence in sweeps, bench and find.** Each launch runs in its
  own cgroup. It records the cgroup's peak memory and its anon, shmem and file
  shares, major faults, bytes read from storage and page-cache refaults. Process
  RSS is not a fit measure: it counts mapped pages charged to other cgroups.
- **A RAM cap as a sweep axis.** It answers "how fast with X GiB left for the
  model", the way `n_cpu_moe` and ctx are axes today.
- **A streaming verdict.** An arm whose storage reads per request exceed a
  threshold is marked (e.g. `streaming`), the way `spill?` marks a GTT spill.
- **Projection covers the new settings.** `plan` reports resident vs streamed
  host memory. `moe_cache_mib` (VRAM the projection does not see) gets a margin
  or a measurement. The VRAM gap above is investigated and closed.
- **Cold vs warm page cache is explicit.** Measurements state whether the model
  files were dropped from the page cache first. A cold first answer is about
  11% slower with free RAM and half as fast under a 16 GiB cap.
- **Config guidance.** `load_mode = "mmap"` becomes the documented default for
  models with CPU-side weights. `lazy_mode` is documented with engram configs.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `llamactl`: modifies "Live reserve-based budget" (adds a RAM budget),
  "Projection via llama-fit-params" (resident vs streamed host memory),
  "Plan reports margins for unprojected memory" (`moe_cache_mib`, the measured
  VRAM gap), "Measured sweeps" (cgroup memory and storage evidence, RAM cap
  axis, streaming verdict), "One-shot find" (fit includes RAM) and "Results
  store" (host-memory evidence). The exact requirement set is decided when the
  specs are written.

## Impact

- **Core modules:** `core/machine.py` (RAM state and budget),
  `core/lifecycle.py` and `core/sweep.py` (launch in a cgroup scope, read its
  accounting), `core/monitor.py` (host-memory and I/O readers), `core/project.py`
  and `plan_cli.py` (host split, margins), `core/serverbench.py` and
  `bench_cli.py` (per-depth host evidence), `find_cli.py`, `core/results.py`.
- **Dependencies:** `systemd-run --user --scope` with a delegated memory
  controller (present on this machine), cgroup v2 `memory.peak`.
- **Configs and docs:** model TOMLs that set `load_mode = "none"`, README,
  AGENTS.md, `docs/tuning-guide.md`.
- **Builds on `model-path-and-shards`** (local `model` paths, `shard`,
  `model_files` evidence, and the probe). This change is written after that
  branch is merged to `main` and this branch is rebased onto it.

## Out of scope

- Tuning the kernel's readahead or swappiness, or choosing storage devices.
- `--load-mode dio` (DirectIO) and `mlock`, until measured.
- Multi-GPU splits.
