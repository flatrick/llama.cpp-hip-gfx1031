# Design

## Context

See `proposal.md` for the motivation and `specs/llamactl/spec.md` for the
requirements.

**Current state:**
- **Launch.** `core/lifecycle.launch_native` builds `[binary, *argv]` and calls
  a `spawner` (`subprocess.Popen`, `start_new_session=True`). `stop_server`
  sends SIGTERM to `info.pid`. `run.py` uses the same path.
- **Measuring env.** `core/sweep.SweepEnv` bundles `launch(settings)`, `stop`,
  `alive`, `health`, `logs`, `vram`, `gpu_mem`, `http`. `make_env` builds the
  real one (native or container). `sweep_cli`, `bench_cli` (server engine,
  `core/serverbench.run_variant`) and `find_cli` all use it. Tests use fakes.
- **Requests.** `sweep._measure_modes` runs the speed sample and the fill.
  `serverbench.measure_depth` runs one measure request per depth. Both read
  VRAM/GTT through `env.vram(info)` after the request.
- **Verdicts.** `sweep.classify` returns, in order: `fail`, `fit-failed`,
  `clamped`, `spill?`, `over`, `tight`, `ok`. `find.search_moe` /
  `search_dense` step with `good(r)` (verdict `ok`).
- **Projection.** `project.parse_breakdown` reads the Host row but keeps only
  `host_self`. `unprojected()` lists keys that need a margin.
- **Budget.** `machine.budget_gib` (VRAM). `GlobalConfig` has `reserve_gb`,
  `slots`. No host-memory reader exists outside `docs/probes/stream_probe.py`.

**Validated against:**
- **Native binary:** b13111 (`218c576c89`).
  - `llama-server --help`: `--load-mode` default `auto` ("mmap, unless a
    device does not support it"); `--lazy-mode` `on` "requires mmap";
    `--moe-cache-mib N`: "GPU cache size in MiB for the MoE experts kept in
    the CPU", default 0.
  - `llama-fit-params` with the engram (`-m …UD-Q4_K_XL-00001-of-00002.gguf
    --shard …engram-Q8_0.gguf_file`, the flags in proposal.md, re-run
    2026-12-13): `Host | 38824 = 38615 + 0 + 209`. The engram file is
    21760487616 B = 20752 MiB, so the Host model column **includes** the
    engram. Without `--shard` the call fails: the engram is split 2 of the
    model (`failed to open GGUF file '…-00002-of-00002.gguf'`).
- **Probe:** `docs/probes/stream_probe.py`, results on commit `4c716ca`
  (15 runs). Its scope launch, cgroup readers, `fadvise` drop and `fincore`
  read are the method this design moves into `llamactl`.
- **Host:** systemd 262; the user manager delegates `cpu memory pids`
  (`user@<uid>.service/cgroup.controllers`); `/usr/bin/fincore` (util-linux)
  is present.

## Goals / Non-Goals

**Goals:**
- One host-memory module that every measuring command uses through
  `SweepEnv`, so fakes cover it in tests the same way as VRAM.
- Host evidence costs nothing when unavailable: the launch still runs and the
  result says why the evidence is missing.

**Non-Goals:**
- `run.py` launches stay outside a scope. It is a launcher, not a measurement.
- Container launches get no host evidence. The container's cgroup belongs to
  the runtime, and containers are for A/B only.
- No per-request attribution inside a concurrent batch (see D4).
- No PSI (pressure stall) or system-wide disk counters in results. The probe
  records them; they add noise from other processes and no verdict uses them.

## Decisions

### D1. New module `core/hostmem.py`

It holds every host reader: `/proc/meminfo` (`MemTotal`, `MemAvailable`,
`SwapTotal`), the host budget, the scope command, the cgroup readers
(`memory.stat`, `memory.peak`, `memory.events`), `/proc/<pid>/io`
`read_bytes`, `/proc/<pid>/stat` `majflt`, the page-cache drop and the
`fincore` read. Each reader takes a root path, like `machine.read_gpu_mem`.

- **Why:** `monitor.py` is about GPU fdinfo and health; `machine.py` about
  GPU and tools. Host memory is a third source with its own fakes.
- **Alternative:** extend `monitor.py`. Rejected: it would mix two unrelated
  fake setups in one test module.

### D2. Launch through `systemd-run --user --scope`

`launch_native` gains an optional `scope: ScopeSpec | None` (unit name,
`MemoryMax`). When set, the command becomes
`systemd-run --user --scope -q --collect --unit <unit> [-p MemoryMax=<cap>
-p MemorySwapMax=0] -- <binary> <argv>`. The unit name is
`llamactl-<model id>-<UTC compact>-<n>`.

- **PID stays valid.** `systemd-run --scope` execs the command in place (same
  PID, moved into the unit), as the probe relied on. `stop_server`, `alive`
  and the reaping in `make_env.stop` stay unchanged. The scope ends when the
  process exits; `--collect` removes a failed unit.
- **Cgroup path.** After launch, read `/proc/<pid>/cgroup` until it names the
  unit (the move happens before exec). Give up after 5 s and record
  `host_absent: scope not joined`.
- **Availability** (checked once per command): `systemd-run` on PATH and
  `memory` in the user manager's `cgroup.controllers`. If not available,
  launches run unscoped with the reason recorded; `--ram-cap` fails before any
  launch.
- **Alternative:** create a cgroup directory by hand and write the PID.
  Rejected: it needs write access to a delegated subtree, which systemd
  already manages. Rejected too: DBus `StartTransientUnit` from Python. It
  needs a new dependency for what one command line does.

### D3. Sampling: a thread per launch, plus checkpoints

`SweepEnv` gains `host: Callable[[ServerInfo], HostMonitor | None]`. The real
`HostMonitor` starts a daemon thread that reads `memory.stat` every 0.5 s and
keeps the largest `anon + shmem` (resident) and the largest `file`. It also
offers `mark()` / `since_mark()` for request deltas (D4) and `final()`, which
reads `memory.peak`, `memory.events` and the run totals before `stop`.

- **Why a thread:** `memory.peak` includes page cache, so it is not the
  resident peak. Compute buffers grow and shrink during a request. Reading
  only after the request would miss the peak.
- **Bias:** a 0.5 s sample can miss a short spike. `memory.peak` is recorded
  too as an upper bound.
- **Fakes** return scripted samples; no thread runs in tests.

### D4. Request reads from `/proc/<pid>/io`

`mark()` before each measured request and `since_mark()` after it give the
bytes read during that request (`read_bytes`), its major faults and its
`workingset_refault_file` pages. Load reads are measured from launch to
`/health` ready and never count toward `streaming`.

- **Concurrent batches** (N slots): one delta for the batch. The per-request
  value is the delta divided by N. The process cannot be split by request.
- **Why `read_bytes`, not refaults:** in the probe results (`4c716ca`), free-RAM
  requests read at most 1.14 GB and capped ones at least 6.3 GB (except a
  repeat of the same prompt). Refaults overlap more: one free-RAM cold run
  refaulted 261944 pages (~1 GiB) on its first request.
- **Why per process, not `/proc/diskstats`:** other processes write and read
  the same disk.
- **Reads alone are not the verdict:** `streaming` also needs the weights
  cache check of D12; shard rows are read per request by design.

### D5. Verdicts and options

`SweepOptions` gains `host_budget_gib: float | None`,
`stream_gib: float`, `allow_streaming: bool`. `classify` becomes: `fail`,
`fit-failed`, `clamped`, `spill?`, `over`, `ram-over`, `streaming`, `tight`,
`ok`. VRAM verdicts come first because a VRAM overrun is the main fit
question and also changes the host picture (spilled buffers). An arm without
host evidence skips both host checks.

`ArmResult` gains a `host: HostEvidence | None` and `host_absent: str | None`.
Speed and fill each store their per-request read bytes; with `--thinking
both` the largest counts, like fill VRAM today.

### D6. RAM cap: an arm attribute

`Arm` gains `ram_cap_gib: float | None`, and `SweepEnv.launch` takes it
(`launch(settings, ram_cap_gib=None)`). `sweep_cli` builds arms × caps and
appends ` cap<N>G` to the label. An arm whose `memory.events` shows
`oom_kill` > 0 becomes `fail` with the cap in the error, whatever else
happened.

- **Alternative:** put the cap in `settings` as a pseudo key. Rejected: settings
  map to llama-server flags (`to_argv`), and a launcher key there would need
  another skip rule.

### D7. Plan: host split from the Host row

`Projection` gains `host_model`, `host_context`, `host_compute` (MiB).
`project.host_split(p, settings, shard_bytes)` returns (resident, streamed):

| `load_mode` | resident | streamed |
|---|---|---|
| unset, `auto`, `mmap` | context + compute | model |
| other (`none`, `dio`) | context + compute + (model − shards) | shards |

`shards` is the summed file size of `shard`, in MiB. The b13111 check above
shows that the Host model column already includes the engram, so it is
subtracted, not added. `plan_cli` prints both columns and marks `ram-over`.
`find` uses the same split for its candidate only as a printed note; the
real verdict comes from the measured arm.

### D8. The measured VRAM gap: itemize, then margin

The spec requires that the projection for the measured engram config is not
below 10.95 GiB. The cause is open (proposal). The first task compares, item
by item, the server's load log (`--verbosity 4` buffer lines: ROCm0 model,
KV, RS, compute, the MTP draft context) with the fit-params breakdown and the
0.75 GiB MTP margin.

- If a missing flag in `MEMORY_KEYS` explains it (for example `lazy_mode` or
  `load_mode` not passed to fit-params), pass the flag.
- If it is unprojected memory (for example the MTP draft context growing with
  ctx), replace the fixed margin with one computed from the load-log item,
  and add the key to `unprojected()`.
- The decision and the measured items go into this design before the fix is
  coded.

**Measured (2026-12-13, b13111, `qwen4-35b-a3b-ple`, `n_cpu_moe 35`, ctx
130048, ubatch 2048, batch 4096, q8_0 KV, `load_mode = "mmap"`).** Evidence:
`results/qwen4-35b-a3b-ple/20261213-vram-gap-server-load.log` (server log of
the sweep arm) and `20261213-draft-fit-ub{512,1024}-c{32768,130048}.log`
(`llama-server -lv 4`, stopped after "model loaded"; same flags plus
`--spec-type draft-mtp --spec-draft-n-max 2`).

| ROCm0 item (load log) | MiB | In fit-params? |
|---|---|---|
| model | 5700.7 | yes |
| KV 1349.4 + 337.4, rotation 2.7 + 2.5, RS 68.1 | 1760.0 | yes |
| compute | 1524.6 | yes |
| MTP draft KV 254.0 + 63.5 | 317.5 | no |
| MTP draft compute | 1101.0 | no |
| MTP `h_nextn` | 128.0 | no |
| sum | 10531.8 (10.29 GiB) | |

- The fit-params breakdown at these settings is 5700 / 1760 / 1524 MiB (the
  server's own fit step logs the same). The 5134 / 1754 / 2080 in the task
  text came from other settings.
- Measured after load: 10.45–10.47 GiB (four arms). 0.17 GiB has no log line
  (runtime overhead; not itemized).
- Measured at 8712 tokens (`sweep --fill 7`, three arms): 11.11–11.13 GiB,
  +0.64–0.68 GiB over load, in both load modes. Context checkpoints do not
  explain it (3 alive × 68 MiB at the end). The probe peak of 10.95 GiB is the
  same growth at 8k. Source not identified.
- `llama-fit-params` rejects `--spec-type` (b13111), so no missing flag can
  close the gap: the MTP draft context is unprojected memory.

**Draft context as a function of settings** (fitted on this model only):

- Draft KV = ctx × 2560 B. 2048 B is one attention layer's f16 K+V
  (2 KV heads × (256 + 256) × 2 B; the draft KV is f16 by default); 512 B is
  its compressed cache (`compress_ratio 4` on block 40). Exact at 32768 and
  130048.
- Draft compute ≈ ubatch × (0.1439 + 3.035e-6 × ctx) MiB. Fitted on
  (1024, 32768) = 249.2 and (1024, 130048) = 551.6 MiB; predicts 1103.1 vs
  1101.0 at (2048, 130048), 124.6 vs 124.9 at (512, 32768) and 275.8 vs
  292.7 at (512, 130048).
- `h_nextn` = 128.0 MiB at batch 4096; assumed n_embd × hyper-connection
  count × batch × 4 B (2048 × 4 × 4096 × 4 B = 128 MiB; not tested at another
  batch).

**Decision (2026-12-13, user-approved):** replace the fixed 0.75 GiB MTP
margin with the computed draft context above, plus a fixed 0.75 GiB margin
for request-time growth, and keep "spec_type" in `unprojected()`. At the
measured settings: 8985 + 1549 + 768 MiB = 11.04 GiB ≥ 10.95 GiB. The
coefficients are measured on one model; other MTP models keep them as an
assumption until a load log confirms them.

Implemented as `Projector.project` adding `gpu_draft` (computed from the
GGUF's MTP layer dimensions; 768 MiB if the GGUF can't be read) for
`spec_type` draft-mtp without `model_draft`, so every row of `plan` and every
`proj` in `sweep`/`find` includes it per ctx. `projection_margin` adds the
0.75 GiB request-growth margin; `model_draft` and other spec types keep the
fixed 0.75 GiB. Live check: `python -m llamactl plan qwen4-35b-a3b-ple
--no-save --ctx 130048 --set n_cpu_moe=35` prints 11.02 GiB for the
configured row (b13111).

### D9. Page cache: `fadvise` drop and `fincore` read

`--cold` calls `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` on each model
file, shard and `model_draft` before every launch. That drops clean pages
only and needs no root. Before every launch, `fincore --bytes --noheadings
--output RES <file>` records the cached bytes per file. If `fincore` is
missing, that value is `null`; the drop still runs.

- **Alternative:** `mincore` through `ctypes` and `mmap`. Rejected: more code
  for what util-linux already reports.

### D10. Config, CLI and results

- `GlobalConfig`: `ram_reserve_gb = 4.0` and `stream_gb = 3.0`, validated like
  `reserve_gb` (positive number). The global TOML documents both.
- `cli_common`: `--ram-budget` beside `--budget`; `--cold` and
  `--allow-streaming` on the commands the spec names. The budget object gains
  the host fields so `plan`, `sweep`, `find` and `bench` print one header.
- `results.evidence()` gains `host_before` (meminfo) and the reserve,
  threshold and page-cache mode. `arm_dicts` and bench rows serialise
  `HostEvidence`. A loader helper fills `host_absent: "not recorded"` for old
  files, like `bench_engine()` does for `engine`.

### D11. `find` stops on host verdicts

`search_moe` and `search_dense` take a `stop(r)` predicate (verdict
`ram-over`, or `streaming` without `--allow-streaming`). On a stop they return
the result so far, and `find_cli` prints the host reason. With
`load_mode = "none"` it suggests `load_mode = "mmap"`. `good(r)` accepts
`streaming` when `--allow-streaming` is set.

- **Why stop:** each MoE up-step moves expert layers to the CPU. With
  `load_mode = "none"` that adds resident memory; with mmap it adds streamed
  pages. Neither helps a host verdict.

### D12. `streaming` needs uncached CPU-side weights

Decided 2026-12-13 after task 10.2 (evidence and rejected alternatives: Risks,
first bullet). A measured request is `streaming` when it reads more than
`stream_gb` **and** the weight files (main GGUF, `model_draft`; not shards) are
not fully cached at its start or end.

- `HostMonitor.mark()` / `since_mark()` read the weight files' cached bytes
  with `fincore` (`weights_probe`), next to the I/O counters.
- The bar is the weights requests read: the load log's `CPU_Mapped` model
  buffers minus the shard bytes (`weights_needed_bytes`), not the file size.
  The GPU-side part of the file is read once at load and may leave the cache
  at no cost. Without `CPU_Mapped` lines the file size is the bar.
- Not fully cached = more than 0.5 GiB below the bar
  (`WEIGHTS_SHORT_TOLERANCE`).
- If `fincore` cannot read the files, the reads alone decide.
- **Rejected:** refaults instead of reads (they count engram re-reads and
  undercount re-reads after eviction); a larger `stream_gb` (engram reads grow
  with prompt length); per-tensor `mincore` (closes the blind spot below, but
  much more code).
- **Blind spot:** CPU-side pages evicted while GPU-side pages stay cached keep
  the total above the bar; such streaming goes unflagged.

## Risks / Trade-offs

- **[Large fills read many engram rows even with free RAM]** → Measured
  (task 10.2, 2026-12-13): a cold 103k-token fill read 5.92 GB with free RAM,
  above 3 GiB. 5 s samples showed the main GGUF fully cached throughout; the
  reads (and 1.4 GB of refaults) were engram rows. Raw reads and refaults both
  misjudge this, and `fadvise` drops cause no refaults (tested). Decision (user,
  2026-12-13): `streaming` needs reads above `stream_gb` **and** the weight
  files' cached bytes more than 0.5 GiB below the mmap'd CPU-side weights
  (`CPU_Mapped` buffers minus shards) at the start or end of the request. The
  file size is not the bar: its GPU-side part is read once at load and may be
  evicted at no cost. A run with a 5 GB helper process holding RAM confirmed
  it: the file was 0.56 GiB short, which a file-size bar would have called
  `streaming`; the CPU-side bar (19.32 GB) did not. Blind spot: CPU-side pages
  evicted while GPU-side pages stay cached would go unflagged; per-tensor
  `mincore` would close it. `stream_gb` stays 3.0. Evidence:
  `results/qwen4-35b-a3b-ple/20261213-task10.2-attribution-*`,
  `20261213-pressure-*`, `20261213-refault-fadvise-test.py`.
- **[No user manager (SSH without lingering, CI)]** → `systemd-run --user`
  fails; launches run unscoped with the reason. Tests never call it.
- **[A scope for each launch]** → `systemd-run` costs a few hundred ms, small
  against model load times of 10 s and more.
- **[`MemAvailable` moves while the command runs]** → The host budget is read
  once, before the first launch, like the VRAM budget. Between arms, the
  previous server's page cache counts as available (reclaimable), so the
  budget does not shrink with warm runs.
- **[Concurrent batches average reads]** → One request that streams while the
  others don't is diluted by N. Acceptable: the verdict is about the arm, and
  the summed delta is recorded too.
- **[Caps stand in for real pressure]** → As the proposal notes, `MemoryMax`
  has not been compared with a real competing program. The verdict wording
  says "under cap N", not "with N GiB free".

## Migration Plan

- New config keys have defaults; existing `llamactl.toml` files load unchanged.
- Old result files load; missing host fields read as `not recorded`.
- Model TOMLs that set `load_mode = "none"` are changed in the docs task, not
  by code.
- Rollback: revert the commits. No stored data changes format in a way old
  code cannot read (new keys are ignored).
