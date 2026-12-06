# Plan: turn this repo into a fit & speed finder

Date: 2026-12-06. Status: proposed.

## Purpose

For a given model on *this* machine, answer quickly and with evidence:

1. **Which settings fit**, leaving a chosen amount of VRAM for other processes
   (desktop, browser, a second model).
2. **The largest usable context** for those settings, without silent clamping or
   spilling into system RAM.
3. **For MoE models, the smallest `n_cpu_moe`** (the most experts kept in VRAM)
   that still fits the desired context plus the reserve.
4. **How fast it runs** at those settings, for prefill and generation, at
   realistic context fill.

This repo is **not** the way to run llama.cpp day to day. `run.py` stays as a
convenience launcher that reads the same model configs the finder writes.

## Decisions (2026-12-06)

| Topic | Decision |
|---|---|
| Launcher | Keep `run.py`, but it reads `configs/models/*.toml` through llamactl core. `models/*.json`, `llamactl migrate` and the JSON tests go away. |
| TUI | Drop `llamactl/ui` and its tests; CLI only. |
| Runtime | Native `llama-server` / `llama-bench` / `llama-fit-params` are the default. Docker builds stay only for A/B tests of another llama.cpp ref or of Vulkan. |
| Cleanup | Remove `vram_calc.py`, `vram_inspect.py`, `stress_test.py`, `stress_harness/`, `core/oomtest.py`, `docs/superpowers/`, `docs/stress-test-results.md`, stale model TOMLs, and the tracked `*.pyc`. Rewrite README, AGENTS.md and the tuning guide around the finder. |

## Key enablers found upstream

- **`llama-fit-params`** prints llama.cpp's own projection of device memory,
  split into model, context and compute, for any `-c`, `-ncmoe`, `-ctk`/`-ctv`
  and `-fa`, in about 0.3 s, without loading weights. Measured on
  Qwen3.6-35B-A3B-MTP at 64k with q8_0 KV: `-ncmoe 33` projects 7480 MiB and
  `-ncmoe 20` projects 14786 MiB. This replaces the hand-written GGUF arithmetic
  in `core/estimate.py`, which ignores `n_cpu_moe` and was once off by 12x.
- **`llama-bench`** measures prefill and generation speed at a given context
  fill (`-d`), with `-ncmoe`, KV types and `-fa`, and runs several values in one
  invocation.
- A **real `llama-server` launch** remains the ground truth for fit. It reveals
  what the server grants (`/props`), the per-device buffers (`--verbosity 4`),
  and spill (GTT in fdinfo). `llamactl sweep` already does this.

## Target CLI

```
llamactl machine                    # GPU total/used/free, other VRAM users, reserve,
                                    # native build + gfx targets, A/B images
llamactl plan  MODEL [--ctx N]      # instant, via llama-fit-params; no server launch
               [--reserve GiB]      #   dense: largest ctx per KV type
               [--cache q8_0 ...]   #   MoE:   smallest n_cpu_moe for --ctx, table of
                                    #          n_cpu_moe → projected VRAM
llamactl sweep ctx|moe|fit MODEL    # measured verification (exists); adds --fill PCT
                                    #   to fill the context and re-read VRAM/GTT/speed
llamactl bench MODEL [--depths ...] # llama-bench at the model's settings: pp/tg tok/s
               [--set k=v ...]      #   at each depth
llamactl find  MODEL --ctx N        # the one-shot workflow: plan → verify the best
               [--reserve GiB]      #   candidate (and its neighbour) by launch → bench
               [--write]            #   → recommended TOML block; --write saves it into
                                    #   configs/models/MODEL.toml
llamactl build REF [--backend ...]  # A/B: build an upstream ref as a container image
llamactl images                     # list A/B images
```

Every measuring command writes `results/<model>/<timestamp>-<kind>.json` with the
evidence from lemonade's checklist: binary and build, gfx target, kernel and ROCm
versions, VRAM in use before the run, the full argv, granted ctx, and the results.

## Budget model

Replace the fixed `vram_budget_gb = 11.0` with:

- `reserve_gb` (default 1.5): VRAM to leave for other processes.
- The budget for a model is `total_vram - reserve_gb - other_users_now`, where
  "other users now" is read live from sysfs and fdinfo. A busy desktop is
  therefore accounted for, not guessed.
- `plan` uses llama-fit-params' `--fit-target` with the same margin, so the
  projection and the measurement agree on what "fits" means.

## Phases

0. **Checkpoint.** Commit the current working tree (llama.cpp sync, sweeps, native
   gfx1031 fix, your config edits) on a new branch, so the cleanup diff is
   reviewable on its own. *(Needs your OK to commit.)*
1. **Cleanup and run.py on TOML.** Removals as decided. `run.py` loads
   `configs/models/<id>.toml` via `core.config` and builds argv via `core.mapper`.
   Its CLI (model, backend, preset, overrides, native/container, dry-run) stays.
   Default mode becomes native. Drop textual from dependencies.
2. **`machine` and `plan`.** `core/project.py` wraps `llama-fit-params` and parses
   the memory breakdown. Search `n_cpu_moe` (monotonic, so bisect) and ctx
   (bisect on 4k steps). Reserve-based budget. `core/estimate.py` shrinks to the
   GGUF metadata reader (expert count, layer count, trained ctx) that `plan` needs.
3. **`bench`, `sweep --fill` and the results store.** `core/bench.py` maps model
   settings to llama-bench flags and parses its JSON output (`-o json`). `--fill`
   sends a prompt to X% of ctx and re-reads VRAM, GTT and tok/s.
4. **`find`, `--write` and the build CLI.** `find` orchestrates plan → sweep →
   bench. `--write` uses `core/config_edit.py` (tomlkit, keeps comments). Expose
   `core/builds.py` as `build` and `images`.
5. **Docs.** README, AGENTS.md and the tuning guide rewritten for the finder. The
   OpenSpec `llamactl` spec is replaced to describe the CLI. Memory updated.

Validate each phase with `python -m pytest -q` and `pyright`, plus one real run of
the new command on a small model before moving on.

## Progress

- **Phase 0** done: checkpoint `b397a35`.
- **Phase 1** done: `9f35507`.
- **Phase 2** done, uncommitted at the time of writing.
  - `llamactl machine` and `llamactl plan` exist; `core/estimate.py` was replaced by `core/gguf.py` and `core/project.py`.
  - `vram_budget_gb` was replaced by `reserve_gb`. An old config gets a clear error.
  - `sweep` shows a `proj` column next to the measured VRAM.
  - First real `plan` on Qwen3.6-35B-A3B-MTP (q8_0 KV, reserve 1.5 GiB, about 0.8 GiB already in use) took 30 fit-params calls in 12 s.
  - It reported that the configured `ctx_size = 262144` with `n_cpu_moe = 33` projects to 10.40 GiB, over the 9.66 GiB budget.
  - Context 262144 needs `n_cpu_moe = 35`; at `n_cpu_moe = 33` the largest context is about 196k.

- **Phase 3** done (2026-12-06):
  - `llamactl bench` (llama-bench pp/tg at depths, `--n-cpu-moe`/`--cache` variants);
  - `sweep --fill PCT`;
  - `results/` store written by plan, sweep and bench.
  - Fixed: host weights live in the `ROCm_Host` buffer; the server's own projection is parsed.
  - First successful native sweep (Qwen3.6-35B-A3B-MTP, 16k, `n_cpu_moe = 34`):
    - VRAM 7.03 GiB vs llama-fit-params 6.19 GiB vs server projection 6.86 GiB;
    - at 14,208 filled tokens: VRAM +0.14 GiB, GTT flat, tg 40 t/s, MTP acceptance 79%.

- **Phase 4** done (2026-12-06):
  - `llamactl find`: plan → stepwise real confirmation → bench → `--write`;
  - `llamactl build` / `builds`, and `--build` on sweep/find/bench.
  - Fixed: native builds were linked against shared libraries in the deleted build directory. They are now static and include llama-bench and llama-fit-params.
  - Real `find` on Qwen3.6-35B-A3B-MTP at 64k (reserve 1.5 GiB), about 4.5 min:
    - plan 31 → 31 `ok` (9.30 GiB), 30 `over` (9.84 GiB);
    - bench: tg 32.5 t/s at 0, 29.1 t/s at 32k without MTP (the sweep measured 40.9 t/s with MTP).

## Open questions

- How big is the MTP margin at large contexts? At 16k with `n_cpu_moe = 34`:
  - measured VRAM was 0.84 GiB above the llama-fit-params projection;
  - the server's own projection, which includes the MTP draft context, was 0.17 GiB below measured;
  - so the 0.75 GiB margin plus about 0.1 GiB runtime overhead fits at 16k.
  - At 64k with `n_cpu_moe = 31` the gap was 0.94 GiB, so it grows with context and the fixed 0.75 GiB is slightly optimistic there.
  - `find` corrects for this by measuring.
  - A 262k measurement would show whether the margin should scale with `ctx_size`.
