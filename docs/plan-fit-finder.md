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

- **Bench server engine** (OpenSpec change `bench-server-engine`, implemented 2026-12-06, not yet measured on the GPU):
  - `bench --engine auto|server|llama-bench`; auto uses the server engine for `spec_type` / `model_draft`;
  - server engine: one launch per variant, append-only token prompts on `/completion`, pp/tg per depth, MTP acceptance, VRAM/GTT, `cache miss` and `filler_wrapped` flags;
  - `--samplers greedy|config`; default depths 0, 16k doubling up to 80% of the granted context;
  - `find` step 3 uses the same engine choice and records `bench_engine`;
  - `sweep --fill` and the server engine fill with public-domain novels (`llamactl/data/filler-sources.toml`), not the repeated sentence.
  - Filler: 662,044 tokens with the Qwen3.6-35B-A3B tokenizer (sha256 `8839d062…0931`), recorded as `filler.tokens` in `results/qwen3.6-35b-a3b-mtp/20261206T134322Z-bench.json` (committed). Every server-engine bench run records it; to re-derive: `python -m llamactl bench qwen3.6-35b-a3b-mtp --set ctx_size=32768 --set n_cpu_moe=36 --depths 0`.
  - Measured on GPU (native b13022, Qwen3.6-35B-A3B-MTP UD-Q5_K_XL, `ctx_size = 32768`, `n_cpu_moe = 36`, q8_0 KV, ubatch 256):

    | depth | engine (samplers, reps) | pp t/s | tg t/s | MTP accepted | VRAM / GTT GiB |
    |---:|---|---:|---:|---:|---|
    | 0 | server (greedy, 1) | 211.5 | 39.3 | 67% (72/108) | 6.27 / 0.02 |
    | 0 | server (config, 3) | 230.7 ± 13.2 | 39.7 ± 0.4 | 67% (217/323) | 6.27 / 0.03 |
    | 0 | llama-bench (2) | 238.0 ± 1.2 | 31.4 ± 0.0 | no MTP | – |
    | 16384 | server (greedy, 1) | 210.1 | 30.2 | 41% (57/140) | 6.28 / 0.03 |
    | 16384 | server (config, 3) | 210.6 ± 0.1 | 27.0 ± 1.2 | 31% (145/467) | 6.28 / 0.03 |
    | 16384 | llama-bench (2) | 209.8 ± 1.2 | 29.9 ± 0.1 | no MTP | – |

    Results (committed): `20261206T124157Z-bench.json` (server, greedy), `20261206T124610Z-bench.json` (server, config), `20261206T124829Z-bench.json` (llama-bench), in `results/qwen3.6-35b-a3b-mtp/`.

    Reproduce (native b13022, after `python -m llamactl machine` shows the GPU free):

    ```
    python -m llamactl bench qwen3.6-35b-a3b-mtp --set ctx_size=32768 --set n_cpu_moe=36 --depths 0 16384
    python -m llamactl bench qwen3.6-35b-a3b-mtp --set ctx_size=32768 --set n_cpu_moe=36 --depths 0 16384 --samplers config
    python -m llamactl bench qwen3.6-35b-a3b-mtp --set ctx_size=32768 --set n_cpu_moe=36 --depths 0 16384 --engine llama-bench
    ```

    A re-run reproduces the shape (pp equal across engines at 16k, MTP gain falling with acceptance, `prompt_n` 512 / `cache_n` 16384), not identical t/s: speeds vary between runs (a later depth-0 greedy run gave pp 205.9, tg 38.2, 72/108). The committed files are the exact record.
  - Reading:
    - Depth alone costs little: without MTP, tg goes from 31.4 to 29.9 t/s (−5%) between 0 and 16k.
    - The MTP gain depends on acceptance: +25% at depth 0 (67%), about +1% at 16k greedy (41%), −10% at 16k with the config's samplers (31%). With high acceptance (code, structured or repetitive output) MTP can reach up to about 2x.
    - The cause of the acceptance drop is not established. Each depth generates after a different part of the filler (depth 0 follows the opening of Moby Dick, 16k follows text further in), so these runs can't separate depth from harder text. Don't turn MTP off for long contexts on this evidence; see the open question below.
    - Prefill agrees between the engines within 1% at 16k (210.1 vs 209.8), so the server rows mean pp512 on top of the depth.
    - The cache reuse holds: `prompt_n` 512 and `cache_n` 16384 at 16k in every run, also for each of the three re-warmed repetitions.

## MTP memory: what llama-fit-params misses (measured 2026-12-06)

Two memory-only sweeps of Qwen3.6-35B-A3B-MTP UD-Q5_K_XL on b13022 (native),
`n_cpu_moe = 36`, q8_0 KV, ubatch 256, only `ctx_size` changed. Numbers in MiB
come from the server's `memory breakdown` lines and `llama-fit-params -lv 4`:

| | 16k | 262k | scales with ctx |
|---|---:|---:|---|
| llama-fit-params, target model | 5216 | 8130 | yes |
| + MTP (nextn) layer weights on GPU | +603 | +603 | no |
| + small context difference | +5 | +5 | no |
| = server's projection of the target | 5823 | 8737 | |
| + MTP draft context KV (f16) | +32 | +512 | yes, 2048 B/token |
| + MTP compute buffer | +50 | +148 | yes, about 0.4 KB/token |
| + `h_nextn` buffer | +8 | +8 | no |
| = server projection (`server projected …`) | 5908 | 9400 | |
| + runtime overhead (unaccounted) | +164 | +164 | no |
| = measured VRAM (fdinfo) | 6072 | 9564 | |
| **gap: measured − llama-fit-params** | **856** | **1434** | |

What the code shows (llama.cpp submodule):

- **MTP layer weights.** The nextn block is loaded only when `load_mtp` is set
  (`common/common.cpp`, from `--spec-type draft-mtp`). `llama-fit-params` does not
  accept `--spec-type`, so it never counts these weights. `n_cpu_moe` counts trunk
  layers only, so the block's experts stay on the GPU.
- **Draft context.** It gets `n_ctx` equal to the target context
  (`common/speculative.cpp`), and its KV type comes from `-ctkd` / `-ctvd`, which
  default to **f16**, independent of `cache_type_k/v`. The server log confirms this:
  `common_speculative_impl_draft_mtp: … cache_k=f16, cache_v=f16`.
- **The server already projects all of it.** `common_fit_apply` passes the MTP
  context as a `common_fit_extra_model`. The `llama-fit-params` tool passes
  `nullptr` there, so the tool can't see it.
- **Runtime overhead** (about 164 MiB, constant) appears for every model, not only
  MTP ones. `plan` doesn't count it today.

Consequence: `plan`'s fixed +0.75 GiB margin is about right at 16k and about
0.65 GiB short at 262k. That's enough to pick an `n_cpu_moe` one or two too low,
which `find` then corrects by measuring. Qwen4-35B-A3B-MTP needed +2.

A margin that reproduces both points:

```
margin(ctx) = W_nextn                                  nextn block's tensors (~603 MiB here)
            + 52 MiB                                   MTP compute floor + h_nextn
            + ctx * (draft KV bytes/token + ~418 B)    2048 B/token at f16, 1088 at q8_0
            + 164 MiB                                  runtime overhead (all models)

16k -> 0.84 GiB   64k -> 0.95 GiB   262k -> 1.40 GiB
```

Per-token draft KV = `nextn_layers × head_count_kv × (key_length + value_length) ×
bytes per element`. Both Qwen 35B-A3B models have 1 nextn layer, 2 KV heads and
256/256 dims.

### Decisions

- **The MTP block stays in VRAM.** The drafting step runs it on every draft
  token, so offloading its experts (`-ot`) would slow every draft and eat into whatever MTP gains. Its
  weights are a fixed cost to count, not a lever.
- **Next: replace the fixed margin with the formula above** in `plan` / `find`.
  Read `W_nextn` from the GGUF tensor sizes of the nextn block, and the per-token
  terms from hparams and `spec_draft_type_k/v`. Add the runtime overhead to every
  projection. Uses the stock `llama-fit-params`.
- **Not now: patch `llama-fit-params` upstream.** The fix would be small. In
  `common/arg.cpp`, register `--spec-type` and `-ctkd`/`-ctvd` for the fit-params
  example as well, which sets `load_mtp`. In `tools/fit-params/fit-params.cpp`,
  build the same `common_fit_extra_model` as `common_fit_apply` and pass it in place
  of `nullptr`. That would make the projection exact. The formula would then be a
  fallback for older builds, and `plan` would need `--build`. Deferred: no time
  for llama.cpp patches now.

## Later changes

- **`bench` under load on all slots** (decided 2026-12-06, after OpenSpec change
  `parallel-slots`). The server engine runs at `parallel = 1` because one slot
  owns the prompt cache for its depth ladder. Agentic coding runs N agents at
  once, so `bench` must also time prefill and generation with every slot busy
  at the same time, at each depth: N prompt caches warmed to depth `d`, then N
  measure requests sent together, reporting total and per-request tok/s and
  MTP acceptance. `parallel-slots` only covers this at one depth (the sweep's
  speed request and `--fill`); it leaves `bench` single-slot.
- **Concurrent speed with code** (decided 2026-12-06). The first `sweep slots`
  numbers (4 slots: ~42 t/s total, ~10.5 per agent; see the tuning guide) come
  from the sweep speed request: a short new Python function at ~2k depth (~70%
  acceptance), not book text. Repeat the 1-slot vs 2+-slot comparison once the
  code filler exists (now `--filler code`; open question below), to cover code at depth. Run it with `sweep slots --slots 1 2 4`, with and
  without `--fill`, and later with `bench` on all slots. Include
  `spec_draft_n_max` 2, 3 and 4: on that short function 2 was fastest (accepted
  count flat at ~95/160 as drafts grew; tuning guide), and the `agents-4` preset
  of `qwen4-35b-a3b-mtp` uses 3 as a bet on other code work (continuation and
  edits at depth) that this run must confirm or reverse.

## Open questions

- Does `spec_draft_type_k/v = "q8_0"` keep MTP acceptance and tok/s? It would save
  about 240 MiB at 262k. Measure with `sweep` (generation on, `draft` column).
- The 52 MiB / 418 B compute terms and the 164 MiB overhead come from one model and
  one ubatch (256). Check them on Qwen4-35B-A3B-MTP. Its attention indexer
  (4 heads × 128) may add its own per-token cost.
- How does MTP do on a coding task? **Partly answered (probe 2026-12-06, OpenSpec
  change `code-filler`):** at 8k depth with one slot, code continuation and edits
  reach 80–87% acceptance and +50% generation on Qwen4-35B-A3B-MTP at n = 2 (up to
  ~2x on the dense Qwen3.5-9B-MTP control); thinking lowers both; n = 3 is not
  faster on the MoE model; a verify step costs about 1.7–1.8× a plain step at
  n = 2 on both models. Table and evidence: tuning guide, `spec_type`, "MTP on
  code". Still open: the same at real depths (`bench --filler code --draft 0 2 3`
  at 0, 16k, 64k and beyond), with all slots busy (`sweep slots --filler code
  --fill 50 --thinking both`, and the concurrent comparison under Later changes),
  and whether the dense model's near-100% acceptance holds deep in the context
  (`bench qwen3.5-9b-mtp --filler code --draft 0 2 3 4`).
- Does MTP acceptance fall with depth, or with the text? The book runs measured
  depth 0 and 16k after different passages, so the drop from 67% to 41% may come
  from either. Control: generate after the same passage at different depths, e.g.
  put the 16k passage at depth 0 (or fill the cache with unrelated text before the
  depth-0 passage), and compare acceptance. Add this to the coding-task runs above.
