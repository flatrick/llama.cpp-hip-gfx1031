# Project Agent Rules

## Purpose

This repository is a **fit & speed finder** for llama.cpp on one machine: for a
given model it finds settings that fit (leaving VRAM for other processes), the
largest usable context, for MoE models the smallest `n_cpu_moe`, and how fast
the result runs. It is **not** a launcher or dashboard; `run.py` is only a
convenience to start a found config. Don't add launcher or UI features; new
capability goes into `llamactl` CLI subcommands that project or measure.
Plan and progress: `docs/plan-fit-finder.md`.

## Hardware & Environment
- **GPU:** AMD RX 6700 XT, 12 GB VRAM, `gfx1031`. Host: Ryzen 5 5600X, 32 GB RAM.
- **Native llama.cpp (default):** AUR `llama-cpp-rocm-git` in `/usr/bin`
  (`llama-server`, `llama-bench`, `llama-fit-params`), built for **gfx1031 only**.
- **Containers (A/B only):** images built from the `llama.cpp-src` submodule or
  any upstream ref, ROCm images target gfx1030 + `HSA_OVERRIDE_GFX_VERSION=10.3.0`.
- **Models in use:** Qwen3.6-35B-A3B (MoE, hybrid attention, MTP variant), Qwen4-35B-A3B.

## Tools of this repo
- `python -m llamactl machine`: VRAM now, VRAM holders, budget, tool builds.
- `python -m llamactl plan MODEL`: instant projection via `llama-fit-params`, plus printed margins for what it can't see (draft model, mmproj, `moe_cache_mib`, request growth with MTP; `--extra` replaces them). With `spec_type = "draft-mtp"` the MTP draft context is computed per row and included in the GPU total (`draft`); `--extra` does not replace it. Host RAM per row as resident (must fit `MemAvailable − ram_reserve_gb`, or `--ram-budget`) and streamed (mmap'd weights, shards); `ram-over` rows are never suggested.
- `python -m llamactl sweep ctx|moe|fit MODEL [--fill PCT]`: real launches, measured VRAM/GTT/speed (at depth with `--fill`; `--filler code` fills with code and asks an edit task). `--thinking off|on|both` switches thinking per request (`both`: off then on, one launch). Native launches run in a `systemd-run --user --scope`: per arm resident RAM and storage reads per request, verdicts `ram-over` and `streaming`. `--ram-cap GIB…` runs each arm once per `MemoryMax` cap (labels `cap<N>G`; needs the memory controller); `--cold` drops the model files from the page cache before every launch (results record `page_cache` and cached bytes per file).
- `python -m llamactl sweep slots MODEL --slot-ctx C [--slots N…] [--layout split unified]`: N parallel slots × C each (default 4 = `slots` in `llamactl.toml`), split vs unified KV, N simultaneous requests (decode rate + end-to-end throughput).
- `python -m llamactl bench MODEL [--engine auto|server|llama-bench] [--samplers greedy|config] [--filler books|code] [--draft N…]`: prefill/generation tok/s at context depths; MTP-aware via server engine (auto for `spec_type`/`model_draft`), default depths 0, 16k doubling up to 80% of the granted ctx. `--filler code` continues pinned source files (rows name the language); `--draft 0 2 3` launches once per draft length, 0 = no MTP (the baseline). Server-engine rows show resident RAM and the bytes one measure request read from storage; a row reading more than `stream_gb` while the CPU-side weights are not fully cached is marked `streaming` (shard/engram reads alone don't count). `--cold` drops the model files from the page cache before each launch (`page_cache` and cached bytes per file in the `-bench.json`).
- `python -m llamactl find MODEL --ctx N [--fill PCT] [--write]`: plan → confirm with real launches → bench (server engine for MTP winners); `--write` stores the winner in the model TOML. `--slots N` (with `--ctx` per slot; also on `sweep moe`) searches for N parallel slots and `--write` stores them in `[presets.agents-N]`. Only `ok` arms win; a `ram-over` or `streaming` arm stops the search and names the host reason (with `load_mode = "none"` it suggests `"mmap"`). `--allow-streaming` lets a `streaming` arm win; `--cold` and `--ram-budget` work as on `sweep`.
- `python -m llamactl build REF` / `builds`: other llama.cpp revisions; `--build SPEC` on sweep/find/bench.
- Every command saves `results/<model>/<UTC>-<kind>.json` with build/GPU evidence.
- `python run.py --model MODEL`: start a config (native; `--container` for images); `--script [PATH]` saves it as a bash script instead.
- Configs: `configs/llamactl.toml` (`reserve_gb`, defaults) and
  `configs/models/<id>.toml` (keys are llama-server flags). The model is either
  `model` (local GGUF path, `~/` expanded, must exist) or `hf`; an engram adds
  `shard` (needs `model`). Top-level keys are fixed per model id: no
  `[settings]`, preset or backend may set them again.

## Key Parameters
- **`ctx_size`**: largest VRAM lever after weights (KV cache is pre-allocated). No effect on generation speed by itself.
- **`n_cpu_moe`**: keeps the expert weights of the first N layers in system RAM. The main lever for MoE models; higher N = less VRAM, lower speed.
- **`cache_type_k` / `cache_type_v`**: `q8_0` halves KV memory vs `f16` on both ROCm and Vulkan; it is the default in the configs.
- **`batch_size` / `ubatch_size`**: compute buffer grows with ubatch; 256 keeps prefill peaks in check.
- **`flash_attn`**: keep `"on"`.
- **`parallel`**: slots share the KV cache set by `ctx_size` (split: `ctx_size / N` each; `kv_unified`: one shared pool); only recurrent state (hybrid models) and, with unified KV, compute grow per slot. `/props` reports context per slot. See `docs/tuning-guide.md`.
- **`cram`**: CPU RAM prompt cache; no VRAM cost.
- **`spec_type = "draft-mtp"`**: MTP draft decoding; the gain depends on draft acceptance, not a fixed factor: up to ~2x generation when acceptance is high (repetitive or predictable output, e.g. code or structured text), small or negative when it is low (measured on book text (Qwen3.6-35B-A3B-MTP, b13022, 32k, `n_cpu_moe = 36`): +25% at depth 0 (67% acceptance), about +1% at 16k greedy (41%), and −10% at 16k with the config's samplers (31%); time it with `llamactl bench`). Loads the MTP layer weights (~0.6 GiB, keep them on the GPU) and a draft context with f16 KV by default (`-ctkd`/`-ctvd`). `llama-fit-params` sees neither (it rejects `--spec-type`); `plan` computes the draft context per row (`draft` in the GPU column; coefficients fitted on `qwen4-35b-a3b-ple`, design D8) and adds 0.75 GiB for VRAM growth during requests.
- **`load_mode`**: replaces the removed `--no-mmap` (`load_mode = "none"`). Use `"mmap"` for models with CPU-side weights (`n_cpu_moe`): the CPU weights are then page cache, not resident memory, and stream from the SSD when RAM is short. Measured on `qwen4-35b-a3b-ple` (b13111, `n_cpu_moe 35`): 1.6 GiB resident with mmap vs 19.0 GiB with `none`, same speed with free RAM (`python docs/probes/stream_summary.py qwen4-35b-a3b-ple`; results first committed in `4c716ca`). See `docs/tuning-guide.md`.
- **`lazy_mode`**: `"on"` reads per-layer embeddings and engram (`shard`) rows from disk on demand (needs mmap); set it with engram configs. The engram streams in every load mode.

## Critical Gotchas
- **`--fit` is silently disabled** by any explicit `n_gpu_layers` other than `-1` and by any `n_cpu_moe`/tensor overrides; it only warns when it fails and never exits non-zero.
- **`-ngl -1` means auto, not all**; `all` / `-2` / `999` means all layers.
- **HSA override vs native build:** `HSA_OVERRIDE_GFX_VERSION=10.3.0` on the gfx1031-only native build aborts at warmup with "device kernel image is invalid". `llamactl.core.lifecycle.native_rocm_env` handles this.
- **Spill is invisible in VRAM**: once allocations spill to GTT, VRAM plateaus while tok/s collapses. Look at GTT and at measured vs projected.
- **Granted ≠ requested context**: the server can run a smaller context than asked; read `/props`.
- **Library logs need `--verbosity 4`**: buffer sizes and layer offload lines are trace level.
- **`--no-warmup`** defers the compute buffer; a large first request can OOM after a clean start.

## Developer Workflow
- Tests: `python -m pytest -q` (no GPU needed). Types: `pyright` (0 errors expected).
- Native tools are the default for measuring; a container is for comparing another llama.cpp ref (`build.llama-ref.docker-rocm.sh --ref <tag>`) or Vulkan.
- Commit one purpose per commit; each commit must pass tests and pyright on its own.

## Validation Rules
- After making code changes, propose the exact command to validate them.
- Prefer the smallest relevant validation first.
- If tests fail, summarize the failure before proposing a fix.
- **Never pipe the output of a run into `tail`, `head` or anything else that drops lines** (tests, pyright, builds, `llamactl` commands, servers, benches, validators). When something goes wrong, the dropped part is often what explains it, and a re-run may not reproduce the error. Keep the full output; if it is long, save it to a file with `tee` and then read or search that file.

## Safety Rules
- Treat shell commands as sensitive.
- Do not run destructive commands unless explicitly approved.
- Never run `git commit`, `git push`, or delete files without approval.
- Launching a model loads the GPU; check `llamactl machine` first and don't start servers while the user is measuring something else.
