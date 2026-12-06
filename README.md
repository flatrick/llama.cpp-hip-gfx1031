# llama.cpp fit & speed finder (RX 6700 XT)

Tools to answer, quickly and with evidence, for a given model on **this** machine:

1. **Which settings fit**, leaving a chosen amount of VRAM for other processes
   (desktop, browser, a second model).
2. **The largest usable context** without silent clamping or spilling into
   system RAM.
3. **For MoE models, how many experts can stay in VRAM** (the smallest
   `n_cpu_moe`) for a desired context plus that reserve.
4. **How fast it runs** at those settings.

This repo is **not** the way to run llama.cpp day to day. `run.py` is kept as a
convenience launcher that reads the same model configs the finder uses, so a
setting you found can be started with one command.

Plan and progress of the current rework: [`docs/plan-fit-finder.md`](docs/plan-fit-finder.md).

## Workflow

```bash
python -m llamactl machine                         # 1. what the GPU can give right now
python -m llamactl plan  qwen3.6-35b-a3b-mtp       # 2. instant projection (seconds, no launch)
python -m llamactl sweep moe qwen3.6-35b-a3b-mtp \
       --ctx-size 262144 --values 36 35 34 --fill 90   # 3. confirm with real launches
python -m llamactl bench qwen3.6-35b-a3b-mtp \
       --n-cpu-moe 34 35 36                        # 4. speed at context depths
# 5. put the winner into configs/models/<id>.toml, then:
python run.py --model qwen3.6-35b-a3b-mtp          # 6. start it
```

`plan` costs seconds and loads nothing, so use it to narrow the search;
`sweep` costs a model load per setting and is the ground truth; `bench` times
prefill and generation at chosen depths. Every one of them saves its result
under `results/` (see below). Coming next (see the plan): `find --write`, which
does steps 2–5 in one go.

## Requirements

- **Native llama.cpp** in `PATH`: `llama-server`, `llama-fit-params` and
  `llama-bench`. On this machine that is the AUR package
  `llama-cpp-rocm-git`, a gfx1031 ROCm build. `python -m llamactl machine` shows
  the build and its GPU targets.
- Python ≥ 3.11 (`tomllib`; developed on 3.14) with `tomlkit`; `pytest` and `pyright` for
  development.
- Optional, for A/B tests of other llama.cpp versions or Vulkan: `podman` or
  `docker`, access to `/dev/kfd` and `/dev/dri`, and the `video`/`render`
  groups.

Host this was built around: EndeavourOS / Arch, Ryzen 5 5600X, 32 GB RAM,
RX 6700 XT 12 GB (`gfx1031`).

## Configuration

### Machine: `configs/llamactl.toml`

```toml
default_backend = "rocm"      # rocm | vulkan
default_mode = "native"       # native | container (container = A/B builds)
port = 8080
reserve_gb = 1.5              # VRAM to leave for other processes
name_prefix = "llamactl"
# hf_cache = "~/.cache/huggingface"
# llama_cache = "~/.cache/llama.cpp"
```

The budget a model may use is computed live, never assumed:

```
budget = total VRAM - VRAM in use right now - reserve_gb
```

Every command takes `--reserve GIB` to change the reserve for one run, or
`--budget GIB` to use a fixed number instead.

### Models: `configs/models/<id>.toml`

```toml
name = "Qwen3.6 35B A3B MTP (unsloth)"
hf = "unsloth/Qwen3.6-35B-A3B-MTP-GGUF:UD-Q5_K_XL"

[settings]                 # applies everywhere
ctx_size = 262144
n_cpu_moe = 35
flash_attn = "on"
no_mmproj = true
spec_type = "draft-mtp"

[backends.rocm]            # wins over [settings] on that backend
cache_type_k = "q8_0"
cache_type_v = "q8_0"
load_mode = "none"

[presets.thinking-unrestricted]
reasoning = "on"
temp = 0.6
```

- **Keys are llama-server flags**: `snake_case` becomes `--kebab-case`, `true`
  is a bare flag, `false` omits it (`cram` → `-cram` and `hf` → `-hf` are the
  only exceptions). A flag added upstream needs no code change here.
- Layering: `[settings]` → `[presets.<name>]` → `[backends.<backend>]` →
  command-line overrides (`--set key=value`).
- Leave `n_gpu_layers` out (or at `-1`) unless you mean it: any other value, and
  any `n_cpu_moe`, turns off llama.cpp's own `--fit` memory sizing.
- The model file is found in the local caches (`llama_cache`, then the Hugging
  Face hub layout); nothing is downloaded by `plan`. A model must have been
  fetched once, e.g. by starting it with `run.py`.

## Commands

### `llamactl machine`

VRAM total, used and free; which readable processes hold VRAM; the budget at
the configured reserve; `llama-server` / `llama-bench` / `llama-fit-params`
builds and GPU targets; kernel and ROCm version.

### `llamactl plan` — instant projection

```bash
python -m llamactl plan qwen3.6-35b-a3b-mtp                 # MoE
python -m llamactl plan MODEL --ctx 65536 131072            # chosen contexts only
python -m llamactl plan MODEL --cache f16 q8_0              # compare KV types
python -m llamactl plan MODEL --reserve 2.5 --json plan.json
```

`plan` asks llama.cpp's own `llama-fit-params` (`-fit off`, about 0.4 s per call,
no weights loaded) for the per-device memory breakdown (model, context, compute,
plus host RAM) and bisects against the live budget:

- **MoE**: for each context, the smallest `n_cpu_moe` that fits (0 = all
  experts on GPU); whether the configured setting fits; the largest context at
  the configured `n_cpu_moe`.
- **Dense**: the largest context that fits, per KV cache type.

It ends with a suggested TOML block and the `sweep` command that confirms it.

Memory that `llama-fit-params` cannot see is added as a **printed** margin:
`+0.75 GiB` for a speculative/MTP draft context (`spec_type`, `model_draft`)
and `+1.10 GiB` for a vision projector when one sits next to the model and
`no_mmproj` is not set. `--extra GIB` replaces both.

### `llamactl sweep` — measured fit and speed

```bash
# VRAM vs context: fit VRAM = base + rate·ctx/64k on the two smallest contexts,
# flag points that stop tracking it, print the largest context in budget
python -m llamactl sweep ctx MODEL --values 16384 32768 65536 131072

# MoE: smallest n_cpu_moe that fits (high → low, stops at the first bad arm)
python -m llamactl sweep moe MODEL --ctx-size 65536 --values 36 33 30 27 24

# Let llama.cpp's --fit size ctx / layers / MoE split and report what it chose
python -m llamactl sweep fit MODEL --fit-target 1536 --fit-ctx 32768
```

Each arm starts llama-server (native by default, `--mode container` for an
image), waits for it to load, and records the server's own VRAM and GTT, the
context the server actually granted (`/props`), the `llama-fit-params`
projection for comparison, and one request's prefill and generation tok/s plus
MTP draft acceptance. Then it stops the server.

Common flags: `--backend`, `--mode`, `--preset`, `--set key=value`,
`--reserve` / `--budget`, `--no-generate` (memory only), `--prompt-tokens N`,
`--max-tokens N`, `--load-timeout S`, `--json out.json`, `--no-save`.

**`--fill PCT`** then fills PCT% of the granted context (sized with the
server's `/tokenize`, so it can't overflow) and records, per arm, VRAM, GTT,
prompt tokens and prefill/generation speed at that depth. GTT growth during
the fill counts as `spill?`, and fill-time VRAM counts against the budget.
Filling a 262k context takes many minutes per arm; set `--fill-timeout`.

| Verdict | Meaning |
|---|---|
| `ok` | loaded, within budget, reserve still free |
| `tight` | whole-GPU free VRAM after load is below the reserve |
| `over` | the server's VRAM exceeds the budget |
| `spill?` | GTT grew more than 0.25 GiB over the sweep's lowest reading; VRAM plateaus when allocations spill, so VRAM alone can't show it |
| `clamped` | granted context ≠ requested; excluded from the line fit |
| `fit-failed` | llama.cpp's `--fit` failed; it only *warns* and carries on |
| `fail` | did not load; the server log tail is shown |

Guards: it refuses to start if anything already answers on the port (a foreign
server would be measured instead), and arms run with `--verbosity 4` because
llama.cpp prints per-device buffer sizes, "offloaded N/M layers" and fit's
decisions only at trace level. Each row's notes show the weights held in host
memory (the `ROCm_Host` buffer with `n_cpu_moe`) and the server's own
projection, which unlike `proj` includes an MTP draft context.

### `llamactl bench` — speed at context depths

```bash
python -m llamactl bench MODEL                          # depths 0 and 32k
python -m llamactl bench MODEL --depths 0 16384 65536 -r 3
python -m llamactl bench MODEL --n-cpu-moe 32 34 36     # compare offload in one run
python -m llamactl bench MODEL --cache f16 q8_0         # compare KV types
```

Runs `llama-bench` with the model's placement, KV and batch settings and
prints prefill (`pp`, `-p` prompt tokens, default 512) and generation (`tg`,
`-n` tokens, default 128) tok/s after `depth` tokens are already in context,
then a summary per `n_cpu_moe` × KV × depth. Deep tests prefill to the depth
first and take a while. It measures speed only: llama-bench sizes its context to
the test, not to `ctx_size`, and has no speculative decoding, so an MTP
speed-up shows up in `sweep` (`tg t/s`, `draft`) but not here.

### Results

`plan`, `sweep` and `bench` each write
`results/<model>/<UTC time>-<kind>.json` (`--no-save` to skip). Every file
records what it was measured on: llama.cpp build and commit, GPU targets,
kernel, ROCm version and GPU memory in use before the run, plus the resolved
settings and all rows. Compare files across rebuilds or settings.

## `run.py` — start a config

```bash
python run.py -l                                    # models and presets
python run.py -l --model MODEL --preset NAME --backend rocm   # resolved settings
python run.py --model MODEL                         # native, foreground
python run.py --model MODEL --set n_cpu_moe=34 --ctx-size 131072
python run.py --model MODEL --container --backend vulkan --dry-run
```

Same settings resolution and flag mapping as the finder. `--backend` and
`--port` default to `configs/llamactl.toml`. For a native ROCm launch,
`HSA_OVERRIDE_GFX_VERSION=10.3.0` is set **only** when the build lacks gfx1031
code: forcing it onto a gfx1031-only build aborts at warmup with
`ROCm error: device kernel image is invalid`.

Check a running server:

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/props | jq .default_generation_settings.n_ctx
```

## A/B: other llama.cpp versions and Vulkan (containers)

Native is the default. Containers exist to compare another llama.cpp revision
or the Vulkan backend on the same settings (`--mode container` on `sweep`,
`--container` on `run.py`).

```bash
bash build.docker-rocm.sh                    # image from the pinned llama.cpp-src submodule
bash build.docker-vulkan.sh
bash build.docker-rocm.sh --image llama-cpp-gfx1031:my-branch --src-dir /path/to/llama.cpp
bash build.llama-ref.docker-rocm.sh --ref b13019 --image-tag b13019 --force   # any upstream ref
```

The ROCm image is built for gfx1030 and runs with `HSA_OVERRIDE_GFX_VERSION=10.3.0`
(ISA-identical to gfx1031). Pick an image per model with `[images] rocm = "tag"`
in its TOML, or per run with `--image`. Build gotchas:
[`docs/building-images.md`](docs/building-images.md). The submodule is pinned at
`7f6ead10` (about b13019).

## Development

```bash
python -m pytest -q      # ~260 tests, < 1 s, no GPU needed
pyright                  # 0 errors expected
```

| Path | Contents |
|---|---|
| `llamactl/core/config.py` | TOML config loading and settings layering |
| `llamactl/core/mapper.py` | settings → llama-server argv |
| `llamactl/core/gguf.py` | local model lookup, GGUF header facts |
| `llamactl/core/project.py` | `llama-fit-params` projection and searches |
| `llamactl/core/machine.py` | GPU memory, VRAM holders, tool info, budget |
| `llamactl/core/sweep.py` | measured sweeps (launch, wait, measure, stop) |
| `llamactl/core/lifecycle.py`, `runtime.py`, `monitor.py` | launching native/container servers, fdinfo VRAM |
| `llamactl/core/builds.py`, `registry.py` | container image builds and their registry (A/B) |
| `llamactl/*_cli.py` | the `machine`, `plan`, `sweep` subcommands |
| `run.py` | convenience launcher |
| `configs/` | machine and model configs |
| `opencode.json` | a client config pointing OpenCode at `http://127.0.0.1:8080/v1` |

## Docs

- [`docs/tuning-guide.md`](docs/tuning-guide.md): what each parameter does to
  VRAM, speed and quality on this card.
- [`docs/DEBUG.md`](docs/DEBUG.md): tracing where ROCm VRAM goes.
- [`docs/building-images.md`](docs/building-images.md): container build notes.
- [`docs/plan-fit-finder.md`](docs/plan-fit-finder.md): the current rework.
