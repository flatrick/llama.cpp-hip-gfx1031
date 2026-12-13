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

The one-shot way:

```bash
python -m llamactl machine                              # what the GPU can give right now
python -m llamactl find qwen3.6-35b-a3b-mtp --ctx 65536 # plan → real launches → bench
python -m llamactl find qwen3.6-35b-a3b-mtp --ctx 65536 --fill 80 --write   # + store it
python run.py --model qwen3.6-35b-a3b-mtp               # start it
```

The same steps by hand, when you want to look at each one:

```bash
python -m llamactl plan  qwen3.6-35b-a3b-mtp            # instant projection (seconds)
python -m llamactl sweep moe qwen3.6-35b-a3b-mtp \
       --ctx-size 65536 --values 32 31 30 --fill 80     # confirm with real launches
python -m llamactl bench qwen3.6-35b-a3b-mtp \
       --n-cpu-moe 30 31 32                             # speed at depths, with MTP
```

`plan` costs seconds and loads nothing; `sweep` costs a model load per setting
and is the ground truth; `bench` times prefill and generation at chosen depths;
`find` chains them, starting the real launches next to the projected answer.
Every one of them saves its result under `results/` (see below).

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
slots = 4                     # slot count `sweep slots` tests without --slots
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

A model given as a local file, with an engram (a higher-quant per-layer
embedding file that stays in system RAM):

```toml
name = "Qwen4 35B A3B UD-Q4_K_XL + Q8_0 engram"
model = "~/LLM/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
shard = "~/LLM/Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"

[settings]
ctx_size = 131072
n_cpu_moe = 34
override_tensor = "per_layer_token_embd=CPU"
```

- **Keys are llama-server flags**: `snake_case` becomes `--kebab-case`, `true`
  is a bare flag, `false` omits it (`cram` → `-cram` and `hf` → `-hf` are the
  only exceptions). A flag added upstream needs no code change here.
- **Model source**: set exactly one of `model` (a local GGUF path, `--model`)
  or `hf` (`org/repo:QUANT`, `-hf`). The other llama-server sources (`hf_repo`,
  `hf_file`, `model_url`, `docker_repo`) are rejected, because llamactl cannot
  find a local file for them.
- **Top-level keys are fixed for the model id**: every top-level key except
  `name` (and the tables) is a flag that comes first in the argv. No
  `[settings]`, preset or backend may set it again, and `model`, `hf` and
  `shard` are only allowed at the top level. A different engram or quant
  therefore gets its own model file, so each `results/<id>/` folder stays
  tied to one set of weights.
- **Engrams**: `shard` (`--shard`) needs `model`, not `hf`. It takes one path,
  comma-separated paths, or a list. With an engram, `model` names the first
  split and the split that held the per-layer embeddings may be absent;
  llama.cpp checks that, not llamactl.
- **Paths**: a leading `~/` is expanded to your home folder in every string
  value (each list element and each comma-separated element). After that,
  `model` and every `shard` must be absolute and must exist, or the config
  fails to load (and shows as an error in every command).
- Layering: `[settings]` → `[presets.<name>]` → `[backends.<backend>]` →
  command-line overrides (`--set key=value`).
- Leave `n_gpu_layers` out (or at `-1`) unless you mean it: any other value, and
  any `n_cpu_moe`, turns off llama.cpp's own `--fit` memory sizing.
- For an `hf` model, the file is found in the local caches (`llama_cache`, then
  the Hugging Face hub layout); nothing is downloaded by `plan`. A model must
  have been fetched once, e.g. by starting it with `run.py`. A `model` path is
  used as given.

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
for `spec_type = "draft-mtp"`, the MTP draft context computed per row (shown
as `draft`) plus `+0.75 GiB` for VRAM growth during requests; `+0.75 GiB` for
a separate draft model (`model_draft`); and `+1.10 GiB` for a vision projector when one sits next to the model and
`no_mmproj` is not set. `--extra GIB` replaces both.

### `llamactl sweep` — measured fit and speed

```bash
# VRAM vs context: fit VRAM = base + rate·ctx/64k on the two smallest contexts,
# flag points that stop tracking it, print the largest context in budget
python -m llamactl sweep ctx MODEL --values 16384 32768 65536 131072

# MoE: smallest n_cpu_moe that fits (high → low, stops at the first bad arm)
python -m llamactl sweep moe MODEL --ctx-size 65536 --values 36 33 30 27 24
# ... with 4 parallel slots of 32k each (--ctx-size is per slot with --slots)
python -m llamactl sweep moe MODEL --slots 4 --ctx-size 32768 --values 36 34 32

# Let llama.cpp's --fit size ctx / layers / MoE split and report what it chose
python -m llamactl sweep fit MODEL --fit-target 1536 --fit-ctx 32768

# Parallel slots (several agents on one server): 4 slots × 32k each,
# split vs unified KV, all slots busy at once
python -m llamactl sweep slots MODEL --slot-ctx 32768
python -m llamactl sweep slots MODEL --slot-ctx 32768 --slots 1 2 4 --layout split

# Agent-like code edit at half the context, thinking off and then on (one launch per arm)
python -m llamactl sweep slots MODEL --slot-ctx 32768 --slots 1 4 --layout split \
       --filler code --fill 50 --thinking both
```

Each arm starts llama-server (native by default, `--mode container` for an
image), waits for it to load, and records the server's own VRAM and GTT, the
context the server actually granted (`/props`), the `llama-fit-params`
projection for comparison, and one request's prefill and generation tok/s plus
MTP draft acceptance. Then it stops the server.

Common flags: `--backend`, `--mode`, `--preset`, `--set key=value`,
`--reserve` / `--budget`, `--no-generate` (memory only), `--prompt-tokens N`,
`--max-tokens N`, `--load-timeout S`, `--json out.json`, `--no-save`.

**`--fill PCT`** then fills PCT% of the granted context with prose from the
public-domain book filler (see [Filler text](#filler-text); sized with the
server's `/tokenize`, so it can't overflow) and records, per arm, VRAM, GTT,
prompt tokens and prefill/generation speed at that depth. GTT growth during
the fill counts as `spill?`, and fill-time VRAM counts against the budget.
Filling a 262k context takes many minutes per arm; set `--fill-timeout`.
The fill row also shows the fill request's MTP acceptance (`draft`).

**`--filler code`** (with `--fill`) fills with the [code filler](#code-filler)
instead and replaces the question with an edit task: "return the complete
`<first line of a function>` definition from above unchanged except: rename its
first local variable …". That is mostly copying, like an agent's edit. The
function is the last manifest anchor that starts at least 6000 characters
before the end of the filled code, so the whole function is likely in context;
the row names it and how many tokens before the end of the prompt it starts.
Each named function is at least 1000 characters long, so the copy runs past
the 160 generated tokens and measures the full count.
If the fill is too small to hold even the first anchor, no fill request is sent
and the row says which `--fill` percentage would be enough. With N slots every
slot gets the same edit request after its own first line. Without `--fill`,
`--filler` is an error (the speed sample has its own prompt).

**`--thinking off|on|both`** sends `chat_template_kwargs: {"enable_thinking":
…}` with the speed request and the fill request(s), so thinking changes per
request without a relaunch. `both` measures thinking off, then on, on the same
loaded server (speed off, speed on, fill off, fill on). Each mode gets a line
under the row with its speed, draft acceptance and the length of the returned
`reasoning_content` in characters (summed over concurrent requests); the row
itself shows the first mode, and the fill's VRAM/GTT is the higher of the two.
The two fill prompts differ only in the template switch, so expect a full
prefill for each, which doubles fill time. Without `--thinking` nothing is
sent and the server's own `reasoning` setting applies.

**`sweep slots`** answers "do N agents with C tokens each fit, and how fast do
they run together". Each arm sets `parallel = N` and `ctx_size = N × C` in one
of two KV layouts, so both hold the same KV:

- `split` (`--no-kv-unified`): each slot gets a fixed `ctx_size / N`.
- `unified` (`--kv-unified`): one shared pool of `ctx_size`; one agent may use
  more than its share, all together no more than the pool.

Without `--slots` it tests `slots` from `configs/llamactl.toml` (4, llama-server's
auto slot count). The slot count in a row is the one the server reports
(`/props` `total_slots`, else `/slots`); an arm whose server runs a different
number than `parallel` asks for fails. The `ctx` column is the context **per
slot**, and `clamped` means a slot got less than its share.

With more than one slot, the speed sample (and `--fill`) sends one request per
slot **at the same time**, each with its own first line so no slot reuses
another's cached prompt, and all of equal length (`ignore_eos`). The `tg t/s`
column is then the decode rate summed over the requests; the note adds
end-to-end throughput (all tokens / wall time, prefill included: what the
agents experience), per-request tg min/mean and mean prefill. On a hybrid
model each slot adds its recurrent state (`RS buffer` in the results JSON), and
unified KV adds compute buffer; see the tuning guide's `parallel` section.

| Verdict | Meaning |
|---|---|
| `ok` | loaded, within budget, reserve still free |
| `tight` | whole-GPU free VRAM after load is below the reserve |
| `over` | the server's VRAM exceeds the budget |
| `spill?` | GTT grew more than 0.25 GiB over the sweep's lowest reading; VRAM plateaus when allocations spill, so VRAM alone can't show it |
| `clamped` | granted context (per slot) < target (`ctx_size / slots` for split KV); excluded from the line fit (rounding up to a multiple of 256 is not a clamp) |
| `fit-failed` | llama.cpp's `--fit` failed; it only *warns* and carries on (not counted when the arm itself sets `n_cpu_moe`, `n_gpu_layers` etc. and `--fit` reports "already set by user") |
| `fail` | did not load (the server log tail is shown), runs another slot count than `parallel`, or a concurrent request failed |

Guards: it refuses to start if anything already answers on the port (a foreign
server would be measured instead), and arms run with `--verbosity 4` because
llama.cpp prints per-device buffer sizes, "offloaded N/M layers" and fit's
decisions only at trace level. Each row's notes show the weights held in host
memory (the `ROCm_Host` buffer with `n_cpu_moe`) and the server's own
projection. Both it and `proj` include an MTP draft context (`proj` computes it, see `docs/tuning-guide.md`).

### `llamactl bench` — speed at context depths

```bash
python -m llamactl bench MODEL                          # engine chosen from the settings
python -m llamactl bench MODEL --depths 0 16384 65536
python -m llamactl bench MODEL --n-cpu-moe 32 34 36     # compare offload values
python -m llamactl bench MODEL --cache f16 q8_0         # compare KV types
python -m llamactl bench MODEL --samplers config        # the model's samplers, 3 reps
python -m llamactl bench MODEL --engine llama-bench     # an MTP model without MTP
python -m llamactl bench MODEL --filler code --draft 0 2 3   # MTP on code vs no MTP
```

Both engines report prefill (`pp`, `-p` prompt tokens, default 512) and
generation (`tg`, `-n` tokens, default 128) tok/s at `depth` tokens already in
context, so their numbers compare. `--engine auto` (the default) picks the
**server** engine when the resolved settings use speculative decoding
(`spec_type` other than `none`, or `model_draft`) and **llama-bench**
otherwise. The output header and the saved result name the engine; result files
written before the server engine existed count as `llama-bench`.

**Server engine.** Launches `llama-server` once per variant with the model's
resolved settings (MTP included, configured `ctx_size`, `parallel = 1`), then
for each depth, ascending, caches `depth` filler tokens and sends `depth + N`
tokens to `/completion` as a token array. The prompt cache reuses the previous
depth, so a run pays about the deepest prefill once. Columns: `n_cpu_moe`, KV,
depth, pp t/s, tg t/s, `accept` (MTP drafts accepted/drafted), the server's
own VRAM and GTT after the depth, and flags:

- `cache miss`: the server reprocessed the prefix (`prompt_n` > N or
  `cache_n` < depth); pp is shown as `-`, tg is still valid;
- `filler_wrapped`: the depth is longer than the filler, which repeats.

Default depths: 0, then 16384 doubling while below `int(0.8 × granted ctx) −
N − M`, then that cap. The granted context comes from `/props` after launch.
At 262144 that is 0, 16384, 32768, 65536, 131072 and 209075: tens of minutes
on this machine, printed as a plan before measuring. `--depths` shortens it.
`--samplers greedy` (default) sends `temperature: 0` and runs one repetition;
`--samplers config` uses the samplers the server was launched with and runs
three, reported as mean ± stddev. `-r` overrides either. `--n-cpu-moe` /
`--cache` with several values launch once per value (every combination when
both are given). `--build` / `--binary` pick `llama-server` from the same
build. Ctrl-C stops the server and saves the rows measured so far.

`--draft N…` (speculative models only) launches once per MTP draft length,
combined with `--n-cpu-moe` / `--cache` values like those: `N ≥ 1` sets
`spec_draft_n_max = N`, and `0` sets `spec_type = none`, a run without
speculative decoding on the same server. That is the baseline that shows
what MTP gains, with everything else equal. Rows end with `draft=N`. On a
model without `spec_type` it fails before launching.

`--filler code` continues the [code filler](#code-filler) instead of the books.
Each row then ends with the language and file its last prompt token (position
`depth + N − 1`) falls in, since the cut point moves from one file to the next
with depth. The saved result has `filler.kind`, and each row `source` and
`language`. Thinking is not switched here: `/completion` continues raw text
and applies no chat template.

**llama-bench engine.** Runs `llama-bench` with the model's placement, KV and
batch settings (default 2 repetitions; depths 0 and 32k, capped below
`ctx_size`), several `--n-cpu-moe` / `--cache` values in one process, then a
summary per `n_cpu_moe` × KV × depth. llama-bench sizes its context to the test,
not to `ctx_size`, and has no speculative decoding, so it shows a model
without MTP. Running both engines shows what MTP gains or loses per depth. The
gain depends on draft acceptance: up to about 2x generation when acceptance is
high (repetitive or predictable output such as code or structured text), small
or negative when it is low; measured on book text (Qwen3.6-35B-A3B-MTP, b13022, 32k, `n_cpu_moe = 36`): +25% at depth 0 (67% acceptance), about +1% at 16k greedy (41%), and −10% at 16k with the config's samplers (31%).

#### Filler text

Deep prompts (the server engine and `sweep --fill`) are natural prose from
four public-domain novels, in this order: *Moby Dick*, *Dracula*,
*Frankenstein* and *Dr. Jekyll and Mr. Hyde*. Project Gutenberg's header and
license text are removed. `llamactl/data/filler-sources.toml` pins each book
by its Project Gutenberg URL and the sha256 of its body. The books themselves
are not committed: on first use they are downloaded into `public-domain/`
(git-ignored) as `pg<eBook id>.txt`, and copies saved there by hand under
another name are found by the eBook id in their header. A changed book is a
warning and is recorded in the result. Every result records the filler's
sha256, so compare runs only when it matches; today it is
`8839d06271277f1aab5c320947bd00d870a36a489731e08cc6c3a588beba0931` (2,623,051
characters, 662,044 tokens with the Qwen3.6-35B-A3B tokenizer: enough for
default depths at a 262k context without wrapping). Every server-engine run
records the count as `filler.tokens` in its `-bench.json`; the figure above is
from `results/qwen3.6-35b-a3b-mtp/20261206T134322Z-bench.json`. Without network and without cached copies, the command fails before
launching the server and names the missing URLs.

#### Code filler

`--filler code` (`bench`, `sweep --fill`) uses eight source files instead,
alternating languages so shallow and deep depths both see several:
`argparse.py`, SQLite `btree.c`, zod `types.ts`, llama.cpp `llama-vocab.cpp`,
`dataclasses.py`, SQLite `where.c`, llama.cpp `llama-model-loader.cpp` and
`typing.py` (Python 3.13.1, SQLite 3.47.2, zod 3.23.8, llama.cpp `7f6ead10`;
PSF, public domain and MIT licences). `llamactl/data/code-sources.toml` pins
each by a raw GitHub URL at its release tag or commit SHA, with the sha256 of
the file (LF line endings) and its edit anchor: the first line of one function
near the start of the file, which must occur exactly once in it. The files are
not committed: on first use they are downloaded into `code-filler/`
(git-ignored), under the manifest's `name`. Each file follows a one-line
comment naming repo, ref and path. A changed file is a warning and is recorded
in the result; an anchor that is missing or occurs twice stops the command
before launch. The filler's sha256 is
`1b62c43e393679892e1fe6e9dc7e3b12f6d46caf60f5ee6ca6d6494f4edc9b43`
(1,435,876 characters, 414,053 tokens with the Qwen4-35B-A3B tokenizer: enough
for default depths at a 262k context without wrapping; from
`results/qwen4-35b-a3b-mtp/20261206T192720Z-bench.json`). The first file
(`argparse.py`, 101,691 characters) is about the first 29k tokens (estimated
at the filler's average of 3.5 characters per token), so depths up to 16k are
all Python; that run's 64k rows sit in `btree.c`.

### `llamactl find` — the whole search in one command

```bash
python -m llamactl find MODEL                     # target = the model's ctx_size
python -m llamactl find MODEL --ctx 131072 --fill 80
python -m llamactl find MODEL --ctx 65536 --cache q8_0 --write
python -m llamactl find MODEL --slots 4 --ctx 32768 --write   # 4 agents × 32k each
```

1. **plan**: `llama-fit-params` picks the candidate against the live budget.
   MoE: the smallest `n_cpu_moe` for the target context. Dense: the largest
   context (or the requested one).
2. **confirm**: real launches start at the candidate and step one setting at a
   time. MoE: if it measures `ok`, try one fewer CPU layer, up to two steps; if
   not, add layers until one is `ok`. Dense: step the context down. Only `ok`
   counts. `tight`, `over`, `spill?`, `clamped` and `fail` all mean keep looking.
   `--fill PCT` confirms each arm with a nearly full context (slow, safest).
3. **bench**: speed of the winner with the engine `bench --engine auto` would
   pick. A winner with speculative decoding (MTP) is timed through
   `llama-server` with the server engine's summary (greedy, default depths up to
   80% of the granted context, acceptance per depth); others through llama-bench
   at depth 0 and 32k. `--depths` shortens either and `--no-bench` skips it. The
   result records `bench_engine`.
4. **report**: the winning keys (`ctx_size`, `n_cpu_moe`, and the KV types with
   `--cache`). `--write` stores them in `configs/models/<id>.toml`, keeping
   comments, in the section where each key takes effect: `[backends.<backend>]`
   if it already sets that key, else `[settings]`.

**`--slots N`** searches for N parallel slots (several agents on one server).
`--ctx` is then the context **per slot** and required; every launch sets
`parallel = N`, `ctx_size = N × ctx` and the KV layout (`--layout split`, the
default, or `unified`; see `sweep slots`). Each confirm launch sends N
simultaneous requests, so its `tg` is the decode rate of all N; step 3 still
times one request (bench under load on all slots is a later change).
`--write` stores the result in **`[presets.agents-N]`** (`parallel`, the layout
keys, `ctx_size`, `n_cpu_moe`), so the single-user `[settings]` stay as they
are; start it with `python run.py --model MODEL --preset agents-N`. Presets
sit below `[backends.<backend>]` when settings resolve, so if that section sets
one of these keys to another value, `--write` writes nothing and names the key.

Measured on b13022, Qwen3.6-35B-A3B-MTP at 64k with a 1.5 GiB reserve, in about
4.5 minutes:
- plan suggested `n_cpu_moe = 31`;
- 31 measured 9.30 GiB (`ok`) and 30 measured 9.84 GiB (`over`);
- llama-bench at 31: 32.5 t/s generation at depth 0, 29.1 t/s at 32k, without
  MTP. The sweep measured 40.9 t/s with MTP, which is why `find` now times MTP
  winners with the server engine.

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
python run.py --model MODEL --preset NAME --script model.sh   # save as a bash script
```

`--script PATH` writes the exact command `run.py` would start as an executable
bash script, one flag per line, without starting it. With no PATH it prints the
script to stdout. Arguments given to the script are appended last and override
the saved ones (`./model.sh --temp 0.5`). The ROCm environment line is decided
when the script is written, for the binary found then; regenerate the script
after you switch llama.cpp builds.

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

## A/B: other llama.cpp versions and Vulkan

The system llama.cpp is the default for every measurement. To compare another
revision or backend on the same settings, build it once and pass `--build` to
`sweep`, `find` or `bench`:

```bash
python -m llamactl build b13100                         # native, <default_backend>-native
python -m llamactl build branch:master --target vulkan-native
python -m llamactl build latest-tag --target rocm-image # container image
python -m llamactl builds                               # list; `builds rm SPEC --yes`
python -m llamactl find MODEL --ctx 65536 --build b13100
```

Native builds are static and provide `llama-server`, `llama-bench` and
`llama-fit-params` from one source (in `state/builds/<sha>/<target>/`), so every
step of `find` uses the same revision. They need the toolchain on the host
(`cmake`, `ninja`, `hipcc` and hipBLAS headers for ROCm; `glslc` and Vulkan
headers for Vulkan). Image builds run the server in a container; `bench` and
the projection then use the system tools.

The shell scripts build images directly:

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
python -m pytest -q      # ~300 tests, < 1 s, no GPU needed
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
| `llamactl/core/bench.py` | llama-bench wrapper (speed at depths) |
| `llamactl/core/find.py` | candidate search used by `find` |
| `llamactl/core/results.py` | `results/` store with evidence |
| `llamactl/core/lifecycle.py`, `runtime.py`, `monitor.py` | launching native/container servers, fdinfo VRAM |
| `llamactl/core/builds.py`, `registry.py` | native and image builds of other revisions, and their registry (A/B) |
| `llamactl/*_cli.py` | the `machine`, `plan`, `bench`, `sweep`, `find`, `build(s)` subcommands |
| `run.py` | convenience launcher |
| `configs/` | machine and model configs |
| `opencode.json` | a client config pointing OpenCode at `http://127.0.0.1:8080/v1` |

## Docs

- [`docs/tuning-guide.md`](docs/tuning-guide.md): what each parameter does to
  VRAM, speed and quality on this card.
- [`docs/DEBUG.md`](docs/DEBUG.md): tracing where ROCm VRAM goes.
- [`docs/building-images.md`](docs/building-images.md): container build notes.
- [`docs/plan-fit-finder.md`](docs/plan-fit-finder.md): the current rework.
