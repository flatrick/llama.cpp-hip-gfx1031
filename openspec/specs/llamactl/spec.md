# llamactl Specification

## Purpose
`llamactl` finds llama.cpp settings that fit this machine and measures how fast they
run: an instant projection (`plan`) via `llama-fit-params`, measured sweeps (`sweep`)
with real launches, and machine facts (`machine`). `run.py` reuses its config and
argv mapping to start a found config.

## Requirements

### Requirement: Convention-based flag mapping
`llamactl.core.mapper.to_argv` SHALL convert settings keys to llama-server flags mechanically: snake_case keys become `--kebab-case` flags, `True` becomes a bare flag, `False`/`None` omit the flag, lists repeat the flag per element, and a small exceptions table maps single-dash flags (`cram` → `-cram`, `hf` → `-hf`); launcher-owned keys (`host`, `port`) are skipped.

#### Scenario: New upstream flag requires no code change
- WHEN a model config contains `some_new_flag = 5` and settings are mapped
- THEN the argv contains `--some-new-flag 5` with no change to llamactl source

#### Scenario: Boolean convention
- WHEN settings contain `no_mmproj = true` and `no_warmup = false`
- THEN argv contains `--no-mmproj` and contains no `--no-warmup`

### Requirement: Layered settings resolution
`llamactl.core.config.resolve_settings` SHALL merge `[settings]`, then the named preset, then the backend section, then explicit overrides (later layers win), and SHALL raise `ConfigError` naming the available presets when the requested preset does not exist.

#### Scenario: Backend overrides preset
- WHEN a preset sets `cache_type_k = "f16"` and `[backends.rocm]` sets `cache_type_k = "q8_0"`
- THEN resolving with that preset and backend `rocm` yields `cache_type_k = "q8_0"`

#### Scenario: Unknown preset fails fast
- WHEN resolving with preset name `thinking-budgted` (typo)
- THEN a `ConfigError` is raised listing the model's available presets

### Requirement: TOML model config store
`llamactl.core.config.load_all` SHALL load every `configs/models/*.toml`, and SHALL isolate per-file failures: an unparseable or invalid file is reported as an error entry while remaining models load normally.

#### Scenario: One bad file does not break the store
- WHEN `configs/models/` contains one valid model file and one file with a TOML syntax error
- THEN `load_all` returns the valid model plus an error entry naming the bad path

### Requirement: Live reserve-based budget
The model VRAM budget SHALL be `total VRAM - VRAM in use now - reserve_gb`, read from amdgpu sysfs at the time of the command; `--budget` SHALL override it with a fixed value. A global config containing the removed `vram_budget_gb` key SHALL raise a `ConfigError` that names `reserve_gb`.

#### Scenario: Budget follows current usage
- WHEN the GPU has 12.0 GiB total, 1.0 GiB in use and `reserve_gb = 1.5`
- THEN the budget is 9.5 GiB

### Requirement: Local model resolution
When a config sets `model`, the local GGUF SHALL be that path. When it sets `hf`, `llamactl.core.gguf.resolve_gguf_path` SHALL resolve the `org/repo:QUANT` spec to a local file without network access, SHALL reject specs containing path traversal or glob metacharacters, SHALL never pick an `mmproj` file, SHALL return the first shard of a split model, and SHALL return `None` instead of guessing when several models share the quant.

#### Scenario: Split model
- WHEN a snapshot holds `Big-UD-Q5_K_XL-00001-of-00003.gguf` through `-00003-of-00003.gguf`
- THEN the resolved path is the `-00001-of-00003` shard

#### Scenario: Local path model skips the cache lookup
- **WHEN** a config sets `model = "/m/a.gguf"` and `plan` reads the model facts
- **THEN** it reads `/m/a.gguf` and does not search the llama.cpp or HF caches

### Requirement: Projection via llama-fit-params
`llamactl.core.project` SHALL run `llama-fit-params -m <gguf> [--shard <paths>] <memory settings> -fit off -lv 4`, passing the config's top-level `shard` unchanged and otherwise only memory-relevant settings. It SHALL parse the first GPU row and the Host row of its memory breakdown into model/context/compute/host MiB, and memoise identical calls.

#### Scenario: Smallest n_cpu_moe
- WHEN projected GPU memory falls monotonically with `n_cpu_moe` and a budget is given
- THEN `min_n_cpu_moe` returns the smallest value whose projection fits, using a bisection rather than a linear walk

#### Scenario: Engram reaches the projection
- **WHEN** a config has `model = "/m/a.gguf"` and `shard = "/e/ple.gguf_file"`
- **THEN** the llama-fit-params command contains `-m /m/a.gguf --shard /e/ple.gguf_file`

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

### Requirement: Measured sweeps
`llamactl sweep` SHALL, for each arm, launch llama-server with the resolved settings plus the arm's override, wait for `/health`, record the server's own VRAM and GTT, the context granted by `/props`, the projection, and prefill and generation speed, and SHALL always stop the server. It SHALL refuse to start when anything already answers on the port, and SHALL classify each arm as `ok`, `tight`, `over`, `ram-over`, `streaming`, `spill?`, `clamped`, `fit-failed` or `fail`.

#### Scenario: Server dies during load
- WHEN the server process exits before `/health` reports ready
- THEN the arm is `fail`, the error contains the tail of the server log, and the server is stopped

#### Scenario: Verdict order with host verdicts
- GIVEN a loaded arm whose VRAM is within budget, whose GTT did not grow, and whose resident host memory exceeds the host budget
- WHEN the arm is classified
- THEN its verdict is `ram-over`, and an arm that also exceeds the VRAM budget is `over`

### Requirement: Fill measurement
With `--fill PCT`, each loaded arm SHALL send a prompt sized with the server's `/tokenize` to about PCT% of the granted context (below it by the generation budget and a safety margin), and SHALL record the processed prompt tokens, prefill and generation speed, and the server's VRAM and GTT afterwards. GTT growth during the fill SHALL count toward `spill?`, and fill-time VRAM SHALL count against the budget.

#### Scenario: Spill only visible after filling
- WHEN GTT is flat after load but grows by more than 0.25 GiB after the fill
- THEN the arm's verdict is `spill?`

### Requirement: Speed at context depths via llama-bench
With the `llama-bench` engine, `llamactl bench` SHALL run `llama-bench` with the model's placement, KV and batch settings mapped to llama-bench flags, at the requested depths, SHALL accept several `n_cpu_moe` or KV values in one run, SHALL stream one row per test from `-o jsonl`, and SHALL state when settings it cannot express (speculative decoding) are present.

#### Scenario: Compare offload values in one run
- WHEN `bench --engine llama-bench` is given `--n-cpu-moe 30 33`
- THEN llama-bench is invoked once with `-ncmoe 30,33` and the summary has a line per value and depth

### Requirement: Results store
`plan`, `sweep` and `bench` SHALL write `results/<model>/<UTC timestamp>-<kind>.json` unless `--no-save` is given, containing the resolved settings, the results, and evidence of what was measured: llama.cpp build and commit, GPU targets, kernel, ROCm version, GPU memory in use before the run, and `model_files`, the resolved path and byte size of the model file and of each shard. Two results in the same second SHALL NOT overwrite each other.

#### Scenario: Saved plan carries evidence
- WHEN `plan` completes without `--no-save`
- THEN a `-plan.json` file exists for the model containing `environment`, `gpu_before`, `settings` and `rows`

#### Scenario: Model files recorded
- **WHEN** `plan` completes on a config with `model = "/m/a.gguf"` and `shard = "/e/ple.gguf_file"`
- **THEN** the saved result's `model_files` lists both paths with their byte sizes

### Requirement: One-shot find
`llamactl find` SHALL take its candidate from the projection (MoE: smallest `n_cpu_moe` for the target context; dense: largest context), SHALL confirm with real launches stepping one setting at a time from the candidate until the best setting whose verdict is `ok` (MoE: try fewer CPU layers after an `ok`, more after a failure; dense: step the context down), SHALL time the winner with the bench engine chosen for its settings unless disabled, and with `--write` SHALL store the tuned keys in the model TOML, preserving comments, in `[backends.<backend>]` when that section already sets the key and in `[settings]` otherwise.

#### Scenario: Projection was optimistic
- WHEN the projected `n_cpu_moe` measures `over` and one more CPU layer measures `ok`
- THEN `find` reports the larger value as the winner and `--write` stores it

#### Scenario: MTP winner is timed through the server
- WHEN the winner's settings contain `spec_type = "draft-mtp"`
- THEN `find` times it with the server engine and its speed lines include MTP acceptance

### Requirement: Registered builds for A/B
`llamactl build REF` SHALL build another llama.cpp revision and register it; native targets SHALL be linked statically and provide `llama-server`, `llama-bench` and `llama-fit-params` from the same source. `--build SPEC` on `sweep`, `find` and `bench` SHALL resolve a registered build by build tag, sha prefix, requested ref or image tag, and SHALL fail with a listing when the spec is ambiguous.

#### Scenario: Native build tools
- WHEN a native build is registered and `find --build b13100` runs
- THEN the server, the projection and the bench step all use binaries from that build

### Requirement: Native ROCm GPU-target handling
Native ROCm launches SHALL set `HSA_OVERRIDE_GFX_VERSION=10.3.0` only when the binary and its linked `libggml-hip` contain no gfx1031 code, and SHALL leave an override already present in the environment untouched.

#### Scenario: gfx1031-only build
- WHEN the native build embeds `amdgcn-amd-amdhsa--gfx1031`
- THEN no override is added to the launch environment

### Requirement: Artifact registry persistence
`llamactl.core.registry` SHALL persist build artifacts (target, requested ref, resolved sha, build number, timestamp, image tag or binary path) to `state/registry.toml`, SHALL load an empty list when the file is absent, and SHALL replace an existing entry on `(target, sha)` collision rather than duplicating it.

#### Scenario: Round-trip
- WHEN two artifacts are added and saved, and the file is loaded again
- THEN the loaded artifacts equal the saved ones field-for-field

### Requirement: Bench engine selection
`llamactl bench` SHALL accept `--engine auto|server|llama-bench` (default `auto`). `auto` SHALL choose `server` when the resolved settings set `spec_type` to anything but `none`, or set `model_draft`, or the config sets `shard`, and `llama-bench` otherwise. `--engine llama-bench` with `shard` SHALL fail before launch, because llama-bench has no `--shard` flag. `find` SHALL time its winner with the same choice. The output header and the saved result SHALL name the engine used.

#### Scenario: MTP model defaults to the server engine
- WHEN `bench` runs without `--engine` on settings with `spec_type = "draft-mtp"`
- THEN the server engine is used and the header and `-bench.json` record `engine: server`

#### Scenario: Plain model keeps llama-bench
- WHEN `bench` runs without `--engine` on settings without `spec_type` or `model_draft`
- THEN llama-bench is used, as before

#### Scenario: Old results without an engine
- WHEN a saved `-bench.json` has no `engine` field
- THEN it is read as `engine: llama-bench`

#### Scenario: Engram model defaults to the server engine
- **WHEN** `bench` runs without `--engine` on a config with `shard`
- **THEN** the server engine is used

#### Scenario: llama-bench refused for an engram model
- **WHEN** `bench --engine llama-bench` runs on a config with `shard`
- **THEN** it exits with an error naming `--shard` before launching anything

#### Scenario: find times an engram winner through the server
- **WHEN** `find` reaches its speed step on a config with `model` and `shard`
- **THEN** it uses the server engine and records `bench_engine: server`

### Requirement: Server engine measures prompt and generation at depth
The server engine SHALL launch `llama-server` once per settings variant with the resolved settings and `parallel = 1`. For each depth `d`, ascending, it SHALL put `d` filler tokens in the prompt cache, then send `d + N` tokens to `/completion` as a token array, with `n_predict = M` and `ignore_eos = true`, and report `pp<N> @ d` and `tg<M> @ d` from the response's `timings` (`prompt_per_second`, `predicted_per_second`). It SHALL always stop the server.

#### Scenario: Depths reuse the cached prefix
- GIVEN a fake server whose `timings.cache_n` equals the cached prefix length
- WHEN depths 0 and 16384 are measured with N = 512
- THEN each measure request reports `prompt_n` = 512 and both rows have pp and tg values

#### Scenario: Several offload values
- WHEN the server engine is given `--n-cpu-moe 34 36`
- THEN it launches the server twice, one value per launch, and reports rows for each

#### Scenario: Interrupted run
- WHEN the user interrupts during a depth
- THEN the server is stopped and rows measured so far are printed and saved

### Requirement: Server engine reports per-depth evidence
Each server-engine row SHALL report MTP draft acceptance from `timings.draft_n_accepted` / `timings.draft_n` when present, the reused prefix from `timings.cache_n`, and the server's VRAM and GTT (fdinfo) after the measure request. A row whose measure request reprocessed the prefix (`prompt_n` > N, or `cache_n` < d) SHALL be marked `cache miss` and SHALL NOT report a pp value. Its tg value SHALL still be reported.

#### Scenario: Acceptance is shown
- WHEN a measure response contains `draft_n = 107` and `draft_n_accepted = 73`
- THEN the row shows acceptance 73/107

#### Scenario: Cache miss is flagged
- GIVEN a fake server that returns `prompt_n = 16512` and `cache_n = 0` at depth 16384
- WHEN that depth is measured with N = 512
- THEN the row is marked `cache miss`, pp is shown as `-`, and tg is reported

### Requirement: Server engine filler text
The server engine SHALL build its prompts from the public-domain books in `llamactl/data/filler-sources.toml`, in the listed order, with the Project Gutenberg header and license text removed. It SHALL use copies cached in `public-domain/` and download missing ones from their URLs. The result SHALL record the filler's sha256 and token count. A row whose depth plus N exceeds the filler's token length SHALL be flagged `filler_wrapped`.

#### Scenario: Same filler across runs
- WHEN the server engine runs twice with the same build and model
- THEN both runs send identical token arrays for the same depth and record the same filler sha256

#### Scenario: Token count is recorded
- GIVEN a fake server whose `/tokenize` returns 1000 tokens for the filler
- WHEN the server engine runs, with one or more settings variants
- THEN `/tokenize` is called once for the filler and the saved `-bench.json` has `filler.tokens = 1000`

#### Scenario: Missing book is downloaded
- GIVEN a filler book absent from `public-domain/`
- WHEN the server engine starts
- THEN it downloads that book from its listed URL, saves it in `public-domain/`, and prints what it fetched

#### Scenario: Changed book text
- GIVEN a cached book whose normalized body hash differs from the manifest
- WHEN the server engine builds the filler
- THEN it warns, continues, and the result records the mismatch

#### Scenario: Offline without cached books
- GIVEN no network and a filler book missing from `public-domain/`
- WHEN the server engine starts
- THEN it fails before launching the server and names the missing URLs

#### Scenario: Deep depth wraps the filler
- GIVEN a filler shorter than the requested depth
- WHEN that depth is measured
- THEN the row is flagged `filler_wrapped`

### Requirement: Server engine sampling
By default the server engine SHALL send `temperature = 0` and run one repetition per depth. With `--samplers config` it SHALL send no sampler fields, so the server uses the samplers it was launched with, run three repetitions per depth by default, and report mean ± stddev. `--reps` SHALL override the count. The header and the result SHALL record the sampler mode.

#### Scenario: Greedy default
- WHEN `bench` runs the server engine without `--samplers`
- THEN each measure request carries `temperature: 0`, one repetition runs per depth, and the result records `samplers: greedy`

#### Scenario: Sampler mode is labelled
- WHEN `bench --samplers config` runs
- THEN the measure requests carry no `temperature` field, three repetitions run per depth, and the header and result record `samplers: config`

### Requirement: Server engine default depths
Without `--depths`, the server engine SHALL measure depth 0, then 16384 doubled while below the cap `int(0.8 × granted ctx) − N − M`, then the cap. The granted context SHALL be read from `/props` after launch. Before measuring, it SHALL print the depth plan.

#### Scenario: Default depths for a 262k context
- GIVEN a granted context of 262144, N = 512 and M = 128
- WHEN `bench` runs the server engine without `--depths`
- THEN the depths are 0, 16384, 32768, 65536, 131072 and 209075

#### Scenario: Depths are capped by a small granted context
- GIVEN the server grants 16384 tokens although more were requested
- WHEN default depths are computed with N = 512 and M = 128
- THEN the depths are 0 and 12467

### Requirement: Code filler sources
The code filler SHALL join the files listed in `llamactl/data/code-sources.toml` in listed order, each after a comment line naming its path and ref. Each entry SHALL name its language, licence, path and a URL pinned to a tag or commit SHA. Files SHALL come from the git-ignored `code-filler/`, downloaded when missing; an undownloadable file SHALL fail the command before launch, naming the URL.

#### Scenario: Missing source is downloaded
- GIVEN a code source absent from `code-filler/`
- WHEN a command needs the code filler
- THEN it downloads the file from its listed URL, saves it in `code-filler/`, and prints what it fetched

#### Scenario: Offline without cached source
- GIVEN no network and a code source missing from `code-filler/`
- WHEN `bench --filler code` starts
- THEN it fails before launching the server and names the missing URL

### Requirement: Code filler integrity
Each manifest entry SHALL carry the sha256 of its file with LF line endings and the first line of the function the edit task may name. A hash mismatch SHALL warn and be recorded in the result. An edit line that does not occur exactly once in its file SHALL fail the build.

#### Scenario: Changed source
- GIVEN a cached source whose sha256 differs from the manifest
- WHEN the code filler is built
- THEN it warns, continues, and the result records that source as a mismatch

#### Scenario: Edit anchor must be unique
- GIVEN a manifest entry whose edit function line occurs twice in its file
- WHEN the code filler is built
- THEN building fails and the error names the source and the line

### Requirement: Bench on the code filler
`bench --filler code` SHALL run the server engine on the code filler exactly as on the books (same depths, `/completion` continuation, cache reuse, `filler_wrapped`), with `--filler books` the default. The result SHALL record the filler kind, its sha256 and its token count.

#### Scenario: Filler kind is recorded
- WHEN `bench --filler code` runs
- THEN the saved `-bench.json` has `filler.kind = "code"` and the code filler's sha256 and token count

### Requirement: Bench rows name the code source
With the code filler, the token array SHALL be the concatenation of each source's tokens from the server's `/tokenize`, so every token belongs to one source. Each row SHALL record the source and language containing the last prompt token (position `d + N − 1`).

#### Scenario: Row names its language
- GIVEN a fake server that tokenizes three sources to 1000, 2000 and 1000 tokens
- WHEN depth 1500 is measured with N = 512
- THEN the row records the second source and its language

### Requirement: Draft-length variants
`bench --draft N…` SHALL launch one variant per value, combined with `--n-cpu-moe` and `--cache` values like those options. A value N ≥ 1 SHALL set `spec_draft_n_max = N`; the value 0 SHALL set `spec_type = none`, so the server runs without speculative decoding. The variant label SHALL name the value. Given on a model whose settings have no `spec_type` other than `none`, `bench` SHALL fail before launching and say that `--draft` needs a speculative model.

#### Scenario: Baseline and two lengths
- WHEN `bench --draft 0 2 3` runs on an MTP model
- THEN it launches three times: with `spec_type = none`, with `spec_draft_n_max = 2`, and with `spec_draft_n_max = 3`, and labels the rows `draft=0`, `draft=2`, `draft=3`

#### Scenario: Model without speculative decoding
- GIVEN model settings without `spec_type`
- WHEN `bench --draft 2` runs
- THEN it fails before launching and names `--draft` and `spec_type`

### Requirement: Code edit task for the fill
`sweep --filler code --fill PCT` SHALL fill with a prefix of the code filler sized as for the books, followed by a request to return a named function from the context unchanged except for renaming its first local variable. `--filler books` (today's fill and question) SHALL stay the default. The arm SHALL record the named function and how many tokens before the end of the prompt it starts.

#### Scenario: Default fill is unchanged
- WHEN `sweep --fill 50` runs without `--filler`
- THEN the fill uses the book filler and today's question

### Requirement: Edit task anchor choice
The named function SHALL be the edit anchor of the last source whose anchor starts at least 6000 characters before the end of the prefix. When no anchor qualifies, no fill request SHALL be sent and the arm SHALL record a fill error naming the smallest fill percentage that would contain the first anchor.

#### Scenario: Last qualifying anchor is chosen
- GIVEN a code prefix that contains the anchors of the first and second sources, the second starting 9000 characters before the end
- WHEN the fill request is built
- THEN the request names the second source's function and the arm records it

#### Scenario: Fill too small for any anchor
- GIVEN a fill prefix that ends before the first anchor plus 6000 characters
- WHEN the arm is filled
- THEN no fill request is sent and the fill error names the smallest sufficient percentage

### Requirement: Per-request thinking switch
`sweep --thinking off|on|both` SHALL send `chat_template_kwargs: {"enable_thinking": false|true}` on the speed request and the fill request(s); `both` SHALL measure each of them twice on the same loaded server, first with thinking off. Without `--thinking`, requests SHALL carry no `chat_template_kwargs`, as today. Each measurement SHALL record the thinking mode and the length in characters of the returned `reasoning_content` (summed over concurrent requests).

#### Scenario: Both modes on one launch
- GIVEN a fake server with one slot
- WHEN an arm is measured with `--thinking both`
- THEN the server is launched once, two speed requests are sent, the first with `enable_thinking: false` and the second with `true`, and the arm records a measurement per mode

#### Scenario: Default sends nothing
- WHEN an arm is measured without `--thinking`
- THEN no request carries `chat_template_kwargs`

#### Scenario: Reasoning length is recorded
- GIVEN a fake response whose `reasoning_content` has 895 characters
- WHEN the speed is measured with `--thinking on`
- THEN the measurement records thinking `on` and 895 reasoning characters

### Requirement: Fill draft acceptance
`sweep --fill` SHALL record the draft acceptance of the fill request(s) as accepted/drafted, summed over concurrent requests, with either filler, and the fill line SHALL show it.

#### Scenario: Fill request drafts
- GIVEN a fake server whose fill response reports 90 accepted of 100 drafted tokens
- WHEN an arm is filled
- THEN the arm records the fill draft as `90/100` and the fill line shows it

#### Scenario: Concurrent fill sums the drafts
- GIVEN a fake server with four slots, each fill response reporting 90 accepted of 100 drafted
- WHEN the four slots are filled at once
- THEN the arm records the fill draft as `360/400`

### Requirement: Code filler needs a prompt that uses it
`--filler code` SHALL fail before anything is launched when no request would use the filler: on `sweep` without `--fill`, and on `bench` when the engine is llama-bench. The error SHALL name what is missing (`--fill`, or `--engine server`).

#### Scenario: Sweep without fill
- WHEN `sweep slots MODEL --slot-ctx 1024 --filler code` runs without `--fill`
- THEN it fails before reading the model config or launching a server, and the error names `--fill`

#### Scenario: Bench on the llama-bench engine
- GIVEN model settings without speculative decoding, so `--engine auto` picks llama-bench
- WHEN `bench --filler code` runs
- THEN it fails before running llama-bench and the error names `--engine server`

### Requirement: KV layouts for slot arms
A slot arm SHALL set `parallel = N` and `ctx_size = N × C` for a target of C tokens per slot. The `split` layout SHALL set `no_kv_unified = true` (flag `--no-kv-unified`) and the `unified` layout SHALL set `kv_unified = true` (flag `--kv-unified`), so neither depends on llama-server's default for an explicit `--parallel`.

#### Scenario: Split and unified arms at four slots
- WHEN slot arms are built for 4 slots × 16384 tokens
- THEN the split arm has `parallel = 4`, `ctx_size = 65536`, `no_kv_unified = true`, and the unified arm has `parallel = 4`, `ctx_size = 65536`, `kv_unified = true`

### Requirement: Slot sweep
`llamactl sweep slots MODEL --slot-ctx C [--slots N...] [--layout split unified]` SHALL launch one slot arm per slot count and layout (default both layouts), in ascending slot count. Without `--slots` it SHALL use the global config's `slots` (built-in default 4, llama-server's auto slot count).

#### Scenario: Two slot counts, both layouts
- WHEN `sweep slots` runs with `--slots 1 4 --slot-ctx 16384`
- THEN it launches four arms labelled `1 split`, `1 unified`, `4 split`, `4 unified`

#### Scenario: Default slot count
- GIVEN `configs/llamactl.toml` does not set `slots`
- WHEN `sweep slots` runs with `--slot-ctx 32768` and no `--slots`
- THEN it launches `4 split` and `4 unified`, each with `parallel = 4` and `ctx_size = 131072`

#### Scenario: Configured slot count
- GIVEN `configs/llamactl.toml` sets `slots = 2`
- WHEN `sweep slots` runs without `--slots`
- THEN its arms use `parallel = 2`

#### Scenario: Invalid configured slot count
- WHEN `configs/llamactl.toml` sets `slots = 0` or a non-integer
- THEN loading the global config fails with an error naming `slots`

### Requirement: Server-reported slot count
Each loaded arm SHALL take its slot count from the server (`/props` field `total_slots`, else the number of entries in `/slots`). When the settings set `parallel` > 0 and the server reports a different count, the arm SHALL be `fail` with an error naming both counts. When `parallel` is unset or ≤ 0 (auto), the server's count SHALL be used.

#### Scenario: Auto parallel
- GIVEN an arm whose settings have no `parallel`
- WHEN `/props` reports `total_slots = 4`
- THEN the arm records 4 slots and measures with 4 concurrent requests

#### Scenario: Server runs fewer slots than asked
- GIVEN an arm with `parallel = 4`
- WHEN `/props` reports `total_slots = 2`
- THEN the arm is `fail` and its error names 4 and 2

### Requirement: Per-slot context target
An arm's context target SHALL be per slot: `ctx_size / slots` when `kv_unified` is not true, `kv_unified_per_slot` when set with `kv_unified`, and `ctx_size` otherwise. The arm SHALL be `clamped` only when the context per slot that `/props` reports (`default_generation_settings.n_ctx`) is below that target. With one slot the target equals `ctx_size`.

#### Scenario: Split layout is not clamped
- GIVEN an arm with `parallel = 4`, `ctx_size = 65536` and no `kv_unified`
- WHEN `/props` reports `n_ctx = 16384`
- THEN the arm is not `clamped` and its row shows 16384 per slot and 4 slots

#### Scenario: Slot gets less than its share
- GIVEN an arm with `parallel = 4`, `ctx_size = 65536` and no `kv_unified`
- WHEN `/props` reports `n_ctx = 8192`
- THEN the arm is `clamped`

### Requirement: Concurrent speed with several slots
When an arm has N > 1 slots, its speed measurement SHALL send N requests at the same time. Each SHALL start with a different first line, so no request reuses another's cached prefix, and each SHALL ask for the same number of tokens with `ignore_eos = true`, so all generate the same amount. A failed request SHALL fail the arm.

#### Scenario: Four requests in flight at once
- GIVEN a fake server with 4 slots
- WHEN the arm's speed is measured
- THEN four requests are in flight at the same time, their first lines differ, and each carries the same `max_tokens` and `ignore_eos = true`

#### Scenario: One request fails
- WHEN one of the N requests raises a connection error
- THEN the arm's verdict is `fail` and its error names the failed request

### Requirement: Concurrent speed report
A concurrent measurement SHALL report end-to-end throughput (summed `timings.predicted_n` / wall time from first send to last response, prefill included), decode rate (summed `timings.predicted_per_second`), per-request generation speed (min and mean), mean per-request prefill speed (`timings.prompt_per_second`), and MTP acceptance as summed `draft_n_accepted` / summed `draft_n`.

#### Scenario: Totals from four responses
- GIVEN four responses with `predicted_n` 160 each, `predicted_per_second` 30, 32, 34, 36, and draft counts 90/130 each, the last returned 8 s after the first send
- WHEN the report is built
- THEN end-to-end throughput is 80 tok/s, decode rate 132 tok/s, per-request min 30 and mean 33, and acceptance 360/520

### Requirement: Concurrent fill with several slots
With `--fill PCT` and N > 1 slots, the fill SHALL send N requests at the same time, each sized to about PCT% of the context per slot and starting with a different first line, and SHALL record the concurrent speed report and the server's VRAM and GTT after all N have finished. GTT growth and VRAM after the fill SHALL count toward the verdict as for one slot.

#### Scenario: Four slots filled at once
- GIVEN a fake server with 4 slots and 16384 tokens per slot
- WHEN the arm is measured with `--fill 50`
- THEN four fill requests are in flight at once, each about 8192 tokens with a different first line, and VRAM/GTT are read after the last one returns

### Requirement: Slots for moe sweeps
`sweep moe` SHALL accept `--slots N` and `--layout split|unified` (default `split`). With `--slots`, `--ctx-size` SHALL mean context per slot and every arm SHALL be a slot arm for that target; its suggested settings SHALL include the slot arm's keys. Without `--slots` it SHALL keep the resolved settings' `parallel`.

#### Scenario: MoE sweep for four agents
- WHEN `sweep moe` runs with `--slots 4 --ctx-size 32768 --values 34`
- THEN the arm launches with `parallel = 4`, `no_kv_unified = true`, `ctx_size = 131072`, `n_cpu_moe = 34`

### Requirement: Find for parallel slots
`find` SHALL accept `--slots N` and `--layout split|unified` (default `split`). With `--slots`, `--ctx` SHALL mean context per slot, every launch SHALL be a slot arm for that target, and `--write` SHALL store the slot arm's keys and the tuned keys in `[presets.agents-N]` of the model TOML, replacing that preset's existing values for those keys, and SHALL leave `[settings]` unchanged.

#### Scenario: Find for four agents
- WHEN `find` runs with `--slots 4 --ctx 32768 --write` and `n_cpu_moe = 34` wins
- THEN `[presets.agents-4]` holds `parallel = 4`, `no_kv_unified = true`, `ctx_size = 131072` and `n_cpu_moe = 34`, and `[settings]` is unchanged

#### Scenario: Backend section would override the preset
- GIVEN `[backends.rocm]` sets `n_cpu_moe = 36`
- WHEN `find --slots 4 --write` on rocm finds `n_cpu_moe = 34`
- THEN nothing is written and the error names `n_cpu_moe` in `[backends.rocm]`, since backend sections override presets

### Requirement: Recurrent-state buffer in load facts
Load-log parsing SHALL record recurrent-state buffers from lines like `llama_memory_recurrent:      ROCm0 RS buffer size =   272.53 MiB`, per buffer name, next to the model, KV and compute buffers, and results JSON SHALL include them. Sweep results SHALL record each arm's slot count and context per slot.

#### Scenario: Hybrid model with four slots
- WHEN the load log contains `llama_memory_recurrent:      ROCm0 RS buffer size =   272.53 MiB`
- THEN the parsed facts hold 272.53 MiB of recurrent state for `ROCm0`

### Requirement: Top-level keys are flags
Every top-level scalar key of a model config except `name` SHALL map to a llama-server flag by the same convention as `[settings]`. These flags SHALL come before the settings flags in the argv. Top-level tables (`settings`, `backends`, `presets`, `images`) SHALL stay structure and never become flags.

#### Scenario: Local model path becomes --model
- **WHEN** a config has `model = "/m/a.gguf"` and `[settings] ctx_size = 4096`
- **THEN** the server argv starts with `--model /m/a.gguf` and then contains `--ctx-size 4096`

#### Scenario: hf keeps its single-dash flag
- **WHEN** a config has `hf = "org/repo:Q8_0"`
- **THEN** the server argv starts with `-hf org/repo:Q8_0`

#### Scenario: Engram shard at the top level
- **WHEN** a config has `model = "/m/a.gguf"` and `shard = "/e/ple.gguf_file"`
- **THEN** the server argv contains `--model /m/a.gguf --shard /e/ple.gguf_file` before any settings flag

### Requirement: One model source per config
A model config SHALL set exactly one of `model` (a local GGUF path) and `hf` (an `org/repo:QUANT` spec). It SHALL NOT set the other llama-server model sources `hf_repo`, `hf_file`, `model_url` or `docker_repo`, because llamactl cannot find a local file for them. `shard` SHALL only be used with `model`, not with `hf`. A config that breaks these rules SHALL fail to load with a `ConfigError` naming the keys.

#### Scenario: Neither source
- **WHEN** a config has neither `model` nor `hf`
- **THEN** loading it raises a `ConfigError` that names `model` and `hf`

#### Scenario: Both sources
- **WHEN** a config has both `model` and `hf`
- **THEN** loading it raises a `ConfigError` saying only one is allowed

#### Scenario: Unsupported source
- **WHEN** a config has `hf` and `model_url`
- **THEN** loading it raises a `ConfigError` that names `model_url`

#### Scenario: Engram with an hf model
- **WHEN** a config has `hf = "org/repo:Q4_K_M"` and `shard = "/e/ple.gguf_file"`
- **THEN** loading it raises a `ConfigError` saying `shard` needs `model`

#### Scenario: Bad file stays isolated
- **WHEN** `configs/models/` holds one valid config and one with neither `model` nor `hf`
- **THEN** `load_all` returns the valid model plus an error entry for the other file

### Requirement: Top-level keys are fixed per model id
A key set at the top level SHALL NOT be set again in `[settings]`, a backend section or a preset. The keys `model`, `hf` and `shard` SHALL only be set at the top level. A config that breaks either rule SHALL fail to load with a `ConfigError` naming the key and the section. A different engram quant therefore needs its own model config.

#### Scenario: Preset swaps the engram
- **WHEN** a config has top-level `shard` and `[presets.x]` sets `shard`
- **THEN** loading it raises a `ConfigError` naming `shard` and `presets.x`

#### Scenario: shard only in settings
- **WHEN** a config has `model` at the top level and `shard` in `[settings]`
- **THEN** loading it raises a `ConfigError` saying `shard` belongs at the top level

#### Scenario: Same key in two places
- **WHEN** a config has top-level `jinja = true` and `[settings] jinja = true`
- **THEN** loading it raises a `ConfigError` naming `jinja` and `settings`

### Requirement: Home-relative paths are expanded
llamactl SHALL expand a leading `~/` to the home folder of the user running llamactl in every string value of a model config: top-level, `[settings]`, backends and presets. It SHALL expand each list element and each comma-separated element of a string. llama-server receives values without a shell, and llama.cpp does not expand `~` for `-m` or `--shard`.

#### Scenario: Model path
- **WHEN** a config has `model = "~/LLM/a.gguf"` and the home folder is `/home/u`
- **THEN** the resolved `model` and the argv use `/home/u/LLM/a.gguf`

#### Scenario: Comma-separated shards
- **WHEN** a config has `shard = "~/e/a.gguf_file,~/e/b.gguf_file"` and the home folder is `/home/u`
- **THEN** the argv contains `--shard /home/u/e/a.gguf_file,/home/u/e/b.gguf_file`

#### Scenario: Other values untouched
- **WHEN** `[settings]` has `override_tensor = "per_layer_token_embd=CPU"`
- **THEN** the value reaches the argv unchanged

### Requirement: Local model files must exist
After `~/` expansion, `model` and every `shard` path (string, comma-separated string, or list) SHALL be absolute and SHALL name an existing file. Otherwise the config SHALL fail to load with a `ConfigError` naming the key and the path.

#### Scenario: Relative path
- **WHEN** a config has `model = "LLM/a.gguf"`
- **THEN** loading it raises a `ConfigError` saying `model` must be an absolute path

#### Scenario: Missing engram
- **WHEN** a config has `shard = "/e/missing.gguf_file"` and that file does not exist
- **THEN** loading it raises a `ConfigError` naming `shard` and `/e/missing.gguf_file`

### Requirement: Split completeness is left to llama.cpp
llamactl SHALL NOT require the other split files of a split `model` to exist. With an engram, one split may be absent on purpose: when an extra shard holds only `per_layer_token_embd.weight`, llama.cpp skips one missing split ("GGUF split %s not found, assuming it only holds the per-layer embedding table") and rejects anything else ("incomplete model: %zu split(s) skipped").

#### Scenario: Engram replaces the embedding split
- **WHEN** `model` names an existing `X-00001-of-00002.gguf`, `X-00002-of-00002.gguf` does not exist, and `shard` names an existing engram file
- **THEN** the config loads and the argv contains `--model` and `--shard` with those paths

### Requirement: Container mounts for local model files
When a config sets `model` or `shard`, a container launch (`run.py --container` and `llamactl.core.lifecycle.launch_container`) SHALL bind-mount the folder of each such file read-only at the same path (`-v DIR:DIR:ro`), once per distinct folder, besides the cache mounts. The server argv SHALL equal the native one. An `hf` config without `shard` SHALL get no extra mounts.

#### Scenario: Model and engram in two folders
- **WHEN** `model = "/m/q4/a.gguf"` and `shard = "/m/engram/e.gguf_file"` launch in a container
- **THEN** the command mounts `/m/q4:/m/q4:ro` and `/m/engram:/m/engram:ro`, and the argv names both paths unchanged

#### Scenario: Shared folder mounted once
- **WHEN** `model` and `shard` are both in `/m/x/`
- **THEN** the command mounts `/m/x:/m/x:ro` exactly once

### Requirement: find leaves fixed keys alone
Before planning or launching anything, `llamactl find` SHALL refuse with an error naming the key when a key it would tune (`ctx_size`, `n_cpu_moe` for MoE models, the KV cache types with `--cache`, the slot keys with `--slots`) is set at the top level. Top-level keys are fixed for the model id, and `--write` would add a second copy in `[settings]` that fails to load.

#### Scenario: Tuned key fixed at the top level
- **WHEN** a MoE config sets `n_cpu_moe = 30` at the top level and `find --write` runs
- **THEN** it exits with an error naming `n_cpu_moe` before any launch, and the model TOML is unchanged

#### Scenario: Untuned fixed key
- **WHEN** a config sets `jinja = true` at the top level and `find --write` runs
- **THEN** `find` runs, writes its tuned keys to `[settings]`, and the config still loads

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
