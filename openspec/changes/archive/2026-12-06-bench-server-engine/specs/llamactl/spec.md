# Spec Delta

## MODIFIED Requirements

### Requirement: Speed at context depths via llama-bench
With the `llama-bench` engine, `llamactl bench` SHALL run `llama-bench` with the model's placement, KV and batch settings mapped to llama-bench flags, at the requested depths, SHALL accept several `n_cpu_moe` or KV values in one run, SHALL stream one row per test from `-o jsonl`, and SHALL state when settings it cannot express (speculative decoding) are present.

#### Scenario: Compare offload values in one run
- WHEN `bench --engine llama-bench` is given `--n-cpu-moe 30 33`
- THEN llama-bench is invoked once with `-ncmoe 30,33` and the summary has a line per value and depth

### Requirement: One-shot find
`llamactl find` SHALL take its candidate from the projection (MoE: smallest `n_cpu_moe` for the target context; dense: largest context), SHALL confirm with real launches stepping one setting at a time from the candidate until the best setting whose verdict is `ok` (MoE: try fewer CPU layers after an `ok`, more after a failure; dense: step the context down), SHALL time the winner with the bench engine chosen for its settings unless disabled, and with `--write` SHALL store the tuned keys in the model TOML, preserving comments, in `[backends.<backend>]` when that section already sets the key and in `[settings]` otherwise.

#### Scenario: Projection was optimistic
- WHEN the projected `n_cpu_moe` measures `over` and one more CPU layer measures `ok`
- THEN `find` reports the larger value as the winner and `--write` stores it

#### Scenario: MTP winner is timed through the server
- WHEN the winner's settings contain `spec_type = "draft-mtp"`
- THEN `find` times it with the server engine and its speed lines include MTP acceptance

## ADDED Requirements

### Requirement: Bench engine selection
`llamactl bench` SHALL accept `--engine auto|server|llama-bench` (default `auto`). `auto` SHALL choose `server` when the resolved settings set `spec_type` to anything but `none`, or set `model_draft`, and `llama-bench` otherwise. The output header and the saved result SHALL name the engine used.

#### Scenario: MTP model defaults to the server engine
- WHEN `bench` runs without `--engine` on settings with `spec_type = "draft-mtp"`
- THEN the server engine is used and the header and `-bench.json` record `engine: server`

#### Scenario: Plain model keeps llama-bench
- WHEN `bench` runs without `--engine` on settings without `spec_type` or `model_draft`
- THEN llama-bench is used, as before

#### Scenario: Old results without an engine
- WHEN a saved `-bench.json` has no `engine` field
- THEN it is read as `engine: llama-bench`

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
The server engine SHALL build its prompts from the public-domain books in `llamactl/data/filler-sources.toml`, in the listed order, with the Project Gutenberg header and license text removed. It SHALL use copies cached in `public-domain/` and download missing ones from their URLs. The result SHALL record the filler's sha256. A row whose depth plus N exceeds the filler's token length SHALL be flagged `filler_wrapped`.

#### Scenario: Same filler across runs
- WHEN the server engine runs twice with the same build and model
- THEN both runs send identical token arrays for the same depth and record the same filler sha256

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
