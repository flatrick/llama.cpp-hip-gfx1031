# Spec Delta

## ADDED Requirements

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
