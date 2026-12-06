# Proposal

## Why

Agentic coding is the main use of these configs, but every deep measurement
runs on book text, which gives MTP's low-end acceptance. A probe on 2026-12-06
showed code behaves differently: on code continuation and edits at ~8k depth,
acceptance is 80–88% and MTP lifts generation from ~27.5 to 40–43 t/s (+50%).
Neither `bench` nor `sweep --fill` can measure that today, and nothing compares
against a run without MTP.

## What Changes

- New code filler: a manifest `llamactl/data/code-sources.toml` of pinned,
  permissively licensed source files in four languages (Python, C, TypeScript,
  C++), each at a release tag or commit SHA with a sha256. Downloaded on first
  use into the git-ignored `code-filler/`, never committed, like the books.
- `bench --filler books|code` (default `books`): the server engine continues
  the code filler at each depth. Each row records the source file and language
  the measured text sits in, since the language changes with depth.
- `bench --draft N…`: one variant per MTP draft length (`spec_draft_n_max`);
  `0` launches with `spec_type = none`, the baseline that shows the MTP gain.
- `sweep --filler books|code` (default `books`): with `code`, `--fill` fills
  with code and asks an edit task: return a named function from the context
  with one change (copy-heavy, like agent edits).
- `sweep --thinking off|on|both`: per-request thinking switch
  (`chat_template_kwargs.enable_thinking`) for the speed sample and the fill;
  `both` measures twice per arm without a relaunch. Without it nothing is sent,
  as today. Rows record how much the model reasoned.
- Docs: tuning guide (MTP on code, with the probe), README (`--filler`,
  `--draft`, `--thinking`), plan (the open question about MTP on code).

## Capabilities

### New Capabilities

(none; the code workload extends the existing measuring commands)

### Modified Capabilities

- `llamactl`: `bench` gains the code filler and draft-length variants; `sweep`
  gains the code fill with the edit task and the thinking switch.

## Impact

- Code: `llamactl/core/filler.py` (code manifest, per-source tokens),
  `llamactl/core/serverbench.py` (filler choice, per-row source, `--draft`
  variants), `llamactl/bench_cli.py`, `llamactl/core/sweep.py` (edit task,
  thinking), `llamactl/sweep_cli.py`, `llamactl/cli_common.py`, `.gitignore`.
- Not changed: `find`, `plan`, `run.py`, the book filler and its results.
- Tests: fake fetcher and fake server, no GPU, no network.
- Evidence: `results/qwen4-35b-a3b-mtp/20261206T183000Z-probe-code-tasks.txt`
  (the probe script, source hashes and output) is committed with this proposal.
