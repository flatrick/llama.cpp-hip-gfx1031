# Tasks

Every task ends with `python -m pytest -q` and `pyright` (0 errors), output
kept in full (tee to a file, never tail). One commit per group.

The probe cited by this change is force-added in the commit that adds the change.

## 1. Code filler sources

- [x] 1.1 Add `llamactl/data/code-sources.toml` with the eight probe sources (URLs and sha256 as in `results/qwen4-35b-a3b-mtp/20261206T183000Z-probe-code-tasks.txt`, LF-normalized), interleaved order (design decision 3), language, licence, repo path, ref, and one edit anchor per source near the file start; verify each anchor occurs exactly once with `grep -c -F` on the downloaded files; add `code-filler/` to `.gitignore` with a comment
- [x] 1.2 Code filler in `llamactl/core/filler.py`: load the manifest, cache in `code-filler/`, download missing files, per-language header line, sha256 check (warn + record), unique-anchor check, offline failure naming the URL; tests with a fake fetcher for all four "Code filler sources" scenarios; the book filler tests pass untouched

## 2. Bench on the code filler

- [x] 2.1 `bench --filler books|code` (default `books`) in `bench_cli.py`; the server engine tokenizes each source separately and concatenates (design decision 2), rows record source and language at position `d + N − 1`, results record `filler.kind`; tests for "Row names its language" (1000/2000/1000 tokens, depth 1500, N 512) and "Filler kind is recorded"; book runs unchanged (existing tests pass)

## 3. Draft-length variants

- [x] 3.1 `bench --draft N…` as a variant axis combined with `--n-cpu-moe`/`--cache`; `0` sets `spec_type = none` and drops `spec_draft_n_max`; labels `draft=N`; fail before launch without a speculative `spec_type`; tests for both "Draft-length variants" scenarios

## 4. Sweep: code fill and thinking

- [x] 4.1 `sweep --filler books|code` (default `books`): code fill with the edit request, last anchor ≥ 6000 characters before the prefix end, fill error naming the smallest sufficient percentage, arm records the function and its distance in tokens; works for N > 1 slots (same request per slot after the distinct first line); tests for both "Code edit task for the fill" scenarios and a 4-slot fill
- [x] 4.2 `sweep --thinking off|on|both`: `chat_template_kwargs.enable_thinking` on speed and fill requests, `both` measures off then on in one launch, record mode and summed `reasoning_content` characters, nothing sent by default; rows show one line per mode; tests for the three "Per-request thinking switch" scenarios

## 5. Docs

- [x] 5.1 README (`--filler`, `--draft`, `--thinking`), AGENTS.md tools lines, `openspec/config.yaml` context; tuning guide: MTP on code with the probe table and its evidence path, and the dense control (step cost about equal on both models, the draft-tokens-in-sequence explanation marked as a hypothesis); plan: update the open question "How does MTP do on a coding task?" with what the probe answered and what remains; verify `python -m llamactl bench --help` and `sweep moe --help` show the options

## 6. Integration on the GPU

- [x] 6.1 Check `llamactl machine`, then run `python -m llamactl bench qwen4-35b-a3b-mtp --filler code --draft 0 2 3 --depths 0 16384 65536` and confirm: sources downloaded and hashes match, the code filler's token count (record it; expect ~400k, no `filler_wrapped`), rows name languages, `draft=0` rows have no acceptance, MTP rows do; commit the results JSON (force-add)
- [x] 6.2 Run `python -m llamactl sweep slots qwen4-35b-a3b-mtp --slot-ctx 32768 --slots 1 4 --layout split --filler code --fill 50 --thinking both` and confirm: the edit request names a function present in the prompt, reasoning characters are 0 with thinking off and > 0 with it on, one launch per arm; record the results in the tuning guide and commit the JSON (force-add)

## 7. Verify follow-ups

- [x] 7.1 Delta spec: requirements "Fill draft acceptance" and "Code filler needs a prompt that uses it", each with scenarios and tests; `sweep` checks `--filler` before reading the config
- [ ] 7.2 Edit anchors: replace the struct (`llama-vocab.cpp`) and the destructuring function (`types.ts`) with plain functions that start with an ordinary local variable; verify each with `grep -c -F`
- [ ] 7.3 Edit anchors at least 1000 characters long, so the edit copy outlasts the 160-token cap; rule stated in the manifest and in design decision 4

## Workflow follow-up

- Run `openspec validate code-filler --strict`, then archive the change after review.
- Later, without code changes: `bench qwen3.5-9b-mtp --filler code --draft 0 2 3 4` to see whether the dense model's high acceptance holds at depth.
