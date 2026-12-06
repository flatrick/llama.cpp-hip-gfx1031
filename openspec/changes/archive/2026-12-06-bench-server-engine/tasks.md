# Tasks

Each task ends green on `python -m pytest -q` and `pyright` (0 errors). One commit per
group unless a group's tasks have different purposes.

## 1. Bundled filler text

- [x] 1.1 Add `llamactl/data/filler-sources.toml` listing the seven books (eBook id, title, URL, filler position or none, sha256 of the normalized body), as in design decision 3. Compute the hashes from the copies already in `public-domain/`. Verify that a test loads the manifest and checks that the filler order is Moby Dick, Dracula, Frankenstein, Jekyll and Hyde.
- [x] 1.2 Add `llamactl/core/filler.py`:
  - body normalization: the text between the `*** START OF` and `*** END OF` markers, with LF line endings;
  - a cache lookup in `public-domain/` by eBook id, downloading any missing book (injectable fetcher);
  - hash check with a warning, and the filler sha256;
  - offline failure that names the missing URLs;
  - a slice helper returning `T[0:n]` and a `wrapped` flag.

  Verify with unit tests in `tests/llamactl/test_filler.py` using fake files and a fake fetcher: normalization, download, mismatch warning, offline error, slicing and wrap.
- [x] 1.3 One-off: build the filler from the cached books and count it with a running server's `/tokenize`. Record the token count and the filler sha256 in the README's bench section, and document `public-domain/` (git-ignored, filled on first use). Verify that the count is at least 262144 tokens.
  - Outcome (2026-12-06, b13022, Qwen3.6-35B-A3B tokenizer): 662,044 tokens, sha256 `8839d062…0931`. PASS. The one-off count was not kept; it is re-derived by every server-engine bench run (`filler.tokens`), and the committed `results/qwen3.6-35b-a3b-mtp/20261206T134322Z-bench.json` (`bench qwen3.6-35b-a3b-mtp --set ctx_size=32768 --set n_cpu_moe=36 --depths 0`) shows the same 662,044.

## 2. Shared server-request helpers (refactor, no behaviour change)

- [x] 2.1 Move `/tokenize` counting, `timings` parsing (`prompt_n`, `prompt_per_second`, `predicted_per_second`, `draft_n`, `draft_n_accepted`, `cache_n`) and the fill-prompt builder out of `core/sweep.py` into a shared module that `sweep.py` imports. Verify that the existing `tests/llamactl/test_sweep.py` passes unchanged, plus new tests for `cache_n` parsing.
- [x] 2.2 Switch `sweep --fill` to the bundled filler (design decision 3). Verify that sweep fill tests use the new text and that the README's `--fill` description still matches.

## 3. Server engine core (`llamactl/core/serverbench.py`)

- [x] 3.1 Implement default depths (0, 16384 doubling below `int(0.8 × granted) − N − M`, plus the cap) and the printed depth plan. Verify with unit tests covering the spec scenarios for 262144 (→ 0, 16384, 32768, 65536, 131072, 209075) and 16384 (→ 0, 12467).
- [x] 3.2 Implement the measurement loop on a fake `SweepEnv`:
  - one launch per variant with `parallel = 1`;
  - ascending depths, each a warm request `T[0:d]` (`n_predict: 1`) then a measure request `T[0:d+N]` (`n_predict: M`, `ignore_eos: true`, `cache_prompt: true`);
  - granted ctx read from `/props`;
  - the server stopped in `finally`.

  Verify with fake-server tests: depths reuse the cached prefix (`prompt_n` = N), and the server is stopped on success, on error and on `KeyboardInterrupt`, with partial rows returned.
- [x] 3.3 Fill in the row evidence:
  - acceptance from `draft_n_accepted` / `draft_n`;
  - `cache_n`;
  - VRAM/GTT snapshot after the measure request;
  - `cache miss` when `prompt_n > N` or `cache_n < d`, with pp omitted and tg kept;
  - the `filler_wrapped` flag.

  Verify with unit tests for the acceptance and cache-miss spec scenarios.
- [x] 3.4 Implement sampling modes: greedy sends `temperature: 0` with 1 rep by default; `config` sends no sampler fields, with 3 reps by default and mean ± stddev; `--reps` overrides. Verify with unit tests that inspect the fake server's request payloads and the aggregated rows.
- [x] 3.5 Run one launch per value for several `n_cpu_moe` / KV values. Verify with a unit test: two values → two launches → rows tagged per value.

## 4. `llamactl bench` CLI

- [x] 4.1 Add `--engine auto|server|llama-bench`, `--samplers greedy|config` and `--reps` to `bench_cli.py`, with engine selection (`spec_type` not `none`, or `model_draft` → server). Verify with `tests/llamactl/test_bench_cli.py` cases for the auto choice on MTP and plain settings, and for the explicit override.
- [x] 4.2 Server-engine summary: columns depth, pp t/s, tg t/s, accept, VRAM, GTT and flags, plus a header naming the engine and sampler mode. Results JSON: `engine`, `samplers` and per-depth rows; a missing `engine` in old files reads as `llama-bench`. Verify with summary and results tests (`test_bench_cli.py`, `test_results.py`).
- [x] 4.3 Document `--engine`, `--samplers` and the default depths in README (bench section) and AGENTS.md (bench line: "MTP-aware via server engine"), and update the tuning guide's speed paragraph. Verify that the documented commands match `python -m llamactl bench --help`.

## 5. `llamactl find` step 3

- [x] 5.1 Make `find_cli.py` step 3 use the same engine selection and print the server-engine summary for MTP winners. Its existing `--depths` / `--no-bench` still apply, and the payload records the engine. Verify with a `tests/llamactl/test_find_cli.py` case covering the spec scenario "MTP winner is timed through the server", plus the existing find tests.
- [x] 5.2 Update the README `find` section and the `docs/plan-fit-finder.md` progress for the new step 3. Verify that the README example output matches the new summary format.

## 6. Integration check on the GPU

- [x] 6.1 After checking `llamactl machine`, run `python -m llamactl bench qwen3.6-35b-a3b-mtp --depths 0 16384` on native b13022. Verify:
  - `prompt_n` = 512 at 16384 with no cache miss;
  - pp is near the spike's 188 t/s and tg near 36 t/s at 16k;
  - acceptance is reported;
  - the saved `-bench.json` has `engine: server`.
  - re-warmed repetitions (design decision 1, step 3): with `--samplers config` (3 reps), the 16384 row in the saved `-bench.json` has `rep_prompt_n` = [512, 512, 512] and `rep_cache_n` ≥ 16384 for every repetition, and is not flagged `cache miss`. If it is flagged, record `prompt_n` / `cache_n` and settle the open question in design.md's Risks.
  - Outcome (2026-12-06, run at the spike's settings `--set ctx_size=32768 --set n_cpu_moe=36`; results `20261206T124157Z-bench.json` greedy and `20261206T124610Z-bench.json` config):
    - `prompt_n` = 512 at 16384, `cache_n` 16384, no cache miss: PASS.
    - pp near 188 t/s: PASS (210.1).
    - tg near 36 t/s at 16k: **FAILED** (30.2 greedy, 27.0 ± 1.2 config). The 36 came from the spike, whose prompt text was not recorded; on the book filler, acceptance at 16k is 41% (greedy) / 31% (config) and tg is about 30. The target is left as planned.
    - acceptance reported: PASS (57/140, 41%).
    - `engine: server` in the saved result: PASS.
    - re-warmed repetitions: PASS. `rep_prompt_n` [512, 512, 512] and `rep_cache_n` [16384, 16384, 16384] at 16384 ([512, 512, 512] / [0, 0, 0] at depth 0), no flags.
- [x] 6.2 Run the same command with `--engine llama-bench` and record both curves (MTP gain per depth) in `docs/plan-fit-finder.md` Progress. Verify that the numbers in the doc match the saved results files.
  - Outcome: llama-bench `20261206T124829Z-bench.json`: pp 238.0 / 209.8, tg 31.4 / 29.9 t/s at 0 / 16384. The combined table is in `docs/plan-fit-finder.md` Progress. Done.

## Workflow follow-up

- Archive the change once implementation is reviewed, so the delta merges into `openspec/specs/llamactl/spec.md`.
