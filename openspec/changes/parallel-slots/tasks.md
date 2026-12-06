# Tasks

Every task ends with `python -m pytest -q` and `pyright` (0 errors), output
kept in full (tee to a file, never tail). One commit per group.

The probe results cited by this change were force-added in the commit that
added the change itself.

## 1. Docs correction

- [x] 1.1 Fix `docs/tuning-guide.md` (the `parallel` section, the "Where VRAM goes" context row, the `parallel ↑ (not unified)` table row) and the `parallel` line in `AGENTS.md`: split KV divides `ctx_size` across slots, recurrent state (~68 MiB per slot here) and unified-KV compute grow; cite the four results files and the re-derive command from design.md; note that `llama-fit-params` has no `--kv-unified` flag, so `plan` cannot project the unified layout; verify by `rg -n "multipl|full KV" docs/tuning-guide.md AGENTS.md` finding no remaining claim that slots multiply KV

## 2. Load facts: recurrent-state buffer

- [x] 2.1 Parse `RS buffer size` lines into `LoadFacts.rs_mib` in `llamactl/core/sweep.py`; add a test with the verbatim line `0.16.451.616 I llama_memory_recurrent:      ROCm0 RS buffer size =   272.53 MiB` and check results JSON contains `rs_mib`

## 3. Per-slot context target

- [x] 3.1 Add `slots` (from `/props` `total_slots`, else `len(/slots)`) and `target_ctx` to `ArmResult`; fail the arm when an explicit `parallel` differs from the server's count; make `clamped` compare `granted_ctx < target_ctx` (design decision 1); tests: auto parallel takes the server's 4, `parallel = 4` vs `total_slots = 2` fails naming both, split np4 ctx 65536 granted 16384 is not clamped, granted 8192 is clamped, unified with `kv_unified_per_slot` uses that value, single slot unchanged (existing tests pass untouched)
- [x] 3.2 Show the per-slot context and a `slots` column in `sweep_cli.format_row`; JSON arms carry `slots` and `target_ctx`; verify with a `format_row` test for a 4-slot arm

## 4. Concurrent speed and fill

- [x] 4.1 Add `slots` to `GlobalConfig` (default 4, positive integer, error names `slots`) and a `slots = 4` line in `configs/llamactl.toml` (the file lists its defaults uncommented and a test keeps it equal to them); tests in `test_config.py` for default, set value, and `0` / string rejected
- [x] 4.2 Read idle slots from `/slots` before a concurrent batch and fail the arm when fewer than N are idle; test with a fake `/slots` answer
- [x] 4.3 Concurrent speed in `sweep.py` for N > 1: N requests via a thread pool over `env.http`, distinct first lines `Agent i of N.`, equal `max_tokens` with `ignore_eos = true`, report fields from the "Concurrent speed report" requirement (`ArmResult` gains end-to-end throughput, decode rate, per-request min/mean tg, mean pp); make `FakeEnv` thread-safe; tests: a `threading.Barrier(4)` fake proves four requests are in flight with `ignore_eos`, the 160-token / 30-32-34-36 tok/s / 8 s / 90-130 case gives e2e 80, decode 132, min 30, mean 33, 360/520, one failing request fails the arm with its index in the error
- [x] 4.4 Concurrent fill for N > 1 (`_measure_fill`): N requests sized to PCT% of the per-slot context with distinct first lines, VRAM/GTT after the last; test with a Barrier fake that four ~8192-token fills run at once for 4 × 16384 at `--fill 50`
- [x] 4.5 Row notes for N > 1: `tg t/s` holds the decode rate, notes add `N req: e2e X tok/s; tg min Y mean Z; pp mean W`; `format_row` test

## 5. `sweep slots`

- [x] 5.1 Add `slot_arms(slots, slot_ctx, layouts)` (split: `no_kv_unified = true`, unified: `kv_unified = true`) and the `sweep slots` subparser (`--slot-ctx` required, `--slots` default from `GlobalConfig.slots`, `--layout split unified`); tests: `--slots 1 4 --slot-ctx 16384` gives `1 split`, `1 unified`, `4 split`, `4 unified` with the right `parallel`/`ctx_size`/layout key, and the mapped argv contains `--no-kv-unified` / `--kv-unified`; no `--slots` gives two arms at 4 slots
- [x] 5.2 Document `sweep slots` in `README.md` (usage, columns, split vs unified, the 4-slot default and `slots` key) and in the tools list of `AGENTS.md` and `openspec/config.yaml` context; verify the README example command parses (`python -m llamactl sweep slots --help`)

## 6. `--slots` on `sweep moe` and `find`

- [x] 6.1 `sweep moe --slots N --layout split|unified`: arms are slot arms (`parallel`, layout key, `ctx_size = N × --ctx-size`); suggested settings list those keys; test for `--slots 4 --ctx-size 32768 --values 34`
- [x] 6.2 `find --slots N --layout …`: launches are slot arms, `search_moe` / the dense search step the per-slot ctx and send the total, verdicts use the per-slot target; `--write` stores the slot keys and tuned keys in `[presets.agents-N]` and refuses (writing nothing, naming the key) when `[backends.<b>]` sets one of them to a different value; tests for both "Find for parallel slots" scenarios with a fake `verify` and a temp TOML, plus `[settings]` unchanged
- [x] 6.3 Update `README.md` (`find` and `sweep moe` sections) for `--slots`; verify `python -m llamactl find --help` and `sweep moe --help` show the options

## 7. Integration on the GPU

- [x] 7.1 Check `llamactl machine`, then run `python -m llamactl sweep slots qwen4-35b-a3b-mtp --slot-ctx 32768` and confirm: four requests overlap (server log shows four slots processing), MTP drafts under load (draft counts present), `predicted_n == max_tokens` for every request (`ignore_eos` honoured on chat completions), the slot count came from `/props` `total_slots` (or note the fallback), split vs unified VRAM differ as in the probe, no false `clamped`; commit the results JSON (force-add)
  - Done 2026-12-06: `results/qwen4-35b-a3b-mtp/20261206T172053Z-sweep-slots.json` and `…172435Z…` (the first lacks stored `target_ctx`/`clamped`, fixed in `196eaf9`). Slots 0–3 overlap in the server log; 640 = 4 × 160 tokens; `/props` has `total_slots` (checked with `python run.py --model qwen4-35b-a3b-mtp --set parallel=4 --ctx-size 16384`, then `curl :8080/props`: `total_slots = 4`, `n_ctx = 4096`)
- [x] 7.2 Run `llama-fit-params` for `qwen4-35b-a3b-mtp` at `-np 1` and `-np 4` (same memory settings) and record in `docs/tuning-guide.md` whether the projection includes the per-slot RS buffer, with the exact commands

## Workflow follow-up

- Run `openspec validate parallel-slots --strict`, then archive the change after review.
