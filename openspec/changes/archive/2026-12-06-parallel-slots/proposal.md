# Proposal

## Why

Agentic coding runs several agents against one llama-server, so a config must
fit and stay fast with N slots, each holding a usable context. llamactl only
measures one slot with one request. A probe on 2026-12-06 also showed that
`/props` reports the context per slot, so a split-KV arm is flagged `clamped`
although it is correct, and the docs wrongly say slots multiply the KV cache.

## What Changes

- New `llamactl sweep slots MODEL --slots N… --slot-ctx C [--layout split|unified…]`:
  one arm per slot count and KV layout, all aiming at C tokens per slot.
  Without `--slots` it uses 4, llama-server's auto slot count; `slots` in
  `configs/llamactl.toml` changes that default.
  Both set `parallel = N`, `ctx_size = N × C`; `split` sends `--no-kv-unified`,
  `unified` sends `--kv-unified`, so neither relies on llama-server's default.
- Concurrent speed: with N > 1 slots (as the server reports them), a sweep arm
  sends N simultaneous requests of equal length (`ignore_eos`) and reports
  end-to-end throughput, decode rate, per-request tok/s (min and mean),
  prefill tok/s, and MTP acceptance summed over the requests.
- Per-slot context target: an arm with N slots counts as `clamped` only when
  the context per slot is below its target C (`ctx_size / N` for split, the
  arm's `kv_unified_per_slot` or `ctx_size` for unified). Single-slot behaviour
  is unchanged.
- `sweep moe` and `find` accept `--slots N [--layout split|unified]` with
  `--ctx-size` / `--ctx` meaning context **per slot**; `find --write` then
  stores the result in a preset `[presets.agents-N]`, leaving the single-user
  `[settings]` unchanged.
- Load-log parsing records the recurrent-state buffer (`RS buffer size`), which
  grows per slot on hybrid models (68 MiB per slot measured), and results JSON
  carries the per-slot context and slot count.
- Docs: fix the `parallel` section and table in `docs/tuning-guide.md` and the
  `parallel` line in `AGENTS.md`; document `sweep slots` in `README.md`.

## Capabilities

### New Capabilities

(none; parallel slots extend the existing measuring commands)

### Modified Capabilities

- `llamactl`: measured sweeps gain the per-slot context target, concurrent
  speed and the `slots` sweep; `find` gains `--slots`; load-log facts gain the
  recurrent-state buffer.

## Impact

- Code: `llamactl/core/sweep.py` (arms, `clamped`, concurrent speed, RS
  parsing), `llamactl/sweep_cli.py` (`sweep slots`, `--slots`, columns),
  `llamactl/core/find.py` and `llamactl/find_cli.py` (`--slots`, `--write`),
  possibly `llamactl/plan_cli.py` / `core/project.py` if `llama-fit-params` does not
  project per-slot memory.
- Not changed: `bench` (server engine stays at `parallel = 1`, since one slot
  owns the prompt cache), `run.py`.
- Tests: fakes for N concurrent requests and multi-slot `/props`; no GPU.
- Evidence: the probe's four results files
  (`results/qwen4-35b-a3b-mtp/20261206T155710Z`, `…155730Z`, `…155748Z`,
  `…155807Z-sweep-ctx.json`) are committed in the same commit as this proposal.
