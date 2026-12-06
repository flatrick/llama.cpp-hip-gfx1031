# Spec Delta

## MODIFIED Requirements

### Requirement: Measured sweeps
`llamactl sweep` SHALL, for each arm, launch llama-server with the resolved settings plus the arm's override, wait for `/health`, record the server's own VRAM and GTT, the context granted by `/props`, the projection, and prefill and generation speed, and SHALL always stop the server. It SHALL refuse to start when anything already answers on the port, and SHALL classify each arm as `ok`, `tight`, `over`, `spill?`, `clamped`, `fit-failed` or `fail`.

#### Scenario: Server dies during load
- WHEN the server process exits before `/health` reports ready
- THEN the arm is `fail`, the error contains the tail of the server log, and the server is stopped

## ADDED Requirements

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
