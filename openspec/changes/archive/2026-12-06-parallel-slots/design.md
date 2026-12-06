# Design

Validated against: native `llama-cpp-rocm-git` build 13022 (986cb96a8d), gfx1031,
model `qwen4-35b-a3b-mtp` (`n_cpu_moe = 34`).

## Context

See proposal.md (Why). Facts from the 2026-12-06 probe (total context 65536 in
every arm; evidence: `results/qwen4-35b-a3b-mtp/20261206T155710Z`, `…155730Z`,
`…155748Z` and `…155807Z-sweep-ctx.json`, committed with this change; re-derive with
`python -m llamactl sweep ctx qwen4-35b-a3b-mtp --values 65536 --no-generate --set parallel=4 [--set kv_unified=true [--set kv_unified_per_slot=16384]]`
and read the server log in `state/logs/`):

| arm | per slot (`/props` n_ctx) | attention KV | RS buffer | compute main / draft | VRAM |
|---|---|---|---|---|---|
| `parallel=1` | 65536 | 680+170, draft 128+32 MiB | 68.13 MiB | 416.57 / 91.33 MiB | 7.86 GiB |
| `parallel=4` | 16384 | same | 272.53 MiB | 415.64 / 69.14 MiB | 8.04 GiB |
| `parallel=4`, `kv_unified` | 65536 | same | 272.53 MiB | 441.57 / 224.05 MiB | 8.22 GiB |
| + `kv_unified_per_slot=16384` | 16384 | same | 272.53 MiB | same as unified | 8.22 GiB |

The RS and compute figures come from the server logs (not committed; the
command above reproduces them). VRAM, KV, per-slot context and the arms'
settings are in the committed JSON.

Relevant code today: `ArmResult.requested_ctx` is the settings' `ctx_size` and
`clamped` compares it with `/props`; `_measure_speed` and `_measure_fill` send
one request through the injected `env.http`; `find.search_moe` overrides
`ctx_size` per arm.

## Goals / Non-Goals

**Goals:**
- Answer "does this config give N agents C tokens each, and how fast do they
  run together" with the existing sweep and find machinery.
- Compare split vs unified KV at the same per-slot target and total KV.

**Non-Goals:**
- Concurrency in `bench` (server engine). Its depth ladder relies on one slot
  owning the prompt cache; N caches at N depths is a different design. It is
  planned as a later change (`docs/plan-fit-finder.md`, Later changes).
- Simulating real agent traffic (staggered arrivals, tool calls, cache reuse
  across turns). All N requests start together: the worst case for compute
  and the simplest to reproduce.
- Changing `plan`'s projection. `find` already corrects the projection with
  real launches. `llama-fit-params` (b13022) has `-np` but no `--kv-unified`
  flag, so it cannot project the unified layout's extra compute (+26 MiB main,
  +155 MiB draft in the probe); the docs say so (see Open Questions for RS).

## Decisions

**1. Per-slot target and slot count live on the arm result.** `ArmResult`
gets `slots` and `target_ctx`. `slots` comes from the server after load
(`/props` `total_slots`, else `len(/slots)`), not from the settings: `parallel`
unset or `-1` means auto (4 slots, unified), and a mismatch with an explicit
`parallel` fails the arm. `target_ctx` follows the spec rule (split:
`ctx_size / slots`; unified: `kv_unified_per_slot` or `ctx_size`). `clamped`
becomes `granted_ctx < target_ctx`. With one slot `target_ctx == ctx_size`, so
existing single-slot behaviour and tests stay unchanged.
*Assumption to verify in task 7.1:* b13022's `/props` has `total_slots`; the
`/slots` fallback covers it if not.
*Alternative:* compute the target in the CLI. Rejected: `find` and the line fit
also read `clamped`, so the rule must sit with the result.

**2. Both layouts are explicit.** Split arms set `no_kv_unified = true`
(`--no-kv-unified`), unified arms `kv_unified = true`. The mapper omits `False`
values, so `kv_unified = false` would send nothing and split would rely on the
default "unified only when `--parallel` is auto", which upstream can change.

**2b. Unified arms use `ctx_size = N × C` without `kv_unified_per_slot`.** This
keeps total KV equal to the split arm, so the comparison isolates the layout.
The probe showed `kv_unified_per_slot` changes no memory, only the per-slot cap,
so it adds no information to a fit sweep. Users can still add it with `--set`.

**3. Concurrency with a thread pool over the injected `http`.** N requests run
in `concurrent.futures.ThreadPoolExecutor(max_workers=N)`; `env.http` is a
blocking urllib call, which threads handle well, and no new dependency is
needed. Wall time is measured with `env.clock()` around the whole batch.
*Alternatives:* asyncio (would need an async HTTP client and a second fake
env); sequential requests (measures nothing about concurrency).
Fakes must be thread-safe; tests prove simultaneity with a
`threading.Barrier(N)` inside the fake handler (a sequential implementation
deadlocks the barrier and times out).

**3b. Equal generation per request.** Concurrent requests send the same
`max_tokens` with `ignore_eos = true` (the bench server engine already sends
`ignore_eos`), so no request stops early and per-request numbers compare.
*Assumption to verify in task 7.1:* llama-server honours `ignore_eos` on
`/v1/chat/completions` as on `/completion` (check `predicted_n == max_tokens`).

**3c. Two speed numbers.** End-to-end throughput (tokens / wall time, prefill
included) is what N agents experience; decode rate (sum of per-request
`predicted_per_second`) is what `n_cpu_moe` and the layout change. Wall time
alone would hide decode changes behind N prefills.

**4. Distinct prompts by first line.** Each request starts with
`Agent i of N.` followed by the same filler and question. A different first
token sequence prevents any prefix-cache match between slots (relevant for
unified KV), and the filler body needs no extra length.
*Alternative:* different filler offsets per request. Rejected: N × C tokens of
distinct filler may exceed the books, and it gains nothing.

**5. Fill is per slot and concurrent.** `/props` already reports the per-slot
context, so the existing fill sizing (`PCT% of granted`) gives the per-slot
size unchanged; the N requests reuse the sized text with distinct first lines.
VRAM/GTT are read once after the last response.

**6. CLI shape.**
- `sweep slots MODEL --slot-ctx C [--slots N…] [--layout split unified]`
  plus the common sweep options (`--fill`, `--max-tokens`, `--prompt-tokens`,
  `--build`, …). `--slots` default: `GlobalConfig.slots` (new key, default 4,
  validated as a positive integer).
- `sweep moe` and `find` gain `--slots N` and `--layout split|unified`
  (default `split`, the llama-server behaviour for explicit `-np`). Without
  `--slots` nothing changes: configs keep `parallel = 1`.
- Row output: the `ctx` column shows the context per slot; a new `slots`
  column; for N > 1 the `tg t/s` column holds the decode rate and the notes add
  `N req: e2e X tok/s; tg min Y mean Z; pp mean W`.
*Alternative:* only `--set parallel=N` on existing sweeps. Rejected: the user
would have to compute `ctx_size = N × C` and `clamped` would still be wrong.

**7. RS buffer parsing.** Extend the buffer regex kinds with `RS`
(`llama_memory_recurrent:      ROCm0 RS buffer size =   272.53 MiB`) into a new
`LoadFacts.rs_mib`; results JSON gets it through the existing dataclass
serialisation. Draft-context buffers on the same names keep summing as today.

**8. `find --slots N --write` writes a preset.** It stores the slot arm's keys
and the tuned keys in `[presets.agents-N]` (decided 2026-12-06), so the model's
single-user `[settings]` stay as they are; start it with
`run.py --preset agents-N`. Resolution order is `[settings]` → preset →
`[backends.<b>]`, so a backend section that sets one of those keys to a
different value would silently override the preset: `find` then writes nothing
and names the key. An equal value is no conflict. Without `--slots`, `--write`
behaves as today.
*Alternative:* `[settings]` (rejected: changes everyday launches to N slots
with `ctx/N` each); print only (rejected: loses the comment-preserving write).

## Risks / Trade-offs

- [The server queues requests when fewer slots than N are free, e.g. an MTP
  draft slot or a stuck request] → before sending, read the server's `/slots`
  endpoint (on by default in llama-server) and fail the arm if fewer than N
  idle slots exist.
- [End-to-end throughput depends on all requests starting together; one slow
  prefill skews wall time] → report decode rate and per-request min/mean next
  to it, and give every request the same prompt length.
- [MTP acceptance under load is noisier with greedy vs sampled output] → keep
  `temperature = 0` as the single-slot speed does; acceptance is reported, not
  judged.
- [A 4 × 64k fill prefills 256k tokens; slow] → document; `--fill-timeout`
  already exists and applies per batch.
- [Thread-safety of fakes] → the shared FakeEnv records under a lock; one test
  covers concurrency explicitly.

## Migration Plan

No migration. New flags are opt-in except `sweep slots`, which is new.
`configs/llamactl.toml` gains a commented `slots = 4` line. Rollback is a revert.

## Open Questions

- Does `llama-fit-params -np N` project the per-slot RS buffer? If not, `plan`
  under-projects multi-slot configs by about 68 MiB per extra slot on hybrid
  models; `find` still corrects it by measurement. Check with one
  `llama-fit-params` run at `-np 1` vs `-np 4` during implementation and record
  the answer in the docs; a margin can follow in a later change.
