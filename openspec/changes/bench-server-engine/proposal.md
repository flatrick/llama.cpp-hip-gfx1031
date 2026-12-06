# Proposal

## Why

`llamactl bench` times models with `llama-bench`, which has no speculative
decoding. For MTP models it under-reports the speed you actually get. On
Qwen3.6-35B-A3B-MTP at 64k, `find` reported 32.5 t/s generation while the
server measured 40.9 t/s with MTP. Its depth curve says nothing about MTP
acceptance as the context fills. "How fast it runs" is one of the four questions
this repo answers, so the headline number should come from the server that will
run the config.

## What Changes

- `llamactl bench` gains `--engine server | llama-bench`. The server engine:
  - launches `llama-server` once with the model's resolved settings, MTP
    included;
  - measures `pp<N> @ d` and `tg<M> @ d` at each requested depth, in ascending
    order;
  - reports MTP draft acceptance and VRAM/GTT at each depth;
  - stops the server.
- The numbers keep llama-bench's meaning, so both engines can be compared.
  Prompts are append-only token arrays sent to `/completion`, so the server's
  prompt cache reuses the previous depth. The deepest prefill is paid once per
  run, and `prompt_n` proves the cache hit. A spike on 2026-12-06 showed prefix
  reuse works on the hybrid Qwen3.6 MTP model: 512 new tokens processed on top of
  a 16k cached prefix.
- The default engine is `server` when the resolved settings use speculative
  decoding (`spec_type`, `model_draft`), and `llama-bench` otherwise. The flag
  overrides it. The output names the engine.
- `llamactl find` step 3 uses the same engine choice, so an MTP model's
  recommended config is timed with MTP.
- `bench` keeps `--n-cpu-moe` / `--cache` multi-value comparisons for the
  llama-bench engine. With the server engine, each value is a separate launch.
- Defaults (settled in design.md):
  - filler: natural prose from pinned public-domain books instead of the
    repeated filler sentence, which likely inflates MTP acceptance. The repo
    stores the books' Project Gutenberg URLs, not the books;
  - sampling: greedy by default for repeatable runs, with an option for the
    config's samplers;
  - depths: 0, then 16k doubling up to about 80% of the granted context; the deepest
    prefill dominates the run time (about 84 s for 16k at about 190 t/s).

No breaking changes. Models without speculative decoding keep today's
llama-bench behaviour by default.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `llamactl`: "Speed at context depths via llama-bench" becomes engine-aware,
  with a server engine that measures through `llama-server` (MTP, acceptance,
  per-depth memory). "One-shot find" times the winner with the engine that
  matches its settings.

## Impact

- **Code**:
  - `llamactl/bench_cli.py`: `--engine`, engine selection, summary output.
  - `llamactl/core/bench.py`: the server-engine measurement loop, or a new
    sibling module.
  - `llamactl/core/sweep.py`: reuse `fill_prompt`, `/tokenize`, `timings`
    parsing and launch/stop/VRAM helpers; possibly move them into a shared
    module.
  - `llamactl/find_cli.py`: step 3 engine choice.
- **Results**: `-bench.json` records the engine and the per-depth
  `prompt_n` / `cache_n`, draft counts and VRAM/GTT.
- **Runtime**: the server engine loads the GPU for the whole run, and long depths
  take minutes. Same safety rule as `sweep`: check `llamactl machine` first.
- **Dependencies**: no new packages. The server engine needs network access
  once to download the filler books, which are cached in `public-domain/`
  (git-ignored). No llama-benchy; it times from the client side,
  doesn't report acceptance, and needs a HuggingFace tokenizer.
- **Docs**: README, AGENTS.md (bench line) and the tuning guide's speed section.
