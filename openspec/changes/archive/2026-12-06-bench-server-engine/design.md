# Design

Validated against: native llama.cpp b13022 (`986cb96a8d`, AUR `llama-cpp-rocm-git`,
gfx1031), Qwen3.6-35B-A3B-MTP UD-Q5_K_XL, 2026-12-06.

## Context

See proposal.md for why. Relevant current state:

- `core/sweep.py` already launches and stops `llama-server` through `SweepEnv`
  (launch, health, http, vram, logs, stop). It sizes text with the server's
  `/tokenize` and reads the response's `timings`: `prompt_n`,
  `prompt_per_second`, `predicted_per_second`, `draft_n`, `draft_n_accepted`.
  `--fill` measures one depth per launch with a repeated filler sentence.
- `core/bench.py` and `bench_cli.py` wrap `llama-bench -o jsonl`.
  `default_depths()` returns `{0, min(32k, ctx)}`. `find_cli.py` step 3 calls
  llama-bench directly.

The spike measured on b13022, 32k context, `n_cpu_moe = 36`, greedy, using
`/completion` with token arrays (`timings.cache_n` is the reused prefix).
These numbers are unreproducible: the spike's prompt text and script were not
recorded and no result file exists. Treat them as indicative only; the
reproducible measurements are the committed results cited in
`docs/plan-fit-finder.md` (Progress).

| request | prompt_n | cache_n | result |
|---|---:|---:|---|
| prefix of 16000 tokens | 16000 | 0 | pp 191 t/s, 83.7 s |
| same prefix + 512 new tokens, generate 128 | 512 | 16000 | pp 188, tg 35.7, draft 73/107 |
| identical repeat of the previous request | 4 | 16508 | tg 36.0, draft 73/107 |

The third row matters for the design. The previous request ended with 128
generated tokens, so serving the same prompt again meant rolling back the
recurrent state. The hybrid model restored from a context checkpoint near the
end of the prompt and reprocessed only 4 tokens.

## Goals / Non-Goals

**Goals:**
- Server-engine rows mean the same as llama-bench's: `pp<N>` = N new tokens on
  top of d cached tokens, and `tg<M>` = M generated tokens at that depth.
- One launch per settings variant, with prefill cost ≈ the deepest depth, not
  the sum of all depths.
- Repeatable by default, with per-depth evidence: cache reuse, MTP acceptance,
  VRAM/GTT.

**Non-Goals:**
- Concurrency or throughput under several slots. The bench uses one slot.
- Chat-template or reasoning behaviour. Raw `/completion` measures the engine
  as served, not a chat client.
- Replacing llama-bench. It stays the engine for non-speculative settings and
  for multi-value A/B in one process.

## Decisions

### 1. Measurement loop: append-only token arrays on `/completion`

The filler is tokenized once with `/tokenize`, giving one token list `T`. For
each depth `d` in ascending order:

1. **Warm:** send `T[0:d]` with `n_predict: 1` (the spike's warm request). The server processes only what's
   new since the last depth, so `prompt_n` ≈ `d − previous d − N`.
2. **Measure:** send `T[0:d+N]` with `n_predict: M` and `ignore_eos: true`. Read
   `timings`: pp from `prompt_per_second` over `prompt_n` (expected N), tg from
   `predicted_per_second`, acceptance from `draft_n_accepted / draft_n`, and the
   cache check from `cache_n`.
3. **Repeat** for `--reps` > 1: each repetition re-sends the warm request
   `T[0:d]` first, then the measure request. At depth 0 a repeat is sent with
   `cache_prompt: false`. A pp sample counts only when `prompt_n == N`.

   *Changed during implementation.* The plan was to repeat the identical
   measure request. Row 3 of the spike shows why that doesn't work: an identical
   repeat reprocesses only about 4 tokens, so its `prompt_per_second` times 4
   tokens, not `pp<N>`, and a mean ± stddev over reps would mix the two.
   Re-warming makes every repetition process N new tokens on top of d cached
   ones. If the server can't roll back to d, decision 2's guard (`prompt_n` > N
   or `cache_n` < d) marks the row `cache miss` instead of reporting a wrong pp.
4. **Snapshot** VRAM/GTT (fdinfo) after the measure request.

Depth 0 skips the warm step. The next depth's warm request diverges from the
cache only after the generated tokens, which rolls back via a checkpoint, then
appends.

*Alternatives:*
- **Chat completions.** The template wraps the text, so the token prefix
  differs from what we sized and cache reuse becomes hard to reason about.
- **One full-length request per depth.** Simpler, but prefill is paid at every
  depth: about 6 min for 64k alone. The spike showed reuse works, so this isn't
  needed.

### 2. A row is valid only if the cache hit

If a measure request reports `prompt_n` much larger than N (`cache_n < d`), the
server reprocessed the prefix. `prompt_per_second` then isn't `pp<N> @ d`. Such a
row is marked `cache miss`, with its pp shown as `-`. Its tg is still valid,
because generation happens at depth regardless. This guards against llama.cpp
changes to checkpoint behaviour.

### 3. Filler: pinned public-domain books, downloaded, never committed

The books are not committed. `llamactl/data/filler-sources.toml` lists them:

| eBook | Title | URL | In filler |
|---|---|---|---|
| 2701 | Moby Dick; Or, The Whale (Melville) | https://www.gutenberg.org/cache/epub/2701/pg2701.txt | 1st |
| 345 | Dracula (Stoker) | https://www.gutenberg.org/cache/epub/345/pg345.txt | 2nd |
| 84 | Frankenstein; or, The Modern Prometheus (Shelley) | https://www.gutenberg.org/cache/epub/84/pg84.txt | 3rd |
| 43 | The Strange Case of Dr. Jekyll and Mr. Hyde (Stevenson) | https://www.gutenberg.org/cache/epub/43/pg43.txt | 4th |
| 1727 | The Odyssey (Homer, tr. Samuel Butler) | https://www.gutenberg.org/cache/epub/1727/pg1727.txt | no |
| 132 | The Art of War (Sunzi, tr. Lionel Giles) | https://www.gutenberg.org/cache/epub/132/pg132.txt | no |
| 100 | The Complete Works of William Shakespeare | https://www.gutenberg.org/cache/epub/100/pg100.txt | no |

Each entry records its eBook id, title, URL, its position in the filler (or none),
and the sha256 of its normalized body. Normalized means the text between the
`*** START OF` and `*** END OF` markers, with LF line endings. Hashing the body,
not the file, survives Gutenberg regenerating its headers.

The filler is the four novels in that order, about 2.8 MB or roughly 650k
tokens, so default depths for a 262k context never wrap. Narrative prose is
closest to real use. Shakespeare's drama repeats speaker labels every turn, which
would inflate draft acceptance. The Art of War is mostly numbered maxims and
commentary. Those three stay listed so they're easy to fetch for later
experiments.

At first use, the server engine looks for each book in `public-domain/`
(git-ignored), using a file named by eBook id; a copy saved there by hand under
another name is also found by the eBook id in its Gutenberg header. It downloads
any missing book from its URL and prints what it fetches. It then checks the body
hash and builds the filler in memory: concatenated bodies, with the Gutenberg
header and license removed. A hash mismatch is a warning, not an error: the run
continues, but the result records the mismatch. Every result records the filler's
sha256, so two runs are comparable only when it matches. With no network and no
cached copy, the server engine fails before launching the server, naming the
missing URLs. Depths beyond the filler's length repeat it from the start and set
`filler_wrapped` on the row.

*Alternatives:*
- **The repeated sentence.** It inflates acceptance (79% vs 68%, under
  different conditions).
- **The repo's own docs and code.** These drift as the repo changes.
- **Committing the books or a generated filler file.** That adds ~3–10 MB to
  history, and redistributing Gutenberg files has trademark/license conditions.
  Rejected in favour of URLs plus a hash.

### 4. Sampling: greedy by default, `--samplers config` for realism

The default measure request sends `temperature: 0`. The spike repeated acceptance
exactly (73/107 twice), so the default is `--reps 1`. With `--samplers config`,
the request sends no sampler fields, so the server uses the samplers it was
launched with from the model TOML (`temp`, `top_p`, `top_k`, `min_p`, penalties).
The default then becomes `--reps 3`, and rows report mean ± stddev. The engine
and sampler mode appear in the output header and in the results JSON.

### 5. Default depths: doubling from 16k up to about 80% of the granted context

Default depths are 0, then 16k, 32k, 64k and so on while below the cap, plus the
cap itself. The cap is `int(0.8 × granted_ctx) − N − M`. For a 262k config that
gives 0, 16k, 32k, 64k, 128k and about 209k. Because of decision 1, prefill costs
about the deepest depth once. On this machine that's still tens of minutes for
large contexts. Before starting, the run prints its depth plan and the prefill
it implies in tokens; after depth 0 it prints an estimated prefill time, based on
the measured depth-0 prefill speed (no speed is known before that). `--depths`
overrides it. `find` uses the same default, and its existing `--depths` /
`--no-bench` flags shorten it.

`granted_ctx` comes from `/props` after launch, as in `sweep`, because the server
may grant less than requested.

### 6. Engine choice and settings

- **`--engine auto` (default):** use `server` when the resolved settings contain
  `spec_type` (not `none`) or `model_draft`; otherwise use `llama-bench`.
  Explicit `server` / `llama-bench` override it.
- **Launch settings:** the server engine launches with the model's resolved
  settings, forcing `parallel = 1` so one slot owns the cache. It keeps the
  configured `ctx_size`: the depths have to fit it, and the memory measured is
  the config's own.
- **`--n-cpu-moe` / `--cache` with several values:** the server engine runs one
  launch per value, one after another. llama-bench keeps its single invocation.
- **`--build` and `--binary`:** they select `llama-server` from the same build,
  as `sweep` already does.

### 7. Code layout

- **New module `llamactl/core/serverbench.py`:** the loop from decision 1. It
  takes a `SweepEnv` (fakeable in tests) and returns rows.
- **Shared helpers:** `fill_prompt`, `_count_tokens` and `timings` parsing move
  out of `sweep.py` into a small shared module, or are imported from it.
  `sweep --fill` switches to the bundled filler too.
- **`bench_cli.py`:** `--engine`, `--samplers`, and a summary that shows
  `accept` and `vram` columns for server rows.
- **`find_cli.py` step 3:** calls the same engine-selection function.

## Risks / Trade-offs

- [llama.cpp changes checkpoint or prompt-cache behaviour] → Decision 2 marks
  cache misses instead of reporting wrong pp. A regression shows up as a row
  flag, not as silent wrong numbers.
- [Long default runs for large contexts (tens of minutes)] → Print the depth plan
  and its prefill tokens before starting, and an estimated time after depth 0.
  Ctrl-C stops the server, as `sweep` does, and keeps the rows measured so far.
  `--depths` shortens the run.
- [Filler tokenization at each start] → The whole filler (2.6 MB) is tokenized
  once per run: 0.5 s on b13022. Every result records the token count
  (`filler.tokens`), and the token ids don't depend on the depths run.
- [Greedy acceptance differs from real use] → Label the sampler mode in every
  output. `--samplers config` gives the realistic number.
- [A deep fill shows GPU memory growth or GTT spill] → The per-depth VRAM/GTT
  snapshot makes it visible. That's a feature, not a risk: it overlaps with
  `sweep --fill` evidence.
- [Gutenberg changes or removes a file] → The body hash detects changed text,
  and the result's filler hash keeps comparisons honest. A removed URL means
  re-pinning to a mirror. The books are public domain, so any faithful copy
  works.
- [Re-warmed repetitions may not resume exactly at d] → **Settled by 6.1 on
  b13022 (2026-12-06): they do.** The re-warm needs a context checkpoint at or
  before d. With `--samplers config` (3 reps) at depths 0 and 16384, the
  per-repetition counts were `prompt_n` [512, 512, 512] / `cache_n` [0, 0, 0] at
  depth 0 and `prompt_n` [512, 512, 512] / `cache_n` [16384, 16384, 16384] at
  16384, with no flags. If a later llama.cpp breaks this, decision 2's guard
  flags the row `cache miss`; the fallbacks would be to accept `prompt_n`
  slightly above N, or to take pp from the first repetition only.
- [First run needs network] → It's a one-off ~3 MB download, cached in
  `public-domain/`. A user can also drop the files there by hand.

## Migration Plan

No migration. `bench` keeps today's behaviour for models without speculative
decoding. MTP models switch to the server engine by default, and
`--engine llama-bench` restores the old numbers. Old `-bench.json` files lack the
`engine` field, so readers treat a missing engine as `llama-bench`.

