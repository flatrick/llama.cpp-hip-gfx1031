# Design

Validated against: native `llama-cpp-rocm-git` build 13022 (986cb96a8d), gfx1031,
model `qwen4-35b-a3b-mtp` (`n_cpu_moe = 34`, ctx 32768).

## Context

See proposal.md (Why). Probe 2026-12-06 (evidence and script:
`results/qwen4-35b-a3b-mtp/20261206T183000Z-probe-code-tasks.txt`; it lists the
eight candidate sources with their sha256): per language, raw `/completion`
continuation after 8000 tokens of one file, and a chat request to return a
named function with its first local variable renamed, thinking off and on.

| task | no MTP | n = 2 | n = 3 |
|---|---|---|---|
| continue @8k (4 langs) | 26.6–27.7 t/s | 40.5–41.6 t/s, 80–82% | 36.7–42.3 t/s, 55–73% |
| edit, thinking off | 27.6–27.8 t/s | 40.0–43.3 t/s, 84–91% | 39.9–40.9 t/s, 66–69% |
| edit, thinking on | 27.0–27.3 t/s | 35.6–39.1 t/s, 59–73% | 32.3–35.9 t/s, 43–54% |

Findings that shape the design:
- Languages differ little at this depth (acceptance 80–82% for continuation),
  but the language is still recorded per row, because depth moves the cut
  point from one file to the next.
- Thinking changes the result as much as the task does, so it needs a switch.
- High acceptance does not turn into proportional speed: at n = 2 an edit
  yields ~2.7 tokens per verify step but runs 1.55× faster than no MTP, so a
  verify step costs ~1.75× a plain step here. A no-MTP baseline is needed to
  state the gain at all, hence `--draft 0`.
- Control on a dense model fully on the GPU (qwen3.5-9b-mtp, same probe,
  `results/qwen3.5-9b-mtp/20261206T191500Z-probe-code-tasks.txt`): the step cost
  is about the same (1.64× at n = 2, 2.0× at n = 3, 2.4× at n = 4 for edits), so
  the CPU-side experts are not the main cost. It grows by ~0.4× per drafted
  token on both models (hypothesis: the draft tokens are produced one after
  another). The dense model gains more (1.8–1.96× on edits) mainly because it
  accepts more (99% vs 87%).

Current code: `core/filler.py` builds the book filler (manifest, cache dir,
download, body hash); `serverbench` tokenizes the whole filler once and takes
prefixes (`take`); `sweep._measure_fill` uses `text_prefix` + `FILL_QUESTION`;
`serverbench.variants` combines `--n-cpu-moe` and `--cache` values.

## Goals / Non-Goals

**Goals:**
- Measure MTP on code at depth in `bench`, on code edits in `sweep --fill`,
  with thinking on and off, and against a no-MTP baseline.

**Non-Goals:**
- A depth-vs-text control (same passage at different depths); it stays an
  open question in the plan.
- `bench` on all slots (separate later change).
- Thinking in `bench`: raw `/completion` applies no chat template, so there is
  no thinking to switch.
- Choosing models. The dense control (`qwen3.5-9b-mtp`) needs only its model
  config; deeper runs on it use `bench --filler code --draft 0 2 3 4`.

## Decisions

**1. Separate manifest and cache dir.** `code-sources.toml` and `code-filler/`
next to the book ones. The sources are not public domain, so `public-domain/`
would be the wrong name. Hash the whole file (LF-normalized): there is no
header to strip. *Alternative:* one manifest with a `kind` field (rejected:
the entries share almost no fields).

**2. Token array per source.** Tokenize each source (with its header line)
separately and concatenate. Then the source at any token position is exact,
and per-row language is a lookup. Concatenated tokens can differ from
tokenizing the joined text at the joins; that does not matter, since the
server receives token arrays. *Alternative:* tokenize the joined text and map
character offsets (rejected: needs detokenize round trips).

**3. Interleaved order.** Manifest order alternates languages (py, c, ts, cpp,
py, c, cpp, py) so shallow and deep depths both see several languages. Total
~1.44 MB, expected ~400k tokens, enough for 262k contexts without wrapping
(the token count is verified in task 6.1).

**4. Edit task by anchors.** Each source names one function (its first line,
unique in the file), chosen near the start of the file so small fills still
contain one. The function is a plain function or method with an ordinary first
local variable, and at least 1000 characters long (about 290 tokens), so the
copy outlasts `--max-tokens` and the cap, not the function's end, stops the
measurement (the first sweep run named a four-line function and measured only
about 20 verify steps). The fill picks the last anchor at least 6000 characters before
the end of the prefix, so the whole function is likely in context, and the
request asks for it back with its first local variable renamed: mostly copying,
like agent edits. Generation stays at `--max-tokens` (default 160): enough to
measure acceptance on the copy; a function longer than that is cut, which is
fine. *Alternative:* ask for "the last function above" (rejected: the model
must guess what counts, and the cut point may split a function).

**5. Thinking is per request.** `chat_template_kwargs.enable_thinking` changes
thinking without a relaunch (verified in the probe on b13022), so `both` costs
one extra request per arm, not a launch. The launch flag `reasoning` stays a
setting. Reasoning length is recorded in characters, since `timings` does not
split reasoning from content tokens.

**6. `--draft` as a variant axis.** Same shape as `--n-cpu-moe`/`--cache`:
every combination, one launch each. `0` maps to `spec_type = none` (and drops
`spec_draft_n_max`) because `spec_draft_n_max = 0` behaviour is not documented.

## Risks / Trade-offs

- [GitHub raw URLs change or rate-limit] → pinned refs never change content;
  sha256 catches drift; the cache dir means one download per machine.
- [The edit request's anchor sits far back in deep fills (up to one file,
  ~400 KB)] → realistic for agents; the arm records the distance in tokens.
- [Thinking-on output varies more] → greedy decoding as today; reasoning
  length recorded so runs can be compared.
- [`--thinking both` doubles fill time with `--fill`] → documented; a deep fill
  is reused from the prompt cache only if the prompts match, which they do
  except for the template kwarg, so expect a full prefill per mode.

## Migration Plan

Opt-in flags with today's behaviour as default. Results gain fields; old files
stay readable. Rollback is a revert.
