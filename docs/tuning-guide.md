# llama-server tuning guide

What each setting this repo tunes does to VRAM, speed and quality on an
RX 6700 XT (12 GB, `gfx1031`), for current llama.cpp (native build b13022,
submodule `7f6ead10`).

This guide explains *why* numbers move. To get the numbers for a model, don't
calculate by hand:

```bash
python -m llamactl plan MODEL           # llama.cpp's own projection, seconds, no launch
python -m llamactl sweep ctx|moe MODEL  # real launches: VRAM, GTT spill, host RAM, SSD reads, granted ctx, tok/s
```

Settings are written in model TOMLs with the flag name as the key
(`cache_type_k = "q8_0"` → `--cache-type-k q8_0`); see the README.

---

## Where VRAM goes

`llama-fit-params` (what `llamactl plan` runs) and the server's load log split a
model's GPU memory into three parts:

| Part | What it is | Scales with |
|------|------------|-------------|
| **model** | weights on the GPU | quantization; for MoE, how many layers' experts stay on the GPU (`n_cpu_moe`) |
| **context** | KV cache (and recurrent state for hybrid models) | KV: `ctx_size` × KV type × attention layers, whatever `parallel` is; recurrent state: per slot |
| **compute** | scratch buffers for a batch | `ubatch_size` (and the model's width) |

Plus a small runtime overhead per process. The budget this repo checks against is
`total VRAM − VRAM in use now − reserve_gb`, read live, because whatever the
desktop holds at the moment changes how much context fits.

Example, Qwen3.6-35B-A3B MTP UD-Q5_K_XL, 64k context, q8_0 KV, as projected by
`llama-fit-params` on b13022:

| `n_cpu_moe` | GPU total | model | context | compute | host RAM |
|---|---|---|---|---|---|
| 30 | 8.95 GiB | 7.73 | 0.73 | 0.50 | 17.0 GiB |
| 33 | 7.30 GiB | 6.08 | 0.73 | 0.50 | 18.7 GiB |

Each layer of experts moved to the CPU frees about 0.55 GiB of VRAM here.

**Measure per process, not system-wide.** `llamactl sweep` reads the server's
own `drm-memory-vram` and `drm-memory-gtt` from fdinfo. System-wide numbers
include the compositor, browser and anything else on the GPU.

**Spill is invisible in VRAM.** When an allocation no longer fits, the driver
backs it with system RAM (GTT). Reported VRAM then plateaus while generation
speed collapses. `sweep` flags a GTT increase as `spill?`, and comparing
measured VRAM with the projection shows the same thing.

**Streaming from storage is invisible too.** Weights the kernel dropped from
RAM are read back from the SSD on demand, and that also shows up only as lower
tok/s. Native `sweep` launches therefore run each server in its own cgroup
(`systemd-run --user --scope`) and report two more columns:

- `RAM`: the server's resident host memory, the largest sampled `anon + shmem`
  of its cgroup (GiB). Page cache is not counted: it is reclaimable. Process RSS
  is not used, because it counts mapped pages charged to other cgroups.
- `rd GB`: the most bytes one measured request (speed sample or `--fill`) read
  from storage (`read_bytes` in `/proc/<pid>/io`). Reads while loading are
  shown in the row's note (`host: load read …`) and never count. A batch of N
  concurrent requests is one delta divided by N.

Two verdicts follow from them, checked after `over` and before `tight`:

- `ram-over`: `RAM` is above the host budget (`MemAvailable − ram_reserve_gb`,
  or `--ram-budget`).
- `streaming`: `rd GB` is above `stream_gb` (`configs/llamactl.toml`, default
  3.0 GiB) **and** the model's CPU-side weights were not fully cached during
  that request. Reads alone don't decide: with an engram and `lazy_mode`, every
  request reads shard rows by design, more for longer prompts (a cold
  103k-token fill read 5.9–6.2 GB with free RAM while the main GGUF stayed
  cached). So `fincore` reads the cached bytes of the main GGUF and
  `model_draft` at the start and end of each measured request, and compares them
  with the `CPU_Mapped` weights of the load log minus the shards (0.5 GiB
  tolerance). The GPU-side part of the file is read once at load and may leave
  the cache at no cost. The row note shows `weights cached X of Y GB`. Evidence:
  `results/qwen4-35b-a3b-ple/20261213-task10.2-attribution-samples.txt` and
  `20261213-pressure-samples.txt` (5 s samples of per-file cache and reads).
  On `qwen4-35b-a3b-ple` (b13111, `n_cpu_moe 35`, `load_mode = "mmap"`,
  cold page cache, 3 runs each), an 8k-token request read 0.4–0.6 GB with free
  RAM, 6.3–7.9 GB under a 16 GiB cap and 10.8–12.3 GB under an 8 GiB cap.
  Regenerate with `python docs/probes/stream_summary.py qwen4-35b-a3b-ple`
  (row `read long GB`; results `results/qwen4-35b-a3b-ple/*-probe-stream-*.json`).

Without the scope (no `systemd-run`, no delegated memory controller) or in a
container, both columns show `-`, the note names the reason (`host: …`), and
neither verdict applies.

**Less RAM: `--ram-cap`.** `sweep ctx|moe|fit … --ram-cap 16 8` runs every arm
once per cap, with `MemoryMax` set to the cap and no swap on the server's
scope (labels `35 cap16G`, `35 cap8G`). That answers "how fast with N GiB left
for the model". A cap stands in for other programs taking RAM; it has not been
compared with real pressure from another program. A server the cap kills
(`oom_kill` in `memory.events`) is `fail` with the cap in the error. Without
the memory controller, `--ram-cap` stops before any launch.

**Cold or warm page cache: `--cold`.** By default (`warm`) a launch finds
whatever the kernel still caches of the model files, so a second run loads and
answers faster than the first. `--cold` drops the model file, shards and
`model_draft` from the page cache before every launch (`posix_fadvise`
`DONTNEED`: clean pages only, no root). Every result records `page_cache:
cold|warm` and, per arm, the bytes of each file cached just before launch
(`fincore`; `null` when `fincore` is missing or cannot read the file).

**Margins for memory the projection can't see.** `plan` adds each as a printed
`margin` line to every GPU total; `--extra GIB` replaces all of them:

| Setting | Margin |
|---|---|
| `spec_type = "draft-mtp"` | the MTP draft context, computed per row and shown as `draft` in GPU GiB (see `spec_type`), plus +0.75 GiB for VRAM growth during requests |
| `model_draft`, or another `spec_type` | +0.75 GiB (draft context) |
| a projector file next to the model, or `mmproj`, without `no_mmproj` | +1.10 GiB |
| `moe_cache_mib = N` (N > 0) | +N MiB (`--moe-cache-mib`: a GPU cache for the MoE experts kept on the CPU) |

---

## Where host RAM goes

The `Host` row of `llama-fit-params` has the same three parts: model (the
weights kept on the CPU, including any `shard` such as an engram), context and
compute. `llamactl plan` splits it into two columns:

| Column | What it is | Must fit RAM? |
|---|---|---|
| **resident** | host context + compute, plus the CPU-side weights when `load_mode` is not `auto`/`mmap` (unset counts as `auto`) | yes |
| **streamed** | CPU-side weights mapped from the file (`load_mode` unset, `auto`, `mmap`), and every `shard` in any load mode | no: the kernel drops these pages and reads them back from storage, at a speed cost |

The host RAM budget is `MemAvailable now − ram_reserve_gb` (`configs/llamactl.toml`,
default 4.0), or `--ram-budget GIB`. A row whose resident memory is above it is
marked `ram-over` and is never the suggestion, even when it fits VRAM. A larger
`n_cpu_moe` only moves more weights to the CPU, so `plan` then prints no
suggestion and, for `load_mode = "none"`, points to `load_mode = "mmap"`.

Example (b13111, `qwen4-35b-a3b-ple`, `n_cpu_moe 35`, ctx 130048): the Host row is
`38824 = 38615 + 0 + 209` MiB, of which the engram file is 20752 MiB. With
`mmap` that is 0.20 GiB resident and 37.71 GiB streamed; with `none` it is
17.65 GiB resident (the experts pinned) and 20.27 GiB streamed (the engram).
Re-derive the Host row with the model and engram paths from
`configs/models/qwen4-35b-a3b-ple.toml`:

```bash
llama-fit-params -m <…-00001-of-00002.gguf> --shard <…engram-Q8_0.gguf_file> \
  --ctx-size 130048 --batch-size 4096 --ubatch-size 2048 --n-cpu-moe 35 \
  --parallel 1 --flash-attn on --override-tensor per_layer_token_embd=CPU \
  --cache-type-k q8_0 --cache-type-v q8_0 -fit off -lv 4
```

---

## Parameters that decide fit

### `ctx_size` (`--ctx-size`)

The maximum tokens in one conversation (prompt + output). The KV cache is
allocated for the full size at startup, so this is the biggest VRAM lever after
the weights. Larger contexts don't slow generation by themselves, but filling
them makes prefill longer and attention per token more expensive.

The server can run a **smaller context than asked** (for example when `--fit`
reduces it), so check the granted value: `curl -s :8080/props | jq
.default_generation_settings.n_ctx`. `sweep` does this and marks such arms
`clamped`.

**Hybrid models** (Qwen3.5/3.6: SSM layers interleaved with attention, 1 in 4
layers here) keep a KV cache only for the attention layers, so their context
costs far less than a pure-attention model of the same size. For
Qwen3.6-35B-A3B: about 10 attention layers × 2 KV heads × 256 dims × K+V ≈ 10 KiB
per token at q8_0, and `llama-fit-params` projects 2.72 GiB of context at 262,144
tokens.

### `cache_type_k` / `cache_type_v`

Precision of the KV cache.

| Type | Bytes/element | vs f16 | Quality |
|------|--------------|--------|---------|
| `f16` | 2.000 | 100% | lossless |
| `q8_0` | 1.000 | 50% | near-lossless |
| `q5_1` | 0.688 | 34% | very good |
| `q5_0` | 0.625 | 31% | good |
| `q4_1` | 0.563 | 28% | good |
| `q4_0` | 0.500 | 25% | acceptable |

The KV cache shrinks in proportion on both ROCm and Vulkan. `q8_0` is the
default in this repo's configs: half the memory of `f16` at near-lossless
quality, with byte-aligned reads. 4-bit types are slower than `q8_0` because
unpacking costs more than the bandwidth saved.

**K and V differ in sensitivity.** Keys decide *which* tokens get attention, so
errors there shift attention to the wrong place. Values are averaged by the
attention weights, which dampens their errors. So V tolerates more quantization
than K: `q8_0`/`q4_0` keeps most of the quality of `q8_0`/`q8_0`.

| Task | K sensitivity | V sensitivity | Safe minimum (K/V) |
|------|--------------|--------------|--------------|
| Short Q&A (<4K tokens) | low | low | q4_0 / q4_0 |
| Code generation | medium | low | q8_0 / q4_0 |
| Long-document summarization | medium | medium | q8_0 / q5_1 |
| Multi-step reasoning | high | medium | q8_0 / q8_0 |
| Precise retrieval from deep context | high | high | q8_0 / q8_0 |

Compare on a model with `llamactl plan MODEL --cache f16 q8_0`.

### `n_cpu_moe` (`--n-cpu-moe`), `cpu_moe`

For mixture-of-experts models: keep the expert (FFN) weights of the first N
layers in system RAM; attention, shared weights, KV cache and the remaining
experts stay on the GPU. `cpu_moe = true` puts all experts on the CPU.

- **VRAM:** close to linear in N (about 0.55 GiB per layer on Qwen3.6-35B-A3B
  UD-Q5_K_XL; 41 layers, so `n_cpu_moe = 41` means all experts on CPU).
- **Speed:** each layer moved to CPU lowers generation speed, because those
  experts run on the CPU from system RAM. Only the active experts (8 of 256
  here) are read per token, which keeps a 35B MoE usable with most experts in RAM.
- **Quality:** none.

It trades directly against context: more context means fewer experts fit.
`llamactl plan MODEL` lists, per context, the smallest N that fits the budget;
`llamactl sweep moe` confirms with real loads and measures tok/s per N.

Setting `n_cpu_moe` turns off `--fit` (it creates tensor buffer overrides, which
`--fit` won't touch).

### `n_gpu_layers` (`--n-gpu-layers`, `-ngl`)

How many layers are on the GPU. `-1` (the default) means **auto**, not "all";
`all` (or `-2`) means all layers. Partial offload of dense layers is slow,
because every token waits on the CPU layers.

Any value other than `-1` turns off `--fit`. In this repo's configs leave it out,
and let `n_cpu_moe` (MoE) or `--fit` decide placement.

### `fit` / `fit_target` / `fit_ctx` (`--fit`, `--fit-target`, `--fit-ctx`)

llama.cpp's automatic memory fitting, **on by default**. At load it adjusts
*unset* arguments (context size, layer and expert placement) so the model fits
the free device memory minus `--fit-target` MiB (default 1024). `--fit-ctx`
(default 4096) is the floor below which it won't shrink the context; `-c 0` asks
for the full trained context.

- It **switches itself off** when `n_gpu_layers` is set to anything but `-1` or
  when tensor overrides exist (`n_cpu_moe`, `override_tensor`). It only logs:
  `failed to fit params to free device memory: n_gpu_layers already set by user to 999, abort`.
- It **never fails loudly**: when it can't fit, it warns and continues; no flag
  turns a bad fit into a non-zero exit.
- It can't prevent driver-level spilling into GTT.

`llamactl sweep fit MODEL --fit-target 1536 --fit-ctx 32768` launches with the
blocking settings removed and reports what it chose (context, layers on GPU,
weights on CPU).

### `parallel` (`--parallel`)

Number of server slots: how many requests the server runs at the same time
(for example several coding agents on one server). llama-server defaults to
**auto**: 4 slots sharing one unified KV cache. This repo's configs set
`parallel = 1` for single-user use, so the whole context belongs to one
conversation.

More slots **do not multiply the KV cache**. The total KV size is set by
`ctx_size`; the slots share it in one of two layouts:

- **split** (default for an explicit `--parallel N`): each slot gets a fixed
  `ctx_size / N`. Four agents with 32k each need `ctx_size = 131072`.
- **unified** (`--kv-unified`, default only when `--parallel` is auto): one
  pool of `ctx_size` that any slot can fill. One agent can use more than its
  share, but together they can't exceed `ctx_size`.
  `--kv-unified-per-slot N` caps each slot at N without changing memory.

`/props` reports the context **per slot** (`default_generation_settings.n_ctx`).

What does grow with slots (measured, native b13022, Qwen4-35B-A3B-MTP,
`n_cpu_moe = 34`, `ctx_size = 65536` in every case):

| | per slot | recurrent state | compute (main / MTP draft) | VRAM |
|---|---|---|---|---|
| `parallel = 1` | 65536 | 68 MiB | 417 / 91 MiB | 7.86 GiB |
| `parallel = 4`, split | 16384 | 273 MiB | 416 / 69 MiB | 8.04 GiB |
| `parallel = 4`, unified | 65536 | 273 MiB | 442 / 224 MiB | 8.22 GiB |

Attention KV was the same in all three (850 MiB, plus 160 MiB for the MTP
draft context). So on a hybrid model each extra slot costs its recurrent
state (about 68 MiB here), and unified KV costs about 180 MiB more compute
than split, most of it in the MTP draft context.

`llama-fit-params` (what `plan` runs) accepts `-np` but has no `--kv-unified`
flag, so `plan` cannot project the unified layout; real launches (`sweep`,
`find`) measure it. It does project the recurrent state per slot: at
`ctx_size = 65536` its context column is 918 MiB at `-np 1` (850 KV + 68
recurrent) and 1107 MiB at `-np 4`, +189 MiB against the +204 MiB the server
allocates. Evidence: `results/qwen4-35b-a3b-mtp/20261206T172600Z-fit-params-np1.log`
and `…-np4.log`, from

```bash
llama-fit-params -m <the model's first GGUF shard> --ctx-size 65536 --n-cpu-moe 34 \
  --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on --batch-size 1024 \
  --ubatch-size 256 --parallel 4 -fit off -lv 4      # and --parallel 1
```

Evidence: `results/qwen4-35b-a3b-mtp/20261206T155710Z-sweep-ctx.json`,
`…155730Z…`, `…155748Z…` (VRAM, KV buffers, context per slot). The recurrent
state and compute sizes are in the server log (`state/logs/`, not committed);
re-derive both with

```bash
python -m llamactl sweep ctx qwen4-35b-a3b-mtp --values 65536 --no-generate --set parallel=1
python -m llamactl sweep ctx qwen4-35b-a3b-mtp --values 65536 --no-generate --set parallel=4
python -m llamactl sweep ctx qwen4-35b-a3b-mtp --values 65536 --no-generate --set parallel=4 --set kv_unified=true
```

and read the `RS buffer size` and `compute buffer size` lines of each run's log.

**Speed with all slots busy** (same build and model, `n_cpu_moe = 34`, MTP on,
greedy, ~2k-token prompt and 160 generated tokens per request, all requests
sent at once by `sweep slots`):

| | per request tg | total decode | end-to-end | per request pp |
|---|---|---|---|---|
| 1 slot, ctx 130000 | 40.3 t/s | 40.3 t/s | | 251 t/s |
| 4 slots × 32k, split | 5.7–10.7 t/s (mean ~10.5) | 41.6–42.8 t/s | 14.1–14.8 t/s | 77–104 t/s |
| 4 slots × 32k, unified | 5.6–10.7 t/s (mean ~10.7) | 42.6–42.9 t/s | 14.4–14.5 t/s | 76–89 t/s |

On this setup four busy slots **share** about the speed of one: the total
decode rate barely moves, so each agent gets about a quarter. Why is not
established (a guess: the experts on the CPU, `n_cpu_moe = 34`, limit the
batch). End-to-end is all generated tokens over the wall time including the
four prefills. Split and unified run at the same speed; unified costs 0.34 GiB
more VRAM here (9.48 vs 9.14 GiB).

Evidence: `results/qwen4-35b-a3b-mtp/20261206T172053Z-sweep-slots.json` and
`…20261206T172435Z-sweep-slots.json` (two runs; ranges above span both), and
`…20261206T154730Z-sweep-moe.json` (the 1-slot row, arm 34). Re-derive with
`python -m llamactl sweep slots qwen4-35b-a3b-mtp --slot-ctx 32768` and
`python -m llamactl sweep moe qwen4-35b-a3b-mtp --ctx-size 130000 --values 34`.

### `ubatch_size` / `batch_size`

`batch_size` (default 2048) is how many prompt tokens are submitted per round;
`ubatch_size` (default 512) is how many go into one GPU dispatch. The compute
buffer is sized by `ubatch_size`, so a smaller ubatch lowers peak VRAM at some
prefill-speed cost. Neither affects generation speed. The configs here use
1024 / 256.

### `flash_attn` (`--flash-attn on|off|auto`)

Tiled attention: memory grows linearly with context instead of quadratically,
with identical results. Default is `auto`; the configs set `"on"`. Long contexts
on 12 GB need it.

### `spec_type` / `spec_draft_n_max` (`--spec-type`, MTP)

Speculative decoding. For MTP checkpoints (e.g.
`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`), `draft-mtp` uses the model's own
multi-token-prediction head to draft tokens; `spec_draft_n_max` caps drafted
tokens per step. It isn't a fixed speed-up: the gain depends on how many drafted
tokens are accepted. When acceptance is high (repetitive or predictable output,
e.g. code or structured text) generation can reach up to about 2x. When it is
low, the gain is small or negative, because rejected drafts still cost compute.
One example, measured on book text (Qwen3.6-35B-A3B-MTP, b13022, 32k, `n_cpu_moe = 36`): +25% at depth 0 (67% acceptance), about +1% at 16k greedy (41%), and −10% at 16k with the config's samplers (31%). `sweep` shows acceptance in its `draft`
column and `bench` per depth. Other types: `none`, `draft-simple`,
`draft-eagle3`, `draft-dflash`, `draft-dspark`, `ngram-*`.

**Draft length** (`spec_draft_n_max`, llama-server default 3). Each step yields
at most n + 1 tokens, so going from 2 to 3 can gain at most about a third, and
only when the third drafted token is often right. On the `sweep` speed request (about 2k tokens of one repeated sentence, then "write a Python function `merge_spans(spans)` … Output only code"), where the model thinks one sentence and then writes the function, it isn't
(Qwen4-35B-A3B-MTP, b13022, `n_cpu_moe = 34`, 32k per slot, greedy, 160
generated tokens per request, one run each):

| `spec_draft_n_max` | 1 slot tg | accepted/drafted | 4 slots total decode | 4-slot accepted/drafted |
|---|---|---|---|---|
| 2 | 39.7 t/s | 93/130 | 44.2 t/s | 370/529 |
| 3 | 37.9 t/s | 98/179 | 39.0 t/s | 385/747 |
| 4 | 33.1 t/s | 99/234 | 34.4 t/s | 369/1050 |

The accepted count stays at about 95 of 160 tokens; only the rejected drafts
grow, so read the accepted count, not the acceptance percentage. VRAM does not
change. On code at 8k depth with one slot, 3 was not faster than 2 either (see
**MTP on code** below). The model config keeps 2; its `agents-4` preset uses 3
as a bet on code work with all slots busy, which is not measured yet. What the speed request
generates: `results/qwen4-35b-a3b-mtp/20261206T180500Z-probe-speed-sample.txt`
(one request as `sweep` sends it, and one with thinking off: 71/84 accepted).
Evidence for the table:
`results/qwen4-35b-a3b-mtp/20261206T173631Z-sweep-slots.json` (n = 2),
`…173807Z…` (n = 3), `…173946Z…` (n = 4); re-derive with
`python -m llamactl sweep slots qwen4-35b-a3b-mtp --slot-ctx 32768 --slots 1 4 --layout split --set spec_draft_n_max=N`.

**MTP on code.** A probe on 2026-12-06 (native b13022, greedy, one slot, one
run each) used one source file per language (Python, C, TypeScript, C++). It
continued the file after 8000 tokens (raw `/completion`, 160 tokens). It also
asked in chat for a named function from about 26k characters of the file, with
its first local variable renamed (400 tokens), once with thinking off and once
with it on. Means over the four languages; in brackets the speed-up over no
MTP and the acceptance (accepted / drafted):

Qwen4-35B-A3B-MTP (MoE, `n_cpu_moe = 34`, ctx 32768):

| task | no MTP | n = 2 | n = 3 |
|---|---|---|---|
| continue @8k | 27.2 t/s | 41.0 t/s (×1.50, 80%) | 40.3 t/s (×1.48, 65%) |
| edit, thinking off | 27.7 t/s | 42.0 t/s (×1.52, 87%) | 40.2 t/s (×1.45, 68%) |
| edit, thinking on | 27.2 t/s | 36.9 t/s (×1.36, 65%) | 34.6 t/s (×1.27, 50%) |

Control: Qwen3.5-9B-MTP (dense, UD-Q5_K_XL, all layers on the GPU, same
probe):

| task | no MTP | n = 2 | n = 3 | n = 4 |
|---|---|---|---|---|
| continue @8k | 46.0 t/s | 78.7 t/s (×1.71, 92%) | 81.1 t/s (×1.76, 86%) | 79.7 t/s (×1.73, 81%) |
| edit, thinking off | 46.2 t/s | 83.1 t/s (×1.80, 100%) | 89.1 t/s (×1.93, 99%) | 90.2 t/s (×1.95, 97%) |
| edit, thinking on | 46.1 t/s | 73.4 t/s (×1.59, 82%) | 73.3 t/s (×1.59, 74%) | 68.2 t/s (×1.48, 65%) |

What this shows:

- **Code is MTP's good case**, unlike book text: +50% on the MoE model and up
  to about 2x on the dense one. The four languages differ little at this depth
  (per-language lines in the evidence files).
- **Thinking lowers acceptance**: reasoning text is less predictable than the
  code it leads to. It matters as much as the task does.
- **A longer draft rarely pays**: on the MoE model n = 3 is slower than n = 2
  in every task; on the dense model it gains only on edits with thinking off.
- **High acceptance does not give proportional speed**, because a verify step
  costs more than a plain decode step. Step cost ≈ tokens per verify step ÷
  speed-up, with tokens per step ≈ generated tokens ÷ (drafted ÷ n), assuming
  every step drafts n tokens. For edits with thinking off it is ×1.82 (n = 2)
  and ×2.10 (n = 3) on the MoE model, ×1.67, ×2.06 and ×2.50 (n = 2, 3, 4) on
  the dense one. The cost is about equal on both models, so the MoE model's
  experts in system RAM are not the main cost. It grows by about 0.4× per
  drafted token on both. *Hypothesis, not verified:* the MTP head produces its
  draft tokens one after another, so each extra drafted token adds a sequential
  pass. The dense model gains more mainly because it accepts more (100% vs 87%
  on edits at n = 2).

Evidence (probe script, source hashes and every output line):
`results/qwen4-35b-a3b-mtp/20261206T183000Z-probe-code-tasks.txt` and
`results/qwen3.5-9b-mtp/20261206T191500Z-probe-code-tasks.txt`; the means and
ratios above are computed from their per-language lines. The same workload at
real depths: `python -m llamactl bench MODEL --filler code --draft 0 2 3`;
agent-like edits with all slots busy: `sweep slots … --filler code --fill 50
--thinking both`.

**At real depths** (same model and build, `n_cpu_moe = 34`, greedy, one run
each). `bench --filler code --draft 0 2 3`, tg128 after 512 new tokens:

| depth (file at the cut) | no MTP | n = 2 | n = 3 |
|---|---|---|---|
| 0 (`argparse.py`) | 27.8 t/s | 35.5 t/s (53%) | 31.3 t/s (37%) |
| 16k (`argparse.py`) | 25.9 t/s | 38.4 t/s (80%) | 39.2 t/s (62%) |
| 64k (`btree.c`) | 22.6 t/s | 31.9 t/s (70%) | 28.3 t/s (49%) |

MTP at n = 2 gains +28% to +48% on code at every depth; n = 3 only ties at 16k
and loses at 0 and 64k. Evidence:
`results/qwen4-35b-a3b-mtp/20261206T192720Z-bench.json`; re-derive with
`python -m llamactl bench qwen4-35b-a3b-mtp --filler code --draft 0 2 3 --depths 0 16384 65536`.

`sweep slots --slot-ctx 32768 --slots 1 4 --layout split --filler code --fill 50
--thinking both` (`spec_draft_n_max = 2`, 160 tokens): the fill holds about
15.7k tokens and asks for `add_usage` from `argparse.py`, which starts 13,719
tokens before the end of the prompt.

| slots | thinking | speed sample tg (draft) | fill tg (draft) | reasoning chars (speed / fill) |
|---|---|---|---|---|
| 1 | off | 44.6 t/s (71/84) | 40.2 t/s (35/42) | 0 / 0 |
| 1 | on | 39.2 t/s (93/130) | 39.3 t/s (96/126) | 63 / 488 |
| 4 | off | 46.2 t/s total (386/496) | 22.8 t/s total (378/513) | 0 / 0 |
| 4 | on | 41.7 t/s total (348/573) | 22.5 t/s total (372/524) | 1249 / 2280 |

Read with care:
- With one slot and thinking off, the edit stops early: `add_usage` is four
  lines, so the fill's tg rests on about 20 verify steps. The manifest now
  names functions of at least 1000 characters (`_format_action` for
  `argparse.py`), so a rerun copies past the 160-token cap.
- With four slots the fill's decode rate halves and end-to-end throughput is
  2.0 tok/s (321 s wall for 640 tokens), with one request at 0.7 t/s. Likely
  cause, not verified: each request's decode overlaps the other slots'
  ~15.7k-token prefill (97 t/s per request), so this figure is prefill
  contention, not decode speed at depth. `bench` on all slots (plan, Later
  changes) is the measurement that separates the two.
- VRAM at the fill: 7.54 GiB (1 slot), 9.40 GiB (4 slots), no GTT growth.

Evidence: `results/qwen4-35b-a3b-mtp/20261206T194345Z-sweep-slots.json`.

It costs VRAM in three places, all of which `llama-fit-params` misses:

- **The MTP (nextn) layer weights**, loaded only with `draft-mtp`. That's about
  603 MiB for Qwen3.6-35B-A3B UD-Q5_K_XL. `n_cpu_moe` doesn't move them; keep them
  on the GPU, because every drafted token runs them.
- **A draft context as large as `ctx_size`.** Its KV type comes from
  `spec_draft_type_k/v` (`-ctkd`/`-ctvd`), which default to **f16** whatever
  `cache_type_k/v` is: 512 MiB at 262k for Qwen3.6-35B-A3B (1 layer, 2 KV heads,
  256/256 dims).
- **Its compute buffer**, 50 MiB at 16k and 148 MiB at 262k (ubatch 256).

The server logs the draft-context part as `[spec] estimated memory usage of MTP
context is … MiB`. Its `server projected` figure in `sweep` includes all three.
`llamactl plan` computes the draft context per row from the GGUF and the
settings (shown as `draft` in the GPU column):

- draft KV = `ctx_size` × the MTP layer's K+V per token (f16 unless
  `cache_type_k_draft`/`cache_type_v_draft` say otherwise), plus its
  compressed cache if the layer has one;
- draft compute ≈ `ubatch_size` × (0.1439 + 3.035e-6 × `ctx_size`) MiB;
- `h_nextn` = n_embd × hyper-connections × `batch_size` × 4 B.

On `qwen4-35b-a3b-ple` (b13111, ctx 130048, ubatch 2048) that is 1549 MiB
against 1546.5 MiB in the load log. The compute coefficients are fitted on
that model only. On top, `plan` adds +0.75 GiB because VRAM grew another
0.64–0.68 GiB during an 8.7k-token request (source not identified). Evidence
and the fit: design D8 of `openspec/changes/archive/2026-12-13-storage-streaming/` and
`results/qwen4-35b-a3b-ple/20261213-draft-fit-*.log`.

### `no_mmproj` (`--no-mmproj`)

Don't load the vision projector that `-hf` would otherwise fetch for multimodal
models. Set it when you don't need images: the projector takes more VRAM than
its file size (`plan` assumes 1.1 GiB when a projector file sits next to the
model and `no_mmproj` isn't set).

### `load_mode` (`--load-mode`)

How weights are loaded: `auto` (default: mmap unless a device can't use it),
`none`, `mmap`, `mlock`, `mmap+mlock`, `dio`. Replaces the removed `--no-mmap`
(`--no-mmap` = `load_mode = "none"`).

**Use `load_mode = "mmap"` for models with CPU-side weights** (`n_cpu_moe`,
`cpu_moe`, partial `n_gpu_layers`). With mmap, the weights kept on the CPU are
file-backed pages: they count as page cache, not as resident memory, and the
kernel can drop them and read them back from storage when RAM gets short. With
`"none"` they are copied into anonymous memory that no other process can use.

Measured on `qwen4-35b-a3b-ple` (b13111, `n_cpu_moe 35`, ctx 130048, cold page
cache unless noted, medians of 3 runs):

| | `mmap` | `none` |
|---|---|---|
| Resident RAM (cgroup anon + shmem) | 1.6 GiB | 19.0 GiB |
| Lowest system `MemAvailable` | 25.5 GiB | 8.2 GiB |
| Prefill, 8k tokens | 719 t/s (757 warm) | 764 t/s |
| Generation, first answer | 30.7 t/s (34.4 warm) | 34.4 t/s |
| Generation after the 8k prompt | 35.7 t/s | 36.1 t/s |

With free RAM, mmap is about as fast as `none` once the pages are cached, and
leaves 17 GiB more for other programs. Under a RAM cap it slows down instead
of failing: the 8k prefill drops to 221 t/s with a 16 GiB cap and 60 t/s with
an 8 GiB cap (`sweep --ram-cap` measures this). Regenerate the numbers with
`python docs/probes/stream_summary.py qwen4-35b-a3b-ple` (results
`results/qwen4-35b-a3b-ple/*-probe-stream-*.json`, first committed in
`4c716ca`).

### `lazy_mode` (`--lazy-mode`)

Reads the rows of certain large tensors, such as per-layer embeddings or an
engram (`shard`), from disk on demand instead of keeping them resident.
`auto` (default) does this only for tensors larger than 4 GiB; `on` does it
for all such tensors. It requires mmap. Set `lazy_mode = "on"` with engram
configs, together with `load_mode = "mmap"`.

On `qwen4-35b-a3b-ple` the engram is 20.27 GiB, and it streams in every load
mode. An uncached 8k-token request read 0.4–0.6 GB. With free RAM, a repeat of
the same short prompt read 0–0.02 GB because those rows were still cached
(phase `short2`, `proc_read_bytes`, in the probe results above); under a 16 or
8 GiB cap it read 0.14–0.46 GB. `plan` counts every shard as streamed, not
resident.

### `cram` (`-cram`, `--cache-ram`)

Prompt cache in system RAM, in MiB (default 8192; `0` disables). A request that
shares a prefix with an earlier one (system prompt, agent loop history) reuses
the cached state instead of re-running prefill. No VRAM cost. The configs use
2048.

### `no_warmup` (`--no-warmup`)

Skips the startup dummy run that allocates compute buffers. Startup is faster,
but a configuration that doesn't fit is then discovered on the first large
request instead of at startup. Leave warmup on when testing fit.

### `swa_full` (`--swa-full`)

For models with sliding-window attention, keep a full-size SWA cache instead of
the window. More VRAM; only matters for SWA models.

### `jinja` (`--jinja`)

Render the model's own chat template. Needed for models whose template handles
thinking tokens and tool calls (Qwen3.x). No VRAM or speed cost.

---

## Sampling parameters

They change output, not VRAM or speed. Use each model's recommended values;
the configs carry them per model and per preset.

- **`temp`**: scales logits before sampling. 0 = greedy; 0.6–1.0 is the usual
  range for chat and reasoning models.
- **`top_k`**: keep only the K most likely tokens (applied before top-p).
- **`top_p`**: keep the smallest set of tokens whose probability sums to P.
- **`min_p`**: drop tokens below `min_p ×` the top token's probability.
- **`presence_penalty`**: fixed penalty for any token already generated;
  discourages loops. High values cause topic-hopping.
- **`repeat_penalty`**: multiplicative penalty on recent tokens; 1.0 = off.

---

## Prefill vs generation

- **Prefill** (processing the prompt) is compute-bound and batched. Affected by
  `ubatch_size`/`batch_size`, `flash_attn`, and for MoE by how many experts run
  on the CPU.
- **Generation** (one token at a time) is memory-bandwidth-bound: every token
  reads the active weights and the KV cache. Affected by model size, active
  parameters (MoE), experts on CPU, KV type at large fill, and speculative
  decoding.

| Change | Prefill | Generation | VRAM |
|---|:---:|:---:|:---:|
| `ctx_size` ↑ | -- | -- (until filled) | ↑↑ |
| `ubatch_size` ↑ | ↑ | -- | ↑ |
| KV f16 → q8_0 | -- | ≈ | ↓ |
| KV q8_0 → q4_0 | -- | ↓ | ↓ |
| `n_cpu_moe` ↑ | ↓ | ↓↓ | ↓↓ |
| `spec_type = "draft-mtp"` | -- | ↑↑ (if accepted) | ↑ |
| `parallel` ↑ | ↓ per request when slots are busy | ↓↓ per request when slots are busy; total about unchanged (measured below) | ↑ (recurrent state per slot; more with unified KV) |

To measure it, `python -m llamactl bench MODEL` times both at context depths.
With speculative decoding (`spec_type`, `model_draft`) it uses the server
engine: `llama-server` with the config's own settings, so generation includes
whatever MTP gains or loses, and each depth reports the draft acceptance. Acceptance depends
on the text being continued, so deep prompts are natural prose (public-domain
novels), not a repeated sentence, or with `--filler code` pinned source files
(MTP's good case; see `spec_type`). `--draft 0 2 3` adds a run without MTP on
the same server, so the gain shows directly. The default greedy sampling repeats exactly;
`--samplers config` gives the number for the config's samplers.
`--engine llama-bench` shows the same model without MTP, so running both shows
the MTP gain per depth.

---

## Finding settings for a model

`python -m llamactl find MODEL --ctx N --fill 80 --write` does steps 3–6 below
in one go. By hand:

1. `python -m llamactl machine`: check what else holds VRAM right now.
2. Decide the context you want and the reserve you need for the rest of the
   desktop (`reserve_gb`, or `--reserve`).
3. `python -m llamactl plan MODEL`:
   - MoE: smallest `n_cpu_moe` per context;
   - dense: largest context per KV type;
   - per row: host RAM resident and streamed; `ram-over` rows are not suggested.
4. Confirm the suggestion with the `sweep` command `plan` prints, adding
   `--fill 90` to check the context once it is nearly full. Look at:
   - `VRAM` vs `proj`;
   - GTT (no `spill?`), also after the fill;
   - granted context (not `clamped`);
   - `RAM` and `rd GB` (no `ram-over`, no `streaming`);
   - `tg t/s`.
5. `python -m llamactl bench MODEL --n-cpu-moe ...` to see how much speed each
   offload step costs at the depths you use (MTP included for MTP configs).
6. Write the result into `configs/models/<id>.toml`. Each step's numbers are
   in `results/<model>/`.

To compare llama.cpp versions or backends on the same settings, build the
other revision with `llamactl build REF [--target vulkan-native]` and run the
same `find`/`sweep`/`bench` with `--build REF`.

---

## Troubleshooting

**Server exits during load.** `sweep` shows the log tail. Check:
- an out-of-memory error: lower `ctx_size`, raise `n_cpu_moe`, or free VRAM;
- `ROCm error: device kernel image is invalid` means `HSA_OVERRIDE_GFX_VERSION`
  is forced onto a build that only has gfx1031 code. Native launches through
  `run.py`/`llamactl` set it only for builds without gfx1031; check a build with
  `python -m llamactl machine` (gfx column).

**Loads, but generation is far slower than expected.**
- `sweep` shows `spill?` (GTT grew): it doesn't really fit; lower the context or
  raise `n_cpu_moe`.
- "only N/M layers on GPU" in the sweep row: `n_gpu_layers` is limiting or
  `--fit` moved layers to the CPU.

**Granted context smaller than configured.** `--fit` reduced it (look for
"context size reduced from"), or the model's trained context is smaller.

**HTTP 400 on a large prompt.** The prompt plus `max_tokens` exceeds the granted
context.

**A config with `vram_budget_gb` errors out.** It was replaced by `reserve_gb`
(VRAM to leave free); the budget is computed live.
