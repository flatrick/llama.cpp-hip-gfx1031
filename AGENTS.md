# Project Agent Rules

This repository is worked on through OpenCode with a local llama.cpp server.

## Hardware & Environment Context
- **GPU:** AMD RX 6700 XT (12 GB VRAM).
- **Backends:** ROCm and Vulkan.
- **Key Model:** Qwen3.5-9B GGUF.
- **Runtime:** Podman/Docker for ROCm/Vulkan; native binaries for Vulkan.

## Key Parameters & Performance
- **`--ctx-size`**: Single largest VRAM lever (pre-allocated KV cache). No effect on generation speed.
- **`--cache-type-k / --cache-type-v`**: 
  - *ROCm:* Use `f16`/`f16` for both to ensure flat VRAM and optimal speed. Anything else causes memory "creep" due to dequantization pool accumulation.
  - *Vulkan:* `q8_0` is the optimal choice (fast, byte-aligned reads). `f16` is slower than `q8_0` here.
- **`--batch-size`**: Increases prefill throughput; causes linear growth in peak VRAM (compute buffer).
- **`--ubatch-size`**: Lower values (e.g., 128/256) help mitigate peak VRAM spikes during long prefills.
- **`--flash-attn`**: Mandatory for context >4K to reduce memory scaling from $O(n^2)$ to $O(n)$.
- **`--parallel`**: Number of concurrent request slots. Each slot doubles KV cache VRAM footprint.
- **`-cram`**: CPU RAM prompt cache; speeds up repeated prefixes (e.g., system prompts) without GPU VRAM cost.

## Critical Gotchas & Warnings
- **ROCm Memory Pool:** On this hardware, non-`f16` KV types cause VRAM to grow as context fills because ROCm keeps dequantized copies in the HIP pool.
- **Vulkan Flat Pre-commitment:** Vulkan pre-commits all allocations at startup; VRAM is flat regardless of context fill.
- **CPU Load Spikes:** Sub-byte cache types (q4_x, q5_x) can cause CPU usage to spike (~600%) on this hardware as dequantization hits the CPU path via `-cram`.
- **Warmup Risk:** Using `--no-warmup` defers compute buffer allocation. A large first request may OOM even if the server starts successfully.
- **Prefill vs Generation:** Prefill is compute-bound (batchable); Generation is memory-bandwidth-bound (sequential).

## Developer Workflow
- **Build ROCm:** `bash build.docker-rocm.sh`
- **Build Vulkan:** `bash build.docker-vulkan.sh`
- **Test Upstream:** Use `build.llama-ref.docker-rocm.sh` to test new llama.cpp refs without touching the pinned submodule.
- **VRAM Analysis:** 
  - Use `vram_calc.py` for capacity planning.
  - Use `vram_inspect.py --delta` to see exact VRAM growth per request (crucial for ROCm).
- **Stress Testing:** Use `stress_test.py` to verify configuration stability and find OOM boundaries.

## Validation Rules
- After making code changes, propose the exact command to validate them.
- Prefer the smallest relevant validation first.
- If tests fail, summarize the failure before proposing a fix.

## Safety Rules
- Treat shell commands as sensitive.
- Do not run destructive commands unless explicitly approved.
- Never run `git commit`, `git push`, or delete files without approval.
