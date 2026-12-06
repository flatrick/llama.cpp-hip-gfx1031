# Building llama-server images

Notes on the ROCm and Vulkan container builds, captured so recurring gotchas
don't have to be rediscovered. Measuring uses the native llama.cpp by default;
images exist to compare another llama.cpp revision or the Vulkan backend on the
same settings (`--build`, `--mode container` / `--image`); `llamactl build`
also makes static native builds of any revision. Both images compile
`llama-server` from a llama.cpp source snapshot via `Dockerfile.rocm` /
`Dockerfile.vulkan`, driven by the `build.docker-*.sh` and
`build.llama-ref.docker-*.sh` scripts (and `llamactl/core/builds.py`, which
mirrors their cmake flags).

## Build dependencies track the source revision

The build-time dependencies in the Dockerfiles **must match whatever the source
revision requires**. Bumping the source (`latest-tag`, a newer `tag:bNNNN`, …)
can introduce new build-time dependencies that an older snapshot didn't need.

### Vulkan requires `spirv-headers`

Recent `llama.cpp` (b9680 and newer) added this to
`ggml/src/ggml-vulkan/CMakeLists.txt`:

```cmake
find_package(SPIRV-Headers CONFIG REQUIRED)
```

Without the `spirv-headers` package, CMake configure aborts before compiling:

```
CMake Error at ggml/src/ggml-vulkan/CMakeLists.txt:14 (find_package):
  Could not find a package configuration file provided by "SPIRV-Headers"
```

`Dockerfile.vulkan` installs `spirv-headers` in the builder stage to satisfy this
(matching upstream's own `.devops/vulkan.Dockerfile`). The ROCm build is
unaffected because it doesn't build the Vulkan backend (`-DGGML_HIP=ON`, no
`-DGGML_VULKAN=ON`), so it never calls `find_package(SPIRV-Headers)`.

> If a Vulkan build suddenly fails at configure after bumping the pinned source,
> look for a new `find_package(... REQUIRED)` in the ggml-vulkan CMake and add the
> matching Ubuntu package to `Dockerfile.vulkan`. The native-build toolchain check
> lives in `detect_native_toolchain()` in `llamactl/core/builds.py`.

### ROCm: don't install Ubuntu's HIP/hipBLAS packages

`rocm/dev-ubuntu-26.04` ships ROCm 10.2 with hipBLAS and rocBLAS already
installed under `/opt/rocm` (`amdrocm-blas-dev10.2`: headers, libraries, CMake
configs, and rocBLAS kernels per GPU, gfx103x included). ROCm 10 package names
start with `amdrocm-`; the old `hipblas-dev` name is gone.

Ubuntu's own `libhipblas-dev` (7.1.0 in 26.04's universe) depends on Ubuntu's
HIP packages, which install headers into `/usr/include/hip`. ROCm's clang then
finds those headers, and every HIP file fails to compile:

```
/usr/include/hip/amd_detail/amd_hip_bf16.h:1671:27: error: use of undeclared identifier '__ocml_exp10_f32'
```

`Dockerfile.rocm` therefore installs no HIP or BLAS packages. If a hipBLAS
component is ever missing, install the matching `amdrocm-*` package from the
ROCm repo, never Ubuntu's `libhip*`/`libamdhip*`.

## Docker layer caching ("why did the build skip?")

Rebuilding an image from an **unchanged** source ref finishes in ~1 second with
every step shown as `CACHED` — including the expensive
`RUN cmake ... && cmake --build` layer. This is correct: the source snapshot is
byte-identical (it is produced with `git archive`, which yields deterministic file
contents and timestamps), so Docker reuses the already-compiled layer instead of
recompiling.

This is **not** cross-contamination between images. The ROCm and Vulkan images
share no layers — different base image and different build commands — so a ROCm
build can never seed a Vulkan build's cache. You can confirm an image is what it
claims to be:

| | Vulkan | ROCm |
|---|---|---|
| Base | `ubuntu:24.04` | `rocm/dev-ubuntu-26.04` |
| Size | ~700 MB (slim, multi-stage) | ~12 GB (single-stage) |
| Backend lib | `libggml-vulkan.so` → `libvulkan.so.1` | `libggml-hip.so` → `libamdhip64`/`rocblas` |

```bash
# what backend is actually inside an image?
docker run --rm --entrypoint ldd llama-cpp-vulkan:<tag> /usr/local/bin/llama-server | grep -iE 'vulkan|hip'
```

The Vulkan image is small because `Dockerfile.vulkan` is multi-stage: the compile
happens in a `builder` stage that is discarded, leaving only the binary and its
`.so`s. That can also make a build *look* like "nothing happened."

## Forcing a clean rebuild

To recompile the same ref from scratch (e.g. to rule out a stale cache), bypass
the layer cache:

- **llamactl core:** `build_image(..., no_cache=True)` (`BuildRequest(no_cache=True)`)
  passes `--no-cache`; native builds run in a fresh temporary context every
  time, so they are never cached.
- **Shell scripts:** `build.docker-vulkan.sh --force` / `build.docker-rocm.sh --force`
  rebuild even if the image already exists and add `--no-cache`.
- **Raw docker/podman:** `docker build --no-cache -f Dockerfile.vulkan -t <tag> <context>`.
