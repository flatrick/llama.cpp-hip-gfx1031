"""Build subsystem: source-ref resolution, snapshots, image/native builds.

Reimplements the legacy build.*.sh flow in Python. Short git/podman calls use
the blocking injected Runner (runtime.py); long build commands use StreamRunner;
the snapshot pipe uses Extractor. core never imports UI.
"""

from __future__ import annotations

import datetime
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from llamactl.core.lifecycle import DEFAULT_ROCM_IMAGE, DEFAULT_VULKAN_IMAGE, ServerInfo
from llamactl.core.registry import Artifact, add_artifact, load_registry, remove_artifact, save_registry
from llamactl.core.runtime import Runner, _default_runner, find_runtime

_BUILD_TAG_RE = re.compile(r"^b(\d+)$")

LLAMA_CPP_REMOTE = "https://github.com/ggml-org/llama.cpp.git"

ROCM_IMAGE_PREFIX = DEFAULT_ROCM_IMAGE.split(":")[0]      # "llama-cpp-gfx1031"
VULKAN_IMAGE_PREFIX = DEFAULT_VULKAN_IMAGE.split(":")[0]  # "llama-cpp-vulkan"
_IMAGE_PREFIXES = {"rocm-image": ROCM_IMAGE_PREFIX, "vulkan-image": VULKAN_IMAGE_PREFIX}

# cmake flags MUST mirror Dockerfile.rocm / Dockerfile.vulkan exactly.
ROCM_CMAKE_FLAGS = [
    "-DGGML_HIP=ON",
    "-DAMDGPU_TARGETS=gfx1030",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_PREFIX_PATH=/opt/rocm",
    "-DLLAMA_BUILD_BORINGSSL=ON",
]
# Native builds only: link statically so the copied binaries don't depend on
# libllama/libggml .so files inside the (deleted) temporary build directory.
NATIVE_EXTRA_CMAKE_FLAGS = ["-DBUILD_SHARED_LIBS=OFF"]
# Everything the finder runs, built from the same source so A/B numbers compare.
NATIVE_TOOLS = ("llama-server", "llama-bench", "llama-fit-params")

VULKAN_CMAKE_FLAGS = [
    "-DGGML_VULKAN=ON",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DLLAMA_BUILD_BORINGSSL=ON",
]


def _sanitize_tag(ref: str) -> str:
    """Mirror build.llama-ref.docker-rocm.sh sanitize_tag:
    replace [/:@ ] with '-', drop anything but [A-Za-z0-9._-], then strip
    any leading/trailing dashes produced by the substitution.

    The two passes are order-dependent: separator→dash MUST run before dropping
    disallowed chars so that '/' becomes '-' rather than being silently removed.
    Output is ASCII-only, satisfying Docker's tag character requirements."""
    s = re.sub(r"[/:@ ]", "-", ref)
    s = re.sub(r"[^A-Za-z0-9._-]", "", s)
    return s.strip("-")


def image_tag_for(target: str, ref: str) -> str:
    try:
        prefix = _IMAGE_PREFIXES[target]
    except KeyError:
        raise BuildError(f"not an image target: {target!r}") from None
    tag = _sanitize_tag(ref)
    if not tag:
        raise BuildError(f"ref {ref!r} sanitizes to an empty image tag")
    return f"{prefix}:{tag}"


class BuildError(Exception):
    """A build step failed (resolution, fetch, snapshot, compile, or registry)."""


def _select_latest_build_tag(ls_remote_output: str) -> tuple[str, str]:
    """Parse `git ls-remote --tags` output; return (tag, sha) of the highest
    b<NNNN> tag selected NUMERICALLY (lexical would order b9 after b1000).
    Tags containing but not equal to b<NNNN> (ci_*, fix-*-bNNNN-*) are rejected.
    """
    best_n = -1
    best_tag = ""
    best_sha = ""
    for line in ls_remote_output.splitlines():
        parts = line.split("\t")
        if len(parts) != 2:
            continue
        sha, ref = parts[0].strip(), parts[1].strip()
        peeled = ref.endswith("^{}")
        if peeled:
            ref = ref[:-3]
        if not ref.startswith("refs/tags/"):
            continue
        name = ref[len("refs/tags/"):]
        m = _BUILD_TAG_RE.match(name)
        if not m:
            continue
        n = int(m.group(1))
        # Prefer the peeled (^{}) line's sha: for an annotated tag it is the
        # commit we build/checkout, not the tag object.
        if n > best_n or (n == best_n and peeled):
            best_n, best_tag, best_sha = n, name, sha
    if not best_tag:
        raise BuildError("no build tag (b<NNNN>) found in remote tags")
    return best_tag, best_sha


@dataclass(frozen=True)
class ResolvedRef:
    sha: str
    build_number: str   # "" when not a b<NNNN> tag
    fetch_spec: str      # ref/sha to `git fetch`; "" for submodule
    display: str


def _sha_from_ls_remote(output: str) -> str:
    """First field of the (preferably peeled ^{}) line; '' if none."""
    plain = ""
    for line in output.splitlines():
        parts = line.split("\t")
        if len(parts) != 2:
            continue
        sha, ref = parts[0].strip(), parts[1].strip()
        if ref.endswith("^{}"):
            return sha
        if not plain:
            plain = sha
    return plain


def resolve_ref(
    ref: str,
    cache_dir: Path,
    submodule_dir: Path,
    runner: Runner = _default_runner,
) -> ResolvedRef:
    if ref == "submodule":
        res = runner(["git", "-C", str(submodule_dir), "rev-parse", "HEAD"])
        if res.returncode != 0:
            raise BuildError(f"submodule rev-parse failed: {res.stderr}")
        return ResolvedRef(res.stdout.strip(), "", "", "submodule")

    if ref == "latest-tag":
        res = runner(["git", "ls-remote", "--tags", LLAMA_CPP_REMOTE])
        if res.returncode != 0:
            raise BuildError(f"ls-remote failed: {res.stderr}")
        tag, sha = _select_latest_build_tag(res.stdout)
        return ResolvedRef(sha, tag, f"refs/tags/{tag}", f"latest-tag ({tag})")

    if ref.startswith("tag:"):
        name = ref[len("tag:"):]
        res = runner(["git", "ls-remote", LLAMA_CPP_REMOTE, f"refs/tags/{name}"])
        if res.returncode != 0:
            raise BuildError(f"ls-remote failed: {res.stderr}")
        sha = _sha_from_ls_remote(res.stdout)
        if not sha:
            raise BuildError(f"tag '{name}' not found on remote")
        build_number = name if _BUILD_TAG_RE.match(name) else ""
        return ResolvedRef(sha, build_number, f"refs/tags/{name}", ref)

    if ref.startswith("branch:"):
        name = ref[len("branch:"):]
        res = runner(["git", "ls-remote", LLAMA_CPP_REMOTE, f"refs/heads/{name}"])
        if res.returncode != 0:
            raise BuildError(f"ls-remote failed: {res.stderr}")
        sha = _sha_from_ls_remote(res.stdout)
        if not sha:
            raise BuildError(f"branch '{name}' not found on remote")
        return ResolvedRef(sha, "", name, ref)

    if ref.startswith("commit:"):
        sha = ref[len("commit:"):]
        if not sha:
            raise BuildError("commit ref is empty")
        return ResolvedRef(sha, "", sha, ref)

    raise BuildError(f"unrecognized ref spec: {ref!r}")


# StreamRunner: long commands. Yields stdout lines; raises BuildError on nonzero exit.
StreamRunner = Callable[[list[str], "Path | None"], Iterator[str]]
# Extractor: runs archive_cmd | extract_cmd into dest.
Extractor = Callable[[list[str], list[str], Path], None]


def _default_stream_runner(cmd: list[str], cwd: "Path | None" = None) -> Iterator[str]:
    proc = subprocess.Popen(
        cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            yield line.rstrip("\n")
    finally:
        proc.stdout.close()
        proc.wait()
    if proc.returncode != 0:
        raise BuildError(f"command failed (exit {proc.returncode}): {' '.join(cmd)}")


def _default_extractor(archive_cmd: list[str], extract_cmd: list[str], dest: Path) -> None:
    p1 = subprocess.Popen(archive_cmd, stdout=subprocess.PIPE)
    p2 = subprocess.Popen(extract_cmd, stdin=p1.stdout)
    if p1.stdout is not None:
        p1.stdout.close()  # allow p1 to receive SIGPIPE if p2 exits
    p2.communicate()
    p1.wait()
    if p1.returncode != 0 or p2.returncode != 0:
        raise BuildError(
            f"git archive | tar extraction failed "
            f"(git={p1.returncode}, tar={p2.returncode})"
        )


def _ensure_cache(cache_dir: Path, stream_runner: StreamRunner) -> None:
    if (cache_dir / ".git").exists():
        return
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--filter=blob:none", "--no-checkout",
           LLAMA_CPP_REMOTE, str(cache_dir)]
    for _ in stream_runner(cmd, None):
        pass


def export_snapshot(
    ref_spec: str,
    resolved: ResolvedRef,
    cache_dir: Path,
    submodule_dir: Path,
    dest: Path,
    stream_runner: StreamRunner = _default_stream_runner,
    extractor: Extractor = _default_extractor,
) -> None:
    if ref_spec == "submodule":
        src = submodule_dir
    else:
        _ensure_cache(cache_dir, stream_runner)
        for _ in stream_runner(
            ["git", "-C", str(cache_dir), "fetch", "--depth", "1",
             "origin", resolved.fetch_spec], None,
        ):
            pass
        src = cache_dir
    archive_cmd = ["git", "-C", str(src), "archive", "--format=tar", resolved.sha]
    extract_cmd = ["tar", "-x", "-C", str(dest)]
    dest.mkdir(parents=True, exist_ok=True)
    extractor(archive_cmd, extract_cmd, dest)


@dataclass(frozen=True)
class ToolchainStatus:
    ok: bool
    missing: tuple[str, ...] = ()


def detect_native_toolchain(
    target: str,
    which: Callable[[str], "str | None"] = shutil.which,
    path_exists: Callable[[str], bool] = lambda p: Path(p).exists(),
) -> ToolchainStatus:
    """rocm-native: cmake/ninja/hipcc + /opt/rocm + hipblas headers + libcurl dev.
    vulkan-native: cmake/ninja/glslc + vulkan headers + libcurl dev."""
    missing: list[str] = []

    def need_bin(name: str) -> None:
        if which(name) is None:
            missing.append(name)

    if target == "rocm-native":
        for b in ("cmake", "ninja", "hipcc"):
            need_bin(b)
        if not path_exists("/opt/rocm"):
            missing.append("/opt/rocm")
        hipblas_headers = ("/opt/rocm/include/hipblas/hipblas.h",
                           "/opt/rocm/include/hipblas.h")
        if not any(path_exists(p) for p in hipblas_headers):
            missing.append("hipblas-dev")
    elif target == "vulkan-native":
        for b in ("cmake", "ninja", "glslc"):
            need_bin(b)
        if not path_exists("/usr/include/vulkan/vulkan.h"):
            missing.append("libvulkan-dev")
    else:
        raise BuildError(f"not a native target: {target}")

    if not path_exists("/usr/include/curl/curl.h"):
        missing.append("libcurl-dev")

    return ToolchainStatus(ok=not missing, missing=tuple(missing))


def build_image(
    target: str,
    context_dir: Path,
    image_tag: str,
    repo_root: Path,
    runtime: str,
    stream_runner: StreamRunner = _default_stream_runner,
    no_cache: bool = False,
) -> Iterator[str]:
    dockerfile = "Dockerfile.rocm" if target == "rocm-image" else "Dockerfile.vulkan"
    cmd = [runtime, "build"]
    if no_cache:
        # Bypass the layer cache so the source is recompiled even when the build
        # context is byte-identical to a previous build of the same ref.
        cmd.append("--no-cache")
    cmd += ["-f", str(repo_root / dockerfile), "-t", image_tag, str(context_dir)]
    yield from stream_runner(cmd, None)


def _default_copier(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def build_native(
    target: str,
    src_dir: Path,
    out_dir: Path,
    stream_runner: StreamRunner = _default_stream_runner,
    copier: Callable[[Path, Path], None] = _default_copier,
) -> Iterator[str]:
    flags = ROCM_CMAKE_FLAGS if target == "rocm-native" else VULKAN_CMAKE_FLAGS
    build_dir = src_dir / "build"
    jobs = str(os.cpu_count() or 1)
    yield from stream_runner(
        ["cmake", "-S", str(src_dir), "-B", str(build_dir), "-G", "Ninja", *flags,
         *NATIVE_EXTRA_CMAKE_FLAGS], None,
    )
    yield from stream_runner(
        ["cmake", "--build", str(build_dir), "--target", *NATIVE_TOOLS, "-j", jobs], None,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for tool in NATIVE_TOOLS:
        copier(build_dir / "bin" / tool, out_dir / tool)
        yield f"copied {tool} → {out_dir / tool}"


@dataclass(frozen=True)
class BuildRequest:
    ref: str       # ref spec: submodule | latest-tag | tag:.. | branch:.. | commit:..
    target: str    # rocm-image | vulkan-image | rocm-native | vulkan-native
    no_cache: bool = False  # image builds only: pass --no-cache to force a full rebuild


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def run_build(
    request: BuildRequest,
    repo_root: Path,
    state_dir: Path,
    submodule_dir: Path,
    registry_path: Path,
    runtime: "str | None" = None,
    runner: Runner = _default_runner,
    stream_runner: StreamRunner = _default_stream_runner,
    extractor: Extractor = _default_extractor,
    copier: Callable[[Path, Path], None] = _default_copier,
) -> Iterator[str]:
    """Resolve → snapshot → build → register. Yields log lines. Raises BuildError
    on any failure (and writes no registry row). Always removes the temp context."""
    cache_dir = state_dir / "src-cache" / "llama.cpp"
    is_native = request.target.endswith("-native")

    yield f"Resolving {request.ref}…"
    resolved = resolve_ref(request.ref, cache_dir, submodule_dir, runner)
    yield f"Resolved {resolved.sha[:12]} (build {resolved.build_number or 'unknown'})"

    rt: "str | None" = None
    if is_native:
        status = detect_native_toolchain(request.target)
        if not status.ok:
            raise BuildError(
                f"native toolchain incomplete: missing {', '.join(status.missing)}. "
                f"Use a container target instead."
            )
    else:
        rt = runtime or find_runtime()
        if rt is None:
            raise BuildError("no container runtime (podman/docker) found")

    tmp_root = state_dir / "builds" / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    context = Path(tempfile.mkdtemp(dir=tmp_root))
    try:
        yield "Exporting source snapshot…"
        # Native builds cmake straight from the context root (`cmake -S <context>`),
        # so the source goes at the root. Image builds need it under a
        # `llama.cpp-src/` subdir because Dockerfile.rocm/.vulkan do
        # `COPY llama.cpp-src /llama.cpp` (the build context is the parent).
        export_dest = context if is_native else context / "llama.cpp-src"
        export_snapshot(request.ref, resolved, cache_dir, submodule_dir,
                        export_dest, stream_runner, extractor)

        if is_native:
            out_dir = state_dir / "builds" / resolved.sha / request.target
            try:
                yield from build_native(request.target, context, out_dir, stream_runner, copier)
            except BuildError:
                shutil.rmtree(out_dir, ignore_errors=True)
                raise
            artifact = Artifact(
                target=request.target, requested_ref=request.ref, sha=resolved.sha,
                build_number=resolved.build_number, built_at=_now_iso(),
                binary_path=str(out_dir / "llama-server"),
            )
        else:
            assert rt is not None  # set + checked in the container branch above
            tag = image_tag_for(request.target, request.ref)
            yield from build_image(request.target, context, tag, repo_root, rt,
                                   stream_runner, no_cache=request.no_cache)
            artifact = Artifact(
                target=request.target, requested_ref=request.ref, sha=resolved.sha,
                build_number=resolved.build_number, built_at=_now_iso(),
                image_tag=tag,
            )

        save_registry(registry_path, add_artifact(load_registry(registry_path), artifact))
        yield f"✓ Registered {request.target} {resolved.sha[:12]}"
    finally:
        shutil.rmtree(context, ignore_errors=True)


def delete_artifact(
    artifact: Artifact,
    state_dir: Path,
    registry_path: Path,
    runtime: "str | None" = None,
    runner: Runner = _default_runner,
) -> list[Artifact]:
    """Remove the image (podman rmi) or binary dir, then drop the registry row.
    Tolerates an already-missing image/binary (self-healing)."""
    if artifact.image_tag:
        rt = runtime or find_runtime()
        if rt is not None:
            runner([rt, "rmi", artifact.image_tag])  # ignore failure; may be gone
    if artifact.binary_path:
        shutil.rmtree(state_dir / "builds" / artifact.sha / artifact.target,
                      ignore_errors=True)
    remaining = remove_artifact(load_registry(registry_path), artifact.target, artifact.sha)
    save_registry(registry_path, remaining)
    return remaining


def is_in_use(
    artifact: Artifact,
    server: "ServerInfo | None",
    runtime: "str | None" = None,
    runner: Runner = _default_runner,
) -> bool:
    """Best-effort: container artifact ↔ running container image; native artifact
    ↔ /proc/<pid>/cmdline argv[0]. False (never raises) when it can't tell."""
    if server is None:
        return False
    if artifact.image_tag and server.mode == "container" and server.container_name:
        rt = runtime or find_runtime()
        if rt is None:
            return False
        res = runner([rt, "inspect", "--format", "{{.Config.Image}}", server.container_name])
        return res.returncode == 0 and res.stdout.strip() == artifact.image_tag
    if artifact.binary_path and server.mode == "native" and server.pid:
        try:
            with open(f"/proc/{server.pid}/cmdline", "rb") as f:
                argv0 = f.read().split(b"\0", 1)[0].decode()
            return argv0 == artifact.binary_path
        except OSError:
            return False
    return False
