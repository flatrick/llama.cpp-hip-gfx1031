"""Shared plumbing for the llamactl subcommands: model/config loading, --set,
live budget, and the llama-fit-params projector."""
from __future__ import annotations

import argparse
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llamactl.core.config import (
    ConfigError,
    GlobalConfig,
    ModelConfig,
    load_global,
    load_model,
    resolve_settings,
)
from llamactl.core import filler
from llamactl.core.gguf import ModelFacts, model_facts, resolve_gguf_path
from llamactl.core.hostmem import MemInfo, host_budget_gib, read_meminfo
from llamactl.core.machine import GpuMem, budget_gib, read_gpu_mem
from llamactl.core.project import Projector


class CliError(Exception):
    """A user-facing problem; printed as `error: ...` with exit code 2."""


FILLER_KINDS = ("books", "code")


def load_filler(repo_root: Path, kind: str = "books") -> filler.AnyFiller:
    """The filler for deep prompts (`core/filler.py`): books from `public-domain/`,
    or code from `code-filler/`, downloading missing files. Raises CliError
    before anything is launched."""
    try:
        if kind == "code":
            return filler.load_code_filler(repo_root / "code-filler")
        return filler.load_filler(repo_root / "public-domain")
    except (filler.FillerError, OSError) as exc:
        raise CliError(str(exc)) from exc


def add_filler_arg(p: argparse.ArgumentParser, what: str) -> None:
    p.add_argument("--filler", choices=FILLER_KINDS, default="books",
                   help="books (public-domain prose, default) or code (pinned source "
                        f"files in Python, C, TypeScript and C++); {what}")


def parse_set(items: list[str]) -> dict[str, Any]:
    """`key=value` pairs; values parsed as TOML scalars, else kept as strings."""
    out: dict[str, Any] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise CliError(f"--set expects key=value, got {item!r}")
        try:
            out[key.strip()] = tomllib.loads(f"v = {raw}")["v"]
        except tomllib.TOMLDecodeError:
            out[key.strip()] = raw
    return out


def add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("model", help="model id (configs/models/<id>.toml)")
    p.add_argument("--backend", help="rocm | vulkan (default: llamactl.toml)")
    p.add_argument("--preset", help="apply a model preset first")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override any setting, e.g. --set cache_type_k=q8_0 (repeatable)")


def add_budget_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--reserve", type=float, metavar="GIB",
                   help="VRAM to leave for other processes (default: reserve_gb)")
    p.add_argument("--budget", type=float, metavar="GIB",
                   help="fixed model budget instead of total - used now - reserve")
    p.add_argument("--ram-budget", type=float, metavar="GIB",
                   help="fixed host RAM budget instead of MemAvailable now - ram_reserve_gb")


@dataclass
class ModelContext:
    repo_root: Path
    global_cfg: GlobalConfig
    model: ModelConfig
    backend: str
    settings: dict[str, Any]


def load_model_context(args: argparse.Namespace, repo_root: Path) -> ModelContext:
    try:
        global_cfg = load_global(repo_root / "configs" / "llamactl.toml")
        path = repo_root / "configs" / "models" / f"{args.model}.toml"
        if not path.exists():
            avail = ", ".join(sorted(p.stem for p in path.parent.glob("*.toml")))
            raise CliError(f"no model config {path}\n  available: {avail or '(none)'}")
        model = load_model(path)
        backend = args.backend or global_cfg.default_backend
        settings = resolve_settings(model, args.preset, backend, parse_set(args.set))
    except ConfigError as exc:
        raise CliError(f"config: {exc}") from exc
    return ModelContext(repo_root, global_cfg, model, backend, settings)


@dataclass(frozen=True)
class Budget:
    gib: float
    gpu: GpuMem | None
    reserve_gib: float
    fixed: bool
    # Host RAM: budget for resident memory (None when /proc/meminfo is unreadable
    # and no --ram-budget was given), the meminfo it came from, and the reserve.
    host_gib: float | None = None
    meminfo: MemInfo | None = None
    ram_reserve_gib: float = 4.0
    host_fixed: bool = False

    def describe(self) -> str:
        if self.fixed or self.gpu is None:
            return f"budget {self.gib:.2f} GiB (fixed)"
        g = self.gpu
        return (f"GPU {g.vram_total_gib:.2f} GiB · in use now {g.vram_used_gib:.2f} · "
                f"reserve {self.reserve_gib:.2f} → budget {self.gib:.2f} GiB for the model")

    def describe_host(self) -> str:
        if self.host_gib is None:
            return "RAM budget unknown (/proc/meminfo unreadable; pass --ram-budget GIB)"
        if self.host_fixed or self.meminfo is None:
            return f"RAM budget {self.host_gib:.2f} GiB (fixed)"
        m = self.meminfo
        return (f"RAM {m.total_gib:.2f} GiB · available now {m.available_gib:.2f} · "
                f"reserve {self.ram_reserve_gib:.2f} → budget {self.host_gib:.2f} GiB resident")


def live_budget(args: argparse.Namespace, global_cfg: GlobalConfig,
                proc_root: str = "/proc") -> Budget:
    reserve = args.reserve if getattr(args, "reserve", None) is not None else global_cfg.reserve_gb
    ram_reserve = global_cfg.ram_reserve_gb
    meminfo = read_meminfo(proc_root)
    fixed_ram = getattr(args, "ram_budget", None)
    host_gib = (float(fixed_ram) if fixed_ram is not None
                else host_budget_gib(meminfo, ram_reserve) if meminfo is not None else None)
    gpu = read_gpu_mem()
    if getattr(args, "budget", None) is not None:
        vram, fixed = float(args.budget), True
    elif gpu is None:
        raise CliError("cannot read GPU memory from sysfs; pass --budget GIB")
    else:
        vram, fixed = budget_gib(gpu, reserve), False
    return Budget(vram, gpu, reserve, fixed, host_gib=host_gib, meminfo=meminfo,
                  ram_reserve_gib=ram_reserve, host_fixed=fixed_ram is not None)


def model_gguf(ctx: ModelContext) -> Path:
    """The main GGUF: the config's `model` path as given, else `hf` resolved in
    the local caches (no network)."""
    if ctx.model.model_path is not None:
        return ctx.model.model_path
    hf = ctx.model.hf
    if hf is None:
        raise CliError(f"{ctx.model.path}: sets neither 'model' nor 'hf'")
    path = resolve_gguf_path(hf, ctx.global_cfg)
    if path is None:
        raise CliError(
            f"{hf} is not downloaded (looked in {ctx.global_cfg.llama_cache} and "
            f"{ctx.global_cfg.hf_cache}); start it once with run.py or "
            f"`llama-server -hf {hf}` to fetch it"
        )
    return path


def local_model(ctx: ModelContext) -> ModelFacts:
    path = model_gguf(ctx)
    try:
        return model_facts(path)
    except (OSError, ValueError) as exc:
        raise CliError(f"cannot read {path}: {exc}") from exc


def model_files(ctx: ModelContext, main: Path | None = None) -> list[dict[str, Any]]:
    """Evidence of the weights measured: path and byte size of the main GGUF and
    of each shard (e.g. an engram). `main` is the file `local_model` already found;
    without it the main file is looked up again. An `hf` model that is not in the
    caches is recorded with path and bytes None rather than failing the save."""
    if main is None:
        try:
            main = model_gguf(ctx)
        except CliError:
            main = None
    out: list[dict[str, Any]] = []
    for p in [main, *ctx.model.shards]:
        size: int | None = None
        if p is not None:
            try:
                size = p.stat().st_size
            except OSError:
                pass
        out.append({"path": str(p) if p is not None else None, "bytes": size})
    return out


def page_files(ctx: ModelContext, main: Path | None = None) -> tuple[Path, ...]:
    """The files --cold drops from the page cache and every result records the
    cached bytes of: the main GGUF, each shard and `model_draft` (when they exist)."""
    files = [f["path"] for f in model_files(ctx, main) if f["path"]]
    draft = ctx.settings.get("model_draft")
    if isinstance(draft, str) and draft:
        files.append(str(Path(draft).expanduser()))
    return tuple(Path(f) for f in files if Path(f).is_file())


def weight_files(ctx: ModelContext, main: Path | None = None) -> tuple[Path, ...]:
    """The page files without the shards: the main GGUF and `model_draft`. If
    these are not fully cached during a request that reads more than stream_gb,
    the weights stream (shard rows are read on demand by design)."""
    shards = {str(p) for p in ctx.model.shards}
    return tuple(p for p in page_files(ctx, main) if str(p) not in shards)


def add_cold_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--cold", action="store_true",
                   help="drop the model file, shards and model_draft from the page cache "
                        "before every launch (default: warm, whatever is cached)")


def make_projector(ctx: ModelContext, facts: ModelFacts, binary: str | None = None) -> Projector:
    exe = binary or shutil.which("llama-fit-params")
    if not exe:
        raise CliError("llama-fit-params not found in PATH (it ships with llama.cpp)")
    return Projector(exe, facts.path, shards=ctx.model.shards, backend=ctx.backend)


# ── registered builds (A/B) ───────────────────────────────────────────────────

def registry_path(repo_root: Path) -> Path:
    return repo_root / "state" / "registry.toml"


def find_artifact(artifacts: list[Any], spec: str) -> Any:
    """Match a build by sha prefix (≥7 chars), build tag (b13019), requested ref
    (tag:b13019, latest-tag) or image tag. Raises CliError when 0 or >1 match."""
    hits = [a for a in artifacts
            if (len(spec) >= 7 and a.sha.startswith(spec)) or spec in
            (a.build_number, a.requested_ref, a.image_tag, f"tag:{a.build_number}")]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise CliError(f"no registered build matches {spec!r} (see `llamactl builds`)")
    listing = ", ".join(f"{a.target} {a.sha[:12]}" for a in hits)
    raise CliError(f"{spec!r} matches several builds: {listing}; use a longer sha")


@dataclass(frozen=True)
class BuildTools:
    """What a registered build provides for the measuring commands."""
    mode: str                     # native | container
    server: str | None            # native llama-server path
    image: str | None             # container image tag
    fit_params: str | None        # llama-fit-params from the same build, if built
    bench: str | None             # llama-bench from the same build, if built
    label: str


def build_tools(repo_root: Path, spec: str) -> BuildTools:
    from llamactl.core.registry import load_registry
    a = find_artifact(load_registry(registry_path(repo_root)), spec)
    label = f"{a.target} {a.build_number or a.sha[:12]}"
    if a.image_tag:
        return BuildTools("container", None, a.image_tag, None, None, label)
    server = Path(a.binary_path)
    sib = {t: (str(server.with_name(t)) if server.with_name(t).exists() else None)
           for t in ("llama-fit-params", "llama-bench")}
    return BuildTools("native", str(server), None, sib["llama-fit-params"],
                      sib["llama-bench"], label)
