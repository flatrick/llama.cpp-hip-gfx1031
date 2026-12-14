#!/usr/bin/env python3
"""
run.py — convenience launcher for a model config, in the foreground.

This repo's purpose is *finding* settings (see `python -m llamactl`); run.py
just starts llama-server with what a model config in configs/models/<id>.toml
says, using the exact same settings resolution and argv mapping as the sweeps:

  [settings] → [presets.<name>] → [backends.<backend>] → CLI overrides

Native is the default; --container runs the image instead (A/B builds).
For native ROCm, HSA_OVERRIDE_GFX_VERSION=10.3.0 is set only when the build has
no gfx1031 code (see llamactl.core.lifecycle.native_rocm_env).

Examples:
  python run.py -l
  python run.py -l --model qwen3.6-35b-a3b-mtp
  python run.py --model qwen3.6-35b-a3b-mtp
  python run.py --model qwen3.6-35b-a3b-mtp --preset thinking-unrestricted --ctx-size 131072
  python run.py --model qwen3.6-35b-a3b-mtp --set n_cpu_moe=30 --set cache_type_k=q8_0
  python run.py --model qwen3.6-35b-a3b-mtp --container --backend vulkan --dry-run
  python run.py --model qwen3.6-35b-a3b-mtp --preset thinking-budgeted --script qwen.sh
"""
from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

from llamactl.core.config import (
    ConfigError,
    GlobalConfig,
    ModelConfig,
    load_all,
    load_global,
    load_model,
    resolve_settings,
)
from llamactl.core.config_edit import parse_value
from llamactl.core.lifecycle import model_mounts, native_rocm_env, resolve_image
from llamactl.core.mapper import server_argv_groups
from llamactl.core.runtime import dri_passthrough_flags, find_runtime
from llamactl.core.script import render_script

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_DIR = SCRIPT_DIR / "configs"
MODELS_DIR = CONFIG_DIR / "models"
DEFAULT_HOST = "0.0.0.0"


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


# ── model config ──────────────────────────────────────────────────────────────

def load_model_config(model_arg: str) -> ModelConfig:
    """By id (configs/models/<id>.toml) or by path to a .toml file."""
    path = Path(model_arg) if model_arg.endswith(".toml") else MODELS_DIR / f"{model_arg}.toml"
    if not path.exists():
        names = sorted(p.stem for p in MODELS_DIR.glob("*.toml"))
        avail = ", ".join(names) if names else f"(none in {MODELS_DIR})"
        die(f"model config not found: {model_arg}\n  Available models: {avail}")
    try:
        return load_model(path)
    except ConfigError as exc:
        die(str(exc))
        raise  # unreachable; keeps type checkers happy


def cli_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Named CLI flags and --set pairs → settings keys (TOML key == flag name)."""
    out: dict[str, Any] = {
        "ctx_size": args.ctx_size,
        "cache_type_k": args.cache_k,
        "cache_type_v": args.cache_v,
        "temp": args.temp,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "repeat_penalty": args.repeat_penalty,
        "reasoning": args.reasoning,
        "reasoning_budget": args.reasoning_budget,
        "n_cpu_moe": args.n_cpu_moe,
        "model_draft": args.model_draft,
    }
    if args.prefill_assistant is True:
        out["prefill_assistant"], out["no_prefill_assistant"] = True, False
    elif args.prefill_assistant is False:
        out["prefill_assistant"], out["no_prefill_assistant"] = False, True
    for item in args.set:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            die(f"--set expects key=value, got {item!r}")
        out[key.strip()] = parse_value(raw)
    return out


def list_info(model_arg: str | None, preset_arg: str | None, backend: str | None) -> None:
    models, errors = load_all(MODELS_DIR)
    for path, err in errors.items():
        print(f"  (skipped {path.name}: {err})", file=sys.stderr)

    if model_arg:
        model = load_model_config(model_arg)
        if preset_arg or backend:
            try:
                settings = resolve_settings(model, preset_arg, backend or "", {})
            except ConfigError as exc:
                die(str(exc))
                return
            print(f"Resolved settings: {model.id}"
                  + (f" + preset '{preset_arg}'" if preset_arg else "")
                  + (f" + backend '{backend}'" if backend else ""))
            for k, v in settings.items():
                print(f"  {k} = {v}")
            return
        print(f"Presets for {model.id} ({model.name}):")
        if not model.presets:
            print("  (none)")
        for pname, pvals in model.presets.items():
            print(f"\n  {pname}\n    " + "  ".join(f"{k}={v}" for k, v in pvals.items()))
        return

    if preset_arg:
        print(f"Models with preset '{preset_arg}':")
        hits = [m for m in models if preset_arg in m.presets]
        for m in hits:
            print(f"  {m.id:<30}  {m.name}")
        if not hits:
            print(f"  (none — preset '{preset_arg}' not found in any model config)")
        return

    width = shutil.get_terminal_size().columns if sys.stdout.isatty() else None
    for line in format_rows(models, width):
        print(line)


def format_rows(models: list[ModelConfig], width: int | None) -> list[str]:
    """The model table: ID and Name as wide as their longest value, then Presets.

    With a `width`, the Presets column wraps between preset names and continues
    under its own column. A name longer than the column stays whole on its own
    line. `None` keeps one line per model (output that is not a terminal).
    """
    id_w = max([len("ID"), *(len(m.id) for m in models)])
    name_w = max([len("Name"), *(len(m.name) for m in models)])
    indent = id_w + 2 + name_w + 2
    col = None if width is None else max(width - indent, 1)
    rule = 30 if col is None else max(len("Presets"), min(30, col))
    lines = [f"{'ID':<{id_w}}  {'Name':<{name_w}}  Presets",
             f"{'─' * id_w}  {'─' * name_w}  {'─' * rule}"]
    for m in models:
        presets = ", ".join(m.presets) or "(none)"
        prefix = f"{m.id:<{id_w}}  {m.name:<{name_w}}  "
        if col is None:
            lines.append(prefix + presets)
            continue
        parts = textwrap.wrap(presets, width=col, break_on_hyphens=False,
                              break_long_words=False)
        lines.append(prefix + parts[0])
        lines.extend(" " * indent + part for part in parts[1:])
    return lines


# ── command building ──────────────────────────────────────────────────────────

# Commands are lists of groups: the first holds the program, each later group is
# one option with its value; flatten() gives the argv, the script puts one per line.

def container_groups(runtime: str, model: ModelConfig, settings: dict[str, Any], backend: str,
                  image: str, g: GlobalConfig, host: str, port: int) -> list[list[str]]:
    if backend == "rocm":
        devices = [["--device", "/dev/kfd"], ["--device", "/dev/dri"],
                   ["--group-add", "video"], ["--group-add", "render"]]
    else:
        dev, groups = dri_passthrough_flags()
        if not dev:
            die("no /dev/dri render or card nodes found")
        flat = dev + groups
        devices = [flat[i:i + 2] for i in range(0, len(flat), 2)]
    return [
        [runtime, "run", "--rm"], *devices,
        ["-v", f"{g.hf_cache}:/root/.cache/huggingface"],
        ["-v", f"{g.llama_cache}:/root/.cache/llama.cpp"],
        *model_mounts(model),
        ["-p", f"{port}:{port}"],
        [image], *server_argv_groups(model.fixed, settings, host, port),
    ]


def native_groups(binary: str, model: ModelConfig, settings: dict[str, Any],
                  host: str, port: int) -> list[list[str]]:
    return [[binary], *server_argv_groups(model.fixed, settings, host, port)]


def flatten(groups: list[list[str]]) -> list[str]:
    return [tok for group in groups for tok in group]


def container_cmd(runtime: str, model: ModelConfig, settings: dict[str, Any], backend: str,
                  image: str, g: GlobalConfig, host: str, port: int) -> list[str]:
    return flatten(container_groups(runtime, model, settings, backend, image, g, host, port))


def native_cmd(binary: str, model: ModelConfig, settings: dict[str, Any],
               host: str, port: int) -> list[str]:
    return flatten(native_groups(binary, model, settings, host, port))


def script_header(model: ModelConfig, preset: str | None, backend: str, mode: str,
                  argv: list[str] | None) -> list[str]:
    regen = shlex.join(["python", "run.py", *(argv if argv is not None else sys.argv[1:])])
    return [
        f"{model.id}: {model.name}",
        f"preset: {preset or '(none)'} · backend: {backend} · {mode}",
        f"generated from configs/models/{model.id}.toml; regenerate with:",
        f"  {regen}",
        "extra arguments are appended last and win, e.g. ./this.sh --temp 0.5",
    ]


def emit(groups: list[list[str]], env_extra: dict[str, str], args: argparse.Namespace,
         header: list[str]) -> None:
    """--script: write/print a bash script; --dry-run: print one line; else exec."""
    if args.script is not None:
        text = render_script(groups, env_extra, header)
        if args.script == "-":
            sys.stdout.write(text)
            return
        out = Path(args.script)
        out.write_text(text)
        out.chmod(0o755)
        print(f"wrote {out}", file=sys.stderr)
        return
    exec_cmd(flatten(groups), env_extra, args.dry_run)


def exec_cmd(cmd: list[str], env_extra: dict[str, str], dry_run: bool) -> None:
    if dry_run:
        prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_extra.items())
        print((prefix + " " if prefix else "") + shlex.join(cmd))
        return
    os.environ.update(env_extra)
    os.execvp(cmd[0], cmd)


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Start llama-server from a configs/models/<id>.toml config (foreground).",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__,
    )
    p.add_argument("--model", "-m", help="model id (configs/models/<id>.toml) or path to a .toml")
    p.add_argument("--backend", "-b", choices=["rocm", "vulkan"],
                   help="GPU backend (default: default_backend in configs/llamactl.toml)")
    p.add_argument("--container", action="store_true",
                   help="run the container image instead of the native binary")
    p.add_argument("--preset", "-p", metavar="NAME", help="named preset from the model config")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="any setting, e.g. --set n_cpu_moe=30 (repeatable)")
    p.add_argument("--ctx-size", type=int, metavar="N")
    p.add_argument("--cache-k", metavar="TYPE", help="KV cache type for K (sets cache_type_k)")
    p.add_argument("--cache-v", metavar="TYPE", help="KV cache type for V (sets cache_type_v)")
    p.add_argument("--temp", type=float, metavar="F")
    p.add_argument("--top-p", type=float, metavar="F")
    p.add_argument("--top-k", type=int, metavar="N")
    p.add_argument("--min-p", type=float, metavar="F")
    p.add_argument("--repeat-penalty", type=float, metavar="F")
    p.add_argument("--reasoning", choices=["on", "off", "auto"])
    p.add_argument("--reasoning-budget", type=int, metavar="N")
    p.add_argument("--prefill-assistant", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--n-cpu-moe", type=int, metavar="N")
    p.add_argument("--model-draft", metavar="PATH")
    p.add_argument("--port", type=int, help="default: port in configs/llamactl.toml")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--image", help="container image (implies --container)")
    p.add_argument("--binary", help="native llama-server (default: $LLAMA_SERVER_BIN or PATH)")
    p.add_argument("--dry-run", action="store_true", help="print the command, don't run it")
    p.add_argument("--script", nargs="?", const="-", metavar="PATH",
                   help="write the command as an executable bash script to PATH "
                        "(no PATH: print it to stdout); doesn't run it")
    p.add_argument("-l", "--list", dest="list_info", action="store_true",
                   help="list models/presets; filter with --model, --preset, --backend")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    preview = args.dry_run or args.script is not None
    try:
        g = load_global(CONFIG_DIR / "llamactl.toml")
    except ConfigError as exc:
        die(str(exc))
        return

    if args.list_info:
        list_info(args.model, args.preset, args.backend)
        return
    if not args.model:
        die("--model is required (see -l for available models)")

    backend = args.backend or g.default_backend
    port = args.port or g.port
    model = load_model_config(args.model)
    try:
        settings = resolve_settings(model, args.preset, backend, cli_overrides(args))
    except ConfigError as exc:
        die(str(exc))
        return
    if "ctx_size" not in settings:
        print("note: ctx_size not set; llama.cpp will use the model's trained context "
              "reduced by --fit if needed", file=sys.stderr)

    if args.container or args.image:
        runtime = find_runtime()
        if runtime is None:
            die("neither podman nor docker found in PATH")
            return
        image = resolve_image(model, backend, args.image)
        if not preview and subprocess.run([runtime, "image", "inspect", image],
                                               capture_output=True).returncode != 0:
            die(f"image '{image}' not found — build it with build.docker-{backend}.sh")
        emit(container_groups(runtime, model, settings, backend, image, g, args.host, port), {},
             args, script_header(model, args.preset, backend, f"container {image}", argv))
        return

    binary = args.binary or os.environ.get("LLAMA_SERVER_BIN") or shutil.which("llama-server")
    if not binary or not os.access(binary, os.X_OK):
        die("llama-server not found/executable; set LLAMA_SERVER_BIN or pass --binary")
        return
    env_extra: dict[str, str] = {}
    if backend == "rocm":
        if not preview and not Path("/dev/kfd").exists():
            die("/dev/kfd not present; ROCm GPU unavailable")
        env_extra = native_rocm_env(binary)
    emit(native_groups(binary, model, settings, args.host, port), env_extra, args,
         script_header(model, args.preset, backend, "native", argv))


if __name__ == "__main__":
    main()
