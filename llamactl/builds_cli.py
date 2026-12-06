"""`llamactl build` / `llamactl builds` — other llama.cpp versions for A/B tests.

The system llama.cpp is the default for every measurement. A registered build
lets you run the same `sweep`, `find` or `bench` on another revision with
`--build <tag|sha|ref>`: native builds provide llama-server, llama-bench and
llama-fit-params from one source; image builds provide a container server.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from llamactl.cli_common import CliError, find_artifact, registry_path
from llamactl.core.builds import BuildError, BuildRequest, delete_artifact, run_build
from llamactl.core.config import ConfigError, load_global
from llamactl.core.registry import Artifact, load_registry

TARGETS = ("rocm-native", "vulkan-native", "rocm-image", "vulkan-image")
_BARE_TAG = re.compile(r"^b\d+$")
_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
_SHORT_SHA = re.compile(r"^[0-9a-f]{7,39}$")


def add_parser(sub: argparse._SubParsersAction, repo_root: Path) -> None:
    b = sub.add_parser("build", help="build another llama.cpp revision for A/B tests")
    b.add_argument("ref", help="b13100 | tag:NAME | branch:NAME | commit:SHA or a full "
                               "40-char SHA | latest-tag | submodule")
    b.add_argument("--target", choices=TARGETS,
                   help="default: <default_backend>-native")
    b.add_argument("--no-cache", action="store_true", help="image builds: rebuild every layer")
    b.set_defaults(repo_root=repo_root, func=run_build_cmd)

    ls = sub.add_parser("builds", help="list or remove registered builds")
    ls.add_argument("action", nargs="?", choices=["list", "rm"], default="list")
    ls.add_argument("spec", nargs="?", help="rm: build tag, sha prefix or ref")
    ls.add_argument("--yes", action="store_true", help="rm: actually delete")
    ls.set_defaults(repo_root=repo_root, func=run_builds_cmd)


def normalize_ref(ref: str) -> str:
    """Accept shorthands: `b13100` → tag:b13100, a full SHA → commit:<sha>."""
    if _BARE_TAG.match(ref):
        return f"tag:{ref}"
    if _FULL_SHA.match(ref.lower()):
        return f"commit:{ref.lower()}"
    bare = ref.removeprefix("commit:")
    if _SHORT_SHA.match(bare.lower()):
        raise CliError(f"{ref!r} looks like a short commit SHA; the source is fetched "
                       "shallowly, so give the full 40-character SHA")
    return ref


def run_build_cmd(args: argparse.Namespace) -> int:
    root: Path = args.repo_root
    try:
        g = load_global(root / "configs" / "llamactl.toml")
    except ConfigError as exc:
        raise CliError(str(exc)) from exc
    target = args.target or f"{g.default_backend}-native"
    req = BuildRequest(ref=normalize_ref(args.ref), target=target, no_cache=args.no_cache)
    print(f"building {req.ref} as {target}")
    try:
        for line in run_build(req, root, root / "state", root / "llama.cpp-src",
                              registry_path(root)):
            print(line, flush=True)
    except BuildError as exc:
        raise CliError(f"build failed: {exc}") from exc
    print(f"use it with: --build {args.ref}")
    return 0


def run_builds_cmd(args: argparse.Namespace) -> int:
    root: Path = args.repo_root
    artifacts = load_registry(registry_path(root))
    if args.action == "list":
        if not artifacts:
            print("no registered builds (create one with `llamactl build <ref>`)")
            return 0
        def ref_label(a: Artifact) -> str:  # commit:<40 hex> is redundant with the sha column
            return "commit" if a.requested_ref.startswith("commit:") else a.requested_ref
        w = max(len("ref"), *(len(ref_label(a)) for a in artifacts)) + 2
        print(f"{'target':<14}{'build':<9}{'sha':<14}{'ref':<{w}}{'built (UTC)':<21}where")
        for a in sorted(artifacts, key=lambda a: a.built_at):
            print(f"{a.target:<14}{a.build_number or '-':<9}{a.sha[:12]:<14}"
                  f"{ref_label(a):<{w}}{a.built_at[:19]:<21}{a.image_tag or a.binary_path}")
        return 0
    if not args.spec:
        raise CliError("builds rm needs a build tag, sha prefix or ref")
    a = find_artifact(artifacts, args.spec)
    what = a.image_tag or a.binary_path
    if not args.yes:
        print(f"would remove {a.target} {a.sha[:12]} ({what}); add --yes to delete",
              file=sys.stderr)
        return 1
    delete_artifact(a, root / "state", registry_path(root))
    print(f"removed {a.target} {a.sha[:12]} ({what})")
    return 0
