"""Convert resolved settings dicts into llama-server argv.

Convention (no allowlist — unknown keys flow through on purpose):
  snake_case key   -> --kebab-case flag
  True             -> bare flag present
  False / None     -> flag omitted
  list             -> flag repeated per element
  anything else    -> str(value) as the flag's argument
"""

from __future__ import annotations

from typing import Any

# Flags that do not follow the double-dash kebab-case convention.
EXCEPTIONS: dict[str, str] = {
    "cram": "-cram",
    "hf": "-hf",
}

# Keys owned by the launcher (injected by lifecycle), never read from settings.
RESERVED: frozenset[str] = frozenset({"host", "port"})


def _flag_name(key: str) -> str:
    return EXCEPTIONS.get(key, "--" + key.replace("_", "-"))


def argv_groups(settings: dict[str, Any]) -> list[list[str]]:
    """One group per flag occurrence: [flag] or [flag, value]."""
    groups: list[list[str]] = []
    for key, value in settings.items():
        if key in RESERVED or value is None:
            continue
        flag = _flag_name(key)
        if isinstance(value, bool):
            if value:
                groups.append([flag])
        elif isinstance(value, list):
            groups += [[flag, str(item)] for item in value]
        else:
            groups.append([flag, str(value)])
    return groups


def to_argv(settings: dict[str, Any]) -> list[str]:
    return [tok for group in argv_groups(settings) for tok in group]


def server_argv_groups(
    fixed: dict[str, Any], settings: dict[str, Any], host: str, port: int
) -> list[list[str]]:
    """build_server_argv, grouped per flag (for one-flag-per-line scripts)."""
    return [*argv_groups(fixed), *argv_groups(settings),
            ["--host", host], ["--port", str(port)]]


def build_server_argv(
    fixed: dict[str, Any], settings: dict[str, Any], host: str, port: int
) -> list[str]:
    """Full llama-server argument list: the config's fixed top-level keys (model
    identity), settings, then host/port."""
    return [tok for group in server_argv_groups(fixed, settings, host, port) for tok in group]
