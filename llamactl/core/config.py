"""TOML config store: per-model configs and the global llamactl config."""

from __future__ import annotations

import copy
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigError(Exception):
    """A config file is missing, unparseable, or structurally invalid."""


@dataclass(frozen=True)
class GlobalConfig:
    default_backend: str = "rocm"
    default_mode: str = "native"  # container is for A/B builds only
    port: int = 8080
    # VRAM (GiB) to leave free for other processes; the model budget is
    # computed live as total - used_now - reserve (core/machine.py).
    reserve_gb: float = 1.5
    hf_cache: Path = Path("~/.cache/huggingface").expanduser()
    llama_cache: Path = Path("~/.cache/llama.cpp").expanduser()
    name_prefix: str = "llamactl"
    # Parallel slots for `sweep slots` when --slots is not given; 4 = llama-server's
    # auto slot count (several agents on one server).
    slots: int = 4
    # Host RAM (GiB) to leave for other processes; the host budget is computed
    # live as MemAvailable - ram_reserve_gb (core/hostmem.py).
    ram_reserve_gb: float = 4.0
    # A measured request that reads more than this many GiB from storage marks
    # its arm or bench row `streaming` (weights paged in from the SSD).
    stream_gb: float = 3.0


@dataclass(frozen=True)
class ModelConfig:
    id: str
    name: str
    # Top-level scalar keys except `name`: llama-server flags that fix the model's
    # identity (`model` or `hf`, `shard`, ...). They come first in the argv and
    # no settings layer may override them.
    fixed: dict[str, Any]
    settings: dict[str, Any]
    backends: dict[str, dict[str, Any]]
    presets: dict[str, dict[str, Any]]
    images: dict[str, str]
    path: Path

    @property
    def model_path(self) -> Path | None:
        """The local GGUF (`model`), or None for an `hf` config."""
        value = self.fixed.get("model")
        return Path(value) if isinstance(value, str) else None

    @property
    def hf(self) -> str | None:
        """The `org/repo:QUANT` spec (`hf`), or None for a local-path config."""
        value = self.fixed.get("hf")
        return value if isinstance(value, str) else None

    @property
    def shards(self) -> list[Path]:
        """Extra GGUF shards (`shard`, e.g. an engram): a comma-separated string or a list."""
        return _shard_paths(self.fixed.get("shard"))


def _shard_paths(value: Any) -> list[Path]:
    items = value if isinstance(value, list) else [value] if value is not None else []
    return [Path(p) for item in items for p in str(item).split(",") if p]


def expand_home(value: Any) -> Any:
    """Replace a leading `~/` with the home folder, recursively.

    llama-server gets its argv without a shell, and llama.cpp does not expand `~`
    for `-m` or `--shard`, so llamactl does it. Strings are split on `,` (llama.cpp
    takes comma-separated path lists) and each element is expanded on its own.
    `~user/` and a `~` inside an element stay unchanged.
    """
    if isinstance(value, dict):
        return {k: expand_home(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_home(v) for v in value]
    if isinstance(value, str) and "~/" in value:
        home = str(Path.home())
        return ",".join(home + part[1:] if part.startswith("~/") else part
                        for part in value.split(","))
    return value


def _require_table(path: Path, key: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(
            f"{path}: '{key}' must be a table, got {type(value).__name__}"
        )
    return value


def _require_str(path: Path, key: str, value: Any) -> str:
    if not isinstance(value, str):
        raise ConfigError(
            f"{path}: '{key}' must be a string, got {type(value).__name__}"
        )
    return value


def _require_int(path: Path, key: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(
            f"{path}: '{key}' must be an integer, got {type(value).__name__}"
        )
    return value


def _require_float(path: Path, key: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(
            f"{path}: '{key}' must be a number, got {type(value).__name__}"
        )
    return float(value)


def _require_positive(path: Path, key: str, value: Any) -> float:
    n = _require_float(path, key, value)
    if n <= 0:
        raise ConfigError(f"{path}: '{key}' must be a positive number, got {n}")
    return n


def load_model(path: Path) -> ModelConfig:
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    return _build_model_config(data, path)


# llama-server model sources llamactl cannot find a local file for.
UNSUPPORTED_SOURCES: tuple[str, ...] = ("hf_repo", "hf_file", "model_url", "docker_repo")
# Keys that fix the model's identity; only allowed at the top level.
TOP_LEVEL_ONLY: tuple[str, ...] = ("model", "hf", "shard")


def _check_model_source(path: Path, fixed: dict[str, Any]) -> None:
    has_model, has_hf = "model" in fixed, "hf" in fixed
    if not has_model and not has_hf:
        raise ConfigError(f"{path}: needs one of 'model' (local GGUF path) or 'hf' "
                          "(org/repo:QUANT)")
    if has_model and has_hf:
        raise ConfigError(f"{path}: set only one of 'model' and 'hf', not both")
    for key in ("model", "hf"):
        if key in fixed:
            _require_str(path, key, fixed[key])
    if "shard" in fixed and not has_model:
        raise ConfigError(f"{path}: 'shard' needs 'model' (a local path), not 'hf'")
    bad = [k for k in UNSUPPORTED_SOURCES if k in fixed]
    if bad:
        raise ConfigError(f"{path}: unsupported model source {', '.join(map(repr, bad))}; "
                          "use 'model' (local path) or 'hf'")


def _check_sections(path: Path, fixed: dict[str, Any],
                    sections: dict[str, dict[str, Any]]) -> None:
    """Top-level keys are fixed per model id: no settings layer may set them again,
    and the identity keys belong at the top level only."""
    for section, table in sections.items():
        for key in table:
            if key in fixed:
                raise ConfigError(f"{path}: '{key}' is set at the top level and again in "
                                  f"[{section}]; top-level keys are fixed for the model id")
            if key in UNSUPPORTED_SOURCES:
                raise ConfigError(f"{path}: unsupported model source '{key}' in [{section}]; "
                                  "set 'model' (local path) or 'hf' at the top level")
            if key in TOP_LEVEL_ONLY:
                raise ConfigError(f"{path}: '{key}' in [{section}] belongs at the top level "
                                  "(one model config per set of weights)")


def _check_local_files(path: Path, fixed: dict[str, Any]) -> None:
    shard = fixed.get("shard")
    if shard is not None and not (isinstance(shard, str) or (
            isinstance(shard, list) and all(isinstance(s, str) for s in shard))):
        raise ConfigError(f"{path}: 'shard' must be a string or a list of strings")
    files = [("model", Path(fixed["model"]))] if "model" in fixed else []
    files += [("shard", p) for p in _shard_paths(shard)]
    for key, p in files:
        if not p.is_absolute():
            raise ConfigError(f"{path}: '{key}' must be an absolute path (or start with ~/), "
                              f"got {p}")
        if not p.is_file():
            raise ConfigError(f"{path}: '{key}' file not found: {p}")


def _build_model_config(data: dict[str, Any], path: Path) -> ModelConfig:
    data = expand_home(data)
    name = _require_str(path, "name", data.get("name", path.stem))
    fixed = {k: v for k, v in data.items() if k != "name" and not isinstance(v, dict)}
    _check_model_source(path, fixed)
    settings = dict(_require_table(path, "settings", data.get("settings", {})))
    backends = {
        k: dict(_require_table(path, f"backends.{k}", v))
        for k, v in _require_table(
            path, "backends", data.get("backends", {})
        ).items()
    }
    presets = {
        k: dict(_require_table(path, f"presets.{k}", v))
        for k, v in _require_table(
            path, "presets", data.get("presets", {})
        ).items()
    }
    images = dict(_require_table(path, "images", data.get("images", {})))
    _check_sections(path, fixed, {
        "settings": settings,
        **{f"backends.{k}": v for k, v in backends.items()},
        **{f"presets.{k}": v for k, v in presets.items()},
    })
    _check_local_files(path, fixed)
    return ModelConfig(
        id=path.stem,
        name=name,
        fixed=fixed,
        settings=settings,
        backends=backends,
        presets=presets,
        images=images,
        path=path,
    )


def load_all(models_dir: Path) -> tuple[list[ModelConfig], dict[Path, str]]:
    """Load every *.toml in models_dir; bad files become error entries."""
    configs: list[ModelConfig] = []
    errors: dict[Path, str] = {}
    for path in sorted(models_dir.glob("*.toml")):
        try:
            configs.append(load_model(path))
        except ConfigError as exc:
            errors[path] = str(exc)
    return configs, errors


def resolve_settings(
    model: ModelConfig,
    preset: str | None,
    backend: str,
    overrides: dict[str, Any],
) -> dict[str, Any]:
    """Merge layers: settings -> preset -> backend -> overrides (later wins)."""
    settings = dict(model.settings)
    if preset is not None:
        if preset not in model.presets:
            available = ", ".join(model.presets) or "(none)"
            raise ConfigError(
                f"preset '{preset}' not found for model '{model.id}'; "
                f"available: {available}"
            )
        settings.update(model.presets[preset])
    settings.update(model.backends.get(backend, {}))
    settings.update({k: v for k, v in overrides.items() if v is not None})
    return copy.deepcopy(settings)


def load_global(path: Path) -> GlobalConfig:
    """Load global config from TOML file; missing file returns defaults."""
    if not path.exists():
        return GlobalConfig()
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    kwargs: dict[str, Any] = {}
    if "default_backend" in data:
        kwargs["default_backend"] = _require_str(
            path, "default_backend", data["default_backend"]
        )
    if "default_mode" in data:
        kwargs["default_mode"] = _require_str(
            path, "default_mode", data["default_mode"]
        )
    if "port" in data:
        kwargs["port"] = _require_int(path, "port", data["port"])
    if "vram_budget_gb" in data:
        raise ConfigError(
            f"{path}: vram_budget_gb was replaced by reserve_gb (VRAM to leave for other "
            "processes); the budget is now computed live from the GPU's free VRAM"
        )
    if "reserve_gb" in data:
        kwargs["reserve_gb"] = _require_float(path, "reserve_gb", data["reserve_gb"])
    if "hf_cache" in data:
        kwargs["hf_cache"] = Path(
            _require_str(path, "hf_cache", data["hf_cache"])
        ).expanduser()
    if "llama_cache" in data:
        kwargs["llama_cache"] = Path(
            _require_str(path, "llama_cache", data["llama_cache"])
        ).expanduser()
    if "name_prefix" in data:
        kwargs["name_prefix"] = _require_str(
            path, "name_prefix", data["name_prefix"]
        )
    if "slots" in data:
        n = _require_int(path, "slots", data["slots"])
        if n < 1:
            raise ConfigError(f"{path}: 'slots' must be at least 1, got {n}")
        kwargs["slots"] = n
    for key in ("ram_reserve_gb", "stream_gb"):
        if key in data:
            kwargs[key] = _require_positive(path, key, data[key])
    return GlobalConfig(**kwargs)
