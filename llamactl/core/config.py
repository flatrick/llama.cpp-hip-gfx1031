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


def load_model(path: Path) -> ModelConfig:
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    return _build_model_config(data, path)


def _build_model_config(data: dict[str, Any], path: Path) -> ModelConfig:
    name = _require_str(path, "name", data.get("name", path.stem))
    fixed = {k: v for k, v in data.items() if k != "name" and not isinstance(v, dict)}
    if "model" not in fixed and "hf" not in fixed:
        raise ConfigError(f"{path}: needs one of 'model' (local path) or 'hf'")
    for key in ("model", "hf"):
        if key in fixed:
            _require_str(path, key, fixed[key])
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
    return GlobalConfig(**kwargs)
