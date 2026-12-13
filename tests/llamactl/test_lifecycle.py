from __future__ import annotations

import json
import signal
import subprocess
from pathlib import Path

import pytest

from llamactl.core.config import GlobalConfig, ModelConfig
from llamactl.core.lifecycle import (
    DEFAULT_ROCM_IMAGE,
    DEFAULT_VULKAN_IMAGE,
    VALID_BACKENDS,
    VALID_MODES,
    ServerInfo,
    ServerState,
    find_running,
    launch_container,
    launch_native,
    resolve_image,
    stop_server,
    validate_global_enums,
)


def _ok(stdout: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], 0, stdout=stdout, stderr="")


def _err(stderr: str = "oops") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], 1, stdout="", stderr=stderr)


def _global_cfg(**kwargs) -> GlobalConfig:
    defaults = dict(
        default_backend="rocm", default_mode="container",
        port=8080, reserve_gb=1.5,
        hf_cache=Path("/tmp/hf"), llama_cache=Path("/tmp/llama"),
        name_prefix="llamactl",
    )
    return GlobalConfig(**{**defaults, **kwargs})


def _model(**kwargs) -> ModelConfig:
    defaults = dict(
        id="qwen3-9b", name="Qwen 9B", fixed={"hf": "org/model:file"},
        settings={"ctx_size": 4096, "n_gpu_layers": -1},
        backends={}, presets={}, images={},
        path=Path("/fake/qwen3-9b.toml"),
    )
    return ModelConfig(**{**defaults, **kwargs})


# ── validate_global_enums ─────────────────────────────────────────────────────

def test_validate_rejects_invalid_backend():
    from llamactl.core.config import ConfigError
    cfg = _global_cfg(default_backend="cuda")
    with pytest.raises(ConfigError, match="default_backend"):
        validate_global_enums(cfg)


def test_validate_rejects_invalid_mode():
    from llamactl.core.config import ConfigError
    cfg = _global_cfg(default_mode="daemon")
    with pytest.raises(ConfigError, match="default_mode"):
        validate_global_enums(cfg)


def test_validate_passes_valid_values():
    validate_global_enums(_global_cfg(default_backend="rocm", default_mode="container"))
    validate_global_enums(_global_cfg(default_backend="vulkan", default_mode="native"))


# ── resolve_image ─────────────────────────────────────────────────────────────

def test_resolve_image_uses_default_when_no_model_image():
    m = _model(images={})
    assert resolve_image(m, "rocm") == DEFAULT_ROCM_IMAGE
    assert resolve_image(m, "vulkan") == DEFAULT_VULKAN_IMAGE


def test_resolve_image_prefers_model_image_over_default():
    m = _model(images={"rocm": "llama-cpp-gfx1031:b9000"})
    assert resolve_image(m, "rocm") == "llama-cpp-gfx1031:b9000"


def test_resolve_image_override_wins_over_model_image():
    m = _model(images={"rocm": "llama-cpp-gfx1031:b9000"})
    assert resolve_image(m, "rocm", override="custom:tag") == "custom:tag"


# ── launch_container ──────────────────────────────────────────────────────────

def _launch_runner(captured: list[list[str]], *, existing: str | None = None):
    """Runner that records commands.

    `existing` is the state reported by `inspect` (None → no such container).
    `run` always succeeds.
    """
    def runner(cmd):
        captured.append(cmd)
        if len(cmd) > 1 and cmd[1] == "inspect":
            return _ok(f"{existing}\n") if existing is not None else _err("No such object")
        return _ok("abc123\n")
    return runner


def _run_cmd(captured: list[list[str]]) -> list[str]:
    return next(c for c in captured if len(c) > 1 and c[1] == "run")


def test_launch_container_rocm_device_flags(tmp_path):
    captured: list[list[str]] = []

    launch_container(
        runtime="/usr/bin/podman",
        global_cfg=_global_cfg(),
        model=_model(),
        resolved_settings={"ctx_size": 4096, "n_gpu_layers": -1},
        backend="rocm",
        preset="",
        image=DEFAULT_ROCM_IMAGE,
        runner=_launch_runner(captured),
    )

    flat = " ".join(_run_cmd(captured))
    assert "/dev/kfd" in flat
    assert "video" in flat
    assert "render" in flat


def test_launch_container_includes_labels(tmp_path):
    captured: list[list[str]] = []

    launch_container(
        runtime="/usr/bin/podman",
        global_cfg=_global_cfg(),
        model=_model(id="qwen3-9b"),
        resolved_settings={"ctx_size": 4096},
        backend="rocm",
        preset="thinking",
        image=DEFAULT_ROCM_IMAGE,
        runner=_launch_runner(captured),
    )

    flat = " ".join(_run_cmd(captured))
    assert "llamactl.managed=1" in flat
    assert "llamactl.model=qwen3-9b" in flat
    assert "llamactl.backend=rocm" in flat
    assert "llamactl.preset=thinking" in flat


def test_launch_container_removes_stale_container_before_recreating(tmp_path):
    # A leftover (exited/created) container with the same name must be removed,
    # then recreated — not collide on `docker run --name`.
    captured: list[list[str]] = []

    launch_container(
        runtime="/usr/bin/podman",
        global_cfg=_global_cfg(name_prefix="llamactl"),
        model=_model(id="qwen3-9b"),
        resolved_settings={"ctx_size": 4096},
        backend="rocm",
        preset="",
        image=DEFAULT_ROCM_IMAGE,
        runner=_launch_runner(captured, existing="exited"),
    )

    verbs = [c[1] for c in captured if len(c) > 1]
    assert verbs == ["inspect", "rm", "run"]
    rm_cmd = next(c for c in captured if c[1] == "rm")
    assert "llamactl-qwen3-9b" in rm_cmd


def test_launch_container_raises_if_already_running(tmp_path):
    # If a container with this name is already running, don't kill it or
    # duplicate it — surface a clear error instead.
    captured: list[list[str]] = []
    with pytest.raises(RuntimeError, match="already running"):
        launch_container(
            runtime="/usr/bin/podman",
            global_cfg=_global_cfg(),
            model=_model(id="qwen3-9b"),
            resolved_settings={"ctx_size": 4096},
            backend="rocm",
            preset="",
            image=DEFAULT_ROCM_IMAGE,
            runner=_launch_runner(captured, existing="running"),
        )
    # Must not have issued run/rm.
    verbs = [c[1] for c in captured if len(c) > 1]
    assert "run" not in verbs
    assert "rm" not in verbs


def test_launch_container_raises_on_nonzero_exit(tmp_path):
    runner = lambda _cmd: _err(stderr="image not found")
    with pytest.raises(RuntimeError, match="image not found"):
        launch_container(
            runtime="/usr/bin/podman",
            global_cfg=_global_cfg(),
            model=_model(),
            resolved_settings={},
            backend="rocm",
            preset="",
            image=DEFAULT_ROCM_IMAGE,
            runner=runner,
        )


def test_launch_container_vulkan_calls_dri_passthrough(tmp_path):
    captured: list[list[str]] = []
    fake_dri = lambda: (["--device", "/dev/dri/renderD128:/dev/dri/renderD128"], ["--group-add", "44"])

    launch_container(
        runtime="/usr/bin/podman",
        global_cfg=_global_cfg(),
        model=_model(),
        resolved_settings={"ctx_size": 4096},
        backend="vulkan",
        preset="",
        image=DEFAULT_VULKAN_IMAGE,
        runner=_launch_runner(captured),
        dri_flags_fn=fake_dri,
    )

    flat = " ".join(_run_cmd(captured))
    assert "/dev/dri/renderD128" in flat
    assert "44" in flat


def test_launch_container_returns_server_info(tmp_path):
    runner = lambda _cmd: _ok("abc123\n")
    info = launch_container(
        runtime="/usr/bin/podman",
        global_cfg=_global_cfg(port=8080, name_prefix="llamactl"),
        model=_model(id="qwen3-9b"),
        resolved_settings={"ctx_size": 4096},
        backend="rocm",
        preset="",
        image=DEFAULT_ROCM_IMAGE,
        runner=runner,
    )
    assert info.mode == "container"
    assert info.container_name == "llamactl-qwen3-9b"
    assert info.port == 8080
    assert info.model_id == "qwen3-9b"


# ── launch_native ─────────────────────────────────────────────────────────────

def _native_rocm_env_extra(tmp_path, has_gfx1031: bool) -> dict:
    spawned: list[tuple] = []
    def fake_spawner(cmd, env_extra, log_path):
        spawned.append((cmd, env_extra, log_path))
        return 12345

    launch_native(
        global_cfg=_global_cfg(),
        model=_model(),
        resolved_settings={"ctx_size": 4096},
        backend="rocm",
        preset="",
        binary="/usr/bin/llama-server",
        state_dir=tmp_path,
        spawner=fake_spawner,
        has_gfx1031=lambda b: has_gfx1031,
    )
    return spawned[0][1]


def test_launch_native_rocm_sets_hsa_env(tmp_path, monkeypatch):
    # build without gfx1031 code (e.g. this repo's gfx1030-only build) → override
    monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION", raising=False)
    env_extra = _native_rocm_env_extra(tmp_path, has_gfx1031=False)
    assert env_extra.get("HSA_OVERRIDE_GFX_VERSION") == "10.3.0"


def test_launch_native_rocm_gfx1031_build_skips_override(tmp_path, monkeypatch):
    # forcing gfx1030 onto a gfx1031-only build aborts with
    # "device kernel image is invalid" at warmup
    monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION", raising=False)
    env_extra = _native_rocm_env_extra(tmp_path, has_gfx1031=True)
    assert "HSA_OVERRIDE_GFX_VERSION" not in env_extra


def test_launch_native_rocm_respects_existing_override(tmp_path, monkeypatch):
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "10.3.1")
    env_extra = _native_rocm_env_extra(tmp_path, has_gfx1031=False)
    assert "HSA_OVERRIDE_GFX_VERSION" not in env_extra  # caller's value passes through


def test_hip_build_has_target_scans_binary(tmp_path):
    from llamactl.core.lifecycle import hip_build_has_target
    fake = tmp_path / "llama-server"
    fake.write_bytes(b"\x00junk amdgcn-amd-amdhsa--gfx1031 more\x00")
    assert hip_build_has_target(str(fake), "gfx1031")
    assert not hip_build_has_target(str(fake), "gfx1030")
    assert not hip_build_has_target(str(tmp_path / "missing"), "gfx1031")


def test_launch_native_vulkan_does_not_set_hsa_env(tmp_path):
    spawned: list[tuple] = []
    def fake_spawner(cmd, env_extra, log_path):
        spawned.append((cmd, env_extra, log_path))
        return 12345

    launch_native(
        global_cfg=_global_cfg(),
        model=_model(),
        resolved_settings={"ctx_size": 4096},
        backend="vulkan",
        preset="",
        binary="/usr/bin/llama-server",
        state_dir=tmp_path,
        spawner=fake_spawner,
    )

    _, env_extra, _ = spawned[0]
    assert "HSA_OVERRIDE_GFX_VERSION" not in env_extra


def test_launch_native_writes_meta_json(tmp_path):
    def fake_spawner(cmd, env_extra, log_path):
        return 99999

    launch_native(
        global_cfg=_global_cfg(port=8080),
        model=_model(id="qwen3-9b"),
        resolved_settings={"ctx_size": 4096},
        backend="rocm",
        preset="thinking",
        binary="/usr/bin/llama-server",
        state_dir=tmp_path,
        spawner=fake_spawner,
    )

    meta_path = tmp_path / "native-server.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text())
    assert meta["pid"] == 99999
    assert meta["model_id"] == "qwen3-9b"
    assert meta["backend"] == "rocm"
    assert meta["preset"] == "thinking"
    assert meta["port"] == 8080


def test_launch_native_returns_server_info(tmp_path):
    def fake_spawner(cmd, env_extra, log_path):
        return 99999

    info = launch_native(
        global_cfg=_global_cfg(),
        model=_model(id="qwen3-9b"),
        resolved_settings={},
        backend="rocm",
        preset="",
        binary="/usr/bin/llama-server",
        state_dir=tmp_path,
        spawner=fake_spawner,
    )

    assert info.mode == "native"
    assert info.pid == 99999
    assert info.model_id == "qwen3-9b"
    assert info.log_path is not None


def _scoped_cmd(tmp_path, scope) -> tuple[list[str], ServerInfo]:
    spawned: list[list[str]] = []
    info = launch_native(
        global_cfg=_global_cfg(), model=_model(), resolved_settings={"ctx_size": 4096},
        backend="vulkan", preset="", binary="/usr/bin/llama-server", state_dir=tmp_path,
        spawner=lambda cmd, env, log: spawned.append(cmd) or 4242, scope=scope)
    return spawned[0], info


def test_launch_native_unscoped_cmd_unchanged(tmp_path):
    cmd, info = _scoped_cmd(tmp_path, None)
    assert cmd[0] == "/usr/bin/llama-server" and "systemd-run" not in cmd
    assert info.scope is None


def test_launch_native_in_scope_without_cap(tmp_path):
    from llamactl.core.hostmem import ScopeSpec
    plain, _ = _scoped_cmd(tmp_path, None)
    cmd, info = _scoped_cmd(tmp_path, ScopeSpec("llamactl-m-1"))
    assert cmd == ["systemd-run", "--user", "--scope", "-q", "--collect",
                   "--unit", "llamactl-m-1", "--", *plain]
    assert info.scope == ScopeSpec("llamactl-m-1") and info.pid == 4242


def test_launch_native_in_scope_with_cap(tmp_path):
    from llamactl.core.hostmem import ScopeSpec
    plain, _ = _scoped_cmd(tmp_path, None)
    cmd, _ = _scoped_cmd(tmp_path, ScopeSpec("llamactl-m-2", 8.0))
    assert cmd == ["systemd-run", "--user", "--scope", "-q", "--collect",
                   "--unit", "llamactl-m-2", "-p", f"MemoryMax={8 * 1024 ** 3}",
                   "-p", "MemorySwapMax=0", "--", *plain]


def test_two_scoped_launches_get_different_units(tmp_path):
    import datetime
    from llamactl.core.hostmem import ScopeSpec, scope_unit
    t = datetime.datetime(2026, 12, 13, tzinfo=datetime.timezone.utc)
    a, _ = _scoped_cmd(tmp_path, ScopeSpec(scope_unit("m", 1, t)))
    b, _ = _scoped_cmd(tmp_path, ScopeSpec(scope_unit("m", 2, t)))
    unit = lambda c: c[c.index("--unit") + 1]  # noqa: E731
    assert unit(a) != unit(b)


# ── stop_server ───────────────────────────────────────────────────────────────

def test_stop_server_container_calls_runtime_stop():
    captured: list[list[str]] = []
    runner = lambda cmd: (captured.append(cmd), subprocess.CompletedProcess(cmd, 0))[1]

    info = ServerInfo(
        model_id="qwen3-9b", backend="rocm", preset="", mode="container",
        host="0.0.0.0", port=8080, started_at="2026-06-16T14:00:00",
        container_name="llamactl-qwen3-9b",
    )
    stop_server(info, runtime="/usr/bin/podman", runner=runner)
    assert captured[0] == ["/usr/bin/podman", "stop", "llamactl-qwen3-9b"]


def test_stop_server_native_sends_sigterm(tmp_path, monkeypatch):
    killed: list[tuple] = []
    monkeypatch.setattr("llamactl.core.lifecycle.os.kill",
                        lambda pid, sig: killed.append((pid, sig)))

    info = ServerInfo(
        model_id="qwen3-9b", backend="rocm", preset="", mode="native",
        host="0.0.0.0", port=8080, started_at="2026-06-16T14:00:00",
        pid=54321,
    )
    stop_server(info)
    assert killed[0] == (54321, signal.SIGTERM)


# ── find_running ──────────────────────────────────────────────────────────────

RUNNING_CONTAINER_JSON = '''[
  {
    "Names": ["llamactl-qwen3-9b"],
    "State": "running",
    "Labels": {
      "llamactl.managed": "1",
      "llamactl.model": "qwen3-9b",
      "llamactl.backend": "rocm",
      "llamactl.preset": ""
    }
  }
]'''


def test_find_running_from_container(tmp_path):
    runner = lambda _cmd: subprocess.CompletedProcess([], 0, stdout=RUNNING_CONTAINER_JSON, stderr="")
    info = find_running(_global_cfg(), tmp_path, runtime="/usr/bin/podman", runner=runner)
    assert info is not None
    assert info.mode == "container"
    assert info.model_id == "qwen3-9b"
    assert info.container_name == "llamactl-qwen3-9b"


def test_find_running_returns_none_when_no_state(tmp_path):
    runner = lambda _cmd: subprocess.CompletedProcess([], 0, stdout="[]", stderr="")
    info = find_running(_global_cfg(), tmp_path, runtime="/usr/bin/podman", runner=runner)
    assert info is None


def test_find_running_native_from_pidfile(tmp_path, monkeypatch):
    meta = {
        "pid": 77777, "model_id": "qwen3-9b", "backend": "vulkan",
        "preset": "", "host": "0.0.0.0", "port": 8080,
        "log_path": str(tmp_path / "logs/test.log"),
        "started_at": "2026-06-16T14:00:00",
    }
    (tmp_path / "native-server.json").write_text(json.dumps(meta))
    runner = lambda _cmd: subprocess.CompletedProcess([], 0, stdout="[]", stderr="")
    monkeypatch.setattr("llamactl.core.lifecycle._is_pid_alive", lambda pid: pid == 77777)

    info = find_running(_global_cfg(), tmp_path, runtime="/usr/bin/podman", runner=runner)
    assert info is not None
    assert info.mode == "native"
    assert info.pid == 77777
    assert info.backend == "vulkan"


def test_log_tail_keeps_last_non_blank_lines() -> None:
    from llamactl.core.lifecycle import log_tail
    log = "load 1\n\nload 2\n   \nggml_cuda: out of memory\n"
    assert log_tail(log, 2) == "load 2\nggml_cuda: out of memory"
    assert log_tail(log) == "load 1\nload 2\nggml_cuda: out of memory"
    assert log_tail("") == ""


# ── model_mounts ──────────────────────────────────────────────────────────────

def _launch_with(model: ModelConfig) -> list[str]:
    captured: list[list[str]] = []
    launch_container(runtime="/usr/bin/podman", global_cfg=_global_cfg(), model=model,
                     resolved_settings={"ctx_size": 4096}, backend="rocm", preset="",
                     image=DEFAULT_ROCM_IMAGE, runner=_launch_runner(captured))
    return _run_cmd(captured)


def _ro_mounts(cmd: list[str]) -> list[str]:
    return [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "-v" and cmd[i + 1].endswith(":ro")]


def test_model_and_engram_in_two_folders_mounted_read_only():
    model = _model(fixed={"model": "/m/q4/a.gguf", "shard": "/m/engram/e.gguf_file"})
    cmd = _launch_with(model)
    assert _ro_mounts(cmd) == ["/m/engram:/m/engram:ro", "/m/q4:/m/q4:ro"]
    image_at = cmd.index(DEFAULT_ROCM_IMAGE)
    assert cmd[image_at + 1:image_at + 5] == ["--model", "/m/q4/a.gguf",
                                              "--shard", "/m/engram/e.gguf_file"]


def test_shared_folder_mounted_once():
    model = _model(fixed={"model": "/m/x/a.gguf", "shard": "/m/x/e.gguf_file"})
    assert _ro_mounts(_launch_with(model)) == ["/m/x:/m/x:ro"]


def test_hf_config_gets_no_extra_mounts():
    assert _ro_mounts(_launch_with(_model())) == []


def test_run_py_container_groups_mount_the_model_folders():
    import run
    model = _model(fixed={"model": "/m/q4/a.gguf", "shard": "/m/engram/e.gguf_file"})
    groups = run.container_groups("/usr/bin/podman", model, {}, "rocm", "img",
                                  _global_cfg(), "0.0.0.0", 8080)
    assert ["-v", "/m/engram:/m/engram:ro"] in groups and ["-v", "/m/q4:/m/q4:ro"] in groups
    native = run.native_groups("/usr/bin/llama-server", model, {}, "0.0.0.0", 8080)
    assert groups[groups.index(["img"]) + 1:] == native[1:]   # same server argv
