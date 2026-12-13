from __future__ import annotations

from pathlib import Path

import pytest

from llamactl.core.config import (
    ConfigError,
    GlobalConfig,
    ModelConfig,
    _build_model_config,
    expand_home,
    load_all,
    load_global,
    load_model,
    resolve_settings,
)

VALID_TOML = """\
name = "Test Model"
hf = "org/test-GGUF:Q5_K_M"

[settings]
ctx_size = 4096
flash_attn = "on"

[backends.rocm]
cache_type_k = "q8_0"

[presets.fast]
temp = 0.3

[images]
rocm = "llama-cpp-gfx1031:b8586"
"""


def write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_load_model_parses_all_sections(tmp_path: Path) -> None:
    path = write(tmp_path, "test-model.toml", VALID_TOML)
    model = load_model(path)
    assert model.id == "test-model"
    assert model.name == "Test Model"
    assert model.hf == "org/test-GGUF:Q5_K_M"
    assert model.fixed == {"hf": "org/test-GGUF:Q5_K_M"}
    assert model.model_path is None
    assert model.shards == []
    assert model.settings == {"ctx_size": 4096, "flash_attn": "on"}
    assert model.backends == {"rocm": {"cache_type_k": "q8_0"}}
    assert model.presets == {"fast": {"temp": 0.3}}
    assert model.images == {"rocm": "llama-cpp-gfx1031:b8586"}
    assert model.path == path


def test_load_model_missing_hf_raises(tmp_path: Path) -> None:
    path = write(tmp_path, "broken.toml", 'name = "No HF"\n[settings]\nctx_size = 1\n')
    with pytest.raises(ConfigError, match="hf"):
        load_model(path)


def test_load_model_bad_toml_raises(tmp_path: Path) -> None:
    path = write(tmp_path, "syntax.toml", "name = [unclosed\n")
    with pytest.raises(ConfigError):
        load_model(path)


def test_load_all_isolates_bad_files(tmp_path: Path) -> None:
    write(tmp_path, "good.toml", VALID_TOML)
    bad = write(tmp_path, "bad.toml", "definitely not toml ===\n")
    configs, errors = load_all(tmp_path)
    assert [m.id for m in configs] == ["good"]
    assert list(errors) == [bad]


def test_load_all_empty_dir(tmp_path: Path) -> None:
    configs, errors = load_all(tmp_path)
    assert configs == []
    assert errors == {}


def test_load_model_non_table_section_raises(tmp_path: Path) -> None:
    path = write(tmp_path, "bad-shape.toml", 'hf = "org/x:Q5"\nbackends = 3\n')
    with pytest.raises(ConfigError, match="backends"):
        load_model(path)


def test_load_model_non_table_backend_entry_raises(tmp_path: Path) -> None:
    path = write(tmp_path, "bad-entry.toml", 'hf = "org/x:Q5"\n[backends]\nrocm = 3\n')
    with pytest.raises(ConfigError, match="backends.rocm"):
        load_model(path)


def test_load_model_non_string_hf_raises(tmp_path: Path) -> None:
    path = write(tmp_path, "bad-hf.toml", "hf = 42\n")
    with pytest.raises(ConfigError, match="hf"):
        load_model(path)


def test_load_all_isolates_wrong_shaped_section(tmp_path: Path) -> None:
    write(tmp_path, "good.toml", VALID_TOML)
    bad = write(tmp_path, "shape.toml", 'hf = "org/x:Q5"\nimages = [1, 2]\n')
    configs, errors = load_all(tmp_path)
    assert [m.id for m in configs] == ["good"]
    assert list(errors) == [bad]


def make_model(tmp_path: Path) -> ModelConfig:
    content = """\
name = "Layered"
hf = "org/layered:Q5"

[settings]
ctx_size = 262144
temp = 0.7
cache_type_k = "f16"

[backends.rocm]
cache_type_k = "q8_0"
load_mode = "none"

[presets.cool]
temp = 0.3
cache_type_k = "q4_0"
"""
    return load_model(write(tmp_path, "layered.toml", content))


def test_resolve_defaults_only(tmp_path: Path) -> None:
    model = make_model(tmp_path)
    settings = resolve_settings(model, None, "vulkan", {})
    assert settings == {"ctx_size": 262144, "temp": 0.7, "cache_type_k": "f16"}


def test_backend_overrides_preset(tmp_path: Path) -> None:
    model = make_model(tmp_path)
    settings = resolve_settings(model, "cool", "rocm", {})
    # preset set temp and cache_type_k; backend wins on cache_type_k
    assert settings["temp"] == 0.3
    assert settings["cache_type_k"] == "q8_0"
    assert settings["load_mode"] == "none"


def test_overrides_win_over_everything(tmp_path: Path) -> None:
    model = make_model(tmp_path)
    settings = resolve_settings(model, "cool", "rocm", {"cache_type_k": "f16"})
    assert settings["cache_type_k"] == "f16"


def test_none_overrides_are_ignored(tmp_path: Path) -> None:
    model = make_model(tmp_path)
    settings = resolve_settings(model, None, "rocm", {"temp": None})
    assert settings["temp"] == 0.7


def test_unknown_preset_raises_with_available_list(tmp_path: Path) -> None:
    model = make_model(tmp_path)
    with pytest.raises(ConfigError, match="cool"):
        resolve_settings(model, "c00l", "rocm", {})


def test_resolution_does_not_mutate_model(tmp_path: Path) -> None:
    model = make_model(tmp_path)
    before = dict(model.settings)
    resolve_settings(model, "cool", "rocm", {"extra": 1})
    assert model.settings == before


def test_load_global_missing_file_returns_defaults(tmp_path: Path) -> None:
    cfg = load_global(tmp_path / "nope.toml")
    assert cfg == GlobalConfig()
    assert cfg.default_backend == "rocm"
    assert cfg.port == 8080
    assert cfg.reserve_gb == 1.5
    assert cfg.name_prefix == "llamactl"


def test_load_global_partial_file_fills_defaults(tmp_path: Path) -> None:
    path = write(tmp_path, "g.toml", 'default_backend = "vulkan"\nport = 8081\n')
    cfg = load_global(path)
    assert cfg.default_backend == "vulkan"
    assert cfg.port == 8081
    assert cfg.default_mode == "native"  # untouched default


def test_load_global_expands_user_paths(tmp_path: Path) -> None:
    path = write(tmp_path, "g.toml", 'hf_cache = "~/somewhere"\n')
    cfg = load_global(path)
    assert "~" not in str(cfg.hf_cache)


def test_load_global_bad_toml_raises(tmp_path: Path) -> None:
    path = write(tmp_path, "g.toml", "port = [broken\n")
    with pytest.raises(ConfigError):
        load_global(path)


def test_load_global_wrong_typed_port_raises(tmp_path: Path) -> None:
    path = write(tmp_path, "g.toml", 'port = "8080"\n')
    with pytest.raises(ConfigError, match="port"):
        load_global(path)


def test_load_global_non_numeric_reserve_raises(tmp_path: Path) -> None:
    path = write(tmp_path, "g.toml", 'reserve_gb = "x"\n')
    with pytest.raises(ConfigError, match="reserve_gb"):
        load_global(path)


def test_load_global_int_reserve_accepted_as_float(tmp_path: Path) -> None:
    path = write(tmp_path, "g.toml", "reserve_gb = 2\n")
    cfg = load_global(path)
    assert cfg.reserve_gb == 2.0
    assert isinstance(cfg.reserve_gb, float)


def test_load_global_old_vram_budget_key_explains_replacement(tmp_path: Path) -> None:
    path = write(tmp_path, "g.toml", "vram_budget_gb = 11.0\n")
    with pytest.raises(ConfigError, match="reserve_gb"):
        load_global(path)


def test_load_global_slots_default_and_set(tmp_path: Path) -> None:
    assert load_global(write(tmp_path, "a.toml", "port = 8080\n")).slots == 4
    assert load_global(write(tmp_path, "b.toml", "slots = 2\n")).slots == 2


@pytest.mark.parametrize("raw", ["slots = 0", "slots = -1", 'slots = "4"', "slots = 2.5",
                                 "slots = true"])
def test_load_global_invalid_slots_raises(tmp_path: Path, raw: str) -> None:
    with pytest.raises(ConfigError, match="slots"):
        load_global(write(tmp_path, "g.toml", raw + "\n"))


def test_load_global_host_keys_default_and_set(tmp_path: Path) -> None:
    cfg = load_global(write(tmp_path, "a.toml", "port = 8080\n"))
    assert (cfg.ram_reserve_gb, cfg.stream_gb) == (4.0, 3.0)
    cfg = load_global(write(tmp_path, "b.toml", "ram_reserve_gb = 6\nstream_gb = 2.5\n"))
    assert (cfg.ram_reserve_gb, cfg.stream_gb) == (6.0, 2.5)


@pytest.mark.parametrize("raw", ['ram_reserve_gb = "four"', "ram_reserve_gb = 0",
                                 "ram_reserve_gb = -1", "ram_reserve_gb = true"])
def test_load_global_invalid_ram_reserve_raises(tmp_path: Path, raw: str) -> None:
    """Scenario: Invalid reserve."""
    with pytest.raises(ConfigError, match="ram_reserve_gb"):
        load_global(write(tmp_path, "g.toml", raw + "\n"))


@pytest.mark.parametrize("raw", ["stream_gb = 0", 'stream_gb = "3"', "stream_gb = -2"])
def test_load_global_invalid_stream_threshold_raises(tmp_path: Path, raw: str) -> None:
    """Scenario: Invalid stream threshold."""
    with pytest.raises(ConfigError, match="stream_gb"):
        load_global(write(tmp_path, "g.toml", raw + "\n"))


def test_checked_in_global_config_equals_defaults() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_global(repo_root / "configs" / "llamactl.toml")
    assert cfg == GlobalConfig()


def test_build_model_config_from_plain_dict(tmp_path):
    data = {"hf": "org/m:f", "name": "M", "settings": {"ctx_size": 4096}}
    mc = _build_model_config(data, tmp_path / "m.toml")
    assert isinstance(mc, ModelConfig)
    assert mc.id == "m"
    assert mc.hf == "org/m:f"
    assert mc.settings == {"ctx_size": 4096}


def test_resolve_settings_returns_deep_copy():
    mc = ModelConfig(
        id="m", name="M", fixed={"hf": "org/m:f"},
        settings={"stop": ["</s>"], "ctx_size": 4096},
        backends={}, presets={}, images={}, path=__import__("pathlib").Path("/x/m.toml"),
    )
    resolved = resolve_settings(mc, None, "rocm", {})
    resolved["stop"].append("INJECTED")
    resolved["ctx_size"] = 999
    assert mc.settings["stop"] == ["</s>"]
    assert mc.settings["ctx_size"] == 4096


# ── ~/ expansion ──────────────────────────────────────────────────────────────

@pytest.fixture
def home_u(monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path("/home/u")))


def test_expand_home_model_path(home_u) -> None:
    assert expand_home("~/LLM/a.gguf") == "/home/u/LLM/a.gguf"


def test_expand_home_comma_separated_shards(home_u) -> None:
    assert expand_home("~/e/a.gguf_file,~/e/b.gguf_file") == \
        "/home/u/e/a.gguf_file,/home/u/e/b.gguf_file"


def test_expand_home_recurses_into_lists_and_tables(home_u) -> None:
    data = {"shard": ["~/e/a", "/abs/b"], "settings": {"lora": ["~/l.gguf"]}}
    assert expand_home(data) == {"shard": ["/home/u/e/a", "/abs/b"],
                                 "settings": {"lora": ["/home/u/l.gguf"]}}


@pytest.mark.parametrize("value", [
    "per_layer_token_embd=CPU",   # other values untouched
    "~user/a.gguf",               # other users' homes are not expanded
    "/m/~/a.gguf",                # ~ in mid-element
    "a,b~/c",                     # ~/ not at the start of an element
])
def test_expand_home_leaves_other_values(home_u, value: str) -> None:
    assert expand_home(value) == value


def test_expand_home_keeps_non_strings(home_u) -> None:
    assert expand_home({"n": 4096, "on": True, "x": 0.5}) == {"n": 4096, "on": True, "x": 0.5}


# ── fixed top-level keys and load-time validation ─────────────────────────────

def files(tmp_path: Path, *names: str) -> list[str]:
    out = []
    for n in names:
        p = tmp_path / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"GGUF")
        out.append(str(p))
    return out


def build(tmp_path: Path, data: dict) -> ModelConfig:
    return _build_model_config(data, tmp_path / "e.toml")


def test_model_and_shard_config_fixed_keys(tmp_path: Path) -> None:
    model, shard = files(tmp_path, "m/a.gguf", "e/ple.gguf_file")
    mc = build(tmp_path, {"name": "E", "model": model, "shard": shard,
                          "settings": {"ctx_size": 4096}, "images": {"rocm": "img"}})
    assert mc.fixed == {"model": model, "shard": shard}
    assert mc.model_path == Path(model)
    assert mc.hf is None
    assert mc.shards == [Path(shard)]


@pytest.mark.parametrize("as_list", [False, True])
def test_shards_from_string_or_list(tmp_path: Path, as_list: bool) -> None:
    model, a, b = files(tmp_path, "m/a.gguf", "e/a.gguf_file", "e/b.gguf_file")
    mc = build(tmp_path, {"model": model, "shard": [a, b] if as_list else f"{a},{b}"})
    assert mc.shards == [Path(a), Path(b)]


def test_home_relative_model_and_shards_expanded(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    files(tmp_path, "LLM/a.gguf", "e/a.gguf_file", "e/b.gguf_file")
    mc = build(tmp_path, {"model": "~/LLM/a.gguf", "shard": "~/e/a.gguf_file,~/e/b.gguf_file",
                          "settings": {"override_tensor": "per_layer_token_embd=CPU"}})
    assert mc.model_path == tmp_path / "LLM/a.gguf"
    assert mc.fixed["shard"] == f"{tmp_path}/e/a.gguf_file,{tmp_path}/e/b.gguf_file"
    assert mc.settings["override_tensor"] == "per_layer_token_embd=CPU"


# One model source per config

def test_neither_source_names_model_and_hf(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="'model'.*'hf'"):
        build(tmp_path, {"name": "X", "settings": {"ctx_size": 1}})


def test_both_sources_rejected(tmp_path: Path) -> None:
    (model,) = files(tmp_path, "a.gguf")
    with pytest.raises(ConfigError, match="only one"):
        build(tmp_path, {"model": model, "hf": "org/repo:Q8_0"})


def test_unsupported_source_named(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="model_url"):
        build(tmp_path, {"hf": "org/repo:Q8_0", "model_url": "https://x/a.gguf"})


def test_shard_with_hf_needs_model(tmp_path: Path) -> None:
    (shard,) = files(tmp_path, "ple.gguf_file")
    with pytest.raises(ConfigError, match="'shard' needs 'model'"):
        build(tmp_path, {"hf": "org/repo:Q4_K_M", "shard": shard})


# Top-level keys are fixed per model id

def test_preset_swapping_the_engram_rejected(tmp_path: Path) -> None:
    model, shard, other = files(tmp_path, "a.gguf", "e1.gguf_file", "e2.gguf_file")
    with pytest.raises(ConfigError, match=r"'shard'.*\[presets\.x\]"):
        build(tmp_path, {"model": model, "shard": shard, "presets": {"x": {"shard": other}}})


def test_shard_only_in_settings_belongs_at_top_level(tmp_path: Path) -> None:
    model, shard = files(tmp_path, "a.gguf", "e.gguf_file")
    with pytest.raises(ConfigError, match="'shard' in \\[settings\\] belongs at the top level"):
        build(tmp_path, {"model": model, "settings": {"shard": shard}})


def test_same_key_at_top_level_and_in_settings(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"'jinja'.*\[settings\]"):
        build(tmp_path, {"hf": "org/repo:Q8_0", "jinja": True, "settings": {"jinja": True}})


def test_same_key_in_a_backend(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"'jinja'.*\[backends\.rocm\]"):
        build(tmp_path, {"hf": "org/repo:Q8_0", "jinja": True,
                         "backends": {"rocm": {"jinja": False}}})


# Local model files must exist

def test_relative_model_path_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="'model' must be an absolute path"):
        build(tmp_path, {"model": "LLM/a.gguf"})


def test_missing_engram_named(tmp_path: Path) -> None:
    (model,) = files(tmp_path, "a.gguf")
    missing = str(tmp_path / "e" / "missing.gguf_file")
    with pytest.raises(ConfigError, match=f"'shard'.*{missing}"):
        build(tmp_path, {"model": model, "shard": missing})


def test_missing_model_named(tmp_path: Path) -> None:
    missing = str(tmp_path / "gone.gguf")
    with pytest.raises(ConfigError, match=f"'model'.*{missing}"):
        build(tmp_path, {"model": missing})


def test_load_all_isolates_a_config_without_a_source(tmp_path: Path) -> None:
    write(tmp_path, "good.toml", VALID_TOML)
    bad = write(tmp_path, "bad.toml", 'name = "No source"\n[settings]\nctx_size = 1\n')
    models, errors = load_all(tmp_path)
    assert [m.id for m in models] == ["good"]
    assert list(errors) == [bad]
    assert "'model'" in errors[bad] and "'hf'" in errors[bad]


def test_engram_replaces_the_embedding_split(tmp_path: Path) -> None:
    # The engram layout leaves the per-layer embedding split out on purpose;
    # llama.cpp checks split completeness, llamactl does not.
    model, shard = files(tmp_path, "q4/X-00001-of-00002.gguf", "engram/ple.gguf_file")
    assert not (tmp_path / "q4" / "X-00002-of-00002.gguf").exists()
    path = write(tmp_path, "e.toml", f'model = "{model}"\nshard = "{shard}"\n')
    mc = load_model(path)
    from llamactl.core.mapper import build_server_argv
    argv = build_server_argv(mc.fixed, mc.settings, "h", 1)
    assert argv[:4] == ["--model", model, "--shard", shard]


def test_readme_model_examples_load(tmp_path: Path, monkeypatch) -> None:
    import re
    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text()
    section = readme.split("### Models: `configs/models/<id>.toml`", 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```toml\n(.*?)```", section, re.S)
    assert len(blocks) == 2
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    hf_cfg = load_model(write(tmp_path, "hf.toml", blocks[0]))
    assert hf_cfg.hf and hf_cfg.model_path is None
    for line in blocks[1].splitlines():   # create the files the engram example names
        if line.startswith(("model = ", "shard = ")):
            files(tmp_path, line.split('"')[1].removeprefix("~/"))
    engram = load_model(write(tmp_path, "engram.toml", blocks[1]))
    assert engram.model_path is not None and engram.model_path.is_relative_to(tmp_path)
    assert len(engram.shards) == 1


def test_unsupported_source_in_a_section_is_not_sent_to_the_top_level(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"unsupported model source 'hf_repo' in \[presets\.x\]"):
        build(tmp_path, {"hf": "org/repo:Q8_0", "presets": {"x": {"hf_repo": "o/r"}}})
