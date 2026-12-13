from __future__ import annotations

from llamactl.core.mapper import build_server_argv, to_argv


def test_int_value_maps_to_kebab_flag() -> None:
    assert to_argv({"ctx_size": 262144}) == ["--ctx-size", "262144"]


def test_string_value_passes_through() -> None:
    assert to_argv({"flash_attn": "on"}) == ["--flash-attn", "on"]


def test_float_value() -> None:
    assert to_argv({"temp": 0.6, "min_p": 0.0}) == ["--temp", "0.6", "--min-p", "0.0"]


def test_bool_true_emits_bare_flag() -> None:
    assert to_argv({"no_mmproj": True}) == ["--no-mmproj"]


def test_load_mode_maps_to_kebab_flag() -> None:
    # replaces the --no-mmap flag that upstream llama.cpp removed
    assert to_argv({"load_mode": "none"}) == ["--load-mode", "none"]


def test_bool_false_omits_flag() -> None:
    assert to_argv({"no_warmup": False}) == []


def test_none_omits_flag() -> None:
    assert to_argv({"model_draft": None}) == []


def test_list_repeats_flag() -> None:
    assert to_argv({"lora": ["a.gguf", "b.gguf"]}) == [
        "--lora", "a.gguf", "--lora", "b.gguf",
    ]


def test_exceptions_table_single_dash() -> None:
    assert to_argv({"cram": 2048}) == ["-cram", "2048"]


def test_reserved_keys_skipped() -> None:
    assert to_argv({"host": "0.0.0.0", "port": 8080}) == []


def test_unknown_key_flows_through() -> None:
    # The whole point: new upstream flags need zero code changes.
    assert to_argv({"some_new_flag": 5}) == ["--some-new-flag", "5"]


def test_insertion_order_preserved() -> None:
    assert to_argv({"b_key": 1, "a_key": 2}) == ["--b-key", "1", "--a-key", "2"]


def test_build_server_argv_wraps_hf_host_port() -> None:
    argv = build_server_argv({"hf": "org/model:Q5"}, {"ctx_size": 4096}, "0.0.0.0", 8080)
    assert argv == [
        "-hf", "org/model:Q5",
        "--ctx-size", "4096",
        "--host", "0.0.0.0",
        "--port", "8080",
    ]


def test_float_scientific_notation_pinned() -> None:
    # str() of small floats yields scientific notation; llama-server's
    # std::stof accepts it. Pin the format so a formatting change is caught.
    assert to_argv({"min_p": 1e-05}) == ["--min-p", "1e-05"]


# Pinned before top-level keys became flags: an hf config must keep this argv.
PINNED_SETTINGS = {"ctx_size": 32768, "n_cpu_moe": 36, "flash_attn": "on", "jinja": True,
                   "no_warmup": False, "cram": 8192, "lora": ["a.gguf", "b.gguf"],
                   "temp": 0.6}
PINNED_ARGV = [
    "-hf", "org/repo:Q8_0",
    "--ctx-size", "32768", "--n-cpu-moe", "36", "--flash-attn", "on", "--jinja",
    "-cram", "8192", "--lora", "a.gguf", "--lora", "b.gguf", "--temp", "0.6",
    "--host", "127.0.0.1", "--port", "8080",
]


def test_hf_config_argv_pinned() -> None:
    assert build_server_argv({"hf": "org/repo:Q8_0"}, PINNED_SETTINGS, "127.0.0.1", 8080) == PINNED_ARGV


def test_local_model_path_becomes_model_flag() -> None:
    argv = build_server_argv({"model": "/m/a.gguf"}, {"ctx_size": 4096}, "h", 1)
    assert argv[:4] == ["--model", "/m/a.gguf", "--ctx-size", "4096"]


def test_hf_keeps_single_dash_flag() -> None:
    assert build_server_argv({"hf": "org/repo:Q8_0"}, {}, "h", 1)[:2] == ["-hf", "org/repo:Q8_0"]


def test_engram_shard_at_top_level_before_settings() -> None:
    argv = build_server_argv({"model": "/m/a.gguf", "shard": "/e/ple.gguf_file"},
                             {"ctx_size": 4096}, "h", 1)
    assert argv[:4] == ["--model", "/m/a.gguf", "--shard", "/e/ple.gguf_file"]
    assert argv[4] == "--ctx-size"
