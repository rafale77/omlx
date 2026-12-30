# SPDX-License-Identifier: Apache-2.0
"""Tests for the Oxil external engine and its integration."""

import asyncio
import io
import json
import stat
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from omlx.admin import routes as admin_routes
from omlx.engine import oxil as oxil_mod
from omlx.engine.oxil import (
    OxilEngine,
    OxilOptions,
    OxilTarget,
    find_oxil_binary,
    inspect_oxil_binary,
    install_oxil,
    oxil_memory_estimate,
    oxil_native_params,
    resolve_oxil_target,
)
from omlx.engine.splash import EXTERNAL_ENGINES, SplashEngine
from omlx.engine_pool import EnginePool
from omlx.exceptions import InvalidRequestError
from omlx.model_discovery import discover_models
from omlx.settings import GlobalSettings, IntegrationSettings


@pytest.fixture
def fake_oxil(tmp_path):
    path = tmp_path / "bin" / "oxil-server"
    path.parent.mkdir()
    path.write_text(
        "#!/bin/sh\n"
        "if [ \"$1\" = --version ]; then echo 'oxil 0.3.3'; exit 0; fi\n"
        "exit 0\n"
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.fixture
def oxil_model(tmp_path):
    model = tmp_path / "models" / "org" / "Native-Oxil"
    model.mkdir(parents=True)
    (model / "params.json").write_text(
        json.dumps(
            {
                "model_type": "mistral5",
                "max_position_embeddings": 4096,
                "oxil_pack": {"format": "test"},
            }
        )
    )
    (model / "model.safetensors").write_bytes(b"\0" * 32)
    (model / "weights").mkdir()
    (model / "weights" / "model.fitq").write_bytes(b"\0" * 64)
    return model


def _engine(model, binary, tmp_path, **options):
    return OxilEngine(
        model_name=str(model),
        model_id="native",
        target=OxilTarget(binary, "mistral5", oxil_mod.read_oxil_config(model) or {}),
        log_dir=tmp_path / "logs",
        options=OxilOptions(**options),
    )


async def _drain(stream):
    async for _ in stream:
        pass


def test_registered():
    assert EXTERNAL_ENGINES["oxil"] == "Oxil"
    assert issubclass(OxilEngine, SplashEngine)
    assert OxilEngine.external_engine_id == "oxil"


def test_native_params_and_recursive_discovery(oxil_model):
    assert oxil_native_params(oxil_model) is not None
    models = discover_models(oxil_model.parent.parent)
    model = models["Native-Oxil"]
    assert model.config_model_type == "mistral5"
    assert model.engine_type == "batched"
    assert model.model_context_length == 4096
    assert model.estimated_size == 96
    assert model.source_repo_id == "org/Native-Oxil"


def test_sushi_params_are_not_oxil(tmp_path):
    model = tmp_path / "sushi"
    model.mkdir()
    (model / "params.json").write_text(
        json.dumps(
            {
                "model_type": "mistral5",
                "sushi_mistral5_pack": {"format": "mistral5_lossless_v1"},
            }
        )
    )
    assert oxil_native_params(model) is None


def test_config_json_is_not_native_oxil(tmp_path):
    model = tmp_path / "plain"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "mistral5"}))
    (model / "params.json").write_text(json.dumps({"model_type": "mistral5"}))
    assert oxil_native_params(model) is None


def test_gguf_estimate_counts_hybrid_kv_layers(tmp_path, write_gguf):
    source = write_gguf(
        tmp_path / "models" / "NemoChonk-Nano-95B-A7B-Preview-IQ3_S.gguf",
        {
            "general.architecture": "nemochonk",
            "nemochonk.block_count": 4,
            "nemochonk.context_length": 262144,
            "nemochonk.embedding_length": 3072,
            "nemochonk.attention.head_count": 16,
            "nemochonk.attention.head_count_kv": [0, 1, 0, 1],
            "nemochonk.attention.key_length": 256,
        },
        size=4096,
    )
    models = discover_models(tmp_path / "models", tmp_path / "gguf")
    folder = models[source.stem].model_path

    one = oxil_memory_estimate(folder, ctx_size=1)
    two = oxil_memory_estimate(folder, ctx_size=2)
    # Two KV layers x K/V x 1 head x 256 values, then tq4.
    assert two - one == 2 * 2 * 1 * 256 // 2 + 2 * 2 * 1 * 256 // 16


def test_find_binary_and_resolve_target(fake_oxil, oxil_model):
    binary, reason = find_oxil_binary(str(fake_oxil))
    assert binary is not None, reason
    assert binary.version == "0.3.3"
    assert binary.version_tuple == (0, 3, 3)
    target, reason = resolve_oxil_target(oxil_model, str(fake_oxil))
    assert target is not None, reason
    assert target.family == "mistral5"
    assert target.context_length == 4096
    missing, reason = inspect_oxil_binary(
        fake_oxil.parent / "missing", auto_detected=False
    )
    assert missing is None and "not an executable" in reason


def test_auto_install_target(oxil_model, monkeypatch):
    monkeypatch.setattr(oxil_mod, "find_oxil_binary", lambda _: (None, "missing"))
    target, _ = resolve_oxil_target(oxil_model, None)
    assert target is None
    target, _ = resolve_oxil_target(oxil_model, None, auto_install=True)
    assert target is not None and target.binary is None
    target, _ = resolve_oxil_target(oxil_model, "/nope/oxil", auto_install=True)
    assert target is None


def test_install_from_release_tarball(fake_oxil, tmp_path, monkeypatch):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(fake_oxil, arcname="oxil-macos-arm64/oxil-server")
    payload = buf.getvalue()

    class FakeStream:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            pass

        def iter_bytes(self):
            yield payload

    monkeypatch.setattr(oxil_mod.httpx, "stream", FakeStream)
    dest = tmp_path / "omlx-bin" / "oxil-macos-arm64"
    binary = install_oxil(dest, "https://example.invalid/oxil.tgz")
    assert binary == dest / "oxil-server"
    found, reason = inspect_oxil_binary(binary, auto_detected=True)
    assert found is not None, reason
    assert found.version == "0.3.3"


def test_settings_roundtrip_and_validation(tmp_path):
    settings = IntegrationSettings()
    settings.oxil_path = "/x/oxil"
    settings.oxil_kv_quant = "bf16"
    settings.oxil_memory_ceiling_gib = 8
    settings.oxil_dflash = False
    settings.oxil_dflash_dir = "/draft"
    settings.oxil_mtp = False
    settings.oxil_ssd_cache_dir = "/cache"
    settings.oxil_no_ssd_cache = True
    settings.oxil_ssd_max_gb = 0
    settings.oxil_max_batch_size = 4
    settings.oxil_extra_args = "--foo bar"
    settings.oxil_auto_install = True
    back = IntegrationSettings.from_dict(settings.to_dict())
    assert back.oxil_path == "/x/oxil"
    assert back.oxil_kv_quant == "bf16"
    assert back.oxil_memory_ceiling_gib == 8
    assert back.oxil_dflash is False
    assert back.oxil_dflash_dir == "/draft"
    assert back.oxil_mtp is False
    assert back.oxil_ssd_cache_dir == "/cache"
    assert back.oxil_no_ssd_cache is True
    assert back.oxil_ssd_max_gb == 0
    assert back.oxil_max_batch_size == 4
    assert back.oxil_extra_args == "--foo bar"
    assert back.oxil_auto_install is True

    global_settings = GlobalSettings(base_path=tmp_path)
    global_settings.integrations.oxil_kv_quant = "bad"
    global_settings.integrations.oxil_memory_ceiling_gib = 0
    global_settings.integrations.oxil_ssd_max_gb = -1
    global_settings.integrations.oxil_max_batch_size = 0
    errors = global_settings.validate()
    for field in (
        "oxil_kv_quant",
        "oxil_memory_ceiling_gib",
        "oxil_ssd_max_gb",
        "oxil_max_batch_size",
    ):
        assert any(field in error for error in errors), field


def test_serve_command(fake_oxil, oxil_model, tmp_path):
    binary, _ = find_oxil_binary(str(fake_oxil))
    engine = _engine(
        oxil_model,
        binary,
        tmp_path,
        kv_quant="bf16",
        memory_ceiling_gib=8,
        dflash=False,
        mtp=False,
        no_ssd_cache=True,
        max_batch_size=4,
        extra_args=["--foo", "bar"],
    )
    command = engine._serve_command(4321)
    assert command[0] == str(fake_oxil)
    assert command[1:3] == ["--model-dir", str(oxil_model)]
    for flag, value in (
        ("--port", "4321"),
        ("--kv-quant", "bf16"),
        ("--memory-ceiling-gib", "8"),
        ("--max-batch-size", "4"),
    ):
        index = command.index(flag)
        assert command[index + 1] == value
    assert "--no-dflash" in command
    assert "--no-mtp" in command
    assert "--no-ssd-cache" in command
    assert "--ssd-max-gb" not in command
    assert command[-2:] == ["--foo", "bar"]


def test_stream_chat_forwards_template_and_effort(
    fake_oxil, oxil_model, tmp_path, monkeypatch
):
    binary, _ = find_oxil_binary(str(fake_oxil))
    engine = _engine(oxil_model, binary, tmp_path)
    engine._efforts = ["off", "low", "high"]
    captured = {}

    async def fake_stream(body, request_id=None, path="/v1/chat/completions"):
        captured.update(body)
        return
        yield

    monkeypatch.setattr(engine, "_stream", fake_stream)
    asyncio.run(
        _drain(
            engine.stream_chat(
                [{"role": "user", "content": "hi"}],
                frequency_penalty=None,
                chat_template_kwargs={
                    "reasoning_effort": "xhigh",
                    "enable_thinking": True,
                    "preserve_thinking": True,
                    "custom": "value",
                },
            )
        )
    )
    assert captured["reasoning_effort"] == "high"
    assert captured["enable_thinking"] is True
    assert captured["preserve_thinking"] is True
    assert captured["chat_template_kwargs"]["custom"] == "value"
    assert "reasoning_effort" not in captured["chat_template_kwargs"]

    with pytest.raises(InvalidRequestError):
        asyncio.run(
            _drain(
                engine.stream_chat(
                    [{"role": "user", "content": "hi"}],
                    reasoning_effort="bogus",
                )
            )
        )

    engine._efforts = ["low", "high"]
    captured.clear()
    asyncio.run(
        _drain(
            engine.stream_chat(
                [{"role": "user", "content": "hi"}], thinking_budget=0
            )
        )
    )
    assert captured["enable_thinking"] is False
    assert "reasoning_effort" not in captured


def test_memory_and_benchmark_endpoint(
    fake_oxil, oxil_model, tmp_path, monkeypatch
):
    binary, _ = find_oxil_binary(str(fake_oxil))
    engine = _engine(oxil_model, binary, tmp_path)
    engine._memory_budget = 40
    assert engine._weights_bytes() == 40
    assert engine.process_memory_bytes() == 0

    engine._process = SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(engine, "_group_pids", lambda: [123])
    monkeypatch.setattr(oxil_mod, "get_phys_footprint", lambda pid: 25)
    engine._status = {"phys_footprint_bytes": 50}
    assert engine.process_memory_bytes() == 50

    engine._base_url = "http://127.0.0.1:1234"
    engine._served_id = "served"
    engine._efforts = ["low", "high"]
    endpoint = engine.benchmark_endpoint()
    assert endpoint["model"] == "served"
    assert endpoint["extra_body"] == {}
    engine._efforts = ["off", "low"]
    assert engine.benchmark_endpoint()["extra_body"] == {
        "reasoning_effort": "off"
    }


def test_pool_and_admin_routing(fake_oxil, oxil_model):
    pool = EnginePool.__new__(EnginePool)
    pool._entries = {
        "native": SimpleNamespace(
            model_path=str(oxil_model), model_format="mlx", engine_type="batched"
        )
    }
    assert pool.external_engine_id("native", None) == "oxil"
    assert (
        pool.external_engine_id("native", SimpleNamespace(external_engine="splash"))
        == "splash"
    )

    model_info = {
        "id": "native",
        "model_path": str(oxil_model),
        "config_model_type": "mistral5",
        "engine_type": "batched",
    }
    assert admin_routes._oxil_pack_engine(model_info) == "oxil"
    binary, _ = find_oxil_binary(str(fake_oxil))
    target = OxilTarget(binary, "mistral5", {})
    fake_pool = SimpleNamespace(oxil_target=lambda model_id: (target, ""))
    options = admin_routes._external_engines_for_model(fake_pool, model_info, None)
    assert [option["id"] for option in options] == ["oxil"]
    assert options[0]["compatible"] is True


def test_oxil_models_dir_is_scanned(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    models_dir = tmp_path / "oxil-models"
    active = models_dir / "active-pack"
    active.mkdir(parents=True)
    config_dir = tmp_path / ".config" / "oxil"
    config_dir.mkdir(parents=True)
    (config_dir / "config.json").write_text(json.dumps({"model_dir": str(active)}))
    settings = GlobalSettings(base_path=tmp_path / ".omlx")
    dirs = settings.get_effective_model_dirs()
    assert models_dir.resolve() in dirs
    settings.integrations.oxil_scan_models_dir = False
    assert models_dir.resolve() not in settings.get_effective_model_dirs()