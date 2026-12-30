# SPDX-License-Identifier: Apache-2.0
"""OXIL engine: serve a checkpoint through an ``oxil-server`` process.

OXIL (https://github.com/zach0028/oxil) is a Rust/Metal engine with an
OpenAI-compatible chat API.  It runs outside oMLX, so this adapter reuses
Splash's process-group and streaming machinery while implementing OXIL's
``oxil-server`` command line, ``/health`` readiness probe, and request fields.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx

from ..exceptions import InvalidRequestError
from ..prefill_progress import get_prefill_tracker
from ..utils.proc_memory import get_phys_footprint
from .base import GenerationOutput
from .splash import (
    REQUEST_TIMEOUT_SECONDS,
    SplashEngine,
    _LiveRequest,
    _StreamState,
    _check_media,
    _failure_summary,
    _free_port,
    _text_of,
    _watchdog_command,
    splash_messages,
)
from .sushi import pick_effort

logger = logging.getLogger(__name__)

OXIL_STARTUP_TIMEOUT_SECONDS = 1200
OXIL_READY_POLL_SECONDS = 0.5
VERSION_TIMEOUT_SECONDS = 30
OXIL_INSTALL_HINT = (
    "OXIL is not installed: brew install zach0028/oxil/oxil, or download "
    "oxil-server from https://github.com/zach0028/oxil/releases and set its "
    "path in oMLX settings (integrations.oxil_path)"
)
OXIL_INSTALL_DIR = Path.home() / ".omlx" / "bin" / "oxil-macos-arm64"
OXIL_RELEASE_API_URL = "https://api.github.com/repos/zach0028/oxil/releases/latest"

# OXIL reads MLX, native, Universal Transformer, and GGUF checkpoints.
OXIL_QWEN4_MODEL_TYPES = frozenset({"qwen4_moe", "qwen4_moe_text"})
OXIL_MISTRAL5_MODEL_TYPES = frozenset({"mistral5", "mistral_large5"})
OXIL_UNIVERSAL_MODEL_TYPES = frozenset(
    {
        "muse_glimmer",
        "muse_glimmer_text",
        "llama",
        "qwen2",
        "qwen3",
        "gemma2",
        "gemma3",
        "gemma3_text",
        "mistral",
    }
)
OXIL_MODEL_TYPES = (
    OXIL_QWEN4_MODEL_TYPES
    | OXIL_MISTRAL5_MODEL_TYPES
    | OXIL_UNIVERSAL_MODEL_TYPES
)

_OXIL_RUNTIME_RESERVE_BYTES = 3 * 1024**3
_OXIL_DEFAULT_CONTEXT = 131072
_OXIL_EFFORT_ALIASES = {
    "off": "off",
    "none": "off",
    "disabled": "off",
    "low": "low",
    "minimal": "low",
    "high": "high",
    "medium": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
    "on": "high",
}
_OXIL_EFFORT_ORDER = ("off", "low", "high", "xhigh")


@dataclass(frozen=True)
class OxilBinary:
    """An installed ``oxil-server`` executable."""

    path: Path
    version: str
    auto_detected: bool

    @property
    def version_tuple(self) -> tuple[int, int, int]:
        match = re.match(r"(\d+)\.(\d+)\.(\d+)", self.version)
        if match is None:
            return (0, 0, 0)
        return tuple(int(part) for part in match.groups())

    @property
    def label(self) -> str:
        return "Oxil"


@dataclass(frozen=True)
class OxilTarget:
    """A checkpoint and the OXIL binary that can serve it."""

    binary: OxilBinary | None
    model_type: str
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def family(self) -> str | None:
        return oxil_family(self.model_type, self.config)

    @property
    def context_length(self) -> int | None:
        text = self.config.get("text_config") or self.config
        value = text.get("max_position_embeddings")
        return value if isinstance(value, int) and value > 0 else None

    @property
    def accepts_image_input(self) -> bool:
        return bool(self.config.get("vision_config") or self.config.get("vision_encoder"))


@dataclass
class OxilOptions:
    """Options passed to one ``oxil-server`` process."""

    kv_quant: str = "tq4"
    memory_ceiling_gib: int | None = None
    dflash: bool = True
    dflash_dir: Path | None = None
    mtp: bool = True
    ssd_cache_dir: Path | None = None
    no_ssd_cache: bool = False
    ssd_max_gb: int = 12
    max_batch_size: int | None = None
    extra_args: list[str] = field(default_factory=list)
    auto_install: bool = False


def _executable(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def oxil_env() -> dict[str, str]:
    """Return an environment without oMLX's bundled Python paths."""
    return {
        key: value
        for key, value in os.environ.items()
        if key
        not in (
            "PYTHONHOME",
            "PYTHONPATH",
            "PYTHONDONTWRITEBYTECODE",
            "PYTHONNOUSERSITE",
        )
    }


def _read_version(path: Path) -> str | None:
    try:
        result = subprocess.run(
            [str(path), "--version"],
            capture_output=True,
            text=True,
            timeout=VERSION_TIMEOUT_SECONDS,
            env=oxil_env(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("OXIL: %s --version failed: %s", path, exc)
        return None
    match = re.search(r"\d+\.\d+\.\d+\S*", result.stdout + result.stderr)
    return match.group(0) if match else None


def inspect_oxil_binary(
    path: Path, *, auto_detected: bool
) -> tuple[OxilBinary | None, str]:
    """Validate an OXIL server executable and read its version."""
    if not _executable(path):
        return None, f"{path} is not an executable file"
    try:
        path.stat()
    except OSError:
        return None, f"{path} is not readable"
    version = _read_version(path)
    if version is None:
        return None, f"{path} did not report an OXIL version"
    return OxilBinary(path, version, auto_detected), ""


def _candidate_dirs() -> tuple[Path, ...]:
    return (
        Path.home() / ".omlx" / "bin" / "oxil-macos-arm64",
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
        Path.home() / ".local" / "bin",
        Path.home() / "Downloads" / "oxil-macos-arm64",
    )


def find_oxil_binary(configured: str | None) -> tuple[OxilBinary | None, str]:
    """Find the configured or installed ``oxil-server`` executable."""
    if configured:
        return inspect_oxil_binary(
            Path(configured).expanduser(), auto_detected=False
        )
    found = shutil.which("oxil-server")
    candidates = [Path(found)] if found else []
    candidates.extend(directory / "oxil-server" for directory in _candidate_dirs())
    for path in candidates:
        if not _executable(path):
            continue
        binary, reason = inspect_oxil_binary(path, auto_detected=True)
        if binary is not None:
            return binary, ""
    return None, OXIL_INSTALL_HINT


def read_oxil_config(model_path: str | Path) -> dict[str, Any] | None:
    """Read an OXIL checkpoint's ``config.json`` or native ``params.json``."""
    path = Path(model_path).expanduser()
    config_dir = path.parent if path.is_file() else path
    config_path = config_dir / "config.json"
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text())
        except (OSError, ValueError):
            return None
        return config if isinstance(config, dict) else None
    params_path = config_dir / "params.json"
    if params_path.is_file():
        try:
            params = json.loads(params_path.read_text())
        except (OSError, ValueError):
            return None
        if isinstance(params, dict):
            return params
    return None


def install_oxil(
    dest: Path = OXIL_INSTALL_DIR, url: str | None = None
) -> Path:
    """Download and unpack the latest macOS arm64 OXIL release."""
    import tarfile
    import tempfile

    if url is None:
        with httpx.stream(
            "GET",
            OXIL_RELEASE_API_URL,
            follow_redirects=True,
            timeout=httpx.Timeout(30, read=60),
        ) as response:
            response.raise_for_status()
            release = response.json()
        asset = next(
            (
                item
                for item in release.get("assets", [])
                if item.get("name", "").endswith(".tar.gz")
                and "macos-arm64" in item.get("name", "")
            ),
            None,
        )
        if asset is None or not asset.get("browser_download_url"):
            raise RuntimeError("the OXIL release has no macOS arm64 archive")
        url = asset["browser_download_url"]

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("OXIL: downloading %s", url)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".oxil-dl-") as tmp:
        archive = Path(tmp) / "oxil.tar.gz"
        with httpx.stream(
            "GET", url, follow_redirects=True, timeout=httpx.Timeout(30, read=600)
        ) as response:
            response.raise_for_status()
            with open(archive, "wb") as out:
                for chunk in response.iter_bytes():
                    out.write(chunk)
        unpack = Path(tmp) / "unpack"
        with tarfile.open(archive) as tar:
            tar.extractall(unpack, filter="data")
        found = next(
            (p for p in unpack.rglob("oxil-server") if p.is_file()),
            None,
        )
        if found is None:
            raise RuntimeError(f"the OXIL release at {url} has no `oxil-server` binary")
        found.chmod(found.stat().st_mode | 0o111)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(found.parent), str(dest))
    binary = dest / "oxil-server"
    logger.info("OXIL: installed %s", binary)
    return binary


def oxil_model_type(config: dict[str, Any]) -> str:
    """Return the checkpoint's architecture label used by OXIL."""
    model_type = config.get("model_type")
    if isinstance(model_type, str) and model_type:
        return model_type
    text = config.get("text_config")
    if isinstance(text, dict) and isinstance(text.get("model_type"), str):
        return text["model_type"]
    if config.get("hybrid_layer_pattern") is not None and config.get("gdp") is not None:
        return "mistral5"
    return ""


def oxil_family(model_type: str, config: dict[str, Any]) -> str | None:
    """Map a checkpoint architecture to OXIL's serving family."""
    if config.get("dflash_config") is not None:
        return None
    if model_type == "gguf" or config.get("omlx_gguf") is not None:
        return "gguf"
    if model_type in OXIL_QWEN4_MODEL_TYPES:
        return "qwen4"
    if model_type in OXIL_MISTRAL5_MODEL_TYPES:
        return "mistral5"
    if model_type in OXIL_UNIVERSAL_MODEL_TYPES:
        return "universal"
    return None


def is_oxil_config(config: dict[str, Any]) -> bool:
    """Whether a parsed checkpoint config is supported by OXIL."""
    return oxil_family(oxil_model_type(config), config) is not None


def oxil_native_params(model_path: str | Path) -> dict[str, Any] | None:
    """Return supported native OXIL parameters, excluding config.json checkpoints."""
    path = Path(model_path).expanduser()
    if (path / "config.json").exists():
        return None
    try:
        params = json.loads((path / "params.json").read_text())
    except (OSError, ValueError):
        return None
    if (
        not isinstance(params, dict)
        or params.get("sushi_mistral5_pack") is not None
        or not is_oxil_config(params)
    ):
        return None
    model_type = oxil_model_type(params)
    native = (
        (params.get("hybrid_layer_pattern") is not None and params.get("gdp") is not None)
        or params.get("oxil_pack") is not None
        or model_type in OXIL_MISTRAL5_MODEL_TYPES
        or any(path.rglob("*.fitq"))
    )
    if not native:
        return None
    return params


def resolve_oxil_target(
    model_path: str | Path,
    configured_binary: str | None,
    auto_install: bool = False,
) -> tuple[OxilTarget | None, str]:
    """Check whether OXIL can serve ``model_path`` and find its binary."""
    path = Path(model_path).expanduser()
    config = read_oxil_config(path)
    if config is None:
        return None, "failed to read config.json or params.json"
    model_type = oxil_model_type(config)
    family = oxil_family(model_type, config)
    if family is None:
        supported = ", ".join(sorted(OXIL_MODEL_TYPES))
        return None, f"OXIL does not serve this architecture ({model_type or 'unknown'}); supported: {supported}"
    binary, reason = find_oxil_binary(configured_binary)
    if binary is None and not (auto_install and not configured_binary):
        return None, reason
    return OxilTarget(binary, model_type or "mistral5", config), ""


def _weights_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    config = read_oxil_config(path) or {}
    source = config.get("omlx_gguf")
    if source is not None:
        names = list(source.get("parts") or [])
        names += (source.get("projectors") or [])[:1]
        weights = [path / name for name in names]
    else:
        weights = [
            weight
            for pattern in ("*.safetensors", "*.fitq")
            for weight in path.rglob(pattern)
        ]
    total = 0
    for weight in weights:
        try:
            total += weight.stat().st_size
        except OSError:
            continue
    return total


def _kv_bytes_per_token(config: dict[str, Any], kv_quant: str) -> int:
    text = config.get("text_config") or config
    layer_types = text.get("layer_types") or []
    if layer_types:
        layers = sum(kind == "full_attention" for kind in layer_types)
    else:
        layers = int(text.get("kv_layer_count") or 0)
        if not layers:
            layers = int(text.get("num_hidden_layers") or 1)
            interval = int(text.get("full_attention_interval") or 1)
            layers = max(1, layers // max(1, interval))
    heads = int(text.get("num_key_value_heads") or text.get("num_attention_heads") or 1)
    hidden = int(text.get("hidden_size") or heads)
    head_dim = int(text.get("head_dim") or max(1, hidden // heads))
    values = max(1, layers * 2 * heads * head_dim)
    if kv_quant == "tq4":
        return max(1, values // 2 + values // 16)
    return values * 2


def oxil_memory_estimate(
    model_path: str | Path,
    ctx_size: int | None = None,
    kv_quant: str = "tq4",
    draft_path: Path | None = None,
) -> int:
    """Estimate OXIL's resident weights, KV cache, and runtime reserve."""
    path = Path(model_path).expanduser()
    config = read_oxil_config(path) or {}
    text = config.get("text_config") or config
    context = ctx_size or int(text.get("max_position_embeddings") or _OXIL_DEFAULT_CONTEXT)
    estimate = _weights_bytes(path) + _kv_bytes_per_token(config, kv_quant) * context
    estimate += _OXIL_RUNTIME_RESERVE_BYTES
    if draft_path is not None:
        estimate += _weights_bytes(draft_path) // 4
    return estimate


class OxilEngine(SplashEngine):
    """Serve one checkpoint through an ``oxil-server`` child process."""

    external_engine_id = "oxil"
    _prefill_memory_guard_managed_externally = True
    supports_native_response_format = True
    handles_tool_choice = True

    def __init__(
        self,
        model_name: str,
        model_id: str,
        target: OxilTarget,
        log_dir: Path | None,
        options: OxilOptions,
        memory_budget_bytes: int = 0,
    ) -> None:
        self._path = Path(model_name).expanduser()
        self._model_id = model_id
        self._target = target
        self._options = options
        self._memory_budget = memory_budget_bytes
        self._process: subprocess.Popen | None = None
        self._client: httpx.AsyncClient | None = None
        self._base_url = ""
        self._repo_id = self._path.name
        self._served_id = self._repo_id
        slug = re.sub(r"[^A-Za-z0-9._-]+", "--", model_id)
        self._log_path = log_dir / f"{slug}.log" if log_dir else None
        self._log_offset = 0
        self._active = 0
        self._requests = 0
        self._live: dict[str, _LiveRequest] = {}
        self._weights_size: int | None = None
        self._tokenizer: Any = None
        config = read_oxil_config(self._path) or {}
        self._model_type = oxil_model_type(config) or target.model_type
        self._status: dict[str, Any] | None = None
        self._status_task: asyncio.Task | None = None
        self._status_refresh: asyncio.Task | None = None
        self._context_length = target.context_length
        self._vision = target.accepts_image_input
        self._efforts: list[str] = []

    @property
    def unsupported_request_fields(self) -> tuple[str, ...]:
        return (
            "logit_bias",
            "no_repeat_ngram_size",
            "ngram_window",
            "repetition_context_size",
            "repetition_penalty",
            "frequency_penalty",
            "ignore_eos",
            "xtc_probability",
            "xtc_threshold",
            "thinking_budget",
            "return_progress",
            "logprobs",
            "top_logprobs",
            "structured_outputs",
            "guided_grammar",
        )

    @property
    def accepts_image_input(self) -> bool:
        return self._vision

    @property
    def max_context_tokens(self) -> int | None:
        value = (self._status or {}).get("max_context_tokens")
        if isinstance(value, int) and value > 0:
            return value
        return self._context_length

    @property
    def ssd_cache_dir(self) -> Path | None:
        # OXIL owns its HYPIC cache; do not expose it as Splash's cache.
        return None

    @property
    def runtime_failed_reason(self) -> str | None:
        process = self._process
        if process is None or process.poll() is None:
            return None
        return f"OXIL exited with code {process.returncode}: {self._log_excerpt()}"

    def _log_excerpt(self) -> str:
        if self._log_path is None:
            return "(logs are not saved to disk)"
        return f"{_failure_summary(self._log_path, self._log_offset)} (log: {self._log_path})"

    def _load_tokenizer(self) -> None:
        config = read_oxil_config(self._path) or {}
        self._model_type = oxil_model_type(config) or self._model_type
        tokenizer_dir = self._path.parent if self._path.is_file() else self._path
        try:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        except Exception as exc:
            logger.warning("OXIL: no Hugging Face tokenizer for %s (%s); token counts are estimated", self._path, exc)
            self._tokenizer = None

    def _ensure_binary(self) -> None:
        if self._target.binary is not None:
            return
        if not self._options.auto_install:
            raise RuntimeError(OXIL_INSTALL_HINT)
        binary, _ = find_oxil_binary(None)
        if binary is None:
            binary_path = install_oxil(_candidate_dirs()[0])
            binary, reason = inspect_oxil_binary(binary_path, auto_detected=True)
            if binary is None:
                raise RuntimeError(f"OXIL was downloaded but does not run: {reason}")
        self._target = OxilTarget(binary, self._target.model_type, self._target.config)

    def _serve_command(self, port: int) -> list[str]:
        if self._target.binary is None:
            raise RuntimeError(OXIL_INSTALL_HINT)
        options = self._options
        command = [
            str(self._target.binary.path),
            "--model-dir",
            str(self._path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--kv-quant",
            options.kv_quant,
        ]
        if options.memory_ceiling_gib is not None:
            command += ["--memory-ceiling-gib", str(options.memory_ceiling_gib)]
        if not options.dflash:
            command.append("--no-dflash")
        elif options.dflash_dir is not None:
            command += ["--dflash-dir", str(options.dflash_dir)]
        if not options.mtp:
            command.append("--no-mtp")
        if options.no_ssd_cache:
            command.append("--no-ssd-cache")
        elif options.ssd_cache_dir is not None:
            command += ["--ssd-cache-dir", str(options.ssd_cache_dir)]
        if options.ssd_max_gb > 0 and not options.no_ssd_cache:
            command += ["--ssd-max-gb", str(options.ssd_max_gb)]
        if options.max_batch_size is not None:
            command += ["--max-batch-size", str(options.max_batch_size)]
        command.extend(options.extra_args)
        return command

    async def start(self) -> None:
        if self._process is not None:
            if self._process.poll() is None:
                return
            raise RuntimeError(self.runtime_failed_reason)
        await asyncio.to_thread(self._ensure_binary)
        port = _free_port()
        self._base_url = f"http://127.0.0.1:{port}"
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=REQUEST_TIMEOUT_SECONDS,
            trust_env=False,
        )
        command = self._serve_command(port)
        log = None
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            log = open(self._log_path, "ab")
            self._log_offset = log.tell()
        logger.info("OXIL: starting %s (log: %s)", shlex.join(command), self._log_path)
        try:
            self._process = subprocess.Popen(
                _watchdog_command(command),
                stdout=log if log is not None else subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                env=oxil_env(),
                start_new_session=True,
            )
        finally:
            if log is not None:
                log.close()
        tokenizer = asyncio.create_task(asyncio.to_thread(self._load_tokenizer))
        try:
            await self._wait_until_ready()
            await tokenizer
            await self._refresh_status()
            self._status_task = asyncio.create_task(self._poll_status())
        except BaseException:
            if not tokenizer.done():
                tokenizer.cancel()
            await self.stop()
            raise

    async def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + OXIL_STARTUP_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if self._process is not None and self._process.poll() is not None:
                raise RuntimeError(
                    f"OXIL exited with code {self._process.returncode} while loading "
                    f"{self._path.name}: {self._log_excerpt()}"
                )
            if self._client is None:
                raise RuntimeError("OXIL engine is not started")
            try:
                response = await self._client.get("/health", timeout=2)
                response.raise_for_status()
                health = response.json()
            except (httpx.HTTPError, ValueError):
                health = None
            if isinstance(health, dict) and health.get("loaded_model"):
                self._status = health
                self._repo_id = str(health["loaded_model"])
                self._served_id = self._repo_id
                context = health.get("max_context_tokens")
                if isinstance(context, int) and context > 0:
                    self._context_length = context
                try:
                    models_response = await self._client.get("/v1/models", timeout=2)
                    models_response.raise_for_status()
                    rows = models_response.json().get("data", [])
                except (httpx.HTTPError, ValueError, AttributeError):
                    rows = []
                if isinstance(rows, list):
                    row = next(
                        (
                            item
                            for item in rows
                            if isinstance(item, dict)
                            and item.get("id") == self._repo_id
                        ),
                        None,
                    )
                    if row is None:
                        row = next(
                            (item for item in rows if isinstance(item, dict)), None
                        )
                    if row is not None:
                        self._repo_id = str(row.get("id") or self._repo_id)
                        self._served_id = self._repo_id
                        context = (
                            row.get("max_model_len")
                            or row.get("context_window")
                            or row.get("context_length")
                        )
                        if isinstance(context, int) and context > 0:
                            self._context_length = context
                        efforts = row.get("reasoning_efforts")
                        if isinstance(efforts, list):
                            self._efforts = [str(effort) for effort in efforts]
                logger.info("OXIL: serving %s at %s", self._repo_id, self._base_url)
                return
            await asyncio.sleep(OXIL_READY_POLL_SECONDS)
        raise RuntimeError(
            f"OXIL did not load {self._path.name} within {OXIL_STARTUP_TIMEOUT_SECONDS}s; see {self._log_path or 'the server output'}"
        )

    async def _refresh_status(self) -> None:
        if self._client is None:
            return
        try:
            response = await self._client.get("/health", timeout=2)
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError):
            logger.debug("OXIL: failed to fetch /health", exc_info=True)
            return
        if isinstance(data, dict):
            self._status = data

    def _request_body(
        self,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        repetition_penalty: float,
        presence_penalty: float,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        if repetition_penalty != 1.0:
            raise InvalidRequestError("repetition_penalty is not supported for OXIL")
        if (kwargs.get("frequency_penalty") or 0.0) != 0.0:
            raise InvalidRequestError("frequency_penalty is not supported for OXIL")
        if kwargs.get("ignore_eos"):
            raise InvalidRequestError("ignore_eos is not supported for OXIL")
        if kwargs.get("xtc_probability"):
            raise InvalidRequestError("xtc_probability is not supported for OXIL")
        budget = kwargs.get("thinking_budget")
        if budget is not None and budget != 0:
            raise InvalidRequestError("thinking_budget is not supported for OXIL")
        body: dict[str, Any] = {
            "model": self._repo_id,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "presence_penalty": presence_penalty,
        }
        for key in ("stop", "seed", "response_format", "parallel_tool_calls"):
            if kwargs.get(key) is not None:
                body[key] = kwargs[key]
        return body

    async def _stream(
        self,
        body: dict[str, Any],
        request_id: str | None = None,
        path: str = "/v1/chat/completions",
    ):
        if self._client is None:
            raise RuntimeError("OXIL engine is not started")
        body = {
            **body,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        state = _StreamState()
        request_id = request_id or uuid.uuid4().hex
        tracker = get_prefill_tracker()
        live = _LiveRequest(time.monotonic(), body.get("max_tokens"))
        self._live[request_id] = live
        self._active += 1
        self._requests += 1
        try:
            async with self._client.stream("POST", path, json=body) as response:
                if response.status_code != 200:
                    detail = (await response.aread()).decode(errors="replace")
                    if 400 <= response.status_code < 500:
                        raise InvalidRequestError(f"OXIL: {detail[:500]}")
                    raise RuntimeError(f"OXIL returned HTTP {response.status_code}: {detail[:500]}")
                async for chunk in self._chunks(response):
                    if isinstance(chunk.get("prompt_progress"), dict):
                        live.add_progress(chunk["prompt_progress"])
                        tracker.update(
                            request_id,
                            live.processed_tokens - live.cached_tokens,
                            live.prompt_tokens - live.cached_tokens,
                            self._model_id,
                            extra={
                                "prompt_tokens": live.prompt_tokens,
                                "cached_tokens": live.cached_tokens,
                                "prefill_started_at": time.monotonic()
                                - live.prefill_ms / 1000,
                            },
                        )
                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        state.usage = usage
                        details = usage.get("prompt_tokens_details") or {}
                        live.prompt_tokens = int(usage.get("prompt_tokens", live.prompt_tokens))
                        live.cached_tokens = int(details.get("cached_tokens", live.cached_tokens))
                    for choice in chunk.get("choices") or []:
                        piece, produced = state.add_choice(choice)
                        if not produced:
                            continue
                        live.add_tokens(self._count_tokens(piece), time.monotonic())
                        tracker.remove(request_id)
                        now = time.perf_counter()
                        state.first_token_at = state.first_token_at or now
                        yield GenerationOutput(
                            text=state.text,
                            new_text=piece,
                            finished=False,
                            prompt_tokens=live.prompt_tokens,
                            cached_tokens=live.cached_tokens,
                            first_token_at=state.first_token_at,
                            generated_at=now,
                        )
            if not state.usage:
                state.usage = {
                    "prompt_tokens": live.prompt_tokens,
                    "completion_tokens": live.generated_tokens,
                    "prompt_tokens_details": {"cached_tokens": live.cached_tokens},
                }
            yield self._final_output(state)
        finally:
            self._live.pop(request_id, None)
            tracker.remove(request_id)
            self._active -= 1
            if self._client is not None and (self._status_refresh is None or self._status_refresh.done()):
                self._status_refresh = asyncio.create_task(self._refresh_status())

    @staticmethod
    async def _chunks(response: httpx.Response):
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            chunk = json.loads(data)
            if chunk.get("error"):
                raise RuntimeError(f"OXIL error: {chunk['error']}")
            yield chunk

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        tools: list[dict] | None = None,
        **kwargs,
    ):
        body = self._request_body(
            max_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            presence_penalty,
            kwargs,
        )
        _check_media(messages, allow_video=self._vision)
        body["messages"] = splash_messages(messages)
        if tools:
            body["tools"] = tools
            if kwargs.get("tool_choice") is not None:
                body["tool_choice"] = kwargs["tool_choice"]
        elif uncallable_tools := kwargs.get("uncallable_tools"):
            body["tools"] = uncallable_tools
            body["tool_choice"] = "none"
        template = dict(kwargs.get("chat_template_kwargs") or {})
        enable_thinking = template.pop("enable_thinking", kwargs.get("enable_thinking"))
        requested = template.pop("reasoning_effort", kwargs.get("reasoning_effort"))
        budget = kwargs.get("thinking_budget")
        if budget == 0 or enable_thinking is False:
            requested = "off"
        elif requested is None and enable_thinking is True:
            requested = "high"
        if requested is not None:
            requested = _OXIL_EFFORT_ALIASES.get(
                str(requested).lower(), str(requested).lower()
            )
            if requested not in _OXIL_EFFORT_ORDER:
                raise InvalidRequestError(
                    f"unsupported OXIL reasoning effort: {requested!r}"
                )
        effort = (
            pick_effort(requested, self._efforts) if requested is not None else None
        )
        if effort:
            body["reasoning_effort"] = effort
        if enable_thinking is not None:
            body["enable_thinking"] = bool(enable_thinking)
        preserve = template.get("preserve_thinking", kwargs.get("preserve_thinking"))
        if preserve is not None:
            body["preserve_thinking"] = bool(preserve)
        for key in ("thinking", "reasoning"):
            if kwargs.get(key) is not None:
                body[key] = kwargs[key]
        if template:
            body["chat_template_kwargs"] = template
        if budget == 0:
            body["enable_thinking"] = False
            if effort is None:
                body.pop("reasoning_effort", None)
        async for output in self._stream(body, kwargs.get("_request_id")):
            yield output

    async def chat(self, messages: list[dict[str, Any]], **kwargs) -> GenerationOutput:
        return await self._collect(self.stream_chat(messages, **kwargs))

    def count_chat_tokens(self, messages, tools=None, chat_template_kwargs=None, is_partial=None) -> int:
        if self._tokenizer is None:
            return sum(len(_text_of(message.get("content"))) for message in messages) // 4 + 1
        return super().count_chat_tokens(messages, tools, chat_template_kwargs, is_partial)

    def _count_tokens(self, text: str) -> int:
        if self._tokenizer is None:
            return max(1, len(text) // 4)
        return super()._count_tokens(text)

    async def stream_generate(self, prompt, **kwargs):
        raise InvalidRequestError(
            "OXIL models serve chat requests only; use /v1/chat/completions, "
            "/v1/responses or /v1/messages"
        )
        yield  # pragma: no cover

    def get_stats(self) -> dict[str, Any]:
        binary = self._target.binary
        return {
            "engine_type": "oxil",
            "oxil_version": binary.version if binary else None,
            "oxil_path": str(binary.path) if binary else None,
            "model_name": self.model_name,
            "served_model_id": self._served_id,
            "server": self._base_url,
            "log_path": str(self._log_path) if self._log_path else None,
            "running": self._process is not None and self._process.poll() is None,
            "requests": self._requests,
            "active_requests": self._active,
            "reasoning_efforts": list(self._efforts),
            "max_context_tokens": self.max_context_tokens,
            "memory_budget_bytes": self.reserved_bytes(),
            "process_memory_bytes": self.process_memory_bytes(),
        }

    def get_runtime_cache_stats(self) -> dict[str, Any] | None:
        if self._status is None:
            return None
        status = self._status
        ssd_bytes = int(status.get("ssd_total_bytes") or 0)
        max_bytes = int(self._options.ssd_max_gb * 1024**3) if self._options.ssd_max_gb > 0 else 0
        return {
            "block_size": 0,
            "indexed_blocks": int(status.get("hot_slots_active") or status.get("hot_pool_slots") or 0),
            "ssd_cache": {
                "num_files": int(status.get("ssd_cached_chunks") or 0),
                "total_size_bytes": ssd_bytes,
                "max_size_bytes": max_bytes,
                "hits": 0,
                "misses": 0,
                "evictions": 0,
                "loads": 0,
                "saves": 0,
            },
            "prefix_cache": {"block_size": 0},
            "cache_rates": {"cumulative": {}},
            "oxil_cache": {
                "kv_cache_bytes": int(status.get("kv_cache_bytes") or 0),
                "hot_pool_bytes": int(status.get("hot_pool_bytes") or 0),
                "ssd_cached_chunks": int(status.get("ssd_cached_chunks") or 0),
                "ssd_total_bytes": ssd_bytes,
                "prefill_tokens_done": int(status.get("prefill_tokens_done") or 0),
                "prefill_tokens_total": int(status.get("prefill_tokens_total") or 0),
                "active_requests": int(status.get("active_requests") or 0),
                "queued_requests": int(status.get("queued_requests") or 0),
            },
        }

    def budget_for_context(self, context: int) -> int | None:
        return None

    def benchmark_endpoint(self) -> dict[str, Any]:
        if self._process is None or self._process.poll() is not None:
            raise RuntimeError("OXIL engine is not started")
        extra: dict[str, Any] = {}
        if "off" in self._efforts:
            extra["reasoning_effort"] = "off"
        return {
            "base_url": f"{self._base_url}/v1",
            "api_key": "",
            "model": self._served_id,
            "extra_body": extra,
        }

    def reserved_bytes(self) -> int:
        return int(self._memory_budget)

    def _reported_memory(self, key: str) -> int:
        status = self._status or {}
        if key == "current_bytes":
            return int(status.get("phys_footprint_bytes") or status.get("gpu_active_bytes") or 0)
        if key == "gpu_bytes":
            return int(status.get("gpu_active_bytes") or 0)
        return int(status.get(key) or 0)

    def _weights_bytes(self) -> int:
        if self._weights_size is None:
            on_disk = _weights_bytes(self._path)
            budget = self._memory_budget
            self._weights_size = min(on_disk, budget) if budget > 0 else on_disk
        return self._weights_size

    def process_memory_bytes(self) -> int:
        pids = self._group_pids()
        if not pids:
            return 0
        footprint = sum(get_phys_footprint(pid) for pid in pids)
        floor = self._reported_memory("current_bytes") or self._weights_bytes()
        return max(footprint, floor)

    async def restart(self, max_memory_bytes: int) -> None:
        await self.stop()
        if max_memory_bytes > 0:
            gib = max(1, (max_memory_bytes + 1024**3 - 1) // 1024**3)
            self._options = replace(self._options, memory_ceiling_gib=gib)
            self._memory_budget = max_memory_bytes
        await self.start()
