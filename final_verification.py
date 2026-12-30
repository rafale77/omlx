#!/usr/bin/env python3
"""Final verification that generic GGUF models can now be loaded."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent))

from omlx.engine.splash import (
    splash_family,
    _text_config,
    _gguf_source,
    _check_model,
    resolve_splash_target,
    splash_draft_to_download,
)

# Simulate a generic GGUF model (like NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S)
config = {
    "model_type": "mistral_large5",
    "text_config": {
        "model_type": "mistral_large5",
        "hidden_size": 4096,
        "num_hidden_layers": 32,
    },
    "omlx_gguf": {
        "source": "/path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf",
        "directory": "/path/to/models",
        "parts": ["NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf"],
    }
}

print("Testing generic GGUF model support:")
print("=" * 60)

# Test 1: splash_family returns "GGUF"
family = splash_family(config)
print(f"✓ splash_family: {family}")
assert family == "GGUF", f"Expected 'GGUF', got '{family}'"

# Test 2: _text_config returns the config
text = _text_config(config)
print(f"✓ _text_config: {text is not None}")
assert text is not None

# Test 3: _gguf_source returns the source info
source = _gguf_source(config)
print(f"✓ _gguf_source: {source is not None}")
assert source is not None

# Test 4: _check_model allows the model
with patch("omlx.engine.splash._read_config", return_value=config):
    with patch("omlx.engine.splash.find_splash_binary") as mock_find:
        mock_binary = MagicMock()
        mock_binary.version_tuple = (1, 9, 0)
        mock_find.return_value = (mock_binary, "")
        
        with patch("pathlib.Path.is_file", return_value=True):
            result = _check_model(Path("/fake/path"), None)
            print(f"✓ _check_model: {type(result).__name__}")
            assert not isinstance(result, str), "Expected tuple, got error string"

# Test 5: resolve_splash_target works
with patch("omlx.engine.splash._read_config", return_value=config):
    with patch("omlx.engine.splash.find_splash_binary") as mock_find:
        mock_binary = MagicMock()
        mock_binary.version_tuple = (1, 9, 0)
        mock_find.return_value = (mock_binary, "")
        
        # Mock the tokenizer files
        with patch("pathlib.Path.is_file", return_value=True):
            target, reason = resolve_splash_target(
                Path("/fake/path"),
                None,
                [],
                source_path="/fake/path/model.gguf"
            )
            print(f"✓ resolve_splash_target: {target is not None}")
            assert target is not None, f"Expected target, got reason: {reason}"

# Test 6: splash_draft_to_download returns None for generic GGUF
with patch("omlx.engine.splash._read_config", return_value=config):
    with patch("omlx.engine.splash.find_splash_binary") as mock_find:
        mock_binary = MagicMock()
        mock_binary.version_tuple = (1, 9, 0)
        mock_find.return_value = (mock_binary, "")
        
        with patch("pathlib.Path.is_file", return_value=True):
            draft = splash_draft_to_download(
                Path("/fake/path"),
                None,
                [],
                source_path="/fake/path/model.gguf"
            )
            print(f"✓ splash_draft_to_download: {draft}")
            assert draft is None, "Expected None for generic GGUF"

print("=" * 60)
print("All tests passed! Generic GGUF models can now be loaded.")