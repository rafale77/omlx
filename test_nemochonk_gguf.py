#!/usr/bin/env python3
"""Test that the NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S model can be loaded."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add the omlx directory to the path
sys.path.insert(0, str(Path(__file__).parent))

from omlx.engine.splash import (
    splash_family,
    _text_config,
    _gguf_source,
    _check_model,
    resolve_splash_target,
)


def test_nemochonk_gguf_model():
    """Test that a generic GGUF model can be recognized and loaded."""
    # Simulate a GGUF model config for NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S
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
    
    # Test that splash_family returns "GGUF" for this model
    family = splash_family(config)
    print(f"Splash family: {family}")
    assert family == "GGUF", f"Expected 'GGUF', got '{family}'"
    
    # Test that _text_config returns the config
    text = _text_config(config)
    print(f"Text config: {text is not None}")
    assert text is not None, "Expected text_config to return a dict"
    
    # Test that _gguf_source returns the source info
    source = _gguf_source(config)
    print(f"GGUF source: {source is not None}")
    assert source is not None, "Expected _gguf_source to return a dict"
    assert "NemoChonk" in source["source"], "Expected source to contain NemoChonk"


def test_check_model_gguf():
    """Test that _check_model allows generic GGUF models."""
    # Create a mock config
    config = {
        "model_type": "mistral_large5",
        "text_config": {
            "model_type": "mistral_large5",
        },
        "omlx_gguf": {
            "source": "/path/to/model.gguf",
            "parts": ["model.gguf"],
        }
    }
    
    # Mock the file system
    with patch("omlx.engine.splash._read_config", return_value=config):
        with patch("omlx.engine.splash.find_splash_binary") as mock_find:
            mock_binary = MagicMock()
            mock_binary.version_tuple = (1, 9, 0)
            mock_find.return_value = (mock_binary, "")
            
            # Mock the tokenizer files
            with patch("pathlib.Path.is_file", return_value=True):
                result = _check_model(Path("/fake/path"), None)
                print(f"_check_model result type: {type(result)}")
                # Should return a tuple, not a string (error message)
                assert not isinstance(result, str), f"Expected tuple, got string: {result}"


if __name__ == "__main__":
    try:
        test_nemochonk_gguf_model()
        test_check_model_gguf()
        print("\n✓ All tests passed!")
        sys.exit(0)
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)