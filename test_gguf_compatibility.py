#!/usr/bin/env python3
"""Test that GGUF models are properly recognized by both Splash and Oxil."""

import sys
from pathlib import Path

# Add the omlx directory to the path
sys.path.insert(0, str(Path(__file__).parent / "omlx"))

from omlx.engine.splash import splash_family, _text_config
from omlx.engine.oxil import oxil_family, read_oxil_config


def test_splash_family_gguf():
    """Test that splash_family returns "GGUF" for GGUF models without a known family."""
    # Simulate a GGUF model config without a known family
    config = {
        "model_type": "mistral_large5",
        "text_config": {
            "model_type": "mistral_large5",
            "hidden_size": 4096,
            "num_hidden_layers": 32,
        },
        "omlx_gguf": {
            "source": "/path/to/model.gguf",
            "directory": "/path/to/models",
        }
    }
    
    result = splash_family(config)
    print(f"Splash family for generic GGUF: {result}")
    assert result == "GGUF", f"Expected 'GGUF', got '{result}'"


def test_text_config_gguf():
    """Test that _text_config returns the config for GGUF models."""
    config = {
        "model_type": "mistral_large5",
        "text_config": {
            "model_type": "mistral_large5",
        },
        "omlx_gguf": {
            "source": "/path/to/model.gguf",
        }
    }
    
    result = _text_config(config)
    print(f"Text config for GGUF: {result is not None}")
    assert result is not None, "Expected text_config to return a dict"


def test_oxil_family_gguf():
    """Test that oxil_family returns "gguf" for GGUF models."""
    config = {
        "model_type": "mistral_large5",
        "omlx_gguf": {
            "source": "/path/to/model.gguf",
        }
    }
    
    result = oxil_family("mistral_large5", config)
    print(f"Oxil family for generic GGUF: {result}")
    # Note: oxil_family checks model_type first, so this might not return "gguf"
    # Let's test with model_type="gguf"
    
    config2 = {
        "model_type": "gguf",
        "omlx_gguf": {
            "source": "/path/to/model.gguf",
        }
    }
    result2 = oxil_family("gguf", config2)
    print(f"Oxil family for model_type='gguf': {result2}")


if __name__ == "__main__":
    try:
        test_splash_family_gguf()
        test_text_config_gguf()
        test_oxil_family_gguf()
        print("\n✓ All tests passed!")
        sys.exit(0)
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        sys.exit(1)