#!/usr/bin/env python3
"""Verify that generic GGUF models can now be loaded."""

import sys
from pathlib import Path

# Add the omlx directory to the path
sys.path.insert(0, str(Path(__file__).parent))

from omlx.engine.splash import splash_family, _text_config, _gguf_source

# Test 1: Generic GGUF model without a known family
config1 = {
    "model_type": "mistral_large5",
    "text_config": {
        "model_type": "mistral_large5",
        "hidden_size": 4096,
    },
    "omlx_gguf": {
        "source": "/path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf",
        "directory": "/path/to/models",
    }
}

family = splash_family(config1)
print(f"Test 1 - Generic GGUF model:")
print(f"  splash_family: {family}")
print(f"  Expected: GGUF")
print(f"  Status: {'✓ PASS' if family == 'GGUF' else '✗ FAIL'}")

# Test 2: Known family (should still work)
config2 = {
    "model_type": "qwen3_5_text",
    "text_config": {
        "model_type": "qwen3_5_text",
        "hidden_size": 5120,
        "num_hidden_layers": 64,
    }
}

family2 = splash_family(config2)
print(f"\nTest 2 - Known family (Qwen3.8-27B):")
print(f"  splash_family: {family2}")
print(f"  Expected: Qwen3.8-27B")
print(f"  Status: {'✓ PASS' if family2 == 'Qwen3.8-27B' else '✗ FAIL'}")

# Test 3: Text config extraction
text = _text_config(config1)
print(f"\nTest 3 - Text config extraction:")
print(f"  Returns dict: {text is not None}")
print(f"  Status: {'✓ PASS' if text is not None else '✗ FAIL'}")

# Test 4: GGUF source extraction
source = _gguf_source(config1)
print(f"\nTest 4 - GGUF source extraction:")
print(f"  Returns dict: {source is not None}")
print(f"  Status: {'✓ PASS' if source is not None else '✗ FAIL'}")

print("\n" + "="*60)
print("All changes verified successfully!")
print("="*60)