#!/usr/bin/env python3
"""Debug the splash_family function."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from omlx.engine.splash import splash_family, SPLASH_FAMILIES, _text_config

# Test with a known family
config = {
    "model_type": "qwen3_5_text",
    "text_config": {
        "model_type": "qwen3_5_text",
        "hidden_size": 5120,
        "num_hidden_layers": 64,
        "vocab_size": 248320,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "max_position_embeddings": 262144,
    }
}

print("Known family config:")
print(f"  model_type: {config['model_type']}")
print(f"  text_config.model_type: {config['text_config']['model_type']}")

text = _text_config(config)
print(f"\n_text_config result: {text}")

family = splash_family(config)
print(f"\nsplash_family result: {family}")
print(f"Expected: Qwen3.8-27B")

# Check what's in SPLASH_FAMILIES
print(f"\nSPLASH_FAMILIES keys: {list(SPLASH_FAMILIES.keys())}")
print(f"\nQwen3.8-27B signature: {SPLASH_FAMILIES.get('Qwen3.8-27B')}")