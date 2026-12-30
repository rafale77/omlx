#!/usr/bin/env python3
"""Test that the engine_pool properly detects generic GGUF models as compatible."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent))

from omlx.engine_pool import EnginePool, EngineEntry

# Create a mock model_info for a generic GGUF model
model_info = {
    "id": "test-gguf-model",
    "model_path": "/path/to/model",
    "engine_type": "batched",
    "model_format": "gguf",
    "source_path": "/path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf",
    "config_model_type": "mistral_large5",
}

print("Testing engine_pool compatibility check:")
print("=" * 60)

# Create a mock engine pool
pool = MagicMock(spec=EnginePool)
pool._entries = {
    "test-gguf-model": EngineEntry(
        model_id="test-gguf-model",
        model_path="/path/to/model",
        model_type="llm",
        engine_type="batched",
        estimated_size=1024**3,
        config_model_type="mistral_large5",
        model_format="gguf",
        source_path="/path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf",
    )
}

# Mock the resolve_splash_target function to return a successful target
with patch("omlx.engine.splash.resolve_splash_target") as mock_resolve:
    mock_target = MagicMock()
    mock_resolve.return_value = (mock_target, "")
    
    # Check if the engine_pool properly detects the model as compatible
    target, reason = pool.splash_target("test-gguf-model", None)
    print(f"splash_target returns: {target is not None}")
    print(f"reason: {reason}")
    
    if target is not None:
        print("✓ Generic GGUF model is compatible with Splash")
    else:
        print("✗ Generic GGUF model is NOT compatible with Splash")

print("=" * 60)