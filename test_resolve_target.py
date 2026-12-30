#!/usr/bin/env python3
"""Verify that generic GGUF models are now recognized as compatible."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from omlx.engine.splash import resolve_splash_target

# Simulate a generic GGUF model (like NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S)
model_path = Path("/tmp/test-model")
source_path = "/tmp/test-model/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf"

# Create a mock config
config = {
    "model_type": "mistral_large5",
    "text_config": {
        "model_type": "mistral_large5",
        "hidden_size": 4096,
        "num_hidden_layers": 32,
    },
    "omlx_gguf": {
        "source": source_path,
        "directory": "/tmp/test-model",
        "parts": ["NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf"],
    }
}

# Mock the file system
import tempfile
import shutil
from unittest.mock import patch, MagicMock

with tempfile.TemporaryDirectory() as tmpdir:
    tmpdir = Path(tmpdir)
    model_path = tmpdir / "model"
    model_path.mkdir()
    
    # Write the config
    config_path = model_path / "config.json"
    import json
    config_path.write_text(json.dumps(config))
    
    # Write tokenizer files
    (model_path / "tokenizer.json").write_text("{}")
    (model_path / "tokenizer_config.json").write_text("{}")
    
    # Mock the splash binary
    with patch("omlx.engine.splash.find_splash_binary") as mock_find:
        mock_binary = MagicMock()
        mock_binary.version_tuple = (1, 9, 0)
        mock_find.return_value = (mock_binary, "")
        
        # Try to resolve the target
        target, reason = resolve_splash_target(
            model_path,
            None,
            [],
            source_path=source_path
        )
        
        print("Testing resolve_splash_target:")
        print(f"  target: {target is not None}")
        print(f"  reason: {reason}")
        
        if target is not None:
            print("\n✓ Generic GGUF model is compatible with Splash")
            print(f"  family: {target.family}")
            print(f"  draft_path: {target.draft_path}")
        else:
            print("\n✗ Generic GGUF model is NOT compatible with Splash")