"""The exact d8 architecture, vendored so construction needs no HF access."""
import json
from pathlib import Path
from transformers import LlamaConfig

CONFIG_PATH = Path(__file__).with_name("assets") / "d8_config.json"
all_configs = {"d8": LlamaConfig.from_dict(json.loads(CONFIG_PATH.read_text()))}
