# Copyright (c) 2026 Dante Edmiston. All rights reserved.
"""config.json handling for PodAngel.

Split verbatim from the old functions.py. ``read_config`` is restored here:
its ``def`` line was accidentally dropped in commit 8336716 ("Add GPU
detection, acceleration, and memory detection."), which left the body as
unreachable code inside ``handle_gpu_out_of_memory_error`` and broke both
main.py and the GUI transcription thread with a NameError.
"""

import json
import sys
from pathlib import Path

from podangel import PROJECT_ROOT

CONFIG_FILE = PROJECT_ROOT / "config.json"

MODEL_VRAM_REQUIREMENTS = {
    "tiny": 1,
    "base": 1,
    "small": 2,
    "medium": 5,
    "large": 10,
    "turbo": 6,
}
MODEL_OPTIONS = ["tiny", "base", "small", "medium", "large", "turbo"]

# ASR backend selection: "auto" (default) picks Parakeet when a GPU is
# present, otherwise Whisper; "whisper" and "parakeet" force one backend.
ASR_ENGINE_OPTIONS = ["auto", "whisper", "parakeet"]

DEFAULT_CONFIG = {
    "file_path": str(PROJECT_ROOT),
    "i": 0.5,
    "id": 0.5,
    "model_size": "tiny",
    "o": 0.5,
    "st": 0.5,
    "t": 0.5,
    "th": 0.5,
    "worker_count": "1",
    "device_preference": "auto",
    "asr_engine": "auto",
}
CONFIG_ORDER = ["file_path", "i", "id", "model_size", "o", "st", "t", "th",
                "worker_count", "device_preference", "asr_engine"]


# Used to read specifically config
def read_config(file_path):
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


# Used to read any other JSON
def read_json(file_path):
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


# Used to write specifically to config
def write_config(file_path, content):
    try:
        with open(file_path, 'w') as outfile:
            json.dump(content, outfile, indent=4, sort_keys=True)
    except FileNotFoundError:
        print("Config not found")


def load_app_config(config_path: Path | str | None = None) -> dict:
    config_file = Path(config_path) if config_path else CONFIG_FILE
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            config_data = json.load(f)
            if not isinstance(config_data, dict):
                return DEFAULT_CONFIG.copy()
            return {**DEFAULT_CONFIG, **config_data}
    except FileNotFoundError:
        # Config doesn't exist, create it with defaults
        save_app_config(DEFAULT_CONFIG.copy(), config_path)
        return DEFAULT_CONFIG.copy()
    except json.JSONDecodeError:
        return DEFAULT_CONFIG.copy()
    except Exception as e:
        print(f"Error loading app config: {e}", file=sys.stderr)
        return DEFAULT_CONFIG.copy()


def save_app_config(config: dict, config_path: Path | str | None = None) -> None:
    config_file = Path(config_path) if config_path else CONFIG_FILE
    ordered = {key: config.get(key, DEFAULT_CONFIG[key]) for key in CONFIG_ORDER}
    ordered["worker_count"] = str(ordered.get("worker_count", "1"))
    try:
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(ordered, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving app config: {e}", file=sys.stderr)
