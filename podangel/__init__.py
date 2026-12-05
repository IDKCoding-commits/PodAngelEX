# Copyright (c) 2026 Dante Edmiston. All rights reserved.
"""PodAngel — podcast discovery, transcription and toxicity cleaning.

Headless-safe package layout (split out of the old functions.py monolith):

- :mod:`podangel.config`    config.json handling (no GUI, no heavy deps)
- :mod:`podangel.hardware`  GPU/device detection (torch optional)
- :mod:`podangel.state`     shared mutable app state + Input-queue cleanup
- :mod:`podangel.search`    iTunes / RSS podcast search (network, no GUI)
- :mod:`podangel.library`   library.json persistence
- :mod:`podangel.audio`     ffprobe/ffmpeg duration + mute/cut helpers
- :mod:`podangel.cleaning`  Detoxify-based toxicity filtering (untouched logic)
- :mod:`podangel.asr`       engine-agnostic ASR core (Parakeet/Nemotron) +
                            Whisper backend, swappable; stdlib-only import
- :mod:`podangel.pipeline`  worker pool + run_program / run_program_gui
- :mod:`podangel.cli`       interactive config menu

All GUI (customtkinter) code lives in the top-level ``gui.py``; nothing in
this package imports GUI libraries, and every module imports cleanly with no
DISPLAY set.
"""

from pathlib import Path

__version__ = "0.3.0"

# PodAngel project root (the directory containing main.py, gui.py, config.json).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
