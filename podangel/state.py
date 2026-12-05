# Copyright (c) 2026 Dante Edmiston. All rights reserved.
"""Shared mutable application state and Input-queue cleanup.

The old functions.py kept these as module globals that both the CLI and the
GUI mutated through ``global`` statements. They live here so any module can
reach the *same* objects: mutate lists in place (``append``/``remove``/
``clear``) or assign through this module (``state.transcription_in_progress =
True``); never ``from podangel.state import X`` for the mutable flags.
"""

import atexit
import shutil
import sys
from pathlib import Path

from podangel import PROJECT_ROOT

PODLIST = []
SELECTED_EPISODE_URLS = []  # Now stores dicts with 'url' and 'title'
LIBRARY_CHANGE_LISTENERS = []

transcription_in_progress = False
transcription_thread = None


def cleanup_queue():
    """Clear in-memory episode selections and remove all files in the Input folder."""
    global SELECTED_EPISODE_URLS, transcription_in_progress, transcription_thread

    # Clear in-memory selection list
    try:
        SELECTED_EPISODE_URLS.clear()
    except Exception:
        try:
            SELECTED_EPISODE_URLS = []
        except Exception:
            pass

    transcription_in_progress = False

    # Remove any files left in the Input directory
    try:
        input_dir = PROJECT_ROOT / "Input"
        if input_dir.exists() and input_dir.is_dir():
            for entry in input_dir.iterdir():
                try:
                    if entry.is_file() or entry.is_symlink():
                        entry.unlink()
                    elif entry.is_dir():
                        shutil.rmtree(entry)
                except Exception as e:
                    print(f"Warning: could not remove {entry}: {e}", file=sys.stderr)
    except Exception as e:
        print(f"Warning: cleanup_queue failed to clear Input folder: {e}", file=sys.stderr)


def install_exit_handler():
    """Ensure the Input queue is cleared on normal program exit.

    The old functions.py ran ``atexit.register(cleanup_queue)`` as an import
    side effect; entry points now call this explicitly instead.
    """
    atexit.register(cleanup_queue)
