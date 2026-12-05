# Copyright (c) 2026 Dante Edmiston. All rights reserved.
"""library.json persistence (saved podcasts) and change notifications.

Split from the old functions.py. No GUI imports; listeners are registered
by gui.py through :func:`register_library_change_listener`.
"""

import json
import os
import sys

from podangel import PROJECT_ROOT
from podangel import state

# Path to library.json
LIBRARY_FILE = str(PROJECT_ROOT / "library.json")

_SAFE_JSON_SENTINEL = object()


def _sanitize_for_json(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        sanitized = {}
        for key, val in value.items():
            if isinstance(key, str) and key.startswith("_"):
                continue
            nested = _sanitize_for_json(val)
            if nested is not _SAFE_JSON_SENTINEL:
                sanitized[key] = nested
        return sanitized
    if isinstance(value, (list, tuple)):
        sanitized_items = [_sanitize_for_json(item) for item in value]
        return [item for item in sanitized_items if item is not _SAFE_JSON_SENTINEL]
    return _SAFE_JSON_SENTINEL


def _sanitize_podcast_for_storage(podcast):
    if not isinstance(podcast, dict):
        return {}
    sanitized = _sanitize_for_json(podcast)
    return sanitized if isinstance(sanitized, dict) else {}


def register_library_change_listener(listener):
    if callable(listener):
        state.LIBRARY_CHANGE_LISTENERS.append(listener)


def notify_library_change_listeners():
    for listener in state.LIBRARY_CHANGE_LISTENERS:
        try:
            listener()
        except Exception as e:
            print(f"Error notifying library listener: {e}", file=sys.stderr)


def load_library():
    """Load saved podcasts from library.json"""
    try:
        if os.path.exists(LIBRARY_FILE):
            with open(LIBRARY_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data
        else:
            return []
    except json.JSONDecodeError as e:
        backup_file = f"{LIBRARY_FILE}.corrupt"
        print(f"Error loading library: {e}. Renaming invalid file to {backup_file}", file=sys.stderr)
        try:
            os.replace(LIBRARY_FILE, backup_file)
        except OSError:
            pass
    except Exception as e:
        print(f"Error loading library: {e}", file=sys.stderr)
    return []


def save_library(library):
    """Save podcasts to library.json"""
    try:
        sanitized_library = [_sanitize_podcast_for_storage(item) for item in library if isinstance(item, dict)]
        with open(LIBRARY_FILE, 'w', encoding='utf-8') as f:
            json.dump(sanitized_library, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving library: {e}", file=sys.stderr)


def add_to_library(podcast):
    """Add a podcast to the library"""
    library = load_library()
    feed_url = podcast.get('feed_url')
    if not feed_url:
        return
    for item in library:
        if item.get('feed_url') == feed_url:
            return  # Already exists
    library.append(_sanitize_podcast_for_storage(podcast))
    save_library(library)
    notify_library_change_listeners()


def remove_from_library(feed_url):
    """Remove a podcast from the library by feed_url"""
    library = load_library()
    library = [item for item in library if item.get('feed_url') != feed_url]
    save_library(library)
    notify_library_change_listeners()
