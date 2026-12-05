# Copyright (c) 2026 Dante Edmiston. All rights reserved.
"""PodAngel GUI (customtkinter).

All GUI code now lives here (moved out of the old functions.py monolith);
everything non-GUI is imported explicitly from the headless-safe podangel
package. Nothing in podangel imports this module.

Changes vs. the old star-import version:
- explicit imports instead of `from functions import *`
- shared mutable state (episode selection, transcription flags, PODLIST)
  lives in podangel.state and is mutated through the module attribute
- episode downloads go to <PodAngel>/Input regardless of the current working
  directory (was Path("./Input"))
- dead widget class TabEntry removed (never instantiated; in git history)
"""

import sys
import threading
import urllib.request
from io import BytesIO
from pathlib import Path

import customtkinter as ctk
import requests
from PIL import Image

from podangel import PROJECT_ROOT
from podangel import state as app_state
from podangel.config import (
    CONFIG_FILE,
    DEFAULT_CONFIG,
    MODEL_OPTIONS,
    MODEL_VRAM_REQUIREMENTS,
    load_app_config,
    read_config,
    save_app_config,
)
from podangel.hardware import detect_gpu_and_device
from podangel.library import (
    add_to_library,
    load_library,
    register_library_change_listener,
    remove_from_library,
)
from podangel.pipeline import (
    cleanup_workers,
    ensure_multiprocessing_safe,
    install_signal_handlers,
    run_program_gui,
)
from podangel.search import (
    MAX_EPISODES,
    get_podcast_episodes,
    get_podcast_metadata,
    parse_podcast_feed,
)
from podangel.state import cleanup_queue, install_exit_handler


class SettingsEntry(ctk.CTkFrame):
    def __init__(self, master, config_path: Path | str | None = None):
        super().__init__(master, fg_color="transparent")
        self.config_path = Path(config_path) if config_path else CONFIG_FILE

        # Check if config exists before loading (to detect if we need to create it)
        config_exists = self.config_path.exists()

        self._config_data = load_app_config(self.config_path)
        self.field_widgets: dict[str, ctk.CTkEntry | ctk.CTkOptionMenu] = {}
        self.error_label: ctk.CTkLabel
        self.vram_label: ctk.CTkLabel

        # Show notification if config was just created
        self._show_notification_on_load = not config_exists

        self.build_ui()

        # Schedule notification after UI is fully rendered and root window exists
        if self._show_notification_on_load:
            # Use a longer delay to ensure widget is fully set up
            self.after(1500, self._show_config_created_notification)

    def build_ui(self):
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)

        header_frame = ctk.CTkFrame(self, fg_color="#1f1f1f", border_width=1, border_color="#444444", corner_radius=16)
        header_frame.grid(row=0, column=0, columnspan=2, sticky="ew", padx=20, pady=(16, 10))
        header_frame.grid_columnconfigure(0, weight=1)

        title = ctk.CTkLabel(header_frame, text="Settings", font=ctk.CTkFont(size=24, weight="bold"))
        title.grid(row=0, column=0, padx=20, pady=20, sticky="w")

        description = ctk.CTkLabel(
            header_frame,
            text="Edit the exact JSON settings and review estimated VRAM usage.",
            font=ctk.CTkFont(size=12),
            text_color="#bbbbbb",
            wraplength=700,
            justify="left"
        )
        description.grid(row=1, column=0, padx=20, pady=(0, 20), sticky="w")

        content_frame = ctk.CTkFrame(self, fg_color="#1f1f1f", border_width=1, border_color="#444444", corner_radius=16)
        content_frame.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=20, pady=(0, 20))
        content_frame.grid_columnconfigure(0, weight=1)
        content_frame.grid_columnconfigure(1, weight=1)

        self._add_row(0, "File path", "file_path", parent=content_frame)
        self._add_row(1, "Worker count", "worker_count", parent=content_frame)

        model_label = ctk.CTkLabel(content_frame, text="Model size:", anchor="w")
        model_label.grid(row=2, column=0, padx=20, pady=(10, 5), sticky="w")
        model_select = ctk.CTkOptionMenu(
            content_frame,
            values=MODEL_OPTIONS,
            command=lambda _: self.update_vram_label()
        )
        model_select.set(self._config_data.get("model_size", "tiny"))
        model_select.grid(row=2, column=1, padx=20, pady=(10, 5), sticky="ew")
        self.field_widgets["model_size"] = model_select

        device_label = ctk.CTkLabel(content_frame, text="Use GPU if available:", anchor="w")
        device_label.grid(row=3, column=0, padx=20, pady=(10, 5), sticky="w")

        device_pref_var = ctk.IntVar(value=1 if self._config_data.get("device_preference", "auto") != "cpu" else 0)
        device_switch = ctk.CTkSwitch(
            content_frame,
            text="",
            command=self.update_gpu_label,
            variable=device_pref_var,
            onvalue=1,
            offvalue=0,
            width=50
        )
        device_switch.grid(row=3, column=1, padx=20, pady=(10, 5), sticky="w")
        self.field_widgets["device_preference"] = device_pref_var

        self.vram_label = ctk.CTkLabel(content_frame, text="Estimated VRAM usage: -- GB", anchor="w")
        self.vram_label.grid(row=4, column=0, columnspan=2, padx=20, pady=(5, 10), sticky="w")
        self.update_vram_label()

        # Add GPU detection info
        self.gpu_label = ctk.CTkLabel(content_frame, text="Detected hardware: --", anchor="w")
        self.gpu_label.grid(row=5, column=0, columnspan=2, padx=20, pady=(5, 10), sticky="w")
        self.update_gpu_label()

        threshold_frame = ctk.CTkFrame(content_frame, fg_color="#1f1f1f")
        threshold_frame.grid(row=6, column=0, columnspan=2, padx=20, pady=(10, 10), sticky="ew")
        threshold_frame.grid_columnconfigure((0, 1, 2), weight=1)

        threshold_keys = ["t", "st", "o", "th", "i", "id"]
        threshold_titles = {
            "t": "toxicity",
            "st": "severe",
            "o": "obscene",
            "th": "threats",
            "i": "insults",
            "id": "identity",
        }
        for index, key in enumerate(threshold_keys):
            row = index // 3
            col = index % 3
            label = ctk.CTkLabel(threshold_frame, text=f"{threshold_titles[key]}:", anchor="w")
            label.grid(row=row * 2, column=col, padx=10, pady=(10, 0), sticky="w")
            entry = ctk.CTkEntry(
                threshold_frame,
                placeholder_text="0.0 - 1.0",
                width=100,
                border_width=1,
                corner_radius=10
            )
            entry.insert(0, str(self._config_data.get(key, 0.5)))
            entry.grid(row=row * 2 + 1, column=col, padx=10, pady=(5, 10), sticky="ew")
            self.field_widgets[key] = entry

        self.error_label = ctk.CTkLabel(self, text="", text_color="#ff5555", anchor="w")
        self.error_label.grid(row=8, column=0, columnspan=2, padx=20, pady=(0, 10), sticky="w")

        button_frame = ctk.CTkFrame(self, fg_color="transparent")
        button_frame.grid(row=9, column=0, columnspan=2, padx=20, pady=(5, 20), sticky="ew")
        button_frame.grid_columnconfigure(0, weight=1)
        button_frame.grid_columnconfigure(1, weight=1)

        save_button = ctk.CTkButton(button_frame, text="Save settings", command=self.save_config)
        save_button.grid(row=0, column=0, padx=(0, 5), sticky="ew")
        reload_button = ctk.CTkButton(button_frame, text="Reload settings", command=self.reload_config)
        reload_button.grid(row=0, column=1, padx=(5, 0), sticky="ew")

    def _add_row(self, row, title, key, parent=None):
        parent_widget = parent if parent is not None else self
        label = ctk.CTkLabel(parent_widget, text=title + ":", anchor="w")
        label.grid(row=row, column=0, padx=20, pady=(10, 5), sticky="w")
        entry = ctk.CTkEntry(parent_widget, border_width=1, corner_radius=10)
        entry.insert(0, str(self._config_data.get(key, "")))
        entry.grid(row=row, column=1, padx=20, pady=(10, 5), sticky="ew")
        self.field_widgets[key] = entry

    def update_vram_label(self):
        model_size = self.field_widgets["model_size"].get()
        worker_count = self.field_widgets["worker_count"].get().strip()
        try:
            workers = max(0, int(worker_count))
        except ValueError:
            workers = 0
        vram_per_model = MODEL_VRAM_REQUIREMENTS.get(model_size, 1)
        total = workers * vram_per_model
        self.vram_label.configure(text=f"Estimated VRAM usage: {total} GB ({workers} worker(s) × {vram_per_model}GB)")

    def update_gpu_label(self, *args):
        pref_value = self.field_widgets["device_preference"].get()
        device_preference = "auto" if pref_value == 1 else "cpu"
        gpu_type, device, device_desc = detect_gpu_and_device(device_preference)
        self.gpu_label.configure(text=f"Detected hardware: {device_desc}")

    def _gather_values(self) -> dict:
        pref_value = self.field_widgets["device_preference"].get()
        config = {
            "file_path": self.field_widgets["file_path"].get().strip() or DEFAULT_CONFIG["file_path"],
            "worker_count": self.field_widgets["worker_count"].get().strip() or DEFAULT_CONFIG["worker_count"],
            "model_size": self.field_widgets["model_size"].get() or DEFAULT_CONFIG["model_size"],
            "device_preference": "auto" if pref_value == 1 else "cpu",
            "asr_engine": self._config_data.get("asr_engine", DEFAULT_CONFIG["asr_engine"]),
        }
        for key in ["t", "st", "o", "th", "i", "id"]:
            raw = self.field_widgets[key].get().strip()
            config[key] = float(raw) if raw != "" else DEFAULT_CONFIG[key]
        return config

    def save_config(self):
        try:
            config = self._gather_values()
            if config["model_size"] not in MODEL_VRAM_REQUIREMENTS:
                raise ValueError("Invalid model size")
            if int(config["worker_count"]) < 1:
                raise ValueError("Worker count must be 1 or greater")
            for key in ["t", "st", "o", "th", "i", "id"]:
                value = float(config[key])
                if not 0 <= value <= 1:
                    raise ValueError(f"{key} must be between 0 and 1")
            save_app_config(config, self.config_path)
            self._config_data = config
            if self.error_label is not None:
                self.error_label.configure(text="Settings saved.", text_color="#7CFC00")
            self.update_vram_label()
        except Exception as e:
            self.error_label.configure(text=str(e), text_color="#ff5555")

    def reload_config(self):
        self._config_data = load_app_config(self.config_path)
        for key, widget in self.field_widgets.items():
            value = self._config_data.get(key, DEFAULT_CONFIG[key])
            if hasattr(widget, "set"):
                if key == "device_preference":
                    widget.set(1 if value != "cpu" else 0)
                else:
                    widget.set(value)
            else:
                widget.delete(0, "end")
                widget.insert(0, str(value))
        self.error_label.configure(text="Settings reloaded.", text_color="#8f8")
        self.update_vram_label()
        self.update_gpu_label()

    def _show_config_created_notification(self):
        """Show a popup notification when config is first created."""
        try:
            popup = ctk.CTkToplevel(self)
            popup.title("Auto-Configuration")
            popup.geometry("500x280")
            popup.resizable(False, False)
            popup.configure(fg_color="#111111")

            # Make it stay on top and focus on it
            popup.attributes("-topmost", True)
            popup.focus()

            # Wait for widget to update before positioning
            popup.update_idletasks()

            # Center the popup on the screen
            x = (popup.winfo_screenwidth() // 2) - (popup.winfo_width() // 2)
            y = (popup.winfo_screenheight() // 2) - (popup.winfo_height() // 2)
            popup.geometry(f"+{max(0, x)}+{max(0, y)}")

            # Title
            title_label = ctk.CTkLabel(
                popup,
                text="Default Configuration Created",
                font=ctk.CTkFont(size=18, weight="bold"),
                text_color="#ffffff"
            )
            title_label.pack(pady=(20, 10), padx=20)

            # Message
            message_label = ctk.CTkLabel(
                popup,
                text="It is highly advised to tailor your settings according to what you are cleaning, or you may experience over-cutting.",
                font=ctk.CTkFont(size=13),
                text_color="#bbbbbb",
                wraplength=420,
                justify="left"
            )
            message_label.pack(pady=(0, 20), padx=20)

            # Secondary message
            secondary_label = ctk.CTkLabel(
                popup,
                text="Please review the Settings tab to adjust model size, worker count, and toxicity thresholds to match your needs.",
                font=ctk.CTkFont(size=11),
                text_color="#888888",
                wraplength=420,
                justify="left"
            )
            secondary_label.pack(pady=(0, 20), padx=20)

            # OK button
            ok_button = ctk.CTkButton(
                popup,
                text="Got it",
                width=120,
                height=40,
                fg_color="#2563eb",
                hover_color="#1d4ed8",
                text_color="white",
                corner_radius=10,
                command=popup.destroy
            )
            ok_button.pack(pady=(0, 20))
        except Exception as e:
            print(f"Error showing notification: {e}", file=sys.stderr)


class TabButton(ctk.CTkButton):
    def __init__(self, master, tab_view, tab_name):
        super().__init__(master, text=tab_name, width=150, height=40,
            fg_color="#2563eb", hover_color="#1d4ed8", text_color="white",
            corner_radius=12,
            command=lambda: tab_view.set(tab_name))
        self.tab_view = tab_view
        self.tab_name = tab_name
        self.normal_fg_color = "#2563eb"
        self.normal_hover_color = "#1d4ed8"
        self.active_fg_color = "#1f2937"
        self.active_hover_color = "#111827"

    def set_active(self, is_active):
        if is_active:
            self.configure(
                fg_color=self.active_fg_color,
                hover_color=self.active_hover_color,
                state="disabled"
            )
        else:
            self.configure(
                fg_color=self.normal_fg_color,
                hover_color=self.normal_hover_color,
                state="normal"
            )


class QuitButton(ctk.CTkButton):
    def __init__(self, master, app):
        self._app_ref = app
        super().__init__(master, text="Quit", width=150, height=40,
            fg_color="#cc0000", hover_color="#990000", text_color="white",
            command=self._on_quit)

    def _on_quit(self):
        try:
            cleanup_queue()
        except Exception:
            pass
        try:
            cleanup_workers()
        except Exception:
            pass
        try:
            self._app_ref.destroy()
        except Exception:
            try:
                sys.exit(0)
            except Exception:
                import os
                os._exit(0)


class TabView(ctk.CTkTabview):
    def __init__(self, master, **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)

        self.add("Search")
        self.add("Library")
        self.add("Settings")

        self._segmented_button.grid_remove()

        self.button_widgets = {}
        self._library_entry: "LibraryEntry | None" = None

        self.set("Search")

    def register_button(self, tab_name, button_widget):
        self.button_widgets[tab_name] = button_widget

    def set(self, tab_name): # type: ignore
        super().set(tab_name)
        self._update_buttons(tab_name)

        # Refresh library when switching to library tab
        if tab_name == "Library" and self._library_entry is not None:
            self._library_entry.load_library()

    def _update_buttons(self, current_tab):
        for tab_name, button in self.button_widgets.items():
            if isinstance(button, TabButton):
                if tab_name == current_tab:
                    button.set_active(True)
                else:
                    button.set_active(False)


class PodcastAlbum(ctk.CTkFrame):
    def __init__(self, master, podcast_info, on_close=None):
        try:
            super().__init__(master, fg_color="#111111")

            # Top bar with back button
            top_bar = ctk.CTkFrame(self, fg_color="#1e1e1e", border_width=1, border_color="#333333", corner_radius=0)
            top_bar.pack(fill="x", padx=0, pady=0)
            top_bar.columnconfigure(0, weight=1)

            back_button = ctk.CTkButton(
                top_bar,
                text="← Back",
                width=100,
                height=40,
                fg_color="#2563eb",
                hover_color="#1d4ed8",
                text_color="white",
                corner_radius=8,
                command=on_close if on_close else self.destroy
            )
            back_button.pack(side="left", padx=12, pady=10)

            # Main content frame
            content_frame = ctk.CTkFrame(self, fg_color="#111111")
            content_frame.pack(fill="both", expand=True, padx=16, pady=16)
            content_frame.columnconfigure(0, weight=0)
            content_frame.columnconfigure(1, weight=1)

            # Header section with image, title, author, description
            header_frame = ctk.CTkFrame(content_frame, fg_color="#1f1f1f", border_width=1, border_color="#444444", corner_radius=16)
            header_frame.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 16))
            header_frame.columnconfigure(0, weight=0)
            header_frame.columnconfigure(1, weight=1)

            try:
                image = Image.open(BytesIO(requests.get(podcast_info['image_url']).content))
                resized = image.resize((150, 150))
                image = ctk.CTkImage(resized, size=(150, 150))
                image_label = ctk.CTkLabel(header_frame, image=image, text="")
            except Exception as e:
                print(f"Error loading image: {e}", file=sys.stderr)
                image_label = ctk.CTkLabel(
                    header_frame,
                    text="No Image",
                    font=ctk.CTkFont(size=14),
                    fg_color="#2a2a2a",
                    width=150,
                    height=150,
                    corner_radius=12
                )
            image_label.grid(row=0, column=0, padx=16, pady=16, sticky="nw")

            # Text content
            text_frame = ctk.CTkFrame(header_frame, fg_color="transparent")
            text_frame.grid(row=0, column=1, sticky="nsew", padx=16, pady=16)
            text_frame.columnconfigure(0, weight=1)

            podcast_metadata = get_podcast_metadata(podcast_info['feed_url'])

            title_label = ctk.CTkLabel(
                text_frame,
                text=podcast_metadata['title'],
                font=ctk.CTkFont(size=24, weight="bold"),
                anchor="w",
                wraplength=600,
                justify="left"
            )
            title_label.grid(row=0, column=0, sticky="ew", pady=(0, 8))

            author_label = ctk.CTkLabel(
                text_frame,
                text=f"By {podcast_metadata['author']}",
                font=ctk.CTkFont(size=13, slant="italic"),
                text_color="#bbbbbb",
                anchor="w"
            )
            author_label.grid(row=1, column=0, sticky="ew", pady=(0, 12))

            description_label = ctk.CTkLabel(
                text_frame,
                text=podcast_metadata['description'],
                font=ctk.CTkFont(size=12),
                text_color="#aaaaaa",
                anchor="nw",
                justify="left",
                wraplength=600
            )
            description_label.grid(row=2, column=0, sticky="nsew", pady=(0, 0))

            # Episodes section header
            episodes_header = ctk.CTkFrame(content_frame, fg_color="transparent")
            episodes_header.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 10))
            episodes_header.columnconfigure(0, weight=1)

            episodes_title = ctk.CTkLabel(
                episodes_header,
                text="Episodes",
                font=ctk.CTkFont(size=18, weight="bold")
            )
            episodes_title.grid(row=0, column=0, sticky="w")

            # Transcribe button
            self.transcribe_button = ctk.CTkButton(
                episodes_header,
                text="Transcribe Selected",
                width=160,
                height=36,
                fg_color="#007acc",
                hover_color="#0059a3",
                text_color="white",
                corner_radius=10
            )
            self.transcribe_button.grid(row=0, column=1, sticky="e", padx=(10, 0))
            self.transcribe_button.grid_remove()  # Hide initially

            # Status area
            self.status_frame = ctk.CTkFrame(content_frame, fg_color="#1f1f1f", border_width=1, border_color="#444444", corner_radius=10, height=80)
            self.status_frame.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(10, 0))
            self.status_frame.grid_remove()  # Hide initially
            self.status_frame.grid_propagate(False)

            self.status_label = ctk.CTkLabel(
                self.status_frame,
                text="",
                font=ctk.CTkFont(size=12),
                wraplength=600,
                justify="left"
            )
            self.status_label.pack(pady=(10, 5), padx=10, anchor="w")

            self.progress_bar = ctk.CTkProgressBar(
                self.status_frame,
                width=400,
                height=10
            )
            self.progress_bar.pack(pady=(0, 10), padx=10)
            self.progress_bar.set(0)

            # Episodes list
            episodes_frame = ctk.CTkFrame(content_frame, fg_color="#1f1f1f", border_width=1, border_color="#444444", corner_radius=16)
            episodes_frame.grid(row=2, column=0, columnspan=2, sticky="nsew", pady=(0, 0))
            episodes_frame.columnconfigure(0, weight=1)
            episodes_frame.rowconfigure(0, weight=1)
            content_frame.rowconfigure(2, weight=1)

            parsed_feed = get_podcast_episodes(podcast_info['feed_url']) or []
            if not parsed_feed:
                parsed_feed = parse_podcast_feed(podcast_info['feed_url']) or []
            episode_list = EpisodeList(episodes_frame, parsed_feed, feed_url=podcast_info['feed_url'], podcast_info=podcast_info, on_selection_change=self.update_transcribe_button, parent_album=self)
            episode_list.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)

            # Connect button to episode list's print function
            self.transcribe_button.configure(command=episode_list.print_selected_urls)
        except Exception as e:
            print(f"Error creating PodcastAlbum: {e}", file=sys.stderr)
            # Create a minimal error display
            error_label = ctk.CTkLabel(self, text=f"Error loading album: {str(e)[:100]}", font=ctk.CTkFont(size=16))
            error_label.pack(pady=20, padx=20)

    def update_transcribe_button(self):
        """Show/hide transcribe button based on selection count."""
        if app_state.SELECTED_EPISODE_URLS:
            self.transcribe_button.grid()
        else:
            self.transcribe_button.grid_remove()


class EpisodeList(ctk.CTkScrollableFrame):
    def __init__(self, master, initial_feed=None, feed_url: str | None = None, podcast_info: dict | None = None, on_selection_change=None, parent_album=None):
        super().__init__(master)
        if parent_album is None:
            raise ValueError("parent_album must be provided")
        self.feed_url = feed_url
        self.podcast_info = podcast_info
        self.on_selection_change = on_selection_change
        self.parent_album = parent_album
        self.episodes = list(initial_feed or [])
        self.offset = len(self.episodes)
        self.loading = False
        self.loading_label = None
        self._last_episode_count = len(self.episodes)

        self.ep_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.ep_frame.pack(fill="both", expand=True, pady=10, padx=10)
        self.ep_frame.bind("<Configure>", lambda e: (self._parent_canvas.configure(scrollregion=self._parent_canvas.bbox("all")), self._parent_canvas.update_idletasks()))
        self.checkbox_vars = []
        self.selected_episode_indices = set()

        if not self.episodes:
            ctk.CTkLabel(
                self.ep_frame,
                text="No episodes available.",
                font=ctk.CTkFont(size=16),
                wraplength=800,
                justify="left"
            ).pack(anchor="w", padx=10, pady=10)
            return

        self.display_episodes()
        self._parent_canvas.configure(scrollregion=self._parent_canvas.bbox("all"))

        # Add load more button at bottom
        if self.feed_url:
            self.load_more_button = ctk.CTkButton(
                self.ep_frame,
                text="Load More Episodes",
                width=200,
                height=40,
                fg_color="#007acc",
                hover_color="#0059a3",
                text_color="white",
                command=self.load_more_episodes
            )
            self.load_more_button.pack(pady=10)

    def display_episodes(self):
        self.checkbox_vars = []
        # Clear all children except the load more button
        for child in self.ep_frame.winfo_children():
            if hasattr(self, 'load_more_button') and child is self.load_more_button:
                continue
            else:
                child.destroy()

        for idx, episode in enumerate(self.episodes):
            try:
                title = "Untitled Episode"
                published = ""
                description = ""
                if isinstance(episode, dict):
                    title = episode.get('title', episode.get('track_name', title))
                    published = episode.get('published', episode.get('release_date', published))
                    description = episode.get('description', description)
                else:
                    title = str(episode)

                item_frame = ctk.CTkFrame(
                    self.ep_frame,
                    fg_color="#2a2a2a",
                    border_width=1,
                    border_color="#555555",
                    corner_radius=10
                )
                item_frame.pack(fill="x", pady=4)

                header_frame = ctk.CTkFrame(item_frame, fg_color="transparent")
                header_frame.pack(fill="x", padx=10, pady=(10, 0))

                title_label = ctk.CTkLabel(
                    header_frame,
                    text=title,
                    font=ctk.CTkFont(size=14, weight="bold"),
                    anchor="w",
                    justify="left"
                )
                title_label.pack(side="left", fill="x", expand=True)

                check_var = ctk.BooleanVar(value=(idx in self.selected_episode_indices))
                checkbox = ctk.CTkCheckBox(
                    header_frame,
                    variable=check_var,
                    text="",
                    command=lambda idx=idx, var=check_var: self.on_checkbox_toggle(idx, var)
                )

                checkbox.pack(side="right", padx=(10, 0))
                self.checkbox_vars.append(check_var)

                date_label = ctk.CTkLabel(
                    item_frame,
                    text=f"Published: {published}",
                    font=ctk.CTkFont(size=10, slant="italic"),
                    anchor="w",
                    justify="left"
                )
                date_label.pack(fill="x", padx=10, pady=(4, 0))

                description_text = str(description).strip()
                truncated_text = description_text
                has_more = False
                if len(description_text) > 180:
                    truncated_text = description_text[:180].rstrip() + "..."
                    has_more = True

                description_var = ctk.StringVar(value=truncated_text)
                description_label = ctk.CTkLabel(
                    item_frame,
                    textvariable=description_var,
                    wraplength=760,
                    justify="left",
                    font=ctk.CTkFont(size=12),
                    anchor="w"
                )
                description_label.pack(fill="x", padx=10, pady=(6, 8))

                if has_more:
                    toggle_state = {"expanded": False}
                    toggle_button_ref = {}

                    def toggle_description(var=description_var, full=description_text, short=truncated_text, state=toggle_state, button_ref=toggle_button_ref):
                        if state["expanded"]:
                            var.set(short)
                            button_ref["btn"].configure(text="More")
                        else:
                            var.set(full)
                            button_ref["btn"].configure(text="Less")
                        state["expanded"] = not state["expanded"]

                    toggle_button = ctk.CTkButton(
                        item_frame,
                        text="More",
                        width=80,
                        height=24,
                        fg_color="#007acc",
                        hover_color="#0059a3",
                        text_color="white",
                        command=toggle_description
                    )
                    toggle_button.pack(anchor="w", padx=10, pady=(0, 10))
                    toggle_button_ref["btn"] = toggle_button

            except Exception as e:
                print(f"Error processing episode: {e}", file=sys.stderr)
                continue

        # Repack load more button at the bottom
        if hasattr(self, 'load_more_button'):
            try:
                self.load_more_button.forget()
                if self.load_more_button.winfo_exists():
                    self.load_more_button.pack(pady=10)
            except Exception:
                pass

        # Ensure the scroll region matches the new content size
        try:
            self._parent_canvas.configure(scrollregion=self._parent_canvas.bbox("all"))
            self._parent_canvas.update_idletasks()
        except Exception:
            pass

    def load_more_episodes(self):
        if self.loading or self.feed_url is None:
            return

        self.loading = True

        # Load more episodes in a separate thread
        def load_thread():
            try:
                # Load more episodes starting from current offset
                feed_url = self.feed_url
                if feed_url is None:
                    return
                new_episodes = get_podcast_episodes(feed_url, offset=self.offset, limit=MAX_EPISODES)
                if new_episodes:
                    self.episodes.extend(new_episodes)
                    self.offset += len(new_episodes)

                # Update UI in main thread
                self.after(0, self.on_episodes_loaded)
            except Exception as e:
                print(f"Error loading more episodes: {e}", file=sys.stderr)
                self.after(0, lambda: setattr(self, 'loading', False))

        threading.Thread(target=load_thread, daemon=True).start()

    def on_episodes_loaded(self):
        self.loading = False
        # Check if we actually loaded new episodes
        if hasattr(self, '_last_episode_count') and len(self.episodes) == self._last_episode_count:
            # No new episodes were loaded, show end message
            self.display_episodes()
            # Replace load more button with end message
            if hasattr(self, 'load_more_button'):
                self.load_more_button.destroy()
            end_label = ctk.CTkLabel(
                self.ep_frame,
                text="No more episodes available",
                font=ctk.CTkFont(size=14),
                text_color="#888888"
            )
            end_label.pack(pady=10)
        else:
            self._last_episode_count = len(self.episodes)
            self.display_episodes()

    def on_checkbox_toggle(self, episode_index, check_var):
        """Handle checkbox state changes and update selected episode URLs list."""
        episode = self.episodes[episode_index] if 0 <= episode_index < len(self.episodes) else None

        episode_url = None
        episode_title = "Untitled Episode"
        if isinstance(episode, dict):
            episode_url = episode.get("audio_url") or episode.get("link") or episode.get("url")
            episode_title = episode.get('title', episode.get('track_name', episode_title))

        if check_var.get():
            self.selected_episode_indices.add(episode_index)
            if episode_url:
                episode_data = {'url': episode_url, 'title': episode_title}
                if episode_data not in app_state.SELECTED_EPISODE_URLS:
                    app_state.SELECTED_EPISODE_URLS.append(episode_data)
        else:
            self.selected_episode_indices.discard(episode_index)
            if episode_url:
                episode_data = {'url': episode_url, 'title': episode_title}
                if episode_data in app_state.SELECTED_EPISODE_URLS:
                    app_state.SELECTED_EPISODE_URLS.remove(episode_data)

        # Notify parent of selection change
        if self.on_selection_change:
            self.on_selection_change()

    def print_selected_urls(self):
        """Print the list of selected feed URLs and download them."""
        if app_state.transcription_in_progress:
            print("Transcription already in progress. Please wait.")
            return

        selected = app_state.SELECTED_EPISODE_URLS

        print("\n=== Selected Episode URLs ===")
        if selected:
            for episode_data in selected:
                print(f"  • {episode_data['title']}: {episode_data['url']}")
            print(f"Total: {len(selected)} episodes selected")
        else:
            print("  No episodes selected")
        print("==================================\n")

        # Download each selected episode
        if selected:
            # Ensure Input directory exists inside PodAngel folder
            input_dir = PROJECT_ROOT / "Input"
            if input_dir.exists() and not input_dir.is_dir():
                input_dir.unlink()  # Remove the file if it exists
            input_dir.mkdir(parents=True, exist_ok=True)

            # Make a copy to avoid modifying the list during iteration
            episodes_to_download = list(selected)

            for idx, episode_data in enumerate(episodes_to_download, 1):
                url = episode_data['url']
                title = episode_data['title']
                try:
                    # Sanitize title for filename
                    import re
                    safe_title = re.sub(r'[<>:"/\\|?*]', '', title)  # Remove invalid filename chars
                    safe_title = safe_title.strip()
                    if not safe_title:
                        safe_title = f"episode_{idx}"

                    # Limit filename length
                    if len(safe_title) > 100:
                        safe_title = safe_title[:97] + "..."

                    filename = f"{safe_title}.mp3"
                    file_path = input_dir / filename

                    print(f"Downloading ({idx}/{len(episodes_to_download)}): {filename}...")
                    urllib.request.urlretrieve(url, str(file_path))
                    print(f"  ✓ Downloaded to {file_path}")

                except Exception as e:
                    print(f"  ✗ Failed to download episode {idx}: {str(e)[:100]}")

        # Start transcription in a separate thread
        if selected:  # Only if we downloaded something
            app_state.transcription_in_progress = True
            self.parent_album.transcribe_button.configure(state="disabled", text="Transcribing...")  # type: ignore
            app_state.transcription_thread = threading.Thread(target=self._run_transcription_thread, daemon=True)
            app_state.transcription_thread.start()

    def _run_transcription_thread(self):
        """Run transcription in a separate thread with GUI updates."""
        try:
            # Show status frame first
            self.parent_album.status_frame.after(0, lambda: self.parent_album.status_frame.grid())  # type: ignore
            self.parent_album.status_label.after(0, lambda: self.parent_album.status_label.configure(text="Initializing transcription..."))  # type: ignore
            self.parent_album.progress_bar.after(0, lambda: self.parent_album.progress_bar.set(0))  # type: ignore

            script_dir = PROJECT_ROOT
            config_path = script_dir / "config.json"
            config_dict = read_config(config_path)

            if config_dict is None:
                self.parent_album.status_label.after(0, lambda: self.parent_album.status_label.configure(text="Error: Could not load configuration"))  # type: ignore
                return

            self.parent_album.status_label.after(0, lambda: self.parent_album.status_label.configure(text="Starting transcription..."))  # type: ignore

            def status_callback(message):
                self.parent_album.status_label.after(0, lambda: self.parent_album.status_label.configure(text=message))  # type: ignore

            def progress_callback(completed, total):
                progress = completed / total if total > 0 else 0
                self.parent_album.progress_bar.after(0, lambda: self.parent_album.progress_bar.set(progress))  # type: ignore

            results = run_program_gui(
                config_dict=config_dict,
                script_dir=script_dir,
                status_callback=status_callback,
                progress_callback=progress_callback
            )

            # Hide status frame after completion
            self.parent_album.status_frame.after(0, lambda: self.parent_album.status_frame.grid_remove())  # type: ignore

        except Exception as e:
            print(f"Transcription error: {e}")
            import traceback
            traceback.print_exc()
            self.parent_album.status_label.after(0, lambda: self.parent_album.status_label.configure(text=f"Error: {str(e)[:100]}"))  # type: ignore
        finally:
            app_state.transcription_in_progress = False
            self.parent_album.transcribe_button.after(0, lambda: self.parent_album.transcribe_button.configure(state="normal", text="Transcribe Selected"))  # type: ignore


class SearchEntry(ctk.CTkFrame):
    def __init__(self, master):
        super().__init__(master, fg_color="transparent")
        self.search_var = ctk.StringVar()

        self.search_bar = ctk.CTkFrame(self, fg_color="#1f1f1f", border_width=1, border_color="#444444", corner_radius=16)
        self.search_bar.pack(fill="x", padx=20, pady=(10, 12))
        self.search_bar.grid_columnconfigure(0, weight=1)
        self.search_bar.grid_columnconfigure(1, weight=0)

        self.search_entry = ctk.CTkEntry(
            self.search_bar,
            textvariable=self.search_var,
            placeholder_text="Search podcasts...",
            width=400,
            height=40,
            border_width=1,
            corner_radius=12
        )
        self.search_entry.grid(row=0, column=0, padx=(10, 8), pady=10, sticky="ew")
        self.search_entry.bind("<Return>", self.search)

        self.search_button = ctk.CTkButton(
            self.search_bar,
            text="Search",
            width=120,
            height=40,
            fg_color="#3b82f6",
            hover_color="#2563eb",
            command=self.search
        )
        self.search_button.grid(row=0, column=1, padx=(0, 10), pady=10)

        # Error message label
        self.error_label = ctk.CTkLabel(
            self,
            text="",
            text_color="#ff9999",
            font=ctk.CTkFont(size=11),
            anchor="w"
        )

        self.results_frame = ctk.CTkScrollableFrame(self, fg_color="#181818", border_width=1, corner_radius=16)
        self.results_frame.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        self.album_frame = None
        self._hidden_root_widgets = []
        self._toggle_buttons: dict[str, ctk.CTkButton] = {}
        register_library_change_listener(self._sync_library_buttons)

    def search(self, event=None):
        query = self.search_var.get().strip().lower()
        if not query:
            return

        try:
            # iTunes API requires country parameter. Using "US" as default.
            response = requests.get(
                "https://itunes.apple.com/search",
                params={
                    "term": query,
                    "media": "podcast",
                    "country": "US",
                    "limit": 10,
                },
                timeout=10
            )

            response.raise_for_status()
            returned_results = response.json()

        except Exception as e:
            error_msg = str(e)
            if "404" in error_msg or "Not Found" in error_msg:
                error_msg = "Podcast search service temporarily unavailable. Please try again later or check your network connection."
            elif "timeout" in error_msg.lower():
                error_msg = "Search request timed out. Please check your network connection."

            print(f"Search error: {error_msg}", file=sys.stderr)
            self.error_label.configure(
                text=f"Search failed: {error_msg}",
                text_color="#ff9999"
            )
            self.error_label.pack(pady=10)

            # Schedule error message to disappear after 5 seconds
            self.after(5000, lambda: self.error_label.pack_forget() if self.error_label.winfo_exists() else None)
            returned_results = {"results": []}

        app_state.PODLIST.clear()
        self.search_var.set("")
        self.display_results(returned_results)

    def display_results(self, returned_results):
        for child in self.results_frame.winfo_children():
            child.destroy()

        self._toggle_buttons.clear()
        for item in returned_results.get('results', []):
            app_state.PODLIST.append({
                "id": item.get("collectionId"),
                "name": f"{item.get('artistName', '')} - {item.get('collectionName', '')}",
                "podcast_name": item.get("collectionName", ""),
                "artist_name": item.get("artistName", ""),
                "image_url": item.get("artworkUrl100", ""),
                "feed_url": item.get("feedUrl", ""),
            })

        for podcast in app_state.PODLIST:
            frame = ctk.CTkFrame(
                self.results_frame,
                fg_color="#242526",
                border_width=1,
                border_color="#3a3a3a",
                corner_radius=14
            )
            frame.pack(fill="x", pady=10, padx=10)
            frame.configure(cursor="hand2")
            frame.bind("<Double-Button-1>", lambda e, p=podcast: self.open_album(p))

            # Check if podcast is in library
            library = load_library()
            in_library = any(item.get('feed_url') == podcast.get('feed_url') for item in library)

            # Add library toggle button (+/-)
            toggle_button = ctk.CTkButton(
                frame,
                text="-" if in_library else "+",
                width=30,
                height=30,
                fg_color="#00aa00" if not in_library else "#cc0000",
                hover_color="#008800" if not in_library else "#990000",
                text_color="white",
                command=lambda p=podcast: self.toggle_library(p)
            )
            toggle_button.pack(side="right", padx=(0, 10), pady=10)
            feed_url = podcast.get('feed_url')
            if isinstance(feed_url, str):
                self._toggle_buttons[feed_url] = toggle_button

            image_url = podcast.get('image_url')
            if image_url:
                try:
                    response = requests.get(image_url, stream=True)
                    image = ctk.CTkImage(Image.open(BytesIO(response.content)), size=(100, 100))
                except Exception:
                    image = None
            else:
                image = None

            if image:
                image_label = ctk.CTkLabel(frame, image=image, text="")
                image_label.pack(side="left", padx=10, pady=10)
                image_label.bind("<Double-Button-1>", lambda e, p=podcast: self.open_album(p))

            text_label = ctk.CTkLabel(
                frame,
                text=podcast['name'],
                anchor="w",
                font=ctk.CTkFont(size=16, weight="bold")
            )
            text_label.pack(side="left", fill="x", expand=True, padx=10, pady=10)
            text_label.bind("<Double-Button-1>", lambda e, p=podcast: self.open_album(p))

    def toggle_library(self, podcast):
        """Add or remove podcast from library"""
        feed_url = podcast.get('feed_url')
        if not isinstance(feed_url, str):
            return

        library = load_library()
        in_library = any(item.get('feed_url') == feed_url for item in library)

        if in_library:
            remove_from_library(feed_url)
        else:
            add_to_library(podcast)

        # Update button appearance
        self.update_toggle_button(feed_url)

    def update_toggle_button(self, feed_url):
        """Update the toggle button for a specific podcast"""
        button = self._toggle_buttons.get(feed_url)
        if button and button.winfo_exists():
            library = load_library()
            in_library = any(item.get('feed_url') == feed_url for item in library)
            button.configure(
                text="-" if in_library else "+",
                fg_color="#00aa00" if not in_library else "#cc0000",
                hover_color="#008800" if not in_library else "#990000"
            )

    def _sync_library_buttons(self):
        if not self._toggle_buttons:
            return

        library = load_library()
        for feed_url, button in list(self._toggle_buttons.items()):
            if not button.winfo_exists():
                continue
            in_library = any(item.get('feed_url') == feed_url for item in library)
            button.configure(
                text="-" if in_library else "+",
                fg_color="#00aa00" if not in_library else "#cc0000",
                hover_color="#008800" if not in_library else "#990000"
            )

        if self.album_frame:
            self.album_frame.destroy()
            self.album_frame = None

        for widget, pack_info in self._hidden_root_widgets:
            widget.pack(**pack_info)
        self._hidden_root_widgets = []

    def show_results(self):
        if self.album_frame:
            self.album_frame.destroy()
            self.album_frame = None

        for widget, pack_info in self._hidden_root_widgets:
            widget.pack(**pack_info)
        self._hidden_root_widgets = []

    def open_album(self, podcast):
        root = self.winfo_toplevel()
        self._hidden_root_widgets = []

        for child in root.winfo_children():
            if child is self.album_frame:
                continue
            pack_info_fn = getattr(child, "pack_info", None)
            pack_forget_fn = getattr(child, "pack_forget", None)
            if not callable(pack_info_fn) or not callable(pack_forget_fn):
                continue
            try:
                pack_info = pack_info_fn()
            except Exception:
                continue
            self._hidden_root_widgets.append((child, pack_info))
            pack_forget_fn()

        if self.album_frame:
            self.album_frame.destroy()

        self.album_frame = PodcastAlbum(root, podcast, on_close=self.show_results)
        self.album_frame.pack(fill="both", expand=True, padx=0, pady=0)


class LibraryEntry(ctk.CTkFrame):
    def __init__(self, master):
        super().__init__(master, fg_color="transparent")
        self.library_frame = ctk.CTkScrollableFrame(self, fg_color="#181818", border_width=1, corner_radius=16)
        self.library_frame.pack(fill="both", expand=True, padx=20, pady=(10, 10))
        self.album_frame = None
        self._hidden_root_widgets = []
        self.load_library()

    def load_library(self):
        """Load and display saved podcasts"""
        for child in self.library_frame.winfo_children():
            child.destroy()

        library = load_library()

        if not library:
            ctk.CTkLabel(
                self.library_frame,
                text="No podcasts in library.\nSearch for podcasts and add them with the + button.",
                font=ctk.CTkFont(size=16),
                wraplength=600,
                justify="center"
            ).pack(pady=50)
            return

        for podcast in library:
            frame = ctk.CTkFrame(
                self.library_frame,
                fg_color="#242526",
                border_width=1,
                border_color="#3a3a3a",
                corner_radius=14
            )
            frame.pack(fill="x", pady=10, padx=10)
            frame.configure(cursor="hand2")
            frame.bind("<Double-Button-1>", lambda e, p=podcast: self.open_album(p))

            # Add remove button (-)
            remove_button = ctk.CTkButton(
                frame,
                text="-",
                width=30,
                height=30,
                fg_color="#cc0000",
                hover_color="#990000",
                text_color="white",
                command=lambda p=podcast: self.remove_from_library(p)
            )
            remove_button.pack(side="right", padx=(0, 10), pady=10)

            image_url = podcast.get('image_url')
            if image_url:
                try:
                    response = requests.get(image_url, stream=True)
                    image = ctk.CTkImage(Image.open(BytesIO(response.content)), size=(100, 100))
                except Exception:
                    image = None
            else:
                image = None

            if image:
                image_label = ctk.CTkLabel(frame, image=image, text="")
                image_label.pack(side="left", padx=10, pady=10)
                image_label.bind("<Double-Button-1>", lambda e, p=podcast: self.open_album(p))

            text_label = ctk.CTkLabel(
                frame,
                text=podcast['name'],
                anchor="w",
                font=ctk.CTkFont(size=16, weight="bold")
            )
            text_label.pack(side="left", fill="x", expand=True, padx=10, pady=10)
            text_label.bind("<Double-Button-1>", lambda e, p=podcast: self.open_album(p))

    def remove_from_library(self, podcast):
        """Remove podcast from library and refresh display"""
        remove_from_library(podcast.get('feed_url'))
        self.load_library()

    def show_results(self):
        if self.album_frame:
            self.album_frame.destroy()
            self.album_frame = None

        for widget, pack_info in self._hidden_root_widgets:
            widget.pack(**pack_info)
        self._hidden_root_widgets = []

    def open_album(self, podcast):
        root = self.winfo_toplevel()
        self._hidden_root_widgets = []

        for child in root.winfo_children():
            if child is self.album_frame:
                continue
            pack_info_fn = getattr(child, "pack_info", None)
            pack_forget_fn = getattr(child, "pack_forget", None)
            if not callable(pack_info_fn) or not callable(pack_forget_fn):
                continue
            try:
                pack_info = pack_info_fn()
            except Exception:
                continue
            self._hidden_root_widgets.append((child, pack_info))
            pack_forget_fn()

        if self.album_frame:
            self.album_frame.destroy()

        self.album_frame = PodcastAlbum(root, podcast, on_close=self.show_results)
        self.album_frame.pack(fill="both", expand=True, padx=0, pady=0)


if __name__ == "__main__":
    ensure_multiprocessing_safe()
    install_signal_handlers()
    install_exit_handler()

    ctk.set_appearance_mode("dark")
    app = ctk.CTk()
    app.attributes("-fullscreen", True)
    app.title("PodAngel")
    app.geometry("400x300")
    app.configure(fg_color="#111111")

    top_bar = ctk.CTkFrame(app, fg_color="#1e1e1e", corner_radius=16, border_width=1, border_color="#333333")
    top_bar.pack(pady=16, padx=16, fill="x")

    top_bar.columnconfigure(0, weight=0)
    top_bar.columnconfigure(1, weight=0)
    top_bar.columnconfigure(2, weight=0)
    top_bar.columnconfigure(3, weight=1)
    top_bar.columnconfigure(4, weight=0)

    tab_view = TabView(master=app)
    tab_view.pack(pady=(0, 16), padx=16, fill="both", expand=True)
    search_field = SearchEntry(tab_view.tab("Search"))
    search_field.pack(pady=10, padx=10, fill="both", expand=True)

    library_field = LibraryEntry(tab_view.tab("Library"))
    library_field.pack(pady=10, padx=10, fill="both", expand=True)

    settings_field = SettingsEntry(tab_view.tab("Settings"))
    settings_field.pack(pady=10, padx=10, fill="both", expand=True)

    tab_view._library_entry = library_field

    search_button = TabButton(top_bar, tab_view, "Search")
    library_button = TabButton(top_bar, tab_view, "Library")
    settings_button = TabButton(top_bar, tab_view, "Settings")
    quit_button = QuitButton(top_bar, app)

    search_button.grid(row=0, column=0, padx=(10, 0), pady=8, sticky="nw")
    library_button.grid(row=0, column=1, padx=0, pady=8, sticky="nw")
    settings_button.grid(row=0, column=2, padx=0, pady=8, sticky="nw")
    quit_button.grid(row=0, column=4, padx=(5, 10), pady=8)

    tab_view.register_button("Search", search_button)
    tab_view.register_button("Library", library_button)
    tab_view.register_button("Settings", settings_button)

    tab_view.set("Search")

    # Cleanup. Destroys workers, empties the queue(Input), and closes the app.
    def _on_app_close():
        try:
            cleanup_queue()
        except Exception:
            pass
        try:
            cleanup_workers()
        except Exception:
            pass
        try:
            app.destroy()
        except Exception:
            try:
                sys.exit(0)
            except Exception:
                import os
                os._exit(0)

    app.protocol("WM_DELETE_WINDOW", _on_app_close)
    app.mainloop()
