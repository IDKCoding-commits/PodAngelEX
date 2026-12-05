# Copyright (c) 2026 Dante Edmiston. All rights reserved.
"""Interactive CLI configuration menu.

Split from the old functions.py (CLI concern): everything here talks to the
terminal via input()/print(); the pure config I/O lives in podangel.config.
"""

import os
from pathlib import Path

from podangel.config import write_config


# Takes input and writes the corresponding model size to JSON
def size_finder(size_input: str, config_dict: dict, script_dir: Path) -> int | str:
    models = {
        "1": ("tiny", 1),
        "2": ("base", 1),
        "3": ("small", 2),
        "4": ("medium", 5),
        "5": ("large", 10),
        "6": ("turbo", 6),
    }

    key = size_input.lower().strip()
    if key not in models:
        print("Please select a valid number")
        return "F"

    model_name, vram_cost = models[key]
    config_dict["model_size"] = model_name
    write_config(str(script_dir / "config.json"), config_dict)
    return vram_cost


# Takes input and updates the corresponding catagory
def category_finder(input_str: str, config_dict: dict, value: float, script_dir: Path) -> None:
    valid_categories = {"t", "st", "th", "o", "id", "i"}
    key = input_str.lower().strip()

    if key not in valid_categories:
        print("Please select a valid category")
        return

    config_dict[key] = value
    write_config(str(script_dir / "config.json"), config_dict)


# Takes a string input and makes it into an output suitable for the catagory_finder above
def severity_tweaker(input_str: str, config_dict: dict, script_dir: Path) -> None:
    try:
        category, value = input_str.split("-")
        float_value = float(value)

        if not 0 <= float_value <= 1:
            print("Number must be between 0 and 1")
            return

        category_finder(category, config_dict, float_value, script_dir)
    except (ValueError, IndexError):
        print("Invalid format. Use: category-value (e.g., st-0.5)")


# Initializes config if the config.json is missing, and loads the config data, if it exists, for future use
def config_menu(script_dir: Path) -> None:
    import json
    config_data = {
        "file_path": str(script_dir),
        "worker_count": "1",
        "model_size": "small",
        "device_preference": "auto",
        "asr_engine": "auto",
        "t": 0.5, "st": 0.5, "o": 0.5, "th": 0.5, "i": 0.5, "id": 0.5
    }

    try:
        with open(str(script_dir / "config.json"), 'r') as f:
            config_data = json.load(f)
    except FileNotFoundError:
        pass

    print("\n\nSelect model size:\n 1: tiny (1GB)\n 2: base (1GB)\n 3: small (2GB)\n"
          " 4: medium (5GB)\n 5: large (10GB)\n 6: turbo (6GB)")
    while True:
        model_size = input("\nInput a number: ")
        vram_cost = size_finder(model_size, config_data, script_dir)
        if vram_cost != "F":
            break

    if input("\nChange file paths from default? (y/N): ").lower().strip() == "y":
        new_dir = input("Enter path: ").strip()
    else:
        new_dir = str(script_dir)

    config_data["file_path"] = new_dir
    write_config(str(script_dir / "config.json"), config_data)

    while True:
        try:
            worker_count = input("\nNumber of workers: ").strip()
            int_count = int(worker_count)
            vram_total = int_count * vram_cost
            if input(f"\nWarning: Uses {vram_total}GB VRAM. Continue? (Y/n): ").lower().strip() != "n":
                config_data["worker_count"] = worker_count
                write_config(str(script_dir / "config.json"), config_data)
                break
        except ValueError:
            print("Please enter a valid number")

    while True:
        use_gpu = input("\nUse GPU if available? (Y/n): ").lower().strip()
        if use_gpu in ["", "y", "yes"]:
            config_data["device_preference"] = "auto"
            break
        elif use_gpu in ["n", "no"]:
            config_data["device_preference"] = "cpu"
            break
        else:
            print("Please enter Y or n")

    while True:
        asr_engine = input("\nASR backend — auto (Parakeet on GPU, else Whisper), whisper, or parakeet (auto): ").lower().strip()
        if asr_engine in ["", "auto", "whisper", "parakeet"]:
            config_data["asr_engine"] = asr_engine or "auto"
            break
        else:
            print("Please enter auto, whisper, or parakeet")

    if input("\nConfigure toxicity thresholds? (y/N): ").lower().strip() == "y":
        print("\nSet thresholds (category-value, e.g., st-0.5):\n"
              "t=toxicity, st=severe, o=obscene, th=threats, i=insults, id=identity")
        while True:
            severity_tweaker(input("Enter setting (or press Enter to skip): "), config_data, script_dir)
            if input("Continue? (y/N): ").lower().strip() != "y":
                break

    for subdir in ['Input', 'Output', '.bridge']:
        os.makedirs(os.path.join(new_dir, subdir), exist_ok=True)

    write_config(str(script_dir / "config.json"), config_data)
    print("\nConfiguration complete!")
