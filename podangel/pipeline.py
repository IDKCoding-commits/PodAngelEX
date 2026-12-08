# Copyright (c) 2026 Dante Edmiston. All rights reserved.
"""Processing pipeline: worker pool, transcription, cleaning and muting.

Split from the old functions.py (pipeline concern). The Whisper worker-pool
flow is preserved verbatim; the ASR backend is now swappable through
:mod:`podangel.asr` (``asr_engine`` in config.json: ``auto`` picks Parakeet
when a GPU is present, else Whisper).

Import-time side effects of the old module (signal handlers, atexit) are now
explicit: entry points call :func:`install_signal_handlers` and
:func:`podangel.state.install_exit_handler`.
"""

import multiprocessing
import os
import pickle
import signal
import sys
import time
from pathlib import Path

from podangel import PROJECT_ROOT, asr, state
from podangel.audio import mute_words
from podangel.cleaning import audio_cleaner, load_detoxify
from podangel.hardware import (
    detect_gpu_and_device,
    determine_optimal_worker_config,
    get_gpu_memory_info,
    estimate_model_memory_requirements,
    handle_gpu_out_of_memory_error,
    monitor_gpu_memory_during_processing,
)

worker_model = None
global_pool = None
shutdown_in_progress = False

# ASR backend active in this process ('whisper' or 'parakeet'); set by
# worker_initializer inside pool workers and by run_program in-process.
_BACKEND = 'whisper'


def ensure_multiprocessing_safe():
    """Ensure multiprocessing is safely initialized for macOS/Windows and GUI usage."""
    import multiprocessing as mp
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    mp.freeze_support()


# Initializes the worker model to be used later
def worker_initializer(model_size: str, device: str = 'cpu', worker_type: str = 'cpu',
                       backend: str = 'whisper') -> None:
    global worker_model, _BACKEND
    _BACKEND = backend

    if backend == 'parakeet':
        # The Parakeet engines (parakeet.cpp / nemo-speech / transformers) run
        # as external processes managed by podangel.asr; nothing to load here.
        print(f"Parakeet ASR backend active (out-of-process engine, worker type: {worker_type})")
        worker_model = None
        return

    # For GPU workers, check memory before loading
    if device != 'cpu' and worker_type == 'gpu':
        gpu_memory = get_gpu_memory_info()
        if gpu_memory:
            model_memory_gb = estimate_model_memory_requirements(model_size, 'amd' if _torch_hip_available() else 'nvidia')
            if gpu_memory['free_gb'] < model_memory_gb:
                print(f"Warning: Insufficient GPU memory in worker ({gpu_memory['free_gb']:.1f}GB free, {model_memory_gb:.1f}GB needed)")
                print("Falling back to CPU for this worker")
                device = 'cpu'
                worker_type = 'cpu'

    import whisper_timestamped

    # Monkey patch whisper to use the full ffmpeg path
    import imageio_ffmpeg
    import whisper.audio

    def patched_load_audio(file, sr=whisper.audio.SAMPLE_RATE):
        # Get the original command
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-threads", "0",
            "-i", file,
            "-f", "s16le",
            "-ac", "1",
            "-acodec", "pcm_s16le",
            "-ar", str(sr),
            "-"
        ]
        # Replace "ffmpeg" with full path
        ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        cmd[0] = ffmpeg_path

        try:
            import subprocess
            import numpy as np
            out = subprocess.run(cmd, capture_output=True, check=True).stdout
            return np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32768.0
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to load audio: {e.stderr.decode()}") from e

    # Replace the function
    whisper.audio.load_audio = patched_load_audio

    # Try to load model with device specification
    try:
        # Check if whisper_timestamped supports device parameter
        import inspect
        sig = inspect.signature(whisper_timestamped.load_model)
        if 'device' in sig.parameters:
            worker_model = whisper_timestamped.load_model(model_size, device=device)
            print(f"Loaded Whisper model '{model_size}' on device: {device} (worker type: {worker_type})")
        else:
            worker_model = whisper_timestamped.load_model(model_size)
            print(f"Loaded Whisper model '{model_size}' (device parameter not supported, using default, worker type: {worker_type})")
    except Exception as e:
        print(f"Warning: Could not specify device for Whisper model: {e}")
        try:
            worker_model = whisper_timestamped.load_model(model_size)
            print(f"Loaded Whisper model '{model_size}' (fallback to default device, worker type: {worker_type})")
        except Exception as e2:
            print(f"Critical error: Could not load Whisper model: {e2}")
            worker_model = None


def _torch_hip_available() -> bool:
    try:
        import torch
        if torch.cuda.is_available() and getattr(getattr(torch, "version", None), "hip", None):
            return True
        return hasattr(torch, 'hip') and torch.hip.is_available()
    except Exception:
        return False


# Boots the workers, hands them the filename and path, and starts transcribing
def process_file(filename: str, input_path: str) -> dict:
    global worker_model
    # Ensure input_path is absolute
    input_path = os.path.abspath(input_path)
    file_path = os.path.join(input_path, filename)

    # Monitor GPU memory at start of processing
    monitor_gpu_memory_during_processing()

    if _BACKEND == 'parakeet':
        hyp = asr.transcribe_file(file_path, backend='parakeet')
        return asr.hypothesis_to_pipeline_dict(hyp)

    import whisper_timestamped
    try:
        transcribed_file = whisper_timestamped.transcribe(worker_model, file_path)
        return transcribed_file
    except Exception as e:
        # Check if this is a GPU out-of-memory error
        if handle_gpu_out_of_memory_error(e, filename):
            # Try one more time after clearing cache
            try:
                transcribed_file = whisper_timestamped.transcribe(worker_model, file_path)
                return transcribed_file
            except Exception as e2:
                print(f"Error in whisper_timestamped.transcribe (retry failed): {e2}", file=sys.stderr)
                import traceback
                traceback.print_exc()
        else:
            print(f"Error in whisper_timestamped.transcribe: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
        raise


# Cleans up the workers
def cleanup_workers() -> None:
    global global_pool
    if global_pool:
        print("Shutting down worker pool...")
        global_pool.terminate()
        global_pool.join()
        global_pool = None


# Handles signals like ctrl c
def signal_handler(signum, frame):
    global shutdown_in_progress
    if shutdown_in_progress:
        return
    shutdown_in_progress = True
    try:
        state.cleanup_queue()
    except Exception:
        pass
    try:
        cleanup_workers()
    except Exception:
        pass
    # Use os._exit() for immediate termination to avoid threading issues
    os._exit(0)


def install_signal_handlers():
    """Register the Ctrl-C / SIGTERM handlers.

    The old functions.py did this as an import side effect; entry points
    (main.py, gui.py) now call it explicitly so importing podangel modules
    stays side-effect free.
    """
    signal.signal(signal.SIGINT, signal_handler)
    try:
        signal.signal(signal.SIGTERM, signal_handler)
    except Exception:
        # Some platforms may not support SIGTERM
        pass


def _select_backend_and_workers(config_dict: dict, worker_counts: int, device: str):
    """Resolve the ASR backend and the worker configuration for it."""
    backend = asr.select_backend(config_dict.get("asr_engine", "auto"))
    if backend == 'parakeet':
        # Parakeet runs out-of-process and manages the GPU itself; the pool
        # workers only drive subprocesses, so whisper VRAM sizing is skipped.
        worker_config = {
            'gpu_workers': 0,
            'cpu_workers': max(1, min(worker_counts, multiprocessing.cpu_count())),
            'device': device,
            'reason': 'Parakeet backend: engines run out-of-process (GPU handled by parakeet-cli/nemo-speech)',
        }
    else:
        worker_config = determine_optimal_worker_config(
            config_dict["model_size"], config_dict.get("device_preference", "auto"), worker_counts)
    return backend, worker_config


def _prepare_run(config_dict: dict, script_dir: Path, log):
    """Shared setup for run_program / run_program_gui. Returns a context dict."""
    model_size = config_dict["model_size"]
    path = config_dict["file_path"]

    if not os.path.isabs(path):
        path = str(script_dir / path)

    worker_counts = int(config_dict["worker_count"])

    thresholds = [
        config_dict["t"],
        config_dict["st"],
        config_dict["o"],
        config_dict["id"],
        config_dict["i"],
        config_dict["th"]
    ]

    # Detect GPU and device
    device_preference = config_dict.get("device_preference", "auto")
    gpu_type, device, device_desc = detect_gpu_and_device(device_preference)
    log(f"Detected hardware: {device_desc}")

    with open(str(script_dir / "bad_words.pkl"), 'rb') as file:
        bad_words = pickle.load(file)

    # Load Detoxify (untouched: same model and device-fallback behaviour)
    load_detoxify(device=device, log=log)

    backend, worker_config = _select_backend_and_workers(config_dict, worker_counts, device)
    log(f"ASR backend: {backend}")

    return {
        'model_size': model_size,
        'path': path,
        'thresholds': thresholds,
        'device': device,
        'bad_words': bad_words,
        'backend': backend,
        'worker_config': worker_config,
    }


# This function is the 'jumpstart' function. Called in main.py, it calls all the functions as they are needed
def run_program(config_dict: dict, script_dir: Path) -> list | None:
    ensure_multiprocessing_safe()
    ctx = _prepare_run(config_dict, script_dir, print)
    thresholds = ctx['thresholds']
    bad_words = ctx['bad_words']
    backend = ctx['backend']
    worker_config = ctx['worker_config']

    input_path = os.path.join(ctx['path'], 'Input')
    output_path = os.path.join(ctx['path'], 'Output')

    # Ensure Output folder exists
    os.makedirs(output_path, exist_ok=True)

    in_files = {f for f in os.listdir(input_path) if os.path.isfile(os.path.join(input_path, f)) and not f.startswith('.')}
    out_files = {f for f in os.listdir(output_path) if os.path.isfile(os.path.join(output_path, f)) and not f.startswith('.')}

    working_list = sorted(in_files - out_files)
    file_number = 0
    for items in working_list:
        file_number += 1
    try:
        print(f"Processing {file_number} files!")
    except:
        pass

    if not working_list:
        print("No files to update")
        return None

    print(f"Worker configuration: {worker_config['gpu_workers']} GPU + {worker_config['cpu_workers']} CPU workers")
    print(f"Reason: {worker_config['reason']}")

    # Use the determined device and worker counts
    device = worker_config['device']
    total_workers = worker_config['gpu_workers'] + worker_config['cpu_workers']

    global global_pool
    results = []

    try:
        # Create worker pool with optimal configuration
        worker_type = 'gpu' if worker_config['gpu_workers'] > 0 else 'cpu'
        with multiprocessing.Pool(processes=total_workers, initializer=worker_initializer,
                                  initargs=(ctx['model_size'], device, worker_type, backend)) as pool:
            global_pool = pool

            job_to_filename = {}
            for filename in working_list:
                async_result = pool.apply_async(process_file, (filename, input_path))
                job_to_filename[async_result] = filename

            pending = list(job_to_filename.keys())
            processed_files = {"success": [], "failed": []}
            while pending:
                completed_this_round = 0
                for async_result in list(pending):
                    if async_result.ready():
                        filename = job_to_filename[async_result]
                        completed_this_round += 1
                        try:
                            transcribed_file = async_result.get()
                            results.append(transcribed_file)
                            words_to_mute, segments_to_mute = audio_cleaner(transcribed_file, bad_words, thresholds)
                            success = mute_words(
                                os.path.join(input_path, filename),
                                os.path.join(output_path, filename),
                                words_to_mute,
                                segments_to_mute
                            )
                            if success:
                                processed_files["success"].append(filename)
                                # File is immediately available in Output after mute_words completes
                                # Delete the input file after successful processing
                                input_file_path = os.path.join(input_path, filename)
                                try:
                                    os.remove(input_file_path)
                                    print(f"Sent to Output and removed from Input: {filename}")
                                except Exception as e:
                                    print(f"Warning: Could not delete input file {input_file_path}: {e}")
                            else:
                                processed_files["failed"].append(filename)
                        except Exception as e:
                            print(f"Error processing {filename}: {e}")
                            processed_files["failed"].append(filename)
                        pending.remove(async_result)

                # Monitor GPU memory periodically
                if completed_this_round > 0:
                    monitor_gpu_memory_during_processing()

                if pending:
                    time.sleep(0.1)

            global_pool = None

            print(f"\n=== Processing Summary ===")
            print(f"Successfully processed: {len(processed_files['success'])} files")
            if processed_files['success']:
                for f in processed_files['success']:
                    print(f"  ✓ {f}")
            if processed_files['failed']:
                print(f"Failed to process: {len(processed_files['failed'])} files")
                for f in processed_files['failed']:
                    print(f"  ✗ {f}")
            print(f"========================\n")

            return results
    except KeyboardInterrupt:
        print("\nKeyboard interrupt detected, shutting down...")
        if global_pool:
            global_pool.terminate()
            global_pool.join()
        raise
    except Exception as e:
        print(f"Error during processing: {e}")
        if global_pool:
            global_pool.terminate()
            global_pool.join()
        raise


def run_program_gui(config_dict: dict, script_dir: Path, status_callback=None, progress_callback=None) -> list | None:
    # NOTE: the old functions.py never declared this global in the GUI path, so
    # its `global_pool = pool` created a local and Ctrl-C cleanup could not see
    # the pool. Declared properly here.
    global global_pool
    ensure_multiprocessing_safe()

    def log(message):
        if status_callback:
            status_callback(message)

    ctx = _prepare_run(config_dict, script_dir, log)
    thresholds = ctx['thresholds']
    bad_words = ctx['bad_words']
    backend = ctx['backend']
    worker_config = ctx['worker_config']

    input_path = str(PROJECT_ROOT / "Input")
    output_path = str(PROJECT_ROOT / "Output")

    # Ensure Output folder exists
    os.makedirs(output_path, exist_ok=True)

    in_files = {f for f in os.listdir(input_path) if os.path.isfile(os.path.join(input_path, f)) and not f.startswith('.')}
    out_files = {f for f in os.listdir(output_path) if os.path.isfile(os.path.join(output_path, f)) and not f.startswith('.')}

    working_list = sorted(in_files - out_files)
    file_number = len(working_list)

    log(f"Processing {file_number} files!")

    if not working_list:
        log("No files to update")
        return None

    log(f"Worker configuration: {worker_config['gpu_workers']} GPU + {worker_config['cpu_workers']} CPU workers")
    log(f"Reason: {worker_config['reason']}")

    # Use the determined device and worker counts
    device = worker_config['device']
    total_workers = worker_config['gpu_workers'] + worker_config['cpu_workers']

    results = []

    try:
        # Create worker pool with optimal configuration
        worker_type = 'gpu' if worker_config['gpu_workers'] > 0 else 'cpu'
        with multiprocessing.Pool(processes=total_workers, initializer=worker_initializer,
                                  initargs=(ctx['model_size'], device, worker_type, backend)) as pool:
            global_pool = pool

            job_to_filename = {}
            for filename in working_list:
                async_result = pool.apply_async(process_file, (filename, input_path))
                job_to_filename[async_result] = filename

            pending = list(job_to_filename.keys())
            processed_files = {"success": [], "failed": []}
            completed_count = 0

            while pending:
                completed_this_round = 0
                for async_result in list(pending):
                    if async_result.ready():
                        filename = job_to_filename[async_result]
                        completed_count += 1
                        completed_this_round += 1
                        try:
                            transcribed_file = async_result.get()
                            results.append(transcribed_file)
                            words_to_mute, segments_to_mute = audio_cleaner(transcribed_file, bad_words, thresholds)
                            success = mute_words(
                                os.path.join(input_path, filename),
                                os.path.join(output_path, filename),
                                words_to_mute,
                                segments_to_mute
                            )
                            if success:
                                processed_files["success"].append(filename)
                                # File is immediately available in Output after mute_words completes
                                log(f"✓ Sent to Output: {filename}")
                                # Delete the input file after successful processing
                                input_file_path = os.path.join(input_path, filename)
                                try:
                                    os.remove(input_file_path)
                                    log(f"  → Removed from Input: {filename}")
                                    # input file removed
                                except Exception as e:
                                    print(f"Warning: Could not delete input file {input_file_path}: {e}")
                            else:
                                processed_files["failed"].append(filename)
                                log(f"✗ Failed: {filename}")
                        except Exception as e:
                            processed_files["failed"].append(filename)
                            log(f"✗ Error processing {filename}: {str(e)[:50]}")
                        pending.remove(async_result)

                        # Update progress
                        if progress_callback:
                            progress_callback(completed_count, file_number)

                # Monitor GPU memory periodically
                if completed_this_round > 0:
                    monitor_gpu_memory_during_processing()

                if pending:
                    time.sleep(0.1)

            global_pool = None

            # Final summary
            summary_msg = f"\n=== Processing Summary ===\n"
            summary_msg += f"Successfully processed: {len(processed_files['success'])} files\n"
            if processed_files['success']:
                for f in processed_files['success']:
                    summary_msg += f"  ✓ {f}\n"
            if processed_files['failed']:
                summary_msg += f"Failed to process: {len(processed_files['failed'])} files\n"
                for f in processed_files['failed']:
                    summary_msg += f"  ✗ {f}\n"
            summary_msg += "========================\n"

            log(summary_msg)

            return results
    except KeyboardInterrupt:
        log("\nKeyboard interrupt detected, shutting down...")
        if global_pool:
            global_pool.terminate()
            global_pool.join()
        raise
    except Exception as e:
        log(f"Error during processing: {str(e)[:100]}")
        if global_pool:
            global_pool.terminate()
            global_pool.join()
        raise
