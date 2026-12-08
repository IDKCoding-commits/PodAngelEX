# Copyright (c) 2026 Dante Edmiston. All rights reserved.
"""GPU / device detection helpers.

Split verbatim from the old functions.py. torch is optional: with no torch
installed everything degrades to CPU, and importing this module never pulls
in GUI libraries.
"""

import multiprocessing
import subprocess

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def detect_gpu_and_device(device_preference: str = "auto"):
    """
    Detect available GPU hardware and return the appropriate PyTorch device based on user preference.

    Args:
        device_preference: "auto", "gpu", or "cpu"

    Returns:
        tuple: (gpu_type, device_string, device_description)
        - gpu_type: 'nvidia', 'amd', 'apple', or 'none'
        - device_string: PyTorch device string ('cuda', 'cpu', etc.)
        - device_description: Human-readable description
    """
    if not TORCH_AVAILABLE:
        return 'none', 'cpu', 'CPU (PyTorch not available)'

    # Check what hardware is available
    gpu_available = False
    gpu_type = 'none'
    gpu_desc = 'CPU'

    # Check for AMD ROCm or NVIDIA CUDA (ROCm PyTorch exposes torch.cuda + torch.version.hip)
    is_rocm = torch.cuda.is_available() and bool(getattr(getattr(torch, "version", None), "hip", None))
    if is_rocm:
        gpu_available = True
        gpu_type = 'amd'
        try:
            gpu_name = torch.cuda.get_device_name(0)
            gpu_desc = f'AMD GPU (ROCm): {gpu_name}'
        except Exception:
            gpu_desc = 'AMD GPU (ROCm)'
    elif torch.cuda.is_available():
        gpu_available = True
        gpu_type = 'nvidia'
        try:
            gpu_name = torch.cuda.get_device_name(0)
            gpu_desc = f'NVIDIA GPU: {gpu_name}'
        except Exception:
            gpu_desc = 'NVIDIA GPU (Unknown model)'

    # Legacy PyTorch ROCm builds that expose torch.hip instead of torch.cuda
    elif hasattr(torch, 'hip') and torch.hip.is_available():
        gpu_available = True
        gpu_type = 'amd'
        try:
            gpu_name = torch.hip.get_device_name(0)
            gpu_desc = f'AMD GPU (ROCm): {gpu_name}'
        except Exception:
            gpu_desc = 'AMD GPU (ROCm)'

    # Check for Apple MPS (only if others not available)
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        gpu_available = True
        gpu_type = 'apple'
        gpu_desc = 'Apple Silicon GPU'

    # Check system for GPU hardware even if PyTorch doesn't support it
    if not gpu_available:
        try:
            result = subprocess.run(['lspci'], capture_output=True, text=True, timeout=5)
            gpu_lines = [line for line in result.stdout.split('\n')
                        if 'vga' in line.lower() or 'display' in line.lower() or '3d' in line.lower()]

            for line in gpu_lines:
                if 'nvidia' in line.lower():
                    gpu_type = 'nvidia'
                    gpu_desc = 'NVIDIA GPU detected (CUDA not available)'
                    break
                elif 'amd' in line.lower() or 'ati' in line.lower() or 'radeon' in line.lower():
                    gpu_type = 'amd'
                    gpu_desc = 'AMD GPU detected (ROCm not available)'
                    break
                elif 'intel' in line.lower():
                    gpu_type = 'intel'
                    gpu_desc = 'Intel GPU detected'
                    break
        except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.CalledProcessError):
            pass

    # Apply user preference
    if device_preference == "cpu":
        return gpu_type, 'cpu', f'{gpu_desc} (CPU forced)'
    elif device_preference == "gpu":
        if gpu_available:
            device = 'cuda' if gpu_type in ['nvidia', 'amd'] else ('mps' if gpu_type == 'apple' else 'cpu')
            return gpu_type, device, f'{gpu_desc} (GPU forced)'
        else:
            return gpu_type, 'cpu', f'{gpu_desc} (GPU requested but not available)'
    else:  # auto
        if gpu_available:
            device = 'cuda' if gpu_type in ['nvidia', 'amd'] else ('mps' if gpu_type == 'apple' else 'cpu')
            return gpu_type, device, gpu_desc
        else:
            return gpu_type, 'cpu', gpu_desc


def get_gpu_memory_info():
    """Get GPU memory information for the current device."""
    if not TORCH_AVAILABLE:
        return None

    try:
        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            total_memory = torch.cuda.get_device_properties(device).total_memory
            allocated_memory = torch.cuda.memory_allocated(device)
            reserved_memory = torch.cuda.memory_reserved(device)
            free_memory = total_memory - reserved_memory

            return {
                'total': total_memory,
                'allocated': allocated_memory,
                'reserved': reserved_memory,
                'free': free_memory,
                'free_gb': free_memory / (1024**3),
                'total_gb': total_memory / (1024**3)
            }
        elif hasattr(torch, 'hip') and torch.hip.is_available():
            # ROCm doesn't have detailed memory info like CUDA
            # Return basic info if available
            try:
                device = torch.device('cuda')  # ROCm uses 'cuda' device string
                total_memory = torch.cuda.get_device_properties(0).total_memory
                return {
                    'total': total_memory,
                    'allocated': 0,  # Not easily available for ROCm
                    'reserved': 0,
                    'free': total_memory,  # Conservative estimate
                    'free_gb': total_memory / (1024**3),
                    'total_gb': total_memory / (1024**3)
                }
            except:
                return None
    except Exception:
        return None

    return None


def estimate_model_memory_requirements(model_size: str, gpu_type: str = 'unknown'):
    """Estimate GPU memory requirements for different model sizes."""
    # Rough estimates based on Whisper model sizes (in GB)
    base_requirements = {
        'tiny': 1.0,
        'base': 1.5,
        'small': 2.5,
        'medium': 5.0,
        'large': 10.0,
        'turbo': 1.5  # Similar to base but optimized
    }

    base_memory = base_requirements.get(model_size, 2.0)

    # AMD GPUs might need slightly more memory due to different optimizations
    if gpu_type == 'amd':
        base_memory *= 1.2

    # Add buffer for temporary allocations during inference
    buffer_memory = base_memory * 0.3

    return base_memory + buffer_memory


def determine_optimal_worker_config(model_size: str, device_preference: str, max_workers: int):
    """Determine optimal worker configuration based on hardware and model requirements."""
    gpu_type, device, device_desc = detect_gpu_and_device(device_preference)
    gpu_memory = get_gpu_memory_info()

    if device == 'cpu' or not gpu_memory:
        # CPU-only configuration
        return {
            'gpu_workers': 0,
            'cpu_workers': min(max_workers, multiprocessing.cpu_count()),
            'device': 'cpu',
            'reason': 'CPU mode or no GPU memory info available'
        }

    # GPU available - calculate optimal configuration
    model_memory_gb = estimate_model_memory_requirements(model_size, gpu_type)
    available_memory_gb = gpu_memory['free_gb']

    # Reserve some memory for system and other operations
    usable_memory_gb = available_memory_gb * 0.8  # Use 80% of available memory

    if model_memory_gb > usable_memory_gb:
        # Not enough GPU memory - fall back to CPU
        return {
            'gpu_workers': 0,
            'cpu_workers': min(max_workers, multiprocessing.cpu_count()),
            'device': 'cpu',
            'reason': f'Insufficient GPU memory ({available_memory_gb:.1f}GB free, {model_memory_gb:.1f}GB needed)'
        }

    # Calculate how many GPU workers we can fit
    max_gpu_workers = int(usable_memory_gb / model_memory_gb)
    gpu_workers = min(max_gpu_workers, max_workers)

    # Calculate remaining slots for CPU workers
    remaining_slots = max_workers - gpu_workers

    if gpu_workers >= 1 and remaining_slots > 0:
        # We have GPU workers and room for CPU workers
        # Use CPU workers for I/O tasks, but don't exceed available CPU cores
        cpu_workers = min(remaining_slots, multiprocessing.cpu_count() - 1)
        cpu_workers = max(cpu_workers, 0)  # Can be 0 if no CPU cores available

        return {
            'gpu_workers': gpu_workers,
            'cpu_workers': cpu_workers,
            'device': device,
            'reason': f'GPU memory sufficient ({available_memory_gb:.1f}GB free, using {gpu_workers} GPU + {cpu_workers} CPU workers)'
        }
    elif gpu_workers >= 1:
        # Only GPU workers fit within the user's limit
        return {
            'gpu_workers': gpu_workers,
            'cpu_workers': 0,
            'device': device,
            'reason': f'GPU memory sufficient ({available_memory_gb:.1f}GB free, using {gpu_workers} GPU workers only)'
        }
    else:
        # Fall back to CPU
        return {
            'gpu_workers': 0,
            'cpu_workers': min(max_workers, multiprocessing.cpu_count()),
            'device': 'cpu',
            'reason': f'Cannot fit GPU model in memory ({available_memory_gb:.1f}GB free, {model_memory_gb:.1f}GB needed)'
        }


def monitor_gpu_memory_during_processing():
    """Monitor GPU memory usage and provide warnings if getting low."""
    if not TORCH_AVAILABLE:
        return

    try:
        if torch.cuda.is_available() or (hasattr(torch, 'hip') and torch.hip.is_available()):
            memory_info = get_gpu_memory_info()
            if memory_info:
                free_gb = memory_info['free_gb']
                total_gb = memory_info['total_gb']
                used_percent = ((total_gb - free_gb) / total_gb) * 100

                if free_gb < 1.0:  # Less than 1GB free
                    print(f"Warning: GPU memory very low ({free_gb:.1f}GB free, {used_percent:.1f}% used)")
                elif free_gb < 2.0:  # Less than 2GB free
                    print(f"Notice: GPU memory getting low ({free_gb:.1f}GB free, {used_percent:.1f}% used)")
    except Exception as e:
        # Silently ignore monitoring errors
        pass


def handle_gpu_out_of_memory_error(error: Exception, filename: str) -> bool:
    """Handle GPU out-of-memory errors by attempting recovery."""
    error_str = str(error).lower()
    if 'out of memory' in error_str or 'cuda out of memory' in error_str or 'hip out of memory' in error_str:
        print(f"GPU out of memory error processing {filename}")
        print("Attempting to clear GPU cache and retry...")

        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            # For ROCm, try to clear cache if available
            if hasattr(torch, 'hip') and torch.hip.is_available():
                torch.cuda.empty_cache()  # ROCm uses cuda cache clearing
            return True  # Indicate retry is possible
        except Exception:
            pass

    return False  # No retry possible
