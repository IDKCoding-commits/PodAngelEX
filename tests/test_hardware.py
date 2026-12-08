# Copyright (c) 2026 Dante Edmiston. All rights reserved.
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from podangel import hardware, pipeline


def _fake_torch(*, cuda_available=False, hip_version=None, mps_available=False, device_name="Fake GPU"):
    fake = types.SimpleNamespace()
    fake.version = types.SimpleNamespace(hip=hip_version, cuda="13.0" if cuda_available and not hip_version else None)
    fake.cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_name=lambda idx=0: device_name,
        current_device=lambda: 0,
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=16 * 1024**3),
        memory_allocated=lambda idx=0: 0,
        memory_reserved=lambda idx=0: 0,
        empty_cache=lambda: None,
    )
    fake.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: mps_available),
    )
    return fake


class TestHardwareDetection(unittest.TestCase):
    def test_detect_rocm_pytorch_classified_as_amd(self):
        fake_torch = _fake_torch(
            cuda_available=True,
            hip_version="7.1.52802",
            device_name="AMD Radeon RX 6950 XT",
        )
        with mock.patch.object(hardware, "TORCH_AVAILABLE", True), \
             mock.patch.object(hardware, "torch", fake_torch, create=True):
            gpu_type, device, desc = hardware.detect_gpu_and_device("auto")
            self.assertEqual(gpu_type, "amd")
            self.assertEqual(device, "cuda")
            self.assertIn("AMD GPU (ROCm)", desc)
            self.assertIn("6950 XT", desc)

    def test_detect_nvidia_cuda_classified_as_nvidia(self):
        fake_torch = _fake_torch(
            cuda_available=True,
            hip_version=None,
            device_name="NVIDIA GeForce RTX 4090",
        )
        with mock.patch.object(hardware, "TORCH_AVAILABLE", True), \
             mock.patch.object(hardware, "torch", fake_torch, create=True):
            gpu_type, device, desc = hardware.detect_gpu_and_device("auto")
            self.assertEqual(gpu_type, "nvidia")
            self.assertEqual(device, "cuda")
            self.assertIn("NVIDIA GPU", desc)

    def test_detect_apple_mps_classified_as_apple(self):
        fake_torch = _fake_torch(
            cuda_available=False,
            hip_version=None,
            mps_available=True,
        )
        with mock.patch.object(hardware, "TORCH_AVAILABLE", True), \
             mock.patch.object(hardware, "torch", fake_torch, create=True):
            gpu_type, device, desc = hardware.detect_gpu_and_device("auto")
            self.assertEqual(gpu_type, "apple")
            self.assertEqual(device, "mps")
            self.assertIn("Apple", desc)

    def test_pipeline_torch_hip_available_on_rocm_pytorch(self):
        fake_torch = _fake_torch(cuda_available=True, hip_version="7.1.52802")
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            self.assertTrue(pipeline._torch_hip_available())


if __name__ == "__main__":
    unittest.main()
