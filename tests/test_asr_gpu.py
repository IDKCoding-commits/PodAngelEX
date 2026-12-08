# Copyright (c) 2026 Dante Edmiston. All rights reserved.
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from podangel import asr


def _fake_path_no_kfd(arg):
    if str(arg) == "/dev/kfd":
        return mock.Mock(exists=mock.Mock(return_value=False))
    return Path(arg)


class TestAsrGpuDetection(unittest.TestCase):
    def test_gpu_present_macos_arm64_returns_true(self):
        with mock.patch.object(asr.sys, "platform", "darwin"), \
             mock.patch.object(asr.platform, "machine", return_value="arm64"), \
             mock.patch.object(asr, "Path", side_effect=_fake_path_no_kfd), \
             mock.patch.object(asr.shutil, "which", return_value=None):
            self.assertTrue(asr.gpu_present())

    def test_gpu_present_macos_intel_with_metal_returns_true(self):
        sp_out = (
            "Graphics/Displays:\n\n"
            "    Radeon Pro 5500M:\n\n"
            "      Chipset Model: Radeon Pro 5500M\n"
            "      Metal Support: Metal 3\n"
        )
        completed = subprocess.CompletedProcess(
            args=["system_profiler", "SPDisplaysDataType"],
            returncode=0,
            stdout=sp_out,
            stderr="",
        )
        with mock.patch.object(asr.sys, "platform", "darwin"), \
             mock.patch.object(asr.platform, "machine", return_value="x86_64"), \
             mock.patch.object(asr, "Path", side_effect=_fake_path_no_kfd), \
             mock.patch.object(asr.shutil, "which", side_effect=lambda cmd: "/usr/sbin/system_profiler" if cmd == "system_profiler" else None), \
             mock.patch.object(asr.subprocess, "run", return_value=completed):
            self.assertTrue(asr.gpu_present())

    def test_gpu_present_macos_intel_without_metal_returns_false(self):
        completed = subprocess.CompletedProcess(
            args=["system_profiler", "SPDisplaysDataType"],
            returncode=0,
            stdout="Graphics/Displays:\n    Software Display:\n      Chipset Model: None\n",
            stderr="",
        )
        with mock.patch.object(asr.sys, "platform", "darwin"), \
             mock.patch.object(asr.platform, "machine", return_value="x86_64"), \
             mock.patch.object(asr, "Path", side_effect=_fake_path_no_kfd), \
             mock.patch.object(asr.shutil, "which", side_effect=lambda cmd: "/usr/sbin/system_profiler" if cmd == "system_profiler" else None), \
             mock.patch.object(asr.subprocess, "run", return_value=completed):
            self.assertFalse(asr.gpu_present())

    def test_gpu_report_macos_includes_metal(self):
        sp_out = (
            "Graphics/Displays:\n\n"
            "    Apple M2 Max:\n\n"
            "      Chipset Model: Apple M2 Max\n"
            "      Metal Support: Metal 3\n"
        )
        completed = subprocess.CompletedProcess(
            args=["system_profiler", "SPDisplaysDataType"],
            returncode=0,
            stdout=sp_out,
            stderr="",
        )
        with mock.patch.object(asr.sys, "platform", "darwin"), \
             mock.patch.object(asr.platform, "machine", return_value="arm64"), \
             mock.patch.object(asr.shutil, "which", side_effect=lambda cmd: "/usr/sbin/system_profiler" if cmd == "system_profiler" else None), \
             mock.patch.object(asr.subprocess, "run", return_value=completed):
            notes = asr._gpu_report()
            self.assertTrue(any("Metal" in n for n in notes), f"Expected Metal in {notes!r}")


if __name__ == "__main__":
    unittest.main()
