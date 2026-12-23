"""Exercise toolkit discovery and source launches without a GPU."""

import csv
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from nlo_batch.runtime import HERE, find_nvcc, require_nvcc

ROOT = Path(__file__).resolve().parents[1]


class Portability(unittest.TestCase):
    def test_explicit_toolkit_precedes_path(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, {}, clear=True):
            tools = [Path(folder) / name / "bin" / "nvcc" for name in ("first", "second", "third")]
            for tool in tools:
                tool.parent.mkdir(parents=True)
                tool.touch(mode=0o755)
            os.environ["PATH"] = str(tools[0].parent)
            self.assertEqual(find_nvcc(), str(tools[0]))
            os.environ["CUDA_PATH"] = str(tools[1].parents[1])
            self.assertEqual(require_nvcc(), str(tools[1]))
            os.environ["CUDA_HOME"] = str(tools[2].parents[1])
            self.assertEqual(require_nvcc(), str(tools[2]))

    def test_missing_compiler(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, {"PATH": folder}, clear=True):
            self.assertIsNone(find_nvcc())
            with self.assertRaisesRegex(RuntimeError, "CUDA_HOME"):
                require_nvcc()

    def test_packaged_resources(self):
        for name in (
            "nlo_batch/kernels.cu",
            "nlo_batch/independent.cu",
            "nlo_batch/data/bk_settings.json",
            "nlo_batch/data/kinematics.json",
            "nlo_batch/data/r.npy",
            "nlo_torch/custom_kernels/bk/k1/kernel.cu",
            "nlo_torch/custom_kernels/dis/coupling.cuh",
            "nlo_torch/custom_kernels/dis/i2_i3/kernel.cu",
        ):
            with self.subTest(resource=name):
                self.assertTrue((HERE.parent / name).is_file())

    def test_launch_from_another_directory(self):
        with TemporaryDirectory(prefix="batch test ") as folder:
            # A stray module in either search location must not replace the bundled solver.
            other = Path(folder) / "nlo_batch"
            other.mkdir()
            (other / "__init__.py").write_text("raise ImportError('wrong source tree')\n")
            env = dict(os.environ, NLO_PYTHON=sys.executable, PYTHONPATH=folder)
            env.pop("PYTHONSAFEPATH", None)
            subprocess.run(
                [ROOT / "run.sh", "export", ROOT / "examples/expected_3.npz", "output.csv"],
                cwd=folder,
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            with (Path(folder) / "output.csv").open(newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 3 * 438)
