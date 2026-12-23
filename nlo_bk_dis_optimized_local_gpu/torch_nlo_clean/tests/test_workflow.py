"""CPU-only validation of physical inputs, restart guards and projections."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nlo_batch import pipeline
from nlo_batch.config import settings
from nlo_batch.dipole import initial
from nlo_batch.evolve import plan
from nlo_batch.export import export
from nlo_batch.physics import build_dis_config
from nlo_batch.run_shared_dis import checked_input, project
from nlo_batch.runtime import HERE, fingerprint
from nlo_batch.spectrum import roots

EX = Path(__file__).resolve().parents[1] / "examples"


class Workflow(unittest.TestCase):
    def test_native_and_table(self):
        r, n, c, ids = pipeline.inputs(EX / "initial_3.npz")
        rr, nn, kind = initial(EX / "dipole_3146.dat")
        self.assertEqual(kind, "native")
        np.testing.assert_array_equal(rr, r)
        np.testing.assert_array_equal(nn, n[0])
        self.assertEqual(ids.tolist(), [3146, 3156, 3154])

    def test_reject_wrong_grid_or_physics(self):
        r, n, c, ids = pipeline.inputs(EX / "initial_6.npz")
        self.assertEqual(n.shape, (6, 571))
        with TemporaryDirectory() as d:
            f = Path(d) / "input.npz"
            for invalid in [
                dict(x0=0.01),
                dict(C2=-c),
                dict(N1=n[:, :500]),
                dict(r=r * 1.1),
                dict(N1=n * np.nan),
            ]:
                item = dict(x0=1.0, r=r, N1=n, C2=c, run_ids=ids)
                item.update(invalid)
                np.savez(f, **item)
                with self.assertRaises(ValueError):
                    pipeline.inputs(f)

    def test_settings(self):
        cfg = settings()
        self.assertEqual((cfg.RPOINTS + 1, cfg.MCINTPOINTS, cfg.DE_SOLVER_STEP), (571, 500000, 0.2))
        self.assertEqual((cfg.DE_SOLVER_ABSERR, cfg.DE_SOLVER_RELERR), (1.0e-6, 1.0e-4))
        self.assertEqual(build_dis_config().rc_scheme.name, "SMALLEST")
        self.assertEqual(plan("auto", "individual", 3, 500000, 14 * 2**30), ("cached", 3))
        self.assertEqual(plan("auto", "individual", 3, 500000, 3 * 2**30)[0], "compact")
        self.assertEqual(len(fingerprint()), 64)

    def test_refuse_mismatched_restart(self):
        with TemporaryDirectory() as d:
            pipeline.write(Path(d) / "manifest.json", method="rk2")
            with self.assertRaisesRegex(ValueError, "different input"):
                pipeline.run(EX / "initial_3.npz", Path(d), 32, 3)

    def test_dis_and_csv(self):
        table = json.loads((HERE / "data/kinematics.json").read_text())
        self.assertEqual([q["theory_index"] for q in table["points"]], list(range(330)))
        self.assertEqual([q["column_index"] for q in table["rows"]], list(range(438)))
        with np.load(EX / "expected_3.npz") as z:
            pred = project(np.stack([z["FT"], z["FL"]], axis=-1), table["rows"])
            np.testing.assert_allclose(pred, z["unit"], rtol=1e-13, atol=1e-15)
            with TemporaryDirectory() as d:
                src = Path(d) / "bk.npz"
                np.savez(src, x0=1.0, **dict(z))
                n, c = checked_input(src)
                self.assertEqual(n.shape, (3, 61, 571))
                dest = Path(d) / "columns.csv"
                export(EX / "expected_3.npz", dest)
                self.assertEqual(len(dest.read_text().splitlines()), 1315)

    def test_pair_roots(self):
        k = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        q = np.array([-0.1, 0.0, 0.1, 0.1, -0.1])
        np.testing.assert_allclose(roots(k, q, 1.0e-9), [2.0, 4.5])
