"""Input validation and an independent analytic check of the exported spectrum."""

import json

import numpy as np
import pytest

from nlo_torch.bk.initial_conditions import ICDataFile
from nlo_torch.cli.dipole import main
from nlo_torch.dipole.table import load_bk_table


@pytest.mark.parametrize("skip_boundary", (False, True))
def test_csv_dipole_workflow_matches_gaussian_transform(tmp_path, skip_boundary):
    r = np.geomspace(1e-4, 20, 401)
    initial = tmp_path / "input.csv"
    np.savetxt(
        initial,
        np.column_stack((r, -np.expm1(-r * r / 4))),
        delimiter=",",
        header="r,N",
        comments="",
    )
    output = tmp_path / "output"
    assert (
        main(
            [
                "--ic-data",
                str(initial),
                "--C2",
                "1",
                "--device",
                "cpu",
                "--maxy",
                "0",
                "--kmin",
                "0.1",
                "--kmax",
                "3",
                "--kpoints",
                "9",
                "--panels",
                "256",
                "--out",
                str(output),
            ]
            + (["--fourier-skip-boundary"] if skip_boundary else [])
        )
        == 0
    )
    data = np.loadtxt(output / "fourier.csv", delimiter=",", skiprows=1)
    exact = 4 * np.pi * np.exp(-(data[:, 0] ** 2))
    np.testing.assert_allclose(data[:, 1], exact, rtol=3e-5, atol=1e-8)
    table = load_bk_table(output / "evolution.dat")
    with np.load(output / "evolution.npz") as arrays:
        np.testing.assert_allclose(arrays["N"], table.N.numpy(), rtol=2e-14)
        np.testing.assert_allclose(arrays["r"], r, rtol=1e-12)
        assert arrays["y"].tolist() == [0]
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["config"]["INTMETHOD_NLO"] == "SHARED_SOBOL"
    assert metadata["config"]["CUDA_FUSION"]
    assert metadata["fourier"]["negative_points_per_Y"] == [0]
    assert metadata["fourier"]["excluded_radial_indices"] == ([0] if skip_boundary else [])


@pytest.mark.parametrize("bad", ("nan", "-0.1", "1.1"))
def test_initial_file_rejects_invalid_amplitudes(tmp_path, bad):
    path = tmp_path / "invalid.dat"
    path.write_text("\n".join(f"{i + 1} {bad}" for i in range(10)))
    with pytest.raises(ValueError, match=r"in \[0,1\]"):
        ICDataFile(path)


def test_fourier_resolution_is_validated_before_opening_input():
    with pytest.raises(SystemExit) as error:
        main(["--ic-data", "does-not-exist.dat", "--C2", "1", "--device", "cpu", "--panels", "8"])
    assert error.value.code == 2
