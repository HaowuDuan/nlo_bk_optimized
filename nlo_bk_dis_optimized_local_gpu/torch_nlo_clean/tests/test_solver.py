"""Independent analytic tests for the embedded scheme and row masking."""

import unittest
from types import SimpleNamespace

import torch

from nlo_batch.embedded import solve, trial

torch.set_num_threads(1)


class Row:
    epoch = 0

    def set_epoch(self, e, values):
        self.epoch = e


class Decay:
    only_active = True
    config = SimpleNamespace(
        DE_SOLVER_STEP=0.2, DE_SOLVER_ABSERR=1.0e-6, DE_SOLVER_RELERR=1.0e-4, FORCE_POSITIVE_N=True
    )

    def __init__(self, rates):
        self.rates = torch.tensor(rates, dtype=torch.double).view(-1, 1)
        self.b = len(rates)
        self.private = [Row() for _ in rates]

    def selected_rhs(self, n, rows, out=None):
        if out is None:
            out = torch.zeros_like(n)
        out[rows] = -self.rates[rows] * n[rows]
        for i in rows:
            self.row_calls[i] += 1
        return out

    def run(self):
        y, z = solve(self, torch.full_like(self.rates, 0.8), 2.0)
        counts = torch.tensor(self.steps).sum(0)
        assert (torch.tensor(self.row_calls) == 3 * counts[0] + 2 * counts[1]).all()
        assert all(g.epoch == 1 for g in self.private)
        return y, z


def test():
    # One-step error is O(h^4) for the accepted solution and O(h^3) for the difference.
    n = torch.ones((1, 1), dtype=torch.double)

    def local(h):
        estimate, defect = trial(n, h, -n, lambda x: -x)
        exact = torch.exp(-h * n)
        torch.testing.assert_close(
            estimate - defect, n - h * (n - h * n / 2), rtol=1.0e-14, atol=1.0e-16
        )
        return abs(float(estimate - exact)), abs(float(defect))

    c, d = local(0.05)
    a, b = local(0.025)
    assert 15.8 < c / a < 16.2 and abs(d / b - 8.0) < 1.0e-10
    rates = [0.0, 0.5, 5.0]
    group = Decay(rates)
    y, z = group.run()
    for i, rate in enumerate(rates):
        single = Decay([rate])
        yy, zz = single.run()
        torch.testing.assert_close(z[i], zz[0], rtol=0.0, atol=0.0)
        assert group.row_calls[i] == single.row_calls[0]
    peak = float(abs(z[:, :, 0] - 0.8 * torch.exp(-group.rates * torch.from_numpy(y))).max())
    assert peak < 5.0e-5 and torch.tensor(group.steps)[:, 1, :].sum() > 0
    record = dict(
        step_error_ratio=c / a,
        defect_ratio=d / b,
        batched_equals_single=True,
        peak_abs_error=peak,
        row_calls=group.row_calls,
        reject_count=int(torch.tensor(group.steps)[:, 1, :].sum()),
    )
    print(record)


class Solver(unittest.TestCase):
    def test_order_rejections_and_batch(self):
        test()


if __name__ == "__main__":
    test()
