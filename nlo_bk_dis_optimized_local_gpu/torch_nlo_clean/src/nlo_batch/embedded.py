"""Adaptive FP64 Kutta RK2(3) with per-row step control, for ActivePack."""

import math
import numpy as np
import torch


def trial(n, h, k1, rhs):
    """Embed explicit midpoint in Kutta's three-stage third-order rule."""
    k2 = rhs(n + (0.5 * h) * k1)
    k3 = rhs(n + h * (2.0 * k2 - k1))
    high = n + (h / 6.0) * (k1 + 4.0 * k2 + k3)
    # high - (n + h*k2). Avoid subtracting two nearly equal solutions.
    err = (h / 6.0) * ((k1 - k2) + (k3 - k2))
    return high, err


def solve(self, initial, end, observer=None):
    cfg = self.config
    if not (self.only_active and cfg.FORCE_POSITIVE_N and end > 0 and math.isfinite(end)):
        raise ValueError("Expected positive end rapidity, independent cached solver")
    n = initial
    if n.dtype != torch.float64 or not torch.isfinite(n).all():
        raise ValueError("Expected finite FP64 initial data")
    t, ys, hist = 0.0, [0.0], [n]
    h = n.new_full((self.b, 1), cfg.DE_SOLVER_STEP)
    self.calls, self.row_calls, self.steps = 0, [0] * self.b, []
    while t < end - 1.0e-12 * max(1.0, end):
        epoch = math.floor(t + 1.0e-10)
        for i, geom in enumerate(self.private):
            if geom.epoch != epoch:
                geom.set_epoch(epoch, n[i])
        target = min(t + cfg.DE_SOLVER_STEP, end)
        if abs(epoch + 1 - target) > 8 * torch.finfo(n.dtype).eps * max(1.0, target):
            target = min(target, epoch + 1.0)
        y = n.new_full(h.shape, t)
        accepted = torch.zeros_like(y)
        rejected = torch.zeros_like(y)
        active = refresh = list(range(self.b))
        first = None
        while True:
            alive = y < target
            step = torch.minimum(h, target - y)
            if refresh:
                first = self.selected_rhs(n, refresh, first)
                self.calls += 1
            high, delta = trial(n, step, first, lambda v: self.selected_rhs(v, active))
            self.calls += 2
            scale = cfg.DE_SOLVER_ABSERR + cfg.DE_SOLVER_RELERR * high.abs()
            error = (delta.abs() / scale).amax(1, keepdim=True)
            ok = alive & (error <= 1.0)
            accepted += ok
            rejected += alive & ~ok
            n = torch.where(ok, high, n)
            y = torch.where(ok, y + step, y)
            factor = (0.9 * error.pow(-1.0 / 3.0)).clamp(0.1, 5.0)
            h = torch.where(alive, step * factor, h)
            if (
                not torch.isfinite(error).all()
                or (h <= torch.finfo(n.dtype).eps * y.abs().clamp_min(1.0)).any()
            ):
                raise FloatingPointError("Nonfinite error or step underflow in embedded RK")
            if (y >= target).all():
                break
            flags = ((y < target).to(torch.int8) * (1 + ok.to(torch.int8))).flatten().tolist()
            active = [i for i, v in enumerate(flags) if v]
            # On rejection the RHS at the start point is unchanged.
            refresh = [i for i, v in enumerate(flags) if v == 2]
        n = n.clamp(0.0, 1.0)
        t = target
        hist.append(n)
        ys.append(t)
        self.steps.append((accepted.flatten().tolist(), rejected.flatten().tolist()))
        if observer:
            observer(t, n, self.calls)
    return np.array(ys), torch.stack(hist, 1)
