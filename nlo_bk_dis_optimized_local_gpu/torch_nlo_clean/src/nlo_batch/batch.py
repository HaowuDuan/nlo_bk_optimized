"""FP64 batched solver for this project's corrected NLO BK configuration."""

import ctypes as ct
from functools import lru_cache
from .config import gpu, init_shared, SEED
from nlo_torch.bk import evolution as ev
from nlo_torch.numerics.interpolation import LogLogSpline
from nlo_torch.coupling import ACTIVE_NF_SCALES
from dataclasses import replace
import torch, math
import numpy as np
from nlo_torch.custom_kernels.bk.k1.extension import _native_rule
from nlo_torch.coupling import bk_alpha_s
from .build import build


@lru_cache
def library():
    lib = ct.CDLL(str(build()))
    for name, spec in [
        ("make_k1", "i" + "p" * 9),
        ("make_shift", "idpp"),
        ("stage", "i" + "p" * 9),
        ("nlo", "iii" + "p" * 8),
    ]:
        func = getattr(lib, name)
        func.argtypes = [{"p": ct.c_void_p, "i": ct.c_int, "d": ct.c_double}[x] for x in "p" + spec]
        func.restype = ct.c_int
    return lib


def call(fn, *args):
    stream = torch.cuda.current_stream()
    values = []
    for p in args:
        if isinstance(p, torch.Tensor):
            if (
                p.device != stream.device
                or not p.is_contiguous()
                or p.dtype not in (torch.float64, torch.int32)
            ):
                raise ValueError("expected a contiguous CUDA array on the active device")
            p = p.data_ptr()
        values.append(p)
    error = fn(stream.cuda_stream, *values)
    if error:
        raise RuntimeError(f"{fn.__name__}: CUDA error {error}")


def coupling_table(nc):
    # 8 Gauss-Chebyshev nodes in each interval of width 1/32 in log Q.
    def exact(u):
        return (nc * bk_alpha_s(torch.exp(-u), C2=0.25, NF=4, active_nf=True)) ** 2 / (
            8 * math.pi**4
        )

    grid = torch.arange(2048, dtype=torch.float64, device="cuda")[:, None]
    nodes = 0.5 * np.cos(np.pi * (np.arange(8) + 0.5) / 8)
    inv = gpu(np.linalg.inv(np.vander(nodes, 8, increasing=True)).T.copy())
    coeff = (exact((grid + 0.5 + gpu(nodes)) / 32 - 16) @ inv).contiguous()
    test = torch.linspace(-0.5, 0.5, 33, device="cuda", dtype=torch.float64)
    pred = coeff @ torch.stack([test**i for i in range(8)])
    rel = float((pred / exact((grid + 0.5 + test) / 32 - 16) - 1).abs().max())
    if rel > 5.0e-13:
        raise ArithmeticError(f"coupling error {rel}")
    return coeff, rel


def alloc(*s, dtype=torch.float64):
    return torch.empty(s, device="cuda", dtype=dtype)


def check_config(cfg, r):
    if not (
        cfg.NF == 4
        and cfg.ACTIVE_NF
        and cfg.NC == 3
        and cfg.RPOINTS == 570
        and cfg.K1_FIXED
        and cfg.SYMMETRIZE_Z_Z2_INTEGRATION
        and cfg.FORCE_POSITIVE_N
        and cfg.INTMETHOD_NLO.name == "SHARED_SOBOL"
        and not cfg.SHARED_ALL_PLACEMENTS
        and cfg.RC_NLO.name == "SMALLEST_NLO"
        and cfg.RC_LO.name == "BALITSKY_LO"
        and cfg.RESUM_RC.name == "RESUM_RC_SMALLEST"
        and not cfg.KINEMATICAL_CONSTRAINT
        and cfg.Order.name == "NLO_RESUM_DLOG_SLOG"
        and not cfg.EULER_METHOD
        and r.dtype == torch.float64
        and r.is_cuda
        and r.is_contiguous()
        and torch.equal(r, ev._r_grid(cfg, device="cuda", dtype=torch.float64))
    ):
        raise ValueError("only the native 571-point smooth active-NF setup is supported")


class Geometry:
    """One importance map trained on the first curve at each new integer Y."""

    def __init__(self, cfg, r, n0, c20, seed=SEED):
        check_config(cfg, r)
        self.cfg = replace(cfg, C2=float(c20))
        self.state = init_shared(r, n0, self.cfg, seed)
        self.r, self.g = r, r.log()
        self.table, self.coupling_error = coupling_table(cfg.NC)
        self.epochs = {}
        self.set_epoch(0, n0)

    def set_epoch(self, epoch, n0):
        if epoch in self.epochs:
            prepared = self.state._prepare(
                self.state.points, self.epochs[epoch], self.r[1:], self.cfg
            )
        else:
            self.state.set_epoch(float(epoch))
            if self.state.trained_epoch != epoch:
                self.state.ensure_grid(
                    self.r[1:], self.r, LogLogSpline(self.r, (1 - n0).clamp(0, 1)), self.cfg
                )
            self.epochs[epoch] = self.state.edges.clone()
            prepared = self.state.prepared
        m = self.cfg.MCINTPOINTS
        if prepared.shape != (1, m, 12) or prepared.dtype != torch.float64:
            raise ValueError("unexpected shared kernel geometry")
        self.geo = prepared[0].T.contiguous()
        self.offset = alloc(5, m, dtype=torch.int32)
        call(library().make_shift, m, float((self.g[-1] - self.g[0]) / 570), self.geo, self.offset)
        self.epoch = epoch
        self.min_logr = float(self.g[0] + self.geo[5].min())
        self.max_logr = float(self.g[-1] + self.geo[5].max())


class Pack:
    """A bounded block of initial conditions with distinct C², same sampled geometry."""

    def __init__(self, shared, c2, group=2, private=None):
        self.geom = shared
        self.private = private
        if private is not None:
            if len(private) != len(c2) or any(
                x.cfg != replace(shared.cfg, C2=float(c)) for x, c in zip(private, c2)
            ):
                raise ValueError("invalid per-trajectory grid list")
        cfg = shared.cfg
        self.config = cfg
        self.lib = library()
        self.g = shared.g
        self.group = group
        self.b = b = len(c2)
        self.c2 = gpu(c2).contiguous()
        if not (
            1 <= b <= 16 and self.c2.shape == (b,) and (self.c2 > 0).all() and group in [1, 2, 4]
        ):
            raise ValueError("expected 1 to 16 positive C² values and group 1, 2 or 4")
        self.logc = 0.5 * (4 * self.c2).log()
        self.logrange = (float(self.logc.min()), float(self.logc.max()))
        self.m = m = cfg.MCINTPOINTS
        self.coeff = alloc(b, 2, 572, 4)
        self.vals = alloc(b, 570 * 9)
        self.wt = alloc(b, 570, 570 * 8 * 24)
        self.idx = alloc(570, 570 * 8 * 24, dtype=torch.int32)
        self.dx = alloc(*self.idx.shape)
        self.dy = alloc(570 * 8)
        self.k1 = alloc(b, 570)
        self.k2 = alloc(b, 570)
        self.part = alloc(b, 570, (m + 127) // 128)
        self.nodes = torch.cat(_native_rule(self.g.device, 8, 24))
        self.phys = gpu([cfg.NC, cfg.NF, cfg.KSUB, *ACTIVE_NF_SCALES])
        call(
            self.lib.make_k1,
            b,
            shared.r,
            self.g,
            self.nodes,
            self.phys,
            self.c2,
            self.wt,
            self.idx,
            self.dx,
            self.dy,
        )

    def stage(self, n):
        if n.shape != (self.b, 571) or n.dtype != torch.float64:
            raise ValueError("N must have shape (batch,571) in FP64")
        call(
            self.lib.stage,
            self.b,
            self.g,
            n,
            self.coeff,
            self.vals,
            self.wt,
            self.idx,
            self.dx,
            self.dy,
            self.k1,
        )

    def nlo(self):
        if self.private is not None:
            for i, a in enumerate(self.private):
                self._nlo(a, i, i + 1)
        else:
            self._nlo(self.geom, 0, self.b)

    def _nlo(self, a, begin, end):
        if self.logrange[0] - a.max_logr <= -16 or self.logrange[1] - a.min_logr >= 48:
            raise ValueError("coupling table does not cover these parameters")
        call(
            self.lib.nlo,
            end - begin,
            self.m,
            1 if self.private else self.group,
            self.g,
            self.coeff[begin:end],
            a.geo,
            a.offset,
            self.logc[begin:end],
            a.table,
            self.part[begin:end],
            self.k2[begin:end],
        )

    def rhs(self, n):
        self.stage(n)
        self.nlo()
        return torch.nn.functional.pad(self.k1 + self.k2, (1, 0))

    only_active = False

    def solve(self, n, end, observer=None):
        """Independent accept/reject and step size for each row. Stop at each output."""
        cfg = self.config
        if end <= 0 or not math.isfinite(end) or not torch.isfinite(n).all():
            raise ValueError("invalid end time or input")
        t = 0.0
        h = n.new_full((self.b, 1), cfg.DE_SOLVER_STEP)
        hist = [n]
        ys = [t]
        self.calls = 0
        self.row_calls = [0] * self.b
        self.steps = []
        while t < end - 1.0e-12 * max(1.0, end):
            epoch = math.floor(t + 1.0e-10)
            for i, a in enumerate(self.private or [self.geom]):
                if a.epoch != epoch:
                    a.set_epoch(epoch, n[i])
            target = min(t + cfg.DE_SOLVER_STEP, end)
            if abs(epoch + 1 - target) > 8 * torch.finfo(n.dtype).eps * max(1.0, target):
                target = min(target, epoch + 1.0)
            y = n.new_full(h.shape, t)
            accepted = torch.zeros_like(y)
            rejected = torch.zeros_like(y)
            first = None
            active = list(range(self.b))
            refresh = active
            while True:
                alive = y < target
                step = torch.minimum(h, target - y)
                half = 0.5 * step
                if self.only_active:
                    # A rejected row retains its derivative at the unchanged starting point.
                    if refresh:
                        first = self.selected_rhs(n, refresh, first)
                        self.calls += 1
                    rhs = lambda state: self.selected_rhs(state, active)
                else:
                    if first is None:
                        first = self.rhs(n)
                        self.calls += 1
                    rhs = self.rhs
                full = n + step * rhs(n + half * first)
                middle = n + half * rhs(n + 0.5 * half * first)
                fine = middle + half * rhs(middle + 0.5 * half * rhs(middle))
                self.calls += 4
                tol = cfg.DE_SOLVER_ABSERR + cfg.DE_SOLVER_RELERR * fine.abs()
                error = ((fine - full).abs() / 3 / tol).amax(1, keepdim=True)
                ok = (error <= 1) & alive
                n = torch.where(ok, fine, n)
                y = torch.where(ok, y + step, y)
                factor = (0.9 * error.pow(-1.0 / 3)).clamp(0.1, 5.0)
                h = torch.where(alive, step * factor, h)
                accepted += ok
                rejected += alive & ~ok
                if (
                    not torch.isfinite(error).all()
                    or (h <= torch.finfo(n.dtype).eps * y.abs().clamp_min(1.0)).any()
                ):
                    raise FloatingPointError("invalid derivative or adaptive step underflow")
                if (y >= target).all():
                    break
                if self.only_active:
                    flags = (
                        ((y < target).to(torch.int8) * (1 + ok.to(torch.int8))).flatten().tolist()
                    )
                    active = [i for i, v in enumerate(flags) if v]
                    refresh = [i for i, v in enumerate(flags) if v == 2]
                elif ok.any():
                    first = None
            n = n.clamp(0.0, 1.0)
            t = target
            hist.append(n)
            ys.append(t)
            self.steps.append((accepted.flatten().tolist(), rejected.flatten().tolist()))
            if observer:
                observer(t, n, self.calls)
        if not self.only_active:
            self.row_calls = [self.calls] * self.b
        return np.array(ys), torch.stack(hist, 1)
