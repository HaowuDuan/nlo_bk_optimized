"""Configuration and grids for the x0 = 1 calculation."""

import time, json
from .runtime import HERE
import torch
from nlo_torch.bk import config as conf
from nlo_torch.bk.shared import SharedNLOState
from nlo_torch.numerics.interpolation import LogLogSpline

torch.set_num_threads(1)
SEED = 7

gpu = lambda x: torch.as_tensor(x, device="cuda", dtype=torch.double)


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def settings(mc=500000):
    cfg = json.loads((HERE / "data/bk_settings.json").read_text())
    cfg.update(MCINTPOINTS=mc, SHARED_WINDOW=tuple(cfg["SHARED_WINDOW"]))
    for key, cls in dict(
        RC_LO=conf.RunningCouplingLO,
        RC_NLO=conf.RunningCouplingNLO,
        RESUM_RC=conf.ResummationCoupling,
        Order=conf.BKOrder,
        INTMETHOD_NLO=conf.IntegrationMethod,
    ).items():
        cfg[key] = cls[cfg[key]]
    return conf.BKConfig(**cfg)


def init_shared(r, n, cfg, seed=SEED):
    state = SharedNLOState(seed=seed)
    state.set_epoch(0.0)
    state.ensure_grid(r[1:], r, LogLogSpline(r, 1 - n), cfg)
    return state
