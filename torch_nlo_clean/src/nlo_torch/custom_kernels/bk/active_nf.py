"""Host-side configuration of the active-flavour coupling in the BK CUDA kernels."""

from __future__ import annotations

import torch

from nlo_torch.bk.config import BKConfig
from nlo_torch.coupling import ACTIVE_NF_LAMBDAS, ACTIVE_NF_MASSES

_configured: dict[tuple[int, int], tuple] = {}


def configure_active_nf(extension, config: BKConfig):
    """Upload the active-nf constants of ``config`` to ``extension`` when they change."""

    arguments = (
        bool(config.ACTIVE_NF),
        *ACTIVE_NF_MASSES,
        float(config.NF_WIDTH),
        *ACTIVE_NF_LAMBDAS,
        float(config.NC),
    )
    key = (id(extension), torch.cuda.current_device())
    if _configured.get(key) != arguments:
        extension.set_active_nf(*arguments)
        _configured[key] = arguments
    return extension


__all__ = ["configure_active_nf"]
