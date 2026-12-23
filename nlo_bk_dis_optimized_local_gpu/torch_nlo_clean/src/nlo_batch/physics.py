def build_dis_config():
    from nlo_torch.dis.config import (
        DISConfig,
        DISOrder,
        HeavyQuarkX,
        NcScheme,
        Quark,
        QuarkType,
        RunningCouplingIRScheme,
        RunningCouplingScheme,
    )

    return DISConfig(
        order=DISOrder.NLO,
        nc_scheme=NcScheme.FiniteNC,
        rc_scheme=RunningCouplingScheme.SMALLEST,
        rc_ir_scheme=RunningCouplingIRScheme.SMOOTH,
        heavy_quark_x_scheme=HeavyQuarkX.MassIndependentX,
        C2_alpha=1,
        nf_alphas=4,
        maxr=50,
        transverse_area=0.5,
        maxeval=2_000_000,
        epsrel=0.001,
        cuda_accurate=True,
        cuda_nested_points=128,
        quarks=(Quark(QuarkType.LIGHT, 0.005), Quark(QuarkType.C, 1.4)),
    )
