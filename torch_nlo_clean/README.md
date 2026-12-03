# Dipole 的 GPU 演化、傅里叶变换与 DIS

输入一个 dipole 的 `r, N(r)` 表，使用优化后的 NLO BK CUDA 内核演化，再计算所有输出 Y 切片的带符号傅里叶–贝塞尔变换。DIS 模块使用相对快度，可直接读取演化结果计算截面和结构函数。历史 benchmark 已移除。

## 直接运行

```bash
cd /home/a/xie/nlobk_test/torch_nlo_clean
./run_dipole.sh --ic-data /path/to/dipole.dat --C2 1 \
  --maxy 10 --step 0.2 --mcintpoints 100000 --out results/my_dipole
```

`--C2` 必须明确指定，使用该 dipole 对应的耦合尺度。默认在 CUDA 上运行；`--device cpu` 可用于小规模检查。

输入至少 10 个点，r 以 GeV^-1 为单位，严格递增且大于零，N 为有限的 [0,1] 数值。支持空格、制表符和逗号分隔，以及可选的 `r,N` 表头和 `#` 注释：

```text
# r [GeV^-1]   N(r)
1.000000e-05   2.500000e-12
1.100000e-05   3.025000e-12
...
```

任意解析函数、网络或 `../random_dipole.py` 生成的 dipole，采样后写成这两列即可使用；无需 seed52 的拟合文件。

默认沿用输入表的 r 范围和平均对数密度。可用 `--minr`、`--maxr`、`--rpoints` 指定演化网格，其中 `rpoints` 是区间数，实际节点数为它加一。输入节点不要求对数均匀，演化会插值到对数网格。表格之外沿用原求解器边界：小 r 取 N=0，大 r 取 N=1。

## 输出

输出目录包含：

| 文件 | 内容 |
|---|---|
| `evolution.npz` | 精确数组 `r`、`y`、`N[y,r]` 和 `x0` |
| `evolution.dat` | 可由原 BK 工具读取的完整演化表 |
| `N_r.csv` | 第一列 r，其余各列是不同 Y 的 N(r,Y) |
| `fourier.csv` | 第一列 k，其余各列是不同 Y 的傅里叶谱，保留负值 |
| `metadata.json` | 输入哈希、物理与积分配置、随机种子、GPU、耗时和傅里叶参数 |

`--step` 控制输出 Y 间隔；内部保留原有的自适应 RK2。输出包含 Y=0 和最后的 `--maxy`。

## 物理与积分选项

默认采用完整 `NLO_RESUM_DLOG_SLOG`、FP64 状态、原生 CUDA K1、共享 Sobol K2/Kf 和 pooled importance grid。以下独立选项均保留优化路径：

```bash
./run_dipole.sh --ic-data /path/to/dipole.dat --C2 1 \
  --nf 4 --active-nf --rc-lo parent --rc-nlo parent --resum-rc parent \
  --seed 7 --maxy 10 --out results/all_parent
```

默认 `nf=3`、不开启 active flavors，LO 为 Balitsky，NLO 与 resummation 为 smallest。`--seed` 是积分随机种子，默认 7。`--mcintpoints` 默认 100000；应结合网格和步长进行收敛检查。

## 实测耗时与步进修复

2026-11-12 在 RTX 5080 上，seed 7 的 eps1em3 dipole 使用 50 万 Sobol 点、571 个 r 节点、Y=0..10 共 51 个切片、4001 个 k 点：演化 170.67 秒，傅里叶 18.44 秒，含输出共 189.43 秒。CUDA 内核已编译缓存。

本副本修复了输出 Y 略高于整数边界时产生浮点残步的问题。原逻辑会将下一步步长缩到约 1e-15，再通过大量小步恢复；现按 FP64 浮点精度对齐边界。物理参数和积分误差容限沿用原设置，内部步长序列随之改变。该算例相对原轨迹的 N 最大绝对差为 4.00e-5，傅里叶最大相对差为 0.871%（接近 k=100 GeV），Y=10 最大相对差为 0.118%。

详见 [计时与数值对比](results/seed7_eps1em3_500k_boundary_fix_20261112_171335/comparison.txt)。

## 傅里叶变换

计算

```text
S_tilde(k,Y) = 2*pi * integral_0^rmax r dr J0(k*r) [1-N(r,Y)]
```

默认 k 为 0.01–100 GeV 的 401 个对数节点，可用 `--kmin`、`--kmax`、`--kpoints` 修改。傅里叶积分在 CPU 上执行，使用 ln N–ln r 的五次插值和 Filon moments；同一组矩同时用于所有 Y 切片。`--panels` 默认 8192。r 上限应覆盖接近 N=1 的尾部；有限 r 范围和插值分辨率会影响高 k 结果。

`--fourier-skip-boundary` 可在傅里叶插值时排除演化中固定的最小 r 节点，用于与采用此处理的历史结果对齐。积分仍从 0 开始，并从第一个保留节点作小 r 外推；完整演化表保留所有节点。

仅对已有演化表或初值做变换，可使用：

```bash
# 单独变换，无需重新演化：
source activate_env.sh
python tools/momentum.py results/my_dipole/evolution.npz \
  --out results/my_dipole/fourier_only --no-plot

# 只选择 Y=10；省略 --no-plot 可另存 PNG/PDF（需要 matplotlib）
python tools/momentum.py results/my_dipole/evolution.npz:10 \
  --out results/my_dipole/Y10
```

## Python 接口

```python
import numpy as np
import torch
from nlo_torch import BKConfig, ICDataFile, fourier_bessel, solve_bk

initial = ICDataFile("dipole.dat", device="cuda", dtype=torch.float64)
config = BKConfig(MINR=initial.min_r, MAXR=initial.max_r,
                  RPOINTS=500, C2=1, MCINTPOINTS=100000)
table = solve_bk(initial, 10, config, device="cuda", seed=7)
k = np.geomspace(0.01, 100, 401)
spectrum = fourier_bessel(table.r.cpu().numpy(), table.N.cpu().numpy(), k)
# spectrum.shape == (len(table.y), len(k))
```

## DIS 相对快度

本目录的 DIS Python 路径和 CUDA 内核均使用相对快度。`BKDipole` 直接使用演化表中的 `table.y`，`X0()` 返回该表的 `x0`：

```text
LO:          Y = ln(x0/xBj)
NLO dipole:  Y = ln(x0/X)          # X 沿用所选重夸克方案
NLO qqg:     Y = ln(x0*W²*z2/Q0²)
```

Y<0 时使用初始 dipole；qqg 的运动学下限 `z2 >= Q0²/W²` 保持不变。直接调用 `dipole_amplitude(r, Y)` 或 `initialize_interpolation(Y)` 时也应传入相对 Y，旧的绝对快度参数需要减去 `ln(1/x0)`。

`GBW.Qs0sqr` 定义为 x=x0、Y=0 时的尺度。旧版 GBW 在 x0≠1 时的归一化不同，沿用旧参数可能改变结果。

DIS 的 `SMOOTH` 耦合在配置 `nf>=3` 时使用 CPU 参考代码相同的 active nf：`mu²=4*C2/r²`，在 `mu=1.4` 和 `4.18 GeV` 处切换 3、4、5 味，并匹配对应 Lambda。归一化为 `alpha_s(91.2 GeV)=0.118`、红外极限 0.7。Python 和融合 CUDA 路径使用同一公式；命令行 `--nf 4` 即启用这个方案。

这里采用 CPU 的阈值切换规则；BK 演化的 `--active-nf` 仍沿用其原有的平滑过渡规则。配置 `nf<3` 或选择 `FREEZE` 时沿用 CPU 对应的原公式。

以相同 CPU 输入表复算 4 个点，早期 GPU 路径每点 1.20–2.78 秒，约化截面相对历史 CPU 表的偏差为 0.34%–5.02%。这些偏差不能直接视为 GPU 对精确解的误差；详见 [active nf 历史对比记录](results/dis_cpu_gpu_active_nf_20261112/comparison.txt)。

计算 BK 演化表的 DIS 时可加 `--accurate --mcintpoints 10000000` 启用高精度模式。它对 z、r 作保留完整积分域的变量变换，并用训练后冻结的重要性网格和 8 组独立扰乱的 Sobol 序列共同估计 qqg 的 I1/I2/I3；误差包含三项的相关性。UV 相消项用 FP64 计算，内部求积默认提高到 128 阶。Python 接口使用 `DISConfig(cuda_accurate=True, maxeval=10000000)`。

高精度模式的 LO/dipole 确定性求积至少使用 128 点/维。`--cuda-nested-points` 可显式调整内部求积阶数做收敛检查。`maxeval` 包括每个夸克 qqg 联合估计的训练和两端点采样；实际采样数取满足预算的二次幂。报告的统计误差仍需结合内部求积阶数及独立随机种子检查，不能将旧的有限统计 CPU 结果当作精确值。

2026-11-12 对此前偏差最大的 NC 点（Q²=45、x=0.00059）分项核对发现，主要差异来自原 CPU 二维 Cuhre 积分的端点收敛：轻夸克 T0 的原始积分为 0.01449202036，对同一函数作精确端点变换后为 0.01505901673，与 GPU FP64 高阶求积一致。仅重算 CPU 的二维项、复用已复核的其余 CPU 项后，1000 万高精度 GPU 的 sigma_r 偏差为 0.010%（seed=52）和 0.131%（seed=552）。这只验证了该点，不能作为任意输入的精度保证。完整原始数据及重建方法见 [分项核对报告](results/dis_accuracy_optimization_20261112/sector_audit/comparison.txt)。

使用本目录的运行入口，无需重新演化：

```bash
source activate_env.sh
python tools/nlodis.py --help
```

`--datafile` 可指定 `results/my_dipole/evolution.npz` 或 `.dat`，GPU 计算指定 `--device cuda`。`--C2`、`--charm-mass`、`--proton-area` 和 `--rc-scheme` 必须明确设置，并与物理参数保持一致。Python 接口提供 `F2`、`FL`、`FT`、`DISConfig` 等。

## 环境

本机的 `run_dipole.sh` 优先使用 `NLOBK_PYTHON` 指定的 Python，其次使用本目录 `.venv`，再使用原项目已有的 `.venv`。`activate_env.sh` 同样优先使用本目录环境，否则复用原项目环境。运行时使用本副本的源码和 CUDA 编译缓存。首次使用会编译内核，因此首轮耗时包含编译时间。

独立部署需要 Python 3.12/3.13、CUDA 版 PyTorch、与其匹配的 CUDA toolkit / nvcc：

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e '.[dev,plots]'
source activate_env.sh
```

安装时应根据 GPU 驱动选择相匹配的 CUDA 版 PyTorch。`activate_env.sh` 默认 CUDA 路径为 `/usr/local/cuda-13.0`。

安装后也可直接运行 `nlo-dipole`（演化并变换）、`nlo-bk`（只演化）、`nlo-momentum`（只变换）和 `nlo-dis`（DIS）。用 `./run_dipole.sh --help` 查看全部演化与傅里叶选项。
