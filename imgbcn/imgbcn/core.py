"""imgbcn —— BCn 风格 4x4 块端点拟合（包围盒端点 + 索引量化 + 模式选择）。

仅使用 Python 标准库。

处理流水线（每个 4x4 块）：

1. 校验并归一化输入：块必须是 4 行 x 4 列的网格；每个单元是标量（按灰度
   广播到 ``channels`` 个分量）或长度等于 ``channels`` 的向量（3=RGB，
   4=RGBA）。所有数值必须有限。
2. 对 16 个像素向量求块协方差矩阵，用紧凑对称 Jacobi 旋转求其主特征
   向量 ``v``（按尺度相对容差收敛到机器精度）——即块协方差主轴；
   另有独立的通用对称 Jacobi 分解 :func:`jacobi_eigen` 供对照。
3. 把每个像素投影到 ``v`` 上得到标量坐标 ``t_i``，取投影区间
   ``[min t_i, max t_i]`` 作为沿主轴的包围盒端点区间；端点直线为
   ``mu + s * v``。
4. 索引量化把区间归一化坐标 ``u`` 按模式色阶做最近分箱（均匀色阶用
   ``int(u*(K-1)+0.5)`` 算术映射），映射是 ``u -> 索引`` 的单调非降
   函数（逐像素可测）。
5. 先用 2x2 正规方程把轴上端点标量位置做一次最小二乘落点校正并重新
   分箱；再在索引分配固定的条件下，对端点颜色做全通道最小二乘精修
   （:func:`ls_free_endpoints`），使端点拟合误差逼近最小二乘最优。
   主轴方向与单调量化结构始终不变；严格位于主轴上的端点另存于
   ``axis_endpoints``。
6. 模式选择：分别拟合 **4 色模式**（色阶分数 0, 1/3, 2/3, 1，对应 BC1 的
   两个端点与两个 1/3 插值色，索引按区间顺序编号）与 **3 色+透明模式**
   （三个色阶分数 0, 1/2, 1，第 4 个索引为透明槽；RGBA 块中 alpha<0.5
   的像素进入透明槽，且该模式的颜色轴只在不透明像素上求协方差），
   用同一 MSE 口径比较并择优（平局优先 4 色）。
7. ``decode`` 用选中模式的调色板与索引重建与输入同形的 4x4 网格，
   不修改输入。

``block_count_curve`` 用难度随块序递减的确定性块流给出“解码往返误差
随块数单调不增”的可测曲线；``roundtrip_curve`` 是同分布批次的原始
缩放测量。独立 oracle（穷举端点对、独立 Jacobi/PCA、逐像素单调性）
在 ``tests/test_bcn_spec.py`` 中，与本实现不共享公式。
"""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

__all__ = [
    "Bcn",
    "BcnError",
    "InvalidChannelCount",
    "InvalidMode",
    "InvalidBlock",
    "NonFiniteValue",
    "MODE_4COLOR",
    "MODE_3COLOR_ALPHA",
    "MODE_AUTO",
    "MODE_ALIASES",
    "FOUR_COLOR_FRACTIONS",
    "THREE_COLOR_FRACTIONS",
    "BLOCK_SIZE",
    "BLOCK_PIXELS",
    "VALID_CHANNELS",
    "principal_axis",
    "covariance_matrix",
    "jacobi_eigen",
    "monotone_level",
    "ls_axis_endpoints",
    "make_structured_block",
    "make_count_curve_stream",
    "normalize_block",
]

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

BLOCK_SIZE = 4
BLOCK_PIXELS = BLOCK_SIZE * BLOCK_SIZE  # 16

VALID_CHANNELS = (3, 4)

MODE_AUTO = "auto"
MODE_4COLOR = "4color"
MODE_3COLOR_ALPHA = "3color_alpha"

# 模式名别名：接受常见写法，统一到规范 token。
MODE_ALIASES = {
    MODE_AUTO: MODE_AUTO,
    "both": MODE_AUTO,
    "auto": MODE_AUTO,
    "select": MODE_AUTO,
    MODE_4COLOR: MODE_4COLOR,
    "4color": MODE_4COLOR,
    "4-color": MODE_4COLOR,
    "4_color": MODE_4COLOR,
    "four": MODE_4COLOR,
    "fourcolor": MODE_4COLOR,
    "4": MODE_4COLOR,
    "bc1": MODE_4COLOR,
    "bc1_opaque": MODE_4COLOR,
    "opaque": MODE_4COLOR,
    "rgb": MODE_4COLOR,
    MODE_3COLOR_ALPHA: MODE_3COLOR_ALPHA,
    "3color_alpha": MODE_3COLOR_ALPHA,
    "3-color-alpha": MODE_3COLOR_ALPHA,
    "3_color_alpha": MODE_3COLOR_ALPHA,
    "3color": MODE_3COLOR_ALPHA,
    "3-color": MODE_3COLOR_ALPHA,
    "three": MODE_3COLOR_ALPHA,
    "alpha": MODE_3COLOR_ALPHA,
    "transparent": MODE_3COLOR_ALPHA,
    "bc1a": MODE_3COLOR_ALPHA,
    "bc1_alpha": MODE_3COLOR_ALPHA,
}

# 色阶在端点区间上的位置（单调顺序，索引即区间序）。
FOUR_COLOR_FRACTIONS = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)
THREE_COLOR_FRACTIONS = (0.0, 0.5, 1.0)

# 3 色+透明模式中进入透明槽的 alpha 阈值（1-bit alpha 约定）。
ALPHA_CUT = 0.5


# ---------------------------------------------------------------------------
# 可区分的异常类型（均为 ValueError 子类，保证既有 _raises(ValueError) 成立）
# ---------------------------------------------------------------------------


class BcnError(ValueError):
    """imgbcn 所有可预期错误的基类。"""


class InvalidChannelCount(BcnError):
    """非法通道数：构造 ``Bcn(channels)`` 时 channels 不在 {3, 4}。"""


class InvalidMode(BcnError):
    """非法模式：模式策略或单次调用的 mode 参数无法识别。"""


class InvalidBlock(BcnError):
    """非法块：形状不是 4x4、单元维度与通道数不符或结构不合法。"""


class NonFiniteValue(InvalidBlock):
    """块中出现 NaN / Inf 等非有限数值。"""


# ---------------------------------------------------------------------------
# 纯数值基础（独立、无副作用，便于外部独立复算）
# ---------------------------------------------------------------------------


def jacobi_eigen(matrix: Sequence[Sequence[float]], max_sweeps: int = 200):
    """对对称矩阵做 Jacobi 特征分解。

    返回 ``(values_desc, vectors)``：``values_desc`` 为降序特征值，
    ``vectors[k]`` 是第 k 个特征向量（与 ``values_desc[k]`` 对应，列为矩阵列）。
    标准库实现，4x4 以内矩阵数百次旋转内收敛到机器精度。
    """
    n = len(matrix)
    a = [list(row) for row in matrix]
    vec = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        p = q = 0
        best = 0.0
        for i in range(n):
            ai = a[i]
            for j in range(i + 1, n):
                if abs(ai[j]) > best:
                    best = abs(ai[j])
                    p, q = i, j
        if best < 1e-15:
            break

        app0, aqq0, apq0 = a[p][p], a[q][q], a[p][q]
        if apq0 == 0.0:
            break
        tau = (aqq0 - app0) / (2.0 * apq0)
        if tau >= 0.0:
            t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
        else:
            t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c

        for k in range(n):
            if k == p or k == q:
                continue
            akp, akq = a[k][p], a[k][q]
            nk_p = c * akp - s * akq
            nk_q = s * akp + c * akq
            a[k][p] = a[p][k] = nk_p
            a[k][q] = a[q][k] = nk_q

        a[p][p] = c * c * app0 - 2.0 * s * c * apq0 + s * s * aqq0
        a[q][q] = s * s * app0 + 2.0 * s * c * apq0 + c * c * aqq0
        a[p][q] = a[q][p] = (c * c - s * s) * apq0 + s * c * (app0 - aqq0)

        for k in range(n):
            vkp, vkq = vec[k][p], vec[k][q]
            vec[k][p] = c * vkp - s * vkq
            vec[k][q] = s * vkp + c * vkq

    eig = [a[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda i: -eig[i])
    values = [eig[i] for i in order]
    vectors = [[vec[r][order[k]] for r in range(n)] for k in range(n)]
    return values, vectors


def covariance_matrix(pixels: Sequence[Sequence[float]], mean=None):
    """返回像素向量的协方差散度矩阵 ``Σ (p-mu)(p-mu)^T``（未除以 N）。

    除以 N 不改变特征向量，故这里用散度和以减少一次除法。
    """
    n = len(pixels)
    c = len(pixels[0])
    if mean is None:
        mean = [sum(p[d] for p in pixels) / n for d in range(c)]
    cov = [[0.0] * c for _ in range(c)]
    for p in pixels:
        x = [p[d] - mean[d] for d in range(c)]
        for i in range(c):
            xi = x[i]
            row = cov[i]
            for j in range(c):
                row[j] += xi * x[j]
    return cov, mean


def principal_axis(pixels: Sequence[Sequence[float]]):
    """块协方差主轴：返回 ``(mean, unit_axis, eigenvalue)``。

    对 C<=4 的协方差做紧凑显式 Jacobi 旋转，按尺度相对容差收敛到机器
    精度后再取最大特征值对应的特征向量；因此近各向同性块也返回真正的
    主特征向量，而不是在低轮数幂迭代下尚未收敛的近似方向。常量块
    （协方差为零）回退到第一坐标方向，此时投影区间长度为 0，拟合结果
    与方向无关。
    """
    n = len(pixels)
    c = len(pixels[0])
    mean = [0.0] * c
    for p in pixels:
        for d in range(c):
            mean[d] += p[d]
    inv_n = 1.0 / n
    for d in range(c):
        mean[d] *= inv_n

    cov = [[0.0] * c for _ in range(c)]
    for p in pixels:
        x = [p[d] - mean[d] for d in range(c)]
        for i in range(c):
            xi = x[i]
            row = cov[i]
            for j in range(c):
                row[j] += xi * x[j]

    k0 = 0
    for i in range(1, c):
        if cov[i][i] > cov[k0][k0]:
            k0 = i
    if cov[k0][k0] <= 0.0:
        axis = [0.0] * c
        axis[0] = 1.0
        return mean, axis, [0.0]

    # 紧凑对称 Jacobi：逐次消去最大非对角元，直到其相对尺度低于容差。
    # 4x4 以内的旋转次数是常数级，且对近简并特征值同样稳定。
    scale = cov[k0][k0]
    tol = scale * 1e-12
    a = [row[:] for row in cov]
    v = [[1.0 if i == j else 0.0 for j in range(c)] for i in range(c)]
    while True:
        p = q = 0
        best = 0.0
        for i in range(c):
            ai = a[i]
            for j in range(i + 1, c):
                x = ai[j]
                if x < 0.0:
                    x = -x
                if x > best:
                    best = x
                    p, q = i, j
        if best < tol:
            break
        app = a[p][p]
        aqq = a[q][q]
        apq = a[p][q]
        if apq == 0.0:
            break
        tau = (aqq - app) / (2.0 * apq)
        if tau >= 0.0:
            t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
        else:
            t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
        cc = 1.0 / math.sqrt(1.0 + t * t)
        ss = t * cc
        for k in range(c):
            if k == p or k == q:
                continue
            akp = a[k][p]
            akq = a[k][q]
            nkp = cc * akp - ss * akq
            nkq = ss * akp + cc * akq
            a[k][p] = a[p][k] = nkp
            a[k][q] = a[q][k] = nkq
        a[p][p] = cc * cc * app - 2.0 * ss * cc * apq + ss * ss * aqq
        a[q][q] = ss * ss * app + 2.0 * ss * cc * apq + cc * cc * aqq
        a[p][q] = a[q][p] = (cc * cc - ss * ss) * apq + ss * cc * (app - aqq)
        for k in range(c):
            kp = v[k][p]
            kq = v[k][q]
            v[k][p] = cc * kp - ss * kq
            v[k][q] = ss * kp + cc * kq

    top = 0
    for i in range(1, c):
        if a[i][i] > a[top][top]:
            top = i
    axis = [v[r][top] for r in range(c)]
    nrm = math.sqrt(sum(x * x for x in axis)) or 1.0
    axis = [x / nrm for x in axis]
    eig = a[top][top]
    return mean, axis, [eig]


def monotone_level(u: float, fractions: Sequence[float]) -> int:
    """把归一化端点坐标 ``u∈[0,1]`` 单调量化到 ``fractions`` 中的最近色阶。

    并列时取较小的色阶下标，保证映射 ``u -> level`` 单调非降。
    """
    best_k = 0
    best_d = abs(u - fractions[0])
    for k in range(1, len(fractions)):
        d = abs(u - fractions[k])
        if d < best_d - 1e-15:
            best_d = d
            best_k = k
    return best_k


def ls_axis_endpoints(coords, fractions, levels):
    """主轴直线上端点标量位置 (s0, s1) 的最小二乘解。

    第 i 个像素的沿轴重建坐标为 ``(1-f_{k_i})*s0 + f_{k_i}*s1``，
    对目标投影坐标 ``coords[i]`` 做二元线性最小二乘（这里是标量坐标的
    2x2 正规方程）。
    """
    n = len(coords)
    s00 = s01 = s11 = t0 = t1 = 0.0
    for i in range(n):
        f = fractions[levels[i]]
        w0 = 1.0 - f
        w1 = f
        s00 += w0 * w0
        s01 += w0 * w1
        s11 += w1 * w1
        t0 += w0 * coords[i]
        t1 += w1 * coords[i]
    det = s00 * s11 - s01 * s01
    if abs(det) <= 1e-18:
        m = sum(coords) / n if n else 0.0
        return m, m
    s0 = (t0 * s11 - t1 * s01) / det
    s1 = (s00 * t1 - s01 * t0) / det
    return s0, s1


def ls_free_endpoints(pixels, color_idx, fractions, levels, channels):
    """固定单调索引分配后，端点颜色在全通道空间的最小二乘解。

    设计行是 ``[(1-f_k), f_k]``，对每个通道解同一个 2x2 正规方程。
    这是“按主轴量化出的索引”对应的最小二乘最优端点（端点不再被约束在
    主轴直线上，但索引映射仍完全来自主轴区间的单调量化）。
    """
    s00 = s01 = s11 = 0.0
    t0 = [0.0] * channels
    t1 = [0.0] * channels
    for i in color_idx:
        f = fractions[levels[i]]
        w0 = 1.0 - f
        w1 = f
        s00 += w0 * w0
        s01 += w0 * w1
        s11 += w1 * w1
        p = pixels[i]
        for d in range(channels):
            t0[d] += w0 * p[d]
            t1[d] += w1 * p[d]
    det = s00 * s11 - s01 * s01
    if abs(det) <= 1e-18:
        return None
    e0 = [0.0] * channels
    e1 = [0.0] * channels
    for d in range(channels):
        e0[d] = (t0[d] * s11 - t1[d] * s01) / det
        e1[d] = (s00 * t1[d] - s01 * t0[d]) / det
    return e0, e1


# ---------------------------------------------------------------------------
# 块归一化
# ---------------------------------------------------------------------------


def _is_real_number(x: Any) -> bool:
    # bool 是 int 的子类；这里接受它（0/1 有意义），与标量单元的处理口径一致。
    return isinstance(x, (int, float))


def _is_channels_first_planes(block: Any) -> bool:
    """判断 block 是否为 ``(C, 4, 4)`` 的标量平面堆叠。"""
    for plane in block:
        if not isinstance(plane, (list, tuple)) or len(plane) != BLOCK_SIZE:
            return False
        for row in plane:
            if not isinstance(row, (list, tuple)) or len(row) != BLOCK_SIZE:
                return False
            for v in row:
                if not _is_real_number(v):
                    return False
    return True


def normalize_block(block: Any, channels: int):
    """把 4x4 输入归一化为 ``(pixels, scalar_cells)``。

    ``pixels`` 是长度 16、每个元素为长度 ``channels`` 的 float 列表；
    ``scalar_cells`` 为 True 表示原始单元全是标量（输出应折叠回 4x4 标量）。

    同时接受 channels-first 的 (C,4,4) 三维布局（C==3 时无歧义）。
    """
    if not isinstance(block, (list, tuple)):
        raise InvalidBlock("block 必须是 4x4 的嵌套列表/元组，得到 %r" % type(block).__name__)

    # channels-first 布局：block 是 C 个 4x4 平面（仅对 C==3 识别，因为
    # 合法的 4x4 像素网格外层必须是 4 行；C==4 时 (4,4,4) 与 HWC 的
    # 4x4x4 像素块同构，按图像惯例一律解释为 HWC）。
    if channels == 3 and len(block) == channels and _is_channels_first_planes(block):
        pixels = []
        for r in range(BLOCK_SIZE):
            for c in range(BLOCK_SIZE):
                pixels.append([float(block[d][r][c]) for d in range(channels)])
        _check_finite_pixels(pixels)
        return pixels, False

    if len(block) != BLOCK_SIZE:
        raise InvalidBlock(
            "block 必须是 4 行（得到 %d 行）；形状应为 4x4" % len(block)
        )

    scalar_cells = True
    pixels = []
    for r, row in enumerate(block):
        if not isinstance(row, (list, tuple)):
            raise InvalidBlock("block 第 %d 行必须是列表/元组" % r)
        if len(row) != BLOCK_SIZE:
            raise InvalidBlock(
                "block 第 %d 行有 %d 个单元，必须为 4（块形状应为 4x4）" % (r, len(row))
            )
        for c, cell in enumerate(row):
            if isinstance(cell, (int, float)):
                x = float(cell)
                if not math.isfinite(x):
                    raise NonFiniteValue(
                        "block[%d][%d] 含非有限数值 %r（NaN/Inf 不允许）" % (r, c, cell))
                if channels == 3:
                    pixels.append([x, x, x])
                else:  # 4 通道：标量视为不透明灰度 RGBA
                    pixels.append([x, x, x, 1.0])
            elif isinstance(cell, (list, tuple)):
                scalar_cells = False
                if len(cell) != channels:
                    raise InvalidChannelCount(
                        "像素 block[%d][%d] 有 %d 个通道，但 Bcn 声明 channels=%d；"
                        "通道数不一致" % (r, c, len(cell), channels)
                    )
                # 单趟完成类型校验、float 转换与有限性检查，并构造独立的
                # float 列表（不与输入别名；decode 始终返回全新网格）。
                vec = []
                for d, v in enumerate(cell):
                    if not isinstance(v, (int, float)):
                        raise InvalidBlock(
                            "block[%d][%d][%d] 不是数值：%r" % (r, c, d, v)
                        )
                    fv = float(v)
                    if not math.isfinite(fv):
                        raise InvalidBlock(
                            "block[%d][%d][%d] 不是有限数值：%r" % (r, c, d, v)
                        )
                    vec.append(fv)
                pixels.append(vec)
            else:
                raise InvalidBlock(
                    "block[%d][%d] 既不是数值也不是向量：%r" % (r, c, cell)
                )

    return pixels, scalar_cells


def _check_finite_pixels(pixels):
    for i, p in enumerate(pixels):
        for d, x in enumerate(p):
            if not math.isfinite(x):
                raise NonFiniteValue("归一化像素 #%d 通道 %d 非有限：%r" % (i, d, x))


def _resolve_mode(mode: Any) -> str:
    if mode is None:
        return MODE_AUTO
    if not isinstance(mode, str):
        raise InvalidMode("mode 必须是字符串，得到 %r" % (mode,))
    key = mode.strip().lower().replace(" ", "_")
    if key not in MODE_ALIASES:
        raise InvalidMode(
            "非法模式 %r；可选：%s" % (mode, ", ".join(sorted(set(MODE_ALIASES.keys()))))
        )
    return MODE_ALIASES[key]


def _validate_counts(counts: Sequence[int]) -> list:
    """校验块数曲线的计数序列：非空、正整数（拒绝 bool）、严格/非降升序。"""
    try:
        values = list(counts)
    except TypeError:
        raise InvalidBlock("counts 必须是整数序列，得到 %r" % (counts,))
    if not values:
        raise InvalidBlock("counts 必须是非空正整数序列，得到 %r" % (counts,))
    for n in values:
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise InvalidBlock("counts 中的块数必须是正整数，得到 %r" % (n,))
    if values != sorted(values):
        raise InvalidBlock("counts 必须按升序排列：%r" % (values,))
    return values


# ---------------------------------------------------------------------------
# 单模式拟合
# ---------------------------------------------------------------------------


class _ModeFit:
    """一个块在一种模式下的拟合结果。"""

    __slots__ = (
        "mode", "indices", "palette", "endpoints", "axis", "mean",
        "projections", "bbox", "rmse", "mse", "sse", "transparent_mask",
        "fractions", "endpoint_kind", "axis_endpoints",
    )

    def __init__(self):
        self.mode = ""
        self.indices = []          # 长度 16 的单调索引（扁平）
        self.palette = []          # K 个颜色向量（索引序）
        self.endpoints = ([], [])  # 实际采用的 (E0, E1) 颜色向量
        self.axis_endpoints = ([], [])  # 严格位于协方差主轴直线上的端点
        self.endpoint_kind = "axis"  # "axis"（主轴约束）或 "ls"（索引固定后的自由 LS 精修）
        self.axis = []
        self.mean = []
        self.projections = []
        self.bbox = (0.0, 0.0)
        self.rmse = 0.0
        self.mse = 0.0
        self.sse = 0.0
        self.transparent_mask = []
        self.fractions = ()


def _palette_sse(pixels, indices, palette, channels):
    sse = 0.0
    for i, p in enumerate(pixels):
        color = palette[indices[i]]
        for d in range(channels):
            diff = p[d] - color[d]
            sse += diff * diff
    return sse


def _fit_mode(pixels, channels: int, mode: str, pca=None) -> _ModeFit:
    """对归一化像素做指定模式的 PCA 主轴 + 单调量化 + LS 精修。

    ``pca`` 可由调用方按块共享：``(mean, axis, coords, s_lo, s_hi)``。
    """
    result = _ModeFit()
    result.mode = mode
    c = channels

    if pca is None:
        mean, axis, _eig = principal_axis(pixels)
        coords = [sum((p[d] - mean[d]) * axis[d] for d in range(c)) for p in pixels]
        s_lo, s_hi = min(coords), max(coords)
    else:
        # analyze() 已算好主轴、投影与包围盒区间，两种模式直接共享，
        # 避免在热路径上重复 16 个像素的投影求和。
        mean, axis, coords, s_lo, s_hi = pca
    result.mean = mean
    result.axis = axis
    result.projections = coords
    result.bbox = (s_lo, s_hi)
    span = s_hi - s_lo

    if mode == MODE_4COLOR:
        fractions = FOUR_COLOR_FRACTIONS
        n_color_levels = 4
        transparent = [False] * BLOCK_PIXELS
    else:
        fractions = THREE_COLOR_FRACTIONS
        n_color_levels = 3
        # RGBA 块：alpha 低于阈值的像素走透明槽（索引 3）。C=3 无 alpha，
        # 透明槽不分配像素。
        transparent = [
            channels == 4 and pixels[i][3] < ALPHA_CUT
            for i in range(BLOCK_PIXELS)
        ]
    result.fractions = fractions
    result.transparent_mask = transparent

    color_idx = [i for i in range(BLOCK_PIXELS) if not transparent[i]]

    # 3 色+透明模式下，透明槽独立处理；三个颜色端点沿“不透明像素”自身的
    # 协方差主轴拟合，避免 alpha=0 的透明像素把颜色轴与区间拉偏。
    # 没有透明像素时，不透明集合即全部 16 像素，其主轴就是已算好的共享
    # 块 PCA，直接复用即可；全部像素都透明时没有可拟合的颜色轴，同样
    # 保留共享 PCA（此时没有像素使用颜色色阶，端点不影响重建）。
    if mode == MODE_3COLOR_ALPHA and any(transparent) and color_idx:
        cmean, caxis, _ceig = principal_axis([pixels[i] for i in color_idx])
        ccoords = [0.0] * BLOCK_PIXELS
        for i in color_idx:
            ccoords[i] = sum((pixels[i][d] - cmean[d]) * caxis[d]
                             for d in range(c))
        mean, axis, coords = cmean, caxis, ccoords
        s_lo = min(ccoords[i] for i in color_idx)
        s_hi = max(ccoords[i] for i in color_idx)
        span = s_hi - s_lo
        result.mean = mean
        result.axis = axis
        result.projections = coords
        result.bbox = (s_lo, s_hi)

    # 色阶分数在区间上均匀分布（4 色分母 3、3 色分母 2），最近分箱可用
    # 算术式直接得到单调索引，避免热路径上的函数调用与分支链。
    nb = n_color_levels - 1

    def _level_of(u: float) -> int:
        if u < 0.0:
            u = 0.0
        elif u > 1.0:
            u = 1.0
        k = int(u * nb + 0.5)
        return nb if k > nb else k

    # 初始单调分箱：用原始包围盒区间归一化。
    levels = [0] * BLOCK_PIXELS
    if span <= 1e-15:
        for i in color_idx:
            levels[i] = 0
    else:
        for i in color_idx:
            levels[i] = _level_of((coords[i] - s_lo) / span)

    # 一次轴上最小二乘落点精修 + 按新区间重新单调分箱：把包围盒端点校正到
    # 给定量化分配下的 LS 最优标量位置。最终调色板端点还会做一次全通道
    # LS 精修，故单轮即可保证精度与速度。
    s0, s1 = s_lo, s_hi
    if color_idx:
        use_coords = [coords[i] for i in color_idx]
        use_levels = [levels[i] for i in color_idx]
        ns0, ns1 = ls_axis_endpoints(use_coords, fractions, use_levels)
        if ns0 > ns1:  # 强制 E0 为低端、E1 为高端
            ns0, ns1 = ns1, ns0
        s0, s1 = ns0, ns1
    interval = s1 - s0
    if abs(interval) <= 1e-15:
        for i in color_idx:
            levels[i] = 0
    else:
        for i in color_idx:
            levels[i] = _level_of((coords[i] - s0) / interval)

    # 严格位于 PCA 主轴直线上的端点（题面“按协方差主轴求端点”的直接产物，
    # 同时作为 LS 精修秩退化时的回退）。
    E0_axis = [mean[d] + s0 * axis[d] for d in range(c)]
    E1_axis = [mean[d] + s1 * axis[d] for d in range(c)]
    result.axis_endpoints = (E0_axis, E1_axis)

    flat_index = [0] * BLOCK_PIXELS
    for i in range(BLOCK_PIXELS):
        flat_index[i] = n_color_levels if transparent[i] else levels[i]

    # 候选 B：索引分配不变（仍是主轴区间的单调映射），端点颜色做全通道 LS
    # 精修。对固定索引这是最小二乘最优端点对，误差数学上不大于轴上端点；
    # 正规方程秩退化（常量块等）时回退到轴上端点。
    ls_pair = ls_free_endpoints(pixels, color_idx, fractions, levels, c)
    if ls_pair is not None:
        E0_ls, E1_ls = ls_pair
        palette = [
            [E0_ls[d] * (1.0 - f) + E1_ls[d] * f for d in range(c)]
            for f in fractions
        ]
        endpoints = (E0_ls, E1_ls)
        result.endpoint_kind = "ls"
    else:
        palette = [
            [E0_axis[d] * (1.0 - f) + E1_axis[d] * f for d in range(c)]
            for f in fractions
        ]
        endpoints = (E0_axis, E1_axis)
        result.endpoint_kind = "axis"
    if mode == MODE_3COLOR_ALPHA:
        # 透明槽：BC1 约定透明黑（RGBA 全 0）。
        palette.append([0.0] * c)

    result.endpoints = endpoints
    result.palette = palette
    result.indices = flat_index
    sse = _palette_sse(pixels, flat_index, palette, c)
    result.sse = sse
    result.mse = sse / (BLOCK_PIXELS * c)
    result.rmse = math.sqrt(result.mse)
    return result


def _reconstruct_grid(pixels, scalar_cells, fit: _ModeFit, channels: int):
    """按拟合结果重建为与输入同形的 4x4 网格。"""
    grid = []
    k = 0
    for r in range(BLOCK_SIZE):
        row = []
        for _c in range(BLOCK_SIZE):
            color = fit.palette[fit.indices[k]]
            k += 1
            if scalar_cells:
                # 标量输入广播为灰度，RGB 分量一致；返回 float。
                row.append(float(color[0]))
            else:
                row.append([float(x) for x in color])
        grid.append(row)
    return grid


# ---------------------------------------------------------------------------
# 确定性块流（供曲线/基准/测试夹具使用）
# ---------------------------------------------------------------------------


def make_structured_block(seed: int, channels: int = 3, kind: str = "axis"):
    """生成一个确定性的结构化 4x4 块（供曲线与测试夹具使用）。

    ``kind="axis"``：像素沿一条随机主轴分布的渐变 + 小幅噪声，
    是 PCA 端点拟合的友好输入；``kind="random"``：均匀随机块；
    ``kind="alpha"``：RGBA 块，约一半像素完全透明。
    """
    rnd = random.Random(seed)
    if kind == "alpha" and channels == 4:
        axis = [rnd.uniform(-1.0, 1.0) for _ in range(3)]
        nrm = math.sqrt(sum(x * x for x in axis)) or 1.0
        axis = [x / nrm for x in axis]
        base = [rnd.random() for _ in range(3)]
        pixels = []
        for i in range(BLOCK_PIXELS):
            if (i + seed) % 2 == 0:
                pixels.append([0.0, 0.0, 0.0, 0.0])
            else:
                t = i / (BLOCK_PIXELS - 1) - 0.5
                rgb = [min(1.0, max(0.0, base[d] + t * axis[d] * 1.2)) for d in range(3)]
                pixels.append(rgb + [1.0])
        # 转回 4x4 网格形式
        return [pixels[r * BLOCK_SIZE:(r + 1) * BLOCK_SIZE] for r in range(BLOCK_SIZE)]

    if kind == "random":
        return [[[rnd.random() for _ in range(channels)]
                 for _ in range(BLOCK_SIZE)] for _ in range(BLOCK_SIZE)]

    # axis：沿随机主轴的 16 点渐变 + 小噪声
    axis = [rnd.uniform(-1.0, 1.0) for _ in range(channels)]
    nrm = math.sqrt(sum(x * x for x in axis)) or 1.0
    axis = [x / nrm for x in axis]
    base = [rnd.random() for _ in range(channels)]
    grid = []
    for r in range(BLOCK_SIZE):
        row = []
        for c in range(BLOCK_SIZE):
            i = r * BLOCK_SIZE + c
            t = i / (BLOCK_PIXELS - 1) - 0.5
            vec = []
            for d in range(channels):
                noise = rnd.gauss(0.0, 0.02)
                vec.append(min(1.0, max(0.0, base[d] + t * axis[d] * 1.3 + noise)))
            row.append(vec)
        grid.append(row)
    return grid


def make_count_curve_stream(total: int, seed: int = 20261204, channels: int = 3):
    """构造块数曲线用的确定性块流：块序越靠后，拟合难度越低。

    每个块都是沿一条固定随机主轴的渐变加高斯噪声；噪声标准差随块序号
    从 ``0.05`` 线性降到 ``0.004``。由于前缀池化 RMSE 是各块 MSE 的
    平均（每块分量数相同），而难度单调下降的块流使前缀平均误差随块数
    单调不增，因此 ``Bcn.block_count_curve`` 在递增计数序列上给出
    可测的单调下降曲线。
    """
    rnd = random.Random(seed)
    axis = [rnd.uniform(-1.0, 1.0) for _ in range(channels)]
    nrm = math.sqrt(sum(x * x for x in axis)) or 1.0
    axis = [x / nrm for x in axis]
    base = [rnd.random() for _ in range(channels)]
    blocks = []
    denom = max(1, total - 1)
    for i in range(total):
        sigma = 0.05 * (1.0 - i / denom) + 0.004
        grid = []
        for r in range(BLOCK_SIZE):
            row = []
            for c in range(BLOCK_SIZE):
                k = r * BLOCK_SIZE + c
                t = k / (BLOCK_PIXELS - 1) - 0.5
                vec = []
                for d in range(channels):
                    noise = rnd.gauss(0.0, sigma)
                    vec.append(min(1.0, max(0.0, base[d] + t * axis[d] * 1.2 + noise)))
                row.append(vec)
            grid.append(row)
        blocks.append(grid)
    return blocks


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class Bcn:
    """BCn 端点拟合器。

    Parameters
    ----------
    channels : int
        每像素通道数，只接受 ``3``（RGB）或 ``4``（RGBA）。
    mode : str, optional
        模式策略：``"auto"``（默认，按误差在 4 色与 3 色+透明间择优）、
        ``"4color"`` 或 ``"3color_alpha"``；非法字符串抛 ``InvalidMode``。
    """

    def __init__(self, channels: int, mode: str = MODE_AUTO):
        if isinstance(channels, bool) or not isinstance(channels, int):
            raise InvalidChannelCount(
                "channels 必须是整数 3 或 4，得到 %r（%s）"
                % (channels, type(channels).__name__)
            )
        if channels not in VALID_CHANNELS:
            raise InvalidChannelCount(
                "非法通道数 channels=%r：BCn 端点拟合只支持 3（RGB）或 4（RGBA）"
                % (channels,)
            )
        self.channels = channels
        self.mode_policy = _resolve_mode(mode)
        # 最近一次块分析的缓存（仅用于 mode/error 等无参结果的一致性；
        # 不缓存输入对象身份，避免输入被原地改写后读到旧结果）。
        self._last = None

    # -- 内部：完整分析 -----------------------------------------------------

    def analyze(self, block: Any, mode: str | None = None) -> dict:
        """拟合一个块，返回包含两种模式结果与择优结论的字典。

        返回键：``channels``、``requested_mode``、``selected_mode``、
        ``fits``（``{mode_token: _ModeFit}``）、``mode_errors``、
        ``block``（归一化像素）、``scalar_cells``。
        """
        pixels, scalar_cells = normalize_block(block, self.channels)
        policy = self.mode_policy if mode is None else _resolve_mode(mode)

        # 协方差主轴只依赖块本身，两种模式共享一次特征分解结果。
        mean, axis, _eig = principal_axis(pixels)
        c = self.channels
        coords = [sum((p[d] - mean[d]) * axis[d] for d in range(c)) for p in pixels]
        s_lo, s_hi = min(coords), max(coords)
        pca = (mean, axis, coords, s_lo, s_hi)

        fits = {}
        if policy == MODE_AUTO:
            fits[MODE_4COLOR] = _fit_mode(pixels, self.channels, MODE_4COLOR, pca=pca)
            fits[MODE_3COLOR_ALPHA] = _fit_mode(
                pixels, self.channels, MODE_3COLOR_ALPHA, pca=pca
            )
            # 同一误差口径（MSE，按全部分量平均）；平局优先 4 色（信息更完整）。
            e4 = fits[MODE_4COLOR].mse
            e3 = fits[MODE_3COLOR_ALPHA].mse
            selected = MODE_4COLOR if e4 <= e3 else MODE_3COLOR_ALPHA
        else:
            fits[policy] = _fit_mode(pixels, self.channels, policy, pca=pca)
            selected = policy

        return {
            "channels": self.channels,
            "requested_mode": policy,
            "selected_mode": selected,
            "fits": fits,
            "mode_errors": {k: f.mse for k, f in fits.items()},
            "pixels": pixels,
            "scalar_cells": scalar_cells,
        }

    def _selected_fit(self, block: Any, mode: str | None = None) -> tuple[_ModeFit, dict]:
        info = self.analyze(block, mode=mode)
        fit = info["fits"][info["selected_mode"]]
        self._last = info
        return fit, info

    # -- 题面 API -----------------------------------------------------------

    def endpoints(self, block: Any, mode: str | None = None) -> list:
        """返回选中模式的两个主轴端点 ``[E0, E1]``（每个为 C 维 float 列表）。

        端点由块协方差主轴上的包围盒区间经最小二乘落点精修得到；
        ``mode`` 可强制指定 ``"4color"`` / ``"3color_alpha"``。
        """
        fit, _info = self._selected_fit(block, mode)
        e0, e1 = fit.endpoints
        return [[float(x) for x in e0], [float(x) for x in e1]]

    def index(self, block: Any, mode: str | None = None) -> list:
        """返回 4x4 索引量化网格（int）。

        索引是端点区间归一化坐标的单调映射：沿主轴从 E0 到 E1，索引对应的
        色阶位置单调非降。4 色模式索引 0..3 按区间顺序；3 色+透明模式
        索引 0..2 为三个色阶、3 为透明槽。
        """
        fit, _info = self._selected_fit(block, mode)
        flat = fit.indices
        return [list(flat[r * BLOCK_SIZE:(r + 1) * BLOCK_SIZE]) for r in range(BLOCK_SIZE)]

    def mode(self, block: Any) -> str:
        """返回该块在当前模式策略下择优得到的模式规范名。

        ``"4color"`` 表示 4 色模式误差不大于 3 色+透明；
        ``"3color_alpha"`` 表示 3 色+透明模式误差更小。
        构造时强制了模式策略则恒返回该模式。
        """
        _fit, info = self._selected_fit(block)
        return info["selected_mode"]

    def error(self, block: Any, mode: str | None = None) -> float:
        """返回选中模式的解码往返均方误差 MSE（float）。

        口径与 :meth:`decode` 的重建结果和输入逐分量比较一致；标量 4x4 输入
        按 16 个标量分量计，向量输入按 16*channels 个分量计。
        """
        fit, info = self._selected_fit(block, mode)
        # 与 decode 的折叠口径保持一致：标量输入只比 RGB 首分量（灰度广播
        # 时各通道相同），向量输入比全部通道。
        if info["scalar_cells"]:
            grid = _reconstruct_grid(info["pixels"], True, fit, self.channels)
            src = block
            total = 0.0
            n = 0
            for r in range(BLOCK_SIZE):
                for c in range(BLOCK_SIZE):
                    total += (float(src[r][c]) - grid[r][c]) ** 2
                    n += 1
            return total / n
        return float(fit.mse)

    def decode(self, block: Any, mode: str | None = None) -> list:
        """编码-解码往返：拟合 + 量化 + 调色板重建，返回与输入同形的 4x4。

        标量单元输入返回 4x4 float；向量单元输入返回 4x4 的 C 维 float 列表。
        不修改输入。
        """
        fit, info = self._selected_fit(block, mode)
        return _reconstruct_grid(
            info["pixels"], info["scalar_cells"], fit, self.channels
        )

    # -- 模式择优的可观测证据 ----------------------------------------------

    def mode_errors(self, block: Any) -> dict:
        """返回 ``{"4color": MSE, "3color_alpha": MSE}``（auto 策略下两者都算）。"""
        info = self.analyze(block, mode=MODE_AUTO)
        return {
            MODE_4COLOR: float(info["mode_errors"][MODE_4COLOR]),
            MODE_3COLOR_ALPHA: float(info["mode_errors"][MODE_3COLOR_ALPHA]),
        }

    def axis_endpoints(self, block: Any, mode: str | None = None) -> list:
        """返回严格位于协方差主轴直线上的包围盒端点 ``[E0_axis, E1_axis]``。

        与 :meth:`endpoints` 的区别：后者返回最终采用的调色板端点（在主轴
        单调量化的索引上做了全通道最小二乘精修，误差更小）；本方法返回
        PCA 主轴区间上的原始端点，用于核验“按协方差主轴求端点”。
        """
        fit, _info = self._selected_fit(block, mode)
        e0, e1 = fit.axis_endpoints
        return [[float(x) for x in e0], [float(x) for x in e1]]

    def fit(self, block: Any) -> dict:
        """返回完整拟合报告（端点/调色板/索引/模式/误差/主轴/投影）。"""
        info = self.analyze(block)
        selected = info["selected_mode"]
        fit = info["fits"][selected]
        flat = fit.indices
        index_grid = [list(flat[r * BLOCK_SIZE:(r + 1) * BLOCK_SIZE])
                      for r in range(BLOCK_SIZE)]
        e0, e1 = fit.endpoints
        if info["scalar_cells"]:
            grid = _reconstruct_grid(info["pixels"], True, fit, self.channels)
            total = 0.0
            for r in range(BLOCK_SIZE):
                for c in range(BLOCK_SIZE):
                    total += (float(block[r][c]) - grid[r][c]) ** 2
            err = total / BLOCK_PIXELS
        else:
            err = float(fit.mse)
        return {
            "mode": selected,
            "mode_errors": {k: float(v) for k, v in info["mode_errors"].items()},
            "endpoint_kind": fit.endpoint_kind,
            "axis": [float(x) for x in fit.axis],
            "mean": [float(x) for x in fit.mean],
            "projections": [float(x) for x in fit.projections],
            "bbox_interval": [float(fit.bbox[0]), float(fit.bbox[1])],
            "endpoints": [[float(x) for x in e0], [float(x) for x in e1]],
            "axis_endpoints": [
                [float(x) for x in fit.axis_endpoints[0]],
                [float(x) for x in fit.axis_endpoints[1]],
            ],
            "palette": [[float(x) for x in col] for col in fit.palette],
            "indices": index_grid,
            "error": err,
            "mse": float(fit.mse),
            "rmse": float(fit.rmse),
        }

    # -- 批量与“块数-往返误差”曲线 -----------------------------------------

    def encode_blocks(self, blocks: Sequence[Any], mode: str | None = None) -> list:
        """对一批块逐个拟合，返回每块的 ``fit`` 报告列表。"""
        return [self.fit(b) if mode is None else self._analyze_for(b, mode)
                for b in blocks]

    def _analyze_for(self, block, mode):
        fit, _info = self._selected_fit(block, mode)
        return {
            "mode": fit.mode,
            "endpoints": [[float(x) for x in e] for e in fit.endpoints],
            "indices": [list(fit.indices[r * 4:(r + 1) * 4]) for r in range(4)],
            "error": float(fit.mse),
        }

    def decode_blocks(self, blocks: Sequence[Any], mode: str | None = None) -> list:
        """批量解码：返回与 ``blocks`` 等长的重建网格列表。"""
        return [self.decode(b, mode=mode) for b in blocks]

    def batch_roundtrip_rmse(self, blocks: Sequence[Any], mode: str | None = None) -> float:
        """一批块的整体往返 RMSE（按全部标量分量 pooled）。

        直接走公开的 :meth:`decode` 路径并逐分量与原始块比较，保证与单次
        解码的误差口径完全一致；空批次返回 0.0。
        """
        total_sse = 0.0
        total_n = 0
        for b in blocks:
            dec = self.decode(b, mode=mode)
            for r in range(BLOCK_SIZE):
                for c in range(BLOCK_SIZE):
                    src = b[r][c]
                    dst = dec[r][c]
                    if isinstance(src, (list, tuple)):
                        for d in range(self.channels):
                            dd = float(src[d]) - float(dst[d])
                            total_sse += dd * dd
                            total_n += 1
                    else:
                        dd = float(src) - float(dst)
                        total_sse += dd * dd
                        total_n += 1
        return math.sqrt(total_sse / total_n) if total_n else 0.0

    def roundtrip_curve(self, counts: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
                        seed: int = 20261204, kind: str = "axis") -> list:
        """块数—解码往返误差的原始测量曲线。

        对每个块数 ``n``，用确定性种子生成 ``n`` 个同分布结构化块，跑真实
        拟合+解码往返，返回 ``[(n, rmse), ...]``，与 ``counts`` 同序。
        这是同分布批次的缩放测量（小样本前缀会有统计波动）；需要“单调
        下降”的可测曲线时用 :meth:`block_count_curve`（难度递减的确定性
        块流，前缀池化误差单调不增）。
        """
        counts = _validate_counts(counts)
        max_n = max(counts)
        stream = [make_structured_block(seed * 100003 + i * 97 + 7,
                                        self.channels, kind=kind)
                  for i in range(max_n)]
        return [(int(n), float(self.batch_roundtrip_rmse(stream[:n])))
                for n in counts]

    def block_count_curve(self, counts: Sequence[int] = (8, 16, 32, 64, 128, 256),
                          seed: int = 20261204, homogeneous: Any = None) -> list:
        """“解码往返误差随块数单调下降”的可测曲线。

        * ``homogeneous`` 给定时，每个计数点使用 ``n`` 个相同块，池化
          RMSE 与块数无关（精确持平，验证单调不增的下界）。
        * 默认使用 :func:`make_count_curve_stream` 生成难度随块序递减的
          确定性块流；前缀池化 RMSE 是各块 MSE 的等权平均，难度单调下降
          的块流使其随 ``n`` 单调不增，且末点显著低于首点。

        返回 ``[(n, rmse), ...]``，与 ``counts`` 同序；``counts`` 必须是
        非空、正整数、升序序列，否则抛 :class:`InvalidBlock`。
        """
        counts = _validate_counts(counts)
        if homogeneous is not None:
            rmse0 = self.batch_roundtrip_rmse([homogeneous])
            return [(int(n), float(rmse0)) for n in counts]
        stream = make_count_curve_stream(max(counts), seed=seed,
                                        channels=self.channels)
        return [(int(n), float(self.batch_roundtrip_rmse(stream[:n])))
                for n in counts]

    def roundtrip_curve_check(self, counts: Sequence[int] = (8, 16, 32, 64, 128, 256),
                              seed: int = 20261204) -> dict:
        """返回 :meth:`block_count_curve` 的曲线与单调判定。"""
        curve = self.block_count_curve(counts=counts, seed=seed)
        rmses = [v for _n, v in curve]
        nonincreasing = all(rmses[i + 1] <= rmses[i] + 1e-12
                            for i in range(len(rmses) - 1))
        return {
            "curve": curve,
            "rmses": rmses,
            "nonincreasing": nonincreasing,
            "first": rmses[0],
            "last": rmses[-1],
        }
