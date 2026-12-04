"""imgastc —— ASTC 风格块权重插值（块模式 + 权重网格 + 双线性上采样）。

仅使用 Python 标准库。

模型与流水线
------------
一个块（block）是 ``H x W`` 的像素阵列，块模式写成 ``"WxH"``
（宽 x 高，大小写/空白宽容，也接受 ``(W, H)`` 二元组）。合法边长
取 4..12（与 ASTC 块尺寸范围一致）。

权重网格尺寸由块模式的解析公式唯一确定::

    gw = ceil(W / 2) = (W + 1) // 2
    gh = ceil(H / 2) = (H + 1) // 2

网格顶点坐标到像素中心的双线性采样位置为::

    t_x = (x + 0.5) / W * gw - 0.5
    t_y = (y + 0.5) / H * gh - 0.5

越界位置夹取到网格边界（clamp / replicate），因此所有网格抽头下标
永远落在 ``[0, gw-1] x [0, gh-1]`` 内，不会越界读写。

解码采用 ASTC 的两段式模型：

    pixel_c(y, x) = E0_c + (E1_c - E0_c) * w(y, x)

其中逐像素权重 ``w`` 是权重网格 ``G`` 的可分离双线性上采样
``w = U G``（x、y 各至多 2 个抽头）；权重网格在所有颜色通道间
共享（真实 ASTC 语义），端点 ``(E0, E1)`` 是每通道的两个颜色端点。

拟合用坐标交替最小二乘：

1. 给定网格（即给定 ``w``），每个通道用 ``(1-w_i, w_i)`` 两列对
   ``p_{i,c}`` 做两变量（两两）最小二乘，闭式解出 ``(E0_c, E1_c)``
   （2x2 正规方程）；
2. 给定端点，共享网格对全部通道做加权最小二乘压缩
   ``G = D [Σ_c span_c (p_c - E0_c)] / Σ_c span_c^2``，
   其中 ``D = (U^T U)^{-1} U^T`` 是双线性上采样算子的最小二乘逆
   （可分离，按模式缓存）；单通道时退化为
   ``G = (D p - E0 D 1) / (E1 - E0)``。

每轮记录池化 RMS 残差；坐标下降的每一步都不增大联合平方误差，
浮点保护下记录的残差序列严格单调不增（``residuals`` 可测）。

错误分类
--------
* 非法块模式（无法解析或边长越界）→ :class:`InvalidMode`；
* 非法通道数（构造参数或像素通道布局不符）→ :class:`InvalidChannelCount`；
* 非法块形状 / 非有限数值 → :class:`InvalidBlock` / :class:`NonFiniteValue`。

三者均继承 :class:`AstcError` 与 ``ValueError``，类型互不相同，
既支持 ``pytest.raises(ValueError)`` 式旧写法，也支持分类捕获。
"""

from __future__ import annotations

import math
import random
import re
from operator import mul
from typing import Any, Sequence

try:  # Python 3.12+ 提供 C 实现的 math.sumprod
    _sumprod = math.sumprod
except AttributeError:  # pragma: no cover - 兼容旧解释器

    def _sumprod(a: Sequence[float], b: Sequence[float]) -> float:
        return sum(map(mul, a, b))


__all__ = [
    "Astc",
    "AstcError",
    "InvalidMode",
    "AstcModeError",
    "InvalidChannelCount",
    "AstcChannelError",
    "InvalidBlock",
    "AstcBlockError",
    "NonFiniteValue",
    "BLOCK_MODES",
    "MIN_BLOCK_DIM",
    "MAX_BLOCK_DIM",
    "LEGAL_CHANNELS",
    "parse_mode",
    "weight_grid_dims",
    "grid_dims_for",
    "grid_dims_analytic",
    "bilinear_matrix_1d",
    "bilinear_upsample",
    "make_structured_block",
    "make_bilinear_block",
]


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

MIN_BLOCK_DIM = 4
MAX_BLOCK_DIM = 12
LEGAL_CHANNELS = (1, 3, 4)

#: 题面/测试常用的块模式全集（WxH，W 为宽、H 为高）。任意 4..12 的
#: 整数组合都被接受；此表是 ASTC 风格的典型组合，供参数化测试使用。
BLOCK_MODES: tuple[str, ...] = (
    "4x4", "5x4", "5x5", "6x5", "6x6", "8x5", "8x6", "8x8",
    "10x5", "10x6", "10x8", "10x10", "12x10", "12x12",
)

_MODE_RE = re.compile(r"^\s*(\d+)\s*[xX×]\s*(\d+)\s*$")


# ---------------------------------------------------------------------------
# 可区分的异常类型（均为 ValueError 子类，保证旧的 _raises(ValueError) 成立）
# ---------------------------------------------------------------------------


class AstcError(ValueError):
    """imgastc 所有可预期错误的基类。"""


class InvalidMode(AstcError):
    """非法块模式：模式字符串无法解析为 ``WxH`` 或边长不在 [4, 12]。"""


# 旧/别名命名（与任务包名一致的 Astc* 前缀）。
AstcModeError = InvalidMode


class InvalidChannelCount(AstcError):
    """非法通道数：构造 channels 不在 (1, 3, 4)，或像素通道布局不符。"""


AstcChannelError = InvalidChannelCount


class InvalidBlock(AstcError):
    """非法块：形状与块模式不符、单元结构不合法等。"""


AstcBlockError = InvalidBlock


class NonFiniteValue(InvalidBlock):
    """块中出现 NaN / Inf 等非有限数值。"""


# ---------------------------------------------------------------------------
# 模式解析式
# ---------------------------------------------------------------------------


def parse_mode(mode: Any) -> tuple[int, int]:
    """把块模式解析为 ``(width, height)``。

    接受：``"4x4"`` / ``"4X4"`` / ``" 6 x 8 "`` / ``"6×8"``、
    ``(6, 8)`` / ``[6, 8]``，以及 :class:`Astc` 实例（取其规范尺寸）。
    非法输入抛 :class:`InvalidMode`。
    """
    if isinstance(mode, Astc):
        return mode._bw, mode._bh  # noqa: SLF001 - 同包内部

    if isinstance(mode, (tuple, list)):
        if len(mode) != 2 or isinstance(mode, (str, bytes)):
            raise InvalidMode("非法块模式 %r：应为 'WxH' 字符串或 (W, H) 二元组" % (mode,))
        w, h = mode[0], mode[1]
        if isinstance(w, bool) or isinstance(h, bool) or not isinstance(w, int) or not isinstance(h, int):
            raise InvalidMode("非法块模式 %r：宽高必须是整数" % (mode,))
        _check_dims(w, h, mode)
        return w, h

    if not isinstance(mode, str):
        raise InvalidMode("非法块模式 %r（%s）：应为 'WxH' 字符串"
                         % (mode, type(mode).__name__))
    match = _MODE_RE.match(mode)
    if match is None:
        raise InvalidMode(
            "非法块模式 %r：无法解析为 'WxH'（例如 '4x4'）" % (mode,)
        )
    w, h = int(match.group(1)), int(match.group(2))
    _check_dims(w, h, mode)
    return w, h


def _check_dims(w: int, h: int, raw: Any) -> None:
    if not (MIN_BLOCK_DIM <= w <= MAX_BLOCK_DIM
            and MIN_BLOCK_DIM <= h <= MAX_BLOCK_DIM):
        raise InvalidMode(
            "非法块模式 %r：块宽高必须在 [%d, %d] 内，得到 W=%d H=%d"
            % (raw, MIN_BLOCK_DIM, MAX_BLOCK_DIM, w, h)
        )


def weight_grid_dims(mode: Any) -> tuple[int, int]:
    """块模式 -> 权重网格整数尺寸的解析式：``(ceil(W/2), ceil(H/2))``。"""
    w, h = parse_mode(mode)
    return (w + 1) // 2, (h + 1) // 2


# 语义化别名（测试与外部调用可任选）。
grid_dims_for = weight_grid_dims


def grid_dims_analytic(mode: Any) -> tuple[float, float]:
    """解析式的浮点形式 ``(ceil(W/2), ceil(H/2))``。

    与整数版 :func:`weight_grid_dims` 数学等价（整数边长下结果为精确
    整数浮点）；供 ``<=1e-12`` 量级的解析式核对使用。
    """
    w, h = parse_mode(mode)
    return float(math.ceil(w / 2.0)), float(math.ceil(h / 2.0))


# ---------------------------------------------------------------------------
# 双线性算子（一维）与几何缓存
# ---------------------------------------------------------------------------


def bilinear_matrix_1d(n: int, g: int) -> list[list[float]]:
    """一维双线性上采样算子 ``M``：``n`` 行（目标采样点）、``g`` 列（网格点）。

    第 ``i`` 个目标点的网格坐标为 ``t = (i+0.5)/n*g - 0.5``，夹取到
    ``[0, g-1]`` 后在相邻网格点间线性插值；每行至多两个非零系数且
    系数和为 1。所有下标均在网格范围内。
    """
    matrix = [[0.0] * g for _ in range(n)]
    if g <= 1:
        for i in range(n):
            matrix[i][0] = 1.0
        return matrix

    last = float(g - 1)
    for i in range(n):
        t = (i + 0.5) / float(n) * g - 0.5
        if t < 0.0:
            t = 0.0
        elif t > last:
            t = last
        i0 = int(t)
        if i0 > g - 1:
            i0 = g - 1
        frac = t - i0
        i1 = i0 + 1
        if i1 >= g:
            # 落在最后一个网格点上：单抽头。
            matrix[i][i0] = 1.0
            continue
        if frac <= 0.0:
            matrix[i][i0] = 1.0
        else:
            matrix[i][i0] = 1.0 - frac
            matrix[i][i1] = frac
    return matrix


def _invert_small(a: Sequence[Sequence[float]]) -> list[list[float]]:
    """高斯-约当求小方阵逆（部分选主元）；双线性正规方程始终满秩。"""
    n = len(a)
    m = [list(a[i]) + [1.0 if i == j else 0.0 for j in range(n)]
         for i in range(n)]
    for col in range(n):
        piv = col
        best = abs(m[col][col])
        for r in range(col + 1, n):
            value = abs(m[r][col])
            if value > best:
                best, piv = value, r
        if best < 1e-15:
            # 数值兜底：理论上不会发生（双线性算子列满秩）。
            m[piv][col] += 1e-12
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
        diag = m[col][col]
        inv_diag = 1.0 / diag
        row = m[col]
        for j in range(2 * n):
            row[j] *= inv_diag
        for r in range(n):
            if r == col:
                continue
            factor = m[r][col]
            if factor == 0.0:
                continue
            rr = m[r]
            for j in range(2 * n):
                rr[j] -= factor * row[j]
    return [m[i][n:] for i in range(n)]


def _pseudoinverse_rows(matrix: Sequence[Sequence[float]], n: int, g: int) -> list[list[float]]:
    """返回 ``P = (M^T M)^{-1} M^T``，形状 ``g x n``（M 为 n x g）。"""
    ata = [[0.0] * g for _ in range(g)]
    for a in range(g):
        ma = [matrix[i][a] for i in range(n)]
        row_a = ata[a]
        for b in range(a, g):
            mb = [matrix[i][b] for i in range(n)]
            value = _sumprod(ma, mb)
            row_a[b] = value
            ata[b][a] = value
    inv = _invert_small(ata)
    out = [[0.0] * n for _ in range(g)]
    for r in range(g):
        inv_row = inv[r]
        out_row = out[r]
        for i in range(n):
            out_row[i] = sum(inv_row[k] * matrix[i][k] for k in range(g))
    return out


class _Geometry:
    """与块模式绑定的网格几何与线性算子（每种 (w,h) 只构造一次并缓存）。"""

    __slots__ = (
        "w", "h", "gw", "gh", "n", "g",
        "xcoef", "ycoef", "down_x", "down_y", "unit",
    )

    def __init__(self, w: int, h: int):
        self.w = w
        self.h = h
        self.gw = (w + 1) // 2
        self.gh = (h + 1) // 2
        self.n = w * h
        self.g = self.gw * self.gh

        mx = bilinear_matrix_1d(w, self.gw)  # w x gw
        my = bilinear_matrix_1d(h, self.gh)  # h x gh

        # 上采样的紧凑四元组抽头表：(网格下标0, 系数0, 网格下标1, 系数1)。
        self.xcoef = [_tap_quad(mx[x]) for x in range(w)]
        self.ycoef = [_tap_quad(my[y]) for y in range(h)]

        # 最小二乘压缩算子（伪逆的行），可分离地作用于二维场。
        self.down_x = _pseudoinverse_rows(mx, w, self.gw)  # gw x w
        self.down_y = _pseudoinverse_rows(my, h, self.gh)  # gh x h
        # D * 1（常量场的压缩）；双线性上采样保持常量，故理论上全 1。
        self.unit: list[float] | None = None

    def up(self, grid: Sequence[float]) -> list[float]:
        """可分离双线性上采样：扁平网格 (gh*gw) -> 扁平像素权重 (h*w)。"""
        return bilinear_up_flat(self, grid)

    def down(self, values: Sequence[float]) -> list[float]:
        """可分离最小二乘压缩：扁平像素场 (h*w) -> 扁平网格 (gh*gw)。"""
        return ls_down_flat(self, values)


def _tap_quad(row: Sequence[float]) -> tuple[int, float, int, float]:
    """把一维双线性矩阵的一行（至多两个非零）展开为四元组。"""
    taps = [(i, float(c)) for i, c in enumerate(row) if c != 0.0]
    if len(taps) >= 2:
        (c0, f0), (c1, f1) = taps[0], taps[1]
        return c0, f0, c1, f1
    if len(taps) == 1:
        c0, f0 = taps[0]
        return c0, f0, 0, 0.0
    return 0, 0.0, 0, 0.0


_GEOM_CACHE: dict[tuple[int, int], _Geometry] = {}


def _geometry(w: int, h: int) -> _Geometry:
    key = (w, h)
    geom = _GEOM_CACHE.get(key)
    if geom is None:
        geom = _Geometry(w, h)
        geom.unit = ls_down_flat(geom, [1.0] * geom.n)
        _GEOM_CACHE[key] = geom
    return geom


def bilinear_up_flat(geom: _Geometry, grid: Sequence[float]) -> list[float]:
    """双线性上采样核心（x、y 可分离；不修改任何输入）。"""
    w, h, gw = geom.w, geom.h, geom.gw
    xcoef, ycoef = geom.xcoef, geom.ycoef
    out = [0.0] * (h * w)
    for y in range(h):
        r0, fy0, r1, fy1 = ycoef[y]
        gr0 = grid[r0 * gw:(r0 + 1) * gw]
        if fy1 == 0.0 or r1 == r0:
            blend = gr0
        else:
            gr1 = grid[r1 * gw:(r1 + 1) * gw]
            blend = [fy0 * a + fy1 * b for a, b in zip(gr0, gr1)]
        base = y * w
        for x in range(w):
            c0, fx0, c1, fx1 = xcoef[x]
            out[base + x] = fx0 * blend[c0] + fx1 * blend[c1]
    return out


def ls_down_flat(geom: _Geometry, values: Sequence[float]) -> list[float]:
    """可分离最小二乘压缩核心：先 x（w->gw，行连续点积）再 y（h->gh）。

    两个方向都用预计算的伪逆行做 ``math.sumprod`` 点积（C 级），
    避免在热路径上做 Python 逐系数循环。
    """
    w, h, gw, gh = geom.w, geom.h, geom.gw, geom.gh
    down_x = geom.down_x
    down_y = geom.down_y

    # x 方向：每个像素行 y 与 down_x 的 gw 个伪逆行点积 -> tmp[y][c]。
    tmp = [0.0] * (h * gw)
    for y in range(h):
        row = values[y * w:(y + 1) * w]
        base = y * gw
        for c in range(gw):
            tmp[base + c] = _sumprod(down_x[c], row)

    # y 方向：对每个网格列 c，沿 h 个压缩行与 down_y 的 gh 个伪逆行点积。
    out = [0.0] * (gw * gh)
    for r in range(gh):
        py = down_y[r]
        off = r * gw
        for c in range(gw):
            col = [tmp[y * gw + c] for y in range(h)]
            out[off + c] = _sumprod(py, col)
    return out


def bilinear_upsample(mode: Any, grid: Any) -> list:
    """公开的双线性上采样函数。

    ``grid`` 可以是 ``gh x gw`` 的二维网格，也可以是长度 ``gh*gw``
    的扁平序列；返回与块同形的 ``H x W`` 二维逐像素权重（float）。
    坐标映射与 :func:`bilinear_matrix_1d` 的解析式完全一致。
    """
    w, h = parse_mode(mode)
    geom = _geometry(w, h)
    if grid and isinstance(grid[0], (list, tuple)):
        flat = [float(v) for row in grid for v in row]
    else:
        flat = [float(v) for v in grid]
    if len(flat) != geom.g:
        raise InvalidBlock(
            "权重网格长度 %d 与模式 %s 要求的 %d（%dx%d）不符"
            % (len(flat), "%dx%d" % (w, h), geom.g, geom.gh, geom.gw)
        )
    weights = bilinear_up_flat(geom, flat)
    return [weights[y * w:(y + 1) * w] for y in range(h)]


# ---------------------------------------------------------------------------
# 块校验 / 归一化
# ---------------------------------------------------------------------------


def _is_real_number(value: Any) -> bool:
    # bool 是 int 子类；块数据里布尔按 0/1 数值接受。
    return isinstance(value, (int, float))


def _check_block(block: Any, w: int, h: int, channels: int) -> list[list[float]]:
    """校验块并返回按通道拆分的扁平像素平面 ``planes[c]``（长度 w*h）。

    只通过合法下标 / 迭代读取 ``block``，不写入输入。标量单元在
    ``channels=3/4`` 时按灰度广播（4 通道 alpha=1）；``channels=1``
    时接受标量或长度 1 的向量。

    标量通道走行级 ``map(float, ...)`` 快路径（1 万块、12x12 时
    校验是热路径主体）；任何结构/数值异常都回退到逐单元的详细
    校验，以抛出分类准确的异常。
    """
    if channels == 3 and _is_channels_first(block, w, h):
        # (3, H, W) 平面堆叠（channels-first）无歧义（C==3 且外层 3 个
        # 平面各为 h x w 数值网格）；转成 HWC 向量块后走常规路径。
        hwc = [[[block[c][y][x] for c in range(3)] for x in range(w)]
               for y in range(h)]
        return _check_block_cells(hwc, w, h, channels)

    if channels == 1:
        fast = _check_scalar_fast(block, w, h)
        if fast is not None:
            return fast
    else:
        fast = _check_vector_fast(block, w, h, channels)
        if fast is not None:
            return fast
    return _check_block_cells(block, w, h, channels)


def _is_channels_first(block: Any, w: int, h: int) -> bool:
    """判断是否为 ``(3, H, W)`` 的三个标量平面堆叠（仅 C==3 时调用）。"""
    if not isinstance(block, (list, tuple)) or len(block) != 3:
        return False
    for plane in block:
        if not isinstance(plane, (list, tuple)) or len(plane) != h:
            return False
        for row in plane:
            if not isinstance(row, (list, tuple)) or len(row) != w:
                return False
            for value in row:
                if not _is_real_number(value):
                    return False
    return True


def _check_scalar_fast(block: Any, w: int, h: int) -> list[list[float]] | None:
    """ch=1 快路径：成功返回 ``[flat]``；遇到非标量/坏值返回 None 走详细路径。"""
    if isinstance(block, (str, bytes, dict)):
        return None
    try:
        rows = len(block)
    except TypeError:
        return None
    if rows == 0 or rows != h:
        # 形状错误由详细路径抛出带行号的准确异常。
        return None
    flat: list[float] = []
    is_finite = math.isfinite
    for y in range(rows):
        row = block[y]
        if isinstance(row, (str, bytes, dict)):
            return None
        try:
            if len(row) != w:
                return None
            flat.extend(map(float, row))
        except (TypeError, ValueError):
            # 行内含有向量/字符串/None 等：交给逐单元校验分类报错。
            return None
    for k, value in enumerate(flat):
        if not is_finite(value):
            raise NonFiniteValue(
                "block[%d][%d] 含非有限数值 %r（NaN/Inf 不允许）"
                % (k // w, k % w, value)
            )
    return [flat]


def _check_vector_fast(block: Any, w: int, h: int,
                        channels: int) -> list[list[float]] | None:
    """ch=3/4 快路径：单元为等长向量或标量广播时一次性收集；否则回退。"""
    if isinstance(block, (str, bytes, dict)):
        return None
    try:
        rows = len(block)
    except TypeError:
        return None
    if rows == 0 or rows != h:
        return None
    planes: list[list[float]] = [[] for _ in range(channels)]
    is_finite = math.isfinite
    for y in range(rows):
        row = block[y]
        if isinstance(row, (str, bytes, dict)):
            return None
        try:
            if len(row) != w:
                return None
        except TypeError:
            return None
        for x in range(w):
            cell = row[x]
            if _is_real_number(cell):
                # 标量灰度广播：RGB 三通道同值；RGBA 的 alpha 取 1。
                value = float(cell)
                planes[0].append(value)
                planes[1].append(value)
                planes[2].append(value)
                if channels == 4:
                    planes[3].append(1.0)
            elif isinstance(cell, (list, tuple)) and len(cell) == channels:
                try:
                    values = [float(v) for v in cell]
                except (TypeError, ValueError):
                    return None
                for c in range(channels):
                    planes[c].append(values[c])
            else:
                return None
    for c in range(channels):
        for k, value in enumerate(planes[c]):
            if not is_finite(value):
                raise NonFiniteValue(
                    "block[%d][%d][%d] 含非有限数值 %r（NaN/Inf 不允许）"
                    % (k // w, k % w, c, value)
                )
    return planes


def _check_block_cells(block: Any, w: int, h: int, channels: int) -> list[list[float]]:
    """逐单元详细校验（错误分类准确；慢路径 / 多通道路径）。"""
    if isinstance(block, (str, bytes, dict)):
        raise InvalidBlock("block 必须是行的序列（嵌套列表/元组），得到 %s"
                           % type(block).__name__)
    try:
        rows = len(block)
    except TypeError:
        raise InvalidBlock("block 必须是行的序列（嵌套列表/元组），得到 %r"
                           % type(block).__name__)
    if rows == 0:
        raise InvalidBlock("block 不能为空（至少需要 %d 行）" % h)
    if rows != h:
        raise InvalidBlock(
            "block 有 %d 行，但块模式要求 %d 行（模式 %dx%d）"
            % (rows, h, w, h)
        )

    planes: list[list[float]] = [[] for _ in range(channels)]
    is_finite = math.isfinite

    for y in range(rows):
        row = block[y]
        if isinstance(row, (str, bytes, dict)):
            raise InvalidBlock("block 第 %d 行必须是列的序列" % y)
        try:
            cols = len(row)
        except TypeError:
            raise InvalidBlock("block 第 %d 行必须是列的序列" % y)
        if cols != w:
            raise InvalidBlock(
                "block 第 %d 行有 %d 列，但块模式要求 %d 列（模式 %dx%d）"
                % (y, cols, w, w, h)
            )

        for x in range(cols):
            cell = row[x]
            _collect_cell(cell, y, x, channels, planes, is_finite)

    return planes


def _collect_cell(cell: Any, y: int, x: int, channels: int,
                  planes: list[list[float]], is_finite) -> None:
    """把一个像素单元归一化并追加到各通道平面。"""
    if _is_real_number(cell):
        value = float(cell)
        if not is_finite(value):
            raise NonFiniteValue(
                "block[%d][%d] 含非有限数值 %r（NaN/Inf 不允许）" % (y, x, cell)
            )
        if channels == 1:
            planes[0].append(value)
        elif channels == 3:
            planes[0].append(value)
            planes[1].append(value)
            planes[2].append(value)
        else:  # 4 通道：标量视为不透明灰度 RGBA
            planes[0].append(value)
            planes[1].append(value)
            planes[2].append(value)
            planes[3].append(1.0)
        return

    if isinstance(cell, (str, bytes, dict)):
        raise InvalidChannelCount(
            "block[%d][%d] 的像素不是数值或通道向量：%r" % (y, x, cell)
        )
    try:
        cell_len = len(cell)
    except TypeError:
        raise InvalidBlock(
            "block[%d][%d] 既不是数值也不是通道向量：%r" % (y, x, cell)
        )

    if channels == 1:
        if cell_len != 1:
            raise InvalidChannelCount(
                "block[%d][%d] 有 %d 个通道，但 Astc 声明 channels=1"
                % (y, x, cell_len)
            )
        raw = cell[0]
        if not _is_real_number(raw):
            raise InvalidBlock("block[%d][%d][0] 不是有限数值：%r" % (y, x, raw))
        value = float(raw)
        if not is_finite(value):
            raise NonFiniteValue("block[%d][%d][0] 含非有限数值 %r" % (y, x, raw))
        planes[0].append(value)
        return

    if cell_len != channels:
        raise InvalidChannelCount(
            "block[%d][%d] 有 %d 个通道，但 Astc 声明 channels=%d（通道数不一致）"
            % (y, x, cell_len, channels)
        )
    for c in range(channels):
        raw = cell[c]
        if not _is_real_number(raw):
            raise InvalidBlock(
                "block[%d][%d][%d] 不是有限数值：%r" % (y, x, c, raw)
            )
        value = float(raw)
        if not is_finite(value):
            raise NonFiniteValue(
                "block[%d][%d][%d] 含非有限数值 %r" % (y, x, c, raw)
            )
        planes[c].append(value)


# ---------------------------------------------------------------------------
# 两两最小二乘端点 + 交替迭代
# ---------------------------------------------------------------------------


class _FitResult:
    """一个块的共享网格拟合结果。"""

    __slots__ = ("grid", "weights", "endpoints", "residual", "history", "iters")

    def __init__(self) -> None:
        self.grid: list[float] = []          # 扁平权重网格 G（长度 g）
        self.weights: list[float] = []       # U G（长度 n，逐像素共享权重）
        self.endpoints: list[tuple[float, float]] = []  # 每通道 (E0, E1)
        self.residual: float = 0.0
        self.history: list[float] = []       # 每轮池化 RMS（单调不增）
        self.iters: int = 0


def solve_endpoints_ls(weights: Sequence[float], values: Sequence[float],
                       lo: float, hi: float) -> tuple[float, float, float]:
    """两变量（两两）最小二乘：``p_i ≈ E0*(1-w_i) + E1*w_i``。

    设计矩阵两列为 ``(1-w_i, w_i)``，对每个通道的样本对 ``(w_i, p_i)``
    解 2x2 正规方程。返回 ``(E0, E1, SSE)``；权重恒为常数导致秩退化时
    回退到包围盒端点 ``(lo, hi)``（确定、安全）。
    """
    n = len(values)
    sw = math.fsum(weights)
    sww = _sumprod(weights, weights)
    swv = _sumprod(weights, values)
    sv = math.fsum(values)
    svv = _sumprod(values, values)

    s00 = n - 2.0 * sw + sww       # Σ (1-w)^2
    s01 = sw - sww                 # Σ (1-w) w
    s11 = sww                      # Σ w^2
    t0 = sv - swv                  # Σ (1-w) p
    t1 = swv                       # Σ w p
    det = s00 * s11 - s01 * s01

    e0, e1 = lo, hi
    if abs(det) > 1e-18:
        cand0 = (t0 * s11 - t1 * s01) / det
        cand1 = (s00 * t1 - s01 * t0) / det
        if math.isfinite(cand0) and math.isfinite(cand1):
            e0, e1 = cand0, cand1

    span = e1 - e0
    # 闭式 SSE（展开平方和，避免逐像素残差的额外一遍）。
    sse = (svv - 2.0 * e0 * sv - 2.0 * span * swv
           + n * e0 * e0
           + 2.0 * e0 * span * sw
           + span * span * sww)
    if sse < 0.0:
        sse = 0.0  # 浮点舍入可能给出微小负值
    return e0, e1, sse


def fit_block(planes: Sequence[Sequence[float]], geom: _Geometry,
              max_iter: int = 8, tol: float = 1e-12) -> _FitResult:
    """对一个块（C 个通道平面）做共享权重网格的交替最小二乘拟合。

    残差历史 ``history`` 为每轮端点最优下的池化 RMS；坐标下降保证
    数学上单调不增，浮点实现中一旦出现不降反升就停止并保留上一最优，
    因此对外可见的历史序列严格非增。
    """
    n = geom.n
    channels = len(planes)
    result = _FitResult()

    lo = [min(p) for p in planes]
    hi = [max(p) for p in planes]
    if all(hi[c] == lo[c] for c in range(channels)):
        # 常量块：任何权重都可重建该常量；取确定的 0.5 网格平凡解。
        result.grid = [0.5] * geom.g
        result.weights = [0.5] * n
        result.endpoints = [(lo[c], lo[c]) for c in range(channels)]
        result.residual = 0.0
        result.history = [0.0]
        result.iters = 1
        return result

    # D p_c 每通道只算一次；D 1 按模式缓存。
    proj = [geom.down(planes[c]) for c in range(channels)]
    unit = geom.unit if geom.unit is not None else geom.down([1.0] * n)
    ng = geom.g

    grid = [0.5] * ng  # 朴素初值：常数权重网格
    history: list[float] = []
    best: tuple[float, list[float], list[float], list[float], list[float]] | None = None
    prev_res: float | None = None

    for iteration in range(max(1, max_iter)):
        weights = geom.up(grid)

        sse_total = 0.0
        e0s: list[float] = []
        e1s: list[float] = []
        for c in range(channels):
            e0, e1, sse = solve_endpoints_ls(
                weights, planes[c], lo[c], hi[c]
            )
            e0s.append(e0)
            e1s.append(e1)
            sse_total += sse

        residual = math.sqrt(sse_total / (channels * n))
        if not math.isfinite(residual):
            break
        if prev_res is not None and residual > prev_res:
            # 浮点噪声导致的上升：不记录本轮，保留上一最优状态。
            break

        history.append(residual)
        prev_res = residual
        best = (residual, e0s, e1s, list(grid), list(weights))
        result.iters = iteration + 1

        if residual <= 1e-15:
            break
        if (len(history) >= 2
                and abs(history[-2] - residual) <= tol * max(1.0, abs(history[-2]))):
            break

        # 给定端点的共享网格加权最小二乘更新：
        # G = D * Σ_c [span_c * (p_c - E0_c)] / Σ_c span_c^2
        numerator = [0.0] * ng
        denominator = 0.0
        for c in range(channels):
            span = e1s[c] - e0s[c]
            denominator += span * span
            pc = proj[c]
            e0 = e0s[c]
            for k in range(ng):
                numerator[k] += span * (pc[k] - e0 * unit[k])
        if denominator <= 0.0:
            break
        inv_den = 1.0 / denominator
        grid = [numerator[k] * inv_den for k in range(ng)]

    if best is None:
        # 理论不可达（第一轮总会记录）；兜底为包围盒中点平凡解。
        result.grid = [0.5] * ng
        result.weights = [0.5] * n
        result.endpoints = [(lo[c], hi[c]) for c in range(channels)]
        sse = sum(sum((v - (lo[c] + hi[c]) * 0.5) ** 2 for v in planes[c])
                  for c in range(channels))
        result.residual = math.sqrt(sse / (channels * n))
        result.history = [result.residual]
        result.iters = 1
        return result

    result.residual, e0s, e1s, result.grid, result.weights = best
    result.endpoints = [(e0s[c], e1s[c]) for c in range(channels)]
    result.history = history
    return result


# ---------------------------------------------------------------------------
# 确定性夹具（供测试 / 基准使用，仅标准库 random）
# ---------------------------------------------------------------------------


def make_structured_block(seed: int, channels: int = 1, kind: str = "axis",
                          mode: Any = "4x4") -> list:
    """生成确定性的结构化块（测试夹具 / 性能基准）。

    ``kind="axis"``：沿随机空间主轴的光栅渐变 + 小幅高斯噪声（友好的
    权重插值输入，值裁剪到 [0,1]）；``kind="random"``：均匀随机块；
    ``kind="bilinear"``：由随机权重网格 + 端点按双线性模型精确合成
    （用于近无损往返核对）。
    """
    w, h = parse_mode(mode)
    rnd = random.Random(seed)
    if kind == "random":
        if channels == 1:
            return [[rnd.random() for _ in range(w)] for _ in range(h)]
        return [[[rnd.random() for _ in range(channels)]
                 for _ in range(w)] for _ in range(h)]

    if kind == "bilinear":
        return make_bilinear_block(seed, mode=mode, channels=channels)

    # axis：共享空间方向上的渐变；每通道独立基色与幅度。
    axis = [rnd.uniform(-1.0, 1.0) for _ in range(2)]
    norm = math.hypot(axis[0], axis[1]) or 1.0
    ax, ay = axis[0] / norm, axis[1] / norm
    bases = [rnd.random() for _ in range(channels)]
    scales = [rnd.uniform(0.6, 1.3) for _ in range(channels)]
    grid = []
    for y in range(h):
        row = []
        for x in range(w):
            t = (x / max(1, w - 1) - 0.5) * ax + (y / max(1, h - 1) - 0.5) * ay
            cell = []
            for c in range(channels):
                noise = rnd.gauss(0.0, 0.02)
                value = bases[c] + t * scales[c] * 1.2 + noise
                cell.append(min(1.0, max(0.0, value)))
            row.append(cell[0] if channels == 1 else cell)
        grid.append(row)
    return grid


def make_bilinear_block(seed: int, mode: Any = "4x4", channels: int = 1,
                        grid_range: tuple[float, float] = (0.0, 1.0)) -> list:
    """按 ``p_c = E0_c + (E1_c-E0_c) * bilinear(G)`` 精确合成一个块。

    权重网格与端点均由种子确定性生成；该块位于本实现模型的精确流形上，
    解码应达到机器精度量级的往返误差。
    """
    w, h = parse_mode(mode)
    gw, gh = weight_grid_dims(mode)
    rnd = random.Random(seed)
    g_lo, g_hi = grid_range
    grid2d = [[rnd.uniform(g_lo, g_hi) for _ in range(gw)] for _ in range(gh)]
    weights = bilinear_upsample("%dx%d" % (w, h), grid2d)
    e0 = [rnd.uniform(-0.5, 0.5) for _ in range(channels)]
    e1 = [rnd.uniform(0.5, 1.5) for _ in range(channels)]
    block = []
    for y in range(h):
        row = []
        for x in range(w):
            wgt = weights[y][x]
            if channels == 1:
                row.append(e0[0] + (e1[0] - e0[0]) * wgt)
            else:
                row.append([e0[c] + (e1[c] - e0[c]) * wgt for c in range(channels)])
        block.append(row)
    return block


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class Astc:
    """ASTC 块权重插值解码器。

    Parameters
    ----------
    mode : str | tuple | Astc
        块模式，如 ``"4x4"``、``"8x6"``、``"12x12"``；决定块尺寸与
        权重网格尺寸（解析式 ``ceil(W/2) x ceil(H/2)``）。
    channels : int
        每像素通道数，只接受 ``1``（标量/灰度，默认）、``3``（RGB）、
        ``4``（RGBA）。标量块在 3/4 通道下自动灰度广播。
    iterations : int
        端点/网格交替最小二乘的最大迭代轮数（默认 8）。
    tol : float
        残差相对收敛容差。
    """

    def __init__(self, mode: Any, channels: int = 1,
                 iterations: int = 8, tol: float = 1e-12):
        self._bw, self._bh = parse_mode(mode)

        if isinstance(channels, bool) or not isinstance(channels, int):
            raise InvalidChannelCount(
                "非法通道数 channels=%r（%s）：必须是整数 1、3 或 4"
                % (channels, type(channels).__name__)
            )
        if channels not in LEGAL_CHANNELS:
            raise InvalidChannelCount(
                "非法通道数 channels=%d：imgastc 只支持 %s"
                % (channels, LEGAL_CHANNELS)
            )
        if isinstance(iterations, bool) or not isinstance(iterations, int):
            raise ValueError("iterations 必须是正整数，得到 %r" % (iterations,))
        if iterations < 1:
            raise ValueError("iterations 必须 >= 1，得到 %d" % iterations)
        if not isinstance(tol, (int, float)) or isinstance(tol, bool) or tol < 0:
            raise ValueError("tol 必须是非负数值，得到 %r" % (tol,))

        self._channels = channels
        self._iterations = iterations
        self._tol = float(tol)
        self._geom = _geometry(self._bw, self._bh)
        self._mode = "%dx%d" % (self._bw, self._bh)

    # ------------------------------------------------------------- 元数据
    def mode(self) -> str:
        """返回规范化块模式字符串（如 ``'4x4'``）。"""
        return self._mode

    def block_size(self) -> tuple[int, int]:
        """返回块尺寸 ``(W, H)``。"""
        return (self._bw, self._bh)

    def grid_size(self) -> tuple[int, int]:
        """返回权重网格尺寸 ``(gw, gh)``（块模式的解析函数）。"""
        return (self._geom.gw, self._geom.gh)

    def grid_dims(self) -> tuple[int, int]:
        """:meth:`grid_size` 的别名。"""
        return self.grid_size()

    def channels(self) -> int:
        """返回声明的通道数。"""
        return self._channels

    def iterations(self) -> int:
        """返回最大交替迭代轮数。"""
        return self._iterations

    @staticmethod
    def grid_dims_for(mode: Any) -> tuple[int, int]:
        """块模式 -> 权重网格尺寸解析式（无需构造实例）。"""
        return weight_grid_dims(mode)

    @staticmethod
    def grid_dims_analytic(mode: Any) -> tuple[float, float]:
        """块模式 -> 浮点网格尺寸解析式（``(W+1)/2, (H+1)/2``）。"""
        return grid_dims_analytic(mode)

    # ------------------------------------------------------------- 内部
    def _analyze(self, block: Any, iterations: int | None = None) -> _FitResult:
        planes = _check_block(block, self._bw, self._bh, self._channels)
        limit = self._iterations if iterations is None else int(iterations)
        if limit < 1:
            raise ValueError("iterations 必须 >= 1")
        return fit_block(planes, self._geom, max_iter=limit, tol=self._tol)

    @staticmethod
    def _grid_2d(flat: Sequence[float], gw: int, gh: int) -> list[list[float]]:
        return [list(flat[y * gw:(y + 1) * gw]) for y in range(gh)]

    def _pixel_2d(self, flat: Sequence[Any]) -> list[list[Any]]:
        w = self._bw
        return [list(flat[y * w:(y + 1) * w]) for y in range(self._bh)]

    def _decode_flat(self, fit: _FitResult) -> list[Any]:
        n = self._geom.n
        if self._channels == 1:
            (e0, e1) = fit.endpoints[0]
            span = e1 - e0
            if span == 0.0:
                return [float(e0)] * n
            return [float(e0 + span * w) for w in fit.weights]
        out: list[Any] = []
        for i in range(n):
            w = fit.weights[i]
            cell = []
            for c, (e0, e1) in enumerate(fit.endpoints):
                span = e1 - e0
                cell.append(float(e0 if span == 0.0 else e0 + span * w))
            out.append(cell)
        return out

    # ------------------------------------------------------------- 题面 API
    def grid(self, block: Any, iterations: int | None = None) -> list:
        """返回按块模式尺寸的权重网格（``gh x gw`` 的 float 二维列表）。

        网格是块像素权重经双线性算子最小二乘压缩的结果；多通道块共享
        同一网格（ASTC 语义）。
        """
        fit = self._analyze(block, iterations)
        return self._grid_2d(fit.grid, self._geom.gw, self._geom.gh)

    def weights(self, block: Any, iterations: int | None = None) -> list:
        """返回逐像素权重（权重网格双线性上采样的结果，``H x W`` float）。

        权重与 :meth:`grid`、:meth:`endpoints`、:meth:`decode` 来自同一次
        拟合的一致状态：``decode[y][x] == E0 + (E1-E0) * weights[y][x]``。
        """
        fit = self._analyze(block, iterations)
        return self._pixel_2d(fit.weights)

    def decode(self, block: Any, iterations: int | None = None) -> list:
        """解码块，返回与输入同形的 ``H x W`` 网格。

        标量单元输入返回 ``H x W`` float；向量单元输入返回
        ``H x W`` 的 ``channels`` 维 float 列表。不修改输入。
        """
        fit = self._analyze(block, iterations)
        return self._pixel_2d(self._decode_flat(fit))

    def endpoints(self, block: Any, iterations: int | None = None) -> list:
        """返回两两最小二乘求得的端点。

        * ``channels=1``（标量块）：返回 ``[E0, E1]``，两个 float；
        * ``channels=3/4``：返回 ``[E0, E1]``，每个是 C 维 float 列表
          （即 ``[E0_vector, E1_vector]``）。

        端点是对 :meth:`weights` 给出的逐像素权重做两变量最小二乘的
        闭式解（可独立复算）。
        """
        fit = self._analyze(block, iterations)
        if self._channels == 1:
            e0, e1 = fit.endpoints[0]
            return [float(e0), float(e1)]
        return [[float(e0) for e0, _ in fit.endpoints],
                [float(e1) for _, e1 in fit.endpoints]]

    def endpoint_vectors(self, block: Any, iterations: int | None = None) -> list:
        """总是返回 ``[E0, E1]``，其中每个端点是长度 ``channels`` 的向量。"""
        fit = self._analyze(block, iterations)
        return [[float(e0) for e0, _ in fit.endpoints],
                [float(e1) for _, e1 in fit.endpoints]]

    def residual(self, block: Any, iterations: int | None = None) -> float:
        """返回最终重建残差（全部标量分量的池化 RMS，float）。"""
        fit = self._analyze(block, iterations)
        return float(fit.residual)

    def residuals(self, block: Any, iterations: int | None = None) -> list[float]:
        """返回交替迭代的残差历史（单调不增的 float 序列）。"""
        fit = self._analyze(block, iterations)
        return [float(r) for r in fit.history]

    # 可测别名。
    residual_history = residuals
    trace = residuals

    def fit(self, block: Any, iterations: int | None = None) -> dict:
        """返回完整拟合报告（网格/权重/端点/残差历史/迭代数/几何尺寸）。"""
        fit = self._analyze(block, iterations)
        return {
            "mode": self._mode,
            "block_size": (self._bw, self._bh),
            "grid_size": (self._geom.gw, self._geom.gh),
            "channels": self._channels,
            "grid": self._grid_2d(fit.grid, self._geom.gw, self._geom.gh),
            "weights": self._pixel_2d(fit.weights),
            "endpoints": self.endpoints(block, iterations),
            "endpoint_vectors": [
                [float(e0) for e0, _ in fit.endpoints],
                [float(e1) for _, e1 in fit.endpoints],
            ],
            "residual": float(fit.residual),
            "history": [float(r) for r in fit.history],
            "iterations_used": int(fit.iters),
        }

    # ------------------------------------------------------------- 批量
    def decode_blocks(self, blocks: Sequence[Any], iterations: int | None = None) -> list:
        """逐块解码，返回与 ``blocks`` 等长的结果列表。"""
        return [self.decode(b, iterations=iterations) for b in blocks]

    def batch_roundtrip_rmse(self, blocks: Sequence[Any]) -> float:
        """一批块的整体往返 RMSE（按全部标量分量 pooled，直接走公开 decode）。"""
        total_sse = 0.0
        total_n = 0
        for block in blocks:
            decoded = self.decode(block)
            for y in range(self._bh):
                for x in range(self._bw):
                    src = block[y][x]
                    dst = decoded[y][x]
                    if isinstance(src, (list, tuple)):
                        for c in range(self._channels):
                            diff = float(src[c]) - float(dst[c])
                            total_sse += diff * diff
                            total_n += 1
                    else:
                        diff = float(src) - float(dst)
                        total_sse += diff * diff
                        total_n += 1
        return math.sqrt(total_sse / total_n) if total_n else 0.0
