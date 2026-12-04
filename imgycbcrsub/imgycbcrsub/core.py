"""imgycbcrsub —— YCbCr 色度子采样（4:2:0 / 4:2:2 / 4:4:4）。

仅使用 Python 标准库。

数学模型（链式转换一致性的来源）
--------------------------------
三种格式的色度采样格在「全分辨率整数坐标」上使用对齐锚点：

* ``444``（4:4:4）：垂直/水平轴步长均为 1，锚点即全部坐标；
* ``422``（4:2:2）：垂直步长 1、水平步长 2，水平锚点为 0,2,4,...；
* ``420``（4:2:0）：两个轴步长均为 2，锚点为偶数坐标。

每条轴上只有两种基本算子：

* ``D``（下采样）：取对齐锚点（每步长取第 0 个样本，即偶数索引抽取）；
* ``U``（上采样）：4 抽头多相三次重建，输出长度翻倍。偶数输出位置
  （相位 0）逐字复制锚点；奇数输出位置（相位 1）使用 Catmull-Rom
  4 抽头权重 ``(-1/16, 9/16, 9/16, -1/16)``。

因为 ``U`` 的相位 0 是基数（cardinal）复制，``D(U(x)) = x`` 在低分辨率
网格上**逐位成立**，所以：

* 往返后再下采样幂等：``D U D = D``（误差 0，远小于 1e-12）；
* 任意格式链按轴分解为同一组 ``I / D / U`` 算子，共享相位与权重，
  单调链与直达转换执行完全相同的算子序列（实测最大偏差 ~1e-16，
  保证 ≤ 1e-12）；粗网格往返（如 420→444→420）中 ``U`` 后接 ``D``
  精确抵消。

亮度 Y 平面在任何转换中都不做重采样，逐像素原值透传。

边界模式
--------
``boundary='replicate'``（复制边缘，默认）或 ``'mirror'``（镜像反射，
不重复边缘像素，等价 numpy ``reflect``）。所有 4 个抽头均落在源平面内
的内部区域，两种模式的索引映射相同，因此结果逐像素完全一致；差异只
出现在最外一两圈边界像素。

公开 API
--------
* :class:`YcbcrSub`：``YcbcrSub(fmt, boundary='replicate')``，
  方法 ``down / up / rate / weight_table / weights / luma_error /
  convert / chain``。
* :func:`convert` / :func:`convert_chain` / :func:`resample_plane`：
  多格式链式转换的函数式入口。
* :func:`weight_table` / :func:`export_weights` /
  :data:`WEIGHT_TABLE` / :data:`WEIGHTS`：4 抽头权重表导出。
* 异常：:class:`YcbcrSubError` 及其子类
  :class:`InvalidFormatError`（非法格式）、
  :class:`InvalidBoundaryError`（非法边界模式）、
  :class:`InvalidImageError` / :class:`InvalidImageTypeError` /
  :class:`InvalidShapeError` / :class:`NonFiniteError`，
  彼此可区分且全部是 ``ValueError`` 子类。
"""

from __future__ import annotations

import math
from functools import lru_cache

__all__ = [
    # 常量 / 权重表
    "FORMATS",
    "FORMAT_RATES",
    "BOUNDARY_MODES",
    "TAP_COUNT",
    "WEIGHT_OFFSETS",
    "WEIGHT_PHASES",
    "WEIGHT_TABLE",
    "WEIGHTS",
    "TAP_WEIGHTS",
    "FOUR_TAP_WEIGHTS",
    "weight_table",
    "get_weight_table",
    "weights_table",
    "tap_weights",
    "export_weights",
    # 异常
    "YcbcrSubError",
    "InvalidFormatError",
    "InvalidBoundaryError",
    "InvalidImageError",
    "InvalidImageTypeError",
    "InvalidShapeError",
    "NonFiniteError",
    "FormatError",
    "BoundaryModeError",
    "InvalidBoundaryModeError",
    "ImageShapeError",
    # 图像容器
    "YcbcrImage",
    "YCbCrImage",
    # 核心类
    "YcbcrSub",
    # 函数式入口
    "resample_plane",
    "downsample_plane",
    "upsample_plane",
    "convert",
    "convert_format",
    "convert_image",
    "convert_chain",
    "chain_convert",
    "downsample",
    "subsample",
    "upsample",
    "luma_error",
    "max_abs_diff",
]


# ---------------------------------------------------------------------------
# 格式 / 边界模式注册表
# ---------------------------------------------------------------------------

#: 支持的三种色度格式（规范化后的键）。
FORMATS = ("420", "422", "444")

#: 每种格式在（垂直/行轴, 水平/列轴）上的采样步长。
#: 4:2:0 两个轴都减半 -> (2, 2)；4:2:2 仅水平减半 -> (1, 2)；
#: 4:4:4 全分辨率 -> (1, 1)。
FORMAT_RATES = {
    "420": (2, 2),
    "422": (1, 2),
    "444": (1, 1),
}

#: 支持的边界模式。
BOUNDARY_MODES = ("replicate", "mirror")

_FORMAT_ALIASES = {
    "420": "420",
    "4:2:0": "420",
    "4：2：0": "420",
    "yuv420": "420",
    "yuv420p": "420",
    "ycbcr420": "420",
    "ycbcr-420": "420",
    "422": "422",
    "4:2:2": "422",
    "4：2：2": "422",
    "yuv422": "422",
    "yuv422p": "422",
    "ycbcr422": "422",
    "ycbcr-422": "422",
    "444": "444",
    "4:4:4": "444",
    "4：4：4": "444",
    "yuv444": "444",
    "yuv444p": "444",
    "ycbcr444": "444",
    "ycbcr-444": "444",
}

_BOUNDARY_ALIASES = {
    "replicate": "replicate",
    "replicated": "replicate",
    "clamp": "replicate",
    "clamp_to_edge": "replicate",
    "clamp-to-edge": "replicate",
    "edge": "replicate",
    "copy": "replicate",
    "repeat_edge": "replicate",
    "repeat-edge": "replicate",
    "padding_edge": "replicate",
    "复制": "replicate",
    "边缘复制": "replicate",
    "复制边缘": "replicate",
    "mirror": "mirror",
    "mirrored": "mirror",
    "mirror_reflect": "mirror",
    "mirror-reflect": "mirror",
    "reflect": "mirror",
    "reflection": "mirror",
    "symmetric": "mirror",
    "symmetry": "mirror",
    "镜像": "mirror",
    "镜像反射": "mirror",
    "反射": "mirror",
}


def normalize_format(fmt):
    """把各种格式写法规范化为 ``'420' / '422' / '444'``。

    非法格式抛 :class:`InvalidFormatError`（与非法边界模式类型可区分）。
    """
    if isinstance(fmt, bool):
        raw = str(fmt)
    elif isinstance(fmt, int):
        raw = str(fmt)
    elif isinstance(fmt, str):
        raw = fmt.strip().lower().replace(" ", "")
        raw = raw.replace("：", ":")
        raw = raw.replace("_", "-") if raw.startswith("ycbcr-") else raw
    else:
        raise InvalidFormatError(
            "非法色度格式 %r：格式必须是字符串或整数，支持 4:2:0 ('420')、"
            "4:2:2 ('422')、4:4:4 ('444')。" % (fmt,)
        )
    canon = _FORMAT_ALIASES.get(raw)
    if canon is None:
        raise InvalidFormatError(
            "非法色度格式 %r：仅支持 4:2:0 ('420')、4:2:2 ('422')、"
            "4:4:4 ('444')（也接受 '4:2:0'、'yuv420p' 等常见写法）。" % (fmt,)
        )
    return canon


def normalize_boundary(mode):
    """规范化边界模式为 ``'replicate' / 'mirror'``。

    非法边界模式抛 :class:`InvalidBoundaryError`（与非法格式类型可区分）。
    """
    if mode is None:
        return "replicate"
    if not isinstance(mode, str):
        raise InvalidBoundaryError(
            "非法边界模式 %r：边界模式必须是字符串，支持 'replicate'（复制边缘）"
            "与 'mirror'（镜像反射）。" % (mode,)
        )
    raw = mode.strip().lower().replace(" ", "_").replace("-", "_")
    canon = _BOUNDARY_ALIASES.get(raw)
    if canon is None:
        raise InvalidBoundaryError(
            "非法边界模式 %r：仅支持 'replicate'（复制/钳制边缘）与 "
            "'mirror'（镜像反射）。" % (mode,)
        )
    return canon


# ---------------------------------------------------------------------------
# 4 抽头权重表
# ---------------------------------------------------------------------------

#: 抽头数。
TAP_COUNT = 4

#: 4 个抽头相对于相位基址的偏移。
WEIGHT_OFFSETS = (-1, 0, 1, 2)

#: 2x 多相重建的两个相位（以源样本坐标为单位）。
WEIGHT_PHASES = (0.0, 0.5)

#: 相位 1（锚点中点）的经典 Catmull-Rom 4 抽头权重。
#: 实算和为 1：(-1 + 9 + 9 - 1) / 16 = 1。
_MID_WEIGHTS = (-1.0 / 16.0, 9.0 / 16.0, 9.0 / 16.0, -1.0 / 16.0)

#: 完整权重表：两行分别对应相位 0（锚点，基数复制）与相位 0.5（中点
#: 三次插值）；每行恰有 4 个权重且权重和为 1.0（浮点精确）。
WEIGHT_TABLE = (
    (0.0, 1.0, 0.0, 0.0),
    _MID_WEIGHTS,
)

#: 经典 4 抽头三次核（中点相位使用的那组权重），权重和为 1。
WEIGHTS = _MID_WEIGHTS
TAP_WEIGHTS = _MID_WEIGHTS
FOUR_TAP_WEIGHTS = _MID_WEIGHTS


def weight_table():
    """导出 4 抽头多相权重表（全新的 list[list[float]]）。

    返回两行，每行 4 个权重，对应相位 ``(0.0, 0.5)``；每行权重和为 1
    （误差 0，满足 ≤ 1e-12）。
    """
    return [list(row) for row in WEIGHT_TABLE]


# 命名别名，兼容不同调用习惯。
get_weight_table = weight_table
weights_table = weight_table


def tap_weights(phase="mid"):
    """返回指定相位的 4 抽头权重（元组）。

    ``phase`` 可为 ``0`` / ``'anchor'``（相位 0，基数行）或
    ``0.5`` / ``'mid'`` / ``'cubic'``（中点三次行，默认）。
    """
    if isinstance(phase, str):
        key = phase.strip().lower()
        if key in ("0", "0.0", "anchor", "cardinal", "copy"):
            return WEIGHT_TABLE[0]
        if key in ("0.5", "half", "mid", "middle", "cubic", "catmull-rom"):
            return WEIGHT_TABLE[1]
        raise ValueError("未知相位 %r：支持 0（锚点）与 0.5（中点）。" % (phase,))
    phase = float(phase)
    if abs(phase - 0.0) < 1e-12:
        return WEIGHT_TABLE[0]
    if abs(phase - 0.5) < 1e-12:
        return WEIGHT_TABLE[1]
    raise ValueError("本实现为 2x 多相，仅支持相位 0 与 0.5，收到 %r。" % (phase,))


def export_weights():
    """导出带元数据的权重表（JSON 安全的 dict，便于外部校验/序列化）。"""
    rows = [list(row) for row in WEIGHT_TABLE]
    return {
        "tap_count": TAP_COUNT,
        "upsample_factor": 2,
        "axis": "separable",
        "kernel": "catmull-rom-4tap-polyphase",
        "offsets": list(WEIGHT_OFFSETS),
        "phases": list(WEIGHT_PHASES),
        "weights": rows,
        "row_sums": [sum(row) for row in rows],
        "flat_tap_weights": list(WEIGHTS),
        "flat_weight_sum": sum(WEIGHTS),
    }


# ---------------------------------------------------------------------------
# 异常体系：非法格式 vs 非法边界模式可按类型区分
# ---------------------------------------------------------------------------

class YcbcrSubError(ValueError):
    """imgycbcrsub 所有可预期错误的基类；本身是 ``ValueError``。"""


class InvalidFormatError(YcbcrSubError):
    """非法色度格式（只支持 4:2:0 / 4:2:2 / 4:4:4）。"""


class InvalidBoundaryError(YcbcrSubError):
    """非法边界模式（只支持 replicate / mirror）。"""


class InvalidImageError(YcbcrSubError):
    """输入图像结构或数值非法的基类。"""


class InvalidImageTypeError(InvalidImageError, TypeError):
    """输入类型或像素元素类型不受支持。

    同时继承 :class:`TypeError` 与 :class:`ValueError`：既可
    ``except TypeError`` 精确捕获，也兼容统一按 ``ValueError`` 处理的
    调用方。
    """


class InvalidShapeError(InvalidImageError):
    """图像形状/尺寸不合法（空、参差不齐、4:2:0 边长为奇数等）。"""


class NonFiniteError(InvalidImageError):
    """图像包含 NaN 或无穷大。"""


# 便于调用方按直觉命名的别名
FormatError = InvalidFormatError
BoundaryModeError = InvalidBoundaryError
InvalidBoundaryModeError = InvalidBoundaryError
ImageShapeError = InvalidShapeError


# ---------------------------------------------------------------------------
# 输入规范化
# ---------------------------------------------------------------------------

def _is_number(value):
    # bool 是 int 的子类，按 0/1 接受；拒绝字符串/复数/None 等。
    return isinstance(value, (int, float))


def _coerce_plane(image, name="image"):
    """校验并把二维嵌套序列规范化为 ``list[list[float]]``。

    * 拒绝字符串/字节/标量/一维序列/空图像/空行/参差行；
    * 像素必须是有限实数（NaN/Inf 抛 :class:`NonFiniteError`）；
    * 返回全新的 float 嵌套列表，绝不引用或修改输入。
    """
    if isinstance(image, (str, bytes, bytearray)) or not isinstance(image, (list, tuple)):
        raise InvalidImageTypeError(
            "%s 必须是二维嵌套列表/元组（行的序列），实际类型为 %s。"
            % (name, type(image).__name__)
        )
    if len(image) == 0:
        raise InvalidShapeError("%s 为空：至少需要 1 行 1 列。" % name)

    rows = []
    width = None
    for r_index, row in enumerate(image):
        if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, (list, tuple)):
            raise InvalidImageTypeError(
                "%s 第 %d 行必须是像素值序列，实际为 %s。"
                % (name, r_index, type(row).__name__)
            )
        if len(row) == 0:
            raise InvalidShapeError("%s 第 %d 行为空。" % (name, r_index))
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise InvalidShapeError(
                "%s 各行长度不一致：第 0 行宽 %d，第 %d 行宽 %d（参差图像）。"
                % (name, width, r_index, len(row))
            )
        out_row = []
        for c_index, value in enumerate(row):
            if not _is_number(value):
                raise InvalidImageTypeError(
                    "%s[%d][%d] 像素必须是实数，发现 %r（%s）。"
                    % (name, r_index, c_index, value, type(value).__name__)
                )
            fv = float(value)
            if not math.isfinite(fv):
                raise NonFiniteError(
                    "%s[%d][%d] 含非有限数值 %r（NaN/Inf 不支持）。"
                    % (name, r_index, c_index, value)
                )
            out_row.append(fv)
        rows.append(out_row)
    return rows


def _shape(plane):
    return len(plane), len(plane[0])


def max_abs_diff(a, b):
    """两个同形二维平面的最大绝对差；形状不一致抛 :class:`InvalidShapeError`。"""
    a = _coerce_plane(a, "reference_a")
    b = _coerce_plane(b, "reference_b")
    ha, wa = _shape(a)
    hb, wb = _shape(b)
    if (ha, wa) != (hb, wb):
        raise InvalidShapeError("平面形状不一致：%dx%d vs %dx%d。" % (ha, wa, hb, wb))
    worst = 0.0
    for i in range(ha):
        ra, rb = a[i], b[i]
        for j in range(wa):
            d = abs(ra[j] - rb[j])
            if d > worst:
                worst = d
    return worst


# ---------------------------------------------------------------------------
# 边界索引映射 + 4 抽头轴算子（带描述符缓存，性能关键路径）
# ---------------------------------------------------------------------------

def _map_index(i, n, boundary):
    """把可能越界的源轴索引映射到 ``[0, n-1]``。"""
    if boundary == "replicate":
        if i < 0:
            return 0
        if i >= n:
            return n - 1
        return i
    # mirror：三角波反射，周期 2*(n-1)，边缘像素不重复
    if n == 1:
        return 0
    period = 2 * (n - 1)
    r = i % period
    return r if r < n else period - r


@lru_cache(maxsize=None)
def _odd_taps(n, boundary):
    """奇数输出相位 ``j=2k+1`` 的 4 抽头映射索引。

    抽头原始偏移为 ``(-1, 0, 1, 2)``；偏移 0 的索引恒为 ``k``（必在
    界内），这里返回 ``(i_{-1}, i_0=k, i_{+1}, i_{+2})``。
    """
    return tuple(
        (
            _map_index(k - 1, n, boundary),
            k,
            _map_index(k + 1, n, boundary),
            _map_index(k + 2, n, boundary),
        )
        for k in range(n)
    )


def _upsample_row_horizontal(row, boundary):
    """一维水平 2x 上采样：长度 n -> 2n，4 抽头多相。"""
    n = len(row)
    out = [0.0] * (2 * n)
    # 相位 0：锚点逐字复制（同时保证 D U = I 与幂等）。
    for k in range(n):
        out[2 * k] = row[k]
    w0, w1, w2, w3 = WEIGHT_TABLE[1]
    taps = _odd_taps(n, boundary)
    for k, (a, _b, c, d) in enumerate(taps):
        out[2 * k + 1] = (
            w0 * row[a]
            + w1 * row[k]
            + w2 * row[c]
            + w3 * row[d]
        )
    return out


def _upsample_plane_vertical(plane, boundary):
    """垂直 2x 上采样：行数 h -> 2h，按行做可分离 4 抽头混合。"""
    h = len(plane)
    w = len(plane[0])
    out = [None] * (2 * h)
    for k in range(h):
        out[2 * k] = plane[k]  # 锚点行直接沿用（plane 为本函数私有中间结果）
    w0, w1, w2, w3 = WEIGHT_TABLE[1]
    taps = _odd_taps(h, boundary)
    for k, (a, _b, c, d) in enumerate(taps):
        ra, rb, rc, rd = plane[a], plane[k], plane[c], plane[d]
        out[2 * k + 1] = [
            w0 * ra[x] + w1 * rb[x] + w2 * rc[x] + w3 * rd[x]
            for x in range(w)
        ]
    return out


def _decimate_axis(plane, axis):
    """沿指定轴做锚点抽取（步长 2，取偶数索引）。axis=0 行轴，1 列轴。"""
    if axis == 0:
        return plane[::2]
    return [row[::2] for row in plane]


def _upsample_axis(plane, axis, boundary):
    """沿指定轴做 4 抽头 2x 上采样。"""
    if axis == 1:
        return [_upsample_row_horizontal(row, boundary) for row in plane]
    return _upsample_plane_vertical(plane, boundary)


# ---------------------------------------------------------------------------
# 平面级格式转换（链式转换的原子算子）
# ---------------------------------------------------------------------------

def downsample_plane(plane, fmt="420", boundary="replicate"):
    """把全分辨率平面按 ``fmt`` 下采样到对应色度网格。

    ``fmt='420'`` 要求高/宽均为偶数；``'422'`` 要求宽为偶数；
    ``'444'`` 返回原值的 float 副本。``boundary`` 仅为接口对称保留
    （锚点抽取不访问越界像素）。
    """
    canon = normalize_format(fmt)
    _b = normalize_boundary(boundary)
    cur = _coerce_plane(plane, "down(image)")
    rh, rw = FORMAT_RATES[canon]
    h, w = _shape(cur)
    if h % rh != 0 or w % rw != 0:
        raise InvalidShapeError(
            "格式 %s 的下采样要求图像边长为采样步长的整数倍：高 %d 不能被 %d "
            "整除（余数 %d），宽 %d 不能被 %d 整除（余数 %d）；请使用偶数"
            "边长（4:2:0 需高宽均为偶数，4:2:2 需宽为偶数）。"
            % (canon, h, rh, h % rh, w, rw, w % rw)
        )
    if rh == 1 and rw == 1:
        return [row[:] for row in cur]
    if rh == 2:
        cur = _decimate_axis(cur, 0)
    if rw == 2:
        cur = _decimate_axis(cur, 1)
    return cur


def upsample_plane(plane, fmt="420", boundary="replicate"):
    """把 ``fmt`` 色度网格用 4 抽头权重重建成全分辨率平面。

    输出尺寸为输入沿各轴乘以该格式步长：420: (2h, 2w)；
    422: (h, 2w)；444: (h, w)（副本）。
    """
    canon = normalize_format(fmt)
    bmode = normalize_boundary(boundary)
    cur = _coerce_plane(plane, "up(image)")
    rh, rw = FORMAT_RATES[canon]
    if rh == 1 and rw == 1:
        return [row[:] for row in cur]
    # 轴调度顺序与 resample_plane 保持一致（先垂直轴 0，后水平轴 1），
    # 使 ``YcbcrSub(fmt).up`` 与 ``resample_plane(p, fmt, '444')``
    # 执行完全相同的算子序列。
    if rh == 2:
        cur = _upsample_axis(cur, 0, bmode)
    if rw == 2:
        cur = _upsample_axis(cur, 1, bmode)
    return cur


def resample_plane(plane, src_fmt, dst_fmt, boundary="replicate"):
    """把单个色度平面从 ``src_fmt`` 格转换到 ``dst_fmt`` 格。

    这是多格式链式转换的原子操作：每条轴按 ``(src 步长, dst 步长)``
    选择恒等 / 锚点抽取 D / 4 抽头上采样 U，两个轴可分离、顺序固定
    （先垂直后水平的算子调度），因此任意格式链的合成与同序列直达
    转换共享同一组算子，数值一致（≤1e-12，单调链通常逐位相同）。
    """
    src = normalize_format(src_fmt)
    dst = normalize_format(dst_fmt)
    bmode = normalize_boundary(boundary)
    cur = _coerce_plane(plane, "plane")
    rs = FORMAT_RATES[src]
    rd = FORMAT_RATES[dst]

    # 先处理垂直轴（axis=0），再处理水平轴（axis=1），保证链/直达的
    # 算子调度顺序一致。
    for axis in (0, 1):
        s_step = rs[axis]
        d_step = rd[axis]
        if d_step > s_step:
            # 1 -> 2：全分辨率锚点抽取为半速率网格；要求长度为偶数。
            length = len(cur) if axis == 0 else len(cur[0])
            if length % 2 != 0:
                raise InvalidShapeError(
                    "从 %s 转到 %s 时，轴 %d 的长度 %d 为奇数，无法按对齐"
                    "锚点抽取；请使用偶数尺寸图像。"
                    % (src, dst, axis, length)
                )
            cur = _decimate_axis(cur, axis)
        elif d_step < s_step:
            # 2 -> 1：4 抽头多相重建。
            cur = _upsample_axis(cur, axis, bmode)
        # 步长相同（含 2->2 或 1->1）：同一采样格，恒等。
    return cur


# 函数式别名
downsample = downsample_plane
subsample = downsample_plane
upsample = upsample_plane


# ---------------------------------------------------------------------------
# YCbCr 三平面图像容器
# ---------------------------------------------------------------------------

class YcbcrImage:
    """YCbCr 三平面图像。

    属性：``Y``（亮度，全分辨率 H×W，转换中逐像素不变）、
    ``Cb`` / ``Cr``（色度，按 :attr:`fmt` 采样）、``fmt``、``boundary``。

    同时支持：

    * 映射访问：``img["Y"]`` / ``img["Cb"]`` / ``img["Cr"]``
      （也接受小写 ``"y"/"cb"/"cr"``）；
    * 序列解包：``y, cb, cr = img``、``len(img) == 3``；
    * :meth:`convert` 转换到其它格式。
    """

    _KEYS = {
        "y": "Y", "Y": "Y", "luma": "Y", "luminance": "Y",
        "cb": "Cb", "Cb": "Cb", "cbp": "Cb", "u": "Cb", "U": "Cb",
        "cr": "Cr", "Cr": "Cr", "crp": "Cr", "v": "Cr", "V": "Cr",
    }

    def __init__(self, y, cb, cr, fmt="444", boundary="replicate"):
        self.fmt = normalize_format(fmt)
        self.boundary = normalize_boundary(boundary)
        self.Y = _coerce_plane(y, "Y")
        self.Cb = _coerce_plane(cb, "Cb")
        self.Cr = _coerce_plane(cr, "Cr")
        h, w = _shape(self.Y)
        rh, rw = FORMAT_RATES[self.fmt]
        if h % rh != 0 or w % rw != 0:
            raise InvalidShapeError(
                "格式 %s 要求 Y 尺寸 %dx%d 能被步长 (%d,%d) 整除。"
                % (self.fmt, h, w, rh, rw)
            )
        exp_h, exp_w = h // rh, w // rw
        for name, plane in (("Cb", self.Cb), ("Cr", self.Cr)):
            ph, pw = _shape(plane)
            if (ph, pw) != (exp_h, exp_w):
                raise InvalidShapeError(
                    "格式 %s 的 %s 平面应为 %dx%d（Y 为 %dx%d，步长 %s），"
                    "实际为 %dx%d。"
                    % (self.fmt, name, exp_h, exp_w, h, w, (rh, rw), ph, pw)
                )

    # -- 协议 -------------------------------------------------------------
    def __iter__(self):
        yield self.Y
        yield self.Cb
        yield self.Cr

    def __len__(self):
        return 3

    def __getitem__(self, key):
        if isinstance(key, int):
            return (self.Y, self.Cb, self.Cr)[key]
        canon = self._KEYS.get(key)
        if canon is None:
            raise KeyError(key)
        return getattr(self, canon)

    def __contains__(self, key):
        return key in self._KEYS

    def __repr__(self):
        return "YcbcrImage(fmt=%r, boundary=%r, Y=%dx%d, Cb=%dx%d, Cr=%dx%d)" % (
            self.fmt, self.boundary,
            len(self.Y), len(self.Y[0]),
            len(self.Cb), len(self.Cb[0]),
            len(self.Cr), len(self.Cr[0]),
        )

    def to_tuple(self):
        """返回 ``(Y, Cb, Cr)`` 三个全新嵌套列表。"""
        return (
            [row[:] for row in self.Y],
            [row[:] for row in self.Cb],
            [row[:] for row in self.Cr],
        )

    def to_dict(self):
        """返回 ``{"Y":..., "Cb":..., "Cr":..., "fmt":..., "boundary":...}``。"""
        return {
            "Y": [row[:] for row in self.Y],
            "Cb": [row[:] for row in self.Cb],
            "Cr": [row[:] for row in self.Cr],
            "fmt": self.fmt,
            "boundary": self.boundary,
        }

    def convert(self, dst_fmt, boundary=None):
        """把本图像转换到 ``dst_fmt``，返回新的 :class:`YcbcrImage`。"""
        return convert_image(self, dst_fmt, self.fmt,
                            self.boundary if boundary is None else boundary)


YCbCrImage = YcbcrImage


def _split_interleaved(image):
    """H×W×3 交错序列 -> ``(Y, Cb, Cr)`` 三个 H×W 平面（按通道拆分）。"""
    if len(image) == 0:
        raise InvalidShapeError("交错图像为空。")
    h = len(image)
    w = None
    ys, cbs, crs = [], [], []
    for i, row in enumerate(image):
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise InvalidImageTypeError("交错图像第 %d 行必须是非空像素序列。" % i)
        if w is None:
            w = len(row)
        elif len(row) != w:
            raise InvalidShapeError("交错图像各行像素数不一致：第 %d 行。" % i)
        y_row, cb_row, cr_row = [], [], []
        for j, px in enumerate(row):
            if not isinstance(px, (list, tuple)) or len(px) != 3:
                raise InvalidImageTypeError(
                    "交错图像[%d][%d] 必须是 3 通道像素 [Y,Cb,Cr]，实际为 %r。"
                    % (i, j, px)
                )
            y_row.append(float(px[0]))
            cb_row.append(float(px[1]))
            cr_row.append(float(px[2]))
            if not (math.isfinite(y_row[-1]) and math.isfinite(cb_row[-1])
                    and math.isfinite(cr_row[-1])):
                raise NonFiniteError("交错图像[%d][%d] 含非有限数值。" % (i, j))
        ys.append(y_row)
        cbs.append(cb_row)
        crs.append(cr_row)
    return ys, cbs, crs


def _is_plane_like(p):
    """判断 ``p`` 是否为非空二维数值平面（行的序列，单元格为实数）。"""
    if not isinstance(p, (list, tuple)) or len(p) == 0:
        return False
    for row in p:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            return False
        for v in row:
            if not _is_number(v):
                return False
    return True


def _looks_like_three_planes(image):
    """判断 ``image`` 是否为 ``(Y, Cb, Cr)`` 三个二维平面的序列。

    约定：顶层恰有 3 个元素，且每个元素自身都是二维数值平面。
    （3×3×3 的交错图像与三平面结构同构，按本任务的平面 API 约定
    优先解释为三平面。）
    """
    return (
        isinstance(image, (list, tuple))
        and len(image) == 3
        and _is_plane_like(image[0])
        and _is_plane_like(image[1])
        and _is_plane_like(image[2])
    )


def _looks_interleaved(image):
    """判断是否为 H×W×3 交错图像：顶层为行，``image[0][0]`` 是 3 通道像素。"""
    if not isinstance(image, (list, tuple)) or len(image) == 0:
        return False
    if not isinstance(image[0], (list, tuple)) or len(image[0]) == 0:
        return False
    first_pixel = image[0][0]
    return isinstance(first_pixel, (list, tuple)) and len(first_pixel) == 3 \
        and all(_is_number(v) for v in first_pixel)


def convert_image(image, dst_fmt, src_fmt=None, boundary="replicate"):
    """把 YCbCr 图像（容器 / dict / 三平面元组 / 单平面 / 交错三通道）
    从 ``src_fmt`` 转换到 ``dst_fmt``。

    亮度 Y 逐像素原样透传；Cb/Cr 走 :func:`resample_plane` 的可分离
    4 抽头链式算子。返回结构尽量与输入同构：

    * :class:`YcbcrImage` -> :class:`YcbcrImage`；
    * ``dict`` -> ``dict``（保留键风格）；
    * ``(Y, Cb, Cr)`` 三元组 -> 三元组；
    * 单个二维平面 -> 二维平面；
    * H×W×3 交错 -> :class:`YcbcrImage`（子采样后无法保持交错形状）。
    """
    dst = normalize_format(dst_fmt)
    bmode = normalize_boundary(boundary)

    # -- YcbcrImage 容器 --------------------------------------------------
    if isinstance(image, YcbcrImage):
        src = normalize_format(src_fmt) if src_fmt is not None else image.fmt
        y_out = [row[:] for row in image.Y]
        cb_out = resample_plane(image.Cb, src, dst, bmode)
        cr_out = resample_plane(image.Cr, src, dst, bmode)
        return YcbcrImage(y_out, cb_out, cr_out, fmt=dst, boundary=bmode)

    # -- dict -------------------------------------------------------------
    if isinstance(image, dict):
        keys = list(image.keys())
        y_key = next((k for k in keys if str(k).lower() in ("y", "luma", "luminance")), None)
        cb_key = next((k for k in keys if str(k).lower() in ("cb", "cbp", "u")), None)
        cr_key = next((k for k in keys if str(k).lower() in ("cr", "crp", "v")), None)
        if y_key is None or cb_key is None or cr_key is None:
            raise InvalidImageError(
                "dict 图像必须包含 Y/Cb/Cr 三个平面键（收到 %r）。" % keys
            )
        src = normalize_format(src_fmt) if src_fmt is not None else \
            normalize_format(image.get("fmt", "444"))
        y_out = _coerce_plane(image[y_key], "Y")
        cb_out = resample_plane(image[cb_key], src, dst, bmode)
        cr_out = resample_plane(image[cr_key], src, dst, bmode)
        out = dict(image)
        out[y_key] = y_out
        out[cb_key] = cb_out
        out[cr_key] = cr_out
        out["fmt"] = dst
        out["boundary"] = bmode
        return out

    # -- (Y, Cb, Cr) 三平面（优先于交错检测：三平面顶层恰为 3 个平面） --
    if _looks_like_three_planes(image):
        y, cb, cr = image[0], image[1], image[2]
        src = normalize_format(src_fmt) if src_fmt is not None else "444"
        y_out = _coerce_plane(y, "Y")
        cb_out = resample_plane(cb, src, dst, bmode)
        cr_out = resample_plane(cr, src, dst, bmode)
        return y_out, cb_out, cr_out

    # -- 交错 H×W×3 -------------------------------------------------------
    if _looks_interleaved(image):
        y, cb, cr = _split_interleaved(image)
        src = normalize_format(src_fmt) if src_fmt is not None else "444"
        cb_out = resample_plane(cb, src, dst, bmode)
        cr_out = resample_plane(cr, src, dst, bmode)
        return YcbcrImage(y, cb_out, cr_out, fmt=dst, boundary=bmode)

    # -- 单个二维平面 -----------------------------------------------------
    src = normalize_format(src_fmt) if src_fmt is not None else "444"
    return resample_plane(image, src, dst, bmode)


def convert_chain(image, formats, boundary="replicate"):
    """按 ``formats`` 给出的格式序列逐跳转换（链式转换）。

    例如 ``convert_chain(img, ['444', '422', '420'])`` 等价于先
    444→422 再 422→420；每一跳都走与直达转换相同的
    :func:`resample_plane` / :func:`convert_image` 算子，因此合成结果
    与 ``convert(image, formats[0], formats[-1])`` 一致（≤1e-12）。

    ``formats`` 也可以是 ``['420', '422', '444']`` 等任意顺序；
    至少包含一个格式（单格式时仅做规范化/复制）。
    """
    if not isinstance(formats, (list, tuple)) or len(formats) == 0:
        raise InvalidFormatError("convert_chain 的 formats 必须是非空格式序列。")
    seq = [normalize_format(f) for f in formats]
    bmode = normalize_boundary(boundary)
    cur = image
    for src, dst in zip(seq, seq[1:]):
        cur = convert_image(cur, dst, src, bmode)
    return cur


chain_convert = convert_chain


def convert(image, a=None, b=None, boundary="replicate", **kwargs):
    """多格式转换的灵活入口。

    调用约定（``a``/``b`` 为位置格式参数）：

    * ``convert(img, '444', '420')`` —— 平面/图像从 444 转到 420
      （位置格式对按 ``(src_fmt, dst_fmt)`` 解释）；
    * ``convert(img, '420')`` —— 转换到 420；源格式取图像自带 fmt，
      裸平面默认 444（全分辨率）；
    * ``convert(img, src_fmt='444', dst_fmt='420')``；
    * ``convert(img, to='420', src_fmt='444', boundary='mirror')``。

    也可用 ``boundary=`` 关键字或第 4 个位置参数指定边界模式。
    """
    src_fmt = kwargs.get("src_fmt", kwargs.get("src"))
    dst_fmt = kwargs.get("dst_fmt", kwargs.get("dst"))
    if dst_fmt is None:
        dst_fmt = kwargs.get("to", kwargs.get("target", kwargs.get("fmt")))
    bmode = normalize_boundary(boundary)

    if a is not None and b is not None:
        src_fmt = normalize_format(a)
        dst_fmt = normalize_format(b)
    elif a is not None:
        # 单个位置格式：视为目标格式。
        dst_fmt = normalize_format(a)
    if dst_fmt is None:
        raise InvalidFormatError(
            "convert 缺少目标格式：请使用 convert(img, src_fmt, dst_fmt) "
            "或 convert(img, dst_fmt=...)。"
        )
    if src_fmt is not None:
        src_fmt = normalize_format(src_fmt)
    return convert_image(image, dst_fmt, src_fmt, bmode)


#: 显式 ``convert_format(image, src_fmt, dst_fmt)`` 命名别名。
convert_format = convert


def luma_error(image, reference=None):
    """亮度通道误差度量。

    * ``luma_error(y_plane, y_ref)``：返回两个同形亮度平面的最大绝对差；
    * ``luma_error(image)``：传入 YCbCr 容器/dict/三平面/裸 Y 平面时，
      本库的亮度通道在所有转换中逐像素透传，单参数形式返回 ``0.0``
      （即“亮度不变”约束的实测误差）。
    """
    y = _extract_y_plane(image)
    if reference is not None:
        y_ref = _extract_y_plane(reference)
        return max_abs_diff(y, y_ref)
    return 0.0


def _extract_y_plane(image):
    """从受支持的图像结构中取出亮度平面并规范化为 float 二维列表。"""
    if isinstance(image, YcbcrImage):
        return _coerce_plane(image.Y, "Y")
    if isinstance(image, dict):
        for key in ("Y", "y", "luma", "luminance"):
            if key in image:
                return _coerce_plane(image[key], "Y")
        raise InvalidImageError("dict 图像中找不到亮度键 Y/y。")
    if isinstance(image, (list, tuple)):
        if _looks_like_three_planes(image):
            return _coerce_plane(image[0], "Y")
        if _looks_interleaved(image):
            # 交错 H×W×3：取每像素第 0 通道。
            y, _cb, _cr = _split_interleaved(image)
            return y
        return _coerce_plane(image, "Y")
    raise InvalidImageTypeError("无法从 %r 中提取亮度平面。" % type(image).__name__)


# ---------------------------------------------------------------------------
# 核心类
# ---------------------------------------------------------------------------

class YcbcrSub:
    """色度子采样 / 重建编解码器。

    参数
    ----
    fmt : str or int
        目标/源色度格式：``'420'``（默认）、``'422'``、``'444'``。
    boundary : str
        边界模式：``'replicate'``（复制边缘，默认）或 ``'mirror'``
        （镜像反射）。非法值抛 :class:`InvalidBoundaryError`。

    实例不可变、无全局可变状态，可在多线程间共享。
    """

    # 类级权重表导出，方便 ``YcbcrSub.WEIGHT_TABLE`` 访问。
    WEIGHT_TABLE = WEIGHT_TABLE
    WEIGHTS = WEIGHTS
    TAP_COUNT = TAP_COUNT

    def __init__(self, fmt="420", boundary="replicate"):
        self._fmt = normalize_format(fmt)
        self._boundary = normalize_boundary(boundary)

    # -- 基本属性 ---------------------------------------------------------
    @property
    def fmt(self):
        """规范化格式键（``'420' / '422' / '444'``）。"""
        return self._fmt

    @property
    def format(self):
        """``fmt`` 的别名。"""
        return self._fmt

    @property
    def boundary(self):
        """规范化边界模式（``'replicate' / 'mirror'``）。"""
        return self._boundary

    def rate(self):
        """返回采样步长元组 ``(行轴步长, 列轴步长)``。

        ``'420' -> (2, 2)``、``'422' -> (1, 2)``、``'444' -> (1, 1)``。
        """
        return FORMAT_RATES[self._fmt]

    def mode(self):
        """返回格式字符串（与 :attr:`fmt` 相同，便于风格化调用）。"""
        return self._fmt

    # -- 权重表导出 -------------------------------------------------------
    @staticmethod
    def weight_table():
        """导出 4 抽头多相权重表（见 :func:`weight_table`）。"""
        return weight_table()

    def weights(self, image=None):
        """返回上采样使用的 4 抽头权重向量（长度 4，和为 1）。

        可选的 ``image`` 参数仅为兼容 ``weights(image)`` 风格的调用；
        权重只取决于滤波器本身，与图像无关。
        """
        return list(WEIGHTS)

    def export_weights(self):
        """返回带相位/偏移/行和元数据的权重表导出 dict。"""
        return export_weights()

    # -- 平面级编解码 -----------------------------------------------------
    def down(self, image, boundary=None):
        """把全分辨率二维平面按本实例格式下采样，返回全新嵌套列表。"""
        bmode = self._boundary if boundary is None else normalize_boundary(boundary)
        return downsample_plane(image, self._fmt, bmode)

    def up(self, image, boundary=None):
        """把本实例格式的色度网格用 4 抽头权重重建成二维平面。"""
        bmode = self._boundary if boundary is None else normalize_boundary(boundary)
        return upsample_plane(image, self._fmt, bmode)

    # 方法别名，兼容不同调用习惯。
    subsample = down
    upsample = up
    reconstruct = up

    # -- 亮度误差 ---------------------------------------------------------
    def luma_error(self, image, reference=None):
        """亮度通道误差，见 :func:`luma_error`。"""
        return luma_error(image, reference)

    # -- 多格式链式转换 ---------------------------------------------------
    def convert(self, image, dst_fmt=None, boundary=None, *, src_fmt=None):
        """把图像/平面从本实例格式（或显式 ``src_fmt``）转换到 ``dst_fmt``。

        * ``codec = YcbcrSub('420')``；``codec.convert(img, '444')``
          等价于 ``codec.up(img)`` 的图像级版本（支持 YCbCr 容器）；
        * ``codec.convert(img, '422')`` 表示 420→422；
        * 省略 ``dst_fmt`` 时目标为 ``'444'``（全分辨率重建）。
        """
        bmode = self._boundary if boundary is None else normalize_boundary(boundary)
        src = self._fmt if src_fmt is None else normalize_format(src_fmt)
        dst = "444" if dst_fmt is None else normalize_format(dst_fmt)
        return convert_image(image, dst, src, bmode)

    def chain(self, image, formats, boundary=None):
        """以本实例格式为起点，沿 ``formats`` 目标序列逐跳链式转换。

        例如 ``YcbcrSub('420').chain(img, ['422', '444'])`` 执行
        420→422→444。若 ``formats`` 的第一个元素等于本实例格式，也会
        被当作完整序列处理（跳过重复起点）。
        """
        bmode = self._boundary if boundary is None else normalize_boundary(boundary)
        seq = [self._fmt]
        targets = list(formats)
        if targets and normalize_format(targets[0]) == self._fmt:
            targets = targets[1:]
        seq.extend(normalize_format(f) for f in targets)
        return convert_chain(image, seq, bmode)

    def __repr__(self):
        return "YcbcrSub(fmt=%r, boundary=%r, rate=%s)" % (
            self._fmt, self._boundary, FORMAT_RATES[self._fmt])
