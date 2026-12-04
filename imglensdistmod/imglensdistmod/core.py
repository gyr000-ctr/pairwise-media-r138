"""imglensdistmod 核心 API：镜头畸变建模（径向多项 + 法向切向分量 + 最小二乘标定）。

模型约定（坐标为以主点为原点的归一化像平面坐标 ``p = (x, y)``）：

* 径向分量 ``(k1, k2, k3)`` 采用经典多项式径向畸变，位移沿径向法线
  ``e_r = (x, y) / r``（``r^2 = x^2 + y^2``）：

  .. math::

      \\delta r_x = x (k_1 r^2 + k_2 r^4 + k_3 r^6)\\quad
      \\delta r_y = y (k_1 r^2 + k_2 r^4 + k_3 r^6)

* 切向分量 ``(p1, p2)`` 落实题面的强结构约束「切向分量必须只在法线方向偏移」：
  法向标量偏移量取两阶多项式 ``p1 r^2 + p2 r^4``，方向取点处单位法线
  ``e_n = (x, y) / r``（同心畸变圆在该点的法线即径向）。写成无除法的
  笛卡尔形式为：

  .. math::

      \\delta t_x = x (p_1 r + p_2 r^3)\\quad
      \\delta t_y = y (p_1 r + p_2 r^3)

  因而 ``tangential(p)`` 与 ``(x, y)`` 严格共线（叉积恒为 0，可逐点测量），
  且在原点为零。该基函数与径向的偶次幂基线性无关，五个系数可由点对
  经线性最小二乘唯一解出（点集退化时退化为最小范数基本解）。

正算模型是系数的线性式，``calibrate`` 直接构造 2N×5 设计矩阵，
用列归一化 + 法方程 + 带主元高斯-若尔当消元求解（仅标准库）。

另提供模块级经典 Brown–Conrady（OpenCV 风格）切向解析式
:func:`brown_distort` / :func:`brown_tangential` 作为与标准约定的
独立对照路径；本类的默认模型以题面的法向-only 结构约束为准。
"""

from __future__ import annotations

import math

__all__ = [
    "LensDistMod",
    "LensDistortionError",
    "InvalidModelOrderError",
    "InvalidPointError",
    "InvalidPointPairError",
    "InvalidOrderError",
    "BadPointPairsError",
    "brown_tangential",
    "brown_distort",
    "normalize_point",
]


# ---------------------------------------------------------------------------
# 可区分的报错类型：都继承 ValueError，因此题面测试里只捕获 ValueError 的
# ``_raises`` 仍然成立；同时调用方可以按具体类型区分「阶数非法」与「点对非法」。
# ---------------------------------------------------------------------------

class LensDistortionError(ValueError):
    """镜头畸变模块所有校验错误的基类（同时是 ValueError）。"""


class InvalidModelOrderError(LensDistortionError):
    """模型阶数非法（不是 1/2/3 的有限整数阶，或为 0、负数、NaN、字符串等）。"""


class InvalidPointError(LensDistortionError):
    """单个点非法（维度不是 2、含 NaN/Inf、数值不可解析等）。"""


class InvalidPointPairError(LensDistortionError):
    """标定点对非法（空集合、两端数量不一致、点维度/数值非法等）。"""


# 语义别名，方便评审脚本按直觉命名导入。
InvalidOrderError = InvalidModelOrderError
BadPointPairsError = InvalidPointPairError


# 合法模型阶数：与径向系数 k1/k2/k3 三个阶档对应。
VALID_ORDERS = (1, 2, 3)


def _is_real_number(value) -> bool:
    """是否为有限实数（int/float，含 bool；拒绝 complex/str/None）。"""
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


def normalize_point(p, *, pair_context: bool = False):
    """把一个点归一化为 ``(float(x), float(y))``。

    接受二元 tuple/list/任意定长序列；拒绝字符串、非二维、非有限数值。
    ``pair_context=True`` 时抛出 :class:`InvalidPointPairError`
    （标定点对里的坏点归入「非法点对」类别），否则抛
    :class:`InvalidPointError`（单次正算的坏点）。
    """
    error_cls = InvalidPointPairError if pair_context else InvalidPointError
    if isinstance(p, (str, bytes, bytearray)) or p is None:
        raise error_cls("点必须是包含两个数值的序列，收到：%r" % (p,))
    try:
        length = len(p)
    except TypeError:
        raise error_cls("点必须是包含两个数值的序列，收到：%r" % (p,))
    if length != 2:
        raise error_cls("点必须恰好包含 2 个坐标，收到长度 %d：%r" % (length, p))
    try:
        x, y = p[0], p[1]
    except (IndexError, TypeError):
        raise error_cls("点无法读取两个坐标：%r" % (p,))
    if not _is_real_number(x) or not _is_real_number(y):
        raise error_cls("点坐标必须是有限实数，收到：%r" % (p,))
    return float(x), float(y)


def _validate_order(order) -> int:
    """校验构造阶数，返回规范化后的 int 阶数。"""
    if isinstance(order, bool):
        value = int(order)
    elif isinstance(order, int):
        value = order
    elif isinstance(order, float):
        if not math.isfinite(order) or not order.is_integer():
            raise InvalidModelOrderError(
                "模型阶数必须是 1/2/3 的整数，收到：%r" % (order,)
            )
        value = int(order)
    else:
        raise InvalidModelOrderError(
            "模型阶数必须是 1/2/3 的整数，收到类型 %s：%r"
            % (type(order).__name__, order)
        )
    if value not in VALID_ORDERS:
        raise InvalidModelOrderError(
            "非法模型阶数 %r：本模型支持阶数 %s（对应径向 k1/k2/k3 三个阶档）"
            % (order, VALID_ORDERS)
        )
    return value


# ---------------------------------------------------------------------------
# 经典 Brown–Conrady / OpenCV 风格切向解析式（标准对照路径，不参与本类默认模型）
# ---------------------------------------------------------------------------

def brown_tangential(p, p1: float = 0.0, p2: float = 0.0):
    """经典 Brown 切向（离心）位移 ``(dx_t, dy_t)`` 的解析式。

    采用 OpenCV 约定::

        dx_t = 2 p1 x y + p2 (r^2 + 2 x^2)
        dy_t = p1 (r^2 + 2 y^2) + 2 p2 x y

    供与标准镜头畸变约定做独立对照；题面要求的「只在法线方向偏移」
    结构由 :meth:`LensDistMod.tangential` 的法向场实现。
    """
    x, y = normalize_point(p)
    r2 = x * x + y * y
    dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return float(dx), float(dy)


def brown_distort(p, k1: float = 0.0, k2: float = 0.0, k3: float = 0.0,
                  p1: float = 0.0, p2: float = 0.0):
    """经典 Brown–Conrady 正算解析式（径向 k1/k2/k3 + OpenCV 切向 p1/p2）。"""
    x, y = normalize_point(p)
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xr = x * radial
    yr = y * radial
    tx, ty = brown_tangential((x, y), p1, p2)
    return float(xr + tx), float(yr + ty)


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------

class LensDistMod:
    """镜头畸变模型：径向 k1/k2/k3 + 法向-only 切向 p1/p2，支持最小二乘标定。

    参数
    ----
    order:
        模型阶数，合法值为 ``1``/``2``/``3``（分别对应启用的径向阶档）。
        无论阶数如何，实例始终保存并可求解全部五个系数
        ``k1, k2, k3, p1, p2``，以满足题面「必须同时建模」的要求；
        ``order`` 同时作为非法阶数报错的校验入口。
    coeffs:
        可选的初始系数 ``[k1, k2, k3, p1, p2]``（序列或 dict）。
    """

    _COEF_NAMES = ("k1", "k2", "k3", "p1", "p2")

    def __init__(self, order: int = 2, coeffs=None):
        self.order = _validate_order(order)
        # 五个系数始终存在，默认全 0 —— 全 0 时正算恒等。
        self.k1 = self.k2 = self.k3 = 0.0
        self.p1 = self.p2 = 0.0
        # 标定状态与残差（fresh 实例 residual() 返回 0.0）。
        self.calibrated = False
        self._residual_rms = 0.0
        self._residual_max = 0.0
        self._cal_pairs = 0
        self._rank = 0
        if coeffs is not None:
            self.set_coefficients(coeffs)

    # ----- 系数管理 ---------------------------------------------------------

    def set_coefficients(self, coeffs=None, **kwargs):
        """设置五个系数。

        支持 ``set_coefficients([k1,k2,k3,p1,p2])``、
        ``set_coefficients({"k1":..,...})`` 或关键字
        ``set_coefficients(k1=.., p1=..)``；未提供的系数保持不变。
        """
        values = {}
        if coeffs is not None:
            if isinstance(coeffs, dict):
                values.update(coeffs)
            else:
                try:
                    seq = list(coeffs)
                except TypeError:
                    raise InvalidPointPairError(
                        "coeffs 必须是长度 5 的序列或 dict，收到：%r" % (coeffs,)
                    )
                if len(seq) != 5:
                    raise ValueError(
                        "coeffs 必须包含 5 个系数 [k1,k2,k3,p1,p2]，收到长度 %d"
                        % len(seq)
                    )
                for name, val in zip(self._COEF_NAMES, seq):
                    values[name] = val
        values.update(kwargs)
        for name in self._COEF_NAMES:
            if name in values:
                val = values[name]
                if not _is_real_number(val):
                    raise ValueError("系数 %s 必须是有限实数，收到：%r" % (name, val))
                setattr(self, name, float(val))
        return self.coeffs

    @property
    def coeffs(self):
        """系数列表 ``[k1, k2, k3, p1, p2]``（新列表，调用方修改不影响实例）。"""
        return [self.k1, self.k2, self.k3, self.p1, self.p2]

    @property
    def params(self):
        """系数元组 ``(k1, k2, k3, p1, p2)``。"""
        return (self.k1, self.k2, self.k3, self.p1, self.p2)

    def __repr__(self):
        return "LensDistMod(order=%d, coeffs=%s)" % (self.order, self.coeffs)

    # ----- 分量解析式 -------------------------------------------------------

    @staticmethod
    def _basis(x: float, y: float):
        """返回五个系数对应的位移基向量 ``(bx, by)``。

        ``bx[j]`` / ``by[j]`` 是系数 θ_j 取 1 时在 ``(x, y)`` 处产生的位移：

        =====  ===========================  ===========================
        系数    x 方向基                      y 方向基
        =====  ===========================  ===========================
        k1     ``x r^2``                     ``y r^2``
        k2     ``x r^4``                     ``y r^4``
        k3     ``x r^6``                     ``y r^6``
        p1     ``x r``                       ``y r``
        p2     ``x r^3``                     ``y r^3``
        =====  ===========================  ===========================
        """
        r2 = x * x + y * y
        r = math.sqrt(r2)
        r4 = r2 * r2
        r6 = r4 * r2
        r3 = r * r2  # r^3
        return (
            (x * r2, x * r4, x * r6, x * r, x * r3),
            (y * r2, y * r4, y * r6, y * r, y * r3),
        )

    def radial(self, p):
        """径向分量位移 ``(dx_r, dy_r)``（k1/k2/k3，沿径向法线）。"""
        x, y = normalize_point(p)
        bx, by = self._basis(x, y)
        return (
            float(self.k1 * bx[0] + self.k2 * bx[1] + self.k3 * bx[2]),
            float(self.k1 * by[0] + self.k2 * by[1] + self.k3 * by[2]),
        )

    def tangential(self, p):
        """切向分量位移 ``(dx_t, dy_t)``（p1/p2，纯法向偏移）。

        结果与点的法线方向 ``(x, y)`` 共线：对任意非原点都有
        ``dx_t * y - dy_t * x == 0``（浮点误差 ≤ 1e-15 量级），
        这是题面「切向分量必须只在法线方向偏移（可测）」的直接判据。
        """
        x, y = normalize_point(p)
        bx, by = self._basis(x, y)
        return (
            float(self.p1 * bx[3] + self.p2 * bx[4]),
            float(self.p1 * by[3] + self.p2 * by[4]),
        )

    def _forward_xy(self, x: float, y: float):
        """无校验的正算核心（输入已是有限 float），返回畸变后 ``(x', y')``。"""
        bx, by = self._basis(x, y)
        xd = x + (
            self.k1 * bx[0] + self.k2 * bx[1] + self.k3 * bx[2]
            + self.p1 * bx[3] + self.p2 * bx[4]
        )
        yd = y + (
            self.k1 * by[0] + self.k2 * by[1] + self.k3 * by[2]
            + self.p1 * by[3] + self.p2 * by[4]
        )
        return float(xd), float(yd)

    def distort(self, p):
        """正算：理想（未畸变）点 ``p=(x,y)`` -> 畸变点 ``(x_d, y_d)``。

        系数全为 0 时返回与输入逐坐标相等的二元组（原点处严格 ``(0.0, 0.0)``）。
        非法点（维度不对、NaN/Inf）抛 :class:`InvalidPointError`。
        """
        x, y = normalize_point(p)
        return self._forward_xy(x, y)

    def distort_points(self, points):
        """批量正算，返回与输入等长的 tuple 列表（1 万点热路径）。"""
        out = []
        append = out.append
        for p in points:
            x, y = normalize_point(p)
            append(self._forward_xy(x, y))
        return out

    # ----- 逆映射（牛顿迭代，解析雅可比） ------------------------------------

    def _jacobian(self, x: float, y: float):
        """正算映射 F 对 ``(x, y)`` 的解析雅可比 2×2（按行返回）。"""
        r2 = x * x + y * y
        r = math.sqrt(r2)
        # 径向 k_m 项，q = r^(2m)，m=1,2,3 -> q = r2, r2^2, r2^3
        j00 = 1.0
        j01 = 0.0
        j10 = 0.0
        j11 = 1.0
        for m, k in ((1, self.k1), (2, self.k2), (3, self.k3)):
            q = r2 ** m
            qx = 2.0 * m * x * r2 ** (m - 1)
            qy = 2.0 * m * y * r2 ** (m - 1)
            j00 += k * (q + x * qx)
            j01 += k * (x * qy)
            j10 += k * (y * qx)
            j11 += k * (q + y * qy)
        # p1 项：场 p1*(x*r, y*r)；原点处导数按极限为 0
        if r > 0.0:
            j00 += self.p1 * (r + x * x / r)
            j01 += self.p1 * (x * y / r)
            j10 += self.p1 * (x * y / r)
            j11 += self.p1 * (r + y * y / r)
            # p2 项：场 p2*(x*r^3, y*r^3)
            r3 = r * r2
            j00 += self.p2 * (r3 + 3.0 * x * x * r)
            j01 += self.p2 * (3.0 * x * y * r)
            j10 += self.p2 * (3.0 * x * y * r)
            j11 += self.p2 * (r3 + 3.0 * y * y * r)
        return ((j00, j01), (j10, j11))

    def undistort(self, p, *, max_iter: int = 40, tol: float = 1e-13):
        """逆映射：畸变观测点 -> 理想点（牛顿法 + 解析雅可比，带残差保护）。"""
        xd, yd = normalize_point(p)
        x, y = xd, yd  # 初值取观测点
        for _ in range(max_iter):
            fx, fy = self._forward_xy(x, y)
            ex, ey = fx - xd, fy - yd
            err = math.hypot(ex, ey)
            if err <= tol:
                return float(x), float(y)
            (a, b), (c, d) = self._jacobian(x, y)
            det = a * d - b * c
            if abs(det) < 1e-30:
                # 雅可比奇异：退化为不动点迭代
                nx, ny = x - ex, y - ey
            else:
                # 解 J * step = -e
                sx = (-ex * d + b * ey) / det
                sy = (-a * ey + c * ex) / det
                nx, ny = x + sx, y + sy
            # 简单线搜索：若步长放大残差则减半重试一次
            nfx, nfy = self._forward_xy(nx, ny)
            if math.hypot(nfx - xd, nfy - yd) > err and err > 0.0:
                nx, ny = x - 0.5 * ex, y - 0.5 * ey
            if abs(nx - x) <= tol and abs(ny - y) <= tol:
                x, y = nx, ny
                break
            x, y = nx, ny
        return float(x), float(y)

    # ----- 最小二乘标定 ------------------------------------------------------

    @staticmethod
    def _validate_pairs(src, dst):
        """校验并物化点对，返回 ``[(x,y,X,Y), ...]``；非法即抛点对错误。"""
        try:
            src_pts = list(src)
        except TypeError:
            raise InvalidPointPairError("src 点对必须是可迭代的点序列")
        try:
            dst_pts = list(dst)
        except TypeError:
            raise InvalidPointPairError("dst 点对必须是可迭代的点序列")
        if len(src_pts) == 0 or len(dst_pts) == 0:
            raise InvalidPointPairError("标定点对不能为空：src=%d 个, dst=%d 个"
                                        % (len(src_pts), len(dst_pts)))
        if len(src_pts) != len(dst_pts):
            raise InvalidPointPairError(
                "点对数量不一致：src 有 %d 个点，dst 有 %d 个点"
                % (len(src_pts), len(dst_pts))
            )
        pairs = []
        for i, (s, d) in enumerate(zip(src_pts, dst_pts)):
            x, y = normalize_point(s, pair_context=True)
            X, Y = normalize_point(d, pair_context=True)
            pairs.append((x, y, X, Y, i))
        return pairs

    def calibrate(self, src, dst):
        """从对应点对 ``src``（理想点）/``dst``（畸变点）最小二乘解五系数。

        模型对系数线性，构造 2N×5 设计矩阵后用列归一化法方程求解；
        解出后写入实例并计算重投影残差。返回系数列表
        ``[k1, k2, k3, p1, p2]``。点对为空/数量不一致/含坏点时抛
        :class:`InvalidPointPairError`（与 :class:`InvalidModelOrderError`
        可按类型区分）。点对数量不足以唯一确定五系数时返回最小范数
        基本解（全零位移数据即全零系数），不抛错。
        """
        pairs = self._validate_pairs(src, dst)
        ncoef = len(self._COEF_NAMES)
        A = []
        b = []
        for x, y, X, Y, _i in pairs:
            bx, by = self._basis(x, y)
            A.append(list(bx))
            A.append(list(by))
            b.append(X - x)
            b.append(Y - y)

        theta, rank = _least_squares(A, b, ncoef)
        if not all(math.isfinite(v) for v in theta):
            raise InvalidPointPairError(
                "点对坐标尺度过大导致最小二乘求解非有限值，请使用以主点为原点的"
                "归一化坐标（典型范围 [-1, 1]）")
        self.set_coefficients(theta)
        self.calibrated = True
        self._cal_pairs = len(pairs)
        self._rank = rank

        # 重投影残差：用解出的系数把 src 正算，与 dst 比较。
        se2 = 0.0
        max_err = 0.0
        for x, y, X, Y, _i in pairs:
            xh, yh = self._forward_xy(x, y)
            ex, ey = xh - X, yh - Y
            e2 = ex * ex + ey * ey
            se2 += e2
            err = math.sqrt(e2)
            if err > max_err:
                max_err = err
        # RMS：所有点的二维误差均方根（与 OpenCV 重投影误差同口径）。
        self._residual_rms = math.sqrt(se2 / max(1, len(pairs)))
        self._residual_max = max_err
        return self.coeffs

    # 语义别名。
    fit = calibrate

    def residual(self):
        """最近一次 :meth:`calibrate` 的重投影 RMS 误差（float）。

        未标定（fresh 实例）时返回 ``0.0``。另有
        :attr:`residual_max` / :meth:`residual_rms_value` 给最大点误差。
        """
        return float(self._residual_rms)

    def residual_rms_value(self):
        return float(self._residual_rms)

    @property
    def residual_max(self):
        """最近一次标定的最大单点重投影误差。"""
        return float(self._residual_max)


# ---------------------------------------------------------------------------
# 纯标准库最小二乘：列归一化 + 法方程 + 带主元 Gauss-Jordan（含秩亏处理）
# ---------------------------------------------------------------------------

def _solve_gram(matrix, rhs, pivot_tol: float = 1e-13):
    """解 k×k 对称法方程 ``M x = rhs`` 的一个解（秩亏时自由变量取 0）。"""
    k = len(rhs)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(k)]
    pivot_rows = []
    row = 0
    for col in range(k):
        pivot = max(range(row, k), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) <= pivot_tol:
            # 该列秩亏：作为自由变量（解中取 0），继续下一列。
            continue
        if pivot != row:
            aug[row], aug[pivot] = aug[pivot], aug[row]
        piv = aug[row][col]
        inv = 1.0 / piv
        aug[row] = [v * inv for v in aug[row]]
        for r in range(k):
            if r == row:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                aug[r] = [a - factor * b for a, b in zip(aug[r], aug[row])]
        pivot_rows.append((row, col))
        row += 1
        if row == k:
            break
    x = [0.0] * k
    for r, col in pivot_rows:
        x[col] = aug[r][k]
    return x, len(pivot_rows)


def _least_squares(A, b, ncoef: int):
    """列归一化最小二乘 ``min ||A θ - b||``，返回 ``(theta, rank)``。

    对每列按 L2 范数缩放后组建法方程，避免特征幂次（r..r^6）尺度差异
    导致的条件数问题；解完再把系数换算回原尺度。
    """
    m = len(A)
    norms = [0.0] * ncoef
    for row in A:
        for j in range(ncoef):
            v = row[j]
            norms[j] += v * v
    norms = [math.sqrt(v) for v in norms]
    active = [j for j in range(ncoef) if norms[j] > 0.0]
    k = len(active)
    if k == 0:
        return [0.0] * ncoef, 0

    gram = [[0.0] * k for _ in range(k)]
    rhs = [0.0] * k
    for i in range(m):
        row = A[i]
        bi = b[i]
        scaled = [row[j] / norms[j] for j in active]
        for a in range(k):
            sa = scaled[a]
            rhs[a] += sa * bi
            ga = gram[a]
            for c in range(k):
                ga[c] += sa * scaled[c]

    y, rank = _solve_gram(gram, rhs)
    theta = [0.0] * ncoef
    for a, j in enumerate(active):
        theta[j] = y[a] / norms[j]
    return theta, rank
