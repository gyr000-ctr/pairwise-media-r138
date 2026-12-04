"""题面硬约束的独立可复跑测试（不改动题面自带的 test_core.py）。

本文件用一条与实现不同的、逐式展开的独立解析式作为参照预言机，
逐条核验 README 题面中的数值与结构约束：

* 径向 k1/k2/k3 与切向 p1/p2 同时建模；
* 实现模型与独立解析式一致（<=1e-12）；
* 最小二乘从点对解出系数，重投影残差 <=1e-6，系数可恢复；
* 系数为 0 时恒等（<=1e-12，原点严格相等）；
* 切向分量只沿点处法线方向偏移（与 (x,y) 共线，叉积为 0，可逐点测量）；
* 1 万点性能 <=800 ms；
* 非法模型阶数与非法点对抛出可区分的异常类型（均为 ValueError 子类）。

仅使用 Python 标准库与 pytest。
"""

import math
import time

import pytest

import imglensdistmod
from imglensdistmod import (
    LensDistMod,
    InvalidModelOrderError,
    InvalidPointError,
    InvalidPointPairError,
)


# ---------------------------------------------------------------------------
# 独立参照预言机：按题面模型的显式定义逐式展开，刻意不调用类内部实现。
# ---------------------------------------------------------------------------

def oracle_distort(x, y, k1, k2, k3, p1, p2):
    r2 = x * x + y * y
    r = math.sqrt(r2)
    radial_x = x * (k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2)
    radial_y = y * (k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2)
    normal_mag = p1 * r2 + p2 * r2 * r2
    if r > 0.0:
        tan_x = normal_mag * x / r
        tan_y = normal_mag * y / r
    else:
        tan_x = tan_y = 0.0
    return x + radial_x + tan_x, y + radial_y + tan_y


def _points(n=300, seed=7):
    """确定性点集：12x12 网格 + LCG 伪随机补充（无随机模块、无外部依赖）。"""
    pts = [( -0.75 + 1.5 * i / 11.0, -0.75 + 1.5 * j / 11.0)
           for i in range(12) for j in range(12)]
    state = seed * 1234567 + 1
    while len(pts) < n:
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        x = -0.9 + 1.8 * (state / 0x7FFFFFFF)
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        y = -0.9 + 1.8 * (state / 0x7FFFFFFF)
        pts.append((x, y))
    return pts[:n]


POINTS = _points(300)
TRUE_COEFFS = [0.08, -0.035, 0.012, 0.05, -0.028]  # k1,k2,k3,p1,p2


# ---------------------------------------------------------------------------
# API 表面与基本类型
# ---------------------------------------------------------------------------

def test_package_exports_class():
    assert imglensdistmod.LensDistMod is LensDistMod


def test_methods_return_expected_types():
    m = LensDistMod(3, coeffs=TRUE_COEFFS)
    assert isinstance(m.distort((0.2, 0.3)), tuple)
    assert len(m.distort((0.2, 0.3))) == 2
    t = m.tangential((0.3, 0.2))
    r = m.radial((0.3, 0.2))
    assert isinstance(t, tuple) and len(t) == 2
    assert isinstance(r, tuple) and len(r) == 2
    assert all(isinstance(v, float) for v in t + r)
    assert isinstance(m.residual(), float)
    assert isinstance(m.calibrate(POINTS[:5], POINTS[:5]), list)


def test_deterministic_and_input_not_mutated():
    m = LensDistMod(2)
    p = [0.2, 0.3]
    snapshot = list(p)
    assert m.distort(p) == m.distort(p)
    assert m.distort(p) == (0.2, 0.3)  # 零系数恒等
    assert p == snapshot


# ---------------------------------------------------------------------------
# 零系数恒等（<=1e-12，原点严格相等）
# ---------------------------------------------------------------------------

def test_zero_coeffs_identity_within_tolerance():
    m = LensDistMod(2)
    worst = 0.0
    for x, y in POINTS:
        gx, gy = m.distort((x, y))
        worst = max(worst, abs(gx - x), abs(gy - y))
    assert worst <= 1e-12


def test_origin_exact_identity():
    assert LensDistMod(1).distort((0.0, 0.0)) == (0.0, 0.0)
    m = LensDistMod(3, coeffs=TRUE_COEFFS)
    assert m.distort((0.0, 0.0)) == (0.0, 0.0)  # 所有畸变项在原点消失


def test_explicit_zero_set_coefficients_identity():
    m = LensDistMod(3)
    m.set_coefficients([0.0, 0.0, 0.0, 0.0, 0.0])
    for p in POINTS[:80]:
        got = m.distort(p)
        assert abs(got[0] - p[0]) <= 1e-12
        assert abs(got[1] - p[1]) <= 1e-12


# ---------------------------------------------------------------------------
# 模型与独立解析式一致（<=1e-12）
# ---------------------------------------------------------------------------

def test_model_matches_independent_analytic_formula():
    m = LensDistMod(3, coeffs=TRUE_COEFFS)
    worst = 0.0
    for x, y in POINTS:
        gx, gy = m.distort((x, y))
        ox, oy = oracle_distort(x, y, *TRUE_COEFFS)
        worst = max(worst, abs(gx - ox), abs(gy - oy))
    assert worst <= 1e-12, f"model/analytic max diff={worst:.3e}"


def test_model_matches_analytic_for_various_coeff_scales():
    for theta in ([0.0, 0.0, 0.0, 0.0, 0.0],
                  [0.2, 0.1, 0.05, 0.1, -0.1],
                  [-0.1, 0.2, -0.05, -0.08, 0.09]):
        m = LensDistMod(3, coeffs=theta)
        worst = 0.0
        for x, y in POINTS[::7]:
            gx, gy = m.distort((x, y))
            ox, oy = oracle_distort(x, y, *theta)
            worst = max(worst, abs(gx - ox), abs(gy - oy))
        assert worst <= 1e-12


# ---------------------------------------------------------------------------
# 切向分量只在法线方向偏移（可测：与点法线 (x,y) 共线）
# ---------------------------------------------------------------------------

def test_tangential_is_collinear_with_point_normal():
    m = LensDistMod(3, coeffs=TRUE_COEFFS)
    worst_scaled_cross = 0.0
    for x, y in POINTS:
        tx, ty = m.tangential((x, y))
        cross = abs(tx * y - ty * x)  # t × p，共线则为 0
        scale = max(1.0, abs(tx), abs(ty), math.hypot(x, y))
        worst_scaled_cross = max(worst_scaled_cross, cross / scale)
    assert worst_scaled_cross <= 1e-12, f"scaled cross={worst_scaled_cross:.3e}"


def test_tangential_direction_aligns_with_radial_normal():
    m = LensDistMod(3, coeffs=TRUE_COEFFS)
    for x, y in [(0.4, 0.0), (-0.3, 0.0), (0.0, 0.5), (0.3, 0.4), (-0.4, -0.2)]:
        tx, ty = m.tangential((x, y))
        r = math.hypot(x, y)
        # 单位法线 e_n=(x,y)/r；切向位移方向必须与之同向或反向（共线）
        assert abs(tx * y - ty * x) <= 1e-12 * max(1.0, abs(tx), abs(ty))
        assert math.isclose(math.hypot(tx, ty),
                            abs(TRUE_COEFFS[3] * r * r + TRUE_COEFFS[4] * r ** 4),
                            rel_tol=1e-12, abs_tol=1e-12)


def test_tangential_zero_when_p_coeffs_zero():
    m = LensDistMod(3, coeffs=[0.1, 0.1, 0.1, 0.0, 0.0])
    assert m.tangential((0.3, 0.2)) == (0.0, 0.0)
    m2 = LensDistMod(2)
    assert m2.tangential((0.1, 0.1)) == (0.0, 0.0)


def test_radial_is_along_radial_direction():
    m = LensDistMod(3, coeffs=TRUE_COEFFS)
    for x, y in POINTS[::13]:
        rx, ry = m.radial((x, y))
        assert abs(rx * y - ry * x) <= 1e-12 * max(1.0, abs(rx), abs(ry))


# ---------------------------------------------------------------------------
# 最小二乘标定：系数恢复 + 重投影残差 <=1e-6
# ---------------------------------------------------------------------------

def _calibrated_pair_set(n=300):
    src = _points(n)
    dst = [oracle_distort(x, y, *TRUE_COEFFS) for x, y in src]
    return src, dst


def test_calibrate_recovers_all_coefficients_by_least_squares():
    src, dst = _calibrated_pair_set()
    m = LensDistMod(3)
    ret = m.calibrate(src, dst)
    assert isinstance(ret, list) and len(ret) == 5
    coef_err = max(abs(a - b) for a, b in zip(ret, TRUE_COEFFS))
    assert coef_err <= 1e-8, f"coefficient recovery error={coef_err:.3e}, got={ret}"
    # 实例属性与返回值一致
    assert m.coeffs == ret or all(
        math.isclose(a, b, rel_tol=0, abs_tol=1e-12) for a, b in zip(m.coeffs, ret))
    assert m.calibrated is True


def test_calibrate_reprojection_residual_within_1e6():
    src, dst = _calibrated_pair_set()
    m = LensDistMod(3)
    m.calibrate(src, dst)
    assert isinstance(m.residual(), float)
    assert m.residual() <= 1e-6, f"rms residual={m.residual():.3e}"
    assert m.residual_max <= 1e-6, f"max residual={m.residual_max:.3e}"
    # 用解出的模型独立重投影核对
    worst = 0.0
    for s, d in zip(src, dst):
        q = m.distort(s)
        worst = max(worst, math.hypot(q[0] - d[0], q[1] - d[1]))
    assert worst <= 1e-6


def test_calibrate_works_with_many_pairs_and_tight_residual():
    src, dst = _calibrated_pair_set(1200)
    m = LensDistMod(3)
    m.calibrate(src, dst)
    assert m.residual() <= 1e-6
    assert max(abs(a - b) for a, b in zip(m.coeffs, TRUE_COEFFS)) <= 1e-7


def test_calibrate_single_identical_pair_returns_list():
    # 题面自带用例的形态：欠定数据也必须返回 list 而不是抛错
    ret = LensDistMod(2).calibrate([(0.1, 0.1)], [(0.1, 0.1)])
    assert isinstance(ret, list) and len(ret) == 5
    assert LensDistMod(2).residual() == 0.0


def test_calibrate_recovers_zero_model():
    src = _points(120)
    m = LensDistMod(3)
    ret = m.calibrate(src, list(src))  # 恒等点对
    assert max(abs(v) for v in ret) <= 1e-12
    assert m.residual() <= 1e-12


# ---------------------------------------------------------------------------
# 非法阶数 / 非法点对：可区分报错
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_order", [0, -1, -3, 4, 9, 1.5, "2", None, float("nan"), float("inf")])
def test_invalid_model_order_distinct_error(bad_order):
    with pytest.raises(InvalidModelOrderError):
        LensDistMod(bad_order)
    # 同时兼容题面 _raises 只捕获 ValueError 的写法
    with pytest.raises(ValueError):
        LensDistMod(bad_order)


@pytest.mark.parametrize("bad_point", [(0.5,), (1, 2, 3), ("a", "b"), (float("nan"), 0.0), (0.0, float("inf"))])
def test_invalid_single_point(bad_point):
    with pytest.raises(InvalidPointError):
        LensDistMod(2).distort(bad_point)


def test_empty_pairs_raise_invalid_point_pair():
    with pytest.raises(InvalidPointPairError):
        LensDistMod(2).calibrate([], [])


def test_mismatched_pair_counts_raise_invalid_point_pair():
    with pytest.raises(InvalidPointPairError):
        LensDistMod(2).calibrate([(0.0, 0.0), (1.0, 1.0)], [(0.0, 0.0)])


@pytest.mark.parametrize("bad_src,bad_dst", [
    ([(0.5,)], [(0.5, 0.5)]),
    ([(float("inf"), 0.0)], [(0.0, 0.0)]),
    ([(0.0, float("nan"))], [(0.0, 0.0)]),
    ("ab", "ab"),
    (None, [(0, 0)]),
])
def test_invalid_pairs_raise_invalid_point_pair(bad_src, bad_dst):
    with pytest.raises(InvalidPointPairError):
        LensDistMod(2).calibrate(bad_src, bad_dst)


def test_error_types_are_distinct_and_value_error_subclasses():
    assert InvalidModelOrderError is not InvalidPointPairError
    assert InvalidPointError is not InvalidPointPairError
    for exc in (InvalidModelOrderError, InvalidPointError, InvalidPointPairError):
        assert issubclass(exc, ValueError)
    # 两类错误可以被分别捕获（可区分）
    try:
        LensDistMod(0)
    except InvalidModelOrderError:
        order_caught = True
    else:
        order_caught = False
    try:
        LensDistMod(2).calibrate([], [])
    except InvalidPointPairError:
        pairs_caught = True
    else:
        pairs_caught = False
    assert order_caught and pairs_caught


# ---------------------------------------------------------------------------
# 性能：1 万点 <= 800 ms（留足余量，阈值即题面预算）
# ---------------------------------------------------------------------------

def _big_points(n=10000, seed=99):
    state = seed
    pts = []
    for _ in range(n):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        x = -0.9 + 1.8 * (state / 0x7FFFFFFF)
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        y = -0.9 + 1.8 * (state / 0x7FFFFFFF)
        pts.append((x, y))
    return pts


def test_10k_distort_within_800ms():
    pts = _big_points(10000)
    m = LensDistMod(3, coeffs=TRUE_COEFFS)
    t0 = time.perf_counter()
    total = 0.0
    for p in pts:
        q = m.distort(p)
        total += q[0] + q[1]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms <= 800.0, f"10k distort took {elapsed_ms:.1f} ms"
    assert math.isfinite(total)


def test_10k_batch_distort_within_800ms():
    pts = _big_points(10000)
    m = LensDistMod(3, coeffs=TRUE_COEFFS)
    t0 = time.perf_counter()
    out = m.distort_points(pts)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms <= 800.0
    assert len(out) == 10000


def test_10k_calibrate_within_800ms():
    pts = _big_points(10000)
    dst = [oracle_distort(x, y, *TRUE_COEFFS) for x, y in pts]
    m = LensDistMod(3)
    t0 = time.perf_counter()
    m.calibrate(pts, dst)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms <= 800.0, f"10k calibrate took {elapsed_ms:.1f} ms"
    assert m.residual() <= 1e-6


# ---------------------------------------------------------------------------
# 逆映射往返（模型可逆性的附加证据）与经典 Brown 对照解析式
# ---------------------------------------------------------------------------

def test_undistort_roundtrip():
    m = LensDistMod(3, coeffs=[0.05, -0.02, 0.008, 0.03, -0.02])
    worst = 0.0
    for p in POINTS[:120]:
        d = m.distort(p)
        u = m.undistort(d)
        worst = max(worst, math.hypot(u[0] - p[0], u[1] - p[1]))
    assert worst <= 1e-9, f"roundtrip error={worst:.3e}"
    assert m.undistort((0.0, 0.0)) == (0.0, 0.0)


def test_brown_reference_formula_matches_textbook():
    from imglensdistmod import brown_distort

    def textbook(x, y, k1, k2, k3, p1, p2):
        r2 = x * x + y * y
        f = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        return (
            x * f + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
            y * f + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y,
        )

    worst = 0.0
    for x, y in POINTS[:80]:
        g = brown_distort((x, y), *TRUE_COEFFS)
        o = textbook(x, y, *TRUE_COEFFS)
        worst = max(worst, abs(g[0] - o[0]), abs(g[1] - o[1]))
    assert worst <= 1e-12
