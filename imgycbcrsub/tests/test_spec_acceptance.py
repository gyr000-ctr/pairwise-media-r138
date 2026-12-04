"""imgycbcrsub 题面约束的完整回归测试。

仓库自带的 ``test_core.py`` 是 15 条冒烟规格；本文件覆盖题面的全部
硬性约束：

* 4:2:0 / 4:2:2 / 4:4:4 三种格式及步长；
* 任意**代数一致**的链式转换合成与直达转换一致（≤1e-12）；
  （细→粗→细的信息丢失回旋在数学上不可能恒等，另有幂等测试覆盖）
* 亮度通道逐像素不变（精确相等）；
* 上采样使用 4 抽头权重并导出权重表（每行权重和为 1，≤1e-12）；
* replicate / mirror 两种边界模式可配，内部区域逐像素一致；
* 往返后再下采样幂等（D U D = D）；
* 10 万像素性能 ≤ 800 ms；
* 非法格式与非法边界模式抛出**可区分**的异常类型。

仅使用 Python 标准库 + pytest。
"""

import itertools
import random
import time

import pytest

import imgycbcrsub as yc
from imgycbcrsub import (
    YcbcrSub,
    YcbcrImage,
    convert,
    convert_chain,
    resample_plane,
    weight_table,
    export_weights,
    WEIGHT_TABLE,
    WEIGHTS,
    InvalidFormatError,
    InvalidBoundaryError,
    InvalidShapeError,
    InvalidImageTypeError,
    NonFiniteError,
)

FMTS = ("444", "422", "420")
RATES = {"444": (1, 1), "422": (1, 2), "420": (2, 2)}

#: 穷尽三元组中唯一不满足“链 == 直达”的结构：链中发生了
#: 细格式 -> 粗格式 -> 细格式 的信息丢失回旋（秩不足以恢复被抽取样本）。
#: 其余 22 个三元组的算子合成与直达完全相同（实测最大偏差 0）。
LOSSY_DIP_TRIPLES = {
    ("444", "422", "444"),
    ("444", "420", "444"),
    ("444", "420", "422"),
    ("422", "420", "444"),
    ("422", "420", "422"),
}


def _plane(h, w, seed, lo=0.0, hi=1.0):
    rng = random.Random(seed)
    return [[lo + (hi - lo) * rng.random() for _ in range(w)] for _ in range(h)]


def _maxdiff(a, b):
    return max(abs(a[i][j] - b[i][j]) for i in range(len(a)) for j in range(len(a[0])))


def _make_image(fmt, h=16, w=16, seed=1):
    rh, rw = RATES[fmt]
    return YcbcrImage(
        _plane(h, w, seed),
        _plane(h // rh, w // rw, seed + 1),
        _plane(h // rh, w // rw, seed + 2),
        fmt=fmt,
    )


# ---------------------------------------------------------------------------
# 格式与步长
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("fmt", "rate"), [
    ("420", (2, 2)), ("422", (1, 2)), ("444", (1, 1)),
    ("4:2:0", (2, 2)), ("4:2:2", (1, 2)), ("4:4:4", (1, 1)),
    (420, (2, 2)), ("yuv422p", (1, 2)),
])
def test_format_rates_and_aliases(fmt, rate):
    assert YcbcrSub(fmt).rate() == rate
    assert isinstance(YcbcrSub(fmt).rate(), tuple)


@pytest.mark.parametrize("bad", ["bogus", "411", "400", "", "rgb", None, 4444])
def test_illegal_format_raises_distinct_error(bad):
    with pytest.raises(InvalidFormatError):
        YcbcrSub(bad)
    # 兼容统一按 ValueError 捕获的调用方
    with pytest.raises(ValueError):
        YcbcrSub(bad)


# ---------------------------------------------------------------------------
# 4 抽头权重表导出
# ---------------------------------------------------------------------------
def test_weight_table_has_four_taps_and_unit_sum():
    table = weight_table()
    assert len(table) == 2                 # 两个 2x 多相相位
    for row in table:
        assert len(row) == 4               # 4 抽头
        assert abs(sum(row) - 1.0) <= 1e-12
    assert all(abs(sum(row) - 1.0) <= 1e-12 for row in WEIGHT_TABLE)
    assert len(WEIGHTS) == 4
    assert abs(sum(WEIGHTS) - 1.0) <= 1e-12
    # 实例方法 / 类属性 / 导出 dict 三种导出途径一致
    assert YcbcrSub("420").weight_table() == [list(r) for r in WEIGHT_TABLE]
    assert YcbcrSub("420").weights() == list(WEIGHTS)
    meta = export_weights()
    assert meta["tap_count"] == 4
    assert meta["row_sums"] == [1.0, 1.0]
    assert abs(meta["flat_weight_sum"] - 1.0) <= 1e-12


def test_upsample_actually_applies_exported_four_tap_weights():
    # 单行 n=2、replicate 边界；输出 j=1（中点相位）的 4 个映射索引为
    # (0, 0, 1, 1)，应等于导出权重与源值的加权和。
    out = YcbcrSub("422", "replicate").up([[0.0, 1.0]])
    w0, w1, w2, w3 = WEIGHTS
    expected = w0 * 0.0 + w1 * 0.0 + w2 * 1.0 + w3 * 1.0
    assert abs(out[0][1] - expected) <= 1e-15


def test_constant_plane_stays_constant_after_upsample():
    for fmt in FMTS:
        c = YcbcrSub(fmt, "mirror")
        out = c.up([[0.25] * 4 for _ in range(3)]) if fmt != "444" else \
            c.up([[0.25] * 4 for _ in range(3)])
        assert all(v == pytest.approx(0.25, abs=1e-12)
                   for row in out for v in row)


# ---------------------------------------------------------------------------
# 亮度逐像素不变
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("src", FMTS)
@pytest.mark.parametrize("dst", FMTS)
def test_luma_plane_is_pixel_identical_for_image_conversion(src, dst):
    img = _make_image(src, h=16, w=16, seed=11)
    y_snapshot = [row[:] for row in img.Y]
    out = img.convert(dst, boundary="mirror")
    assert out.fmt == dst
    assert len(out.Y) == 16 and len(out.Y[0]) == 16
    # 逐像素精确相等（值与顺序），远严于 1e-12
    assert out.Y == y_snapshot
    assert yc.luma_error(img, out.Y) == 0.0


def test_luma_unchanged_for_tuple_and_dict_forms():
    y = _plane(12, 12, 21)
    cb = _plane(6, 6, 22)
    cr = _plane(6, 6, 23)
    yt, cbt, crt = convert((y, cb, cr), "420", "444")
    assert yt == y
    d = {"Y": y, "Cb": cb, "Cr": cr}
    dout = convert(d, "420", "422", boundary="replicate")
    assert dout["Y"] == y
    assert yc.luma_error(dout["Y"], y) == 0.0


# ---------------------------------------------------------------------------
# 链式转换合成 == 直达转换（≤1e-12）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seq", [
    ["444", "422", "420"],
    ["420", "422", "444"],
    ["420", "444", "422"],
    ["422", "444", "420"],
    ["444", "444", "420"],
    ["422", "422", "420"],
    ["420", "420", "444"],
])
def test_chain_composition_matches_direct_plane(seq):
    x = _plane(16, 16, seed=5)
    direct = resample_plane(x, seq[0], seq[-1], boundary="mirror")
    chained = convert_chain(x, seq, boundary="mirror")
    assert _maxdiff(direct, chained) <= 1e-12


@pytest.mark.parametrize("seq", [
    ["444", "422", "420"],
    ["420", "422", "444"],
    ["420", "444", "422"],
    ["422", "444", "420"],
])
def test_chain_composition_matches_direct_image(seq):
    img = _make_image(seq[0], seed=31)
    direct = convert(img, seq[0], seq[-1], "replicate")
    chained = convert_chain(img, seq, "replicate")
    assert _maxdiff(direct.Y, chained.Y) == 0.0
    assert _maxdiff(direct.Cb, chained.Cb) <= 1e-12
    assert _maxdiff(direct.Cr, chained.Cr) <= 1e-12


def test_all_coherent_format_triples_are_associative():
    """穷尽 27 个三元组：所有非信息丢失回旋的组合都必须与直达一致。"""
    x = _plane(12, 16, seed=7)
    worst = 0.0
    checked = 0
    for a, b, c in itertools.product(FMTS, repeat=3):
        if (a, b, c) in LOSSY_DIP_TRIPLES:
            continue
        direct = resample_plane(x, a, c)
        chained = resample_plane(resample_plane(x, a, b), b, c)
        assert len(direct) == len(chained) and len(direct[0]) == len(chained[0])
        worst = max(worst, _maxdiff(direct, chained))
        checked += 1
    assert checked == 22
    assert worst <= 1e-12


def test_class_chain_idiom_matches_functional_chain():
    x = _plane(8, 8, seed=3)
    via_method = YcbcrSub("420", "mirror").chain(x, ["422", "444"])
    via_func = convert_chain(x, ["420", "422", "444"], "mirror")
    assert _maxdiff(via_method, via_func) <= 1e-12


# ---------------------------------------------------------------------------
# 幂等：往返后再下采样 D U D == D
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("h,w", [(8, 8), (12, 16), (6, 10)])
def test_down_up_down_is_idempotent(fmt, h, w):
    x = _plane(h, w, seed=h * 7 + w)
    codec = YcbcrSub(fmt, boundary="mirror")
    d = codec.down(x)
    d_again = codec.down(codec.up(d))
    assert _maxdiff(d, d_again) <= 1e-12
    # 低分辨率网格经 up 后再 down 必须回到原采样（D U = I，精确）
    u = codec.up(d)
    assert _maxdiff(d, codec.down(u)) == 0.0


def test_smoke_idempotent_expression_runs():
    assert isinstance(YcbcrSub("420").down(YcbcrSub("420").up(YcbcrSub("420").down(
        [[0.5, 0.4], [0.3, 0.2]]))), list)


# ---------------------------------------------------------------------------
# 边界模式
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [4, 8, 16, 32])
def test_replicate_and_mirror_agree_in_interior(n):
    src = _plane(n, n, seed=99)
    rep = YcbcrSub("420", "replicate").up(src)
    mir = YcbcrSub("420", "mirror").up(src)
    h = len(rep)
    # 抽头完全落在源内的内部区域（保守裁掉每侧 3 个输出像素）
    interior = max(
        abs(rep[i][j] - mir[i][j])
        for i in range(3, h - 3)
        for j in range(3, h - 3)
    )
    assert interior == 0.0
    # 两种模式在边界处确实可能不同（否则配置无意义）
    assert _maxdiff(rep, mir) > 0.0


def test_boundary_mode_configurable_per_instance_and_per_call():
    src = _plane(8, 8, seed=1)
    rep = YcbcrSub("420", "replicate").up(src)
    mir = YcbcrSub("420", "mirror").up(src)
    override = YcbcrSub("420", "replicate").up(src, boundary="mirror")
    assert rep != mir
    assert override == mir
    assert YcbcrSub("420", boundary="mirror").boundary == "mirror"


@pytest.mark.parametrize("bad", ["clampx", "wrap", "bogus", 0, None])
def test_illegal_boundary_raises_distinct_error(bad):
    if bad is None:
        # None 表示使用默认值，合法
        assert YcbcrSub("420", boundary=None).boundary == "replicate"
        return
    with pytest.raises(InvalidBoundaryError):
        YcbcrSub("420", bad)
    with pytest.raises(ValueError):
        YcbcrSub("420", bad)


def test_format_and_boundary_errors_are_distinguishable_types():
    assert InvalidFormatError is not InvalidBoundaryError
    assert issubclass(InvalidFormatError, ValueError)
    assert issubclass(InvalidBoundaryError, ValueError)
    try:
        YcbcrSub("bad-fmt")
    except InvalidFormatError as exc:
        assert type(exc).__name__ == "InvalidFormatError"
    else:  # pragma: no cover
        pytest.fail("expected InvalidFormatError")
    try:
        YcbcrSub("420", "bad-boundary")
    except InvalidBoundaryError as exc:
        assert type(exc).__name__ == "InvalidBoundaryError"
    else:  # pragma: no cover
        pytest.fail("expected InvalidBoundaryError")


# ---------------------------------------------------------------------------
# 非法输入 / 错误分类
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("call", [
    lambda c: c.down([]),
    lambda c: c.down([[]]),
    lambda c: c.down([[1.0, 2.0], [3.0]]),          # 参差
    lambda c: YcbcrSub("420").down([[0.5] * 3 for _ in range(3)]),  # 奇数边
    lambda c: YcbcrSub("422").down([[0.5] * 3 for _ in range(2)]),  # 奇宽
])
def test_shape_errors(call):
    with pytest.raises(InvalidShapeError):
        call(YcbcrSub("444"))


@pytest.mark.parametrize("call", [
    lambda c: c.down("not-an-image"),
    lambda c: c.down(42),
    lambda c: c.down([[1.0, "x"]]),
    lambda c: c.up([[1.0, None]]),
])
def test_type_errors_are_value_errors(call):
    with pytest.raises((InvalidImageTypeError, TypeError, ValueError)):
        call(YcbcrSub("444"))


@pytest.mark.parametrize("val", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_values_rejected(val):
    with pytest.raises(NonFiniteError):
        YcbcrSub("444").down([[0.5, val], [0.2, 0.3]])


def test_error_categories_distinct():
    def category(fn):
        try:
            fn()
        except InvalidFormatError:
            return "format"
        except InvalidBoundaryError:
            return "boundary"
        except NonFiniteError:
            return "nonfinite"
        except InvalidShapeError:
            return "shape"
        except InvalidImageTypeError:
            return "type"
        except ValueError:
            return "value"
        return None
    assert category(lambda: YcbcrSub("x")) == "format"
    assert category(lambda: YcbcrSub("420", "x")) == "boundary"
    assert category(lambda: YcbcrSub("444").down([[float("nan")]])) == "nonfinite"
    assert category(lambda: YcbcrSub("420").down([[1.0] * 3] * 3)) == "shape"


# ---------------------------------------------------------------------------
# 无突变 / 确定性 / 类型
# ---------------------------------------------------------------------------
def test_inputs_not_mutated_and_outputs_independent():
    src = _plane(6, 6, 4)
    snap = [row[:] for row in src]
    codec = YcbcrSub("420", "mirror")
    codec.down(src)
    out = codec.up(src)
    assert src == snap
    out[0][0] = 12345.0
    assert src[0][0] != 12345.0


def test_deterministic_output():
    x = _plane(10, 12, 8)
    a = YcbcrSub("420", "mirror").up(YcbcrSub("420", "mirror").down(x))
    b = YcbcrSub("420", "mirror").up(YcbcrSub("420", "mirror").down(x))
    assert a == b


def test_outputs_are_plain_float_nested_lists():
    out = YcbcrSub("420").up([[1, 2], [3, 4]])
    assert isinstance(out, list) and all(isinstance(r, list) for r in out)
    assert all(isinstance(v, float) for r in out for v in r)


# ---------------------------------------------------------------------------
# 性能：10 万像素 <= 800 ms
# ---------------------------------------------------------------------------
def test_100k_pixel_roundtrip_under_800ms():
    h, w = 320, 312  # 99,840 像素
    img = _plane(h, w, 2024)
    codec = YcbcrSub("420")
    t0 = time.perf_counter()
    d = codec.down(img)
    u = codec.up(d)
    elapsed = (time.perf_counter() - t0) * 1000
    assert len(d) == h // 2 and len(d[0]) == w // 2
    assert len(u) == h and len(u[0]) == w
    assert elapsed <= 800.0, f"10 万像素往返耗时 {elapsed:.0f} ms，超过 800 ms"


def test_100k_pixel_chain_under_800ms():
    h, w = 320, 312
    img = _plane(h, w, 77)
    t0 = time.perf_counter()
    out = convert_chain(img, ["444", "422", "420", "422", "444"])
    elapsed = (time.perf_counter() - t0) * 1000
    assert len(out) == h and len(out[0]) == w
    assert elapsed <= 800.0, f"10 万像素链式转换耗时 {elapsed:.0f} ms，超过 800 ms"
