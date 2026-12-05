"""imghdrextract 题面硬约束的回归测试（仅标准库 + pytest）。

覆盖：
* 亮度阈值提取 + 多级划分（标签域、阈值掩码一致性、级别有序）；
* 各级能量之和 == 提取总能量（<= 1e-9），且与逐像素独立求和一致；
* 每个像素只能被一级选中（逐像素标签唯一）；
* 阈值提高时提取像素数单调不增；
* 未选中像素在 extract 输出中保持不变（<= 1e-12）；
* 确定性、输入不被修改；
* 10 万像素性能预算 700 ms；
* 非法级数与非法阈值抛出可区分的异常类型/消息（均为 ValueError 子类）；
* 非法图像（空、NaN/Inf、非矩形、空行）报错。
"""

import math
import random
import time

import pytest

import imghdrextract
from imghdrextract import (
    HdrExtract,
    InvalidImageError,
    InvalidLevelsError,
    InvalidThresholdError,
)

IMG = [[0.2, 0.9], [0.5, 0.1]]


def _image(seed, rows, cols, mode="unit"):
    rng = random.Random(seed)
    out = []
    for _ in range(rows):
        row = []
        for _ in range(cols):
            if mode == "unit":
                row.append(rng.random())
            elif mode == "hdr":
                row.append(rng.random() * rng.choice([1.0, 2.0, 5.0, 10.0]))
            elif mode == "integer":
                row.append(float(rng.randint(0, 4)))
            else:  # boundary-heavy
                row.append(rng.choice([0.0, 0.25, 0.5, 0.75, 1.0, 1.5]))
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# 基础 API 与题面夹具
# ---------------------------------------------------------------------------
def test_fixture_partition_and_energy():
    h = HdrExtract(3, 0.5)
    labels = h.levels_of(IMG)
    energy = h.energy(IMG)
    total = h.total_energy(IMG)

    assert len(energy) == 3
    assert isinstance(total, float)
    # 严格大于阈值：只有 0.9 中选；它落在最高级带 (0.8333, 1.0] -> 第 3 级。
    assert labels == [[0, 3], [0, 0]]
    assert energy == pytest.approx([0.0, 0.0, 0.9], abs=1e-15)
    assert total == pytest.approx(0.9, abs=1e-15)
    assert abs(sum(energy) - total) <= 1e-9


def test_public_surface_types():
    h = HdrExtract(4, 0.3)
    assert isinstance(h.extract(IMG), list)
    assert isinstance(h.energy(IMG), list)
    assert isinstance(h.levels_of(IMG), list)
    assert isinstance(h.total_energy(IMG), float)
    assert isinstance(h.level_counts(IMG), list)
    assert len(h.energy(IMG)) == 4
    assert len(h.levels_of(IMG)) == 2
    assert len(h.levels_of(IMG)[0]) == 2


# ---------------------------------------------------------------------------
# 能量守恒（大量随机组合，含 L=1、t=0、t=1、HDR、整数、边界值）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(40))
def test_energy_conservation_and_independent_sums(seed):
    rng = random.Random(seed)
    levels = rng.choice([1, 2, 3, 4, 5, 8])
    thresh = rng.choice([0.0, 0.1, 0.25, 0.37, 0.5, 0.7, 0.9, 0.99, 1.0])
    img = _image(seed * 7 + 1, rng.randint(1, 6), rng.randint(1, 7),
                 mode=rng.choice(["unit", "hdr", "integer", "boundary"]))

    h = HdrExtract(levels, thresh)
    labels = h.levels_of(img)
    energy = h.energy(img)
    total = h.total_energy(img)

    # 题面硬约束：各级能量之和 == 提取总能量（<= 1e-9）
    assert abs(sum(energy) - total) <= 1e-9

    # 与按行优先顺序独立累加的各级亮度和一致（同一浮点加法序列）
    independent = [0.0] * levels
    for i, row in enumerate(img):
        for j, value in enumerate(row):
            label = labels[i][j]
            if label != 0:
                independent[label - 1] += value
    assert energy == pytest.approx(independent, abs=1e-9, rel=1e-12)

    # 总能量也等于全部中选像素之和
    selected_sum = sum(
        img[i][j] for i in range(len(img)) for j in range(len(img[0]))
        if labels[i][j] != 0
    )
    assert total == pytest.approx(selected_sum, abs=1e-9, rel=1e-12)


# ---------------------------------------------------------------------------
# 每个像素只能被一级选中（逐像素可测）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(30))
def test_each_pixel_has_exactly_one_level(seed):
    rng = random.Random(1000 + seed)
    levels = rng.choice([1, 2, 3, 6])
    thresh = rng.choice([0.0, 0.2, 0.5, 0.8, 1.0])
    img = _image(seed, rng.randint(1, 8), rng.randint(1, 8),
                 mode=rng.choice(["unit", "boundary", "hdr"]))
    h = HdrExtract(levels, thresh)
    labels = h.levels_of(img)
    counts = h.level_counts(img)

    total_selected = 0
    for i, row in enumerate(img):
        assert len(labels[i]) == len(row)
        for j, value in enumerate(row):
            label = labels[i][j]
            # 标签域：0（未选）或 1..levels（唯一一级）
            assert isinstance(label, int) and 0 <= label <= levels
            # 标签非空 <=> 独立阈值判定（严格大于）
            assert (label != 0) == (value > thresh)
            if label != 0:
                total_selected += 1
    assert sum(counts) == total_selected
    assert counts == [
        sum(1 for row in labels for label in row if label == k)
        for k in range(1, levels + 1)
    ]


def test_levels_are_ordered_by_luminance():
    """级带按亮度递增：亮度高的像素级别不会更低（边界/钳制内）。"""
    img = _image(99, 4, 40, mode="boundary")
    h = HdrExtract(5, 0.2)
    labels = h.levels_of(img)
    pairs = [
        (img[i][j], labels[i][j])
        for i in range(len(img)) for j in range(len(img[0]))
        if labels[i][j] != 0
    ]
    pairs.sort()
    for (v1, k1), (v2, k2) in zip(pairs, pairs[1:]):
        if v1 < v2:
            assert k1 <= k2, (v1, k1, v2, k2)


# ---------------------------------------------------------------------------
# 阈值提高 -> 提取像素数单调不增
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["unit", "boundary", "hdr"])
def test_extracted_count_monotonic_in_threshold(mode):
    img = _image(20261205, 20, 50, mode=mode)
    thresholds = [0.0, 0.1, 0.25, 0.4, 0.5, 0.65, 0.8, 0.9, 0.99, 1.0]
    counts = [
        sum(1 for row in HdrExtract(4, t).levels_of(img) for label in row if label)
        for t in thresholds
    ]
    assert all(counts[i] >= counts[i + 1] for i in range(len(counts) - 1)), counts
    # 两端语义
    assert counts[-1] == sum(1 for row in img for v in row if v > 1.0)
    assert counts[0] == sum(1 for row in img for v in row if v > 0.0)


def test_monotonicity_shipped_fixture():
    counts = [
        sum(1 for row in HdrExtract(3, t).levels_of(IMG) for label in row if label)
        for t in [0.0, 0.4, 0.5, 0.6, 1.0]
    ]
    # 严格大于阈值：t=0 时四个值全部中选；t=0.4 时 0.5 与 0.9 中选；
    # t=0.5 时恰好等于阈值的 0.5 出局，只剩 0.9；t=1 时无归一化像素中选。
    assert counts == [4, 2, 1, 1, 0], counts


# ---------------------------------------------------------------------------
# 未选中像素必须保持不变（<= 1e-12）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(20))
def test_unselected_pixels_unchanged(seed):
    rng = random.Random(seed)
    levels = rng.choice([1, 3, 7])
    thresh = rng.choice([0.0, 0.3, 0.5, 0.8])
    img = _image(seed + 500, 5, 9, mode="unit")
    h = HdrExtract(levels, thresh)
    labels = h.levels_of(img)
    out = h.extract(img)

    assert len(out) == len(img)
    for i, row in enumerate(img):
        assert len(out[i]) == len(row)
        for j, value in enumerate(row):
            if labels[i][j] == 0:
                assert abs(out[i][j] - value) <= 1e-12
                assert out[i][j] == value  # 拷贝路径位级一致
            else:
                assert math.isfinite(out[i][j])


def test_extract_deterministic_and_does_not_mutate_input():
    src = [row[:] for row in IMG]
    snapshot = [row[:] for row in src]
    h = HdrExtract(3, 0.5)
    assert h.extract(src) == h.extract([row[:] for row in src])
    h.levels_of(src)
    h.energy(src)
    h.total_energy(src)
    assert src == snapshot


# ---------------------------------------------------------------------------
# 非法阈值 / 非法级数：可区分报错
# ---------------------------------------------------------------------------
def test_invalid_levels_raise_distinct_error():
    for bad in [0, -1, -100]:
        with pytest.raises(InvalidLevelsError):
            HdrExtract(bad, 0.5)
    for bad in ["3", 1.5, None, (3,)]:
        with pytest.raises(InvalidLevelsError):
            HdrExtract(bad, 0.5)


def test_invalid_threshold_raise_distinct_error():
    for bad in [1.5, -0.01, 2.0, float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(InvalidThresholdError):
            HdrExtract(3, bad)
    for bad in ["0.5", None, [0.5]]:
        with pytest.raises(InvalidThresholdError):
            HdrExtract(3, bad)


def test_two_invalid_parameter_errors_are_distinguishable():
    with pytest.raises(ValueError) as exc_levels:
        HdrExtract(0, 0.5)
    with pytest.raises(ValueError) as exc_thresh:
        HdrExtract(3, 1.5)
    assert type(exc_levels.value) is InvalidLevelsError
    assert type(exc_thresh.value) is InvalidThresholdError
    assert InvalidLevelsError is not InvalidThresholdError
    assert issubclass(InvalidLevelsError, ValueError)
    assert issubclass(InvalidThresholdError, ValueError)
    # 消息可区分（分别指明“级数”与“阈值”）
    assert "级数" in str(exc_levels.value)
    assert "阈值" in str(exc_thresh.value)


def test_valid_boundary_parameters_accepted():
    assert HdrExtract(1, 0.0).levels == 1
    assert HdrExtract(10, 1.0).thresh == 1.0
    assert HdrExtract(3.0, 0.5).levels == 3  # 整数值浮点可接受


# ---------------------------------------------------------------------------
# 非法图像
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [
    [],
    [[]],
    [[1.0, 2.0], [3.0]],          # 非矩形
    [[float("nan")]],
    [[float("inf")]],
    [[float("-inf")]],
    [["a", 0.5]],
    "not-an-image",
    None,
])
def test_invalid_images_raise(bad):
    h = HdrExtract(3, 0.5)
    with pytest.raises((InvalidImageError, ValueError)):
        h.extract(bad)
    with pytest.raises(ValueError):
        h.levels_of(bad)
    with pytest.raises(ValueError):
        h.energy(bad)


# ---------------------------------------------------------------------------
# 性能：10 万像素 <= 700 ms
# ---------------------------------------------------------------------------
def test_100k_pixels_within_700ms():
    img = _image(20261205, 250, 400, mode="unit")  # 100,000 像素
    assert sum(len(row) for row in img) == 100_000
    h = HdrExtract(6, 0.35)

    h.extract(img)  # 预热（含首次校验/分配）
    start = time.perf_counter()
    result = h.extract(img)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert len(result) == 250 and all(len(row) == 400 for row in result)
    assert elapsed_ms <= 700.0, "100k pixels extract took %.1f ms" % elapsed_ms

    start = time.perf_counter()
    h.levels_of(img)
    levels_ms = (time.perf_counter() - start) * 1000.0
    assert levels_ms <= 700.0, "levels_of took %.1f ms" % levels_ms

    start = time.perf_counter()
    h.energy(img)
    energy_ms = (time.perf_counter() - start) * 1000.0
    assert energy_ms <= 700.0, "energy took %.1f ms" % energy_ms


def test_package_exports_error_types():
    assert callable(imghdrextract.HdrExtract)
    for name in ("HdrExtractError", "InvalidLevelsError",
                 "InvalidThresholdError", "InvalidImageError"):
        assert hasattr(imghdrextract, name)


def test_band_boundaries_and_representatives():
    h = HdrExtract(4, 0.5)
    bounds = h.boundaries
    reps = h.level_representatives
    assert len(bounds) == 5 and len(reps) == 4
    assert bounds[0] == pytest.approx(0.5) and bounds[-1] == 1.0
    # 分界点单调，代表值为相邻分界中点且严格递增
    assert all(bounds[k] < bounds[k + 1] for k in range(4))
    assert all(reps[k] < reps[k + 1] for k in range(3))
    assert reps[0] == pytest.approx((bounds[0] + bounds[1]) / 2)
    # 属性返回副本，外部修改不影响实例
    bounds.append(999.0)
    assert len(h.boundaries) == 5

    # t == 1 的退化路径：代表值按图像实际高光范围构造
    h1 = HdrExtract(3, 1.0)
    assert h1.boundaries is None and h1.level_representatives is None
    img1 = [[1.2, 2.0, 3.0]]
    reps1 = h1.representatives_for(img1)
    assert len(reps1) == 3 and reps1 == sorted(reps1)
    assert h1.extract(img1) == [reps1]  # 全部中选 -> 全部映射到代表值
    # 无高光像素时返回长度一致的占位代表值且 extract 为原样拷贝
    assert len(h1.representatives_for([[0.2, 1.0]])) == 3
    assert h1.extract([[0.2, 1.0]]) == [[0.2, 1.0]]
