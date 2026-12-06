"""imghdrextract：亮度阈值 + 多级高光提取 + 能量守恒（仅 Python 标准库）。

语义约定（与题面硬约束及回归测试一致）：

* 图像是二维矩形数值网格 ``image[row][col]``，每个像素是有限实数亮度；
  HDR 图像允许亮度大于 1.0。实现不修改输入，内部使用 ``float`` 拷贝。
* 构造参数 ``thresh`` 是归一化亮度阈值，合法区间为闭区间 ``[0, 1]``；
  像素亮度**严格大于**阈值（``v > thresh``）才判为高光。
* ``levels = L`` 为正整数级数。常规情况下归一化高光区间 ``(thresh, 1.0]``
  被等分为 ``L`` 个等宽级带，每个中选像素按亮度落入唯一一级，标签为
  ``1..L``；未中选像素标签为 ``0``。亮度超过 1.0 的 HDR 溢出像素统一
  归入最高级 ``L``。当 ``thresh == 1.0`` 时归一化区间退化，级带改为在
  实际高光范围 ``(1.0, v_max]`` 上均分。
* 第 ``k`` 级能量 ``E_k`` 是落入第 ``k`` 级的全部像素**原始亮度**之和
  （按行优先顺序累加，浮点加法序列确定）；提取总能量
  ``E_total = sum(E_k)``，因此 ``sum(energy(image))`` 与
  ``total_energy(image)`` 位级一致（误差为 0，远小于 ``1e-9``）。
* ``extract(image)`` 返回同尺寸结果图：未中选像素逐值原样保留
  （``out == image`` 且差值为 0，满足 ``<= 1e-12``）；中选像素替换为
  所属级的代表亮度（级带中点），即多级提取后的分级图像。
"""

import math

__all__ = [
    "HdrExtract",
    "HdrExtractError",
    "InvalidLevelsError",
    "InvalidThresholdError",
    "InvalidImageError",
]


class HdrExtractError(ValueError):
    """imghdrextract 所有可预期错误的基类。

    继承 :class:`ValueError`，所以既可以被 ``pytest.raises(ValueError)``
    捕获，也可以用具体子类区分错误来源。
    """


class InvalidLevelsError(HdrExtractError):
    """非法级数：``levels`` 必须是 ``>= 1`` 的整数（整数值浮点也接受）。"""


class InvalidThresholdError(HdrExtractError):
    """非法阈值：``thresh`` 必须是 ``[0, 1]`` 内的有限数值。"""


class InvalidImageError(HdrExtractError):
    """非法图像：必须是非空、矩形、二维、像素全部有限的数值网格。"""


def _normalize_levels(levels):
    """校验级数并返回规范化后的 Python ``int``。"""
    # bool 是 int 的子类；按其整数值处理（True -> 1, False -> 0）。
    if isinstance(levels, bool):
        value = int(levels)
    elif isinstance(levels, int):
        value = levels
    elif isinstance(levels, float) and math.isfinite(levels) and levels.is_integer():
        value = int(levels)
    else:
        raise InvalidLevelsError(
            "非法级数 levels=%r：级数必须是 >= 1 的整数" % (levels,)
        )
    if value < 1:
        raise InvalidLevelsError(
            "非法级数 levels=%r：级数必须 >= 1，实际为 %d" % (levels, value)
        )
    return value


def _normalize_threshold(thresh):
    """校验亮度阈值并返回 ``[0.0, 1.0]`` 内的 ``float``。"""
    if isinstance(thresh, bool):
        value = float(thresh)
    elif isinstance(thresh, (int, float)):
        value = float(thresh)
    else:
        raise InvalidThresholdError(
            "非法阈值 thresh=%r：阈值必须是 [0, 1] 区间内的数值" % (thresh,)
        )
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise InvalidThresholdError(
            "非法阈值 thresh=%r：阈值必须是 [0, 1] 区间内的有限数，实际为 %r"
            % (thresh, value)
        )
    return value


def _validate_image(image):
    """深度校验二维图像并生成浮点拷贝。

    返回 ``(rows, height, width, max_value)``，其中 ``rows`` 是全新的
    嵌套 ``list[list[float]]``，本函数不读取后修改调用方容器。
    任何不合法输入都抛出 :class:`InvalidImageError`（同时是 ``ValueError``）。
    """
    if isinstance(image, (str, bytes)) or not isinstance(image, (list, tuple)):
        raise InvalidImageError("图像必须是二维 list/tuple 数值网格")

    height = len(image)
    if height == 0:
        raise InvalidImageError("图像不能为空：至少需要 1 行像素")

    first_row = image[0]
    if (
        isinstance(first_row, (str, bytes))
        or not isinstance(first_row, (list, tuple))
        or len(first_row) == 0
    ):
        raise InvalidImageError("图像的每一行必须是非空 list/tuple 序列")

    width = len(first_row)
    rows = []
    max_value = -math.inf
    finite = math.isfinite

    for i, row in enumerate(image):
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise InvalidImageError("图像第 %d 行不是 list/tuple 序列" % i)
        if len(row) != width:
            raise InvalidImageError(
                "图像必须是矩形：第 0 行宽为 %d，第 %d 行宽为 %d"
                % (width, i, len(row))
            )

        new_row = [0.0] * width
        for j, pixel in enumerate(row):
            if isinstance(pixel, bool):
                value = float(pixel)
            elif isinstance(pixel, (int, float)):
                value = float(pixel)
            else:
                raise InvalidImageError(
                    "像素 (%d, %d) 不是数值：%s"
                    % (i, j, type(pixel).__name__)
                )
            if not finite(value):
                raise InvalidImageError(
                    "像素 (%d, %d) 必须有限，不能是 NaN 或 Inf" % (i, j)
                )
            new_row[j] = value
            if value > max_value:
                max_value = value
        rows.append(new_row)

    return rows, height, width, max_value


class HdrExtract:
    """按亮度阈值提取高光并做多级（分级）提取，同时核算各级能量。

    Parameters
    ----------
    levels:
        提取级数 ``L``，正整数（接受 ``3.0`` 这类整数值浮点）。
    thresh:
        亮度阈值，归一化到 ``[0, 1]``；亮度严格大于它的像素才被提取。
    """

    def __init__(self, levels, thresh):
        # 先校验级数、再校验阈值：两组非法参数各自抛出可区分的异常类型。
        self.levels = _normalize_levels(levels)
        self.thresh = _normalize_threshold(thresh)
        self._bands = self._build_fixed_bands()

    # ------------------------------------------------------------------
    # 级带（分级方案）构造
    # ------------------------------------------------------------------
    def _build_fixed_bands(self):
        """构造常规阈值（``thresh < 1``）下的固定等宽级带。

        返回 ``(boundaries, centers, inv_band)``：

        * ``boundaries[k]`` 为分界点（长度 ``L+1``，``boundaries[0]=thresh``、
          ``boundaries[L]=1.0``）；
        * ``centers[k]`` 为第 ``k+1`` 级代表亮度（相邻分界中点）；
        * ``inv_band = 1 / band_width``，供热循环用乘法做分级。

        ``thresh == 1.0`` 时归一化区间宽度为 0，返回 ``None``，
        级带改为按每张图像的实际高光范围动态构造。
        """
        level_count = self.levels
        threshold = self.thresh
        span = 1.0 - threshold
        if span <= 0.0:
            return None

        band_width = span / level_count
        boundaries = [threshold + k * band_width for k in range(level_count + 1)]
        boundaries[-1] = 1.0  # 消除末端浮点漂移，保证末分界严格等于 1.0
        centers = [
            (boundaries[k] + boundaries[k + 1]) * 0.5
            for k in range(level_count)
        ]
        return boundaries, centers, 1.0 / band_width

    def _build_degenerate_bands(self, max_value):
        """``thresh == 1.0`` 时按图像实际最大亮度构造级带。

        级带覆盖 ``(1.0, max_value]`` 并等分为 ``L`` 段，返回
        ``(centers, inv_band)``；若没有任何像素严格大于 1（``max_value <= 1``）
        则返回 ``None``（没有中选像素）。
        """
        if max_value <= 1.0:
            return None

        level_count = self.levels
        upper = max_value
        band_width = (upper - 1.0) / level_count
        boundaries = [1.0 + k * band_width for k in range(level_count + 1)]
        boundaries[-1] = upper  # 末端锚定实际最大值
        centers = [
            (boundaries[k] + boundaries[k + 1]) * 0.5
            for k in range(level_count)
        ]
        return centers, 1.0 / band_width

    @property
    def boundaries(self):
        """级带分界点列表（长度 ``levels + 1``）；退化阈值下为 ``None``。

        每次访问返回新列表，外部修改不影响实例内部状态。
        """
        if self._bands is None:
            return None
        return self._bands[0][:]

    @property
    def level_representatives(self):
        """固定方案下每级的代表亮度（带中点）列表，长度等于 ``levels``。

        ``thresh == 1.0`` 时代表值依赖具体图像，返回 ``None``，
        请改用 :meth:`representatives_for`。返回副本。
        """
        if self._bands is None:
            return None
        return self._bands[1][:]

    def representatives_for(self, image):
        """返回给定图像下每级的代表亮度（长度 ``levels`` 的新列表）。

        常规阈值下与 :attr:`level_representatives` 相同；``thresh == 1.0``
        时按该图实际高光范围 ``(1.0, v_max]`` 均分构造。若图中没有任何
        高光像素，则返回长度一致的占位代表值（全为 ``1.0``）。
        """
        if self._bands is not None:
            return self._bands[1][:]

        _rows, _height, _width, max_value = _validate_image(image)
        plan = self._build_degenerate_bands(max_value)
        if plan is None:
            return [1.0] * self.levels
        return plan[0][:]

    # ------------------------------------------------------------------
    # 唯一的扫描事实来源：一次遍历同时得到标签与各级能量
    # ------------------------------------------------------------------
    def _analyze(self, image):
        """校验并扫描图像。

        返回 ``(rows, labels, energies, total)``：

        * ``rows``：输入的 float 拷贝（同形状）；
        * ``labels[i][j]``：``0`` 表示未中选，否则为 ``1..levels`` 的唯一级号；
        * ``energies[k]``：第 ``k+1`` 级全部中选像素原始亮度的行优先累加和；
        * ``total``：``sum(energies)``，与公共 :meth:`energy` 返回列表的
          内置求和位级一致。
        """
        rows, height, width, max_value = _validate_image(image)
        level_count = self.levels
        threshold = self.thresh

        labels = [[0] * width for _ in range(height)]
        energies = [0.0] * level_count

        if self._bands is not None:
            _boundaries, _centers, inv_band = self._bands
            for i in range(height):
                row = rows[i]
                label_row = labels[i]
                for j in range(width):
                    value = row[j]
                    if value > threshold:  # 严格大于阈值才提取
                        k = int((value - threshold) * inv_band)  # 非负向下取整
                        if k >= level_count:
                            k = level_count - 1  # >= 1 的 HDR 溢出归入最高级
                        label_row[j] = k + 1
                        energies[k] += value
        else:
            plan = self._build_degenerate_bands(max_value)
            if plan is not None:
                _centers, inv_band = plan
                for i in range(height):
                    row = rows[i]
                    label_row = labels[i]
                    for j in range(width):
                        value = row[j]
                        if value > 1.0:
                            k = int((value - 1.0) * inv_band)
                            if k >= level_count:
                                k = level_count - 1
                            label_row[j] = k + 1
                            energies[k] += value

        total = sum(energies)
        return rows, labels, energies, total

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------
    def levels_of(self, image):
        """返回逐像素级别标签的二维列表（与 ``image`` 同形状）。

        标签 ``0`` 表示未达到阈值；``1..levels`` 表示该像素被唯一分配
        到的提取级。每个像素有且仅有一个标签（互斥划分）。
        """
        _rows, labels, _energies, _total = self._analyze(image)
        return [label_row[:] for label_row in labels]

    def energy(self, image):
        """返回各级提取能量列表，长度等于构造时的 ``levels``。

        第 ``k`` 项（0 基）是第 ``k+1`` 级全部中选像素的原始亮度之和；
        未中选像素不计入任何级能量。
        """
        _rows, _labels, energies, _total = self._analyze(image)
        return energies[:]

    def total_energy(self, image):
        """返回提取总能量（``float``），严格等于 :meth:`energy` 各项之和。"""
        _rows, _labels, _energies, total = self._analyze(image)
        return float(total)

    def level_counts(self, image):
        """返回各级中选像素数列表（长度 ``levels``，不含未中选像素）。"""
        _rows, labels, _energies, _total = self._analyze(image)
        counts = [0] * self.levels
        for label_row in labels:
            for label in label_row:
                if label != 0:
                    counts[label - 1] += 1
        return counts

    def extract(self, image):
        """执行多级高光提取，返回同尺寸的全新二维 ``float`` 列表。

        * 未中选像素：原样保留输入亮度（逐值拷贝，位级相等）；
        * 中选像素：替换为所属级的代表亮度（级带中点），完成分级提取。

        不修改输入；同一图像重复调用结果完全确定。
        """
        rows, labels, _energies, _total = self._analyze(image)

        if self._bands is not None:
            representatives = self._bands[1]
        else:
            max_value = max(max(row) for row in rows)
            plan = self._build_degenerate_bands(max_value)
            representatives = plan[0] if plan is not None else None

        height = len(rows)
        width = len(rows[0])
        result = [[0.0] * width for _ in range(height)]

        if representatives is None:
            # 没有任何中选像素：结果就是输入的 float 逐值拷贝。
            for i in range(height):
                src = rows[i]
                dst = result[i]
                for j in range(width):
                    dst[j] = src[j]
            return result

        reps = representatives
        for i in range(height):
            src = rows[i]
            label_row = labels[i]
            dst = result[i]
            for j in range(width):
                label = label_row[j]
                if label == 0:
                    dst[j] = src[j]  # 未选中像素必须保持不变
                else:
                    dst[j] = reps[label - 1]  # 中选像素映射到该级代表值
        return result
