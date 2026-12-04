"""imgastc —— ASTC 风格块权重插值（块模式 + 权重网格 + 双线性上采样）。

仅使用 Python 标准库。公开入口见 :class:`imgastc.Astc` 与
``imgastc`` 模块级函数 / 异常类型。
"""

from .core import (  # noqa: F401
    Astc,
    AstcError,
    AstcModeError,
    AstcChannelError,
    AstcBlockError,
    InvalidMode,
    InvalidChannelCount,
    InvalidBlock,
    NonFiniteValue,
    BLOCK_MODES,
    MIN_BLOCK_DIM,
    MAX_BLOCK_DIM,
    LEGAL_CHANNELS,
    parse_mode,
    weight_grid_dims,
    grid_dims_for,
    grid_dims_analytic,
    bilinear_matrix_1d,
    bilinear_upsample,
    make_structured_block,
    make_bilinear_block,
)

__version__ = "1.0.0"

__all__ = [
    "Astc",
    "AstcError",
    "AstcModeError",
    "AstcChannelError",
    "AstcBlockError",
    "InvalidMode",
    "InvalidChannelCount",
    "InvalidBlock",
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
