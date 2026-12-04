"""imglensdistmod 核心 API（初始未实现，仅标准库）。"""


class LensDistMod:
    def __init__(self, order):
        """构造"""
        raise NotImplementedError

    def distort(self, p):
        """正算"""
        raise NotImplementedError

    def calibrate(self, src, dst):
        """标定"""
        raise NotImplementedError
