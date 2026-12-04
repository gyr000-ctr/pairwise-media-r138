"""imgycbcrsub 核心 API（初始未实现，仅标准库）。"""


class YcbcrSub:
    def __init__(self, fmt):
        """构造"""
        raise NotImplementedError

    def down(self, image):
        """下采样"""
        raise NotImplementedError

    def up(self, image):
        """上采样"""
        raise NotImplementedError
