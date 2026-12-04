"""imgastc 核心 API（初始未实现，仅标准库）。"""


class Astc:
    def __init__(self, mode):
        """构造"""
        raise NotImplementedError

    def grid(self, block):
        """权重网格"""
        raise NotImplementedError

    def decode(self, block):
        """解码"""
        raise NotImplementedError
