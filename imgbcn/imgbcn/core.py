"""imgbcn 核心 API（初始未实现，仅标准库）。"""


class Bcn:
    def __init__(self, channels):
        """构造"""
        raise NotImplementedError

    def endpoints(self, block):
        """端点"""
        raise NotImplementedError

    def decode(self, block):
        """解码"""
        raise NotImplementedError
