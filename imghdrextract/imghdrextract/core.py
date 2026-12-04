"""imghdrextract 核心 API（初始未实现，仅标准库）。"""


class HdrExtract:
    def __init__(self, levels, thresh):
        """构造"""
        raise NotImplementedError

    def extract(self, image):
        """提取"""
        raise NotImplementedError

    def energy(self, image):
        """各级能量"""
        raise NotImplementedError
