# imghdrextract

## 题面（可直接粘贴）

HDR 提取（亮度阈值 + 多级提取 + 能量守恒）。约束：必须按亮度阈值提取高光并做多级提取，各级能量之和等于提取总能量（≤1e-9）；每个像素只能被一级选中（逐像素可测）；阈值提高时提取像素数单调不增（可测）；未选中像素必须保持不变（≤1e-12）；10 万像素不超过 700 ms；非法阈值与非法级数可区分报错。 工作目录为仓库内的 imghdrextract/。 验收：cd imghdrextract && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imghdrextract && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
