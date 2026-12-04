# imglensdistmod

## 题面（可直接粘贴）

镜头畸变建模（多项模型 + 切向分量 + 标定求解）。约束：必须同时建模径向（k1,k2,k3）与切向（p1,p2）分量，模型与解析式 ≤1e-12；必须用最小二乘从点对解出系数且重投影残差 ≤1e-6；系数为 0 时必须恒等（≤1e-12）；切向分量必须只在法线方向偏移（可测）；1 万点不超过 800 ms；非法模型阶数与非法点对可区分报错。 工作目录为仓库内的 imglensdistmod/。 验收：cd imglensdistmod && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imglensdistmod && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
