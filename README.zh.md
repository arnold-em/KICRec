# KICRec · 知识引导的潜在意图校正

[English](README.md) · [训练与数据格式](docs/training.md) · [源码校验清单](operator_sources.json) · [实验汇总](results/stage_scores.csv) · [版权与引用说明](COPYRIGHT.md)

KICRec 根据用户按时间排列的交互历史预测下一件物品。两次交互即使指向相同意图，对预测下一件物品的价值也可能不同。模型先从行为序列估计每个位置的意图，再用物品类别信息调整历史权重或候选得分。

- **门控前缀编码（GPE）** 根据当前前缀的上下文调节注意力各通道的输出。两次编码共享同一组参数。
- **行为意图路由（BIR）** 比较历史前缀与当前前缀的意图分布。意图随上下文变化，同一物品在不同位置可以对应不同意图。
- **知识引导的意图校正（KIC）** 保留已经估计的意图分布，依据类别关系调整每次交互的影响。Beauty、Toys 和 ML-1M 在历史聚合时校正权重，Sports 在排序前校正候选得分。

## 在 CPU 上运行

在仓库根目录执行以下命令。示例使用合成序列，无需下载真实数据。再次训练时请更换输出文件名，避免覆盖已有权重。

```bash
python -m pip install -r requirements.txt
python -m kicrec.train beauty --demo --epochs 2 --output runs/beauty.pt
python -m kicrec.predict runs/beauty.pt --items 1 2 3 -k 5
python examples/inspect_variant.py toys
python checks/reproduce.py
python -m unittest discover -s tests -v
```

运行时可以选择 `beauty`、`sports`、`toys` 或 `ml1m`，每个数据集使用独立进程。Sports 的预测需要传入 `--user-row`，指定用户在序列文件中的行号，从 0 开始。

## 如何核对实验

[原始算子](operators)保留了四个数据集实际使用的 30 份源码。[训练入口](kicrec/train.py)将这些算子接到可移植的 PyTorch 训练流程。三种模式分别是仅 GPE 的 `gpe`、GPE + BIR 的 `bir` 和加入 KIC 的 `kicrec`。训练时按验证集 NDCG@20 选择权重。输入文件格式、训练示例和与原实验的差异见[训练说明](docs/training.md)。

[复算脚本](checks/reproduce.py)从匿名配对排名频数恢复四个数据集、四种模型配置的 HR@5、NDCG@5、HR@20 和 NDCG@20。Baseline 指本地复现的 InDiRec。每个数据集只统计四种配置共同评测过的用户。历史实验使用单个随机种子，各配置的训练预算有差异，Beauty 和 Toys 部分配置的选择参考过测试集表现。详细记录见[配置清单](results/selection.csv)。

仓库不含原始用户序列、已训练模型、私人服务器地址或调度脚本。训练目标沿用 [InDiRec](https://github.com/qyp9909/InDiRec)，门控位置借鉴 [G1](https://github.com/qiuzh20/gated_attention)。

## 版权与引用说明

© 2026 常恒通及 KICRec 项目贡献者。保留所有权利。

[版权与引用说明](COPYRIGHT.md)
