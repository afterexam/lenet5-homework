# LeNet-5 源码教学分析作业

课程作业：LeNet-5 源码教学分析，基于 PyTorch 在 MNIST 上完成源码逐层分析、五组对照实验与混淆矩阵错误分析（选做 E）。

## 文件说明

- `LeNet-5 源码教学分析作业要求.docx` — 作业要求（必做 1–8 + 选做 A–H）
- `lenet-5.py` — 作业给定的原始训练代码
- `lenet5_final.py` — 修正并整合全部实验（实验 1/2/3–6/7/8 + 选做 E + 自动绘图）的完整可运行脚本
- `build_report.py` — 自动读取 `results/` 数据与图表生成 Word 实验报告
- `LeNet5_作业实验报告.docx` — 完整实验报告
- `results/` — 实验产物（逐层形状记录、C1/S2/C3 特征图、同图对比曲线、混淆矩阵、错例图、JSON 指标与 `.pth` 权重）

## 实验一览

统一口径：MNIST，10 epoch，batch 64，随机种子 42，交叉熵损失，每次只改一个设计选项；基线配置为 `tanh + AvgPool2d(2,2) + Normalize(0.1307, 0.3081) + Adam(lr=0.001)`。

| 组别 | 改动（其余保持基线） | 第 10 Epoch 测试准确率 |
| --- | --- | --- |
| 基线 (baseline) | tanh + AvgPool + Adam(lr=0.001) | 98.57% |
| 实验 3 (relu) | 激活函数 tanh → ReLU | 99.14% |
| 实验 4 (maxpool) | 池化 AvgPool → MaxPool | 98.75% |
| 实验 5 (nonorm) | 去掉输入归一化 Normalize | 98.56% |
| 实验 6 (sgd) | 优化器 Adam → SGD(lr=0.01, momentum=0.9) | 99.05% |

## 云端复现

```bash
# 完整重跑 5 组训练 + 实验 1/2/选做 E + 全部对比图 + 自动更新 Word 报告
python3 lenet5_final.py --exp all

# 或仅基于已有 .pth 权重补全实验 1/2/选做 E 分析与绘图（无需重训）
python3 lenet5_final.py --exp analyze && python3 build_report.py

# 默认单独运行基线
python3 lenet5_final.py
```
