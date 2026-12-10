# Paper-Learning

个人文献阅读笔记仓库，主要聚焦 **AI 蛋白质结构预测与设计**（AI Protein Design）方向的代表性工作，重点梳理模型架构、特征构建与前向计算逻辑。

## 目录

| 笔记 | 论文出处 | 核心内容 |
| :--- | :--- | :--- |
| [AlphaFold2](./AlphaFold2.md) | Nature, 2021 (Google DeepMind) | MSA/Pair 特征编码、三角更新与三角自注意力、IPA 解码器 |
| [ProteinMPNN](./ProteinMPNN.md) | Science, 2022 (David Baker et al.) | 骨架建图、GNN Encoder-Decoder 消息传递与自回归解码 |
| [LigandMPNN](./LigandMPNN.md) | Nature Methods, 2025 (David Baker et al.) | 配体感知三图构建、双阶段 Encoder 与侧链 Packer 网络 |
| [RFdiffusion3](./RFdiffusion3.md) | Science, 2026 (David Baker et al.) | 全原子 Diffusion、双尺度消息传递、SL2 稀疏注意力与 EDM 预条件 |

## 文件说明

- `*.md`：各篇文献的精读笔记与推导整理。
- `attachments/`：笔记中引用的论文配图与结构示意图。

> 笔记以个人学习记录为主，持续更新中。
