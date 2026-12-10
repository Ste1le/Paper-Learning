# ProteinMPNN

Science, October 2022, David Baker et al.

## Overview

简朴的GNN-Encoder-Decoder架构。骨架原子坐标--建图生成V和E--Encoder更新V和E--Decoder逐个输出每一个残基的预测

![\<img alt="" width="2068" height="792" data-attachment-key="QSQVUQS3" src="attachments/QSQVUQS3.png" ztype="zimage"> | 2068](attachments/QSQVUQS3.png)

## 建图

1.  骨架只有C Cα N O坐标，根据固定公式算出残基虚拟Cβ坐标
2.  两个残基5个原子两两配对出25个距离，过16个高斯核出400维有向距离
3.  “相对序列位置”16维拼接上去

此时有$h^{(0)}_{i}$均为128维置零向量，$e^{(0)}_{ij}$为416维有向距离；L为蛋白质长度，K为邻居个数（默认48，自己是自己的近邻，不够就padding），M为有效坐标掩码

## Encoder

![\<img alt="" width="1964" height="976" data-attachment-key="FP49LBA6" src="attachments/FP49LBA6.png" ztype="zimage"> | 1964](attachments/FP49LBA6.png)

MLP为“行业惯例”：3层网络深度始终；GELU使梯度更平滑；放大4倍是Transformer惯例；2的n次方维度可以最大化利用GPU性能

MPNN：

1.  逐边聚合信息 $m_{ij}$
2.  更新节点信息：有效信息聚合后除30；残差+FFN更新；训练时0.1Dropout，预测时不drop
3.  h信息反哺e：聚合新h和老e，残差+FFN更新

最后出处理好的$E_{ij}$和$U_{i}$，都是128维

## Decoder

在进网络之前先定顺序。要预测的Di=1, 不预测的Di=0；抽随机数排序<span style="color: rgb(27, 36, 39);"><span style="background-color: rgb(252, 251, 247);"> </span></span>$(D_i+0.0001) \times |\epsilon_i|$；按照顺序生成掩码矩阵$A_{ij}$

![\<img alt="" width="1958" height="730" data-attachment-key="ZBR5678T" src="attachments/ZBR5678T.png" ztype="zimage"> | 1958](attachments/ZBR5678T.png)

用已有数据聚合更新边信息mij

![\<img alt="" width="1292" height="202" data-attachment-key="8YBT4KFG" src="attachments/8YBT4KFG.png" ztype="zimage"> | 1292](attachments/8YBT4KFG.png)

随后聚合更新顶点特征U，不再更新边特征E；循环3次后用最终输出的U过softmax出结果

\*这里就暴露了ProteinMPNN的时间问题，每轮decoder都要跑三层，速度非常慢。

## 训练细节

首先就是不用每次decoder都要跑三层，每一轮的解码都可以并行。

![\<img alt="" width="1936" height="556" data-attachment-key="U9HSMNPI" src="attachments/U9HSMNPI.png" ztype="zimage"> | 1936](attachments/U9HSMNPI.png)

## Notes

总参数量1.66M

采样步没有仔细阅读，掩码矩阵计算的数学步骤没有仔细看；二轮精读可以关注
