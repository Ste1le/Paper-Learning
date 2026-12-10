# LigandMPNN

Nature methods, February 2025, David Baker et al.

## Overview

![\<img alt="" width="2222" height="1164" data-attachment-key="EY7DUCQD" src="attachments/EY7DUCQD.png" ztype="zimage"> | 2222](attachments/EY7DUCQD.png)

整体逻辑和ProteinMPNN几乎一样，只是在建图、Encoder两步上加了Ligand的信息。

## 建图

1.  残基图：就是ProteinMPNN的图，只考虑残基本身；这里K近邻=32
2.  残基-原子图：对每个残基，从Cβ出发找到最近的M个原子（M=25），计算5组距离，分别用16个高斯核展开，得到80维
3.  原子-原子图：对每个残基，25个原子全连接；两两之间距离用16个高斯核展开

建完图后手里有的信息：

1.  残基-残基边E：416维 --- 投影到\[L, K, 128]
2.  残基节点H：128维，初始置零 --- \[L, 128]
3.  原子-原子边G：16维 --- \[L, M, M, 128]
4.  原子节点U：元素编号120维+族列19维+周期行7维=146维 -- \[L, M, 128]
5.  残基-原子边F：80维距离+64维元素嵌入+4维局部坐标系=148维 -- \[L, M, 128]

## Encoder

区别于ProteinMPNN，LigandMPNN在这里考虑了残基-原子相互作用，逐残基地将相应近邻原子图的信息帮助残基节点进行信息更新。

第零步：“标准积木”：消息聚合后的更新方式保持不变

![\<img alt="" width="1940" height="454" data-attachment-key="K8KUQAHT" src="attachments/K8KUQAHT.png" ztype="zimage"> | 1940](attachments/K8KUQAHT.png)

依旧LayerNorm、依旧Dropout、依旧ResNet、依旧FFN、依旧GELU

第一步：仍然是先关注残基本身，做一个和ProteinMPNN完全一样的三轮Encode

![\<img alt="" width="1944" height="642" data-attachment-key="QJYD6U6J" src="attachments/QJYD6U6J.png" ztype="zimage"> | 1944](attachments/QJYD6U6J.png)

第二步：对每个残基，根据这个残基的近邻原子图，先做原子图内消息更新，再更新残基节点H：

![\<img alt="" width="1924" height="880" data-attachment-key="C5Y4DAF3" src="attachments/C5Y4DAF3.png" ztype="zimage"> | 1924](attachments/C5Y4DAF3.png)

先用$u_{ia}$和$g_{iab}$更新a原子的节点信息（更新方式和之前相同），然后用残基节点$c_i$、跨图边$F_{ia}$、更新过后的a原子节点$u^{+}_{ia}$更新残基节点信息（更新方式同上），重复两轮后残差连接到原残基信息上。

这里没加上$u_{ib}$信息，是出于计算量考虑，省去了1/3计算量，且加上之后提升并不大。

## Decoder

此时所有原子信息都已经传递到残基图上，因此decoder只需要对残基图做预测即可。

![\<img alt="" width="1936" height="720" data-attachment-key="PQPCFLX5" src="attachments/PQPCFLX5.png" ztype="zimage"> | 1936](attachments/PQPCFLX5.png)

和ProteinMPNN完全一样。掩码后聚合更新节点，循环三次后softmax输出。

## 训练细节

1.  同ProteinMPNN，多次预测并行计算
2.  采样时，可以加全局和逐位点的偏置（AA bias），ProteinMPNN也可以

## Packer

这里又多了一个独立的网络，用于计算残基侧链到底怎么摆放，使得排斥最小。

对侧链的描述：

1.  atom14坐标表：20种氨基酸的侧链最多14个原子。\[L, 14, 3]
2.  侧链二面角：用四个二面角描述侧链摆放。

### Encoder

和前面的Encoder完全相同，有几个小改变：把之前置零的初始残基节点变成21维ont-hot投影到128维；近邻原子数M从25缩到16；RBF距离中心从2-22A缩到0-20A

### Decoder

Key：迭代更新侧链角度。从初始位置开始，每次先计算侧链坐标，再看侧链和残基、原子之间排斥，然后过三层decoer更新二面角数据。由此迭代

![\<img alt="" width="1936" height="1066" data-attachment-key="NY366WI4" src="attachments/NY366WI4.png" ztype="zimage"> | 1936](attachments/NY366WI4.png)

此时手里有Encode完之后的残基节点信息H \[L, 128]和边信息E\* \[L, 32, 128]

计算距离：侧链原子和配体原子的距离$V_{new}$和侧链原子与32近邻残基的侧链原子距离$F_{new}$

然后用图示公式过三层Decoder，更新V信息。然后用V信息过softmax更新二面角即可。

## Notes

没搞懂局部坐标干什么；Packer里面后续的softmax计算没仔细看。
