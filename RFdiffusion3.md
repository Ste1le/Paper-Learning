RFdiffusion3

Science, October 2026, David Baker et al.

## Overview

基于diffusion思想，从噪声生成蛋白质（等大分子）结构；其中利用Residues和Atoms双轨特征，在去噪的每一步引入SL2稀疏注意力机制，以Encoder-Decoder架构逐步还原骨架。输入端对Residue、Atom、motif等的预设信息十分丰富

![\<img alt="" width="1944" height="1528" data-attachment-key="SKFMDRBL" src="attachments/SKFMDRBL.png" ztype="zimage"> | 1944](attachments/SKFMDRBL.png)

## 去噪前——静态信息准备

$S_i   [N,384]$ token单轨：token类别、是否motif、可设计性等token本身的特征

$Z_{ij} [N,N,128]$ token对：token对相对序列位置、共价键链、参考结构距离

$C_l   [A,128]$ 原子单轨：元素类型、原子级功能条件等原子本身特征

$P_{lm}   [A,K,16]$ 局部原子对：原子与其K个邻居的几何与条件边

↑以上信息为了使任意σ时信息都一样，刻意避开了”距离“相关量。距离相关在每轮重新计算。

token-原子的对应：蛋白atom14，通用生物大分子atom23

*   token、token pair预处理

![\<img alt="" width="1940" height="426" data-attachment-key="YXVQY2TM" src="attachments/YXVQY2TM.png" ztype="zimage"> | 1940](attachments/YXVQY2TM.png)

初始化token pair：把token自己和两端节点信息加起来

2层轻量Pairformer，删去所有三角计算，简单更新S和Z两个矩阵

## 双尺度消息传递

当前全原子带噪坐标$X_σ$，当前噪声尺度（时间步）σ

### Encoder

*   局部原子编码

先拿之前的$C_l$加入原子当前坐标，形成这一层的原子初始状态$Q_l   [A,128]$

SL2稀疏注意力机制：为每个query原子分配128个key原子预算，先保序列近邻，再加空间近邻（下图对角线、对角线外分别对应序列、空间），挑出每个原子的近邻$N(l)$形成Mask矩阵

![\<img alt="" width="922" height="706" data-attachment-key="UPRQUTSW" src="attachments/UPRQUTSW.png" ztype="zimage"> | 922](attachments/UPRQUTSW.png)

然后过一个带pair bias的多头注意力，将128维拆成四个头。Pair bias信息来自之前的$P_{lm}$，最后门控

![\<img alt="" width="1940" height="546" data-attachment-key="ALZ66G4J" src="attachments/ALZ66G4J.png" ztype="zimage"> | 1940](attachments/ALZ66G4J.png)

\*这里有一些工程细节，没仔细看

*   原子信息汇聚到token

用组内坐标的均值作为token的探针$A^{in}_i$，和$Q_l$算交叉注意力，最后把Si、探针、注意力全汇聚到一起作为token信息（颇有InceptionNet的美感）

![\<img alt="" width="1934" height="464" data-attachment-key="GFQQ55KA" src="attachments/GFQQ55KA.png" ztype="zimage"> | 1934](attachments/GFQQ55KA.png)

小细节：坐标均值的探针是768维，做交叉注意力前先压缩到128维，之后再扩回768维。Token装了很多原子的信息，维度要高才能撑下足够多的信息。

*   Token编码

做稀疏注意力前，先用当前距离信息更新$Z_{ij}$

![\<img alt="" width="1944" height="452" data-attachment-key="T5LLYAAC" src="attachments/T5LLYAAC.png" ztype="zimage"> | 1944](attachments/T5LLYAAC.png)

原Zij+距离分箱+上一轮距离分箱，压缩到原Z的128维后再过2层小Pairformer，交换S和Z信息

![\<img alt="" width="1944" height="306" data-attachment-key="XPJ446XV" src="attachments/XPJ446XV.png" ztype="zimage"> | 1944](attachments/XPJ446XV.png)

然后再用原子编码时相同原理的SL2稀疏注意力对token编码，过18层。pair bias来自Z，门控来自S

*   Token信息分散到各原子

依旧Attention。用Ql去注意被拆开的Ai，残差更新。

![\<img alt="" width="1954" height="448" data-attachment-key="89QA9IS4" src="attachments/89QA9IS4.png" ztype="zimage"> | 1954](attachments/89QA9IS4.png)

原子到token、token到原子的示意图：

![\<img alt="" width="988" height="674" data-attachment-key="N5L3JFZY" src="attachments/N5L3JFZY.png" ztype="zimage"> | 988](attachments/N5L3JFZY.png)

### Decoder

目前手上有静态信息+Encoder算出来的原子信息Q、token信息A、原子边信息P。若要对原子位置进行微调，还需要考虑原子-token的协调和原子间是否会靠太近。因此再过三轮Upcast和原子的SL2

*   Upcast：和刚才那个token到原子的信息分散相同。把每个token拆成三段，用组内原子的Q算交叉注意力，残差更新Ql
*   SL2：和Encoder完全一样，Ql已经更新了，因此再算一次注意力看看相对位置
*   SwiGLU前馈

重复三轮后更新坐标即可完成本轮去噪

$r^{\text{update}} = \text{Linear}_{128 \to 3}\bigl(\text{RMSNorm}(Q)\bigr) \in \mathbb{R}^{B \times A \times 3}$  |   $\hat{X}_0 = c_{\text{skip}} X_\sigma + c_{\text{out}} r^{\text{update}}$

## 数据处理

引入EDM预条件对坐标进行缩放

![\<img alt="" width="1950" height="880" data-attachment-key="9BFHQRPB" src="attachments/9BFHQRPB.png" ztype="zimage"> | 1950](attachments/9BFHQRPB.png)

Recycling机制：在每个σ时做两步预测；同时保留原子Encoder 的结果防止计算量过大

![\<img alt="" width="1946" height="774" data-attachment-key="A5LXSSCP" src="attachments/A5LXSSCP.png" ztype="zimage"> | 1946](attachments/A5LXSSCP.png)

步进的修正：和原始ddpm也不一样，采用Euler步进，更像flow matching了

![\<img alt="" width="1936" height="328" data-attachment-key="H23QKGJN" src="attachments/H23QKGJN.png" ztype="zimage"> | 1936](attachments/H23QKGJN.png)

## Notes

主要学了前向思路。很多工程细节没仔细看，训练细节没仔细看。
