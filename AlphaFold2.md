# AlphaFold2

Nature, May 2021, Google Deepmind

## Overview

![\<img alt="" width="2350" height="794" data-attachment-key="ZI8B7PFI" src="attachments/ZI8B7PFI.png" ztype="zimage"> | 2350](attachments/ZI8B7PFI.png)

Feature: Input sequence(1, r, c), MSA(s-1, r, c) -- sequence features\
              Pairing(r, r, c), Templates(r, r, c) -- pair features (Focus on correlation between residues)

## Encoder

![\<img alt="" width="2380" height="638" data-attachment-key="T5WUQJ3M" src="attachments/T5WUQJ3M.png" ztype="zimage"> | 2380](attachments/T5WUQJ3M.png)

MSA part:

![\<img alt="" width="2174" height="798" data-attachment-key="TEQZUQUX" src="attachments/TEQZUQUX.png" ztype="zimage"> | 2174](attachments/TEQZUQUX.png)

![\<img alt="" width="2038" height="908" data-attachment-key="CA2IYWFB" src="attachments/CA2IYWFB.png" ztype="zimage"> | 2038](attachments/CA2IYWFB.png)

对MSA的行列分别算一次多头注意力\
details：QK之后加上pair bias；门控控制V的更新

Transition：通道数从c扩到4c，ReLU后再从4c压缩到c，Transformer惯例了

Outer Product Mean：用奇怪的方法把MSA中i、j两个&#x73;*\*c*的矩阵压缩成一个c’的向量，更新给pair\_ij

![\<img alt="" width="2082" height="1198" data-attachment-key="UR3JGI7U" src="attachments/UR3JGI7U.png" ztype="zimage"> | 2082](attachments/UR3JGI7U.png)

Pair Part: 两种三角机制，ResNet连接

![\<img alt="" width="1662" height="1480" data-attachment-key="DVFEYZAC" src="attachments/DVFEYZAC.png" ztype="zimage"> | 1662](attachments/DVFEYZAC.png)

三角乘法更新：GNN思路，更新ij边的信息。分别门控压缩第i、j两行，用ik、jk组成ijk三角形，利用i、j、k的关系考虑几何因素。逐项相乘后再门控聚合更新。\
做了“outgoing”和“incoming”两次。\
\*（本来是用来简化计算三角注意力的，后来发现效果不如两个一起用）

![\<img alt="" width="1480" height="1532" data-attachment-key="LSJ8LR2S" src="attachments/LSJ8LR2S.png" ztype="zimage"> | 1480](attachments/LSJ8LR2S.png)

三角自注意力：依旧更新z\_ij. 在注意力模块中，输入一整行zi；偏置输入为整个矩阵，将c个通道压缩成每个i、j元为标量的偏置bij。公式5中注意力分数为qij\*kik+bjk，意为用ik、jk两条边的信息更新ij的信息，最后加入门控更新。另一个注意力分数是qij\*kkj+bki，实在有点抽象了。

![\<img alt="" width="2346" height="404" data-attachment-key="4E88TZUG" src="attachments/4E88TZUG.png" ztype="zimage"> | 2346](attachments/4E88TZUG.png)

信息都是有向的，故zij可能不能与zji。c图为四种三角机制示意图。

## Decoder

![\<img alt="" width="2376" height="712" data-attachment-key="R4EUHW87" src="attachments/R4EUHW87.png" ztype="zimage"> | 2376](attachments/R4EUHW87.png)

用计算好的sequence、pair通过IPA对frame进行一步步更新。这里用的还是SE(3)变换，到了AF3才引入Diffusion进行骨架生成。核心难点在于IPA。

![\<img alt="" width="2004" height="1256" data-attachment-key="HP4L8HI6" src="attachments/HP4L8HI6.png" ztype="zimage"> | 2004](attachments/HP4L8HI6.png)

IPA的输出仍然是对si进行更新。在Transformer的多头注意力上更进一步的是，它不仅考虑了多头注意力，并为每个残基生成了4\*3个“虚拟点”，qkv各三个。打分时，Transformer的标量特征考虑两个残基的“相关性”，后面虚拟点的一项可用于判断两个残基在空间中的距离；距离大时，即使标量特征很好，打分也会下降。最后把zij、vj、虚拟点vj全部合在一起，过线性层后更新si。

随后可以用复杂的数学计算更新残基位置，不再多写了。

## Notes

只记了核心的计算方法。还有Recycling、无监督学习等其他数据处理的实用方法，如果后续二次精读时可以进一步关注。
