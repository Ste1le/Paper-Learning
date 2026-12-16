# RFdiffusion4-Proteina

BioXiv, November 2026, Nvidia & David Baker et al.

## Overview

在RFD3的基础上引入VAE结构，先用锚点+局部latent建模生物大分子，使之在隐空间上进行Flow Transformer去噪，最后解码。

![\<img alt="" width="2342" height="874" data-attachment-key="LSXAZ4RX" src="attachments/LSXAZ4RX.png" ztype="zimage"> | 2342](attachments/LSXAZ4RX.png)

## VAE架构

配置对称，各自采用12层、12头768维token Transformer+SwiGLU

### Encoder

![\<img alt="" width="1970" height="482" data-attachment-key="796Y9HCN" src="attachments/796Y9HCN.png" ztype="zimage"> | 1970](attachments/796Y9HCN.png)

心旷神怡，熟悉的VAE配方回来了！把每个token及其相关的所有一堆信息拼成一坨大东西，经过庞大的Transformer转化为这个token对应的32维latent；作为VAE，自然是输出32个μ和σ

### Decoder

![\<img alt="" width="1932" height="814" data-attachment-key="2XMVUNJF" src="attachments/2XMVUNJF.png" ztype="zimage"> | 1932](attachments/2XMVUNJF.png)

把32维latent加一点信息，还原成每个原子的坐标、掩码（原子存在头）和残基身份（也就是直接出氨基酸序列，不用再LigandMPNN）

### VAE预训练

![\<img alt="" width="1940" height="516" data-attachment-key="72QSK5TN" src="attachments/72QSK5TN.png" ztype="zimage"> | 1940](attachments/72QSK5TN.png)

Loss = （位置损失+残基序列误差+原子存在误差）+（一个权重非常小的KL项）

## 去噪主干

![\<img alt="" width="1938" height="1414" data-attachment-key="RB84FT28" src="attachments/RB84FT28.png" ztype="zimage"> | 1938](attachments/RB84FT28.png)

依旧single、pair自注意+互相注意+循环

### 初始化

![\<img alt="" width="1938" height="688" data-attachment-key="82G9ZIIR" src="attachments/82G9ZIIR.png" ztype="zimage"> | 1938](attachments/82G9ZIIR.png)

S \[L, 768]：描述token信息，由锚点坐标、latent、一坨条件fi拼起来\
Z \[L, L, 384]：token对信息，由距离分箱dij、token对条件fij、时间条件c\_pair拼起来。

### Pair - Single

每个block先更新Single轨

![\<img alt="" width="1936" height="200" data-attachment-key="DIEITQ5S" src="attachments/DIEITQ5S.png" ztype="zimage"> | 1936](attachments/DIEITQ5S.png)

AdaNorm：根据时间条件c实时调节缩放/每个通道的权重

![\<img alt="" width="1934" height="318" data-attachment-key="R8KQS3PP" src="attachments/R8KQS3PP.png" ztype="zimage"> | 1934](attachments/R8KQS3PP.png)

依旧pair biased attention

![\<img alt="" width="1934" height="390" data-attachment-key="7CZYA3MQ" src="attachments/7CZYA3MQ.png" ztype="zimage"> | 1934](attachments/7CZYA3MQ.png)门控残差更新；过AdaNorm和SwiGLU之后再门控残差更新（何意味

### Single - Pair

![\<img alt="" width="1938" height="312" data-attachment-key="S27CRI4Y" src="attachments/S27CRI4Y.png" ztype="zimage"> | 1938](attachments/S27CRI4Y.png)

用Single信息更新Pair，由于参数量太大了原文献隔一轮更新一次

![\<img alt="" width="1928" height="480" data-attachment-key="R5RX7IXH" src="attachments/R5RX7IXH.png" ztype="zimage"> | 1928](attachments/R5RX7IXH.png)

依旧三角乘法更新，outgoing+incoming残差门控更新zij

## 输出、训练与采样

还是看不懂Recycling…

### 输出

![\<img alt="" width="1922" height="658" data-attachment-key="9CDN5A4D" src="attachments/9CDN5A4D.png" ztype="zimage"> | 1922](attachments/9CDN5A4D.png)

用处理好的token信息S输出锚点、latent两类共35维的速度

### 训练

![\<img alt="" width="1936" height="486" data-attachment-key="ZY7QC7N7" src="attachments/ZY7QC7N7.png" ztype="zimage"> | 1936](attachments/ZY7QC7N7.png)

独立抽取锚点和对应latent的噪声进行训练

![\<img alt="" width="1938" height="744" data-attachment-key="CX23AMF9" src="attachments/CX23AMF9.png" ztype="zimage"> | 1938](attachments/CX23AMF9.png)

损失的计算。注：去噪训练和VAE两头ED训练时独立分开的，训练Flow matching时应冻结VAE

# Notes

Recycling、反向传播、工程细节
