# Day44 手写 Transformer

## 一句话
每个词同时看所有词，按相关程度加权汇总信息，这就是注意力；堆叠多层就是 GPT。

## 核心公式
$$\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
Q 是我在找什么，K 是我有什么标签，V 是我的内容。除以 sqrt(d_k) 防止点积过大导致 softmax 梯度消失。

## 手写了什么（notebooks/day44_transformer.py）
- 缩放点积注意力 + 因果掩码（不能偷看未来词）
- 多头注意力：切成 4 个头并行看不同关系
- 正弦位置编码：注意力本身无序，靠它知道词序
- 解码器块：注意力 + 前馈网络 + 残差 + LayerNorm
- MiniGPT：词嵌入 + 2 层解码器 + 输出头，字符级语言模型

## 实测
参数量 103063；训练 400 步 loss 3.274 -> 0.079；
生成 "the transformer reads every word at once. attention lets each word look at the words that matter"
测试 5/5：注意力权重和为1、因果掩码挡住未来、位置编码、生成形状、loss 下降且文本连贯。

## 面试问答
1. 为什么除 sqrt(d_k)？点积方差随维度增大，softmax 进入饱和区梯度近零，缩放拉回。
2. 多头为什么有用？单头只能学一种关系，多头并行学语法/指代/位置等多种。
3. 位置编码为什么需要？自注意力对顺序不敏感，打乱词序输出不变，必须注入位置。
4. 残差和 LayerNorm 干什么？残差让深层网络梯度直达，LayerNorm 稳定每层分布。
5. GPT 和 BERT 区别？GPT 只用解码器加因果掩码做生成，BERT 用编码器双向看做理解。
6. 注意力复杂度？O(T^2 d)，序列翻倍计算变四倍，长上下文贵的原因，FlashAttention 优化显存读写不改变复杂度。
