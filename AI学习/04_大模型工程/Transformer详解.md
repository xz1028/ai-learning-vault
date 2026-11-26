---
type: concept
tags:
  - 大模型工程
  - Transformer
  - 注意力
  - 架构
updated: 2026-11-26
---

# Transformer详解

一句话定位：把 [[../03_深度学习/序列模型与注意力]] 里的注意力升级为完整的 Transformer——从嵌入与位置编码、缩放点积注意力的逐步推导、多头/掩码/残差/LayerNorm/FFN，到 encoder vs decoder、O(n^2) 复杂度与 FlashAttention/GQA/MQA，最后从零写出 self-attention。

## 1. 总览：一句话架构

Transformer（Vaswani et al., 2017，"Attention Is All You Need"，精读见 [[../05_论文与研究/精读-AttentionIsAllYouNeed]]）彻底抛弃循环，只靠注意力搭建 encoder-decoder。它的核心结构：

```
输入 tokens
  -> Token Embedding + Position Encoding
  -> [ 多头自注意力 -> (残差+LayerNorm) -> FFN -> (残差+LayerNorm) ] x N 层
  -> 输出表示
```

每个encoder层有两个子层：**多头自注意力**与**前馈网络 FFN**，每个子层外都包一层残差连接 + LayerNorm。decoder层再加一个"encoder-decoder 交叉注意力"和一个带因果掩码的自注意力。先看组成部件，再拼起来。

## 2. 输入嵌入与位置编码

### 2.1 Token Embedding

把每个 token id 映射成 `d_model` 维向量：`X = Embedding(ids) in R^{n x d_model}`（`n` 为序列长度）。这是一个可查表的 `nn.Embedding`，训练中学习。

### 2.2 为什么需要位置编码

自注意力对顺序**置换不变**（permutation invariant）——打乱 token 顺序，注意力输出只是跟着换个位置，内容计算不变。但语言有顺序（"我吃狗"≠"狗吃我"），必须显式注入位置信息。

### 2.3 Sinusoidal 位置编码（原始论文）

用不同频率的正余弦函数生成位置向量，直接加到词嵌入上：

```
PE(pos, 2i)   = sin(pos / 10000^{2i/d_model})
PE(pos, 2i+1) = cos(pos / 10000^{2i/d_model})
```

- `pos`：位置；`i`：维度对索引。
- **直觉**：每个维度是不同波长的正弦波（从高频到低频），相当于给每个位置编了一个"二进制时间戳"。好处是能外推到训练时没见过的长度，且任意偏移 `PE(pos+k)` 可表示为 `PE(pos)` 的线性组合（三角恒等式），便于模型学相对位置。

### 2.4 RoPE（旋转位置编码）

RoPE（Rotary Position Embedding）不把位置向量"加"进去，而是**按位置旋转 Q/K 向量**。对位置 `m` 的向量对 `(x_{2i}, x_{2i+1})`，施加二维旋转：

```
R(m) = [[cos(m*theta_i), -sin(m*theta_i)],
        [sin(m*theta_i),  cos(m*theta_i)]],  theta_i = 10000^{-2i/d}
```

把 `R(m)` 分别作用到 `q_m`、`k_n` 上，则注意力打分变为：

```
(R(m) q_m)^T (R(n) k_n) = q_m^T R(n-m) k_n = q_m^T R(n-m) k_n
```

**关键推导结果**：内积只依赖**相对位置 `n-m`**！旋转保持范数，所以绝对位置信息以"相对"形式自然进入注意力。这就是 RoPE 的核心优势——显式相对位置编码、外推性好、与注意力计算的点积天然兼容。LLaMA、Mistral、Qwen 等现代大模型普遍采用 RoPE。

## 3. 缩放点积注意力：从 QKV 到 softmax 的完整推导

这是全篇最重要的推导。[[../03_深度学习/序列模型与注意力]] 第 6 节讲了"打分-softmax-汇总"的思想，这里给出矩阵形式与每一步的来龙去脉。

### 3.1 Q、K、V 的来源

对输入 `X in R^{n x d_model}`，用三个可学习矩阵投影：

```
Q = X W_Q,  K = X W_K,  V = X W_V
```

其中 `W_Q, W_K, W_V in R^{d_model x d_k}`。三者都源自同一 `X`（自注意力），所以叫 self-attention。

**直觉分工**：

- **Query（查询）**：当前位置"我想找什么"。
- **Key（键）**：每个位置"我是什么内容"，供匹配。
- **Value（值）**：每个位置"我能提供什么信息"，被加权汇总。

类比信息检索：拿 Q 去和所有 K 比对相似度，按相似度取对应的 V。

### 3.2 打分矩阵（scaled dot-product）

先算所有 query 与所有 key 的匹配分数：

```
S = Q K^T        # S in R^{n x n}, S_{ij} = q_i . k_j
```

分母开根号：

```
S_scaled = S / sqrt(d_k)
```

**为什么要除以 sqrt(d_k)（关键推导）**：假设 `q_i, k_j` 各分量独立、均值 0 方差 1，则点积 `q_i . k_j = sum_{l=1}^{d_k} q_l k_l` 的方差是 `d_k`（因为每项乘积方差为 1，累加 `d_k` 项）。方差随维度线性增长，`d_k` 大时分数绝对值很大，会把 softmax 推入饱和区（梯度趋近 0，见 [[../03_深度学习/神经网络与训练工程]] 的 Sigmoid 饱和讨论）。除以 `sqrt(d_k)` 把方差拉回 1，让 softmax 处于梯度健康的区间。

### 3.3 softmax 归一化

对每一行（每个 query）在所有 key 上做 softmax：

```
A = softmax(S_scaled, dim=-1)     # A in R^{n x n}, 每行和为1
```

`A_{ij}` 就是"第 i 个位置对第 j 个位置的注意力权重"。

### 3.4 加权汇总出输出

```
Z = A V          # Z in R^{n x d_v}
```

`z_i = sum_j A_{ij} v_j`：第 i 个位置的输出是所有 value 按注意力权重的加权和。

### 3.5 合并成一行公式

```
Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
```

**完整数据流核对（形状）**：

| 步骤 | 形状 |
|---|---|
| X | `[n, d_model]` |
| Q,K,V | `[n, d_k]`（多头时见第 4 节） |
| `Q K^T` | `[n, n]` |
| `/sqrt(d_k)` -> softmax -> A | `[n, n]` |
| `A V` -> Z | `[n, d_v]` |

### 3.6 一个 1x1 的具体数值例子

设 `q=[1,0]`，两个 key `k1=[1,0]`、`k2=[0,1]`，`d_k=2`。分数：`q.k1=1`，`q.k2=0`，除以 `sqrt(2)` 得 `[0.707, 0]`。softmax：`[e^0.707, e^0]/sum = [0.67, 0.33]`。若 `v1=[10,0]`、`v2=[0,5]`，则 `z = 0.67*[10,0] + 0.33*[0,5] = [6.7, 1.65]`。直观看到：query 更匹配 k1，输出就更偏向 v1。

## 4. 多头注意力（Multi-Head Attention）

单个注意力只能从一个"角度"做匹配。多头注意力把 `d_model` 拆成 `h` 份，每份独立做注意力，再拼接：

```
MultiHead(Q,K,V) = Concat(head_1, ..., head_h) W_O
head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
```

- `W_i^Q, W_i^K, W_i^V in R^{d_model x d_k}`，`W_O in R^{h*d_v x d_model}`。
- 通常 `d_k = d_v = d_model / h`（如 `d_model=512, h=8, d_k=64`），保证总参数量与单头相当。

**直觉**：不同头学不同的关系——一个头关注语法主谓，一个头关注指代，一个头关注相邻词。多头让模型同时在多个"表示子空间"里做匹配，表达力大幅提升。

实现技巧：不用循环 `h` 次，而是把 `n x d_model` reshape 成 `n x h x d_k`，转置成 `h x n x d_k` 后批量矩阵乘（见第 9 节代码），一次算完所有头。

## 5. 掩码（Masking）

注意力需要两种掩码，都加在 softmax **之前**（在 scaled 分数上，把不该看的位置设成 `-inf`，softmax 后变 0）：

1. **padding mask**：序列用了 padding 补齐，要屏蔽这些无效位置，避免模型关注 `<pad>`。
2. **causal mask（因果/前瞻掩码）**：decoder 自回归生成时，位置 `i` 只能看到 `<=i` 的位置，不能"偷看未来"。掩码是一个下三角矩阵：

```
M_{ij} = 0     if j <= i
       = -inf  if j > i
```

加在分数上：`softmax(QK^T/sqrt(d_k) + M)`。这样第 i 行的未来位置权重为 0。这是 decoder-only 模型（GPT 系）能自回归生成的关键。

## 6. 残差与 LayerNorm：pre-norm vs post-norm

每个子层外都包 `x + Sublayer(x)`（残差，见 [[../03_深度学习/CNN与视觉]] 第 4.4 节的梯度直通思想）再做归一化。

- **post-norm（原始 Transformer）**：`LayerNorm(x + Sublayer(x))`。归一化在残差相加之后。
- **pre-norm（现代主流）**：`x + Sublayer(LayerNorm(x))`。归一化在子层之前。

**差异与理由**：

| 方案 | 训练稳定性 | 典型使用者 |
|---|---|---|
| post-norm | 深网需 warmup 才稳 | 原始 Transformer |
| pre-norm | 更稳，深层不易崩 | GPT-2/LLaMA/多数现代 LLM |

**直觉**：pre-norm 让残差通路保持"未经缩放的原始信号"，梯度沿 `+x` 直达，深层更稳；post-norm 每层输出都被重新归一化，深网中容易累积偏移。LayerNorm 沿特征维归一化（不依赖 batch，见 [[../03_深度学习/神经网络与训练工程]] 第 7.5 节），天然适配变长序列与自回归。

## 7. 前馈网络 FFN

对每个位置独立地做一个两层 MLP（逐位置，但同一网络共享参数）：

```
FFN(x) = W_2 * max(0, W_1 x + b_1) + b_2
```

- 输入/输出维度 `d_model`，中间层通常 `4 * d_model`（如 512 -> 2048 -> 512）。
- 激活从原始 ReLU 演化为 GELU（见 [[../03_深度学习/神经网络与训练工程]] 第 2.4 节），现代 LLM 多用 GELU/SwiGLU。

**直觉**：注意力负责"位置间信息混合"，FFN 负责"位置内的非线性变换与特征放大"，二者交替堆叠。FFN 是每层参数的大头（约占 2/3）。

## 8. Encoder vs Decoder、复杂度与高效注意力

### 8.1 三种形态

| 形态 | 组成 | 代表 | 适用 |
|---|---|---|---|
| Encoder-only | 双向自注意力 | BERT | 理解类：分类、抽取、MLM（见 [[预训练与微调]]） |
| Decoder-only | 因果自注意力 | GPT/LLaMA | 生成类：CLM、对话，当今主流 |
| Encoder-decoder | 编码器 + 带交叉注意力的解码器 | 原始 Transformer/T5 | seq2seq：翻译 |

encoder-decoder 中，decoder 有三个子层：因果自注意力、**cross-attention**（Q 来自 decoder，K/V 来自 encoder 输出，即 [[../03_深度学习/序列模型与注意力]] 的交叉注意力）、FFN。

### 8.2 复杂度

自注意力的算力与显存核心是 `n x n` 的分数矩阵：

```
时间复杂度: O(n^2 * d)      # QK^T 与 AV
显存复杂度: O(n^2)  (注意力矩阵) + O(n*d) (激活)
```

序列长度翻倍，注意力计算量翻四倍——这是长上下文的最大瓶颈。**对比 RNN**：RNN 是 O(n*d) 但串行；注意力是 O(n^2*d) 但并行。短序列注意力快，长序列则被平方项拖垮。

### 8.3 三个"省注意力"的关键技术

- **FlashAttention**：不真的把 `n x n` 矩阵写回显存，而是用分块（tiling）在 SRAM 里流式计算 softmax 与 AV，把显存从 O(n^2) 降到 O(n)，并通过算子融合大幅提速。**数学结果与标准注意力完全一致**，只是 IO 优化——这是它被广泛采用的根本原因。
- **MQA（Multi-Query Attention）**：所有头共享同一份 K、V，只有 Q 多头，把 KV cache 从 O(h*n*d) 降到 O(n*d)，显著加速推理。
- **GQA（Grouped-Query Attention）**：MQA 与标准 MHA 的折中——把头分组，每组共享一份 K/V。LLaMA-2/3 采用，兼顾质量与推理效率。

## 9. 从零实现 Self-Attention（PyTorch）

下面是多头自注意力的完整、带注释实现（ASCII 直引号），展示第 3/4/5 节每一步如何落到代码。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model=512, n_heads=8):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.dk = d_model // n_heads
        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.Wo = nn.Linear(d_model, d_model)

    def forward(self, x, causal=False, key_padding_mask=None):
        # x: [B, N, d_model]
        B, N, C = x.shape
        # 1. 投影并拆头: [B,N,C] -> [B,h,N,dk]
        q = self.Wq(x).view(B, N, self.h, self.dk).transpose(1, 2)
        k = self.Wk(x).view(B, N, self.h, self.dk).transpose(1, 2)
        v = self.Wv(x).view(B, N, self.h, self.dk).transpose(1, 2)

        # 2. 缩放点积打分: scores = Q K^T / sqrt(dk), [B,h,N,N]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dk)

        # 3. 掩码: 在 softmax 前把屏蔽位置设为 -inf
        if causal:
            mask = torch.triu(torch.ones(N, N, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        if key_padding_mask is not None:
            # key_padding_mask: [B,N], True 表示该位置是 padding
            m = key_padding_mask[:, None, None, :]      # [B,1,1,N]
            scores = scores.masked_fill(m, float("-inf"))

        # 4. softmax 得权重 [B,h,N,N], 再乘 V 汇总 -> [B,h,N,dk]
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)

        # 5. 拼头 [B,h,N,dk] -> [B,N,C], 过输出投影
        out = out.transpose(1, 2).contiguous().view(B, N, C)
        return self.Wo(out), attn      # attn 可用于可视化(第6节)

# 运行: 自回归场景打开 causal
mha = MultiHeadSelfAttention(d_model=512, n_heads=8)
x = torch.randn(2, 10, 512)
out, weights = mha(x, causal=True)
print(out.shape, weights.shape)   # [2,10,512]  [2,8,10,10]
```

**逐步对照**：

1. `view(B,N,h,dk).transpose(1,2)` 实现第 4 节的"拆头"，一次矩阵乘法算完所有头。
2. `matmul(q, k^T)/sqrt(dk)` 是第 3.2 节的缩放打分；`math.sqrt(self.dk)` 对应第 3.2 节方差推导。
3. `causal` 用上三角 `triu` 做第 5 节的因果掩码，`masked_fill(-inf)` 让 softmax 后权重为 0。
4. `F.softmax(dim=-1)` 沿 key 维归一化，`matmul(attn, v)` 是第 3.4 节的加权汇总。
5. `transpose+contiguous+view` 拼回头，过 `Wo` 完成多头输出。返回的 `weights` 即注意力矩阵，可画热力图（对应第 3.6、[[../03_深度学习/序列模型与注意力]] 第 7.2 节）。

## 10. 常见误区

1. **忘了除以 sqrt(d_k)**。会导致高维下分数过大、softmax 饱和、梯度消失，模型训不动——这是第 3.2 节推导的实践意义。
2. **掩码加在 softmax 之后**。必须加在 softmax **之前**的分数上（填 `-inf`）；softmax 后再乘 0 会破坏归一化，语义错误。
3. **把 sinusoidal 位置编码当作可学习参数**。原始版是固定公式，不随训练更新；可学习位置嵌入是另一种方案，两者别混。
4. **RoPE 实现成"加到 Q/K 上"**。RoPE 是**旋转**（乘旋转矩阵），不是相加；旋转后才能保证内积只依赖相对位置（第 2.4 节推导）。
5. **decoder 误用双向自注意力**。生成必须加 causal mask，否则偷看未来导致推理时崩坏。
6. **把 QKV 当成三个独立输入的产物**。自注意力里它们都来自同一个 `X`，只是不同投影；交叉注意力里 Q 与 K/V 才来自不同序列。
7. **认为 FlashAttention 改变了注意力数学**。它只是 IO 优化，结果等价；别把它和"稀疏注意力/近似注意力"混为一谈。

## 11. 动手练习与检验标准

**练习 1（缩放的必要性数值验证）**：固定随机 Q/K，分别用 `QK^T` 与 `QK^T/sqrt(d_k)` 送进 softmax，统计两种情况下注意力权重的熵（或最大权重），观察 `d_k=512` 时未缩放版本是否退化成 one-hot。检验标准：能用第 3.2 节方差推导解释现象。

**练习 2（掩码正确性）**：用第 9 节代码，令 `N=5`、`causal=True`，打印 `weights[0,0]` 一行，确认第 4/5 个位置权重为 0 且行和为 1；再加一个 `key_padding_mask`，确认 padding 位权重为 0。检验标准：能解释为何掩码要在 softmax 前填 `-inf`。

**练习 3（多头拆解）**：把 `n_heads` 从 8 改成 1 和 16（`d_model` 不变），观察参数量是否变化、注意力热力图模式是否不同。检验标准：能说明第 4 节"`d_k=d_model/h` 保持参数量不变"的设计，并解释多头表达力差异。

## 延伸资源（GitHub / 菜鸟教程）

- [datawhalechina/llms-from-scratch-cn](https://github.com/datawhalechina/llms-from-scratch-cn)：从零构建 LLM 中文版，其 self-attention 与 Transformer 块章节逐行实现可对照本篇第 3/9 节，适合把推导变成代码。
- [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)：PyTorch 手搓 ChatGPT 项目，用最直白的代码实现多头注意力与 GPT，配合第 4/5/8 节理解掩码与 decoder-only。
- [datawhalechina/happy-llm](https://github.com/datawhalechina/happy-llm)：从零开始构建大模型，中文讲解位置编码（含 RoPE）与注意力优化，配合第 2.4/8.3 节。
- [NumPy 教程](https://www.runoob.com/numpy/numpy-tutorial.html)：补矩阵乘法、reshape、transpose 等基础，确保第 3.5 节形状核对与第 9 代码里的张量操作无障碍。

## 12. 相关笔记

- [[../03_深度学习/序列模型与注意力]]
- [[预训练与微调]]
- [[MOC-大模型工程]]
- [[../03_深度学习/MOC-深度学习]]
- [[../05_论文与研究/精读-AttentionIsAllYouNeed]]
- [[../03_深度学习/神经网络与训练工程]]
- [[../06_就业与面试/面经-大模型]]
