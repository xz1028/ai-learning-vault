---
type: paper
tags:
  - 论文精读
  - LoRA
  - 微调
  - 低秩
updated: 2026-11-26
---

# 精读-LoRA

一句话定位：精读 Hu et al. 2021《LoRA: Low-Rank Adaptation of Large Language Models》——从"全量微调太贵"的问题背景，到 `W + BA` 低秩更新的完整推导、参数量计算、QLoRA 演进、实验结论与选型建议，配可运行代码，工程全流程见 [[../04_大模型工程/预训练与微调]]。

## 1. 论文信息

- 标题：LoRA: Low-Rank Adaptation of Large Language Models
- 作者：Edward J. Hu 等（Microsoft Research）
- 发表：ICLR 2022
- 一句话贡献：**冻结预训练模型权重，在 Transformer 层注入可训练的低秩分解矩阵，用极少参数（万倍减少）实现接近全量微调的效果，且不增加推理延迟（可合并）。**

## 2. 问题背景：全量微调太贵

### 2.1 全量微调的痛点

预训练大模型（GPT-3 175B、甚至 7B/13B）参数量巨大。全量微调（fine-tuning 所有权重，见 [[../04_大模型工程/预训练与微调]]）的问题：

- **显存与存储成本爆炸**：每个下游任务都要存一份完整的模型副本。GPT-3 每任务 175B 参数（数百 GB），多任务部署不可行。
- **训练成本高**：要更新并存储所有参数的梯度与优化器状态（Adam 的动量/二阶矩），显存通常是模型本身的 3-4 倍。
- **切换任务慢**：为每个任务加载一套完整权重。

### 2.2 已有方案的不足

- **Adapter（适配器）**：在层间插入小模块，参数少，但**增加推理延迟**（串行额外层），且参数效率仍不够高。
- **Prefix tuning / Prompt tuning**：在输入前加可学习前缀，难优化、效果不稳定，且占用上下文长度。

### 2.3 核心洞察

论文观察到两个关键事实：

1. **过参数化的预训练模型在适配下游任务时，权重更新具有很低的"内在秩"（intrinsic rank）**——真正需要调整的信息维数远小于参数总量。
2. 全量微调的具体权重变化 `ΔW` 可以合理地用**低秩矩阵**近似。

由此提出：冻结 `W`，用两个小矩阵的乘积 `B A` 表示更新 `ΔW`。

## 3. 低秩更新推导

### 3.1 形式化

对一个预训练权重矩阵 `W_0 in R^{d x k}`（如注意力投影），全量微调是学习 `ΔW`，前向变为：

```
h = W_0 x + ΔW x
```

LoRA 冻结 `W_0`，把 `ΔW` 约束为两个低秩矩阵的乘积：

```
h = W_0 x + (B A) x
```

其中 `A in R^{r x k}`、`B in R^{d x r}`，`r << min(d, k)`（论文常用 r=1~64）。

- `A` 用高斯随机初始化，`B` 初始化为零矩阵（保证训练开始时 `BA=0`，行为等同预训练模型）。
- 训练时**只更新 A 和 B**，W_0 冻结。
- 缩放：`ΔW x` 前乘 `alpha / r`，用于归一化不同 r 下的更新幅度（`alpha` 是超参）。

### 3.2 为什么低秩是合理的（直觉与论证）

- **内在秩假说**：预训练已学到通用表示，适配具体任务只需在少数方向调整。大量实验（论文第 5.1 节）显示 r 很小（甚至 r=1）时仍能追平全量微调，说明更新确实集中在低维子空间。
- **与全量微调的关系**：当 `r = min(d, k)` 时，`BA` 能表示任意 `ΔW`，LoRA 退化为全量微调的表达能力。因此 LoRA 是"受限但够用"的更新——用低秩先验换参数效率。
- **结构化效果**：论文比较了不同权重矩阵与 r 的影响，发现同时适配 `W_q` 和 `W_v` 效果最好，且增大 r 不一定提升（说明低秩假设成立）。

### 3.3 推理零延迟的关键

因为 `W_0` 和 `BA` 都是线性（仿射）变换，部署前可**合并**：

```
W_merged = W_0 + (alpha/r) * B A
```

合并后用 `W_merged` 做前向，结构与原模型完全相同，**不增加任何推理计算或延迟**。这是 LoRA 优于 Adapter 的关键（Adapter 的额外层无法合并掉）。需要切换任务时，减去旧的 `BA`、加上新的 `BA` 即可，切换成本是加载一个极小的增量。

## 4. 参数量计算（核心考点）

设原矩阵 `W_0 in R^{d x k}`（参数量 `d*k`）：

- LoRA 参数量 = `r*k + d*r = r(d + k)`。
- **压缩比** = `r(d+k) / (d*k) = r/d + r/k`（很小，因 r << d,k）。

**具体例子**：GPT-3 175B，论文中 LoRA 可训参数从 175B 降到约 **0.01%（万倍减少）**；检查点大小从数百 GB 降到几 MB（只存 A/B）。

再算一个直观例子：`d=k=4096`，`r=8`：

```
全量: 4096 * 4096 = 16,777,216
LoRA: 8 * (4096 + 4096) = 65,536
比例: 65,536 / 16,777,216 = 0.39%  (约 1/256)
```

**注意**：LoRA 减少的是"可训练参数"与"存储增量"，**基座模型本身仍需加载**（占用显存），所以训练显存不会降到 1/256——主要省在优化器状态与梯度（这部分与可训参数成正比），并省去多任务完整副本的存储。

## 5. QLoRA：进一步压缩到消费级显卡

QLoRA（Dettmers et al. 2023）把 LoRA 与 4-bit 量化结合，让单张 48GB（甚至 24GB）显卡即可微调 65B 模型。三大创新（见 [[../04_大模型工程/评测对齐与部署]] 第 8 节量化背景）：

1. **4-bit NormalFloat（NF4）**：针对正态分布权重设计的最优 4-bit 量化数据类型，比普通 INT4 信息损失更小。
2. **双量化（Double Quantization）**：对量化常数再量化一次，进一步省显存。
3. **分页优化器（Paged Optimizers）**：用 NVIDIA 统一内存，在显存峰值时把优化器状态换出到 CPU 内存，避免 OOM。

**关键设计**：**基座模型以 4-bit 量化并冻结，LoRA 适配器仍以 16-bit 训练**。量化的是不改变的部分，训练的是高精度的微小增量——两者结合把"模型显存"和"训练参数"同时压到极低。QLoRA 在 65B/33B 上追平全量微调的 16-bit 效果。

## 6. 实验结论

论文主要实验（ROUGE 摘要、GLUE、GPT-3 175B 指令跟随）结论：

1. **参数效率极高**：LoRA 用万倍更少的可训参数，在多个任务上追平甚至超过全量微调。
2. **r 很小就够**：r=1~4 在多数任务已接近最优；增大 r 收益有限，印证低秩假设。
3. **适配哪些矩阵有讲究**：同时适配 `W_q` 和 `W_v` 通常最好；只适配一个或适配 FFN 权重效果较差。
4. **与 Adapter 对比**：同参数量下 LoRA 质量更高，且**推理零延迟**（可合并），Adapter 有额外延迟。
5. **低秩子空间分析**：不同 r 下学到的子空间高度重叠，说明真正有用的方向集中在少数维度；r 增大只是引入少量额外有用方向 + 大量随机噪声。

## 7. 何时用 LoRA vs 全量微调

| 维度 | LoRA | 全量微调 |
|---|---|---|
| 可训参数 | 极少（0.01%-1%） | 100% |
| 训练显存 | 低（省梯度/优化器状态） | 高（3-4x 模型） |
| 多任务存储 | 每任务几 MB 适配器 | 每任务完整副本 |
| 推理延迟 | 可合并，零额外延迟 | 无额外 |
| 效果上限 | 接近全量，复杂任务可能略逊 | 上限最高 |
| 灾难性遗忘 | 较轻（基座冻结） | 更明显 |
| 适用 | 资源受限、多任务、快速迭代 | 数据充足、算力充足、追求极致 |

**决策建议**：

- **默认先试 LoRA**：绝大多数下游适配（领域问答、风格化、指令跟随）LoRA 足够，性价比最高。
- **需要极致效果且算力充足**：考虑全量微调，或 LoRA 增大 r + 覆盖更多层。
- **显存极紧 / 消费级显卡**：用 QLoRA。
- **多个相似任务**：共享一个基座 + 多套 LoRA 适配器，切换成本极低——这是 LoRA 的杀手级场景。

## 8. 关键代码片段

用 HuggingFace `peft` 给模型加 LoRA 并训练（QLoRA 只需再加量化配置）：

```python
# pip install transformers peft datasets bitsandbytes torch
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model

model_name = "Qwen/Qwen2.5-0.5B-Instruct"  # 小模型便于演示
tokenizer = AutoTokenizer.from_pretrained(model_name)

# ---------- 标准 LoRA ----------
model = AutoModelForCausalLM.from_pretrained(model_name)
lora_config = LoraConfig(
    r=8,                       # 秩，第 3/4 节
    lora_alpha=16,             # 缩放 alpha，第 3.1 节
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],  # 第 6.3 节: 适配 W_q/W_v 最好
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# 输出类似: trainable params: 81,920 || all params: 494M || trainable%: 0.016%

# ---------- QLoRA: 4-bit 量化基座 + 16-bit LoRA (第 5 节) ----------
# from transformers import BitsAndBytesConfig
# bnb = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_quant_type="nf4",        # NF4
#     bnb_4bit_use_double_quant=True,   # 双量化
#     bnb_4bit_compute_dtype=torch.bfloat16,
# )
# model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb)
# model = get_peft_model(model, lora_config)

# ---------- 训练 (示意，dataset 需自行准备) ----------
# args = TrainingArguments(output_dir="./out", per_device_train_batch_size=1,
#                          num_train_epochs=1, learning_rate=2e-4)
# Trainer(model=model, args=args, train_dataset=dataset).train()

# ---------- 合并权重，推理零延迟 (第 3.3 节) ----------
# merged = model.merge_and_unload()
# merged.save_pretrained("./merged")
```

**手动实现核心低秩更新**（理解 `BA` 与缩放）：

```python
import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, linear, r=8, alpha=16):
        super().__init__()
        self.base = linear              # 冻结的 W_0
        for p in self.base.parameters():
            p.requires_grad = False
        d, k = linear.weight.shape
        self.A = nn.Parameter(torch.randn(r, k) * 0.01)  # 高斯初始化
        self.B = nn.Parameter(torch.zeros(d, r))          # B 初始化为 0
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale
        #                          ^低秩增量 BA x^   第3.1节
```

## 9. 面试要点

1. **"LoRA 的原理？"** —— 冻结 W_0，用 `BA` 低秩分解表示 ΔW，只训 A/B；依据"更新的内在秩低"的观察。
2. **"为什么低秩可行？"** —— 预训练已学到通用表示，适配只需少数方向；论文实验显示 r 很小就够，且不同 r 的子空间高度重叠。
3. **"LoRA 的参数量怎么算？"** —— `r(d+k)`，比例 `r/d + r/k`，能现场算例子（上面 4096/r=8 的 0.39%）。
4. **"B 为什么初始化为 0、A 高斯？"** —— 让训练起点 `BA=0`，与预训练模型行为一致，稳定训练；非对称初始化打破对称便于学习。
5. **"LoRA 为什么推理零延迟？"** —— 可合并 `W_merged = W_0 + (alpha/r) BA`，结构不变；这是相对 Adapter 的优势。
6. **"QLoRA 做了什么？"** —— 4-bit NF4 量化冻结基座 + 16-bit LoRA + 双量化 + 分页优化器，把微调搬到消费级显卡。
7. **"LoRA 怎么选 r 和 target_modules？"** —— r 常取 8/16，小任务 r=1~4 就够；优先 `q_proj`/`v_proj`；r 大不一定好。
8. **"LoRA 有什么局限？"** —— 效果上限可能略低于全量微调；r/目标模块需调；量化基座有轻微精度损失。

## 10. 常见误区

1. **以为 LoRA 让训练显存降到 1/256**。它省的是梯度与优化器状态（与可训参数成正比），**基座模型仍要加载**；显存降幅没那么夸张，QLoRA 才进一步压基座。
2. **认为 r 越大越好**。论文消融显示 r 增大收益有限甚至下降；低秩假设下小 r 已捕获主要方向。
3. **混淆 LoRA 与 Adapter 的延迟**。LoRA 可合并、推理零延迟；Adapter 的额外层不能合并，有延迟。
4. **把 alpha/r 缩放当可省**。它控制更新幅度，r 变化时保持量级稳定；去掉会影响训练动态。
5. **只适配一个投影矩阵就期待最佳效果**。论文显示 `W_q` + `W_v` 一起适配通常最好，需按任务实测。
6. **以为 QLoRA 训练的是 4-bit 参数**。量化的是冻结的基座；LoRA 适配器本身仍是 16-bit 高精度训练。

## 11. 动手练习 / 检验标准

**练习 1（参数量计算）**：给定 `d=k=2048`、`r=16`，手算 LoRA 参数量与压缩比；再算 GPT-3 175B 场景为何能降到约 0.01%。检验标准：能熟练用 `r(d+k)` 与 `r/d+r/k`。

**练习 2（消融复现）**：在小模型上分别设 r=1/4/8/64 微调同一任务，对比效果与可训参数量。检验标准：能复述论文"r 小就够、增大收益有限"的结论并解释。

**练习 3（合并验证）**：手动实现第 8 节 `LoRALinear`，训练后调用 `merge_and_unload` 等价合并，验证合并前后前向输出一致。检验标准：能写出 `W_merged = W_0 + (alpha/r)BA` 并说明为何零延迟。

**练习 4（QLoRA 实操）**：在有足够显存的环境取消注释第 8 节 QLoRA 配置，对比标准 LoRA 的显存占用与效果。检验标准：能说清 NF4、双量化、分页优化器各自解决什么。

## 延伸资源（GitHub / 菜鸟教程）

- [datawhalechina/self-llm](https://github.com/datawhalechina/self-llm)：开源大模型微调与部署指南，配合第 5/8 节实操 LoRA / QLoRA，含多个国产模型的完整微调流程。
- [datawhalechina/happy-llm](https://github.com/datawhalechina/happy-llm)：从零开始构建大模型，配合第 2/3 节理解"低秩更新"的由来与参数效率。
- [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)：配合第 8 节手动实现，对照注意力投影层理解 target_modules 为何选 q/v 投影。
- [NumPy 教程](https://www.runoob.com/numpy/numpy-tutorial.html)：补矩阵乘法与形状推导基础，确保第 3/4 节低秩分解与维度计算无障碍。

## 12. 相关笔记

- [[论文阅读方法]]
- [[MOC-论文阅读]]
- [[../04_大模型工程/预训练与微调]]
- [[精读-AttentionIsAllYouNeed]]
- [[精读-RAG]]
- [[../04_大模型工程/评测对齐与部署]]
- [[../08_模板/模板-论文精读]]
- [[../04_大模型工程/Transformer详解]]
- [[../06_就业与面试/面经-大模型]]
