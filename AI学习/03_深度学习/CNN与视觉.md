---
type: concept
tags:
  - 深度学习
  - 计算机视觉
  - CNN
updated: 2026-11-26
---

# CNN与视觉

一句话定位：把 [[神经网络与训练工程]] 的全连接层换成带结构先验的卷积层，讲清卷积/感受野/池化的计算、四条经典网络主线的演进（一直到 ResNet 的残差梯度推导），并落到迁移学习与一个可运行的 PyTorch 图像分类流程。

## 1. 为什么图像不能用全连接层直接做

一张 `224x224x3` 的彩色图拉平后有约 15 万个输入。若第一层全连接有 1000 个神经元，参数量就是 `150000 x 1000 = 1.5 亿`——仅一层就极易过拟合，还完全忽略了图像的结构。

图像有两条关键先验（见 [[MOC-深度学习]] 第 3 节）：

1. **局部性**：像素只与附近像素强相关，一个神经元没必要看整张图。
2. **平移等变**：猫出现在左上角或右下角，都是"猫"，同样的边缘/纹理检测器应在全图复用。

卷积层正是把这两条先验编码进网络：用**局部连接**和**权值共享**取代全连接。

## 2. 卷积运算

### 2.1 二维互相关（工程上的"卷积"）

深度学习里的"卷积"严格说是**互相关（cross-correlation）**。给定输入 `X` 和卷积核 `K`（大小 `k_h x k_w`），输出位置 `(i,j)`：

```
Y[i,j] = sum_{a=0}^{k_h-1} sum_{b=0}^{k_w-1} X[i+a, j+b] * K[a,b]
```

**直觉**：把核当作一个"模板/滤波器"，在图上滑动，逐位置算"局部区域与模板的匹配度"（加权和）。核学到的就是边缘、颜色块、纹理等模式。数学卷积会翻转核，但深度学习用互相关即可（核可学习，翻转与否不影响表达能力）。

### 2.2 多通道与多核

- 输入有 `C_in` 个通道（如 RGB 的 3 通道），卷积核形状是 `C_in x k_h x k_w`，它在所有通道上加权求和，输出**一个**通道。
- 用 `C_out` 个这样的核并排，输出 `C_out` 个通道（特征图）。
- 所以一层卷积的参数量是 `C_out x C_in x k_h x k_w`（加偏置 `C_out` 个）。

### 2.3 关键超参数：padding 与 stride

- **padding `p`**：在输入边缘补 0，让输出尺寸别缩太快，也能保留边缘信息。
- **stride `s`**：核每次滑动的步长，`s>1` 时降采样、减少计算。

输出尺寸公式（向下取整）：

```
H_out = floor((H_in + 2p - k_h) / s) + 1
W_out = floor((W_in + 2p - k_w) / s) + 1
```

常见的 `k=3, p=1, s=1` 保持尺寸不变（"same" 卷积）；`k=1` 的 1x1 卷积只做通道混合、不改空间尺寸，大量用于瓶颈结构。

### 2.4 感受野（Receptive Field）

**定义**：输出特征图上一个神经元"看"到的原始输入区域大小。

逐层递推（对 `s` 累加）：

```
RF_l = RF_{l-1} + (k_l - 1) * jump_{l-1}
jump_l = jump_{l-1} * s_l
```

其中初始 `RF_0=1, jump_0=1`。**直觉**：堆叠小核（如两层 3x3）能获得接近一个大核（如一层 5x5）的感受野，但参数更少、非线性更多——这是 VGG 的核心思想（见第 4.3 节）。计算示例：两层 3x3、stride 都 1，`RF_1=3`，`jump_1=1`，`RF_2=3+(3-1)*1=5`，等于一层 5x5 的感受野。

## 3. 池化（Pooling）

池化对局部区域做下采样，无参数，作用是压缩空间尺寸、扩大后续层的感受野、并带来一定的平移不变性。

- **最大池化 MaxPool**：取窗口最大值，保留最显著特征（边缘/纹理），最常用。
- **平均池化 AvgPool**：取窗口均值，保留整体信息，常用于网络末端（如 ResNet/GoogleNet 的全局平均池化 GAP）。

`k=2, s=2` 的池化把空间尺寸减半。注意：池化会丢失位置精度，所以目标检测/分割需要特殊设计（如空洞卷积、反卷积），超出本篇范围。

## 4. 四条经典网络主线

### 4.1 LeNet-5（1998）：卷积网络的起点

`C1(5x5) -> AvgPool -> C3(5x5) -> AvgPool -> FC -> FC -> 10类`。用于手写数字识别，确立了"卷积-池化-全连接"的基本范式。受限于算力，规模很小。

### 4.2 AlexNet（2012）：深网引爆ImageNet

8 层（5 卷积 + 3 全连接），首次大规模成功的关键 ingredient：ReLU（替代 sigmoid，见 [[神经网络与训练工程]] 第 2.3 节）、Dropout、数据增强、GPU 训练、LRN（局部响应归一化，后被 BN 取代）。它证明了"大数据 + 深网 + 强算力"的威力。

### 4.3 VGG（2014）：小核堆叠换深度

用统一的 `3x3` 卷积和 `2x2` MaxPool 堆到 16/19 层。**核心洞察**：两层 3x3 的感受野等于一层 5x5（第 2.4 节推导），但参数量从 `25*C^2` 降到 `2*9*C^2`，还多了一次 ReLU 非线性。VGG 结构规整、迁移学习好用，缺点是参数量巨大（全连接占大头）。

### 4.4 ResNet（2015）：让超深网络可训

**问题**：网络加深到一定程度，训练误差反而上升（退化问题 degradation），这不是过拟合，而是深层难以优化。

**解法**：残差块（residual block）。让层不去拟合目标映射 `H(x)`，而是拟合残差 `F(x) = H(x) - x`，输出为

```
y = F(x) + x
```

这个 `+x` 是**恒等快捷连接（identity shortcut）**。

**残差的梯度推导（为什么有用）**：

前向：`y = F(x) + x`。反向时，损失对 `x` 的梯度为

```
dL/dx = dL/dy * (dF/dx + 1) = dL/dy + dL/dy * dF/dx
```

注意那个 `+1`（来自 `d(x)/dx = 1`）。它提供了一条**不经过任何权重、直接回传的梯度通路**：即使 `F` 的雅可比 `dF/dx` 很小（深层饱和），`dL/dx` 仍至少含有 `dL/dy` 这一项。这从数学上保证了梯度能顺畅流回浅层，缓解梯度消失与退化。这也是它和普通网络 `y=F(x)` 时 `dL/dx = dL/dy * dF/dx`（一旦 `dF/dx` 小梯度就被掐断）的本质区别。

当维度变化时（下采样/通道数变），shortcut 改用 1x1 卷积投影：`y = F(x) + W_s x`。

ResNet-50/101/152 用"瓶颈块"（1x1 降维 -> 3x3 -> 1x1 升维）进一步减参数，是今天最常用的视觉 backbone，也是 [[../04_大模型工程/Transformer详解]] 里残差连接的思想源头。

## 5. 迁移学习

从头训练 ImageNet 级模型代价极高。迁移学习借用大数据预训练模型的权重：

1. **特征提取**：冻结（freeze）卷积 backbone，只重训最后的分类头。适合小数据集（几百张）。
2. **微调（fine-tune）**：解冻 backbone 顶部若干层（甚至全部），用**更小的学习率**（如 1e-4，比头部小 10 倍）连同新任务一起训练。适合中等数据集。

**操作步骤**：加载 `torchvision.models` 预训练权重 -> 替换 `fc`/`classifier` 为新类别数 -> 先冻结 backbone 训头部 -> 再解冻高层微调 -> 用 [[../02_机器学习/评估与调参]] 的验证集早停挑最佳。

**关键注意**：预处理必须与预训练模型一致（`ImageNet` 的 mean/std 归一化）；小数据上微调整个网络易过拟合，先冻结更稳。迁移学习的思想在 [[../04_大模型工程/预训练与微调]] 的大模型场景里会升级为 LoRA/QLoRA。

## 6. 数据增强

数据增强在不增加真实标注的情况下扩充训练分布，是抗过拟合、提升泛化的低成本手段，尤其与 [[神经网络与训练工程]] 的 dropout/L2 互补。

- **几何变换**：随机裁剪、翻转（水平翻转对自然图像安全，对文字/医学图像慎用）、旋转、缩放、平移。
- **颜色变换**：亮度/对比度/饱和度扰动、色彩 jitter。
- **高级**：MixUp（两张图线性混合，标签也混合）、CutMix（拼接局部）、AutoAugment（搜索最优策略）。

**注意**：增强只对训练集做，验证/测试集只做确定性的 resize + normalize，否则评估标准被改变，违背 [[../02_机器学习/评估与调参]] 的"测试集只能用一次"。

## 7. PyTorch CNN 图像分类代码

一个带残差块的小型 CNN + 完整训练/评估循环（ASCII 直引号），可直接跑 CIFAR-10。

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

torch.manual_seed(0)

# 1. 数据增强(仅训练) + 归一化
train_tf = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
val_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
train_ds = datasets.CIFAR10("./data", True, transform=train_tf, download=True)
val_ds   = datasets.CIFAR10("./data", False, transform=val_tf, download=True)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=2)
val_loader   = DataLoader(val_ds, batch_size=256, shuffle=False)

# 2. 残差块 (对应第 4.4 节 y = F(x) + x)
class ResidualBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c), nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.relu = nn.ReLU()
    def forward(self, x):
        return self.relu(self.f(x) + x)        # 恒等 shortcut

class TinyResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU())
        self.layer = nn.Sequential(ResidualBlock(32), ResidualBlock(32))
        self.pool = nn.AdaptiveAvgPool2d(1)     # 全局平均池化 GAP
        self.fc = nn.Linear(32, 10)
    def forward(self, x):
        x = self.stem(x)
        x = self.layer(x)
        x = self.pool(x).view(x.size(0), -1)
        return self.fc(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TinyResNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

def run_epoch(loader, train):
    model.train(train)
    total, correct, n = 0.0, 0, 0
    with torch.enable_grad() if train else torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                loss.backward()
                optimizer.step()
            total += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += y.size(0)
    if train:
        scheduler.step()
    return total / n, correct / n

for ep in range(20):
    tl, ta = run_epoch(train_loader, True)
    vl, va = run_epoch(val_loader, False)
    print(f"epoch {ep:02d} | train {tl:.4f}/{ta:.3f} | val {vl:.4f}/{va:.3f}")
```

**读代码的四个关键点**：

1. `Conv2d(c_in, c_out, k, padding=p, stride=s)` 的参数顺序；`bias=False` 是因为后面接了 BatchNorm（BN 自带平移参数，卷积偏置冗余）。
2. 残差块的 `self.f(x) + x` 要求输入/输出通道与尺寸一致，这里都是 32 通道且 stride=1。
3. `AdaptiveAvgPool2d(1)` 做全局平均池化，把每个通道压成一个数，替代大全连接以大幅减参数。
4. 训练增强只在 `train_tf`，验证用 `val_tf`；`run_epoch` 的 `model.train(train)` 控制 dropout/BN 行为。

## 8. 常见误区

1. **输出尺寸算错**。牢记公式 `floor((H+2p-k)/s)+1`；`padding='same'` 在 stride=1 时保持尺寸，但 stride>1 时不能简单套用。
2. **把互相关当数学卷积纠结翻转**。深度学习核是学出来的，翻转与否不影响表达力，实现统一用互相关即可。
3. **残差连接维度不匹配直接相加**。下采样或通道变化时 shortcut 必须用 1x1 卷积投影，否则 shape 报错。
4. **对验证集做随机数据增强**。会让评估标准漂移，测出的指标不可信，见 [[../02_机器学习/评估与调参]]。
5. **迁移学习时预处理与预训练模型不一致**。用了 ImageNet 权重就必须用其 mean/std 归一化，否则输入分布错位，特征失效。
6. **认为池化越多越好**。过度池化丢失空间信息，对检测/分割尤其致命。

## 9. 动手练习与检验标准

**练习 1（尺寸与感受野手算）**：对一个输入 `32x32`，依次经过 `Conv3x3(p=1,s=1)`、`MaxPool2x2(s=2)`、`Conv3x3(p=1,s=1)`，手算每层输出尺寸与最终感受野。检验标准：尺寸公式与感受野递推都用对，能解释为何小核堆叠等效大核。

**练习 2（残差消融）**：把第 7 节代码的 `self.f(x) + x` 改成 `self.f(x)`（去掉 shortcut），训练同样轮数。检验标准：能画出两条训练曲线，说明残差连接如何降低深层训练误差、并解释 `dL/dx` 里那个 `+1` 的作用。

**练习 3（迁移学习对比）**：用 `torchvision.models.resnet18(weights=DEFAULT)` 替换第 7 节模型，比较"冻结 backbone 只训头部"与"解冻微调全部层"在小样本 CIFAR 子集上的验证准确率与过拟合程度。检验标准：能说明何时该冻结、微调用的学习率为何要小。

## 延伸资源（GitHub / 菜鸟教程）

- [d2l-ai/d2l-zh](https://github.com/d2l-ai/d2l-zh)：《动手学深度学习》中文版第 5/6 章逐节对应本篇第 2/3 节的卷积、padding/stride、池化，第 7 章 ResNet 可对照第 4.4 节残差推导，代码可直接运行。
- [OpenCV 机器学习与深度学习](https://www.runoob.com/opencv/cpp-opencv-ml-deep-learning.html)：菜鸟教程的 OpenCV 深度学习条目，用于补卷积、滤波等底层图像操作直觉，配合第 2 节理解"核在图上滑动"的过程。
- [datawhalechina/leedl-tutorial](https://github.com/datawhalechina/leedl-tutorial)：李宏毅教程用图解讲 CNN 的"小核堆叠、感受野、迁移学习"，配合第 2/4/5 节建立直观理解。

## 10. 相关笔记

- [[神经网络与训练工程]]
- [[序列模型与注意力]]
- [[MOC-深度学习]]
- [[../07_项目实战/项目-图像分类]]
- [[../04_大模型工程/评测对齐与部署]]
- [[../04_大模型工程/Transformer详解]]
- [[../06_就业与面试/面经-机器学习与深度学习]]
