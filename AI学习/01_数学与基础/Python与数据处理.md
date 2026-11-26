---
type: concept
tags:
  - Python
  - 数据处理
  - NumPy
  - PyTorch
updated: 2026-11-26
---

# Python与数据处理

一句话定位：把 [[数学基础]] 里的抽象概念变成可运行代码，掌握从环境隔离、数组计算、表格清洗、可视化到 sklearn 建模与 PyTorch 自动微分的完整工程链条。

## 1. 定位：从数学到工程的桥

[[数学基础]] 告诉你矩阵乘法是什么，这一篇告诉你如何在计算机上高效算它、如何把乱糟糟的真实表格变成干净的特征矩阵、如何用统一的接口训练模型，以及为什么显式写梯度在 PyTorch 时代已经不需要了。

工具分工：

| 工具 | 角色 | 对应数学概念 |
|---|---|---|
| NumPy | 多维数组与向量化计算 | 向量、矩阵、广播 |
| Pandas | 表格数据的读取与清洗 | 样本表、特征列 |
| Matplotlib/Seaborn | 探索性可视化 EDA | 分布、相关性的直观检验 |
| scikit-learn | 传统机器学习的统一接口 | 本章所有经典模型 |
| PyTorch | 张量与自动微分 | 神经网络、反向传播 |

## 2. 环境管理：一项目一环境

### 2.1 为什么必须隔离环境

不同项目依赖冲突是新手最常见的灾难：项目 A 要 `numpy 1.x`，项目 B 要 `numpy 2.x`；全局安装会互相覆盖。正确做法是**每个项目一个独立虚拟环境**，依赖锁在 `pyproject.toml` / `requirements.txt` 里。

### 2.2 用 uv（推荐，快）

```bash
# 安装 uv（macOS/Linux）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 在项目目录创建环境 + 锁定 Python 版本
cd my_project
uv init
uv venv --python 3.11
source .venv/bin/activate

# 加依赖并锁定
uv add numpy pandas scikit-learn matplotlib seaborn torch
# 会生成 pyproject.toml 和 uv.lock
```

### 2.3 用 conda（数据科学常用）

```bash
conda create -n my_project python=3.11
conda activate my_project
conda install numpy pandas scikit-learn matplotlib seaborn
conda install pytorch -c pytorch
```

原则：**永远不要往 base 环境里乱装包**；项目根目录保留依赖文件，别人 `uv sync` 或 `pip install -r requirements.txt` 就能复现。

## 3. NumPy 广播

### 3.1 什么是广播

广播（broadcasting）让形状不同的数组按规则自动对齐做逐元素运算，无需写循环也无需复制数据。规则：从尾部维度开始对齐，某维度大小为 1 时可拉伸，缺失维度视为 1。

```python
import numpy as np

A = np.array([[1, 2, 3],
              [4, 5, 6]])        # (2, 3)
b = np.array([10, 20, 30])       # (3,) -> 视为 (1, 3) -> 拉伸成 (2, 3)
print(A + b)
# [[11 22 33]
#  [14 25 36]]

# 偏置加到整批样本: X (batch, features) + bias (features,)
X = np.random.randn(4, 3)
bias = np.array([0.1, 0.2, 0.3])
Y = X + bias  # 每一行都加同一个 bias
```

### 3.2 常见坑

- 形状 `(3,)` 和 `(3, 1)` 不一样：前者是行向量，后者是列向量，广播结果不同。
- 广播不会真正复制数据，但滥用会产生难懂的形状错误；调试时打印 `.shape` 是最快的方法。
- 想显式控制维度时用 `reshape` 或 `keepdims=True`（softmax 里就靠它保持可广播形状，见 [[数学基础]]）。

## 4. Pandas 数据清洗

真实数据总是缺值、有异常、有字符串类别。Pandas 的 `DataFrame` 是二维表格，列就是特征。

### 4.1 缺失值

```python
import pandas as pd

df = pd.read_csv("data.csv")
print(df.isna().sum())          # 每列缺失数

# 数值列用中位数填充（对异常值稳健），类别列用众数
num_cols = df.select_dtypes(include="number").columns
cat_cols = df.select_dtypes(include="object").columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())
df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])
```

原则：填充值只能用训练集统计量，不能用全量数据（否则造成数据泄漏，见 [[../02_机器学习/评估与调参]]）。所以实践中把填充封装进 sklearn Pipeline。

### 4.2 异常值

```python
# 用 IQR 法检测: 超出 [Q1-1.5IQR, Q3+1.5IQR] 视为异常
Q1, Q3 = df["income"].quantile([0.25, 0.75])
IQR = Q3 - Q1
mask = (df["income"] < Q1 - 1.5*IQR) | (df["income"] > Q3 + 1.5*IQR)
df.loc[mask, "income"] = df["income"].median()
```

不要无脑删除异常值：它们可能是重要信号。先可视化判断是录入错误还是真实极端样本。

### 4.3 类别编码

```python
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

# 无序类别（颜色、城市）用 one-hot
# 有序类别（低/中/高）可用 ordinal
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
encoded = ohe.fit_transform(df[["city"]])
```

`handle_unknown="ignore"` 保证测试集出现训练集没见过的类别时不报错。树模型也可直接用 `pd.get_dummies` 或类别 dtype。

## 5. Matplotlib/Seaborn 做 EDA

EDA（探索性数据分析）的目的是在建模前理解分布、相关性和异常。

```python
import matplotlib.pyplot as plt
import seaborn as sns

# 单变量分布
sns.histplot(df["age"], kde=True)
plt.show()

# 数值特征之间的相关性热力图
sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm")
plt.show()

# 类别对目标的影响
sns.boxplot(x="city", y="income", data=df)
plt.show()
```

看什么：目标变量是否偏斜、特征与目标是否相关、是否有的类别样本极少（提示不平衡问题，见 [[../02_机器学习/无监督与特征工程]]）。EDA 的结论直接决定后面做什么特征工程。

## 6. scikit-learn 的 fit/predict/transform 范式

sklearn 所有模型与转换器都遵循统一协议：

- **转换器**（Scaler、Encoder）：`fit(X)` 学习参数（如均值），`transform(X)` 应用变换，`fit_transform(X)` 一步完成。
- **估计器**（模型）：`fit(X, y)` 训练，`predict(X)` 出标签，`predict_proba(X)` 出概率。

```python
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # 只在训练集 fit
X_test_scaled = scaler.transform(X_test)         # 测试集只 transform

model = LogisticRegression()
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
```

**最关键纪律**：任何 `fit` 只能在训练集上做，测试集只准 `transform`。用 `Pipeline` 把"缩放+模型"串起来，能自动保证这一点：

```python
from sklearn.pipeline import Pipeline

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression()),
])
pipe.fit(X_train, y_train)       # 内部自动只对训练集 fit scaler
y_pred = pipe.predict(X_test)
```

## 7. PyTorch 张量与自动微分初体验

### 7.1 张量

`torch.Tensor` 就是能在 GPU 上算、能自动求梯度的多维数组，和 NumPy 的 `ndarray` 类似：

```python
import torch

x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])  # (2, 2)
w = torch.randn(2, 1, requires_grad=True)   # 需要求梯度的权重
y = x @ w                                   # (2, 1)
print(y.shape)
```

### 7.2 自动微分

设 `requires_grad=True` 的张量参与运算，PyTorch 会自动记录计算图。调用 `loss.backward()` 沿图反向传播，梯度累积在 `.grad` 里：

```python
# 接上: y = x @ w, 假设目标是全 1
target = torch.ones(2, 1)
loss = ((y - target) ** 2).mean()
loss.backward()                 # 自动链式法则, 不需要手写 ∂L/∂w
print(w.grad)                   # 梯度已填好

with torch.no_grad():
    w -= 0.1 * w.grad           # 手动更新参数
w.grad.zero_()                  # 清空梯度, 否则下次 backward 会叠加!
```

三个必须记住的点：

1. `loss.backward()` 自动完成链式法则，对应 [[数学基础]] 第 4.2 节。
2. 每次更新前必须 `optimizer.zero_grad()`（或 `w.grad.zero_()`），否则梯度会累积。
3. 参数更新要在 `no_grad` 上下文或用优化器完成，避免被记进计算图。

## 8. 随机种子与可复现

实验结果不可复现会让调参毫无意义。固定所有随机源：

```python
import os
import random
import numpy as np
import torch

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

# 追求严格可复现（会降低速度）
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

sklearn 里大多数随机相关对象也有 `random_state` 参数，显式传入同一个值。

## 9. 完整示例：从读取表格到训练模型

下面是一段端到端代码：读取 CSV、清洗、EDA 提示、用 Pipeline 做预处理+训练+评估。

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

np.random.seed(42)

# 1. 读取表格: 假设有 age, income, city 三个特征, target 为是否购买
df = pd.read_csv("customers.csv")
X = df.drop(columns=["target"])
y = df["target"]

num_cols = ["age", "income"]
cat_cols = ["city"]

# 2. 划分: 先分再处理, 杜绝泄漏
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 3. 预处理: 数值列补中位数+标准化, 类别列补众数+one-hot
numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
categorical = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocess = ColumnTransformer([
    ("num", numeric, num_cols),
    ("cat", categorical, cat_cols),
])

# 4. 模型 + 串成 Pipeline
pipe = Pipeline([
    ("prep", preprocess),
    ("model", RandomForestClassifier(n_estimators=200, random_state=42)),
])

# 5. 训练与评估
pipe.fit(X_train, y_train)
proba = pipe.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)
print(classification_report(y_test, pred))
print("ROC-AUC:", roc_auc_score(y_test, proba))
```

逐段要点：

- 第 2 步**先划分再预处理**，且预处理写在 Pipeline 里，保证 `fit` 只发生在训练集。
- `stratify=y` 保持训练/测试的正负样本比例一致，对不平衡数据尤其重要。
- `OneHotEncoder(handle_unknown="ignore")` 处理测试集新出现的类别。
- 评估指标的含义与选择见 [[../02_机器学习/评估与调参]]；这个模型属于 [[../02_机器学习/监督学习]] 的集成方法范畴。

## 10. 常见误区

1. **在全局环境里混装所有项目的包**。迟早遇到版本冲突；坚持一项目一环境，并保留依赖锁文件。
2. **对整个数据集先 `fit_transform` 再划分**。这是数据泄漏，测试集信息混进训练，指标虚高。正确顺序是先划分、预处理只在训练集 `fit`。
3. **忘记 `zero_grad()`**。PyTorch 梯度会累积，不清零会导致参数更新翻倍甚至发散。
4. **用 `pd.get_dummies` 后忘记对齐训练/测试列**。测试集少一个类别就列数不匹配；用 sklearn 的 Encoder 可自动对齐。
5. **只固定 `np.random.seed`**。PyTorch、Python 内置 random、CUDA 都有独立随机源，要全部固定才真正可复现。
6. **把广播和复制混为一谈**。广播零拷贝，但写出 `(3,)` + `(1, 3)` 这种意外形状时结果会匪夷所思，务必打印 shape 检查。

## 11. 动手练习与检验标准

**练习 1（Broadcast 挑战）**：不运行代码，先手算 `np.array([1,2,3]) + np.array([[1],[2],[3]])` 的形状和结果，再运行验证。检验标准：能说清 `(3,)` 和 `(3,1)` 广播机制的区别。

**练习 2（泄漏诊断）**：故意把 9. 节代码的划分放到 Pipeline 之后（即先对整个 df 做 `fit_transform`），对比两次的 ROC-AUC。检验标准：能解释为什么泄漏版指标虚高，并指出正确写法。

**练习 3（自动微分验证）**：用 PyTorch 对一个简单函数 `y = w^2 * x`，令 `x=3`，在 `w=2` 处用 `backward()` 求 `dy/dw`，再用 [[数学基础]] 的解析梯度 `2wx=12` 对照。检验标准：两者相等，且能解释 `zero_grad()` 的作用。

## 延伸资源（GitHub / 菜鸟教程）

- [Python pip / Anaconda 说明](https://www.runoob.com/python3/python3-pip.html)：配合第 2 节补 pip 与 conda 的包管理基础，理解 uv/conda 环境隔离背后的同一套思想。
- [NumPy 教程](https://www.runoob.com/numpy/numpy-tutorial.html)：配合第 3 节查数组创建、形状与广播规则，把偏置加到整批样本的例子亲手跑通。
- [Pandas 教程](https://www.runoob.com/pandas/pandas-tutorial.html)：配合第 4 节查 DataFrame 选择、缺失值与类别列的常用 API，照着改写一遍清洗代码。
- [Matplotlib 教程](https://www.runoob.com/matplotlib/matplotlib-tutorial.html)：配合第 5 节补绘图语法，把 EDA 直方图与相关性热力图换成自己数据集的版本。

## 12. 相关笔记

- [[MOC-数学与基础]]
- [[数学基础]]
- [[../02_机器学习/监督学习]]
- [[../02_机器学习/无监督与特征工程]]
- [[../02_机器学习/评估与调参]]
- [[../03_深度学习/神经网络与训练工程]]
- [[../07_项目实战/项目-表格预测]]
