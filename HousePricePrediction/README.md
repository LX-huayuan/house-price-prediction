# 房价预测 - House Prices: Advanced Regression Techniques

[![Kaggle](https://img.shields.io/badge/Kaggle-Top%2020%25-blue?logo=kaggle)](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
[![Python](https://img.shields.io/badge/Python-3.8+-green?logo=python)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

基于 [Kaggle House Prices 竞赛](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) 的完整数据科学项目。从数据探索、特征工程到模型优化，展示了端到端的机器学习回归问题解决方案。

## 📊 Kaggle 排名

![Kaggle 排名 Top 20%](screenshots/kaggle_ranking.png)

> **最终分数: 0.12414 (RMSLE) | 排名: 1049/5191 (Top 20%)**

---

## 目录

- [项目概述](#项目概述)
- [EDA 探索性数据分析](#1-eda-探索性数据分析)
- [数据清洗](#2-数据清洗)
- [特征工程](#3-特征工程)
- [模型对比实验](#4-模型对比实验)
- [超参数调优](#5-超参数调优)
- [结果与分数演进](#6-结果与分数演进)
- [踩坑记录与经验总结](#7-踩坑记录与经验总结)
- [快速开始](#快速开始)
- [项目结构](#项目结构)

---

## 项目概述

| 项目 | 说明 |
|------|------|
| **任务** | 根据 79 个房屋特征预测住宅售价 |
| **类型** | 监督学习 - 回归 |
| **训练集** | 1,460 套房屋 |
| **测试集** | 1,459 套房屋 |
| **特征** | 35 数值 + 43 类别 = 78 个（不包含 Id） |
| **评估指标** | RMSLE (Root Mean Squared Logarithmic Error) |
| **最优分数** | **0.12414** |

---

## 1. EDA 探索性数据分析

### 1.1 目标变量分布

`SalePrice` 呈明显的**右偏分布**，均值 $180,921 远大于中位数 $163,000，少数豪宅拉高了平均值。

```
count      1460
mean    180,921
std      79,442
min      34,900
25%     129,975
50%     163,000
75%     214,000
max     755,000
```

> 💡 **发现**：取 `log1p` 对数后近似正态分布，因此在训练时对目标做 log 变换。

### 1.2 缺失值分析

79 个特征中有 **19 个存在缺失值**（25%），按缺失程度分级处理：

| 缺失率 | 特征 | 处理策略 |
|--------|------|---------|
| >80% | PoolQC, MiscFeature, Alley, Fence | 直接删除 |
| 5%~60% | Garage*, Bsmt*, FireplaceQu, MasVnr* | 填充 None/0（缺失=没有该设施） |
| <5% | LotFrontage, Electrical, KitchenQual 等 | 填充中位数/众数 |

> 💡 **关键认知**：缺失值不能一刀切填 0 或中位数。比如 `GarageType=None` 表示没有车库，`FireplaceQu=None` 表示没有壁炉，这些缺失本身是有信息量的。

### 1.3 相关性分析

数值特征与房价的 Top 10 相关性：

| 排名 | 特征 | 相关系数 | 含义 |
|------|------|---------|------|
| 1 | OverallQual | 0.79 | 整体质量评级 |
| 2 | GrLivArea | 0.71 | 地上居住面积 |
| 3 | GarageCars | 0.64 | 车库容量 |
| 4 | GarageArea | 0.62 | 车库面积 |
| 5 | TotalBsmtSF | 0.61 | 地下室面积 |
| 6 | 1stFlrSF | 0.61 | 一楼面积 |
| 7 | FullBath | 0.56 | 全套浴室数 |
| 8 | TotRmsAbvGrd | 0.53 | 地上总房间数 |
| 9 | YearBuilt | 0.52 | 建造年份 |
| 10 | YearRemodAdd | 0.51 | 翻修年份 |

![特征相关性热力图](screenshots/correlation_heatmap.png)

### 1.4 异常值检测

通过 `GrLivArea vs SalePrice` 散点图发现两个异常样本：

- **Id=1298**：面积 ~4,500 sqft，售价仅 ~$160,000（大面积低售价，可能是录入错误）
- **Id=523**：面积 ~5,600 sqft，售价仅 ~$190,000（同上）

这两个样本被移除，避免干扰模型学习。

![异常值散点图](screenshots/outlier_scatter.png)

---

## 2. 数据清洗

### 清洗策略分类

| 类别 | 策略 | 特征 | 理由 |
|------|------|------|------|
| **A 类** | 直接删除 | PoolQC, MiscFeature, Alley, Fence | 缺失 > 80%，信息量不足 |
| **B 类** | 填充 None/0 | Garage*, Bsmt*, FireplaceQu, MasVnr* | 缺失代表"没有该设施" |
| **C 类** | 填充统计值 | LotFrontage(社区中位数), Electrical(众数) 等 | 少量随机缺失 |

### 关键注意事项

- **`MSSubClass` 是类别编码**：虽以数字存储（20, 30, 40...），但代表建筑类型，需转为字符串避免被当作数值计算
- **分组填充 `LotFrontage`**：临街宽度在同一社区内高度相似，按 `Neighborhood` 分组填充中位数比全局填充更合理
- **邻里统计防泄露**：`NeighPrice`、`NeighQual` 在合并 train/test 前用训练集单独计算，避免使用测试集信息

---

## 3. 特征工程

共构造 **19 个新特征**，分为四类：

### 3.1 面积类特征（聚合多个相关列）

| 特征 | 构造方式 | 设计思路 |
|------|---------|---------|
| `TotalSF` | TotalBsmtSF + 1stFlrSF + 2ndFlrSF | 总使用面积 |
| `TotalHomeSF` | TotalSF + TotalPorchSF + WoodDeckSF | 含阳台/甲板/门廊的全口径面积 |
| `TotalBath` | FullBath + 0.5×HalfBath + BsmtFullBath + 0.5×BsmtHalfBath | 统一浴室口径 |
| `TotalPorchSF` | OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch | 所有门廊面积 |

### 3.2 时间/年份类特征

| 特征 | 构造方式 | 设计思路 |
|------|---------|---------|
| `HouseAge` | YrSold - YearBuilt | 售出时房龄 |
| `RemodAge` | YrSold - YearRemodAdd | 翻修后年数 |
| `IsRemod` | YearBuilt ≠ YearRemodAdd | 是否翻修过 |

### 3.3 交互特征（特征交叉）

| 特征 | 构造方式 | 设计思路 |
|------|---------|---------|
| `QualAgeScore` | OverallQual × (2025 - YearBuilt) | 质量与新旧程度的平衡评分 |
| `Qual_TotalSF` | OverallQual × TotalSF | 质量 × 面积的综合体量 |
| `BathPerBed` | TotalBath / BedroomAbvGr | 每卧室浴室数 |
| `BathRatio` | (FullBath + BsmtFullBath) / BedroomAbvGr | 完整浴室与卧室比 |
| `SFPerRoom` | TotalSF / TotRmsAbvGrd | 每房间面积（空间感） |
| `LotUtilization` | TotalHomeSF / LotArea | 土地利用率 |

### 3.4 二元标识特征

| 特征 | 含义 | 
|------|------|
| `HasGarage` | 是否有车库 |
| `HasBsmt` | 是否有地下室 |
| `HasFireplace` | 是否有壁炉 |
| `Has2ndFloor` | 是否有二楼 |

### 3.5 邻里统计特征

| 特征 | 构造方式 | 为什么有效 |
|------|---------|-----------|
| `NeighPrice` | 各社区房价中位数 | 位置是最强信息，同社区价格高度相关 |
| `NeighQual` | 各社区平均质量评分 | 社区整体品质的代理变量 |

### 🏆 哪些特征对提升帮助最大？

从多轮实验的经验判断（虽然未做精确的排列重要性分析）：

1. **`NeighPrice` + `NeighQual`**（最大贡献）— 社区信息直接压缩了大部分价格的区域性差异
2. **`TotalHomeSF`** — 全口径面积比 `GrLivArea` 更全面
3. **`QualAgeScore`** — 同时捕捉质量和房龄的联合效应
4. **`Has2ndFloor`** — 简单二元特征意外有效，区分了平房和楼房

---

## 4. 模型对比实验

### 4.1 尝试过的模型

| 模型 | 基线 RMSE | 优缺点 | 结论 |
|------|----------|--------|------|
| **LassoCV** | ~0.130 | 简单、可解释、自动特征选择 | 线性模型难以捕捉复杂交互 |
| **Ridge** | ~0.135 | 比 Lasso 更平滑 | 效果不如 Lasso |
| **XGBoost** | **0.12956** | 树模型、天然处理非线性 | 基线最佳 |
| **XGBoost + Lasso + Ridge 加权集成** | 0.133 | 泛化能力反而下降 | ❌ 放弃 |
| **XGBoost + 特征增强 + Optuna** | 0.12710 | 综合最优 | ✅ 采用 |

### 4.2 为什么最终选择 XGBoost？

1. **非线性能力强**：房价与特征之间不是简单线性关系（比如面积增大到一定程度后边际效应递减）
2. **天然处理缺失值**：XGBoost 内部可以学习缺失值的最优分裂方向，我们只需填充 0 即可
3. **不依赖特征缩放**：无需归一化/标准化，偏度修正甚至**有反效果**（见踩坑记录）
4. **正则化完备**：L1 + L2 正则、子采样、列采样，防止过拟合

### 4.3 为什么没有用深度学习？

特征维度不足（~300 维 One-Hot 编码后），且 1,460 条样本对于神经网络太少，容易过拟合。树模型在这种"宽表"（少量样本 + 大量手工特征）场景效果更好。

### 4.4 模型集成为什么失败了？

尝试了 **XGBoost + Lasso + Ridge 加权平均**，期望不同模型的误差互相抵消。但实际上：
- Lasso/Ridge 和 XGBoost 的误差方向高度一致
- 集成后分数从 0.12710 恶化到 0.13372
- **结论**：三个模型的预测高度相关，加权平均没有降低方差，反而被较弱的 Lasso/Ridge 拉低

---

## 5. 超参数调优

### 5.1 方法演进

| 方法 | 搜索次数 | 效果 | 
|------|---------|------|
| 手动调参 | ~10 次 | 效率低，方向盲目 |
| GridSearchCV | ~60 组合 | 固定网格，盲区大 |
| **Optuna** | **100 trials** | 贝叶斯自适应搜索，高效 |

### 5.2 Optuna 搜索空间

```python
params = {
    'n_estimators':  [500, 2000],
    'max_depth':      [2, 7],
    'learning_rate':  [0.005, 0.1],
    'subsample':      [0.6, 1.0],
    'colsample_bytree': [0.6, 1.0],
    'min_child_weight': [1, 8],
    'reg_alpha':      [1e-5, 1.0],
    'reg_lambda':     [1e-5, 1.0],
}
```

### 5.3 为什么 Optuna 比 GridSearch 好？

- GridSearch 均匀撒网，很多无用组合被白白测试
- Optuna 的 TPE（Tree-structured Parzen Estimator）算法会根据历史结果动态调整搜索方向，把算力集中在有潜力的参数区域
- 100 次试验在笔记本上约 10-15 分钟即可完成

### 5.4 最终参数

通过 100 轮 Optuna 搜索得到的最优参数（具体值因随机种子略有浮动），然后用于 5-Fold 交叉验证预测。

---

## 6. 结果与分数演进

| 版本 | 主要变动 | Kaggle 分数 | 提升 |
|------|---------|-------------|------|
| v1 | XGBoost 基线 + 网格搜索 | 0.12956 | — |
| v2 | +17 手工特征 + 邻里统计 + Optuna | 0.12710 | -0.00246 |
| v3 | +5-Fold 交叉验证替代单次划分 | **0.12414** | -0.00296 |

![模型指标对比](screenshots/model_metrics.png)

> **从 0.12956 到 0.12414，累计提升了 4.2%**，足以在排行榜上跃升约 300 个名次。

---

## 7. 踩坑记录与经验总结

### 🕳️ 坑 1：偏度校正对树模型无效甚至有害

**做了什么**：看到特征有 20+ 个偏度 > 0.75，对它们做了 `log1p` 变换，让分布更接近正态。

**结果**：Kaggle 分数反而**变差**了。

**原因**：XGBoost 是基于决策树的模型，它只关心特征的相对排序，不关心分布形态。对数变换改变了特征之间的量纲关系和交互模式，反而破坏了树模型能够自然学习到的模式。

> ✅ **教训**：偏度校正/标准化对线性模型（Lasso/Ridge）和神经网络是必要的，但对树模型（XGBoost/LightGBM/RandomForest）不必做。

### 🕳️ 坑 2：模型集成不是银弹

**做了什么**：XGBoost + Lasso + Ridge 三个模型加权平均，期望集成后分数更好。

**结果**：分数从 0.12710 恶化到 0.13372。

**原因**：有效集成需要基学习器"好而不同"（高准确率 + 低相关性）。当所有模型预测高度相关时，集成只在"稀释"最好的模型。

> ✅ **教训**：不要为了"看起来高级"而集成。只在基模型有差异性时集成才有效。

### 🕳️ 坑 3：单次 train/val 划分不稳定

**做了什么**：`train_test_split(test_size=0.2, random_state=42)` 单次划分，调参和评估都用同一个验证集。

**结果**：调出的参数可能过拟合到这个特定划分，提交到 Kaggle 时分数波动。

**解决**：改用 5-Fold 交叉验证，每折在 80% 数据上训练、20% 上验证，最终对测试集的预测是 5 个模型的平均。

> ✅ **教训**：交叉验证是减少方差、提高泛化能力的免费午餐，尤其在只有 ~1400 条样本时。

### 🕳️ 坑 4：邻里统计特征的数据泄露陷阱

**做了什么**：最初直接在合并后的 `all_data` 上计算邻里统计。

**问题**：这样做会让测试集的信息"泄露"到训练集中（虽然不明显，因为是在计算统计量时污染了），违反竞赛的公平性原则。

**正确做法**：先在训练集上计算 `groupby('Neighborhood').median()`，再用结果映射到整个数据集。

> ✅ **教训**：任何涉及分组统计的特征，必须严格在训练集上计算，避免不经意间使用测试集信息。

### 🕳️ 坑 5：MSSubClass 的数值陷阱

`MSSubClass` 的值是 20, 30, 40, 50...，看起来像数值，但实际上是建筑类型编码（1层、2层、复式等）。如果不转成字符串，XGBoost 会把它当成连续值去分裂（比如 `MSSubClass < 35`），这在逻辑上是错误的。

> ✅ **教训**：拿到数据后先看数据字典，不要根据 `dtype` 推测变量的语义。

### 📋 核心经验总结

1. **特征工程 > 调参 > 换模型**：精心设计的特征带来的提升远大于换一个更强的模型
2. **理解缺失值的原因比填什么更重要**：缺失即信息
3. **简单有效 > 复杂花哨**：不要为了看起来很厉害而上复杂方案
4. **交叉验证是必需品不是奢侈品**：尤其在样本量小的场景
5. **树模型不需要数据预处理**：不要照搬教科书上给线性模型设计的预处理流程

---

## 快速开始

### 环境

```bash
pip install pandas numpy scikit-learn xgboost optuna
```

### 训练 & 预测

```bash
cd HousePricePrediction
python model.py
```

运行后生成 `submission.csv`，提交到 [Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/submit) 即可。

### Jupyter Notebook

```bash
jupyter notebook analysis.ipynb
```

`analysis.ipynb` 包含完整的交互式探索过程：数据概览 → 可视化 → 异常值检测 → 一步步构建最终模型。

---

## 项目结构

```
HousePricePrediction/
├── data/
│   ├── train.csv               # 训练集 (1,460 × 81)
│   ├── test.csv                # 测试集 (1,459 × 80)
│   └── data_description.txt    # 官方特征说明
├── screenshots/
│   ├── kaggle_ranking.png      # Kaggle 排名截图
│   ├── outlier_scatter.png     # 异常值检测图
│   ├── correlation_heatmap.png # 特征相关性热力图
│   └── model_metrics.png       # 模型效果对比图
├── model.py                    # 完整训练流程代码
├── analysis.ipynb              # Jupyter 交互式分析
└── README.md                   # 本文件
```

---

## 数据集来源

[Kaggle - House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

> Ames Housing Dataset 由 Dean De Cock 编译，包含爱荷华州 Ames 市 2006-2010 年的住宅销售数据，是波士顿房价数据集的进阶替代品。
