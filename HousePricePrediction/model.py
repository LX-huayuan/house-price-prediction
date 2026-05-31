"""
房价预测 - House Prices: Advanced Regression Techniques
=========================================================
基于 Kaggle 竞赛的房价预测项目。
包含：缺失值处理、特征工程、Optuna超参数搜索、KFold交叉验证预测。

最终 Kaggle 分数: 0.12414 (RMSLE)

使用方法:
    pip install pandas numpy scikit-learn xgboost optuna
    python model.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. 数据加载
# ============================================================
print("=" * 60)
print("1. 加载数据")
print("=" * 60)

train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
print(f"训练集: {train.shape}")
print(f"测试集: {test.shape}")

# ============================================================
# 2. 异常值处理
# ============================================================
print("\n" + "=" * 60)
print("2. 异常值处理")
print("=" * 60)

drop_ids = [1298, 523]
train = train.drop(drop_ids).reset_index(drop=True)
train_labels = train['SalePrice']
print(f"删除 {len(drop_ids)} 个异常样本后: {train.shape[0]} 个训练样本")
print(f"房价范围: {train_labels.min():,} ~ {train_labels.max():,} 美元")

# ============================================================
# 3. 数据清洗
# ============================================================
print("\n" + "=" * 60)
print("3. 数据清洗")
print("=" * 60)

# 邻里统计（合并前用训练集计算，避免数据泄露）
neigh_price = train.groupby('Neighborhood')['SalePrice'].median()
neigh_qual = train.groupby('Neighborhood')['OverallQual'].mean()

all_data = pd.concat([
    train.drop(['Id', 'SalePrice'], axis=1),
    test.drop('Id', axis=1)
], axis=0, ignore_index=True)

# MSSubClass 是类别编码不是数值
all_data['MSSubClass'] = all_data['MSSubClass'].astype(str)

# 邻里统计特征
all_data['NeighPrice'] = all_data['Neighborhood'].map(neigh_price)
all_data['NeighQual'] = all_data['Neighborhood'].map(neigh_qual)

# A类: 删除缺失 > 80% 的列
high_missing = ['PoolQC', 'MiscFeature', 'Alley', 'Fence']
all_data.drop(high_missing, axis=1, inplace=True)
print(f"A类-删除: {high_missing}")

# B类: "缺失即没有"
b_cat = ['GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
         'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1',
         'BsmtFinType2', 'FireplaceQu', 'MasVnrType']
for col in b_cat:
    all_data[col] = all_data[col].fillna('None')

b_num = ['GarageYrBlt', 'MasVnrArea']
for col in b_num:
    all_data[col] = all_data[col].fillna(0)

# C类: 少量缺失值
bsmt_garage_num = ['BsmtFullBath', 'BsmtHalfBath', 'BsmtFinSF1', 'BsmtFinSF2',
                    'BsmtUnfSF', 'TotalBsmtSF', 'GarageCars', 'GarageArea']
for col in bsmt_garage_num:
    all_data[col] = all_data[col].fillna(0)

cat_fill = ['MSZoning', 'Utilities', 'Functional', 'Electrical',
            'KitchenQual', 'Exterior1st', 'Exterior2nd', 'SaleType']
for col in cat_fill:
    all_data[col] = all_data[col].fillna(all_data[col].mode()[0])

all_data['LotFrontage'] = all_data.groupby('Neighborhood')['LotFrontage'].transform(
    lambda x: x.fillna(x.median()))
all_data['LotFrontage'] = all_data['LotFrontage'].fillna(all_data['LotFrontage'].median())

print(f"清洗后: {all_data.shape}, 剩余缺失: {all_data.isnull().sum().sum()}")

# ============================================================
# 4. 特征工程
# ============================================================
print("\n" + "=" * 60)
print("4. 特征工程")
print("=" * 60)

# 面积类
all_data['TotalSF'] = all_data['TotalBsmtSF'] + all_data['1stFlrSF'] + all_data['2ndFlrSF']
all_data['TotalBath'] = (all_data['FullBath'] + all_data['HalfBath'] * 0.5 +
                          all_data['BsmtFullBath'] + all_data['BsmtHalfBath'] * 0.5)
all_data['TotalPorchSF'] = (all_data['OpenPorchSF'] + all_data['EnclosedPorch'] +
                             all_data['3SsnPorch'] + all_data['ScreenPorch'])

# 年份类
all_data['HouseAge'] = all_data['YrSold'] - all_data['YearBuilt']
all_data['RemodAge'] = all_data['YrSold'] - all_data['YearRemodAdd']
all_data['IsRemod'] = (all_data['YearBuilt'] != all_data['YearRemodAdd']).astype(int)

# 交互类
all_data['QualAgeScore'] = all_data['OverallQual'] * (2025 - all_data['YearBuilt'])
all_data['BathPerBed'] = all_data['TotalBath'] / all_data['BedroomAbvGr'].replace(0, 1)
all_data['SFPerRoom'] = all_data['TotalSF'] / all_data['TotRmsAbvGrd'].replace(0, 1)
all_data['HasGarage'] = (all_data['GarageArea'] > 0).astype(int)

# 第二轮新增特征
all_data['TotalHomeSF'] = all_data['TotalSF'] + all_data['TotalPorchSF'] + all_data['WoodDeckSF']
all_data['LotUtilization'] = all_data['TotalHomeSF'] / all_data['LotArea']
all_data['HasBsmt'] = (all_data['TotalBsmtSF'] > 0).astype(int)
all_data['HasFireplace'] = (all_data['Fireplaces'] > 0).astype(int)
all_data['Has2ndFloor'] = (all_data['2ndFlrSF'] > 0).astype(int)
all_data['Qual_TotalSF'] = all_data['OverallQual'] * all_data['TotalSF']
all_data['BathRatio'] = (all_data['FullBath'] + all_data['BsmtFullBath']) / \
                         all_data['BedroomAbvGr'].replace(0, 1)

print(f"新增 17 个手工特征 (面积/年份/交互/二元)")

# ============================================================
# 5. 类别编码
# ============================================================
print("\n" + "=" * 60)
print("5. 类别编码")
print("=" * 60)

qual_map = {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1, 'None': 0}
fin_map = {'GLQ': 6, 'ALQ': 5, 'BLQ': 4, 'Rec': 3, 'LwQ': 2, 'Unf': 1, 'None': 0}

ordinal_cols = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond',
                'HeatingQC', 'KitchenQual', 'GarageQual', 'GarageCond', 'FireplaceQu']
for col in ordinal_cols:
    if col in all_data.columns:
        all_data[col] = all_data[col].map(qual_map)

for col in ['BsmtFinType1', 'BsmtFinType2']:
    if col in all_data.columns:
        all_data[col] = all_data[col].map(fin_map)

all_data = pd.get_dummies(all_data)
print(f"One-Hot 编码后特征数: {all_data.shape[1]}")

# ============================================================
# 6. 划分数据集
# ============================================================
print("\n" + "=" * 60)
print("6. 划分数据集")
print("=" * 60)

train_encoded = all_data.iloc[:len(train_labels)].fillna(0)
test_encoded = all_data.iloc[len(train_labels):].fillna(0)

y_log = np.log1p(train_labels)

X_train, X_val, y_train, y_val = train_test_split(
    train_encoded, y_log, test_size=0.2, random_state=42
)
print(f"训练集: {X_train.shape}, 验证集: {X_val.shape}")

# ============================================================
# 7. Optuna 超参数搜索
# ============================================================
print("\n" + "=" * 60)
print("7. Optuna 超参数搜索 (XGBoost)")
print("=" * 60)

import optuna
import xgboost as xgb

def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 500, 2000),
        'max_depth': trial.suggest_int('max_depth', 2, 7),
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 8),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-5, 1.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-5, 1.0, log=True),
        'early_stopping_rounds': 50,
        'random_state': 42,
        'n_jobs': -1,
    }
    model = xgb.XGBRegressor(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    y_pred_log = model.predict(X_val)
    y_pred = np.expm1(y_pred_log)
    y_true = np.expm1(y_val)
    return np.sqrt(mean_squared_error(y_true, y_pred))

study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=100, show_progress_bar=True)

print(f"\n最优参数: {study.best_params}")
print(f"最优 RMSE: ${study.best_value:,.0f}")

# ============================================================
# 8. KFold 交叉验证预测
# ============================================================
print("\n" + "=" * 60)
print("8. 5-Fold 交叉验证预测")
print("=" * 60)

kf = KFold(n_splits=5, shuffle=True, random_state=42)
test_preds = np.zeros(len(test_encoded))

for fold, (train_idx, val_idx) in enumerate(kf.split(train_encoded)):
    X_tr, X_val_fold = train_encoded.iloc[train_idx], train_encoded.iloc[val_idx]
    y_tr, y_val_fold = y_log.iloc[train_idx], y_log.iloc[val_idx]

    model = xgb.XGBRegressor(**study.best_params, early_stopping_rounds=50,
                              random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr, eval_set=[(X_val_fold, y_val_fold)], verbose=False)

    test_preds += model.predict(test_encoded) / 5
    print(f"  Fold {fold+1}/5 完成")

y_test_pred = np.expm1(test_preds)

# ============================================================
# 9. 保存提交文件
# ============================================================
print("\n" + "=" * 60)
print("9. 生成提交文件")
print("=" * 60)

submission = pd.DataFrame({
    'Id': test['Id'],
    'SalePrice': y_test_pred
})
submission.to_csv('submission.csv', index=False)

print(f"预测房价范围: ${y_test_pred.min():,.0f} ~ ${y_test_pred.max():,.0f}")
print(f"预测样本数: {len(submission)}")
print("\n运行完成！请将 submission.csv 提交到 Kaggle。")
