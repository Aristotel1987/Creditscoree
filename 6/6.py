# lgbm_uncertainty.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("ОЦЕНКА НЕОПРЕДЕЛЁННОСТИ ПРОГНОЗА LIGHTGBM (БУТСТРЭП)")
print("="*80)

# ----------------------------------------------------------------------
# 1. Загрузка и подготовка данных (как в этапе 5)
# ----------------------------------------------------------------------
print("\n1. Загрузка performance-данных...")
perf = pd.read_parquet('merged_performance_sample.parquet')
print(f"  Загружено записей: {len(perf):,}")

# Создаём DATE из MONTHLY_REPORTING_PERIOD
if 'MONTHLY_REPORTING_PERIOD' in perf.columns:
    perf['DATE'] = pd.to_datetime(perf['MONTHLY_REPORTING_PERIOD'], format='%Y%m', errors='coerce')
else:
    for col in perf.columns:
        if 'date' in col.lower():
            perf = perf.rename(columns={col: 'DATE'})
            perf['DATE'] = pd.to_datetime(perf['DATE'])
            break
perf = perf.dropna(subset=['DATE'])
perf['year'] = perf['DATE'].dt.year
print(f"  Диапазон дат: {perf['DATE'].min()} - {perf['DATE'].max()}")

# Макрофакторы (UNRATE)
try:
    macro = pd.read_csv('merged_macro_enhanced.csv')
    date_col = [c for c in macro.columns if 'date' in c.lower()][0]
    macro = macro.rename(columns={date_col: 'DATE'})
    macro['DATE'] = pd.to_datetime(macro['DATE'])
    perf = perf.merge(macro[['DATE', 'UNRATE']], on='DATE', how='left')
    print("  UNRATE добавлен")
except:
    perf['UNRATE'] = 0

# Origination данные (LTV, дата выдачи)
orig = pd.read_parquet('origination_data_cleaned.parquet')
orig = orig[['LOAN_SEQUENCE_NUMBER', 'ORIGINAL_LTV', 'FIRST_PAYMENT_DATE']].copy()
orig = orig.rename(columns={'ORIGINAL_LTV': 'LTV_orig', 'FIRST_PAYMENT_DATE': 'FIRST_PMT'})
perf = perf.merge(orig, on='LOAN_SEQUENCE_NUMBER', how='left')
print(f"  После объединения: {len(perf):,}")

# ----------------------------------------------------------------------
# 2. Создание признаков и целевой переменной
# ----------------------------------------------------------------------
print("\n2. Создание признаков...")
perf['DELINQUENCY_STATUS'] = pd.to_numeric(perf['DELINQUENCY_STATUS'], errors='coerce')
perf['CURRENT_UPB'] = pd.to_numeric(perf['CURRENT_UPB'], errors='coerce')
perf['ORIGINAL_UPB'] = pd.to_numeric(perf['ORIGINAL_UPB'], errors='coerce')
perf['LTV_orig'] = pd.to_numeric(perf['LTV_orig'], errors='coerce').fillna(80)

# Флаг просрочки 3 месяца
for lag in range(1,4):
    perf[f'del_lag{lag}'] = perf.groupby('LOAN_SEQUENCE_NUMBER')['DELINQUENCY_STATUS'].shift(lag)
perf['has_delinquency_3m'] = ((perf['del_lag1']>=1) | (perf['del_lag2']>=1) | (perf['del_lag3']>=1)).astype(int)

# Текущий LTV
denom = perf['ORIGINAL_UPB'] / (perf['LTV_orig']/100)
denom = denom.replace([np.inf, -np.inf], np.nan).fillna(1)
perf['current_ltv'] = (perf['CURRENT_UPB'] / denom) * 100
perf['current_ltv'] = perf['current_ltv'].clip(0,300).fillna(50)

# Возраст кредита
if 'FIRST_PMT' in perf.columns:
    perf['FIRST_PMT'] = pd.to_datetime(perf['FIRST_PMT'], format='%Y%m', errors='coerce')
    perf['months_since'] = (perf['DATE'].dt.year - perf['FIRST_PMT'].dt.year)*12 + (perf['DATE'].dt.month - perf['FIRST_PMT'].dt.month)
    perf['months_since'] = perf['months_since'].clip(0,None).fillna(24)
else:
    perf['months_since'] = 24

# Целевая переменная (дефолт через 90 дней)
perf['target_90d'] = (perf.groupby('LOAN_SEQUENCE_NUMBER')['DELINQUENCY_STATUS'].shift(-3) >= 3).astype(int)
perf = perf.dropna(subset=['target_90d'])
print(f"  Всего записей после фильтрации: {len(perf):,}")
print(f"  Доля дефолтов: {perf['target_90d'].mean():.4f}")

# ----------------------------------------------------------------------
# 3. Разделение на train/test (по годам)
# ----------------------------------------------------------------------
features = ['UNRATE', 'current_ltv', 'LTV_orig', 'has_delinquency_3m', 'months_since']
train = perf[perf['year'] < 2025]
test = perf[perf['year'] == 2025]

if len(test) < 100:
    # fallback: последние 20%
    n_test = int(len(perf)*0.2)
    train = perf.iloc[:-n_test]
    test = perf.iloc[-n_test:]

# Для скорости уменьшим до 50k / 10k
if len(train) > 50000:
    train = train.sample(n=50000, random_state=42)
if len(test) > 10000:
    test = test.sample(n=10000, random_state=42)

X_train = train[features].copy()
y_train = train['target_90d']
X_test = test[features].copy()
y_test = test['target_90d']

# Масштабирование
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(f"  Train: {len(X_train)}, Test: {len(X_test)}")
print(f"  Доля дефолтов в train: {y_train.mean():.4f}, в test: {y_test.mean():.4f}")

# ----------------------------------------------------------------------
# 4. Базовая LightGBM модель (для точечного прогноза)
# ----------------------------------------------------------------------
print("\n4. Обучение базовой модели LightGBM...")
model = lgb.LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42, verbose=-1)
model.fit(X_train, y_train)
pred_point = model.predict_proba(X_test)[:,1]
auc = roc_auc_score(y_test, pred_point)
gini = 2*auc - 1
print(f"  AUC: {auc:.4f}, Gini: {gini:.4f}")

# ----------------------------------------------------------------------
# 5. Бутстрэп-интервалы неопределённости (20 моделей)
# ----------------------------------------------------------------------
print("\n5. Вычисление бутстрэп-интервалов (20 моделей)...")
n_bootstrap = 20
boot_preds = []

for i in range(n_bootstrap):
    # случайная выборка с возвращением
    idx = np.random.choice(len(X_train), size=len(X_train), replace=True)
    X_boot = X_train[idx]
    y_boot = y_train.iloc[idx] if isinstance(y_train, pd.Series) else y_train[idx]
    
    model_boot = lgb.LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=i, verbose=-1)
    model_boot.fit(X_boot, y_boot)
    pred_boot = model_boot.predict_proba(X_test)[:,1]
    boot_preds.append(pred_boot)
    print(f"    Модель {i+1}/{n_bootstrap} завершена")

boot_preds = np.array(boot_preds)
pred_mean = boot_preds.mean(axis=0)
pred_lower = np.percentile(boot_preds, 5, axis=0)
pred_upper = np.percentile(boot_preds, 95, axis=0)
uncertainty = pred_upper - pred_lower

print(f"  Средняя ширина 90% интервала: {uncertainty.mean():.4f}")
print(f"  Максимальная ширина: {uncertainty.max():.4f}, минимальная: {uncertainty.min():.4f}")

# ----------------------------------------------------------------------
# 6. Сравнение точечного прогноза и интервалов
# ----------------------------------------------------------------------
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.scatter(pred_point, uncertainty, alpha=0.5, c=uncertainty, cmap='viridis')
plt.xlabel('Точечная предсказанная вероятность')
plt.ylabel('Ширина 90% интервала')
plt.title('Неопределённость прогноза (бутстрэп)')
plt.colorbar()

plt.subplot(1,2,2)
plt.hist(uncertainty, bins=30, edgecolor='black', alpha=0.7)
plt.xlabel('Ширина 90% интервала')
plt.ylabel('Количество займов')
plt.title('Распределение неопределённости')
plt.tight_layout()
plt.savefig('lgbm_bootstrap_uncertainty.png', dpi=300)
plt.show()

# ----------------------------------------------------------------------
# 7. Примеры займов с высокой и низкой уверенностью
# ----------------------------------------------------------------------
test_copy = test.copy()
test_copy['pred'] = pred_point
test_copy['lower'] = pred_lower
test_copy['upper'] = pred_upper
test_copy['uncertainty'] = uncertainty

print("\nТоп-5 займов с самой высокой уверенностью (узкий интервал):")
print(test_copy.nsmallest(5, 'uncertainty')[['pred', 'lower', 'upper', 'uncertainty']].round(4))

print("\nТоп-5 займов с самой низкой уверенностью (широкий интервал):")
print(test_copy.nlargest(5, 'uncertainty')[['pred', 'lower', 'upper', 'uncertainty']].round(4))

# Сохраняем результаты
test_copy[['pred', 'lower', 'upper', 'uncertainty']].to_csv('lgbm_uncertainty_predictions.csv', index=False)
print("\nРезультаты сохранены: lgbm_uncertainty_predictions.csv, lgbm_bootstrap_uncertainty.png")