# logreg_hazard.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import PartialDependenceDisplay
import warnings
import joblib

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

print("="*80)
print("ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ ДЛЯ ОЦЕНКИ HAZARD RATIOS")
print("="*80)

# ----------------------------------------------------------------------
# 1. Загрузка и подготовка данных (как в LightGBM, но без лагов)
# ----------------------------------------------------------------------
print("\n1. Загрузка performance-данных...")
perf = pd.read_parquet('merged_performance_sample.parquet')
print(f"  Загружено записей: {len(perf):,}")

# Создание даты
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
    perf['UNRATE'] = 0.0

# Origination данные (LTV, дата выдачи)
orig = pd.read_parquet('origination_data_cleaned.parquet')
orig = orig[['LOAN_SEQUENCE_NUMBER', 'ORIGINAL_LTV', 'FIRST_PAYMENT_DATE']].copy()
orig = orig.rename(columns={'ORIGINAL_LTV': 'LTV_orig', 'FIRST_PAYMENT_DATE': 'FIRST_PMT'})
perf = perf.merge(orig, on='LOAN_SEQUENCE_NUMBER', how='left')
print(f"  После объединения: {len(perf):,}")

# ----------------------------------------------------------------------
# 2. Создание признаков (ПОВТОРЯЕМ ТЕ ЖЕ, ЧТО В LIGHTGBM)
# ----------------------------------------------------------------------
print("\n2. Создание признаков...")
perf['DELINQUENCY_STATUS'] = pd.to_numeric(perf['DELINQUENCY_STATUS'], errors='coerce')
perf['CURRENT_UPB'] = pd.to_numeric(perf['CURRENT_UPB'], errors='coerce')
perf['ORIGINAL_UPB'] = pd.to_numeric(perf['ORIGINAL_UPB'], errors='coerce')
perf['LTV_orig'] = pd.to_numeric(perf['LTV_orig'], errors='coerce').fillna(80)

# Флаг просрочки за 3 месяца
for lag in range(1,4):
    perf[f'del_lag{lag}'] = perf.groupby('LOAN_SEQUENCE_NUMBER')['DELINQUENCY_STATUS'].shift(lag)
perf['has_delinquency_3m'] = ((perf['del_lag1']>=1) | (perf['del_lag2']>=1) | (perf['del_lag3']>=1)).astype(int)

# Текущий LTV (упрощённый)
denom = perf['ORIGINAL_UPB'] / (perf['LTV_orig']/100)
denom = denom.replace([np.inf, -np.inf], np.nan).fillna(1)
perf['current_ltv'] = (perf['CURRENT_UPB'] / denom) * 100
perf['current_ltv'] = perf['current_ltv'].clip(0,300).fillna(50)

# Возраст кредита (месяцы)
if 'FIRST_PMT' in perf.columns:
    perf['FIRST_PMT'] = pd.to_datetime(perf['FIRST_PMT'], format='%Y%m', errors='coerce')
    perf['months_since'] = (perf['DATE'].dt.year - perf['FIRST_PMT'].dt.year)*12 + (perf['DATE'].dt.month - perf['FIRST_PMT'].dt.month)
    perf['months_since'] = perf['months_since'].clip(0,None).fillna(24)
else:
    perf['months_since'] = 24

# Целевая переменная (дефолт через 90 дней)
perf['target_90d'] = (perf.groupby('LOAN_SEQUENCE_NUMBER')['DELINQUENCY_STATUS'].shift(-3) >= 3).astype(int)
perf = perf.dropna(subset=['target_90d'])
print(f"  После фильтрации: {len(perf):,}, доля дефолтов: {perf['target_90d'].mean():.4f}")

# ----------------------------------------------------------------------
# 3. Отбор признаков и разделение train/test
# ----------------------------------------------------------------------
features = ['UNRATE', 'current_ltv', 'LTV_orig', 'has_delinquency_3m', 'months_since']

# Удаляем пропуски
perf_clean = perf.dropna(subset=features + ['target_90d', 'year'])

# Разделение на train (до 2025), test (2025)
train_df = perf_clean[perf_clean['year'] < 2025].copy()
test_df = perf_clean[perf_clean['year'] == 2025].copy()
if len(test_df) < 100:
    n_test = int(len(perf_clean) * 0.2)
    train_df = perf_clean.iloc[:-n_test].copy()
    test_df = perf_clean.iloc[-n_test:].copy()

# Для регрессии используем обучающую выборку (можно всю, но для однородности возьмём ~50k)
if len(train_df) > 50000:
    train_df = train_df.sample(n=50000, random_state=42)
print(f"  Train: {len(train_df)}, Test: {len(test_df)}")

X_train = train_df[features].copy()
y_train = train_df['target_90d']
X_test = test_df[features].copy()
y_test = test_df['target_90d']

# Масштабирование (важно для логистической регрессии)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Для statsmodels нужен intercept
X_train_sm = sm.add_constant(X_train_scaled)
feature_names = ['const'] + features

# ----------------------------------------------------------------------
# 4. Логистическая регрессия через statsmodels (для p-значений и CI)
# ----------------------------------------------------------------------
print("\n3. Оценка логистической регрессии (statsmodels)...")
logit_model = sm.Logit(y_train, X_train_sm)
result = logit_model.fit(disp=0)
print(result.summary())

# Коэффициенты, odds ratios и 90% доверительные интервалы
params = result.params
conf = result.conf_int(alpha=0.1)  # 90% CI
odds_ratios = np.exp(params)
ci_low = np.exp(conf[0])
ci_high = np.exp(conf[1])
p_values = result.pvalues

# Формируем таблицу
hazard_df = pd.DataFrame({
    'Признак': feature_names,
    'Коэффициент (log-odds)': params.values,
    'Odds Ratio (Hazard Ratio)': odds_ratios.values,
    'CI 90% нижняя': ci_low.values,
    'CI 90% верхняя': ci_high.values,
    'p-value': p_values.values
}).round(4)
hazard_df.to_csv('hazard_ratios_logreg.csv', index=False)
print("\n  Таблица hazard ratios сохранена в 'hazard_ratios_logreg.csv'")

# ----------------------------------------------------------------------
# 5. Обучение scikit-learn модели (для partial dependence plots)
# ----------------------------------------------------------------------
print("\n4. Обучение логистической регрессии (sklearn) для PDP...")
lr = LogisticRegression(C=1e10, solver='lbfgs', max_iter=1000, random_state=42) # без регуляризации
lr.fit(X_train_scaled, y_train)

# ----------------------------------------------------------------------
# 6. Построение partial dependence plots для каждого признака
# ----------------------------------------------------------------------
print("\n5. Построение Partial Dependence Plots...")
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.ravel()

for i, feat in enumerate(features):
    # Для числовых признаков – одномерный PDP
    PartialDependenceDisplay.from_estimator(
        lr, X_train_scaled, [i],
        target=lr.predict_proba,
        ax=axes[i],
        kind='average',
        line_kw={'color': 'steelblue', 'linewidth': 2},
        random_state=42
    )
    axes[i].set_title(f'Влияние признака: {feat}', fontsize=12)
    axes[i].set_xlabel(feat, fontsize=10)
    axes[i].set_ylabel('Предсказанная вероятность дефолта', fontsize=10)
    axes[i].grid(True, alpha=0.3)

# Убираем пустой подграфик (если ровно 5 признаков)
if len(features) < 6:
    axes[-1].set_visible(False)

plt.tight_layout()
plt.savefig('partial_dependence_plots.png', dpi=300, bbox_inches='tight')
plt.show()
print("  Графики сохранены в 'partial_dependence_plots.png'")

# ----------------------------------------------------------------------
# 7. Сохранение модели и скейлера
# ----------------------------------------------------------------------
joblib.dump(lr, 'logreg_model.pkl')
joblib.dump(scaler, 'logreg_scaler.pkl')
print("  Модель логистической регрессии сохранена в 'logreg_model.pkl'")
print("  Скейлер сохранён в 'logreg_scaler.pkl'")

print("\n" + "="*80)
print("ВСЕ ФАЙЛЫ УСПЕШНО СОЗДАНЫ")
print("="*80)