import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests, adfuller
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("ПОЛНЫЙ АНАЛИЗ ДЕФОЛТОВ: ЛАГИ, ГРЕЙНДЖЕР, ARMA МОДЕЛИ")
print("="*80)

# 1. Загрузка данных
print("\n1. Загрузка объединенных данных...")
merged = pd.read_csv('merged_macro_final.csv')
merged['DATE'] = pd.to_datetime(merged['DATE'])
merged = merged.sort_values('DATE').reset_index(drop=True)
print(f"  Загружено записей: {len(merged)}")

# 2. Лаги безработицы
print("\n2. Поиск оптимального лага безработицы (1-12)...")
lag_results = []
for lag in range(1, 13):
    lag_col = f'UNRATE_lag{lag}'
    if lag_col not in merged.columns:
        merged[lag_col] = merged['UNRATE'].shift(lag)
    valid = merged[[lag_col, 'DEFAULT_RATE']].dropna()
    if len(valid) > 10:
        X = valid[[lag_col]].values
        y = valid['DEFAULT_RATE'].values
        model = LinearRegression()
        model.fit(X, y)
        r2 = r2_score(y, model.predict(X))
        lag_results.append({'lag': lag, 'r2': r2})
        print(f"  Лаг {lag:2d}: R² = {r2:.4f}")

best_lag = max(lag_results, key=lambda x: x['r2'])['lag']
print(f"\n  Лучший лаг: {best_lag} (R² = {max(lag_results, key=lambda x: x['r2'])['r2']:.4f})")

# 3. Тест Грейнджера
print(f"\n3. Тест Грейнджера (безработица → дефолты)...")
granger_data = merged[['DEFAULT_RATE', 'UNRATE']].dropna()
max_lag = min(12, len(granger_data)//3)
for lag in range(1, max_lag+1):
    try:
        pval = grangercausalitytests(granger_data, maxlag=lag, verbose=False)[lag][0]['ssr_ftest'][1]
        print(f"  Лаг {lag:2d}: p-value = {pval:.6f} {'*' if pval<0.05 else ''}")
    except:
        pass

# 4. Регрессия с лучшим лагом + ипотечная ставка
print(f"\n4. Регрессия (безработица лаг {best_lag} + ипотека)...")
best_col = f'UNRATE_lag{best_lag}'
valid = merged[[best_col, 'MORTGAGE_RATE', 'DEFAULT_RATE']].dropna()
X = valid[[best_col, 'MORTGAGE_RATE']].values
y = valid['DEFAULT_RATE'].values
reg = LinearRegression()
reg.fit(X, y)
y_pred = reg.predict(X)
r2_reg = r2_score(y, y_pred)
print(f"  R² = {r2_reg:.4f}")
print(f"  Коэффициенты: константа={reg.intercept_:.4f}, безработица={reg.coef_[0]:.4f}, ипотека={reg.coef_[1]:.4f}")

# 5. Стационарность
print("\n5. Стационарность ряда дефолтов...")
adf = adfuller(y, autolag='AIC')
d = 1 if adf[1] >= 0.05 else 0
print(f"  p-value = {adf[1]:.6f} → {'стационарен' if d==0 else 'нестационарен, d=1'}")

# 6. ARMA (только если достаточно данных)
print("\n6. Подбор ARMA...")
if len(y) >= 30:
    best_aic = np.inf
    best_order = None
    best_fitted = None
    for ar in range(0, 4):
        for ma in range(0, 4):
            if ar==0 and ma==0: continue
            try:
                model = ARIMA(y, order=(ar, d, ma))
                res = model.fit()
                if res.aic < best_aic:
                    best_aic = res.aic
                    best_order = (ar, ma)
                    best_fitted = res
                print(f"  AR={ar}, MA={ma}: AIC={res.aic:.2f}")
            except:
                pass
    if best_fitted is not None:
        print(f"\n  Лучшая ARMA: AR({best_order[0]}), MA({best_order[1]}), d={d}")
        print(f"  AIC = {best_aic:.2f}")
        # остатки
        resid = best_fitted.resid
        if resid is not None and len(resid) > 0:
            resid_series = pd.Series(resid).dropna()
            if len(resid_series) > 0:
                jb = stats.jarque_bera(resid_series)[1]
                print(f"  Jarque-Bera p-value = {jb:.6f}")
    else:
        print("  ARMA не найдена")
else:
    print("  Недостаточно данных для ARMA")

# 7. Графики
print("\n7. Построение графиков...")
fig, axes = plt.subplots(2,2,figsize=(14,10))
axes[0,0].bar([r['lag'] for r in lag_results], [r['r2'] for r in lag_results], color='steelblue')
axes[0,0].axvline(x=best_lag-1, color='red', linestyle='--', label=f'best lag={best_lag}')
axes[0,0].set_title('R² по лагам безработицы')
axes[0,0].legend()
axes[0,1].plot(y, label='факт', alpha=0.7)
axes[0,1].plot(y_pred, 'r--', label='прогноз', alpha=0.7)
axes[0,1].set_title(f'Регрессия (R²={r2_reg:.3f})')
axes[0,1].legend()
axes[1,0].bar(['безработица','ипотека'], reg.coef_, color=['coral','steelblue'])
axes[1,0].set_title('Коэффициенты')
axes[1,1].scatter(y, y_pred, alpha=0.5)
axes[1,1].plot([y.min(),y.max()], [y.min(),y.max()], 'r--')
axes[1,1].set_title('факт vs прогноз')
plt.tight_layout()
plt.savefig('full_analysis_fixed.png', dpi=300)
plt.show()

# 8. Сохранение
pd.DataFrame(lag_results).to_csv('lag_analysis.csv', index=False)
pd.DataFrame({'best_lag':[best_lag], 'r2_reg':[r2_reg], 'unrate_coef':[reg.coef_[0]], 'mortgage_coef':[reg.coef_[1]]}).to_csv('regression_summary.csv', index=False)
print("\nРезультаты сохранены: lag_analysis.csv, regression_summary.csv, full_analysis_fixed.png")
print("="*80)
print("ГОТОВО")
print("="*80)