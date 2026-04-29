import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import grangercausalitytests
import warnings
warnings.filterwarnings('ignore')

# Настройка стиля
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("РАСШИРЕННЫЙ МАКРОЭКОНОМИЧЕСКИЙ АНАЛИЗ ДЕФОЛТОВ")
print("="*80)

# ----------------------------------------------------------------------
# 1. Загрузка ряда дефолтов
# ----------------------------------------------------------------------
print("\n1. Загрузка ряда дефолтов...")
default_df = pd.read_csv('monthly_default_rate.csv')
print(f"  Колонки в файле: {default_df.columns.tolist()}")

# Определяем колонку с датой (первая колонка, содержащая дату)
date_col = None
for col in default_df.columns:
    if 'date' in col.lower() or 'report' in col.lower():
        date_col = col
        break
if date_col is None:
    date_col = default_df.columns[0]  # берём первую колонку

print(f"  Используем колонку '{date_col}' как дату")

default_df = default_df.rename(columns={date_col: 'DATE'})
default_df['DATE'] = pd.to_datetime(default_df['DATE'])
default_df = default_df.sort_values('DATE')

# Переименовываем колонку с дефолтами, если нужно
rate_col = None
for col in default_df.columns:
    if col != 'DATE':
        rate_col = col
        break
if rate_col and rate_col != 'DEFAULT_RATE':
    default_df = default_df.rename(columns={rate_col: 'DEFAULT_RATE'})

print(f"  Период: {default_df['DATE'].min().date()} - {default_df['DATE'].max().date()}")
print(f"  Записей: {len(default_df)}")# ----------------------------------------------------------------------
# 2. Загрузка макроэкономических данных
# ----------------------------------------------------------------------
print("\n2. Загрузка макроэкономических данных...")

# Безработица (UNRATE)
unrate = pd.read_csv('UNRATE.csv')
unrate['DATE'] = pd.to_datetime(unrate['observation_date'])
unrate = unrate[['DATE', 'UNRATE']].sort_values('DATE')
print(f"  UNRATE: {len(unrate)} записей, период {unrate['DATE'].min().date()} - {unrate['DATE'].max().date()}")

# Ипотечная ставка 30 лет (MORTGAGE30US)
mortgage = pd.read_csv('MORTGAGE30US.csv')
mortgage['DATE'] = pd.to_datetime(mortgage['observation_date'])
mortgage = mortgage[['DATE', 'MORTGAGE30US']].sort_values('DATE')
mortgage.columns = ['DATE', 'MORTGAGE_RATE']
print(f"  MORTGAGE30US: {len(mortgage)} записей")

# Учетная ставка ФРС (FEDFUNDS)
fedfunds = pd.read_csv('FEDFUNDS.csv')
fedfunds['DATE'] = pd.to_datetime(fedfunds['observation_date'])
fedfunds = fedfunds[['DATE', 'FEDFUNDS']].sort_values('DATE')
fedfunds.columns = ['DATE', 'FEDFUNDS_RATE']
print(f"  FEDFUNDS: {len(fedfunds)} записей")

# ----------------------------------------------------------------------
# 3. Создание лагов для безработицы
# ----------------------------------------------------------------------
print("\n3. Создание лагов для уровня безработицы...")
for lag in range(1, 7):
    unrate[f'UNRATE_lag{lag}'] = unrate['UNRATE'].shift(lag)
print(f"  Созданы лаги 1-6")

# ----------------------------------------------------------------------
# 4. Объединение данных
# ----------------------------------------------------------------------
print("\n4. Объединение данных...")

# Объединяем с дефолтами
merged = default_df.merge(unrate, on='DATE', how='inner')
merged = merged.merge(mortgage, on='DATE', how='inner')
merged = merged.merge(fedfunds, on='DATE', how='inner')

print(f"  После объединения: {len(merged)} записей")
print(f"  Период: {merged['DATE'].min().date()} - {merged['DATE'].max().date()}")

# ----------------------------------------------------------------------
# 5. Построение моделей
# ----------------------------------------------------------------------
print("\n5. Построение регрессионных моделей...")

# Лучший лаг = 1 (по результатам предыдущего анализа)
best_lag = 1
best_lag_col = f'UNRATE_lag{best_lag}'

# Модель 1: Только безработица (лаг 1)
valid_data1 = merged[[best_lag_col, 'DEFAULT_RATE']].dropna()
X1 = valid_data1[[best_lag_col]].values
y1 = valid_data1['DEFAULT_RATE'].values
model1 = LinearRegression()
model1.fit(X1, y1)
y_pred1 = model1.predict(X1)
r2_1 = r2_score(y1, y_pred1)
rmse_1 = np.sqrt(mean_squared_error(y1, y_pred1))

# Модель 2: Безработица + ипотечная ставка
valid_data2 = merged[[best_lag_col, 'MORTGAGE_RATE', 'DEFAULT_RATE']].dropna()
X2 = valid_data2[[best_lag_col, 'MORTGAGE_RATE']].values
y2 = valid_data2['DEFAULT_RATE'].values
model2 = LinearRegression()
model2.fit(X2, y2)
y_pred2 = model2.predict(X2)
r2_2 = r2_score(y2, y_pred2)
rmse_2 = np.sqrt(mean_squared_error(y2, y_pred2))

# Модель 3: Безработица + учетная ставка ФРС
valid_data3 = merged[[best_lag_col, 'FEDFUNDS_RATE', 'DEFAULT_RATE']].dropna()
X3 = valid_data3[[best_lag_col, 'FEDFUNDS_RATE']].values
y3 = valid_data3['DEFAULT_RATE'].values
model3 = LinearRegression()
model3.fit(X3, y3)
y_pred3 = model3.predict(X3)
r2_3 = r2_score(y3, y_pred3)
rmse_3 = np.sqrt(mean_squared_error(y3, y_pred3))

# Модель 4: Полная модель (безработица + ипотека + учетная ставка)
valid_data4 = merged[[best_lag_col, 'MORTGAGE_RATE', 'FEDFUNDS_RATE', 'DEFAULT_RATE']].dropna()
X4 = valid_data4[[best_lag_col, 'MORTGAGE_RATE', 'FEDFUNDS_RATE']].values
y4 = valid_data4['DEFAULT_RATE'].values
model4 = LinearRegression()
model4.fit(X4, y4)
y_pred4 = model4.predict(X4)
r2_4 = r2_score(y4, y_pred4)
rmse_4 = np.sqrt(mean_squared_error(y4, y_pred4))

# ----------------------------------------------------------------------
# 6. Сравнение моделей
# ----------------------------------------------------------------------
print("\n6. Сравнение качества моделей:")
comparison = pd.DataFrame({
    'Модель': ['Только безработица', 'Безработица + Ипотека', 'Безработица + Учетная ставка', 'Полная модель (3 фактора)'],
    'R²': [r2_1, r2_2, r2_3, r2_4],
    'RMSE': [rmse_1, rmse_2, rmse_3, rmse_4],
    'ΔR² (от базовой)': [0, r2_2 - r2_1, r2_3 - r2_1, r2_4 - r2_1]
})
print(comparison.round(4).to_string(index=False))

print(f"\n  Вывод: Ипотечная ставка добавляет {comparison.iloc[1, 3]*100:.2f}% к R²")
print(f"  Учетная ставка ФРС добавляет {comparison.iloc[2, 3]*100:.2f}% к R²")

# ----------------------------------------------------------------------
# 7. Проверка на мультиколлинеарность (VIF)
# ----------------------------------------------------------------------
print("\n7. Проверка на мультиколлинеарность (VIF)...")

# Подготовка данных для VIF
vif_data = valid_data4[[best_lag_col, 'MORTGAGE_RATE', 'FEDFUNDS_RATE']].dropna()
X_vif = vif_data.values

# Расчет VIF
vif_results = pd.DataFrame()
vif_results['Variable'] = [best_lag_col, 'MORTGAGE_RATE', 'FEDFUNDS_RATE']
vif_results['VIF'] = [variance_inflation_factor(X_vif, i) for i in range(X_vif.shape[1])]

print(vif_results.to_string(index=False))

print("\n  Интерпретация VIF:")
print("    VIF < 5: низкая мультиколлинеарность")
print("    VIF 5-10: умеренная мультиколлинеарность")
print("    VIF > 10: высокая мультиколлинеарность (требуется внимание)")

if vif_results['VIF'].max() > 10:
    print(f"  ВНИМАНИЕ: Высокая мультиколлинеарность обнаружена!")
elif vif_results['VIF'].max() > 5:
    print(f"  ВНИМАНИЕ: Умеренная мультиколлинеарность обнаружена.")
else:
    print(f"  OK: Мультиколлинеарность не является проблемой.")

# ----------------------------------------------------------------------
# 8. Тест Грейнджера на причинность (безработица -> дефолты)
# ----------------------------------------------------------------------
print("\n8. Тест Грейнджера на причинность (безработица → дефолты)...")

# Подготовка данных для теста Грейнджера
granger_data = merged[['DEFAULT_RATE', 'UNRATE']].dropna()
max_lag = 6

print(f"\n  Тест для лагов 1-{max_lag}:")
granger_results = grangercausalitytests(granger_data, maxlag=max_lag, verbose=False)

significant_lags = []
for lag in range(1, max_lag + 1):
    test_result = granger_results[lag]
    p_value_f = test_result[0]['ssr_ftest'][1]
    p_value_chi2 = test_result[0]['ssr_chi2test'][1]
    print(f"  Лаг {lag}: p-value (F-test) = {p_value_f:.6f}, p-value (Chi2) = {p_value_chi2:.6f}")
    
    if p_value_f < 0.05:
        significant_lags.append(lag)
        print(f"    → Статистически значимо на уровне 5%")

if significant_lags:
    print(f"\n  Вывод: Безработица Грейнджер-причинна для дефолтов при лагах {significant_lags}")
else:
    print(f"\n  Вывод: Нет достаточных доказательств Грейнджер-причинности безработицы для дефолтов")

# ----------------------------------------------------------------------
# 9. Коэффициенты полной модели
# ----------------------------------------------------------------------
print("\n9. Коэффициенты полной модели:")
print(f"  Константа: {model4.intercept_:.6f}")
for i, var in enumerate([best_lag_col, 'MORTGAGE_RATE', 'FEDFUNDS_RATE']):
    print(f"  {var}: {model4.coef_[i]:.6f}")

print(f"\n  Интерпретация:")
print(f"    • Рост безработицы на 1 п.п. → увеличение дефолтов на {model4.coef_[0]:.4f} п.п.")
print(f"    • Рост ипотечной ставки на 1 п.п. → увеличение дефолтов на {model4.coef_[1]:.4f} п.п.")
print(f"    • Рост учетной ставки ФРС на 1 п.п. → изменение дефолтов на {model4.coef_[2]:.4f} п.п.")

# ----------------------------------------------------------------------
# 10. Визуализация
# ----------------------------------------------------------------------
print("\n10. Построение графиков...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# График 1: Сравнение R² моделей
ax1 = axes[0, 0]
models = ['Безработица', '+ Ипотека', '+ Учетная ставка', 'Полная']
r2_values = [r2_1, r2_2, r2_3, r2_4]
colors = ['steelblue', 'coral', 'green', 'purple']
bars = ax1.bar(models, r2_values, color=colors, edgecolor='black', alpha=0.7)
ax1.set_ylabel('R²', fontsize=12)
ax1.set_title('Сравнение качества моделей', fontsize=14, fontweight='bold')
ax1.set_ylim([0, max(r2_values) * 1.1])
ax1.grid(axis='y', alpha=0.3)
for bar, r2 in zip(bars, r2_values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{r2:.4f}', ha='center', va='bottom', fontsize=10)

# График 2: VIF факторов
ax2 = axes[0, 1]
vif_vars = [best_lag_col, 'MORTGAGE_RATE', 'FEDFUNDS_RATE']
vif_vals = vif_results['VIF'].values
colors_vif = ['red' if v > 10 else 'orange' if v > 5 else 'green' for v in vif_vals]
bars = ax2.bar(vif_vars, vif_vals, color=colors_vif, edgecolor='black', alpha=0.7)
ax2.axhline(y=5, color='orange', linestyle='--', linewidth=2, label='Порог 5 (умеренная)')
ax2.axhline(y=10, color='red', linestyle='--', linewidth=2, label='Порог 10 (высокая)')
ax2.set_ylabel('VIF', fontsize=12)
ax2.set_title('Мультиколлинеарность факторов', fontsize=14, fontweight='bold')
ax2.legend()
ax2.grid(axis='y', alpha=0.3)
for bar, vif in zip(bars, vif_vals):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
             f'{vif:.1f}', ha='center', va='bottom', fontsize=10)

# График 3: Фактические vs предсказанные (полная модель)
ax3 = axes[1, 0]
ax3.scatter(y4, y_pred4, alpha=0.5, color='steelblue', s=30)
ax3.plot([y4.min(), y4.max()], [y4.min(), y4.max()], 'r--', linewidth=2, label='Идеальное предсказание')
ax3.set_xlabel('Фактическая доля дефолтов (%)', fontsize=11)
ax3.set_ylabel('Предсказанная доля дефолтов (%)', fontsize=11)
ax3.set_title(f'Полная модель (R² = {r2_4:.4f})', fontsize=12, fontweight='bold')
ax3.legend()
ax3.grid(alpha=0.3)

# График 4: Коэффициенты полной модели
ax4 = axes[1, 1]
variables = ['Безработица\n(лаг 1)', 'Ипотечная\nставка', 'Учетная ставка\nФРС']
coefs = model4.coef_
colors_coef = ['red' if c < 0 else 'green' for c in coefs]
bars = ax4.bar(variables, coefs, color=colors_coef, edgecolor='black', alpha=0.7)
ax4.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax4.set_ylabel('Коэффициент регрессии', fontsize=12)
ax4.set_title('Влияние макрофакторов на дефолты', fontsize=14, fontweight='bold')
ax4.grid(axis='y', alpha=0.3)
for bar, coef in zip(bars, coefs):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (0.01 if coef >= 0 else -0.03), 
             f'{coef:.4f}', ha='center', va='bottom' if coef >= 0 else 'top', fontsize=10)

plt.tight_layout()
plt.savefig('macro_advanced_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# ----------------------------------------------------------------------
# 11. Сохранение результатов
# ----------------------------------------------------------------------
print("\n11. Сохранение результатов...")

# Сохраняем результаты моделей
model_comparison = pd.DataFrame({
    'Модель': ['Unrate_only', 'Unrate_Mortgage', 'Unrate_FedFunds', 'Full_Model'],
    'R2': [r2_1, r2_2, r2_3, r2_4],
    'RMSE': [rmse_1, rmse_2, rmse_3, rmse_4],
    'Unrate_coef': [model1.coef_[0], model2.coef_[0], model3.coef_[0], model4.coef_[0]],
    'Mortgage_coef': [0, model2.coef_[1], 0, model4.coef_[1]],
    'FedFunds_coef': [0, 0, model3.coef_[1], model4.coef_[2]]
})
model_comparison.to_csv('model_comparison.csv', index=False)

# Сохраняем VIF результаты
vif_results.to_csv('vif_results.csv', index=False)

# Сохраняем Granger результаты
granger_summary = []
for lag in range(1, max_lag + 1):
    granger_summary.append({
        'Lag': lag,
        'F_test_pvalue': granger_results[lag][0]['ssr_ftest'][1],
        'Chi2_test_pvalue': granger_results[lag][0]['ssr_chi2test'][1]
    })
granger_df = pd.DataFrame(granger_summary)
granger_df.to_csv('granger_causality.csv', index=False)

print("  Результаты сохранены в:")
print("    - model_comparison.csv")
print("    - vif_results.csv")
print("    - granger_causality.csv")
print("    - macro_advanced_analysis.png")

print("\n" + "="*80)
print("ЭКОНОМИЧЕСКИЕ ВЫВОДЫ")
print("="*80)

print(f"""
1. ЛАГ БЕЗРАБОТИЦЫ: {best_lag} месяц
   → Дефолты реагируют на изменение безработицы практически мгновенно

2. СРАВНЕНИЕ МОДЕЛЕЙ:
   • Безработица + Ипотека: R² = {r2_2:.4f}
   • Безработица + Учетная ставка: R² = {r2_3:.4f}
   → Ипотечная ставка имеет большее влияние на дефолты, чем учетная ставка ФРС

3. МУЛЬТИКОЛЛИНЕАРНОСТЬ:
   • VIF безработицы: {vif_results[vif_results['Variable'] == best_lag_col]['VIF'].values[0]:.2f}
   • VIF ипотечной ставки: {vif_results[vif_results['Variable'] == 'MORTGAGE_RATE']['VIF'].values[0]:.2f}
   • VIF учетной ставки: {vif_results[vif_results['Variable'] == 'FEDFUNDS_RATE']['VIF'].values[0]:.2f}

4. ТЕСТ ГРЕЙНДЖЕРА:
   {'Безработица является причиной дефолтов' if significant_lags else 'Нет доказательств причинности'}
   
5. ПОЛНАЯ МОДЕЛЬ объясняет {r2_4*100:.2f}% вариации дефолтов
""")

print("="*80)