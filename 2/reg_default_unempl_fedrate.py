import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("МАКРОЭКОНОМИЧЕСКИЙ АНАЛИЗ ДЕФОЛТОВ")
print("="*80)

# 1. Загрузка ряда дефолтов
print("\n1. Загрузка ряда дефолтов...")
default_df = pd.read_csv('monthly_default_rate.csv')
default_df['DATE'] = pd.to_datetime(default_df['REPORT_DATE'])
default_df = default_df.sort_values('DATE')
default_df = default_df[['DATE', 'default_rate_pct']].rename(columns={'default_rate_pct': 'DEFAULT_RATE'})
print(f"  Период: {default_df['DATE'].min().date()} - {default_df['DATE'].max().date()}")
print(f"  Записей: {len(default_df)}")

# 2. Загрузка макроэкономических данных
print("\n2. Загрузка макроэкономических данных...")

# Безработица (UNRATE)
unrate = pd.read_csv('UNRATE.csv')
unrate['DATE'] = pd.to_datetime(unrate['observation_date'])
unrate = unrate[['DATE', 'UNRATE']].sort_values('DATE')
print(f"  UNRATE: {len(unrate)} записей, период {unrate['DATE'].min().date()} - {unrate['DATE'].max().date()}")

# Ипотечная ставка 30 лет (MORTGAGE30US)
mortgage = pd.read_csv('MORTGAGE30US.csv')
mortgage['DATE'] = pd.to_datetime(mortgage['observation_date'])
mortgage = mortgage[['DATE', 'MORTGAGE30US']].rename(columns={'MORTGAGE30US': 'MORTGAGE_RATE'}).sort_values('DATE')
print(f"  MORTGAGE30US: {len(mortgage)} записей, период {mortgage['DATE'].min().date()} - {mortgage['DATE'].max().date()}")

# Учетная ставка ФРС (FEDFUNDS)
fedfunds = pd.read_csv('FEDFUNDS.csv')
fedfunds['DATE'] = pd.to_datetime(fedfunds['observation_date'])
fedfunds = fedfunds[['DATE', 'FEDFUNDS']].rename(columns={'FEDFUNDS': 'FEDFUNDS_RATE'}).sort_values('DATE')
print(f"  FEDFUNDS: {len(fedfunds)} записей, период {fedfunds['DATE'].min().date()} - {fedfunds['DATE'].max().date()}")

# 3. Создание лагов для безработицы
print("\n3. Создание лагов для уровня безработицы...")
unrate_lagged = unrate.copy()
for lag in range(1, 7):
    unrate_lagged[f'UNRATE_lag{lag}'] = unrate_lagged['UNRATE'].shift(lag)

# 4. Объединение данных
print("\n4. Объединение данных...")
merged = default_df.merge(unrate_lagged, on='DATE', how='inner')
merged = merged.merge(mortgage, on='DATE', how='inner')
merged = merged.merge(fedfunds, on='DATE', how='inner')
print(f"  После объединения: {len(merged)} записей")
print(f"  Период: {merged['DATE'].min().date()} - {merged['DATE'].max().date()}")

# 5. Поиск оптимального лага для безработицы
print("\n5. Поиск оптимального лага для безработицы...")
best_lag = None
best_r2 = -np.inf
lag_results = []

for lag in range(1, 7):
    lag_col = f'UNRATE_lag{lag}'
    valid_data = merged[[lag_col, 'DEFAULT_RATE']].dropna()
    if len(valid_data) > 10:
        X = valid_data[[lag_col]].values
        y = valid_data['DEFAULT_RATE'].values
        model = LinearRegression()
        model.fit(X, y)
        y_pred = model.predict(X)
        r2 = r2_score(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        lag_results.append({'lag': lag, 'r2': r2, 'rmse': rmse, 'coef': model.coef_[0], 'intercept': model.intercept_})
        print(f"  Лаг {lag}: R² = {r2:.4f}, RMSE = {rmse:.4f}, Коэффициент = {model.coef_[0]:.4f}")
        if r2 > best_r2:
            best_r2 = r2
            best_lag = lag

print(f"\n  Лучший лаг: {best_lag} (R² = {best_r2:.4f})")

# 6. Регрессия с лучшим лагом
print(f"\n6. Регрессия дефолтов от безработицы (лаг {best_lag})...")
best_lag_col = f'UNRATE_lag{best_lag}'
valid_data = merged[[best_lag_col, 'DEFAULT_RATE']].dropna()
X_unrate = valid_data[[best_lag_col]].values
y = valid_data['DEFAULT_RATE'].values
model_unrate = LinearRegression()
model_unrate.fit(X_unrate, y)
y_pred_unrate = model_unrate.predict(X_unrate)
r2_unrate = r2_score(y, y_pred_unrate)
rmse_unrate = np.sqrt(mean_squared_error(y, y_pred_unrate))
print(f"  R² = {r2_unrate:.4f}, RMSE = {rmse_unrate:.4f}")
print(f"  Коэффициент: {model_unrate.coef_[0]:.4f}, Константа: {model_unrate.intercept_:.4f}")
print(f"  Интерпретация: рост безработицы на 1 п.п. → увеличение доли дефолтов на {model_unrate.coef_[0]:.4f} п.п.")

# 7. Множественная регрессия (безработица + ипотечная ставка)
print("\n7. Множественная регрессия: дефолты ~ безработица + ипотечная ставка...")
valid_data_multi = merged[[best_lag_col, 'MORTGAGE_RATE', 'DEFAULT_RATE']].dropna()
X_multi = valid_data_multi[[best_lag_col, 'MORTGAGE_RATE']].values
y_multi = valid_data_multi['DEFAULT_RATE'].values
model_multi = LinearRegression()
model_multi.fit(X_multi, y_multi)
y_pred_multi = model_multi.predict(X_multi)
r2_multi = r2_score(y_multi, y_pred_multi)
rmse_multi = np.sqrt(mean_squared_error(y_multi, y_pred_multi))
print(f"  R² = {r2_multi:.4f}, RMSE = {rmse_multi:.4f}")
print(f"  Коэффициенты: безработица = {model_multi.coef_[0]:.4f}, ипотека = {model_multi.coef_[1]:.4f}")

# 8. Полная модель (безработица + ипотека + учетная ставка)
print("\n8. Полная регрессия: дефолты ~ безработица + ипотека + учетная ставка ФРС...")
valid_data_full = merged[[best_lag_col, 'MORTGAGE_RATE', 'FEDFUNDS_RATE', 'DEFAULT_RATE']].dropna()
X_full = valid_data_full[[best_lag_col, 'MORTGAGE_RATE', 'FEDFUNDS_RATE']].values
y_full = valid_data_full['DEFAULT_RATE'].values
model_full = LinearRegression()
model_full.fit(X_full, y_full)
y_pred_full = model_full.predict(X_full)
r2_full = r2_score(y_full, y_pred_full)
rmse_full = np.sqrt(mean_squared_error(y_full, y_pred_full))
print(f"  R² = {r2_full:.4f}, RMSE = {rmse_full:.4f}")
print(f"  Коэффициенты: безработица = {model_full.coef_[0]:.4f}, ипотека = {model_full.coef_[1]:.4f}, ставка ФРС = {model_full.coef_[2]:.4f}")

# 9. Сравнение моделей
print("\n9. Сравнение качества моделей:")
comparison = pd.DataFrame({
    'Модель': ['Только безработица', 'Безработица + Ипотека', 'Полная (3 фактора)'],
    'R²': [r2_unrate, r2_multi, r2_full],
    'RMSE': [rmse_unrate, rmse_multi, rmse_full]
})
print(comparison.round(4).to_string(index=False))

# 10. Визуализация
print("\n10. Построение графиков...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# График 1: Фактические vs предсказанные (полная модель)
ax1 = axes[0, 0]
ax1.scatter(y_full, y_pred_full, alpha=0.5, color='steelblue')
ax1.plot([y_full.min(), y_full.max()], [y_full.min(), y_full.max()], 'r--', linewidth=2, label='Идеальное предсказание')
ax1.set_xlabel('Фактическая доля дефолтов (%)')
ax1.set_ylabel('Предсказанная доля дефолтов (%)')
ax1.set_title(f'Полная модель (R² = {r2_full:.4f})')
ax1.legend()
ax1.grid(alpha=0.3)

# График 2: Динамика дефолтов и безработицы
ax2 = axes[0, 1]
ax2_twin = ax2.twinx()
ax2.plot(merged['DATE'], merged['DEFAULT_RATE'], 'b-', linewidth=2, color='darkred', label='Доля дефолтов')
ax2_twin.plot(merged['DATE'], merged[best_lag_col], 'g-', linewidth=2, color='darkgreen', label=f'Безработица (лаг {best_lag})')
ax2.set_xlabel('Дата')
ax2.set_ylabel('Доля дефолтов (%)', color='darkred')
ax2_twin.set_ylabel('Уровень безработицы (%)', color='darkgreen')
ax2.set_title('Динамика дефолтов и безработицы')
ax2.tick_params(axis='y', labelcolor='darkred')
ax2_twin.tick_params(axis='y', labelcolor='darkgreen')
ax2.grid(alpha=0.3)

# График 3: Сравнение R² по лагам
ax3 = axes[1, 0]
lags = [r['lag'] for r in lag_results]
r2s = [r['r2'] for r in lag_results]
ax3.bar(lags, r2s, color='steelblue', edgecolor='black', alpha=0.7)
ax3.set_xlabel('Лаг безработицы (месяцы)')
ax3.set_ylabel('R²')
ax3.set_title('Качество прогноза в зависимости от лага безработицы')
ax3.set_xticks(lags)
ax3.grid(axis='y', alpha=0.3)
for i, (lag, r2) in enumerate(zip(lags, r2s)):
    ax3.text(lag, r2 + 0.01, f'{r2:.3f}', ha='center', fontsize=9)

# График 4: Коэффициенты полной модели
ax4 = axes[1, 1]
variables = ['Безработица', 'Ипотека', 'Учетная ставка']
coefs = [model_full.coef_[0], model_full.coef_[1], model_full.coef_[2]]
colors = ['coral', 'steelblue', 'green']
ax4.bar(variables, coefs, color=colors, edgecolor='black', alpha=0.7)
ax4.set_xlabel('Факторы')
ax4.set_ylabel('Коэффициент регрессии')
ax4.set_title('Влияние макрофакторов на долю дефолтов')
ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax4.grid(axis='y', alpha=0.3)
for i, (var, coef) in enumerate(zip(variables, coefs)):
    ax4.text(i, coef + (0.01 if coef >= 0 else -0.03), f'{coef:.4f}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig('macro_regression_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 11. Сохранение результатов
print("\n11. Сохранение результатов...")
results_summary = pd.DataFrame({
    'Модель': ['Unrate_only', 'Unrate_Mortgage', 'Full_Model'],
    'R2': [r2_unrate, r2_multi, r2_full],
    'RMSE': [rmse_unrate, rmse_multi, rmse_full],
    'Unrate_coef': [model_unrate.coef_[0], model_multi.coef_[0], model_full.coef_[0]],
    'Mortgage_coef': [0, model_multi.coef_[1], model_full.coef_[1]],
    'Fedfunds_coef': [0, 0, model_full.coef_[2]]
})
results_summary.to_csv('macro_regression_results.csv', index=False)
merged.to_csv('merged_macro_data.csv', index=False)
print("  Сохранено: macro_regression_results.csv, merged_macro_data.csv, macro_regression_analysis.png")

print("\n" + "="*80)
print("ГОТОВО!")
print("="*80)