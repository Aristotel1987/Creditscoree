import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Загрузка объединенных данных
print("Загрузка данных...")
df = pd.read_parquet('merged_performance_sample.parquet')
print(f"Загружено записей: {len(df):,}")

# Преобразуем DELINQUENCY_STATUS в число, если ещё не сделано
if df['DELINQUENCY_STATUS'].dtype == 'object':
    df['DELINQUENCY_STATUS'] = pd.to_numeric(df['DELINQUENCY_STATUS'], errors='coerce')

# Определяем дефолт (просрочка >= 3 месяца)
df['IS_DEFAULT'] = (df['DELINQUENCY_STATUS'] >= 3).astype(int)

# Убедимся, что REPORT_DATE в datetime
if df['REPORT_DATE'].dtype != 'datetime64[ns]':
    df['REPORT_DATE'] = pd.to_datetime(df['REPORT_DATE'], errors='coerce')

# Удаляем строки без даты
df = df.dropna(subset=['REPORT_DATE'])

# Группировка по месяцам
print("Расчет доли дефолтов по месяцам...")
monthly_defaults = df.groupby('REPORT_DATE').agg(
    total_loans=('LOAN_SEQUENCE_NUMBER', 'count'),      # общее число платежей/записей в месяце
    default_count=('IS_DEFAULT', 'sum')                 # число дефолтных записей
).reset_index()

# Доля дефолтов (в процентах)
monthly_defaults['default_rate_pct'] = (monthly_defaults['default_count'] / monthly_defaults['total_loans']) * 100

# Сортируем по дате
monthly_defaults = monthly_defaults.sort_values('REPORT_DATE')

print("\nПервые 10 месяцев:")
print(monthly_defaults.head(10).to_string(index=False))

# Сохраняем ряд (только дата и доля дефолтов)
default_rate_series = monthly_defaults[['REPORT_DATE', 'default_rate_pct']].copy()
default_rate_series.to_csv('monthly_default_rate.csv', index=False)
print("\nСохранено в monthly_default_rate.csv")

# Построим график
plt.figure(figsize=(14, 6))
plt.plot(default_rate_series['REPORT_DATE'], default_rate_series['default_rate_pct'], 
         color='crimson', linewidth=2, marker='o', markersize=3)
plt.title('Доля дефолтов (просрочка ≥ 3 месяца) по месяцам', fontsize=14, fontweight='bold')
plt.xlabel('Дата отчета', fontsize=12)
plt.ylabel('Доля дефолтов (%)', fontsize=12)
plt.grid(alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('monthly_default_rate.png', dpi=300)
plt.show()

print("График сохранён в monthly_default_rate.png")