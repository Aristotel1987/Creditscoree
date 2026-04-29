import pandas as pd
import numpy as np
import glob
import matplotlib.pyplot as plt
import seaborn as sns

# Настройка стиля графиков
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("АНАЛИЗ РАСПРЕДЕЛЕНИЯ КРЕДИТОВ ПО ГОДАМ")
print("="*80)

# Загрузка данных
print("\n1. Загрузка данных...")
files = sorted(glob.glob('sample_orig_20*.txt'))
print(f"Найдено {len(files)} файлов")

dfs = []
for i, f in enumerate(files, 1):
    print(f"  [{i}/{len(files)}] Чтение {f}...")
    df_temp = pd.read_csv(f, sep='|', header=None, dtype=str)
    dfs.append(df_temp)

df = pd.concat(dfs, ignore_index=True)
print(f"Всего строк в исходных данных: {len(df):,}")

# Названия колонок
column_names = [
    'CREDIT_SCORE', 'FIRST_PAYMENT_DATE', 'FIRST_TIME_HOMEBUYER_FLAG',
    'MATURITY_DATE', 'MSA', 'MI_PERCENTAGE', 'NUMBER_OF_UNITS',
    'OCCUPANCY_STATUS', 'ORIGINAL_CLTV', 'ORIGINAL_DTI', 'ORIGINAL_UPB',
    'ORIGINAL_LTV', 'ORIGINAL_INTEREST_RATE', 'CHANNEL',
    'PREPAYMENT_PENALTY_FLAG', 'AMORTIZATION_TYPE', 'PROPERTY_STATE',
    'PROPERTY_TYPE', 'POSTAL_CODE', 'LOAN_SEQUENCE_NUMBER', 'LOAN_PURPOSE',
    'ORIGINAL_TERM', 'NUMBER_OF_BORROWERS', 'SELLER_NAME', 'SERVICER_NAME',
    'SUPER_CONFORMING_FLAG', 'PRE_HARP_FLAG', 'PROGRAM', 'VINTAGE',
    'FLAG_1', 'FLAG_2', 'FLAG_3'
]
df.columns = column_names

print("\n2. Очистка данных (как в предыдущем анализе)...")
numeric_cols = [
    'CREDIT_SCORE', 'MI_PERCENTAGE', 'NUMBER_OF_UNITS',
    'ORIGINAL_CLTV', 'ORIGINAL_DTI', 'ORIGINAL_UPB',
    'ORIGINAL_LTV', 'ORIGINAL_INTEREST_RATE',
    'ORIGINAL_TERM', 'NUMBER_OF_BORROWERS'
]

# Технические коды
missing_codes = ['9', '99', '999', '9999', '0', '00', '000', '0000', '', ' ', 'None', 'NULL']

# Очистка числовых колонок
for col in numeric_cols:
    df[col] = df[col].replace(missing_codes, np.nan)
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Фильтрация выбросов
mask = pd.Series(True, index=df.index)
bounds = {
    'CREDIT_SCORE': (300, 850),
    'MI_PERCENTAGE': (0, 55),
    'NUMBER_OF_UNITS': (1, 4),
    'ORIGINAL_CLTV': (0, 200),
    'ORIGINAL_DTI': (0, 65),
    'ORIGINAL_UPB': (10000, 2_000_000),
    'ORIGINAL_LTV': (0, 200),
    'ORIGINAL_INTEREST_RATE': (0, 30),
    'ORIGINAL_TERM': (60, 480),
    'NUMBER_OF_BORROWERS': (1, 4)
}
for col, (low, high) in bounds.items():
    if col in df.columns:
        mask &= df[col].between(low, high, inclusive='both')

df_clean = df[mask].copy()
print(f"Очищенных записей: {len(df_clean):,} ({len(df_clean)/len(df)*100:.2f}%)")

print("\n3. Преобразование даты первого платежа...")

# Преобразуем FIRST_PAYMENT_DATE в формат даты
# Формат в данных: YYYYMM (например, 200403)
def parse_date(date_str):
    if pd.isna(date_str) or date_str in missing_codes:
        return np.nan
    try:
        # Преобразуем строку в datetime
        date_str = str(date_str).strip()
        if len(date_str) == 6 and date_str.isdigit():
            year = int(date_str[:4])
            month = int(date_str[4:6])
            if 1 <= month <= 12:
                return pd.to_datetime(f"{year}-{month:02d}-01")
    except:
        pass
    return np.nan

df_clean['FIRST_PAYMENT_DATE_CLEAN'] = df_clean['FIRST_PAYMENT_DATE'].apply(parse_date)

# Извлекаем год
df_clean['YEAR'] = df_clean['FIRST_PAYMENT_DATE_CLEAN'].dt.year

# Статистика по датам
valid_dates = df_clean['FIRST_PAYMENT_DATE_CLEAN'].notna().sum()
print(f"  Записей с валидной датой: {valid_dates:,} ({valid_dates/len(df_clean)*100:.2f}%)")

print("\n4. Распределение по годам:")
year_distribution = df_clean['YEAR'].value_counts().sort_index()
print("\nТаблица частот по годам:")
print(year_distribution.to_string())

print("\n5. Процентное распределение по годам:")
year_pct = (year_distribution / len(df_clean) * 100).round(2)
for year, count in year_distribution.items():
    print(f"  {year}: {count:>8,} записей ({year_pct[year]:>5.2f}%)")

print("\n6. Дополнительная статистика:")
print(f"  Минимальный год: {df_clean['YEAR'].min():.0f}")
print(f"  Максимальный год: {df_clean['YEAR'].max():.0f}")
print(f"  Количество уникальных годов: {df_clean['YEAR'].nunique()}")
print(f"  Медианный год: {df_clean['YEAR'].median():.0f}")

print("\n7. Анализ по годам с дополнительными метриками:")

# Группировка по годам для дополнительного анализа
yearly_stats = df_clean.groupby('YEAR').agg({
    'CREDIT_SCORE': ['count', 'mean', 'median'],
    'ORIGINAL_UPB': 'mean',
    'ORIGINAL_INTEREST_RATE': 'mean',
    'ORIGINAL_LTV': 'mean'
}).round(2)

yearly_stats.columns = ['Количество', 'Средний_CREDIT_SCORE', 'Медианный_CREDIT_SCORE', 
                        'Средняя_сумма_кредита', 'Средняя_ставка', 'Средний_LTV']
print("\nСтатистика по годам:")
print(yearly_stats.to_string())

# Сохранение результатов
print("\n8. Сохранение результатов...")
year_distribution_df = pd.DataFrame({
    'Год': year_distribution.index,
    'Количество': year_distribution.values,
    'Процент': year_pct.values
})
year_distribution_df.to_csv('year_distribution.csv', index=False)
yearly_stats.to_csv('yearly_statistics.csv')
print("Результаты сохранены в year_distribution.csv и yearly_statistics.csv")

# Визуализация
print("\n9. Построение графиков...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# График 1: Количество кредитов по годам
ax1 = axes[0, 0]
years = year_distribution.index
counts = year_distribution.values
ax1.bar(years, counts, color='steelblue', edgecolor='black', alpha=0.7)
ax1.set_xlabel('Год', fontsize=12)
ax1.set_ylabel('Количество кредитов', fontsize=12)
ax1.set_title('Распределение кредитов по годам выдачи', fontsize=14, fontweight='bold')
ax1.grid(axis='y', alpha=0.3)

# Добавляем значения на столбцы
for i, (year, count) in enumerate(zip(years, counts)):
    ax1.text(year, count + max(counts)*0.01, f'{count:,}', 
             ha='center', va='bottom', fontsize=9, rotation=45)

# График 2: Процентное распределение
ax2 = axes[0, 1]
ax2.pie(year_pct.values, labels=year_pct.index, autopct='%1.1f%%', startangle=90)
ax2.set_title('Процентное распределение кредитов по годам', fontsize=14, fontweight='bold')

# График 3: Средний кредитный скор по годам
ax3 = axes[1, 0]
avg_score = yearly_stats['Средний_CREDIT_SCORE']
ax3.plot(years, avg_score, marker='o', linewidth=2, markersize=8, color='green')
ax3.set_xlabel('Год', fontsize=12)
ax3.set_ylabel('Средний кредитный скор', fontsize=12)
ax3.set_title('Динамика среднего кредитного скора по годам', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.set_ylim(700, 760)

# График 4: Средняя процентная ставка по годам
ax4 = axes[1, 1]
avg_rate = yearly_stats['Средняя_ставка']
ax4.plot(years, avg_rate, marker='s', linewidth=2, markersize=8, color='red')
ax4.set_xlabel('Год', fontsize=12)
ax4.set_ylabel('Средняя процентная ставка (%)', fontsize=12)
ax4.set_title('Динамика средней процентной ставки по годам', fontsize=14, fontweight='bold')
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('yearly_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "="*80)
print("ГОТОВО! Графики сохранены в yearly_distribution.png")
print("="*80)