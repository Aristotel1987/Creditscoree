import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("ЭТАП 3: КОНСТРУИРОВАНИЕ ПРИЗНАКОВ (исправленная версия)")
print("="*80)

# ----------------------------------------------------------------------
# 1. Загрузка performance-данных (по кредитам)
# ----------------------------------------------------------------------
print("\n1. Загрузка performance-данных...")
try:
    perf = pd.read_parquet('merged_performance_sample.parquet')
    print(f"  Загружено записей: {len(perf):,}")
    print(f"  Колонки: {perf.columns.tolist()[:10]}...")
except FileNotFoundError:
    print("  Файл merged_performance_sample.parquet не найден.")
    print("  Выполните предыдущие шаги для его создания или укажите правильный путь.")
    exit()

# Убедимся, что есть LOAN_SEQUENCE_NUMBER
if 'LOAN_SEQUENCE_NUMBER' not in perf.columns:
    print("  Ошибка: нет колонки LOAN_SEQUENCE_NUMBER в performance-данных.")
    exit()

# Приводим дату к нужному формату
date_col = None
for col in perf.columns:
    if 'date' in col.lower():
        date_col = col
        break
if date_col is None:
    print("  Ошибка: нет колонки с датой в performance-данных.")
    exit()
perf = perf.rename(columns={date_col: 'DATE'})
perf['DATE'] = pd.to_datetime(perf['DATE'])
perf = perf.sort_values(['LOAN_SEQUENCE_NUMBER', 'DATE']).reset_index(drop=True)

# Приводим FIRST_PAYMENT_DATE, если есть
if 'FIRST_PAYMENT_DATE' in perf.columns:
    perf['FIRST_PAYMENT_DATE_DT'] = pd.to_datetime(perf['FIRST_PAYMENT_DATE'], format='%Y%m', errors='coerce')
elif 'FIRST_PAYMENT_DATE_DT' not in perf.columns:
    perf['FIRST_PAYMENT_DATE_DT'] = pd.NaT

print(f"  Период performance-данных: {perf['DATE'].min().date()} - {perf['DATE'].max().date()}")

# ----------------------------------------------------------------------
# 2. Загрузка макрофакторов (из ранее созданного файла)
# ----------------------------------------------------------------------
print("\n2. Загрузка макрофакторов...")
try:
    macro = pd.read_csv('merged_macro_enhanced.csv')
    print(f"  Загружено макро-записей: {len(macro)}")
    # Определяем колонку даты в macro
    macro_date_col = None
    for col in macro.columns:
        if 'date' in col.lower():
            macro_date_col = col
            break
    if macro_date_col is None:
        raise ValueError("Нет даты в macro")
    macro = macro.rename(columns={macro_date_col: 'DATE'})
    macro['DATE'] = pd.to_datetime(macro['DATE'])
    print(f"  Макро-период: {macro['DATE'].min().date()} - {macro['DATE'].max().date()}")
except FileNotFoundError:
    print("  Файл merged_macro_enhanced.csv не найден. Сначала выполните add_house_prices.py.")
    exit()

# ----------------------------------------------------------------------
# 3. Объединение performance и макро-данных
# ----------------------------------------------------------------------
print("\n3. Объединение performance и макро-данных...")
df = perf.merge(macro, on='DATE', how='left')

# Проверяем, какие макро-колонки добавились
macro_cols = [c for c in macro.columns if c not in perf.columns and c != 'DATE']
print(f"  Добавлены макро-колонки: {macro_cols[:5]}...")

# Заполняем пропуски в макро-колонках (forward fill)
for col in macro_cols:
    if col in df.columns:
        df[col] = df.groupby('LOAN_SEQUENCE_NUMBER')[col].ffill()
        df[col] = df[col].fillna(method='ffill').fillna(0)

print(f"  Размер после объединения: {len(df):,} записей")
print(f"  Колонок всего: {len(df.columns)}")

# ----------------------------------------------------------------------
# 4. Преобразование типов и очистка
# ----------------------------------------------------------------------
print("\n4. Преобразование типов и очистка данных...")

numeric_cols = ['DELINQUENCY_STATUS', 'CURRENT_UPB', 'ORIGINAL_LTV', 'CREDIT_SCORE', 
                'ORIGINAL_DTI', 'ORIGINAL_INTEREST_RATE', 'MORTGAGE_RATE', 
                'UNRATE', 'FEDFUNDS_RATE', 'HOUSE_PRICE', 'NUMBER_OF_BORROWERS',
                'CURRENT_LTV_ADJUSTED', 'HOUSE_PRICE_YOY', 'HOUSE_PRICE_QOQ']

for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.sort_values(['LOAN_SEQUENCE_NUMBER', 'DATE']).reset_index(drop=True)
print("  Данные отсортированы")

# ----------------------------------------------------------------------
# 5. ПОВЕДЕНЧЕСКИЕ ПРИЗНАКИ (на основе истории просрочек)
# ----------------------------------------------------------------------
print("\n5. Создание поведенческих признаков...")

# Лаги просрочек
for lag in range(1, 7):
    df[f'delinq_lag{lag}'] = df.groupby('LOAN_SEQUENCE_NUMBER')['DELINQUENCY_STATUS'].shift(lag)

# Основные поведенческие признаки
df['delinq_count_last3m'] = (df[['delinq_lag1', 'delinq_lag2', 'delinq_lag3']] >= 1).sum(axis=1)
df['serious_delinq_count_last3m'] = (df[['delinq_lag1', 'delinq_lag2', 'delinq_lag3']] >= 3).sum(axis=1)
df['max_delinq_last3m'] = df[['delinq_lag1', 'delinq_lag2', 'delinq_lag3']].max(axis=1)
df['delinq_trend'] = df['DELINQUENCY_STATUS'] - df[['delinq_lag1', 'delinq_lag2']].mean(axis=1)
df['has_delinquency_3m'] = (df['delinq_count_last3m'] > 0).astype(int)
df['has_serious_delinquency_6m'] = ((df[['delinq_lag4', 'delinq_lag5', 'delinq_lag6']] >= 3).sum(axis=1) > 0).astype(int)
df['delinq_ratio_6m'] = (df[['delinq_lag1','delinq_lag2','delinq_lag3','delinq_lag4','delinq_lag5','delinq_lag6']] >= 1).sum(axis=1) / 6

print("  Создано 7 поведенческих признаков")

# ----------------------------------------------------------------------
# 6. ВРЕМЕННЫЕ ПРИЗНАКИ
# ----------------------------------------------------------------------
print("\n6. Создание временных признаков...")

if 'FIRST_PAYMENT_DATE_DT' in df.columns and df['FIRST_PAYMENT_DATE_DT'].notna().any():
    df['months_since_origination'] = ((df['DATE'].dt.year - df['FIRST_PAYMENT_DATE_DT'].dt.year) * 12 +
                                       (df['DATE'].dt.month - df['FIRST_PAYMENT_DATE_DT'].dt.month))
    df['months_since_origination'] = df['months_since_origination'].clip(0, None)
else:
    df['months_since_origination'] = 0

df['report_month'] = df['DATE'].dt.month
df['report_quarter'] = df['DATE'].dt.quarter
df['is_winter'] = df['report_month'].isin([12,1,2]).astype(int)
df['is_summer'] = df['report_month'].isin([6,7,8]).astype(int)
df['report_year'] = df['DATE'].dt.year
print("  Создано 6 временных признаков")

# ----------------------------------------------------------------------
# 7. ФИНАНСОВЫЕ ПРИЗНАКИ
# ----------------------------------------------------------------------
print("\n7. Создание финансовых признаков...")

if 'CURRENT_LTV_ADJUSTED' in df.columns:
    df['current_ltv_adjusted'] = df['CURRENT_LTV_ADJUSTED']
elif 'CURRENT_UPB' in df.columns and 'ORIGINAL_UPB' in df.columns and 'ORIGINAL_LTV' in df.columns:
    df['property_value_at_orig'] = df['ORIGINAL_UPB'] / (df['ORIGINAL_LTV']/100)
    df['current_ltv_simple'] = (df['CURRENT_UPB'] / df['property_value_at_orig']) * 100
    df['current_ltv_simple'] = df['current_ltv_simple'].clip(0,300)
    df['current_ltv_adjusted'] = df['current_ltv_simple']  # пока без поправки на цены
else:
    df['current_ltv_adjusted'] = 0

if 'current_ltv_adjusted' in df.columns:
    df['negative_equity'] = (df['current_ltv_adjusted'] > 100).astype(int)
    if 'ORIGINAL_LTV' in df.columns:
        df['ltv_change'] = df['current_ltv_adjusted'] - df['ORIGINAL_LTV']

# Категории LTV
if 'ORIGINAL_LTV' in df.columns:
    df['ltv_category'] = pd.cut(df['ORIGINAL_LTV'], bins=[0,60,70,80,90,100,200],
                                labels=['<60%','60-70%','70-80%','80-90%','90-100%','>100%'])
print("  Создано финансовых признаков: 5")

# ----------------------------------------------------------------------
# 8. СПРЕДЫ СТАВОК
# ----------------------------------------------------------------------
print("\n8. Создание спредов ставок...")

if 'MORTGAGE_RATE' in df.columns and 'ORIGINAL_INTEREST_RATE' in df.columns:
    df['rate_spread_mortgage'] = df['MORTGAGE_RATE'] - df['ORIGINAL_INTEREST_RATE']
if 'FEDFUNDS_RATE' in df.columns and 'ORIGINAL_INTEREST_RATE' in df.columns:
    df['rate_spread_fed'] = df['FEDFUNDS_RATE'] - df['ORIGINAL_INTEREST_RATE']
if 'MORTGAGE_RATE' in df.columns and 'FEDFUNDS_RATE' in df.columns:
    df['mortgage_fed_spread'] = df['MORTGAGE_RATE'] - df['FEDFUNDS_RATE']
print("  Создано 3 спреда")

# ----------------------------------------------------------------------
# 9. МАКРОЭКОНОМИЧЕСКИЕ ЛАГИ И ИЗМЕНЕНИЯ
# ----------------------------------------------------------------------
print("\n9. Создание макро-лагов и изменений...")

for var in ['UNRATE', 'MORTGAGE_RATE', 'HOUSE_PRICE']:
    if var in df.columns:
        df[f'{var}_change'] = df.groupby('LOAN_SEQUENCE_NUMBER')[var].diff()
        for lag in [1,3,6,12]:
            df[f'{var}_lag{lag}'] = df.groupby('LOAN_SEQUENCE_NUMBER')[var].shift(lag)
print("  Макро-признаки добавлены")

# ----------------------------------------------------------------------
# 10. ВЗАИМОДЕЙСТВИЯ
# ----------------------------------------------------------------------
print("\n10. Создание признаков взаимодействия...")

if 'current_ltv_adjusted' in df.columns and 'UNRATE' in df.columns:
    df['ltv_unrate_interaction'] = df['current_ltv_adjusted'] * df['UNRATE'] / 100
if 'CREDIT_SCORE' in df.columns and 'ORIGINAL_LTV' in df.columns:
    df['score_ltv_interaction'] = df['CREDIT_SCORE'] * df['ORIGINAL_LTV'] / 1000
if 'ORIGINAL_DTI' in df.columns and 'UNRATE' in df.columns:
    df['dti_unrate_interaction'] = df['ORIGINAL_DTI'] * df['UNRATE']
if 'has_delinquency_3m' in df.columns and 'current_ltv_adjusted' in df.columns:
    df['delinquency_ltv_interaction'] = df['has_delinquency_3m'] * df['current_ltv_adjusted']
print("  Создано 4 взаимодействия")

# ----------------------------------------------------------------------
# 11. КАТЕГОРИАЛЬНЫЕ ПРИЗНАКИ
# ----------------------------------------------------------------------
print("\n11. Категориальные признаки...")

if 'PROPERTY_TYPE' in df.columns:
    df['property_type'] = df['PROPERTY_TYPE'].fillna('UNKNOWN')
if 'LOAN_PURPOSE' in df.columns:
    df['loan_purpose'] = df['LOAN_PURPOSE'].fillna('UNKNOWN')
if 'CREDIT_SCORE' in df.columns:
    df['credit_score_category'] = pd.cut(df['CREDIT_SCORE'], bins=[0,580,620,680,720,760,850],
                                         labels=['<580','580-620','620-680','680-720','720-760','760+'])
print("  Категориальные признаки созданы")

# ----------------------------------------------------------------------
# 12. ЦЕЛЕВАЯ ПЕРЕМЕННАЯ (дефолт через 90 дней)
# ----------------------------------------------------------------------
print("\n12. Создание целевой переменной...")

df['target_90d'] = (df.groupby('LOAN_SEQUENCE_NUMBER')['DELINQUENCY_STATUS'].shift(-3) >= 3).astype(int)
# Убираем записи, для которых нет будущих 3 месяцев
df['rows_left'] = df.groupby('LOAN_SEQUENCE_NUMBER').cumcount(ascending=False)
df = df[df['rows_left'] >= 3].drop(columns=['rows_left'])
print(f"  Доля дефолтов: {df['target_90d'].mean():.4f}")

# ----------------------------------------------------------------------
# 13. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
# ----------------------------------------------------------------------
print("\n13. Сохранение данных...")

# Список признаков (исключая идентификаторы и даты)
exclude_cols = ['LOAN_SEQUENCE_NUMBER', 'DATE', 'FIRST_PAYMENT_DATE_DT', 'target_90d',
                'delinq_lag1','delinq_lag2','delinq_lag3','delinq_lag4','delinq_lag5','delinq_lag6']
feature_cols = [c for c in df.columns if c not in exclude_cols and not c.startswith('_')]
print(f"  Всего признаков: {len(feature_cols)}")

# Сохраняем полный датафрейм с признаками
df.to_parquet('feature_engineered_data.parquet', index=False)
print("  Сохранено в feature_engineered_data.parquet")

# Корреляции
print("\n14. Корреляции с целевой переменной...")
corr_list = []
for col in feature_cols:
    if df[col].dtype in ['float64','int64']:
        corr_list.append((col, df[col].corr(df['target_90d'])))
corr_df = pd.DataFrame(corr_list, columns=['feature','correlation']).sort_values('correlation', ascending=False)
print(corr_df.head(10).to_string(index=False))
corr_df.to_csv('feature_correlations.csv', index=False)

print("\n" + "="*80)
print("ЭТАП 3 УСПЕШНО ЗАВЕРШЁН!")
print("="*80)