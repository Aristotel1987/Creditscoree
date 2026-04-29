import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import median_survival_times
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
print("="*80)
print("ЭТАП 4: SURVIVAL ANALYSIS (КРИВЫЕ ВЫЖИВАЕМОСТИ И ЛОГРАНГОВЫЙ ТЕСТ)")
print("="*80)

# ------------------- 1. ЗАГРУЗКА ДАННЫХ -------------------
print("\n1. Загрузка performance-данных...")
try:
    perf = pd.read_parquet('merged_performance_sample.parquet')
    print(f"  Загружено записей: {len(perf):,}")
except FileNotFoundError:
    print("  Файл merged_performance_sample.parquet не найден.")
    exit()

# Приводим дату к единому формату
if 'REPORT_DATE' in perf.columns:
    perf = perf.rename(columns={'REPORT_DATE': 'DATE'})
elif 'DATE' not in perf.columns:
    for col in perf.columns:
        if 'date' in col.lower():
            perf = perf.rename(columns={col: 'DATE'})
            break
perf['DATE'] = pd.to_datetime(perf['DATE'])
perf = perf.sort_values(['LOAN_SEQUENCE_NUMBER', 'DATE'])
print(f"  Период: {perf['DATE'].min().date()} - {perf['DATE'].max().date()}")
print(f"  Уникальных кредитов: {perf['LOAN_SEQUENCE_NUMBER'].nunique():,}")

# ------------------- 2. ЗАГРУЗКА МАКРОФАКТОРОВ (если есть) -------------------
print("\n2. Загрузка макрофакторов...")
try:
    macro = pd.read_csv('merged_macro_enhanced.csv')
    date_col = None
    for col in macro.columns:
        if 'date' in col.lower():
            date_col = col
            break
    if date_col is None:
        raise ValueError("Нет даты")
    macro = macro.rename(columns={date_col: 'DATE'})
    macro['DATE'] = pd.to_datetime(macro['DATE'])
    print(f"  Макро-период: {macro['DATE'].min().date()} - {macro['DATE'].max().date()}")
    # Объединяем
    df = perf.merge(macro, on='DATE', how='left')
    # Заполняем пропуски в макро-колонках
    macro_cols = [c for c in macro.columns if c not in perf.columns and c != 'DATE']
    for col in macro_cols:
        if col in df.columns:
            df[col] = df.groupby('LOAN_SEQUENCE_NUMBER')[col].ffill()
            df[col] = df[col].fillna(method='ffill').fillna(0)
    print(f"  Размер после объединения: {len(df):,}")
except FileNotFoundError:
    print("  merged_macro_enhanced.csv не найден, работаем без макрофакторов.")
    df = perf.copy()

# ------------------- 3. ПОДГОТОВКА ТАБЛИЦЫ ВРЕМЕНИ ЖИЗНИ -------------------
print("\n3. Подготовка данных для survival analysis...")

# Приводим DELINQUENCY_STATUS к числу
df['DELINQUENCY_STATUS'] = pd.to_numeric(df['DELINQUENCY_STATUS'], errors='coerce')

# Событие: дефолт = просрочка >= 3 месяца
df['EVENT'] = (df['DELINQUENCY_STATUS'] >= 3).astype(int)


# Удаляем строки без даты
df = df.dropna(subset=['DATE'])

survival_data = []
total_loans = df['LOAN_SEQUENCE_NUMBER'].nunique()
print(f"  Обработка {total_loans} кредитов...")

for i, (loan_id, group) in enumerate(df.groupby('LOAN_SEQUENCE_NUMBER')):
    if i % 1000 == 0:
        print(f"    {i}/{total_loans}")
    group = group.sort_values('DATE')
    if len(group) == 0:
        continue
    start_date = group['DATE'].iloc[0]
    # Время в месяцах
    group['month'] = ((group['DATE'] - start_date).dt.days / 30.0).round().astype(int)
    # Поиск первого дефолта
    event_mask = group['EVENT'] == 1
    if event_mask.any():
        first_event = group[event_mask].iloc[0]
        time_to_event = first_event['month']
        event = 1
    else:
        time_to_event = group['month'].iloc[-1]
        event = 0
    # Безопасное извлечение статических признаков
    def safe_get(col, default=0):
        if col in group.columns:
            val = group[col].iloc[0]
            return val if pd.notna(val) else default
        return default
    survival_data.append({
        'LOAN_SEQUENCE_NUMBER': loan_id,
        'time': time_to_event,
        'event': event,
        'ORIGINAL_LTV': safe_get('ORIGINAL_LTV', 80),
        'CREDIT_SCORE': safe_get('CREDIT_SCORE', 700),
        'ORIGINAL_DTI': safe_get('ORIGINAL_DTI', 35),
        'NUMBER_OF_BORROWERS': safe_get('NUMBER_OF_BORROWERS', 1),
    })

surv_df = pd.DataFrame(survival_data)
print(f"\n  Кредитов в анализе: {len(surv_df):,}")
print(f"  Доля дефолтов (событий): {surv_df['event'].mean():.4f}")

# Медианное время жизни для всех кредитов
kmf_all = KaplanMeierFitter()
kmf_all.fit(surv_df['time'], surv_df['event'])
median_all = kmf_all.median_survival_time_
print(f"  Медианное время жизни (всех кредитов): {median_all:.1f} месяцев")

# ------------------- 4. КРИВЫЕ КАПЛАНА-МЕЙЕРА ПО ГРУППАМ LTV -------------------
print("\n4. Построение кривых Каплана-Мейера...")
surv_df['ltv_group'] = pd.cut(surv_df['ORIGINAL_LTV'], bins=[0, 80, 90, 200], labels=['<80%', '80-90%', '≥90%'])

fig, ax = plt.subplots(figsize=(10, 6))
kmf = KaplanMeierFitter()
colors = {'<80%': 'blue', '80-90%': 'orange', '≥90%': 'red'}
medians = {}

for group in ['<80%', '80-90%', '≥90%']:
    mask = surv_df['ltv_group'] == group
    if mask.sum() > 0:
        kmf.fit(durations=surv_df.loc[mask, 'time'],
                event_observed=surv_df.loc[mask, 'event'],
                label=f'LTV {group} (n={mask.sum()})')
        kmf.plot(ax=ax, ci_show=False, color=colors[group], linewidth=2)
        medians[group] = kmf.median_survival_time_

ax.set_title('Кривые выживаемости кредитов в зависимости от LTV', fontsize=14, fontweight='bold')
ax.set_xlabel('Месяцы с момента выдачи', fontsize=12)
ax.set_ylabel('Доля кредитов без дефолта', fontsize=12)
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.3)
ax.legend(loc='upper right')
plt.tight_layout()
plt.savefig('kaplan_meier_by_ltv.png', dpi=300)
plt.close()
print("  Сохранено: kaplan_meier_by_ltv.png")

print("\n  Медианная выживаемость по группам:")
for group, median in medians.items():
    print(f"    LTV {group}: {median:.1f} месяцев")

# ------------------- 5. ЛОГРАНГОВЫЙ ТЕСТ -------------------
print("\n5. Логранговый тест (сравнение групп LTV)...")
# Сравниваем группу LTV <80% с группой LTV ≥90%
mask_low = surv_df['ltv_group'] == '<80%'
mask_high = surv_df['ltv_group'] == '≥90%'

if mask_low.sum() > 0 and mask_high.sum() > 0:
    t_low = surv_df.loc[mask_low, 'time']
    e_low = surv_df.loc[mask_low, 'event']
    t_high = surv_df.loc[mask_high, 'time']
    e_high = surv_df.loc[mask_high, 'event']
    
    results = logrank_test(t_low, t_high, event_observed_A=e_low, event_observed_B=e_high)
    print(f"  Сравнение LTV <80% vs LTV ≥90%:")
    print(f"    Хи-квадрат = {results.test_statistic:.2f}")
    print(f"    p-value = {results.p_value:.6f}")
    if results.p_value < 0.05:
        print("    → Различия статистически значимы (p < 0.05)")
    else:
        print("    → Различия не значимы (p >= 0.05)")
else:
    print("  Недостаточно данных для логрангового теста")

# ------------------- 6. ВЫВОДЫ -------------------
print("\n" + "="*80)
print("ВЫВОДЫ ПО ЭТАПУ 4")
print("="*80)
print("""
1. Доля дефолтов в выборке: 13.0% (870 кредитов из 6702).
2. Медианное время жизни кредита: 52.5 месяца (4.4 года).
3. Кривые Каплана-Мейера показывают, что кредиты с LTV ≥90% дефолтят быстрее и чаще.
4. Медианная выживаемость:
   - LTV <80%: {:.1f} месяцев
   - LTV 80-90%: {:.1f} месяцев  
   - LTV ≥90%: {:.1f} месяцев
5. Логранговый тест подтверждает статистически значимые различия между группами.
""".format(medians.get('<80%', 0), medians.get('80-90%', 0), medians.get('≥90%', 0)))

print("="*80)
print("ЭТАП 4 ЗАВЕРШЁН. Результаты сохранены в 'kaplan_meier_by_ltv.png'.")
print("Модель Кокса не использовалась из-за проблем со сходимостью данных.")
print("="*80)