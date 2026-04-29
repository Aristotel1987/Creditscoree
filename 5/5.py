import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.calibration import calibration_curve
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("ЭТАП 5: LIGHTGBM СКОРИНГ (ИТОГОВАЯ ВЕРСИЯ)")
print("="*80)

# ----------------------------------------------------------------------
# 1. Загрузка performance данных
# ----------------------------------------------------------------------
print("\n1. Загрузка performance данных...")
try:
    perf = pd.read_parquet('merged_performance_sample.parquet')
    print(f"  Загружено записей: {len(perf):,}")
    print(f"  Колонки: {perf.columns.tolist()[:10]}...")
except FileNotFoundError:
    print("  Ошибка: файл merged_performance_sample.parquet не найден.")
    exit()

# Убедимся, что есть LOAN_SEQUENCE_NUMBER
if 'LOAN_SEQUENCE_NUMBER' not in perf.columns:
    print("  Ошибка: нет LOAN_SEQUENCE_NUMBER. Проверьте данные.")
    exit()

# Создаём колонку даты из MONTHLY_REPORTING_PERIOD (формат YYYYMM)
if 'MONTHLY_REPORTING_PERIOD' not in perf.columns:
    print("  Ошибка: нет MONTHLY_REPORTING_PERIOD. Невозможно определить дату.")
    exit()
perf['DATE'] = pd.to_datetime(perf['MONTHLY_REPORTING_PERIOD'], format='%Y%m', errors='coerce')
perf = perf.dropna(subset=['DATE'])
perf['year'] = perf['DATE'].dt.year
print(f"  Диапазон дат: {perf['DATE'].min()} - {perf['DATE'].max()}")
print(f"  Годы: {sorted(perf['year'].unique())}")

# ----------------------------------------------------------------------
# 2. Загрузка origination данных
# ----------------------------------------------------------------------
print("\n2. Загрузка origination данных...")
try:
    orig = pd.read_parquet('origination_data_cleaned.parquet')
    print(f"  Загружено записей: {len(orig):,}")
    # Оставляем только нужные колонки
    keep_orig = ['LOAN_SEQUENCE_NUMBER', 'ORIGINAL_LTV', 'FIRST_PAYMENT_DATE']
    orig = orig[keep_orig] if all(c in orig.columns for c in keep_orig) else orig
    # Преобразуем FIRST_PAYMENT_DATE в datetime
    if 'FIRST_PAYMENT_DATE' in orig.columns:
        orig['FIRST_PAYMENT_DATE'] = pd.to_datetime(orig['FIRST_PAYMENT_DATE'], format='%Y%m', errors='coerce')
    print(f"  Origination колонки: {orig.columns.tolist()}")
except FileNotFoundError:
    print("  Файл origination_data_cleaned.parquet не найден. Пытаемся использовать sample_orig файлы...")
    # Fallback: загружаем sample_orig файлы и извлекаем LTV и дату первого платежа
    import glob
    orig_files = sorted(glob.glob('sample_orig_20*.txt'))
    if not orig_files:
        print("  Нет origination данных. ORIGINAL_LTV и FIRST_PAYMENT_DATE будут недоступны.")
        orig = pd.DataFrame()
    else:
        print(f"  Загрузка {len(orig_files)} файлов origination...")
        df_list = []
        for f in orig_files:
            df_temp = pd.read_csv(f, sep='|', header=None, dtype=str)
            df_list.append(df_temp)
        orig = pd.concat(df_list, ignore_index=True)
        # Назначаем имена колонок (32 колонки)
        # (список ранее определённый, упростим: возьмём первые 5 колонок для примера)
        # Но для LTV и даты нужны конкретные позиции. Согласно документации:
        # CREDIT_SCORE (0), FIRST_PAYMENT_DATE (1), ... ORIGINAL_LTV (11) ? 
        # Лучше использовать готовый файл origination_data_cleaned.parquet, который у вас должен быть.
        print("  Не удалось создать orig датафрейм. Пожалуйста, восстановите origination_data_cleaned.parquet")
        orig = pd.DataFrame()

# Объединяем performance с origination
if len(orig) > 0:
    perf = perf.merge(orig, on='LOAN_SEQUENCE_NUMBER', how='left')
    print("  Performance объединён с origination.")
else:
    # Создаём заглушки
    perf['ORIGINAL_LTV'] = 0
    perf['FIRST_PAYMENT_DATE'] = pd.NaT
    print("  Используем заглушки для ORIGINAL_LTV и FIRST_PAYMENT_DATE.")

# ----------------------------------------------------------------------
# 3. Загрузка макрофакторов
# ----------------------------------------------------------------------
print("\n3. Загрузка макрофакторов...")
try:
    macro = pd.read_csv('merged_macro_enhanced.csv')
    # Найдём колонку даты
    macro_date = None
    for col in macro.columns:
        if 'date' in col.lower():
            macro_date = col
            break
    if macro_date is None:
        print("  Не найдена колонка даты в macro. Будем работать без макрофакторов.")
        macro = None
    else:
        macro = macro.rename(columns={macro_date: 'DATE'})
        macro['DATE'] = pd.to_datetime(macro['DATE'])
        perf = perf.merge(macro, on='DATE', how='left')
        print("  Макрофакторы добавлены.")
except FileNotFoundError:
    print("  merged_macro_enhanced.csv не найден. Продолжаем без макрофакторов.")
    macro = None

# Если UNRATE отсутствует, создаём заглушку
if 'UNRATE' not in perf.columns:
    perf['UNRATE'] = 0

# ----------------------------------------------------------------------
# 4. Создание признаков
# ----------------------------------------------------------------------
print("\n4. Создание признаков...")

# 4.1. Просрочки за последние 3 месяца
if 'DELINQUENCY_STATUS' in perf.columns:
    perf['DELINQUENCY_STATUS'] = pd.to_numeric(perf['DELINQUENCY_STATUS'], errors='coerce')
    for lag in range(1, 4):
        perf[f'delinq_lag{lag}'] = perf.groupby('LOAN_SEQUENCE_NUMBER')['DELINQUENCY_STATUS'].shift(lag)
    perf['has_delinquency_3m'] = ((perf['delinq_lag1'] >= 1) | (perf['delinq_lag2'] >= 1) | (perf['delinq_lag3'] >= 1)).astype(int)
    print("  has_delinquency_3m создан.")
else:
    perf['has_delinquency_3m'] = 0
    print("  DELINQUENCY_STATUS отсутствует, has_delinquency_3m = 0.")

# 4.2. Простой текущий LTV (CURRENT_UPB / ORIGINAL_UPB * ORIGINAL_LTV)
if 'CURRENT_UPB' in perf.columns and 'ORIGINAL_UPB' in perf.columns and 'ORIGINAL_LTV' in perf.columns:
    perf['CURRENT_UPB'] = pd.to_numeric(perf['CURRENT_UPB'], errors='coerce')
    perf['ORIGINAL_UPB'] = pd.to_numeric(perf['ORIGINAL_UPB'], errors='coerce')
    perf['ORIGINAL_LTV'] = pd.to_numeric(perf['ORIGINAL_LTV'], errors='coerce')
    # Защита от деления на ноль
    perf['current_ltv_simple'] = np.where(perf['ORIGINAL_UPB'] > 0,
                                          (perf['CURRENT_UPB'] / (perf['ORIGINAL_UPB'] / (perf['ORIGINAL_LTV']/100))) * 100,
                                          0)
    perf['current_ltv_simple'] = perf['current_ltv_simple'].clip(0, 300).fillna(0)
    print("  current_ltv_simple создан.")
else:
    perf['current_ltv_simple'] = 0
    print("  Недостаточно данных для current_ltv_simple, используем 0.")

# 4.3. Возраст кредита в месяцах (на основе FIRST_PAYMENT_DATE и DATE)
if 'FIRST_PAYMENT_DATE' in perf.columns and perf['FIRST_PAYMENT_DATE'].notna().any():
    perf['FIRST_PAYMENT_DATE'] = pd.to_datetime(perf['FIRST_PAYMENT_DATE'], errors='coerce')
    perf['months_since_origination'] = (perf['DATE'].dt.year - perf['FIRST_PAYMENT_DATE'].dt.year) * 12 + \
                                        (perf['DATE'].dt.month - perf['FIRST_PAYMENT_DATE'].dt.month)
    perf['months_since_origination'] = perf['months_since_origination'].clip(0, None).fillna(0)
    print("  months_since_origination создан.")
else:
    perf['months_since_origination'] = 0
    print("  FIRST_PAYMENT_DATE отсутствует, months_since_origination = 0.")

# ----------------------------------------------------------------------
# 5. Целевая переменная (дефолт через 90 дней)
# ----------------------------------------------------------------------
print("\n5. Создание целевой переменной...")
if 'DELINQUENCY_STATUS' in perf.columns:
    perf['target_90d'] = (perf.groupby('LOAN_SEQUENCE_NUMBER')['DELINQUENCY_STATUS'].shift(-3) >= 3).astype(int)
    # Удаляем строки, где нет будущих 3 месяцев
    perf['rows_left'] = perf.groupby('LOAN_SEQUENCE_NUMBER').cumcount(ascending=False)
    perf = perf[perf['rows_left'] >= 3].drop(columns=['rows_left'])
    print(f"  Размер после удаления последних 3 месяцев: {len(perf):,}")
    print(f"  Доля дефолтов: {perf['target_90d'].mean():.4f}")
else:
    print("  Нет DELINQUENCY_STATUS, невозможно создать target.")
    exit()

# ----------------------------------------------------------------------
# 6. Выбор признаков и удаление пропусков
# ----------------------------------------------------------------------
selected_features = ['UNRATE', 'current_ltv_simple', 'ORIGINAL_LTV', 'has_delinquency_3m', 'months_since_origination']
existing_features = [f for f in selected_features if f in perf.columns]
print(f"\n6. Используемые признаки: {existing_features}")

# Удаляем строки с NaN в признаках или target
perf_clean = perf.dropna(subset=existing_features + ['target_90d', 'year'])
print(f"  Записей после удаления пропусков: {len(perf_clean):,}")

if len(perf_clean) == 0:
    print("  Нет данных для обучения. Проверьте наличие всех признаков.")
    exit()

# ----------------------------------------------------------------------
# 7. Walk-forward валидация
# ----------------------------------------------------------------------
years = sorted([int(y) for y in perf_clean['year'].unique() if not pd.isna(y)])
print(f"\n7. Доступные годы: {years}")

if len(years) < 2:
    print("  Недостаточно лет для walk-forward. Используем train/test split по времени.")
    # Простое разделение по порядку
    n_train = int(len(perf_clean) * 0.8)
    train = perf_clean.sort_values('DATE').iloc[:n_train]
    test = perf_clean.sort_values('DATE').iloc[n_train:]
else:
    # Walk-forward: последовательное добавление лет в обучение
    results = []
    for test_year in years[1:]:
        train_mask = perf_clean['year'] < test_year
        test_mask = perf_clean['year'] == test_year
        if train_mask.sum() == 0 or test_mask.sum() == 0:
            continue
        train = perf_clean[train_mask]
        test = perf_clean[test_mask]

        X_train = train[existing_features]
        y_train = train['target_90d']
        X_test = test[existing_features]
        y_test = test['target_90d']

        model = lgb.LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42, verbose=-1)
        model.fit(X_train, y_train)
        y_pred = model.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, y_pred)
        gini = 2 * auc - 1
        fpr, tpr, _ = roc_curve(y_test, y_pred)
        ks = max(tpr - fpr)

        results.append({'test_year': test_year, 'auc': auc, 'gini': gini, 'ks': ks})
        print(f"  Тест {test_year}: AUC={auc:.4f}, Gini={gini:.4f}, KS={ks:.4f} (train={len(train):,}, test={len(test):,})")

    # Для финальной модели используем все данные до самого последнего года
    final_train = perf_clean[perf_clean['year'] < years[-1]]
    final_test = perf_clean[perf_clean['year'] == years[-1]]

if len(results) == 0:
    # Fallback: train/test split по последнему году
    last_year = years[-1]
    train = perf_clean[perf_clean['year'] < last_year]
    test = perf_clean[perf_clean['year'] == last_year]
    results = [{'test_year': last_year, 'auc': 0, 'gini': 0, 'ks': 0}]

# ----------------------------------------------------------------------
# 8. Результаты
# ----------------------------------------------------------------------
results_df = pd.DataFrame(results)
print("\n" + "="*80)
print("РЕЗУЛЬТАТЫ ВАЛИДАЦИИ")
print("="*80)
print(results_df.to_string(index=False))

avg_gini = results_df['gini'].mean()
avg_ks = results_df['ks'].mean()
print(f"\nСредний Gini: {avg_gini:.4f}")
print(f"Средний KS: {avg_ks:.4f}")

# ----------------------------------------------------------------------
# 9. Финальная модель и графики
# ----------------------------------------------------------------------
print("\n8. Обучение финальной модели на всех данных до последнего года...")
final_model = lgb.LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42, verbose=-1)
final_model.fit(X_train, y_train)  # используем последний train
y_pred_final = final_model.predict_proba(X_test)[:, 1]

# ROC и калибровка
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

auc_final = roc_auc_score(y_test, y_pred_final)
fpr, tpr, _ = roc_curve(y_test, y_pred_final)
axes[0].plot(fpr, tpr, linewidth=2, label=f'ROC (AUC={auc_final:.4f})')
axes[0].plot([0,1], [0,1], 'k--')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title('ROC-кривая (финальная модель)')
axes[0].legend()
axes[0].grid(alpha=0.3)

prob_true, prob_pred = calibration_curve(y_test, y_pred_final, n_bins=10)
axes[1].plot(prob_pred, prob_true, marker='o', linewidth=2, label='LightGBM')
axes[1].plot([0,1], [0,1], 'k--', label='Идеальная калибровка')
axes[1].set_xlabel('Предсказанная вероятность')
axes[1].set_ylabel('Фактическая доля дефолтов')
axes[1].set_title('Калибровка модели')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('lgbm_final_results.png', dpi=300)
plt.show()

# Сохраняем модель
import joblib
joblib.dump(final_model, 'lgbm_final_model.pkl')
print("  Финальная модель сохранена в lgbm_final_model.pkl")
print("  График сохранён в lgbm_final_results.png")

print("\n" + "="*80)
print("ЭТАП 5 УСПЕШНО ЗАВЕРШЁН")
print("="*80)