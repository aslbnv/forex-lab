import streamlit as st
import pandas as pd
import numpy as np
import warnings
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")

# ==========================================
# ФУНКЦИЯ ОБУЧЕНИЯ С СЕЛЕКЦИЕЙ ФИЧ
# ==========================================
def run_rf_forecast_single(data_prepared, window_name, window_size, selected_features):
    if data_prepared is None or data_prepared.empty or not selected_features:
        return None

    df = data_prepared.copy()
    
    # Генерируем фичи
    df['lag_1'] = df['log_return'].shift(1)
    df['lag_2'] = df['log_return'].shift(2)
    df['geom_hl'] = df['High'] - df['Low']
    df['geom_co'] = df['Close'] - df['Open']
    df['is_monday'] = (df.index.weekday == 0).astype(int)
    df['is_friday'] = (df.index.weekday == 4).astype(int)
    
    # Чистим NaN после сдвигов (shift)
    df_feats = df[selected_features + ['log_return']].dropna()
    
    returns_series = df_feats['log_return']
    test_size = 22
    
    y_true = []
    y_preds = []

    # Запускаем Walk-Forward
    for i in range(test_size):
        test_idx = len(df_feats) - test_size + i
        start_idx = max(0, test_idx - window_size)

        train_data = df_feats.iloc[start_idx : test_idx]
        test_data = df_feats.iloc[test_idx]

        X_train = train_data[selected_features]
        y_train = train_data['log_return']
        X_test = test_data[selected_features].values.reshape(1, -1)
        y_test = test_data['log_return']

        param_grid = {
            'n_estimators': [50, 100],
            'max_depth': [3, 5, 10],
            'random_state': [21]
        }

        try:
            rf = RandomForestRegressor(n_jobs=4)
            grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=2, scoring='neg_mean_absolute_error', n_jobs=4)
            grid_search.fit(X_train, y_train)

            best_model = grid_search.best_estimator_
            predicted_val = best_model.predict(X_test)[0]
        except Exception:
            # Фолбэк на лаг_1, если он выбран, или на 0
            predicted_val = X_train['lag_1'].iloc[-1] if 'lag_1' in X_train.columns else 0

        y_true.append(y_test)
        y_preds.append(predicted_val)

    mae = mean_absolute_error(y_true, y_preds)
    rmse = np.sqrt(mean_squared_error(y_true, y_preds))

    return {
        'модель': 'Random Forest',
        'окно обучения': window_name,
        'MAE': round(mae, 6),
        'RMSE': round(rmse, 6),
        'выбранные фичи': ", ".join(selected_features)
    }

# ==========================================
# ИНТЕРФЕЙС
# ==========================================
st.title("🌲 Random forest (случайный Лес)")
st.markdown("---")

if 'stationarity_data' not in st.session_state:
    st.warning("⚠️ Данных еще нет или они не прошли стационирование. Сначала выполните загрузку или трансформацию данных")
else:
    df_stat = st.session_state['stationarity_data']
    ticker = st.session_state['current_ticker']
    
    st.info(f"📋 Моделирование для актива: **{ticker}**")
    st.markdown("""
    **Случайный лес (random forest)** - алогоритм машинного обучения, который объединяет множество независимых
    деревьев решений в один ансамбль. Итоговый результат - среднее арифметическое всех прогнозов
    """)

    # --- СПРАВОЧНИК ФИЧ ---
    with st.expander("📖 Справочник доступных признаков (features)"):
        st.markdown("""
        * **`lag_1` / `lag_2`**: Значения лог-доходности за 1 и 2 прошлых торговых дня (рыночная инерция)
        * **`geom_hl`**: Геометрическая высота свечи (High-Low). Индикатор внутридневной волатильности
        * **`geom_co`**: Направленное тело свечи (Close-Open). Показывает силу и вектор закрытия торгового дня
        * **`gold_log_return`**: Золото. Защитный актив-убежище, часто коррелирует с курсами валют
        * **`dxy_log_return`**: Индекса доллара США. Фундаментальный показатель глобальной макроэкономики
        * **`is_monday` / `is_friday`**: Учитывание понедельника (открытия рынка) и пятницы (закрытия)
        """)

    # Настройки параметров в два столбца
    col1, col2 = st.columns(2)
    
    with col1:
        window_selection = st.selectbox(
            "1. Выбери горизонт окна обучения:",
            ["неделя", "месяц", "год"]
        )
        windows_dict = {'неделя': 5, 'месяц': 22, 'год': 252}
        selected_size = windows_dict[window_selection]

    with col2:
        # Интерактивный мульти-выбор фич
        all_available_features = ['lag_1', 'lag_2', 'geom_hl', 'geom_co', 'gold_log_return', 'dxy_log_return', 'is_monday', 'is_friday']
        
        # Задаем дефолтные фичи
        default_feats = ['lag_1', 'lag_2']
        if window_selection == 'неделя': default_feats += ['geom_hl', 'geom_co']
        elif window_selection == 'месяц': default_feats += ['geom_hl', 'geom_co', 'gold_log_return']
        elif window_selection == 'год': default_feats += ['geom_hl', 'geom_co', 'gold_log_return', 'dxy_log_return']

        selected_features = st.multiselect(
            "2. Настройте фичи:",
            options=all_available_features,
            default=default_feats
        )

    # --- ЗАПУСК ЭКСПЕРИМЕНТА ---
    if st.button("Запустить обучение и оптимизацию параметров", type="primary"):
        if not selected_features:
            st.error("Пожалуйста, выберите хотя бы один признак для обучения модели")
        else:
            with st.spinner("Обучение, кросс-валидация и подбор гиперпараметров (n_estimators, max_depth)..."):
                res_dict = run_rf_forecast_single(df_stat, window_selection, selected_size, selected_features)
                
                if res_dict:
                    # Инициализируем ЛОКАЛЬНЫЙ журнал промежуточных запусков Леса
                    if 'rf_local_history' not in st.session_state:
                        st.session_state['rf_local_history'] = pd.DataFrame()
                    
                    # Записываем текущий запуск в локальную историю
                    new_log = pd.DataFrame([res_dict])
                    st.session_state['rf_local_history'] = pd.concat([st.session_state['rf_local_history'], new_log], ignore_index=True)
                    st.success("Эксперимент успешно просчитан и сохранен в локальный журнал ниже!")

    # --- ЖУРНАЛ ПРОМЕЖУТОЧНЫХ ЗАПУСКОВ ---
    st.markdown("---")
    st.subheader("🧪 Журнал промежуточных экспериментов")
    
    if 'rf_local_history' in st.session_state and not st.session_state['rf_local_history'].empty:
        # Показываем таблицу со всеми попытками пользователя
        local_history_df = st.session_state['rf_local_history']
        st.dataframe(local_history_df, width="stretch")
        
        st.markdown("### 🏆 Запись в Лидерборд")
        st.markdown("Выберите из журнала строку эксперимента, которую вы считаете самой удачной (с минимальным MAE), чтобы зафиксировать её в общем лидерборде")
        
        # Выбираем индекс строки для отправки в лидерборд
        selected_row_idx = st.selectbox(
            "Выберите ID строки для экспорта результатов:",
            options=local_history_df.index,
            format_func=lambda x: f"Строка {x} | Окно: {local_history_df.loc[x, 'окно обучения']} | MAE: {local_history_df.loc[x, 'MAE']}"
        )
        
        if st.button("🥇 Отправить выбранную модель в Лидерборд"):
            best_dict = local_history_df.loc[selected_row_idx].to_dict()
            
            # Очищаем информацию о фичах для глобального лидерборда, чтобы структура таблицы совпадала
            global_res = {
                'модель': f"RF ({best_dict['выбранные фичи']})", # Добавим инфу о фичах прямо в имя модели
                'окно обучения': best_dict['окно обучения'],
                'MAE': best_dict['MAE'],
                'RMSE': best_dict['RMSE']
            }
            
            # Инициализируем глобальный лидерборд, если пуст
            if 'global_leaderboard' not in st.session_state:
                st.session_state['global_leaderboard'] = pd.DataFrame(columns=['модель', 'окно обучения', 'MAE', 'RMSE'])
                
            current_lb = st.session_state['global_leaderboard']
            
            # Проверяем на дубликаты
            duplicate_check = current_lb[(current_lb['модель'] == global_res['модель']) & 
                                         (current_lb['окно обучения'] == global_res['окно обучения'])]
            
            if duplicate_check.empty:
                st.session_state['global_leaderboard'] = pd.concat([current_lb, pd.DataFrame([global_res])], ignore_index=True)
                st.toast("Результаты отправлены в Лидерборд!", icon="🏆")
            else:
                st.toast("Данная конфигурация уже присутствует в Лидерборде", icon="ℹ️")
                
        if st.button("🗑️ Очистить журнал экспериментов"): 
            del st.session_state['rf_local_history']
            st.rerun()
    else:
        st.caption("Журнал пуст. Выберите конфигурацию окон и признаков, затем запустите расчет")