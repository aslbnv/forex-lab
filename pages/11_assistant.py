import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Импорты моделей (для надежности)
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None
try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None
from statsmodels.tsa.arima.model import ARIMA

# ==========================================
# УНИВЕРСАЛЬНАЯ ФАБРИКА ИНФЕРЕНСА
# ==========================================
def predict_tomorrow(data_raw, model_name, window_name, selected_features):
    df = data_raw.copy()
    
    # 1. Защита от "стоячих данных" текущего дня
    # Если день идет, но Close еще равен Open/High/Low, фиксируем базовые цены,
    # но саму эту строчку убираем из финального обучающего сета, так как ее волатильность занижена.
    is_current_day_incomplete = df['High'].iloc[-1] == df['Low'].iloc[-1]
    
    if is_current_day_incomplete:
        df_clean = df.iloc[:-1].copy()
        # Последняя закрытая цена для инференса — это фактический Close текущего незакрытого дня
        p_today = df['Close'].iloc[-1] 
    else:
        df_clean = df.copy()
        p_today = df['Close'].iloc[-1]

    # 2. Переводим базовый очищенный ряд в стационарный
    df_clean['log_return'] = np.log(df_clean['Close']).diff()
    if 'gold_Close' in df_clean.columns:
        df_clean['gold_log_return'] = np.log(df_clean['gold_Close']).diff()
    if 'dxy_Close' in df_clean.columns:
        df_clean['dxy_log_return'] = np.log(df_clean['dxy_Close']).diff()
    
    # Расчет фич для обучения
    df_clean['lag_1'] = df_clean['log_return'].shift(1)
    df_clean['lag_2'] = df_clean['log_return'].shift(2)
    df_clean['geom_hl'] = df_clean['High'] - df_clean['Low']
    df_clean['geom_co'] = df_clean['Close'] - df_clean['Open']
    df_clean['is_monday'] = (df_clean.index.weekday == 0).astype(int)
    df_clean['is_friday'] = (df_clean.index.weekday == 4).astype(int)
    
    df_feats = df_clean.dropna()

    # Определение размера окна обучения (window_size)
    window_mapping = {'неделя': 5, 'месяц': 22, 'квартал': 66, 'год': 252}
    window_size = window_mapping.get(window_name, 22)
    
    # Вырезаем скользящее окно истории до упора в сегодняшний день
    train_data = df_feats.iloc[-window_size:]
    
    # Математический фолбэк для лог-доходности на случай сбоев
    fallback_val = train_data['log_return'].iloc[-1]

    # --- ЛОГИКА ДЛЯ БАЗОВЫХ МОДЕЛЕЙ (БЕЗ ML ФИЧ) ---
    if model_name.lower() in ['naive forecast', 'наивный прогноз']:
        # Наивный прогноз: просто возвращаем последнюю известную доходность
        return fallback_val, p_today

    elif model_name.upper() == 'ARIMA':
        try:
            train_window = train_data['log_return']
            arima_model = ARIMA(train_window.values, order=(1, 0, 1))
            arima_fit = arima_model.fit()
            pred_log_return = arima_fit.forecast(steps=1)[0]
            return pred_log_return, p_today
        except Exception:
            return fallback_val, p_today

    # --- ЛОГИКА ДЛЯ МАШИННОГО ОБУЧЕНИЯ (ML) ---
    else:
        X_train = train_data[selected_features]
        y_train = train_data['log_return']

        # Подбираем сетку под конкретный алгоритм
        if 'random forest' in model_name.lower():
            model = RandomForestRegressor(n_jobs=4)
            param_grid = {
                'n_estimators': [50, 100],
                'max_depth': [3, 5, 10],
                'random_state': [21]
            }
        elif 'xgboost' in model_name.lower():
            model = XGBRegressor(n_jobs=4)
            param_grid = {
                'n_estimators': [50, 100],
                'max_depth': [3, 5, 8],
                'learning_rate': [0.01, 0.05, 0.1],
                'random_state': [21],
                'objective': ['reg:squarederror']
            }
        elif 'lightgbm' in model_name.lower():
            if LGBMRegressor is None:
                return fallback_val, p_today
            model = LGBMRegressor(n_jobs=-1)
            param_grid = {
                'n_estimators': [50, 100],
                'max_depth': [3, 5, -1],
                'num_leaves': [7, 15, 31],
                'learning_rate': [0.01, 0.05, 0.1],
                'min_child_samples': [2, 5],
                'random_state': [21],
                'verbose': [-1]
            }
        elif 'catboost' in model_name.lower():
            if CatBoostRegressor is None:
                return fallback_val, p_today
            model = CatBoostRegressor(thread_count=-1, verbose=0)
            param_grid = {
                'iterations': [50, 100],
                'depth': [3, 5, 8],
                'learning_rate': [0.01, 0.05, 0.1],
                'random_seed': [21]
            }
        else:
            return fallback_val, p_today

        try:
            # Ищем оптимальные гиперпараметры на последнем окне истории
            grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=2, scoring='neg_mean_absolute_error', n_jobs=4)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            
            # ФОРМИРУЕМ ВЕКТОР "СЕГОДНЯ" ДЛЯ ПРОГНОЗА НА ЗАВТРА
            # Берем самую последнюю строку из доступного очищенного датасета
            last_row = df_feats.iloc[-1]
            
            tomorrow_date = df_feats.index[-1] + timedelta(days=1)
            is_tomorrow_monday = 1 if tomorrow_date.weekday() == 0 else 0
            is_tomorrow_friday = 1 if tomorrow_date.weekday() == 4 else 0

            today_features = {}
            for feature in selected_features:
                if feature == 'lag_1':
                    today_features['lag_1'] = last_row['log_return'] # lag_1 для завтра — это лог-доходность сегодня
                elif feature == 'lag_2':
                    today_features['lag_2'] = last_row['lag_1']     # lag_2 для завтра — это lag_1 сегодняшнего дня
                elif feature == 'geom_hl':
                    today_features['geom_hl'] = last_row['geom_hl']
                elif feature == 'geom_co':
                    today_features['geom_co'] = last_row['geom_co']
                elif feature == 'gold_log_return':
                    today_features['gold_log_return'] = last_row['gold_log_return']
                elif feature == 'dxy_log_return':
                    today_features['dxy_log_return'] = last_row['dxy_log_return']
                elif feature == 'is_monday':
                    today_features['is_monday'] = is_tomorrow_monday
                elif feature == 'is_friday':
                    today_features['is_friday'] = is_tomorrow_friday
                else:
                    today_features[feature] = last_row[feature] if feature in last_row else 0
            
            X_today_vector = pd.DataFrame([today_features])[selected_features].values.reshape(1, -1)
            pred_log_return = best_model.predict(X_today_vector)[0]
            
            return pred_log_return, p_today
        except Exception:
            return fallback_val, p_today

# ==========================================
# ИНТЕРФЕЙС СТРАНИЦЫ
# ==========================================

st.title("🧠 Торговый ассистент")
st.markdown("---")

if 'forex_data' not in st.session_state:
    st.warning("⚠️ В памяти системы нет загруженных данных. Пожалуйста, сначала выберите и загрузите валютную пару")

elif 'global_leaderboard' not in st.session_state or st.session_state['global_leaderboard'].empty:
    st.info("📋 Валютный ряд загружен, но Лидерборд пока пуст")
    st.warning("⚙️ Чтобы активировать Торгового ассистента, перейдите в меню слева, выберите любую модель и запустите её обучение")

else:
    lb_df = st.session_state['global_leaderboard']
    df_raw = st.session_state['forex_data']
    ticker_name = st.session_state['current_ticker']
    
    # Сортируем по возрастанию MAE и берем лидера
    best_config = lb_df.sort_values(by='MAE', ascending=True).iloc[0]
    
    raw_model_name = best_config['модель'] 
    best_window = best_config['окно обучения']
    best_mae = best_config['MAE']
    best_rmse = best_config['RMSE']

    # --- ПАРСИНГ ИМЕНИ МОДЕЛИ И ФИЧ ---
    if "(" in raw_model_name and ")" in raw_model_name:
        best_model_name = raw_model_name.split("(")[0].strip()
        features_raw = raw_model_name.split("(")[1].replace(")", "").strip()
        features_list = [f.strip() for f in features_raw.split(",") if f.strip()]
    else:
        best_model_name = raw_model_name
        features_list = []

    st.markdown(f"### 🎯 Выбор оптимальной архитектуры для **{ticker_name}**")
    st.markdown("""
    Система автоматически проанализировала глобальный Лидерборд и определила конфигурацию модели, 
    которая показала наименьшую ошибку предсказания на исторических данных.
    """)
    
    st.success(f"🏆 Оптимальный выбор: **{best_model_name}**")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Лучшая модель", value=best_model_name)
    with col2:
        st.metric(label="Исторический MAE", value=f"{best_mae:.6f}")
    with col3:
        st.metric(label="Размер окна обучения", value=best_window)
        
    st.markdown("---")
    st.markdown("#### 🛠️ Детали конфигурации")
    
    if features_list:
        formatted_features = ", ".join([f"`{f}`" for f in features_list])
    else:
        formatted_features = "Признаки не требуются (базовая модель)"
    
    st.markdown(f"""
    * **Используемая модель:** {best_model_name}
    * **Валютный актив:** {ticker_name}
    * **Используемый набор признаков:** {formatted_features}
    * **Математический критерий отбора:** Минимизация средней абсолютной ошибки (MAE)
    * **Контрольная метрика квадратичной ошибки (RMSE):** `{best_rmse:.6f}`
    """)
    
    st.info("📌 Данная конфигурация признана целевой. Теперь вы можете запустить инференс для генерации прогноза на следующий торговый день.")

    # --- БЛОК РАСЧЕТА ПРОГНОЗА НА ЗАВТРА ---
    
    if st.button("Рассчитать прогноз на завтра", type="primary"):
        with st.spinner("Генерация финального прогноза..."):
            
            # Вызываем фабрику
            pred_log_return, price_today = predict_tomorrow(df_raw, best_model_name, best_window, features_list)
            
            # Переводим лог-приращение в реальную цену закрытия завтрашнего дня
            predicted_price_tomorrow = price_today * np.exp(pred_log_return)
            
            st.markdown("---")
            st.subheader("Результаты прогноза на завтра")
            
            # Определяем знак и направление сигнала
            if pred_log_return > 0:
                st.success(f"📈 Рекомендуемая стратегическая позиция: **Длинная (Long / Покупка)**")
                st.info(f"Ожидается внутридневной рост актива. Прогноз логарифмической доходности: `{pred_log_return:.6f}`")
            else:
                st.error(f"📉 Рекомендуемая стратегическая позиция: **Короткая (Short / Продажа)**")
                st.info(f"Ожидается внутридневное падение актива. Прогноз логарифмической доходности: `{pred_log_return:.6f}`")
            # Выводим ценовые метрики
            c1, c2 = st.columns(2)
            with c1:
                st.metric(label="Последняя известная цена (Close сегодня)", value=f"{price_today:.4f}")
            with c2:
                st.metric(label="Математическое ожидание цены (Close завтра)", value=f"{predicted_price_tomorrow:.4f}", 
                          delta=f"{predicted_price_tomorrow - price_today:.4f}")