import streamlit as st
import pandas as pd
import numpy as np
import warnings
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA

# Отключаем ворнинги схождения алгоритмов ARIMA
warnings.filterwarnings("ignore")

# ==========================================
# МОДИФИЦИРОВАННАЯ ФУНКЦИЯ
# ==========================================
def run_arima_forecast_single(data_stationared, window_name, window_size):
    if data_stationared is None:
        return None

    returns_series = data_stationared['log_return']
    test_size = 22
    
    y_true = []
    y_preds = []

    # Запускаем Walk-Forward
    for i in range(test_size):
        test_idx = len(returns_series) - test_size + i
        start_idx = max(0, test_idx - window_size)
        
        train_window = returns_series.iloc[start_idx : test_idx]
        actual_val = returns_series.iloc[test_idx]

        try:
            # order=(1,0,1) на стационарном ряду доходностей работает как ARMA(1,1)
            model = ARIMA(train_window.values, order=(1, 0, 1))
            model_fit = model.fit()
            predicted_val = model_fit.forecast(steps=1)[0]
        except Exception:
            # Фолбэк на наивное значение в случае редких сбоев схождения оптимизатора
            predicted_val = train_window.iloc[-1]

        y_true.append(actual_val)
        y_preds.append(predicted_val)

    mae = mean_absolute_error(y_true, y_preds)
    rmse = np.sqrt(mean_squared_error(y_true, y_preds))

    return {
        'модель': 'ARIMA',
        'окно обучения': window_name,
        'MAE': round(mae, 6),
        'RMSE': round(rmse, 6)
    }

# ==========================================
# ИНТЕРФЕЙС
# ==========================================
st.title("📉 ARIMA")
st.markdown("---")

if 'stationarity_data' not in st.session_state:
    st.warning("⚠️ Данных еще нет или они не прошли стационирование. Сначала выполните загрузку или трансформацию данных")
else:
    df_stat = st.session_state['stationarity_data']
    ticker = st.session_state['current_ticker']
    
    st.info(f"📋 Моделирование для актива: **{ticker}**")

    st.markdown("""
    **ARIMA (Autoregressive Integrated Moving Average)** - классическая модель линейной эконометрики.
    Поскольку мы работаем со стационарным рядом, алгоритм конфигурируется как ARMA (1, 1):
    * **AR(1)** - авторегрессионная часть учитывает зависимость текущей доходности от её вчерашнего значения
    * **MA(1)** - часть скользящего среднего учитывает шоки и ошибки прогноза предыдущего периода
    """)

    # Выбор окна обучения
    window_selection = st.selectbox(
        "Выберите горизонт окна обучения:",
        ["неделя", "месяц", "год"]
    )
    
    windows_dict = {'неделя': 5, 'месяц': 22, 'год': 252}
    selected_size = windows_dict[window_selection]

    if st.button("Запустить обучение", type="primary"):
        # Добавляем спиннер, так как ARIMA фитится дольше, чем наивный прогноз
        with st.spinner(f"Обучение ARIMA для окна **{window_selection}**..."):
            
            res_dict = run_arima_forecast_single(df_stat, window_selection, selected_size)
            
            if res_dict:
                st.success(f"Моделирование завершено успешно для окна **{window_selection}**!")
                
                # Метрики
                m_col1, m_col2 = st.columns(2)
                m_col1.metric("MAE (ARIMA)", f"{res_dict['MAE']:.6f}")
                m_col2.metric("RMSE (ARIMA)", f"{res_dict['RMSE']:.6f}")
                
                # --- ДОБАВЛЕНИЕ В НАКОПИТЕЛЬНЫЙ ЛИДЕРБОРД ---
                if 'global_leaderboard' not in st.session_state:
                    st.session_state['global_leaderboard'] = pd.DataFrame(columns=['модель', 'окно обучения', 'MAE', 'RMSE'])
                
                current_lb = st.session_state['global_leaderboard']
                
                # Проверяем дубликаты именно для пары ARIMA + выбранное окно
                duplicate_check = current_lb[(current_lb['модель'] == res_dict['модель']) & 
                                             (current_lb['окно обучения'] == res_dict['окно обучения'])]
                
                if duplicate_check.empty:
                    new_row = pd.DataFrame([res_dict])
                    st.session_state['global_leaderboard'] = pd.concat([current_lb, new_row], ignore_index=True)
                    st.toast("Результаты отправлены в Лидерборд!", icon="🏆")
                else:
                    current_lb.loc[(current_lb['модель'] == res_dict['модель']) & 
                                   (current_lb['окно обучения'] == res_dict['окно обучения']), ['MAE', 'RMSE']] = [res_dict['MAE'], res_dict['RMSE']]
                    st.session_state['global_leaderboard'] = current_lb
                    st.toast("Показатели модели в Лидерборде обновлены!", icon="🔄")