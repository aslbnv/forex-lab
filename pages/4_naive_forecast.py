import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==========================================
# МОДИФИЦИРОВАННАЯ ФУНКЦИЯ
# ==========================================
def run_naive_forecast_single(data_stationared, window_name, window_size):
    if data_stationared is None:
        return None

    returns_series = data_stationared['log_return']
    test_size = 22
    
    y_true = []
    y_preds = []

    # Идем по тестовой выборке (Walk-Forward Validation на 22 дня)
    for i in range(test_size):
        test_idx = len(returns_series) - test_size + i
        start_idx = max(0, test_idx - window_size)
        
        train_window = returns_series.iloc[start_idx : test_idx]
        
        actual_val = returns_series.iloc[test_idx]
        predicted_val = train_window.iloc[-1] # Наивный прогноз: берем последнее известное значение

        y_true.append(actual_val)
        y_preds.append(predicted_val)

    mae = mean_absolute_error(y_true, y_preds)
    rmse = np.sqrt(mean_squared_error(y_true, y_preds))

    # Возвращаем одну строчку в формате словаря
    return {
        'модель': 'naive forecast',
        'окно обучения': window_name,
        'MAE': round(mae, 6),
        'RMSE': round(rmse, 6)
    }

# ==========================================
# ИНТЕРФЕЙС
# ==========================================
st.title("🌱 Наивный прогноз")
st.markdown("---")

if 'stationarity_data' not in st.session_state:
    st.warning("⚠️ Данных еще нет или они не прошли стационирование. Сначала выполните загрузку или трансформацию данных")
else:
    df_stat = st.session_state['stationarity_data']
    ticker = st.session_state['current_ticker']
    
    st.info(f"📋 Моделирование для актива: **{ticker}**")

    st.markdown("""
    **Наивный прогноз (Naive Forecast)** предполагает, что значение доходности в следующий торговый день будет в точности равно значению в предыдущий день

    > Любая ML-модель обязана торговать точнее наивного прогноза, иначе она бесполезна
    """)

    # Настройка интерактива: выбор окна обучения пользователем
    window_selection = st.selectbox(
        "Выберите горизонт окна обучения:",
        ["неделя", "месяц", "год"]
    )
    
    # Маппинг текстовых названий в реальное количество дней
    windows_dict = {'неделя': 5, 'месяц': 22, 'год': 252}
    selected_size = windows_dict[window_selection]

    if st.button("Запустить обучение", type="primary"):
        with st.spinner(f"Расчет скользящего окна для горизонта '{window_selection}'..."):
            
            # Получаем результат для ОДНОЙ выбранной конфигурации
            res_dict = run_naive_forecast_single(df_stat, window_selection, selected_size)
            
            if res_dict:
                st.success(f"Моделирование завершено успешно для окна **{window_selection}**!")
                
                # Выводим метрики текущего запуска в красивом формате
                m_col1, m_col2 = st.columns(2)
                m_col1.metric("MAE (Средняя абсолютная ошибка)", f"{res_dict['MAE']:.6f}")
                m_col2.metric("RMSE (Корень из среднеквадратичной ошибки)", f"{res_dict['RMSE']:.6f}")
                
                # --- ИНТЕГРАЦИЯ В НАКОПИТЕЛЬНЫЙ ЛИДЕРБОРД ---
                # Инициализируем пустой DataFrame в сессии, если его там еще нет
                if 'global_leaderboard' not in st.session_state:
                    st.session_state['global_leaderboard'] = pd.DataFrame(columns=['модель', 'окно обучения', 'MAE', 'RMSE'])
                
                # Извлекаем текущий лидерборд
                current_lb = st.session_state['global_leaderboard']
                
                # Проверяем, нет ли уже точно такой же модели с таким же окном (чтобы не дублировать строчки при повторном клике)
                duplicate_check = current_lb[(current_lb['модель'] == res_dict['модель']) & 
                                             (current_lb['окно обучения'] == res_dict['окно обучения'])]
                
                if duplicate_check.empty:
                    # Если такой конфигурации еще нет — добавляем новую строчку
                    new_row = pd.DataFrame([res_dict])
                    st.session_state['global_leaderboard'] = pd.concat([current_lb, new_row], ignore_index=True)
                    st.toast("Результаты отправлены в Лидерборд!", icon="🏆")
                else:
                    # Если есть — просто обновляем её значения на свежие
                    current_lb.loc[(current_lb['модель'] == res_dict['модель']) & 
                                   (current_lb['окно обучения'] == res_dict['окно обучения']), ['MAE', 'RMSE']] = [res_dict['MAE'], res_dict['RMSE']]
                    st.session_state['global_leaderboard'] = current_lb
                    st.toast("Показатели модели в Лидерборде обновлены!", icon="🔄")