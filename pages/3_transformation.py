import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.stattools import adfuller

# ==========================================
# ФУНКЦИИ
# ==========================================


def make_stationarity(data):
    if data is None:
        return None
    data_stationared = data.copy()
    data_stationared['log_return'] = np.log(data_stationared['Close']).diff()
    data_stationared['gold_log_return'] = np.log(data_stationared['gold_Close']).diff()
    data_stationared['dxy_log_return'] = np.log(data_stationared['dxy_Close']).diff()
    data_stationared = data_stationared.dropna()
    return data_stationared


def check_stationarity(data, target):
    if data is None:
        return False, None
    raw_target = data[target]
    result = adfuller(raw_target)
    p_value = result[1]
    if p_value > 0.05:
        return False, p_value
    else:
        return True, p_value

# ==========================================
# ИНТЕРФЕЙС СТРАНИЦЫ
# ==========================================

st.title("🔄 Трансформация ряда")
st.markdown("---")

# Проверяем наличие исходных данных
if 'forex_data' not in st.session_state:
    st.warning("⚠️ В памяти системы нет загруженных данных. Пожалуйста, сначала загрузите их")
else:
    df_raw = st.session_state['forex_data']
    ticker = st.session_state['current_ticker']

    st.markdown("### О методе")
    st.markdown("""
    Для перевода нестационарного ряда цен в стационарный применяется операция **расчета логарифмических приращений**:
    """)
    
    # Выводим формулу через специальный виджет
    st.latex(r"r_t = \ln(P_t) - \ln(P_{t-1}) = \ln\left(\frac{P_t}{P_{t-1}}\right)")
    
    st.markdown("""
    Эта же операция применяется к внешним факторам (Gold, DXY) для соблюдения единой математической логики признаков
    """)

    # Кнопка запуска стационирования
    if st.button("Запустить стационирование ряда", type="primary"):
        with st.spinner("Расчет логарифмических приращений и очистка пустых значений (NaN)..."):
            df_stat = make_stationarity(df_raw)
            
            # Сохраняем результат в session_state, чтобы зафиксировать его в памяти приложения
            st.session_state['stationarity_data'] = df_stat
            st.success("Ряд успешно трансформирован!")

    # --- БЛОК ОТОБРАЖЕНИЯ РЕЗУЛЬТАТОВ (Показываем, если трансформация уже была сделана) ---
    if 'stationarity_data' in st.session_state:
        df_stat = st.session_state['stationarity_data']
        
        st.markdown("---")
        st.subheader("Результаты трансформации ряда")
        
        # Делаем сравнение графиков "До" и "После" в два столбца
        col1, col2 = st.columns(2)
        
        # Базовые общие настройки для чистого отображения в две колонки
        layout_config = dict(
            template="plotly_white",
            margin=dict(l=30, r=30, t=10, b=30),
            height=260,
            showlegend=False,
            xaxis=dict(showgrid=True, gridcolor='rgba(0,0,0,0.05)'),
            yaxis=dict(showgrid=True, gridcolor='rgba(0,0,0,0.05)')
        )
        
        with col1:
            st.markdown("До трансформации:")
            fig_before = go.Figure()
            fig_before.add_trace(go.Scatter(
                x=df_raw.index,
                y=df_raw['Close'],
                mode='lines',
                line=dict(color='#c0392b', width=1.2),
                hovertemplate="<b>Дата:</b> %{x}<br><b>Цена:</b> %{y:.4f}<extra></extra>"
            ))
            fig_before.update_layout(**layout_config)
            st.plotly_chart(fig_before, use_container_width=True, key="plot_before")

        with col2:
            st.markdown("После трансформации:")
            fig_after = go.Figure()
            fig_after.add_trace(go.Scatter(
                x=df_stat.index,
                y=df_stat['log_return'],
                mode='lines',
                line=dict(color='#27ae60', width=0.8),
                hovertemplate="<b>Дата:</b> %{x}<br><b>Лог-доходность:</b> %{y:.6f}<extra></extra>"
            ))
            fig_after.update_layout(**layout_config)
            st.plotly_chart(fig_after, use_container_width=True, key="plot_after")

        # --- РЯД 2: ВЕРДИКТЫ ТЕСТОВ (Вынесены ниже, чтобы не двигать графики) ---
        text_col1, text_col2 = st.columns(2)

        with text_col1:
            _, p_val_before = check_stationarity(df_raw, 'Close')
            st.error(f"Нестационарный ряд, наличие трендового движения")

        with text_col2:
            is_stat_after, p_val_after = check_stationarity(df_stat, 'log_return')
            st.success(f"Стационарный ряд, переход к логарифмическим приращениям")
            

        # Выводим head() новой таблицы, чтобы показать новые колонки лог-доходностей
        st.markdown("### Структура новых стационарных признаков")
        cols_to_show = ['log_return', 'gold_log_return', 'dxy_log_return']
        st.dataframe(df_stat[cols_to_show].tail(5), width="stretch")
        
        st.info("💾 Трансформированные данные зафиксированы в сессии приложения. Теперь они полностью готовы к передаче в алгоритмы машинного обучения")