import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.stattools import adfuller

# ==========================================
# ФУНКЦИЯ ТЕСТА
# ==========================================
def check_stationarity(data, target):
    if data is None:
        return None, None

    raw_target = data[target]
    
    # adfuller возвращает кортеж, где [0] - adf статистика, [1] - p-value
    result = adfuller(raw_target)
    p_value = result[1]

    if p_value > 0.05:
        return False, p_value
    else:
        return True, p_value

# ==========================================
# ИНТЕРФЕЙС СТРАНИЦЫ
# ==========================================

st.title("📊 Тест на стационарность")
st.markdown("---")

# Проверяем, есть ли данные в памяти приложения
if 'forex_data' not in st.session_state:
    st.warning("⚠️ В памяти системы нет загруженных данных. Пожалуйста, сначала загрузите их.")
else:
    ticker = st.session_state['current_ticker']
    raw_df = st.session_state['forex_data']
    st.info(f"💾 В памяти системы сохранен ряд: **{ticker}** ({len(raw_df)} строк)")

    st.markdown("### Визуальный анализ ряда")

    # Переключаем логику отображения в зависимости от того, трансформирован ли ряд
    if 'stationarity_data' in st.session_state:
        df = st.session_state['stationarity_data']
        y_col = 'log_return'
        # title_text = f"Стационированный ряд лог-доходностей ({ticker})"
        y_label = "Логарифм цены"
        line_color = "#0080ff"  
    else:
        df = st.session_state['forex_data']
        y_col = 'Close'
        # title_text = f"Исходные котировки цены Close ({ticker})"
        y_label = "Абсолютная цена"
        line_color = "#2c3e50"

    # --- ИНТЕРАКТИВНЫЙ ГРАФИК PLOTLY ---
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, 
        y=df[y_col], 
        mode='lines',
        name=y_label,
        line=dict(color=line_color, width=1.5),
        hovertemplate="<b>Дата:</b> %{x}<br><b>Значение:</b> %{y:.6f}<extra></extra>"
    ))

    fig.update_layout(
        # title=dict(font=dict(size=16)),
        xaxis_title="Дата",
        yaxis_title=y_label,
        template="plotly_white",
        margin=dict(l=40, r=40, t=40, b=40),
        height=400,
        hovermode="x unified",
        xaxis=dict(
            showgrid=True, gridcolor='rgba(0,0,0,0.05)',
            rangeslider=dict(visible=True) 
        ),
        yaxis=dict(showgrid=True, gridcolor='rgba(0,0,0,0.05)')
    )
    
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("### Расширенный тест Дики-Фуллера (ADF)")
    st.markdown("""
    Тест находит порог значимости (p-value) временного ряда и оценивает его **стационарность**. 
    Стационарность означает, что математическое ожидание, дисперсия и автокорреляция ряда **постоянны во времени**
    Это критически важное требование: на нестационарных рядах нельзя обучать модели прогнозирования
    """)

    # Кнопка запуска математического теста
    if st.button("Запустить статистический тест", type="primary"):
        with st.spinner("Вычисление критических значений и p-value..."):
            if 'stationarity_data' in st.session_state:
                is_stationary, p_val = check_stationarity(df, 'log_return')
            else:
                is_stationary, p_val = check_stationarity(df, 'Close')
        
        # Интерактивный понятный вывод
        if is_stationary:
            st.success(f"Ряд стационарен! (p-value = {p_val:.5f} < 0.05)")
            st.markdown(f"""
            > **Справка:** Полученное значение p-value находится ниже критического порога в 0.05. 
            Данный ряд валютных данных для **{ticker}** полностью готов 
            к моделированию. Построение прогнозов корректно
            """)
        else:
            st.error(f"Ряд нестационарен! (p-value = {p_val:.5f} > 0.05)")
            st.markdown(f"""
            > **Справка:** Значение p-value превышает порог значимости 0.05. 
            В ряду присутствует сильная стохастическая структура тренда. Использовать эти данные в текущем сыром виде 
            категорически **запрещено**
            
            👉 **Что делать:** Перейдите в раздел меню **`Трансформация ряда`** и примените операцию перехода к логарифмическим доходностям
            """)