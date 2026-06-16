import streamlit as st
import pandas as pd
import plotly.express as px

# ==========================================
# ФУНКЦИЯ ОТРИСОВКИ ГРАФИКА (PLOTLY)
# ==========================================
def plot_leaderboard_comparison_st(leaderboard_df):
    # Строим интерактивный bar chart, сгруппированный по окнам обучения
    fig = px.bar(
        leaderboard_df,
        x='окно обучения',
        y='MAE',
        color='модель',
        barmode='group',
        text='MAE', # Выводим значения MAE прямо на столбцы
        title='Ошибка MAE моделей прогнозирования в зависимости от длины обучающей выборки',
        labels={
            'окно обучения': 'Длина выборки (Окно)',
            'MAE': 'Средняя абсолютная ошибка (MAE)',
            'модель': 'Модели'
        },
        template='plotly_white'
    )

    # Настройка текстовых меток над столбцами и внешнего вида
    fig.update_traces(
        texttemplate='%{text:.6f}', # Форматирование до 6 знаков после запятой
        textposition='outside',     # Выносим подписи строго наверх
        cliponaxis=False,           # Чтобы подписи не обрезались краем графика
        marker=dict(
            line=dict(color='black', width=0.8) # Аккуратная обводка столбцов
        ),
    )

    # Настройки осей и отступов
    fig.update_layout(
        title=dict(font=dict(size=16, family="sans-serif", color="#2c3e50")),
        xaxis=dict(title=dict(font=dict(size=12)), showgrid=True, gridcolor='rgba(0,0,0,0.05)'),
        yaxis=dict(
            title=dict(font=dict(size=12)), 
            showgrid=True, 
            gridcolor='rgba(0,0,0,0.05)',
            range=[0, leaderboard_df['MAE'].max() * 1.3] # Запас по высоте под подписи
        ),
        margin=dict(l=40, r=40, t=65, b=40),
        height=450,
        legend=dict(
            bordercolor="rgba(0,0,0,0.1)",
            borderwidth=1
        )
    )

    return fig

# ==========================================
# ИНТЕРФЕЙС
# ==========================================
st.title("🏆 Лидерборд моделей")
st.markdown("---")

# Проверяем, есть ли записи в нашей глобальной базе данных сессии
if 'global_leaderboard' not in st.session_state or st.session_state['global_leaderboard'].empty:
    st.warning("📋 В Лидерборде пока пусто. Перейдите в разделы обучения моделей и запустите расчеты")
else:
    lb_df = st.session_state['global_leaderboard']
    df_to_show = st.session_state['forex_data']
    ticker_name = st.session_state['current_ticker']
    
    st.info(f"💾 В памяти системы сохранен ряд: **{ticker_name}** ({len(df_to_show)} строк)")
    
    st.success(f"Конфигураций моделей в базе: {len(lb_df)}")
    
    # График 
    # st.markdown("### 📊 Сравнительный график точности (MAE)")
    fig_lb = plot_leaderboard_comparison_st(lb_df)
    st.plotly_chart(fig_lb, use_container_width=True)
    
    st.markdown("---")
    
    # Рендерим интерактивную текстовую таблицу результатов
    st.markdown("### Сводная таблица метрик")
    
    # Сортируем по MAE (лучшие модели с меньшей ошибкой будут сверху)
    lb_df_sorted = lb_df.sort_values(by='MAE', ascending=True).reset_index(drop=True)
    st.dataframe(lb_df_sorted, width="stretch")
    
    # Кнопка полного сброса экспериментов, если хочется очистить лидерборд
    if st.button("🗑️ Сбросить результаты всех моделей"):
        del st.session_state['global_leaderboard']
        st.rerun()