import streamlit as st

# Глобальные настройки внешнего вида
st.set_page_config(
    page_title="Forex Lab",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

home_page = st.Page("pages/0_home.py", title="Главная", icon="🏠", default=True)
data_selection_page = st.Page("pages/1_data_selection.py", title="Выбор временного ряда", icon="🗂️")
stationarity_page = st.Page("pages/2_stationarity_test.py", title="Тест на стационарность", icon="📊")
transformation_page = st.Page("pages/3_transformation.py", title="Трансформация ряда", icon="🔄")

naive_page = st.Page("pages/4_naive_forecast.py", title="Наивный прогноз", icon="🌱")
arima_page = st.Page("pages/5_arima_forecast.py", title="ARIMA", icon="📉")
rf_page = st.Page("pages/6_random_forest.py", title="Random forest (случайный Лес)", icon="🌲")
xgb_page = st.Page("pages/7_xgboost.py", title="XGBoost (градиентный бустинг)", icon="🚀")
lgbm_page = st.Page("pages/8_lightgbm.py", title="LightGBM (градиентный бустинг)", icon="💡")
catboost_page = st.Page("pages/9_catboost.py", title="CatBoost (градиентный бустинг)", icon="🐾")
leaderboard_page = st.Page("pages/10_leaderboard.py", title="Лидерборд моделей", icon="🏆")
assistant_page = st.Page("pages/11_assistant.py", title="Торговый ассистент", icon="🧠")

# Собираем меню в сайдбаре
pg = st.navigation({
    "Проект": [home_page],
    "Лаборатория": [data_selection_page, stationarity_page, transformation_page],
    "Обучение: Статические методы": [naive_page, arima_page],
    "Обучение: Ансамблевые методы": [rf_page, xgb_page, lgbm_page, catboost_page],
    "Аналитика": [leaderboard_page, assistant_page]
})

# Запускаем навигацию
pg.run()