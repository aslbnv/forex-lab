import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf

# ==========================================
# ФУНКЦИИ
# ==========================================

def get_ticker(base, quote):
    base = base.upper().strip()
    quote = quote.upper().strip()

    if base == quote or not base or not quote:
        return None

    ticker = f"{base}{quote}"
    return ticker

def is_ticker_exist(ticker):
    if not ticker:
        return False
    try:
        search = yf.Search(ticker)
        if not search.quotes:
            return False
        return search.quotes[0].get('isYahooFinance', False)
    except Exception:
        # Защита на случай сетевых сбоев yfinance
        return False

# Добавляем кэширование, чтобы при переключении страниц данные не скачивались заново
@st.cache_data(show_spinner="Загрузка данных с Yahoo Finance (включая Gold и DXY)...")
def load_data(ticker, exist):
    if not exist:
        return None

    try:
        # Загрузка основного тикера форекса
        data = yf.download(ticker+"=X", period="1y", interval="1d", auto_adjust=False, progress=False)
        if data.empty:
            return None

        df = pd.DataFrame(data, index=data.index)
        df.columns = df.columns.get_level_values(0)
        df = df[['Open', 'High', 'Low', 'Close']]

        # Загрузка внешних индикаторов
        gold = yf.download("GC=F", period="1y", interval="1d", auto_adjust=False, progress=False)
        dxy = yf.download("DX-Y.NYB", period="1y", interval="1d", auto_adjust=False, progress=False)

        # Интеграция индикаторов в основной датасет
        df['gold_Close'] = gold['Close']
        df['dxy_Close'] = dxy['Close']

        # Обработка пропусков
        df = df.ffill().bfill()
        df = df.dropna()

        # Проверка на минимальный размер выборки для Walk-Forward (1 год ~ 252 торговых дня)
        if len(df) < 252:
            st.warning(f"Предупреждение: Длина ряда ({len(df)} дней) меньше требуемых 252 дней для полноценного анализа.")
            return None

        return df
    except Exception as e:
        st.error(f"Ошибка при обработке данных: {e}")
        return None

# ==========================================
# ИНТЕРФЕЙС СТРАНИЦЫ
# ==========================================

st.title("🗂️ Выбор временного ряда")
st.markdown("---")

st.markdown("Введите международные трехзначные коды валют для формирования валютной пары")

# Текстовые поля в два столбца
col1, col2 = st.columns(2)

with col1:
    base_currency = st.text_input("Базовая валюта:", value="EUR", max_chars=3)
    st.caption("Пример: EUR, GBP, SEK")

with col2:
    quote_currency = st.text_input("Валюта котировки:", value="USD", max_chars=3)
    st.caption("Пример: USD, JPY, NOK")

# Кнопка запуска пайплайна (она ТОЛЬКО качает и сохраняет данные)
if st.button("Проверить и загрузить данные", type="primary"):
    ticker = get_ticker(base_currency, quote_currency)
    old_ticker = st.session_state.get('current_ticker', None)
    requested_ticker = f"{base_currency}/{quote_currency}"
    if ticker is None:
        st.error("Ошибка: Валюты не могут быть одинаковыми или поля оставлены пустыми.")
    elif requested_ticker == old_ticker:
        st.warning(f"Вы уже работаете с парой {requested_ticker}! Повторная загрузка не требуется")
    else:
        with st.spinner("Проверка существования тикера на серверах Yahoo Finance..."):
            exist = is_ticker_exist(ticker)
        
        if not exist:
            st.error(f"❌ Тикер '{ticker}=X' не найден.")
            if 'forex_data' in st.session_state:
                del st.session_state['forex_data']
                del st.session_state['current_ticker']
        else:
            df_loaded = load_data(ticker, exist)
            if df_loaded is not None:
                # СОХРАНЯЕМ ДАННЫЕ В СЕССИЮ
                st.session_state.clear()
                st.session_state['forex_data'] = df_loaded
                st.session_state['current_ticker'] = f"{base_currency}/{quote_currency}"
                st.rerun() # Заставляем Streamlit мгновенно перерисовать страницу с новыми данными
            else:
                st.error("Не удалось сформировать полный датасет.")

# --- БЛОК ОТОБРАЖЕНИЯ РЕЗУЛЬТАТОВ (Вынесен из-под кнопки) ---
st.markdown("---")
if 'forex_data' in st.session_state:
    df_to_show = st.session_state['forex_data']
    ticker_name = st.session_state['current_ticker']
    
    st.info(f"💾 В памяти системы сохранен ряд: **{ticker_name}** ({len(df_to_show)} строк)")
    
    # Теперь таблицы будут на месте ВСЕГДА, пока данные есть в сессии
    st.markdown("### Первые 5 строк сформированного датасета")
    st.dataframe(df_to_show.head(5), width="stretch")
    
    st.markdown("### Последние 5 строк сформированного датасета")
    st.dataframe(df_to_show.tail(5), width="stretch")
else:
    st.warning("⚠️ В памяти приложения сейчас нет загруженных данных. Пожалуйста, введите валюты и нажмите кнопку выше.")