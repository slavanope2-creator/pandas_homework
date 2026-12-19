"""Дашборд «Анализ эффективности работы интернет-магазина».

Запуск:  streamlit run app.py
Данные: папка «Исходные файлы» (orders.csv, users.csv, items.csv).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).parent / "Исходные файлы"
DAYS_RU = [
    "Понедельник",
    "Вторник",
    "Среда",
    "Четверг",
    "Пятница",
    "Суббота",
    "Воскресенье",
]

st.set_page_config(page_title="Анализ интернет-магазина", layout="wide")


# ---------------------------------------------------------------- 1. Загрузка
@st.cache_data
def load_data():
    """Загружает три CSV-файла в DataFrame."""
    orders = pd.read_csv(DATA_DIR / "orders.csv")
    users = pd.read_csv(DATA_DIR / "users.csv")
    items = pd.read_csv(DATA_DIR / "items.csv")
    return orders, users, items


# ------------------------------------------------- 2. Объединение и очистка
@st.cache_data
def prepare_data():
    orders, users, items = load_data()

    # Объединяем: заказы + пользователи (по user_id) + товары (по item_id)
    df = orders.merge(users, on="user_id", how="left").merge(
        items, on="item_id", how="left"
    )

    # Отчёт о пропусках до очистки
    missing_before = df.isnull().sum()
    missing_before = missing_before[missing_before > 0]

    # Приведение типов
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df["registration_date"] = pd.to_datetime(df["registration_date"], errors="coerce")
    for col in ["quantity", "price_per_unit", "base_price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Удаляем дубликаты заказов и строки без ключевых данных (дата, количество, цена)
    df = df.drop_duplicates(subset="order_id")
    df = df.dropna(subset=["order_date", "quantity", "price_per_unit"])

    # Нечисловые пропуски заполняем «Unknown»
    for col in [
        "user_name",
        "city",
        "user_segment",
        "item_name",
        "category",
        "supplier",
    ]:
        df[col] = df[col].fillna("Unknown")

    # Выручка по строке заказа
    df["revenue"] = df["quantity"] * df["price_per_unit"]
    df["weekday"] = df["order_date"].dt.dayofweek
    df["date"] = df["order_date"].dt.date
    return df.reset_index(drop=True), missing_before


st.title("Анализ эффективности работы интернет-магазина")
df_all, missing_before = prepare_data()

# ------------------------------------------------------ Фильтры (боковая панель)
st.sidebar.header("Фильтры")
categories = sorted(df_all["category"].unique())
sel_cats = st.sidebar.multiselect("Категория товара", categories, default=categories)
d_min, d_max = df_all["date"].min(), df_all["date"].max()
sel_dates = st.sidebar.date_input(
    "Период", (d_min, d_max), min_value=d_min, max_value=d_max
)
if isinstance(sel_dates, tuple) and len(sel_dates) == 2:
    start, end = sel_dates
else:
    start = end = sel_dates[0] if isinstance(sel_dates, tuple) else sel_dates

df = df_all[
    df_all["category"].isin(sel_cats)
    & (df_all["date"] >= start)
    & (df_all["date"] <= end)
]

if df.empty:
    st.warning("Нет данных для выбранных фильтров.")
    st.stop()

tab_raw, tab_kpi, tab_viz, tab_conc = st.tabs(
    ["Сырые данные", "Ключевые показатели", "Визуализация", "Аналитические выводы"]
)

# ------------------------------------------------------------ 3. Сырые данные
with tab_raw:
    st.subheader("Объединённая таблица (заказы + пользователи + товары)")
    st.dataframe(df.drop(columns=["weekday", "date"]), width="stretch")
    st.caption(f"Строк: {len(df)} из {len(df_all)}")
    with st.expander("Качество данных: пропуски до очистки и типы данных"):
        if missing_before.empty:
            st.write("Пропусков в объединённой таблице не обнаружено.")
        else:
            st.write(missing_before.rename("Пропусков"))
        st.write(df.dtypes.astype(str).rename("Тип"))

# ------------------------------------------------------- 4. Ключевые показатели
total_orders = df["order_id"].nunique()
total_revenue = df["revenue"].sum()
unique_users = df["user_id"].nunique()
avg_check = total_revenue / total_orders

with tab_kpi:
    st.subheader("Ключевые показатели")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Количество заказов", f"{total_orders:,}".replace(",", " "))
    c2.metric("Общая выручка", f"{total_revenue:,.0f} ₽".replace(",", " "))
    c3.metric("Уникальных пользователей", unique_users)
    c4.metric("Средний чек", f"{avg_check:,.0f} ₽".replace(",", " "))

# Агрегаты для графиков и выводов
top_items = (
    df.groupby("item_name")["revenue"].sum().sort_values(ascending=False).head(10)
)
by_cat = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
by_day = df.groupby("weekday")["order_id"].nunique().reindex(range(7), fill_value=0)

# ------------------------------------------------------------- 5. Визуализация
with tab_viz:
    st.subheader("Топ-10 товаров по выручке")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(top_items.index[::-1], top_items.values[::-1], color="#4C78A8")
    ax.set_xlabel("Выручка, ₽")
    st.pyplot(fig)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Выручка по категориям")
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.pie(by_cat.values, labels=by_cat.index, autopct="%1.1f%%", startangle=90)
        ax.axis("equal")
        st.pyplot(fig)
    with col_b:
        st.subheader("Заказы по дням недели")
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.bar([d[:3] for d in DAYS_RU], by_day.values, color="#F58518")
        ax.set_ylabel("Количество заказов")
        st.pyplot(fig)

# ------------------------------------------------------ 6. Аналитические выводы
with tab_conc:
    st.subheader("Аналитические выводы")
    top_cat, top_cat_rev = by_cat.index[0], by_cat.iloc[0]
    top_item, top_item_rev = top_items.index[0], top_items.iloc[0]
    peak_day, peak_n = DAYS_RU[int(by_day.idxmax())], int(by_day.max())
    low_day = DAYS_RU[int(by_day.idxmin())]
    weekend_share = by_day.loc[[5, 6]].sum() / by_day.sum() * 100
    top3_share = top_items.head(3).sum() / total_revenue * 100
    seg_rev = df.groupby("user_segment")["revenue"].sum().sort_values(ascending=False)
    city_rev = df.groupby("city")["revenue"].sum().sort_values(ascending=False)

    def fmt(x):
        return f"{x:,.0f}".replace(",", " ")

    st.markdown(f"""
* **Категория-лидер.** Основная выручка приходится на категорию **«{top_cat}»** —
  {fmt(top_cat_rev)} ₽ ({top_cat_rev / total_revenue * 100:.1f}% от общей выручки).
* **Лидер продаж.** Товар **«{top_item}»** принёс {fmt(top_item_rev)} ₽
  ({top_item_rev / total_revenue * 100:.1f}% выручки); три лучших товара дают {top3_share:.1f}% выручки.
* **День недели.** Пик заказов — **{peak_day.lower()}** ({peak_n} заказов), минимум — {low_day.lower()}.
  На выходные приходится {weekend_share:.1f}% заказов
  ({'выходные — сильнее среднего' if weekend_share > 2 / 7 * 100 else 'будни активнее выходных'}).
* **Средний чек** составляет {fmt(avg_check)} ₽ при {total_orders} заказах от {unique_users} пользователей
  (в среднем {total_orders / unique_users:.1f} заказа на покупателя).
* **Сегменты и география.** Больше всего выручки даёт сегмент **{seg_rev.index[0]}**
  ({seg_rev.iloc[0] / total_revenue * 100:.1f}%), город-лидер — **{city_rev.index[0]}**
  ({city_rev.iloc[0] / total_revenue * 100:.1f}%).

**Рекомендации:** усилить ассортимент и рекламу в категории «{top_cat}», обеспечить запас
товаров-лидеров и планировать акции с учётом пикового дня ({peak_day.lower()}) и слабого дня ({low_day.lower()}).

*Выводы пересчитываются автоматически по выбранным фильтрам.*
""")
