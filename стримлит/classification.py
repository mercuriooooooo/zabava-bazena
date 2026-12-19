import os
import pickle
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

try:
    import tensorflow as tf
except ImportError:
    tf = None

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

# ==============================================================================
# КОНФИГУРАЦИЯ ШАБЛОНА (ИЗМЕНИТЕ ПОД ВАШ ПРОЕКТ)
# ==============================================================================
APP_TITLE = "Дашборд ML: Задача классификации"
DATA_FILE = "processed_data.csv"          # Путь к CSV-файлу с данными (относительно скрипта)
TARGET_COL = "target"                     # Название столбца с целевой переменной
SCALER_FILE = "scaler_clf.pkl"            # Путь к скалеру (или None, если модель уже в Pipeline)

# Названия классов (соответствие числовых меток текстовым)
CLASS_LABELS = {
    0: "Класс 0 (Отрицательный)",
    1: "Класс 1 (Положительный)",
}

# Список признаков для инференса: {название_столбца: значение_по_умолчанию}
# Для бинарных/целочисленных признаков указывайте int, для вещественных — float
FEATURE_CONFIG = {
    "feature_1": 0.0,
    "feature_2": 0.0,
    "feature_3": 0.0,
    "feature_4": 0,
    "feature_5": 1,
}

# Словарь моделей: {отображаемое_название: имя_файла_модели}
# Поддерживаются форматы: .pkl, .joblib, .cbm (CatBoost), .keras (TensorFlow)
MODEL_MAPPING = {
    "ML1: Логистическая регрессия": "ml1_logreg.pkl",
    "ML2: Случайный лес (Random Forest)": "ml2_rf.pkl",
    "ML3: CatBoost": "ml3_catboost_clf.cbm",
    "ML4: LightGBM / XGBoost": "ml4_boosting_clf.pkl",
    "ML5: Стэкинг (Stacking)": "ml5_stacking_clf.pkl",
    "ML6: Глубокая нейросеть": "ml6_nn_clf.keras",
}

# Описание датасета (заполните под вашу предметную область)
DATASET_TITLE = "Название вашего набора данных (Классификация)"
DOMAIN_DESCRIPTION = """
**Предметная область:** укажите вашу предметную область (например, финтех, медицина, маркетинг).  
**Цель задачи:** описать, какие классы необходимо различать и какую практическую пользу приносит модель.
"""
FEATURES_DESCRIPTION = """
* **`feature_1`** (float) — описание первого признака.
* **`feature_2`** (float) — описание второго признака.
* **`feature_3`** (float) — описание третьего признака.
* **`feature_4`** (int / binary) — описание четвертого признака.
* **`feature_5`** (int / binary) — описание пятого признака.
* **`target`** (int) — целевая переменная (метка класса).
"""
PREPROCESSING_NOTES = """
* **Пропуски:** опишите, как были обработаны пропущенные значения (медиана, мода, удаление).
* **Выбросы:** укажите метод обработки выбросов (IQR-клиппинг, квантили, Isolation Forest).
* **Дисбаланс классов:** отметьте, применялись ли стратификация, взвешивание классов или SMOTE.
* **Масштабирование:** укажите, использовался ли `StandardScaler` / `RobustScaler`.
"""

# ==============================================================================
# НАСТРОЙКА СТРАНИЦЫ И НАВИГАЦИЯ
# ==============================================================================
st.set_page_config(
    page_title=APP_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.sidebar.title("Навигация")
page = st.sidebar.radio(
    "Перейти к странице:",
    ["О наборе данных", "Визуализация (EDA)", "Инференс (Прогноз)"],
)


# ==============================================================================
# ЗАГРУЗКА ДАННЫХ, МОДЕЛЕЙ И СКАЛЕРА
# ==============================================================================
@st.cache_data
def load_dataset(file_name):
    full_path = os.path.join(BASE_DIR, file_name)
    if not os.path.exists(full_path):
        return None
    try:
        return pd.read_csv(full_path)
    except Exception as e:
        st.warning(f"Не удалось считать CSV-файл '{file_name}': {e}")
        return None


@st.cache_resource
def load_scaler(file_name):
    if not file_name:
        return None
    full_path = os.path.join(BASE_DIR, file_name)
    if not os.path.exists(full_path):
        return None
    try:
        if file_name.endswith(".joblib"):
            return joblib.load(full_path)
        with open(full_path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        st.warning(f"Ошибка загрузки скалера '{file_name}': {e}")
        return None


@st.cache_resource
def load_model(model_key):
    file_name = MODEL_MAPPING.get(model_key)
    if not file_name:
        return None

    full_path = os.path.join(BASE_DIR, file_name)
    if not os.path.exists(full_path):
        return None

    try:
        if file_name.endswith(".cbm"):
            if CatBoostClassifier is None:
                st.error("Библиотека catboost не установлена.")
                return None
            model = CatBoostClassifier()
            model.load_model(full_path)
            return model
        elif file_name.endswith(".keras"):
            if tf is None:
                st.error("Библиотека tensorflow не установлена.")
                return None
            return tf.keras.models.load_model(full_path)
        elif file_name.endswith(".joblib"):
            artifact = joblib.load(full_path)
            return artifact["pipeline"] if isinstance(artifact, dict) and "pipeline" in artifact else artifact
        else:
            with open(full_path, "rb") as f:
                return pickle.load(f)
    except Exception as e:
        st.error(f"Ошибка при загрузке модели '{file_name}': {e}")
        return None


def predict_classes_and_proba(model, X_input):
    """Универсальный инференс для sklearn, CatBoost и Keras."""
    raw_preds = model.predict(X_input)
    proba = None

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_input)
        classes = np.argmax(proba, axis=1)
    else:
        raw_preds = np.asarray(raw_preds)
        if raw_preds.ndim > 1 and raw_preds.shape[1] > 1:
            proba = raw_preds
            classes = np.argmax(raw_preds, axis=1)
        else:
            flat = raw_preds.flatten()
            if np.issubdtype(flat.dtype, np.floating):
                proba = np.column_stack([1 - flat, flat])
                classes = (flat > 0.5).astype(int)
            else:
                classes = flat.astype(int)

    return classes, proba


# ==============================================================================
# СТРАНИЦА 1: О НАБОРЕ ДАННЫХ
# ==============================================================================
if page == "О наборе данных":
    st.title("Системное описание исследуемого набора данных")
    st.markdown("---")

    st.header(DATASET_TITLE)

    st.subheader("Описание предметной области")
    st.markdown(DOMAIN_DESCRIPTION)

    st.subheader("Описание признакового пространства")
    st.markdown(FEATURES_DESCRIPTION)

    st.subheader("Особенности предобработки данных и EDA")
    st.markdown(PREPROCESSING_NOTES)

    df = load_dataset(DATA_FILE)
    if df is not None:
        st.markdown("---")
        st.subheader("Предпросмотр данных")
        c1, c2, c3 = st.columns(3)
        c1.metric("Строк", f"{df.shape[0]:,}")
        c2.metric("Столбцов", df.shape[1])
        c3.metric("Пропусков", int(df.isnull().sum().sum()))
        st.dataframe(df.head(10), use_container_width=True)


# ==============================================================================
# СТРАНИЦА 2: ВИЗУАЛИЗАЦИЯ (EDA)
# ==============================================================================
elif page == "Визуализация (EDA)":
    st.title("Разведочный анализ данных (Классификация)")
    st.write("Визуализация распределений, баланса классов и взаимосвязей признаков.")

    df = load_dataset(DATA_FILE)
    if df is None:
        st.warning(f"Файл '{DATA_FILE}' не найден в папке приложения. Загрузите CSV для анализа:")
        uploaded_eda = st.file_uploader("Выберите CSV-файл для EDA", type="csv")
        if uploaded_eda is not None:
            df = pd.read_csv(uploaded_eda)

    if df is not None:
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != TARGET_COL]
        has_target = TARGET_COL in df.columns

        if not numeric_cols:
            st.error("В датасете не найдено числовых признаков для построения графиков.")
        else:
            # Интерактивный выбор признаков для графиков
            with st.expander("Настройка отображаемых признаков", expanded=False):
                hist_col = st.selectbox("Признак для гистограммы:", numeric_cols, index=0)
                scatter_x = st.selectbox("Scatter Plot — ось X:", numeric_cols, index=0)
                scatter_y = st.selectbox(
                    "Scatter Plot — ось Y:",
                    numeric_cols,
                    index=min(1, len(numeric_cols) - 1),
                )
                box_col = st.selectbox("Признак для Boxplot:", numeric_cols, index=0)

            col1, col2 = st.columns(2)

            with col1:
                st.subheader(f"1. Распределение признака '{hist_col}'")
                fig1, ax1 = plt.subplots()
                sns.histplot(
                    data=df,
                    x=hist_col,
                    hue=TARGET_COL if has_target else None,
                    kde=True,
                    ax=ax1,
                    palette="muted" if has_target else None,
                )
                st.pyplot(fig1)

                st.subheader("2. Тепловая карта корреляций")
                fig2, ax2 = plt.subplots(figsize=(8, 6))
                corr = df.select_dtypes(include=[np.number]).corr()
                sns.heatmap(corr, annot=True, cmap="Purples", fmt=".2f", ax=ax2)
                st.pyplot(fig2)

            with col2:
                st.subheader(f"3. Диаграмма рассеяния ({scatter_x} vs {scatter_y})")
                fig3, ax3 = plt.subplots()
                sns.scatterplot(
                    data=df,
                    x=scatter_x,
                    y=scatter_y,
                    hue=TARGET_COL if has_target else None,
                    palette="pastel" if has_target else None,
                    ax=ax3,
                )
                st.pyplot(fig3)

                st.subheader(f"4. Boxplot '{box_col}' по классам")
                fig4, ax4 = plt.subplots()
                if has_target:
                    sns.boxplot(data=df, x=TARGET_COL, y=box_col, palette="cubehelix", ax=ax4)
                else:
                    sns.boxplot(data=df, y=box_col, color="skyblue", ax=ax4)
                st.pyplot(fig4)

            if has_target:
                st.markdown("---")
                st.subheader(f"5. Баланс классов целевой переменной '{TARGET_COL}'")
                fig5, ax5 = plt.subplots(figsize=(8, 4))
                sns.countplot(data=df, x=TARGET_COL, palette="viridis", ax=ax5)
                for p in ax5.patches:
                    h = p.get_height()
                    ax5.annotate(
                        f"{int(h)} ({h / len(df) * 100:.1f}%)",
                        (p.get_x() + p.get_width() / 2.0, h),
                        ha="center",
                        va="bottom",
                    )
                st.pyplot(fig5)


# ==============================================================================
# СТРАНИЦА 3: ИНФЕРЕНС (ПРОГНОЗ)
# ==============================================================================
elif page == "Инференс (Прогноз)":
    st.title("Инференс моделей классификации")

    model_choice = st.selectbox(
        "Выберите модель для прогнозирования:",
        list(MODEL_MAPPING.keys()),
    )

    target_columns = list(FEATURE_CONFIG.keys())
    scaler_transformer = load_scaler(SCALER_FILE)

    st.markdown("---")
    st.subheader("Вариант 1: Пакетный прогноз по CSV-файлу")
    uploaded_file = st.file_uploader("Выберите файл *.csv", type="csv")

    if uploaded_file is not None:
        input_df = pd.read_csv(uploaded_file)
        st.write("Фрагмент загруженного файла:")
        st.dataframe(input_df.head(), use_container_width=True)

        if st.button("Выполнить пакетный прогноз"):
            model = load_model(model_choice)
            if model is not None:
                try:
                    missing_cols = [c for c in target_columns if c not in input_df.columns]
                    if missing_cols:
                        raise KeyError(f"Отсутствуют столбцы: {missing_cols}")

                    X_batch = input_df[target_columns]
                    X_prepared = scaler_transformer.transform(X_batch) if scaler_transformer is not None else X_batch

                    classes, proba = predict_classes_and_proba(model, X_prepared)
                    result_df = input_df.copy()
                    result_df["Прогноз_класс"] = classes
                    result_df["Прогноз_метка"] = [CLASS_LABELS.get(int(c), str(c)) for c in classes]
                    if proba is not None and proba.shape[1] == 2:
                        result_df["Вероятность_класса_1"] = np.round(proba[:, 1], 4)

                    st.success("Пакетный прогноз успешно выполнен!")
                    st.dataframe(result_df, use_container_width=True)

                    csv_bytes = result_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Скачать результаты в CSV",
                        data=csv_bytes,
                        file_name="classification_predictions.csv",
                        mime="text/csv",
                    )
                except Exception as e:
                    st.error(f"Ошибка при выполнении прогноза: {e}")
                    st.info("Ожидаемые столбцы: " + ", ".join(target_columns))
            else:
                st.warning(f"Файл модели '{MODEL_MAPPING[model_choice]}' не найден в папке приложения.")

    st.markdown("---")
    st.subheader("Вариант 2: Ручной ввод признаков для единичного прогноза")

    with st.form("classification_input_form"):
        st.write("Укажите параметры объекта:")
        raw_features = []
        cols = st.columns(2)

        for idx, (feat_name, default_val) in enumerate(FEATURE_CONFIG.items()):
            with cols[idx % 2]:
                if isinstance(default_val, int):
                    val = st.number_input(f"{feat_name}:", value=default_val, step=1)
                else:
                    val = st.number_input(f"{feat_name}:", value=float(default_val), format="%.4f")
                raw_features.append(val)

        submitted = st.form_submit_button("Рассчитать прогноз")

        if submitted:
            model = load_model(model_choice)
            st.markdown("### Результат инференса:")

            features_df = pd.DataFrame([raw_features], columns=target_columns)

            if model is not None:
                try:
                    X_prepared = (
                        scaler_transformer.transform(features_df)
                        if scaler_transformer is not None
                        else features_df
                    )
                    classes, proba = predict_classes_and_proba(model, X_prepared)
                    pred_class = int(classes[0])
                    label = CLASS_LABELS.get(pred_class, f"Класс {pred_class}")

                    m1, m2 = st.columns(2)
                    m1.metric(label="Предсказанный класс", value=label)
                    if proba is not None:
                        conf = float(np.max(proba[0])) * 100
                        m2.metric(label="Уверенность модели", value=f"{conf:.2f}%")
                except Exception as e:
                    st.error(f"Ошибка при обработке признаков или инференсе: {e}")
            else:
                st.warning(
                    f"Файл модели '{MODEL_MAPPING[model_choice]}' не найден. "
                    "Поместите обученную модель рядом со скриптом."
                )
