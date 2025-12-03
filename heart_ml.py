# heart_ml_app.py
"""
Heart Disease – ML Demo

Piccola applicazione Streamlit che:
- carica un dataset pubblico su malattia cardiaca
- allena un modello binario (malattia sì/no)
- mostra alcune metriche di performance
- permette di fare una previsione per un singolo paziente
"""
import streamlit as st
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# *PAGE CONFIG 
st.set_page_config(page_title="Heart Disease – ML Demo", layout="wide", page_icon="❤️")

# *VARS  -----------------------------------------------------------
# Data path
DATA_PATH = Path("data/health/heart.csv")

# Cols selezionate come feature
FEATURE_COLS = ["age", "trestbps", "chol", "thalch", "oldpeak"]

# Etichette leggibili in italiano per l'UI
FEATURE_LABELS = {
    "age": "Età (anni)",
    "trestbps": "Pressione a riposo (mm Hg)",
    "chol": "Colesterolo (mg/dl)",
    "thalch": "Freq. cardiaca max (bpm)",
    "oldpeak": "Depressione ST (oldpeak)",
}
TARGET_LABEL = "Presenza di malattia (target)"

# *UTILS -----------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    """Legge il csv e crea la colonna target binaria."""
    df = pd.read_csv(DATA_PATH)

    # num: 0 = sano, 1–4 = malattia
    df["target"] = (df["num"] > 0).astype(int)

    cols = FEATURE_COLS + ["target"]
    return df[cols]


@st.cache_resource
def train_model(df: pd.DataFrame, max_depth: int = None, min_samples_leaf: int = 1):
    """
    Allena un RandomForest e calcola:
    - accuracy su train e test
    - baseline (classe più frequente)
    - importanza delle feature
    """
    X = df[FEATURE_COLS]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        max_depth=(None if max_depth is None else int(max_depth)),
        min_samples_leaf=int(min_samples_leaf),
    )
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test = accuracy_score(y_test, y_pred_test)

    # baseline: predire sempre la classe più frequente
    majority_class = int(y_test.value_counts().idxmax())
    baseline_pred = [majority_class] * len(y_test)
    baseline_acc = accuracy_score(y_test, baseline_pred) # calcola acc se y_pred fosse sempre 1 = malato contro y_true

    metrics = {
        "acc_train": acc_train,
        "acc_test": acc_test,
        "baseline_acc": baseline_acc,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    # importanza delle feature
    fi = pd.Series(
        model.feature_importances_,
        index=[FEATURE_LABELS[c] for c in FEATURE_COLS],
    ).sort_values(ascending=True)

    return model, metrics, fi


######################################################################
# ------------------------------ ST APP ---------------------------- #
######################################################################

df = load_data()

st.title("❤️ Heart Disease – ML Demo")
st.caption(
    "Esempio didattico: modello binario (malattia sì/no) su 5 feature "
    "numeriche. Non è uno strumento medico reale."
)

# ---------------- Sidebar: hyperparameters ------------------
st.sidebar.header("Iperparametri modello")
# max_depth: allow user to choose 1..20 or 0 meaning None
max_depth_slider = st.sidebar.slider(
    "Max depth (imposta 0 per nessun limite)", min_value=0, max_value=20, value=5
)
max_depth_param = None if max_depth_slider == 0 else max_depth_slider

min_samples_leaf_param = st.sidebar.slider(
    "Min samples leaf", min_value=1, max_value=10, value=1
)

# *PANORAMICA --------------------------------------------------------
#Aggiungi sotto panoramica un select box su FEATURE_COLS e due plot uno accanto all'altro:
# Un istogramma che mostri la distribuzione della variabile selezionata
# un violin plot sani vs malati della variabile selezionata
# una tabella con statistiche descrittive (describe()) della variabile selezionata


st.subheader("🔍 Panoramica del dataset")

col_a, col_b, col_c = st.columns(3)

n_patients = len(df)
positive_rate = df["target"].mean()

col_a.metric("Numero pazienti", n_patients)
col_b.metric("Con malattia (%)", f"{positive_rate:.1%}")
col_c.metric(
    "Sani vs malati",
    f"{(1 - positive_rate):.1%} sani / {positive_rate:.1%} malati",
)

with st.expander("Mostra prime righe del dataset"):
    st.dataframe(df.head())

# selectbox per scegliere la feature da visualizzare
selected_feature = st.selectbox(
    "Seleziona una variabile da esplorare",
    FEATURE_COLS,
    format_func=lambda x: FEATURE_LABELS[x],
)

# plot istogramma e violin plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

# istogramma
sns.histplot(df[selected_feature], bins=20, kde=True, ax=ax1)
ax1.set_title(f"Distribuzione di {FEATURE_LABELS[selected_feature]}")

# violin plot
sns.violinplot(x="target", y=selected_feature, data=df, ax=ax2)
ax2.set_xticklabels(["Sano", "Malato"])
ax2.set_title(f"{FEATURE_LABELS[selected_feature]}: sani vs malati")
st.pyplot(fig)

# * RF PERFORMANCE ---------------------------------------------------

# Alleniamo il modello usando i parametri scelti in sidebar
model, metrics, feature_importances = train_model(
    df, max_depth=max_depth_param, min_samples_leaf=min_samples_leaf_param
)

st.subheader("📏 Performance del modello")

col1, col2, col3 = st.columns(3)
col1.metric("Accuracy su train", f"{metrics['acc_train']:.2%}")
col2.metric("Accuracy su test", f"{metrics['acc_test']:.2%}")
gap = metrics['acc_train'] - metrics['acc_test']
col3.metric("Gap (train - test)", f"{gap:.2%}")

st.markdown(
    f"**Iperparametri usati:** max_depth = `{max_depth_param}` • min_samples_leaf = `{min_samples_leaf_param}`"
)

st.caption(
    "Se il gap è grande (acc_train >> acc_test) il modello è probabilmente in overfitting. "
    "Aumentare `min_samples_leaf` o diminuire `max_depth` tende a ridurre l'overfitting." 
)

st.caption(
    "Se l'accuracy su test è simile a quella su train e migliore della "
    "baseline, il modello sta generalizzando in modo ragionevole."
)

# --- Challenge ML3: Variabile più importante ---

st.subheader("🎯 Variabile più importante")

try:
    most_imp_label = feature_importances.idxmax()
except Exception:
    most_imp_label = None

if most_imp_label:
    st.markdown(f"**Nome:** `{most_imp_label}`")

    # Trova la colonna originale corrispondente all'etichetta (FEATURE_LABELS è mapping col->label)
    inv_map = {v: k for k, v in FEATURE_LABELS.items()}
    most_imp_col = inv_map.get(most_imp_label, None)

    if most_imp_col and most_imp_col in df.columns:
        col_var1, col_var2 = st.columns(2)

        with col_var1:
            fig_var, ax_var = plt.subplots(figsize=(6, 4))
            # Boxplot della variabile rispetto al target (sano vs malato)
            sns.boxplot(x="target", y=most_imp_col, data=df, ax=ax_var, palette="Set3")
            ax_var.set_xticklabels(["Sano", "Malato"])
            ax_var.set_xlabel("")
            ax_var.set_ylabel(most_imp_label)
            ax_var.set_title(f"{most_imp_label} vs target")
            st.pyplot(fig_var)

        with col_var2:
            # Tabella descrittiva per contesto
            st.markdown("**Statistiche descrittive**")
            desc = df.groupby("target")[most_imp_col].describe().rename(index={0: "Sano", 1: "Malato"})
            st.table(desc)
    else:
        st.info("Impossibile mappare la variabile più importante ai nomi delle colonne del dataset.")

# *CORR & FEATURE IMPORTANCE -----------------------------------------

st.subheader("📈 Correlazioni e importanza delle variabili")

col_corr, col_imp = st.columns(2)

with col_corr:
    st.markdown("**Correlazione tra variabili e target**")

    # Rename cols for corr matrix plot
    df_corr = df.copy()
    rename_map = {col: FEATURE_LABELS[col] for col in FEATURE_COLS}
    rename_map["target"] = TARGET_LABEL
    df_corr = df_corr.rename(columns=rename_map)

    # compute corr matrix
    corr = df_corr.corr()

    # corr matrix heatmap with sns
    fig_corr, ax_corr = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        ax=ax_corr,
    )
    ax_corr.set_title("Matrice di correlazione")
    st.pyplot(fig_corr)

with col_imp:
    st.markdown("**Importanza delle variabili (RandomForest)**")

    # Plot feature importances barchart with matplotlib
    fig_imp, ax_imp = plt.subplots(figsize=(5, 4))
    feature_importances.plot(kind="barh", ax=ax_imp)
    ax_imp.set_xlabel("Importanza (Gini)")
    ax_imp.set_ylabel("Variabile")
    ax_imp.set_title("Importanza delle variabili")
    plt.tight_layout()
    st.pyplot(fig_imp)

# *FORM PAZIENTE ----------------------------------------------------

st.subheader("🧪 Inserisci i dati del paziente")

cols = st.columns(3)
user_input: dict[str, float] = {}

for i, col_name in enumerate(FEATURE_COLS):
    serie = df[col_name]
    min_val = float(serie.min())
    max_val = float(serie.max())
    default = float(serie.median()) # settiamo il valore di deafault sulla mediana

    label = FEATURE_LABELS[col_name]

    with cols[i % 3]: # <---- watch out
        # prenndiamo lo user input con number input di streamlit
        user_input[col_name] = st.number_input(
            label,
            min_value=min_val,
            max_value=max_val,
            value=default,
        )

if st.button("Predici rischio"):
    input_df = pd.DataFrame([user_input])
    proba = model.predict_proba(input_df)[0]
    pred = int(proba[1] > 0.5)

    col_res1, col_res2 = st.columns(2)
    label_risk = "ALTO" if pred == 1 else "BASSO"
    col_res1.metric("Rischio stimato", label_risk)
    col_res2.metric("Probabilità di malattia", f"{proba[1]:.1%}")

    st.write("Valori inseriti:")
    pretty_input = {FEATURE_LABELS[k]: v for k, v in user_input.items()}
    st.json(pretty_input)

    st.info(
        "⚠️ Esempio didattico su un dataset pubblico. "
        "Non è uno strumento clinico e non va usato per decisioni reali."
    )