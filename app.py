import joblib
import plotly.express as px
import streamlit as st

from src.titanic_utils import (
    explain_prediction_factors,
    get_class_stats,
    get_survival_rates,
    prepare_input,
    validate_profile,
)
from src.ui import inject_css

st.set_page_config(page_title="Titanic Predictor", page_icon="🚢", layout="wide")
inject_css()

MODEL_PATH = "models/modelo_titanic.pkl"

# ── Carga de recursos globales ──────────────────────────────────────────────────
@st.cache_resource
def load_model(path: str) -> joblib:
    try:
        return joblib.load(path)
    except Exception:
        return None

model = load_model(MODEL_PATH)
if model is None:
    st.error(f"Modelo no encontrado en '{MODEL_PATH}'. Entrénalo y guárdalo antes de continuar.")
    st.stop()

# ── UI ──────────────────────────────────────────────────────────────────────────

# Hero
col_hero, col_cta = st.columns([3, 1])
with col_hero:
    st.title("¿Sobrevivirías al naufragio del Titanic?")
    st.markdown(
        "Este simulador estima la probabilidad de supervivencia usando un modelo "
        "entrenado con datos reales de pasajeros del Titanic."
    )
with col_cta:
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        '<a class="cta-button" href="#simulador-de-supervivencia" '
        'onclick="document.getElementById(\'simulador-de-supervivencia\').scrollIntoView({behavior:\'smooth\', block:\'start\'}); return false;">'
        'Ir al simulador'
        '</a>',
        unsafe_allow_html=True,
    )

st.divider()

# Contexto histórico
st.header("La tragedia")
col_img, col_text = st.columns([1, 2])
with col_img:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/f/fd/RMS_Titanic_3.jpg/1200px-RMS_Titanic_3.jpg",
        caption="RMS Titanic partiendo de Southampton, abril de 1912.",
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

with col_text:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(
        "El RMS Titanic zarpó el 10 de abril de 1912 con 2.224 personas a bordo. "
        "Colisionó con un iceberg y se hundió en la madrugada del 15 de abril. "
        "Solo 710 sobrevivieron. Clase social, género y edad marcaron fuertemente las probabilidades."
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Pasajeros a bordo", "2.224")
    m2.metric("Supervivientes", "710")
    m3.metric("Fallecidos", "1.514")
    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

# Estadísticas
st.header("Estadísticas históricas")
df_tasas = get_survival_rates()
df_clase_long = get_class_stats()

col_g1, col_g2 = st.columns(2)
with col_g1:
    fig1 = px.bar(
        df_tasas,
        x="Grupo",
        y="Supervivencia",
        color="Genero",
        color_discrete_map={"Mujer": "#2e9bd0", "Hombre": "#ef6a6a"},
        title="Tasa de supervivencia por grupo (%)",
        labels={"Supervivencia": "% supervivencia", "Grupo": ""},
        text="Supervivencia",
        template="plotly_dark",
    )
    fig1.update_traces(texttemplate="%{text}%", textposition="outside")
    fig1.update_layout(yaxis_range=[0, 115], plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=50), legend_title_text="")
    st.plotly_chart(fig1, use_container_width=True)

with col_g2:
    fig2 = px.bar(
        df_clase_long,
        x="Clase",
        y="Pasajeros",
        color="Estado",
        barmode="group",
        color_discrete_map={"Sobrevivieron": "#30c6b0", "Fallecieron": "#ef6a6a"},
        title="Supervivientes y fallecidos por clase",
        labels={"Pasajeros": "Número de pasajeros", "Clase": ""},
        text="Pasajeros",
        template="plotly_dark",
    )
    fig2.update_traces(textposition="outside")
    fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=50), legend_title_text="")
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# Simulador ── fragmento independiente
@st.fragment
def survival_simulator():
    st.markdown('<div id="simulador-target"></div>', unsafe_allow_html=True)
    st.header("Simulador de supervivencia")
    st.markdown('<p class="muted-copy">Introduce el perfil del pasajero.</p>', unsafe_allow_html=True)

    col_f1, col_f2, col_f3 = st.columns(3)

    with col_f1:
        st.subheader("Datos personales")
        sex = st.radio("Género", ["Mujer", "Hombre"], horizontal=True)
        age = st.number_input("Edad", 0, 100, 25, 1)
        pclass = st.selectbox(
            "Clase del ticket",
            [1, 2, 3],
            format_func=lambda x: f"{'Primera' if x==1 else 'Segunda' if x==2 else 'Tercera'} clase",
        )

    with col_f2:
        st.subheader("Viaje")
        embarked = st.selectbox("Puerto de embarque", ["Southampton (S)", "Cherbourg (C)", "Queenstown (Q)"])
        fare = st.number_input("Precio del ticket (USD)", 0.0, 600.0, 30.0, 0.5)

    with col_f3:
        st.subheader("Compañía a bordo")
        sibsp = st.slider("Hermanos / cónyuge", 0, 8, 0)
        parch = st.slider("Padres / hijos", 0, 6, 0)

    family_total = sibsp + parch
    if family_total > 0:
        st.caption(f"Grupo familiar total: {family_total + 1} personas")

    warnings, notes = validate_profile(age, fare, pclass, family_total)
    for w in warnings:
        st.warning(w)
    for n in notes:
        st.info(n)

    if st.button("Calcular probabilidad", type="primary", use_container_width=True):
        with st.spinner("Calculando..."):
            df_input = prepare_input(pclass, age, sibsp, parch, fare, sex, embarked)
            try:
                prob = model.predict_proba(df_input)[0][1]
                survived = model.predict(df_input)[0]

                st.divider()
                r1, r2, r3 = st.columns(3)
                r1.metric("Prob. sobrevivir", f"{prob:.1%}")
                r2.metric("Prob. no sobrevivir", f"{1-prob:.1%}")
                r3.metric("Nivel de riesgo", "Bajo" if prob > 0.6 else "Medio" if prob > 0.4 else "Alto")

                st.progress(float(prob), text="Probabilidad de supervivencia")

                st.markdown("#### ¿Por qué este resultado?")
                factors = explain_prediction_factors(sex, pclass, age, family_total)
                for factor in factors:
                    st.markdown(f"- {factor}")

                st.caption("Estos mensajes explican patrones históricos; el valor final lo determina el modelo entrenado.")

            except Exception as e:
                st.error(f"Error en predicción: {str(e)}")

survival_simulator()

st.divider()

pie1, pie2 = st.columns(2)
pie1.caption("Desarrollado por Richard Ramirez")
pie2.caption(
    '<p style="text-align:right;color:#9fb0d1;font-size:0.85rem;">Datos: '
    '<a href="https://www.kaggle.com/c/titanic/data" target="_blank">Titanic Dataset - Kaggle</a></p>',
    unsafe_allow_html=True,
)