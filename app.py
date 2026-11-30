
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="HeartCare | Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_model():
    model = joblib.load("KNN_heart.pkl")
    scaler = joblib.load("scaler.pkl")
    columns = joblib.load("columns.pkl")
    return model, scaler, columns

model, scaler, expected_columns = load_model()

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0B1220;
    color: #F1F5F9;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

[data-testid="stSidebar"] {
    background: #111C2E;
    border-right: 1px solid #24334A;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

.hero {
    background: linear-gradient(120deg, #142D43, #123C49);
    padding: 35px;
    border-radius: 20px;
    border: 1px solid #28566A;
    margin-bottom: 28px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 10px;
}

.hero p {
    color: #B5CED9;
    font-size: 15px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #F1F5F9;
    margin: 25px 0 15px 0;
}

.metric-card {
    background: #152338;
    border: 1px solid #293D55;
    padding: 20px;
    border-radius: 15px;
    margin-bottom: 12px;
}

.metric-label {
    color: #94A3B8;
    font-size: 13px;
}

.metric-value {
    color: #FFFFFF;
    font-size: 25px;
    font-weight: 700;
    margin-top: 7px;
}

.result-card {
    padding: 28px;
    border-radius: 18px;
    margin-top: 25px;
    text-align: center;
}

.success-card {
    background: #10372F;
    border: 1px solid #21876A;
}

.warning-card {
    background: #40251F;
    border: 1px solid #C46B46;
}

.result-card h2 {
    color: white;
    font-size: 27px;
}

.result-card p {
    color: #D1D5DB;
}

.stButton > button {
    background: linear-gradient(90deg, #0D9488, #14B8A6);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 13px;
    font-size: 16px;
    font-weight: 700;
    width: 100%;
    transition: 0.3s;
}

.stButton > button:hover {
    background: #0F766E;
    color: white;
    border: none;
}

div[data-testid="stNumberInput"],
div[data-testid="stSelectbox"] {
    margin-bottom: 12px;
}

label {
    color: #CBD5E1 !important;
    font-weight: 500 !important;
}

.footer {
    text-align: center;
    color: #64748B;
    padding: 30px 0 5px 0;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)
with st.sidebar:

    st.markdown("# ❤️ HeartCare")

    st.caption("AI POWERED HEALTH ANALYSIS")

    st.divider()

    st.markdown("### Navigation")
    st.markdown("🏠  Prediction Dashboard")
    st.markdown("📊  Health Assessment")

    st.divider()

    st.markdown("### About")
    st.write(
        "HeartCare uses a trained "
        "Machine Learning model to "
        "estimate heart disease risk."
    )

    st.divider()

    st.caption("Version 1.0.0")
    st.caption("Machine Learning Project")

st.markdown("""
<div class="hero">
    <h1>Heart Disease Prediction</h1>
    <p>
        Intelligent health assessment powered by
        Machine Learning. Enter patient information
        to generate a model-based risk prediction.
    </p>
</div>
""", unsafe_allow_html=True)



st.markdown(
    '<div class="section-title">👤 Patient Information</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age (Years)", 18, 100, 40)

    sex = st.selectbox(
        "Gender",
        ["M", "F"],
        format_func=lambda x: "Male" if x == "M" else "Female"
    )

    chest_pain = st.selectbox(
        "Chest Pain Type",
        ["ATA", "NAP", "TA", "ASY"]
    )

    resting_bp = st.number_input(
        "Resting Blood Pressure (mm Hg)",
        80, 200, 120
    )

    cholesterol = st.number_input(
        "Cholesterol (mg/dL)",
        100, 600, 200
    )

with col2:
    fasting_bs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dL",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    resting_ecg = st.selectbox(
        "Resting ECG",
        ["Normal", "ST", "LVH"]
    )

    max_hr = st.slider(
        "Maximum Heart Rate",
        60, 220, 150
    )

    exercise_angina = st.selectbox(
        "Exercise-Induced Angina",
        ["Y", "N"],
        format_func=lambda x: "Yes" if x == "Y" else "No"
    )

    oldpeak = st.slider(
        "Oldpeak (ST Depression)",
        0.0, 6.0, 1.0, 0.1
    )

    st_slope = st.selectbox(
        "ST Slope",
        ["Up", "Flat", "Down"]
    )


st.markdown(
    '<div class="section-title">📋 Patient Summary</div>',
    unsafe_allow_html=True
)

m1, m2, m3 = st.columns(3)

with m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Patient Age</div>
        <div class="metric-value">{age} Years</div>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Cholesterol</div>
        <div class="metric-value">{cholesterol} mg/dL</div>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Maximum Heart Rate</div>
        <div class="metric-value">{max_hr} BPM</div>
    </div>
    """, unsafe_allow_html=True)


st.markdown(
    '<div class="section-title">🔬 AI Health Assessment</div>',
    unsafe_allow_html=True
)

if st.button("🔍  Analyze Heart Health", use_container_width=True):

    try:
        raw_input = {
            "Age": age,
            "RestingBP": resting_bp,
            "Cholesterol": cholesterol,
            "FastingBS": fasting_bs,
            "MaxHR": max_hr,
            "Oldpeak": oldpeak,
            "Sex_" + sex: 1,
            "ChestPainType_" + chest_pain: 1,
            "RestingECG_" + resting_ecg: 1,
            "ExerciseAngina_" + exercise_angina: 1,
            "ST_Slope_" + st_slope: 1
        }

        input_df = pd.DataFrame([raw_input])

        for col in expected_columns:
            if col not in input_df.columns:
                input_df[col] = 0

        input_df = input_df[expected_columns]

        scaled_input = scaler.transform(input_df)

        prediction = model.predict(scaled_input)[0]

        st.session_state["prediction"] = prediction

    except Exception as e:
        st.error(f"Prediction Error: {e}")

# ==========================================
# DISPLAY RESULT
# ==========================================

if "prediction" in st.session_state:

    prediction = st.session_state["prediction"]

    if prediction == 1:

        st.markdown("""
        <div class="result-card warning-card">
            <h2>⚠️ Elevated Risk Prediction</h2>
            <p>
                The machine learning model has predicted
                a positive heart disease result.
                Please consult a qualified healthcare professional.
            </p>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="result-card success-card">
            <h2>✅ Lower Risk Prediction</h2>
            <p>
                The machine learning model has predicted
                a negative heart disease result.
                Continue maintaining healthy lifestyle habits.
            </p>
        </div>
        """, unsafe_allow_html=True)

# ==========================================
# DISCLAIMER
# ==========================================

st.warning(
    "Medical Disclaimer: This application is an academic "
    "Machine Learning project. Predictions are not medical "
    "diagnoses and must not replace professional medical advice."
)

# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    HEARTCARE | MACHINE LEARNING PROJECT<br>
    Designed for Educational Purposes
</div>
""", unsafe_allow_html=True)
