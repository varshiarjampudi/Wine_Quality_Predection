import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# =====================================================
# Page Config
# =====================================================
st.set_page_config(
    page_title="Smart Wine Quality Advisor",
    page_icon="🍷",
    layout="centered"
)

st.title("🍷 Smart Wine Quality Advisor")
st.caption("Prediction • Reasoning • Improvement Suggestions (No Graphs)")

# =====================================================
# Load Data
# =====================================================
@st.cache_data
def load_data():
    return pd.read_csv("winequality-red.csv")

df = load_data()
X = df.drop("quality", axis=1)
y = df["quality"]

# =====================================================
# Train Model
# =====================================================
@st.cache_resource
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=20,
        min_samples_split=5,
        random_state=42
    )
    model.fit(X_train_s, y_train)

    r2 = r2_score(y_test, model.predict(X_test_s))
    return model, scaler, r2

model, scaler, r2 = train_model(X, y)

# =====================================================
# Reliability
# =====================================================
st.subheader("📊 Model Reliability")
st.write(f"R² Score: **{round(r2, 2)}**")
st.info("Higher R² means higher confidence in predictions")

# =====================================================
# User Input
# =====================================================
st.subheader("🧪 Enter Wine Properties")

user_values = {}
for col in X.columns:
    user_values[col] = st.number_input(
        col,
        min_value=float(df[col].min()),
        max_value=float(df[col].max()),
        value=float(df[col].mean())
    )

# =====================================================
# Analyze Button
# =====================================================
if st.button("🧠 Analyze Wine Quality"):

    input_array = np.array(list(user_values.values())).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    raw_pred = model.predict(input_scaled)[0]

    quality = int(round(raw_pred))
    quality = max(3, min(8, quality))

    # -------------------------------------------------
    # Quality Label
    # -------------------------------------------------
    if quality <= 4:
        label = "Low Quality 👎"
    elif quality <= 6:
        label = "Medium Quality 🙂"
    else:
        label = "High Quality ⭐"

    # -------------------------------------------------
    # Feature Impact Analysis
    # -------------------------------------------------
    impacts = {}
    for feature in X.columns:
        mean_val = df[feature].mean()
        impacts[feature] = "Positive" if user_values[feature] >= mean_val else "Negative"

    positive = [f for f, v in impacts.items() if v == "Positive"]
    negative = [f for f, v in impacts.items() if v == "Negative"]

    # -------------------------------------------------
    # Improvement Suggestions
    # -------------------------------------------------
    suggestions = []

    if user_values["alcohol"] < df["alcohol"].mean():
        suggestions.append("Increase alcohol content slightly to improve quality")

    if user_values["volatile acidity"] > df["volatile acidity"].mean():
        suggestions.append("Reduce volatile acidity to avoid sour taste")

    if user_values["sulphates"] < df["sulphates"].mean():
        suggestions.append("Improve sulphate balance for better preservation")

    if not suggestions:
        suggestions.append("Chemical composition is well balanced")

    # -------------------------------------------------
    # Risk Alerts
    # -------------------------------------------------
    risks = []
    if user_values["volatile acidity"] > df["volatile acidity"].quantile(0.9):
        risks.append("High risk of sour smell due to very high volatile acidity")

    if user_values["alcohol"] < df["alcohol"].quantile(0.1):
        risks.append("Very low alcohol may reduce wine acceptance")

    # -------------------------------------------------
    # OUTPUT
    # -------------------------------------------------
    st.success(f"🍷 Predicted Quality Score: **{quality}**")
    st.write(f"🏷 Quality Category: **{label}**")

    st.subheader("✅ Strengths (Positive Factors)")
    for p in positive[:3]:
        st.write("✔", p)

    st.subheader("⚠ Areas to Improve")
    for n in negative[:3]:
        st.write("✖", n)

    st.subheader("🛠 Improvement Suggestions")
    for s in suggestions:
        st.write("👉", s)

    if risks:
        st.subheader("🚨 Risk Alerts")
        for r in risks:
            st.error(r)

    # -------------------------------------------------
    # Auto Generated Report
    # -------------------------------------------------
    st.subheader("📄 Auto-Generated Quality Report")
    report = f"""
    This wine is predicted to be **{label}** with a quality score of **{quality}**.
    The model indicates that {', '.join(positive[:2])} positively contribute to the quality,
    while {', '.join(negative[:2])} reduce the overall score.
    Adjusting chemical composition as suggested can improve future batches.
    """
    st.text(report)
