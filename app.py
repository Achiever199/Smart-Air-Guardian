import streamlit as st
from model_utils import train_models, classify_aqi

st.set_page_config(page_title="Smart Air Guardian", layout="wide")

st.title("🌍 Smart Air Guardian")
st.subheader("AI-powered Air Quality Forecasting & Advisory System")

# Train & Load
df, latest_row, reg_model, clf_model = train_models()

# -------------------------------
# Dataset Display
# -------------------------------
st.header("📊 Air Quality Dataset (Synthetic CPCB-style)")
st.dataframe(df, use_container_width=True)

# -------------------------------
# Prediction Section
# -------------------------------
st.header("🔮 Tomorrow's Air Quality Prediction")

pred_pm25 = reg_model.predict(latest_row)[0]
pred_class = clf_model.predict(latest_row)[0]

col1, col2, col3 = st.columns(3)

col1.metric("Predicted PM2.5", f"{pred_pm25:.2f}")
col2.metric("Air Quality", pred_class)

if pred_class == "Safe":
    col3.success("Ideal for outdoor activities")
elif pred_class == "Moderate":
    col3.warning("Sensitive groups should reduce exposure")
else:
    col3.error("Avoid outdoor activities. Wear N95 masks")

# -------------------------------
# Policy Recommendation
# -------------------------------
st.header("🏛 Policy Recommendation")

if pred_class == "Safe":
    st.write("✔ Normal city operations.")
elif pred_class == "Moderate":
    st.write("🚦 Encourage public transport and reduced emissions.")
else:
    st.write("⛔ Restrict industrial activity and construction.")

st.caption("This project demonstrates how ML can support environmental decision-making.")
