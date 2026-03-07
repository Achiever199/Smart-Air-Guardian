import streamlit as st
from model_utils import train_models

# quick page setup
st.set_page_config(page_title="Smart Air Guardian", page_icon="🌍", layout="wide")


# sidebar (just basic info about the project)
st.sidebar.title("Smart Air Guardian")

st.sidebar.write("Mini AI project for predicting air quality.")

st.sidebar.markdown("---")

st.sidebar.write("Developer")
st.sidebar.info("Akash Sikarwar")

# writing the models here so it's clear what is being used
st.sidebar.write("Models used")
st.sidebar.write("• XGBoost (PM2.5 prediction)")
st.sidebar.write("• LightGBM (AQI classification)")

# city selection added
city = st.sidebar.selectbox(
    "Select City",
    ["Delhi","Agra","Kolkata","Mumbai","Chennai"]
)

st.sidebar.caption("Made as part of an environmental analytics project")


# main heading
st.title("🌍 Smart Air Guardian")

st.write(
"Simple dashboard that tries to estimate tomorrow's pollution level "
"using past data and some weather related features."
)

# loading models + dataset
# caching so the training doesn't run again and again
@st.cache_resource
def load_models():

    # train_models returns dataset + models
    df, latest_row, reg_model, clf_model = train_models()

    return df, latest_row, reg_model, clf_model


df, latest_row, reg_model, clf_model = load_models()

# filter data for selected city
city_data = df[df["city"] == city]


# ---------------------------------------------------
# prediction area
# ---------------------------------------------------

st.subheader(f"Air Quality Prediction for {city}")

# get model outputs
pm25_pred = reg_model.predict(latest_row)[0]
aqi_class = clf_model.predict(latest_row)[0]


# showing them using streamlit metrics
col1, col2, col3 = st.columns(3)

col1.metric("Predicted PM2.5", round(pm25_pred, 2))
col2.metric("AQI Category", aqi_class)


# small health message depending on class
if aqi_class == "Safe":

    col3.success("Air seems clean. Outdoor activities should be fine.")

elif aqi_class == "Moderate":

    col3.warning("Air quality is okay but sensitive groups should be careful.")

else:

    col3.error("Pollution level looks high. Limiting outdoor exposure is better.")

city = st.sidebar.selectbox(
    "Select City",
    ["Delhi","Agra","Kolkata","Mumbai","Chennai"],
    key="city_selector"
)

city_data = df[df["city"] == city]

# ---------------------------------------------------
# pollution trend
# ---------------------------------------------------

st.header("PM2.5 Levels Across Cities")

st.bar_chart(df.set_index("city")["pm25"])


# ---------------------------------------------------
# weather vs pollution
# ---------------------------------------------------

st.header("Temperature vs PM2.5")

st.write(
"Just a quick scatter plot to see if temperature has some relation with pollution."
)

st.scatter_chart(city_data[["temp", "pm25"]])


# ---------------------------------------------------
# dataset preview
# ---------------------------------------------------

st.header("Dataset Preview")

st.write("Latest AQI data for selected city")

st.dataframe(city_data, use_container_width=True)


# ---------------------------------------------------
# policy suggestion (very basic logic)
# ---------------------------------------------------

st.header("Policy Suggestion")

if aqi_class == "Safe":

    st.write("City operations can continue normally.")

elif aqi_class == "Moderate":

    st.write("Authorities might encourage more public transport usage.")

else:

    st.write(
        "Temporary limits on construction or heavy industrial emissions could help."
    )


# ---------------------------------------------------
# debug info (useful during development)
# ---------------------------------------------------

with st.expander("Debug Info"):

    st.write("Feature row used by the model for prediction")

    st.dataframe(latest_row)

    st.write("Model features:")

    st.write(list(latest_row.columns))


# footer
st.markdown("---")
st.markdown("#### Developed by Akash Sikarwar")
st.caption("Smart Air Guardian • Air quality forecasting demo")
