import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Flight Price Category Predictor",
    page_icon="✈️",
    layout="centered"
)

@st.cache_resource
def load_artifacts():
    model = joblib.load("best_airline_model.pkl")
    scaler = joblib.load("airline_scaler.pkl")
    model_columns = joblib.load("model_columns.pkl")
    return model, scaler, model_columns


try:
    model, scaler, model_columns = load_artifacts()
except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()

st.markdown("""
<style>

.main-title{
    text-align:center;
    font-size:40px;
    font-weight:bold;
    color:#1E3A8A;
}

.subtitle{
    text-align:center;
    color:gray;
    margin-bottom:30px;
}

.result-box{
    padding:20px;
    border-radius:12px;
    text-align:center;
    font-size:26px;
    font-weight:bold;
    margin-top:20px;
}

</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("✈️ Flight Price Predictor")

    st.write("""
This application predicts the expected
flight price category using a trained
Machine Learning classification model.

### Price Categories
- 🟢 Cheap
- 🟡 Moderate
- 🟠 Expensive
- 🔴 Very Expensive
""")

st.markdown(
    '<div class="main-title">✈️ Flight Price Category Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Enter your flight information below</div>',
    unsafe_allow_html=True
)

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        airline = st.selectbox(
            "✈️ Airline",
            [
                "Vistara",
                "GO FIRST",
                "IndiGo",
                "Air India",
                "SpiceJet"
            ]
        )

        source_city = st.selectbox(
            "🛫 Source City",
            [
                "Delhi",
                "Mumbai",
                "Bangalore",
                "Chennai",
                "Kolkata"
            ]
        )

        stop = st.selectbox(
            "🔁 Number of Stops",
            [0,1,2]
        )

        flight_type = st.selectbox(
            "💺 Class",
            [
                "economy",
                "business"
            ]
        )

        duration_minutes = st.number_input(
            "⏱️ Duration (Minutes)",
            min_value=30,
            max_value=1500,
            value=180
        )

    with col2:

        destination_city = st.selectbox(
            "🛬 Destination City",
            [
                "Delhi",
                "Mumbai",
                "Bangalore",
                "Chennai",
                "Kolkata"
            ]
        )

        dep_time_of_day = st.selectbox(
            "🌅 Departure Time",
            [
                "Late Night",
                "Early Morning",
                "Morning",
                "Afternoon",
                "Evening",
                "Night"
            ]
        )

        arr_time_of_day = st.selectbox(
            "🌇 Arrival Time",
            [
                "Late Night",
                "Early Morning",
                "Morning",
                "Afternoon",
                "Evening",
                "Night"
            ]
        )

        journey_month = st.slider(
            "📅 Journey Month",
            1,
            12,
            6
        )

        journey_day = st.slider(
            "📆 Journey Day",
            1,
            31,
            15
        )

    journey_day_of_week = st.slider(
        "📌 Day of Week (0 = Monday)",
        0,
        6,
        2
    )

    submitted = st.form_submit_button(
        "🔮 Predict Price Category",
        use_container_width=True
    )

if submitted:

    if source_city == destination_city:
        st.warning("Source and Destination cities cannot be the same.")
        st.stop()

    input_dict = {col:0 for col in model_columns}

    input_dict["stop"] = stop
    input_dict["type"] = 1 if flight_type=="business" else 0
    input_dict["duration_minutes"] = duration_minutes
    input_dict["journey_month"] = journey_month
    input_dict["journey_day"] = journey_day
    input_dict["journey_day_of_week"] = journey_day_of_week

    airline_col = f"airline_{airline}"
    source_col = f"source_city_{source_city}"
    destination_col = f"destination_city_{destination_city}"
    dep_col = f"dep_time_of_day_{dep_time_of_day}"
    arr_col = f"arr_time_of_day_{arr_time_of_day}"

    for col in [
        airline_col,
        source_col,
        destination_col,
        dep_col,
        arr_col
    ]:
        if col in input_dict:
            input_dict[col] = 1

    input_df = pd.DataFrame([input_dict])[model_columns]

    st.subheader("📋 Flight Summary")
    st.dataframe(input_df, use_container_width=True)

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]
       
    labels = {
        0: ("Cheap", "🟢", "#DCFCE7", "#166534"),
        1: ("Moderate", "🟡", "#FEF9C3", "#854D0E"),
        2: ("Expensive", "🟠", "#FFEDD5", "#9A3412"),
        3: ("Very Expensive", "🔴", "#FEE2E2", "#991B1B"),
    }

    label_text, emoji, bg_color, text_color = labels[prediction]

    st.markdown(
        f"""
        <div class="result-box"
        style="background-color:{bg_color};
               color:{text_color};">
            {emoji}<br><br>
            Predicted Price Category
            <br><br>
            <span style="font-size:34px;">
                {label_text}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_scaled)[0]
        confidence = np.max(probabilities) * 100

        st.progress(confidence / 100)

        st.info(
            f"Prediction Confidence: **{confidence:.2f}%**"
        )

    st.markdown("---")

    if prediction == 0:
        st.success(
            "This flight is expected to belong to the **Cheap** price category."
        )

    elif prediction == 1:
        st.info(
            "This flight is expected to belong to the **Moderate** price category."
        )

    elif prediction == 2:
        st.warning(
            "This flight is expected to belong to the **Expensive** price category."
        )

    else:
        st.error(
            "This flight is expected to belong to the **Very Expensive** price category."
        )

st.markdown("---")

st.caption(
    "Developed using Streamlit • Scikit-learn • Machine Learning"
)