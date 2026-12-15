
import streamlit as st
import pandas as pd
import joblib

 #1. Page Configuration
st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="centered"
)

#2. Load Machine Learning Model
model = joblib.load("iris_model.pkl")

# Initialize prediction history
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

#3. Custom CSS Design
st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #EAF4FF;
}

/* Main content */
.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Headings */
h1, h2, h3 {
    color: #123456 !important;
    font-weight: bold !important;
}

/* Paragraphs and labels */
.stApp p,
.stApp label,
.stApp .stMarkdown {
    color: #17365D !important;
}

/* Input labels */
.stNumberInput label {
    color: #17365D !important;
    font-weight: bold !important;
}

/* Input boxes */
.stNumberInput input {
    background-color: white !important;
    color: #123456 !important;
    border: 1px solid #247BA0 !important;
    border-radius: 8px !important;
}

/* Predict button */
.stButton > button {
    background-color: #247BA0 !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    width: 100% !important;
    height: 50px !important;
    font-size: 18px !important;
    font-weight: bold !important;
}

/* Button hover */
.stButton > button:hover {
    background-color: #155A7A !important;
    color: white !important;
}

/* Prediction result */
div[data-testid="stAlert"] {
    background-color: #D8F3DC !important;
    border-radius: 10px !important;
}

div[data-testid="stAlert"] p {
    color: #14532D !important;
    font-weight: bold !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #17365D !important;
    font-size: 14px;
    margin-top: 30px;
}

/* Falling flower animation */
.flower-rain {
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;
    pointer-events: none;
    z-index: 999999;
}

.flower {
    position: absolute;
    top: -60px;
    font-size: 32px;
    animation: flowerFall 5s linear forwards;
}

.f1 { left: 5%; animation-delay: 0s; }
.f2 { left: 15%; animation-delay: 0.5s; }
.f3 { left: 25%; animation-delay: 1s; }
.f4 { left: 35%; animation-delay: 0.2s; }
.f5 { left: 45%; animation-delay: 1.2s; }
.f6 { left: 55%; animation-delay: 0.7s; }
.f7 { left: 65%; animation-delay: 1.5s; }
.f8 { left: 75%; animation-delay: 0.4s; }
.f9 { left: 85%; animation-delay: 1.1s; }
.f10 { left: 95%; animation-delay: 0.8s; }

@keyframes flowerFall {
    0% {
        transform: translateY(-50px) rotate(0deg);
        opacity: 1;
    }

    100% {
        transform: translateY(110vh) rotate(360deg);
        opacity: 0;
    }
}

</style>
""", unsafe_allow_html=True)

#4. Application Title
st.title("🌸 Iris Flower Classification")


# Model Performance
st.divider()
st.subheader("📊 Model Performance")
st.metric(
    label="Model Accuracy",
    value="93.33%"
)
st.progress(0.9333)
st.caption("Our Machine Learning model correctly classifies approximately 93 out of 100 test samples.")
st.markdown(
    "<p style='text-align:center; color:#17365D;'>"
    "Machine Learning Based Flower Prediction System"
    "</p>",
    unsafe_allow_html=True
)
st.divider()


#5. User Input Section
st.subheader("🌼 Enter Flower Measurements")
col1, col2 = st.columns(2)
with col1:
    sepal_length = st.number_input(
        "Sepal Length (cm)",
        min_value=0.0,
        value=5.1,
        step=0.1
    )

    petal_length = st.number_input(
        "Petal Length (cm)",
        min_value=0.0,
        value=1.4,
        step=0.1
    )

with col2:
    sepal_width = st.number_input(
        "Sepal Width (cm)",
        min_value=0.0,
        value=3.5,
        step=0.1
    )

    petal_width = st.number_input(
        "Petal Width (cm)",
        min_value=0.0,
        value=0.2,
        step=0.1
    )

st.divider()


#6. Prediction Section
if st.button("🌸 Predict Flower"):

    new_flower = pd.DataFrame(
        [[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]],
        columns=[
            "sepal length (cm)",
            "sepal width (cm)",
            "petal length (cm)",
            "petal width (cm)"
        ]
    )

    prediction = model.predict(new_flower)

    flower_names = [
        "Setosa",
        "Versicolor",
        "Virginica"
    ]

    flower_name = flower_names[prediction[0]]

    # Display prediction
    st.success(
        f"🌸 Predicted Flower Species: {flower_name}"
    )

    # Flower image URLs
    flower_images = {
        "Setosa": "https://www.re-natur.de/media/catalog/product/cache/e42b3e3e6979353f5fe1d4a80fd6f01b/4/0/40271_iris_setosa.jpg",
        "Versicolor": "https://upload.wikimedia.org/wikipedia/commons/4/41/Iris_versicolor_3.jpg",
        "Virginica": "https://upload.wikimedia.org/wikipedia/commons/9/9f/Iris_virginica.jpg"
    }

    # Display flower image
    try:
        st.image(
            flower_images[flower_name],
            caption=f"Beautiful Iris {flower_name} Flower 🌸",
            width=350
        )
    except Exception:
        st.info("Flower image could not be loaded.")

    # Cute falling flower animation
    st.markdown("""
    <div class="flower-rain">
        <span class="flower f1">🌸</span>
        <span class="flower f2">🌼</span>
        <span class="flower f3">🌷</span>
        <span class="flower f4">🌺</span>
        <span class="flower f5">🌸</span>
        <span class="flower f6">🌼</span>
        <span class="flower f7">🌷</span>
        <span class="flower f8">🌺</span>
        <span class="flower f9">🌸</span>
        <span class="flower f10">🌼</span>
    </div>
    """, unsafe_allow_html=True)

    # Save prediction details
    st.session_state.prediction_history.append({
        "Sepal Length": sepal_length,
        "Sepal Width": sepal_width,
        "Petal Length": petal_length,
        "Petal Width": petal_width,
        "Predicted Flower": flower_name
    })


#7. Prediction History
st.divider()
st.subheader("📋 Prediction History")
if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    # Download history as CSV
    csv = history_df.to_csv(index=False)

    st.download_button(
        label="📥 Download History as CSV",
        data=csv,
        file_name="iris_prediction_history.csv",
        mime="text/csv"
    )

    if st.button("🗑️ Clear History"):
        st.session_state.prediction_history = []
        st.rerun()

else:
    st.info("No prediction history available yet.")


# 8. Footer
st.markdown("""
<div class="footer">
    Developed using Python, Pandas, Scikit-learn and Streamlit
    <br>
    🌸 Iris Flower Classification - Machine Learning Project 🌸
</div>
""", unsafe_allow_html=True)
