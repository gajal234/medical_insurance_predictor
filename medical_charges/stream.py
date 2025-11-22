import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# --------------------- PAGE CONFIG -------------------------
st.set_page_config(
    page_title="Medical Insurance Predictor",
    page_icon="💉",
    layout="wide"
)

# --------------------- BACKGROUND IMAGE ---------------------
page_bg = """
<style>
[data-testid="stAppViewContainer"] {
    background-image: url('https://images.unsplash.com/photo-1587502536263-92952c3f5645?auto=format&fit=crop&w=1350&q=80');
    background-size: cover;
    background-position: center;
}

[data-testid="stHeader"] {
    background: rgba(0,0,0,0);
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

# --------------------- LOAD MODEL -------------------------
model = pickle.load(open("D:\ML\Projects\medical_charges\pkl_file\medical_charges_model.pkl", "rb"))

# Load dataset for insights
df = pd.read_csv("D:\ML\Projects\medical_charges\insurance.csv")

# --------------------- SIDEBAR -------------------------
st.sidebar.title("📌 Navigation")
menu = st.sidebar.radio(
    "Go to:",
    ["🔮 Prediction", "📊 Insights", "ℹ️ About"]
)

# ==============================================================
# 🔮 TAB 1: PREDICTION PAGE
# ==============================================================
if menu == "🔮 Prediction":

    st.markdown("<h1 style='text-align:center;color:white;'>💉 Medical Insurance Cost Predictor</h1>", unsafe_allow_html=True)
    st.markdown("<h4 style='text-align:center;color:white;'>Enter the details below</h4>", unsafe_allow_html=True)
    st.write("")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", min_value=0, max_value=100)
        children = st.number_input("Children", min_value=0, max_value=10)

    with col2:
        bmi = st.number_input("BMI", min_value=10.0, max_value=60.0)
        sex = st.selectbox("Sex", ["male", "female"])

    with col3:
        smoker = st.selectbox("Smoker", ["yes", "no"])
        region = st.selectbox("Region", ["southwest", "southeast", "northwest", "northeast"])

    if st.button("Predict Insurance Charges", use_container_width=True):
        input_df = pd.DataFrame([{
            "age": age,
            "bmi": bmi,
            "children": children,
            "sex": sex,
            "smoker": smoker,
            "region": region
        }])

        prediction = model.predict(input_df)[0]

        st.markdown(f"""
            <div style="padding:20px;background:rgba(255,255,255,0.85);border-radius:10px;
                        text-align:center;font-size:28px;color:#2E7D32;font-weight:bold;
                        border:3px solid #4CAF50;">
                Estimated Medical Cost:<br>
                💲 {prediction:,.2f}
            </div>
            """,
            unsafe_allow_html=True
        )

# ==============================================================
# 📊 TAB 2: INSIGHTS / CHARTS
# ==============================================================
elif menu == "📊 Insights":
    st.title("📊 Medical Insurance Dataset Insights")

    tab1, tab2, tab3 = st.tabs(["Age vs Charges", "BMI Distribution", "Smoker Impact"])

    # AGE VS CHARGES
    with tab1:
        st.subheader("Age vs Charges Scatter Plot")
        fig, ax = plt.subplots()
        ax.scatter(df["age"], df["charges"])
        ax.set_xlabel("Age")
        ax.set_ylabel("Medical Charges")
        ax.set_title("Age vs Charges")
        st.pyplot(fig)

    # BMI PLOT
    with tab2:
        st.subheader("BMI Distribution")
        fig, ax = plt.subplots()
        ax.hist(df["bmi"], bins=20)
        ax.set_xlabel("BMI")
        ax.set_ylabel("Count")
        st.pyplot(fig)

    # SMOKER IMPACT
    with tab3:
        st.subheader("Smoker vs Non-Smoker Average Charges")
        smoker_cost = df.groupby("smoker")["charges"].mean()

        fig, ax = plt.subplots()
        ax.bar(smoker_cost.index, smoker_cost.values)
        ax.set_ylabel("Average Charges")
        st.pyplot(fig)

# ==============================================================
# ℹ️ TAB 3: ABOUT PAGE
# ==============================================================
elif menu == "ℹ️ About":
    st.title("ℹ️ About This Project")
    st.markdown("""
    ### 🔍 Medical Charges Prediction App  
    This application predicts **medical insurance costs** based on:  
    - Age  
    - BMI  
    - Children  
    - Sex  
    - Smoker status  
    - Region  

    ### 🤖 Machine Learning Model
    - Preprocessing: **StandardScaler + OneHotEncoding**
    - Optimized using **Optuna**
    - Models tried: Linear Regression, Random Forest, SVR, XGBoost  
    - Best pipeline saved and loaded for prediction

    ### 👨‍💻 Developer  
    Built with ❤️ using **Python, Streamlit, Scikit-Learn, Optuna**.
    """)

